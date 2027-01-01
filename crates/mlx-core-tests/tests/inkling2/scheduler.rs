#[allow(unused_imports)]
pub(crate) use mlx_core::array::MxArray;
#[allow(unused_imports)]
pub(crate) use mlx_core::disk_tier::state_disk::{Tick, copy_demand_bytes, instant_at};
#[allow(unused_imports)]
pub(crate) use mlx_core::disk_tier::store::{Entry, EntryId, StateBytes, StateClass, StoreHit};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::backend::ChatBackend;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::cmd::ChatCmd;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::allocate::{
    KvAdmission, Refusal, UnitSources, allocate as governor_allocate,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::governor::{
    ClaimHandle, ClaimRef, DFlash2DiskStatus, DFlash2StateStatus, DiskMode, Governor,
    MemoryAccounts, ModelGuard, Scope,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::governor::ledger::{
    CertainReuse, ClaimClass, ClaimSpec, FreeOutcome, Need, Reserves, Stage, TakeRights,
    Taken as LedgerTaken, UnitKey, UnitRuns, Victim, VictimQuery, VictimSource, WantedChains,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::hybrid_scheduler::{
    DualLaneChatBarrier, HybridSchedulerBackend, HybridSchedulerState, HybridStepExecutor,
    ScheduledPrefillPass, ScheduledPrefixAdmission, ScheduledRestoreResult, SchedulerOwnerContext,
    StepClaims, execute_dual_lane_chat_barrier,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::model_command::{FamilyCommand, ModelCommand};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::scheduler::{
    MeasuredConfig, PreemptionMode, StepPlan, is_paged_allocation_blocked,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::spec_paged::{SpecPagedCache, VerifyTicket};
#[allow(unused_imports)]
pub(crate) use mlx_core::model_thread::ResponseTx;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kv_cache::INKLING2_PAGED_PREFILL_MAX_CHUNK;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::memory::short_conv_state_bytes;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::model::{Inkling2FlatCache, Inkling2Inner};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::paged_forward::{
    Inkling2PagedRuntime, Inkling2PrefixState,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::scheduler::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::state_disk::{
    BoundaryDraftWindow, CaptureOptions, INKLING2_WRITE_BEHIND_MIN_TOKENS, Inkling2Restore,
    Inkling2RestorePhase, Inkling2StateAnchor, ReclaimOutcome, install_anchor_swa_and_conv,
    planned_rolling_checkpoints, poll_restore_ticket, start_global_chain_prefetch,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::stream::{Stream, WiredResidency};
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::paged_kv_cache_adapter::{
    ChainPrefetchStart, PagedKVCacheAdapter, RestoreUploadBudget, SeqId,
};
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};
#[allow(unused_imports)]
pub(crate) use std::collections::HashSet;
#[allow(unused_imports)]
pub(crate) use std::sync::Arc;
#[allow(unused_imports)]
pub(crate) use std::sync::atomic::{AtomicBool, Ordering};
#[allow(unused_imports)]
pub(crate) use std::time::{Duration, Instant};

mod verify_tree_routing_tests {
    use super::should_use_exclusive_verify_tree_lane;
    use mlx_core::engine::params::extract_chat_params;
    use mlx_core::engine::types::ChatConfig;
    use mlx_core::models::inkling2::dflash2::Inkling2VerifyTreeMode;
    use mlx_core::models::qwen3_5::dflash2::DFLASH2_DRAFT_PROPOSALS;

    fn params_with(config: ChatConfig) -> mlx_core::engine::params::ChatParams {
        let mut p = extract_chat_params(&config);
        let max_draft = DFLASH2_DRAFT_PROPOSALS.max(1);
        p.mtp_depth = match config.mtp_depth {
            Some(d) => (d.max(1) as usize).min(max_draft),
            None => max_draft,
        };
        p.mtp_adaptive_depth = config.mtp_adaptive_depth.unwrap_or(false);
        p
    }

    #[test]
    fn dflash2_greedy_unpenalized_routes_by_verify_tree_mode() {
        let block = Some(DFLASH2_DRAFT_PROPOSALS);

        // Default `mtp_depth: None` (resolves to `block_size = 7`) and explicit `Some(7)`
        // both route to the exclusive verify-tree lane under `Auto`/`Always`, not `Off`.
        for mtp_depth in [None, Some(DFLASH2_DRAFT_PROPOSALS as i32)] {
            let greedy = params_with(ChatConfig {
                enable_mtp: Some(true),
                mtp_depth,
                temperature: Some(0.0),
                ..ChatConfig::default()
            });
            assert_eq!(greedy.mtp_depth, DFLASH2_DRAFT_PROPOSALS);
            assert!(should_use_exclusive_verify_tree_lane(
                block,
                &greedy,
                Inkling2VerifyTreeMode::Auto
            ));
            assert!(should_use_exclusive_verify_tree_lane(
                block,
                &greedy,
                Inkling2VerifyTreeMode::Always
            ));
            assert!(!should_use_exclusive_verify_tree_lane(
                block,
                &greedy,
                Inkling2VerifyTreeMode::Off
            ));
        }

        // Near-zero f32 greedy boundary matches `is_greedy_temperature`.
        let near_zero = params_with(ChatConfig {
            enable_mtp: Some(true),
            temperature: Some(1e-7),
            ..ChatConfig::default()
        });
        assert!(should_use_exclusive_verify_tree_lane(
            block,
            &near_zero,
            Inkling2VerifyTreeMode::Auto
        ));
    }

    #[test]
    fn sampled_penalized_and_dspark_only_turns_stay_on_scheduled_lane() {
        use mlx_core::models::inkling2::sampled_tree::{
            TEST_SAMPLED_TREE_OVERRIDE, sampled_tree_kernel_supported,
        };

        struct SampledOverrideGuard(Option<bool>);
        impl SampledOverrideGuard {
            fn set(v: Option<bool>) -> Self {
                Self(TEST_SAMPLED_TREE_OVERRIDE.with(|c| c.replace(v)))
            }
        }
        impl Drop for SampledOverrideGuard {
            fn drop(&mut self) {
                TEST_SAMPLED_TREE_OVERRIDE.with(|c| c.set(self.0));
            }
        }

        let block = Some(DFLASH2_DRAFT_PROPOSALS);
        let modes = [
            Inkling2VerifyTreeMode::Auto,
            Inkling2VerifyTreeMode::Always,
            Inkling2VerifyTreeMode::Off,
        ];

        // Sampled explicit & unset temperature (defaults to 1.0):
        // - Under default `Auto` mode, scheduled sampled turns stay on the multi-lane
        //   scheduler to avoid mid-turn Head-of-Line blocking.
        // - Under explicit `Always`, unpenalized sampled turns route to exclusive
        //   multi-child VerifyTree when `MLX_INKLING2_SAMPLED_TREE` is enabled and
        //   Metal tree kernels launch (`false` when kill-switch `0`).
        // - Under `Off`, they stay on the scheduled lane.
        let kernel_ok = sampled_tree_kernel_supported();
        for temp in [Some(1.0), Some(0.7), Some(1e-3), None] {
            let p = params_with(ChatConfig {
                enable_mtp: Some(true),
                temperature: temp,
                ..ChatConfig::default()
            });
            {
                let _guard = SampledOverrideGuard::set(Some(true));
                assert!(
                    !should_use_exclusive_verify_tree_lane(block, &p, Inkling2VerifyTreeMode::Auto),
                    "sampled temp={temp:?} mode=Auto must stay on scheduled lane"
                );
                assert_eq!(
                    should_use_exclusive_verify_tree_lane(
                        block,
                        &p,
                        Inkling2VerifyTreeMode::Always
                    ),
                    kernel_ok,
                    "sampled temp={temp:?} mode=Always enabled routing mismatch"
                );
                assert!(
                    !should_use_exclusive_verify_tree_lane(block, &p, Inkling2VerifyTreeMode::Off),
                    "sampled temp={temp:?} mode=Off must stay on scheduled lane"
                );
            }
            {
                let _guard = SampledOverrideGuard::set(Some(false));
                for mode in modes {
                    assert!(
                        !should_use_exclusive_verify_tree_lane(block, &p, mode),
                        "sampled temp={temp:?} mode={mode:?} must stay scheduled when kill-switch=0"
                    );
                }
            }
        }

        // Sampled turn with top_k > 256 stays on scheduled lane even when sampled tree is enabled.
        {
            let _guard = SampledOverrideGuard::set(Some(true));
            let high_topk = params_with(ChatConfig {
                enable_mtp: Some(true),
                temperature: Some(1.0),
                top_k: Some(512),
                ..ChatConfig::default()
            });
            for mode in modes {
                assert!(
                    !should_use_exclusive_verify_tree_lane(block, &high_topk, mode),
                    "sampled top_k=512 mode={mode:?} must stay scheduled"
                );
            }
        }

        // Greedy and sampled turns with any non-neutral penalty stay scheduled (matches `dspark_turn`).
        let penalized_configs = [
            ChatConfig {
                enable_mtp: Some(true),
                temperature: Some(0.0),
                repetition_penalty: Some(1.1),
                ..ChatConfig::default()
            },
            ChatConfig {
                enable_mtp: Some(true),
                temperature: Some(1.0),
                repetition_penalty: Some(1.1),
                ..ChatConfig::default()
            },
            ChatConfig {
                enable_mtp: Some(true),
                temperature: Some(0.0),
                presence_penalty: Some(0.2),
                ..ChatConfig::default()
            },
            ChatConfig {
                enable_mtp: Some(true),
                temperature: Some(0.0),
                frequency_penalty: Some(0.2),
                ..ChatConfig::default()
            },
        ];
        for cfg in penalized_configs {
            let p = params_with(cfg);
            for mode in modes {
                assert!(
                    !should_use_exclusive_verify_tree_lane(block, &p, mode),
                    "penalized greedy mode={mode:?} must stay scheduled"
                );
            }
        }

        // Caller-pinned `mtp_depth < block_size` stays on scheduled 1D lane so the
        // fixed draft allowance is strictly enforced even under `Auto`/`Always`.
        for pinned in [1i32, 3, (DFLASH2_DRAFT_PROPOSALS - 1) as i32] {
            let p = params_with(ChatConfig {
                enable_mtp: Some(true),
                mtp_depth: Some(pinned),
                temperature: Some(0.0),
                ..ChatConfig::default()
            });
            assert_eq!(p.mtp_depth, pinned as usize);
            for mode in modes {
                assert!(
                    !should_use_exclusive_verify_tree_lane(block, &p, mode),
                    "pinned mtp_depth={pinned} mode={mode:?} must stay scheduled"
                );
            }
        }

        // DSpark-only (`dflash2_block_size == None`) greedy stays on scheduled lane.
        let greedy = params_with(ChatConfig {
            enable_mtp: Some(true),
            temperature: Some(0.0),
            ..ChatConfig::default()
        });
        for mode in modes {
            assert!(
                !should_use_exclusive_verify_tree_lane(None, &greedy, mode),
                "DSpark-only greedy mode={mode:?} must stay scheduled"
            );
        }
    }
}

mod tests {
    #[allow(unused_imports)]
    use crate::support::{
        TestCoordGovernorIo, build_synthetic_dflash2_inner,
        build_synthetic_dflash2_inner_with_window, build_synthetic_inkling2_tokenizer,
        build_synthetic_multimodal_inkling2_tokenizer, build_synthetic_vision_encoder, det_bf16,
        det_f32, det_f32_vec, make_solid_png,
    };
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    use tokio::sync::mpsc;

    use crate::support::test_real_model_path;
    use mlx_core::engine::cmd::ChatCmd;
    use mlx_core::engine::types::{ChatConfig, ChatResult};
    use mlx_core::models::inkling2::model::{Inkling2LoadOptions, Inkling2Model};
    use mlx_core::models::inkling2::persistence::load_from_dir;
    use mlx_core::models::inkling2::scheduler::{Inkling2Cmd, Inkling2SchedulerState};
    use mlx_core::tokenizer::ChatMessage;

    fn greedy_config(owner: &str, max_tokens: i32, salt: &str) -> ChatConfig {
        ChatConfig {
            max_new_tokens: Some(max_tokens),
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            reasoning_effort: Some("none".to_string()),
            reuse_cache: Some(true),
            cache_salt: Some(salt.to_string()),
            cache_owner_id: Some(owner.to_string()),
            ..ChatConfig::default()
        }
    }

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

    async fn run_sync_turn(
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

    /// **VERIFICATION GATE 1 (`inkling2_concurrent_batched_parity`)**:
    ///
    /// Runs 4 distinct prompts on the real Inkling-2-Mini GGUF model:
    /// 1. First serially (one at a time) through `Inkling2SchedulerState`.
    /// 2. Then concurrently (all 4 admitted together into `Inkling2SchedulerState`, executing
    ///    fused `[N, 1]` batched decode steps + 100ms layer-chunked prefill interleaving + 500ms
    ///    decode-gap pacing) via `Inkling2Model::load` (`ModelThread::spawn_with_scheduler` +
    ///    unified `MemoryPlan` + `Governor` ledger + `WiredResidency`).
    ///
    /// Asserts:
    /// - Every concurrent sequence produces **identical greedy output** (`raw_text`, `text`,
    ///   `num_tokens`) to serial execution!
    /// - `has_block_paged_cache() == true`, `max_concurrent_sequences() >= 2`,
    ///   `supports_images() == true`, and batched decode width > 1 actually engaged!
    #[tokio::test]
    #[ignore = "Requires real Inkling-2-Mini GGUF on disk (~18 GB)"]
    async fn inkling2_concurrent_batched_parity() {
        let model_path = test_real_model_path();
        let model_dir = Path::new(&model_path);
        assert!(
            model_dir.exists(),
            "Real model path missing: {}",
            model_dir.display()
        );

        let prompts = [
            "What is 17 * 23? Show only the final number.",
            "Name the capital city of France in one word.",
            "List the first four prime numbers separated by commas.",
            "What is the square root of 144? Show only the final number.",
        ];
        let max_tokens = 24;

        // 1. Load via full NAPI path (`ModelThread::spawn_with_scheduler` + `MemoryPlan` + `Governor`).
        let t0 = Instant::now();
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
        eprintln!(
            "[inkling2_concurrent_batched_parity] Loaded via Inkling2Model::load in {:.2}s \
             (paged={}, lanes={}, vision={}, window={})",
            t0.elapsed().as_secs_f64(),
            model.has_block_paged_cache(),
            model.max_concurrent_sequences(),
            model.supports_images(),
            model.context_limits().effective_window_tokens,
        );
        assert!(model.has_block_paged_cache());
        assert!(
            model.max_concurrent_sequences() >= 4,
            "expected >= 4 concurrent lanes on M5 Max, got {}",
            model.max_concurrent_sequences()
        );
        assert!(model.supports_images());

        // 2. Serial baseline: run each prompt one by one with unique cache salts (cold prefill).
        let tx = model
            .test_cmd_sender()
            .expect("model thread command sender");
        let mut serial_outputs = Vec::with_capacity(prompts.len());
        for (i, prompt) in prompts.iter().enumerate() {
            let res = run_sync_turn(
                &tx,
                user_msg(prompt),
                greedy_config(
                    &format!("serial-{i}"),
                    max_tokens,
                    &format!("serial-salt-{i}"),
                ),
            )
            .await;
            eprintln!(
                "  [serial {i}] tokens={} raw={:?}",
                res.num_tokens, res.raw_text
            );
            serial_outputs.push(res);
        }
        model
            .reset_caches()
            .await
            .expect("reset_caches between serial and batch");

        // 3. Concurrent batched execution: submit all 4 prompts simultaneously into the scheduler.
        let t_batch = Instant::now();
        let (r0, r1, r2, r3) = tokio::join!(
            run_sync_turn(
                &tx,
                user_msg(prompts[0]),
                greedy_config("batch-0", max_tokens, "batch-salt-0")
            ),
            run_sync_turn(
                &tx,
                user_msg(prompts[1]),
                greedy_config("batch-1", max_tokens, "batch-salt-1")
            ),
            run_sync_turn(
                &tx,
                user_msg(prompts[2]),
                greedy_config("batch-2", max_tokens, "batch-salt-2")
            ),
            run_sync_turn(
                &tx,
                user_msg(prompts[3]),
                greedy_config("batch-3", max_tokens, "batch-salt-3")
            ),
        );
        let batch_secs = t_batch.elapsed().as_secs_f64();
        let concurrent_outputs = [r0, r1, r2, r3];

        let stats = model.scheduler_stats().await.expect("scheduler_stats");
        eprintln!(
            "[inkling2_concurrent_batched_parity] 4 concurrent turns finished in {batch_secs:.2}s \
             (global_steps={}, max_batch_occupancy={}, buckets={})",
            stats.global_steps,
            stats.max_batch_occupancy,
            stats.decode_batch_occupancy_hist.len()
        );
        assert!(
            stats.max_batch_occupancy >= 2,
            "Expected concurrent batched decode width >= 2, got {}",
            stats.max_batch_occupancy
        );

        for (i, (ser, con)) in serial_outputs
            .iter()
            .zip(concurrent_outputs.iter())
            .enumerate()
        {
            eprintln!(
                "  [batch  {i}] tokens={} raw={:?}",
                con.num_tokens, con.raw_text
            );
            assert_eq!(
                con.raw_text, ser.raw_text,
                "Concurrent batched output diverged from serial on prompt {i}!"
            );
            assert_eq!(
                con.num_tokens, ser.num_tokens,
                "Concurrent token count diverged from serial on prompt {i}!"
            );
        }

        // 4. Verify direct `Inkling2SchedulerState` driving (unit-level check of preemption/release).
        drop(tx);
        model.dispose().await.expect("dispose");
        drop(model);

        // Quick check that `load_from_dir` + `Inkling2SchedulerState::new` works directly too.
        let inner = load_from_dir(&model_path)
            .await
            .expect("load_from_dir inner");
        let state = Inkling2SchedulerState::new(inner).expect("Inkling2SchedulerState::new");
        let _ = Duration::from_millis(1);
        drop(state);
    }

    // =========================================================================
    // Fast Synthetic Metal Tests: Option 4 Exclusive-Turn On-Demand KV Reclaim
    // =========================================================================

    fn exclusive_dflash2_config(owner: &str, max_tokens: i32, salt: &str) -> ChatConfig {
        ChatConfig {
            max_new_tokens: Some(max_tokens),
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            repetition_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            enable_mtp: Some(true),
            reasoning_effort: Some("none".to_string()),
            reuse_cache: Some(true),
            cache_salt: Some(salt.to_string()),
            cache_owner_id: Some(owner.to_string()),
            ..ChatConfig::default()
        }
    }

    fn drive_scheduler_cmd(
        sched: &mut Inkling2SchedulerState,
        tx: &mpsc::UnboundedSender<Inkling2Cmd>,
        rx: &mut mpsc::UnboundedReceiver<Inkling2Cmd>,
        cmd: ChatCmd,
        mut done_rx: tokio::sync::oneshot::Receiver<napi::bindgen_prelude::Result<ChatResult>>,
    ) -> napi::bindgen_prelude::Result<ChatResult> {
        tx.send(Inkling2Cmd::Chat(Box::new(cmd)))
            .expect("send ChatCmd");
        loop {
            match done_rx.try_recv() {
                Ok(res) => return res,
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                    let _ = sched.drive(rx);
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    panic!("scheduler reply channel closed unexpectedly");
                }
            }
        }
    }

    fn send_session_start(
        sched: &mut Inkling2SchedulerState,
        tx: &mpsc::UnboundedSender<Inkling2Cmd>,
        rx: &mut mpsc::UnboundedReceiver<Inkling2Cmd>,
        messages: Vec<ChatMessage>,
        config: ChatConfig,
    ) -> napi::bindgen_prelude::Result<ChatResult> {
        let (reply, done_rx) = tokio::sync::oneshot::channel();
        drive_scheduler_cmd(
            sched,
            tx,
            rx,
            ChatCmd::SessionStart {
                messages,
                config,
                reply,
                cancelled: Arc::new(AtomicBool::new(false)),
            },
            done_rx,
        )
    }

    fn send_session_continue(
        sched: &mut Inkling2SchedulerState,
        tx: &mpsc::UnboundedSender<Inkling2Cmd>,
        rx: &mut mpsc::UnboundedReceiver<Inkling2Cmd>,
        messages: Vec<ChatMessage>,
        config: ChatConfig,
    ) -> napi::bindgen_prelude::Result<ChatResult> {
        let (reply, done_rx) = tokio::sync::oneshot::channel();
        drive_scheduler_cmd(
            sched,
            tx,
            rx,
            ChatCmd::SessionContinue {
                messages,
                config,
                reply,
                cancelled: Arc::new(AtomicBool::new(false)),
            },
            done_rx,
        )
    }

    /// Test (1): Capped pool + `StateStore` marks reclaim end-to-end.
    ///
    /// Owner A fills the entire 2-block (64-token) Global pool and arms BOTH its live block table
    /// AND a `StateStore` `Ordinary` mark (block 0 `[0..32]`). Owner B then runs an exclusive
    /// greedy DFlash2 `SessionStart` via `Inkling2SchedulerState`, which must reclaim BOTH Owner A's
    /// live table AND Owner A's `StateStore` mark so decode + verify-tree finish cleanly.
    #[test]
    fn exclusive_reclaim_capped_pool_and_statestore_marks_end_to_end() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let inner = build_synthetic_dflash2_inner(64, None);
        let cfg_a = exclusive_dflash2_config("owner-a", 8, "salt-a");
        let params_a = mlx_core::engine::backend::ChatBackend::resolve_params(&inner, &cfg_a);
        assert!(
            mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::speculative_turn_requires_exclusive_lane(
                &inner,
                &params_a
            ),
            "greedy DFlash2 turn must route to the exclusive barrier lane"
        );

        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        // 1. Owner A runs Turn 1 (~39 prompt tokens + 8 generated = 47 tokens -> fills all 2 blocks).
        let res_a = send_session_start(&mut sched, &tx, &mut rx, user_msg("alpha1"), cfg_a)
            .expect("Owner A SessionStart must succeed");
        assert_eq!(res_a.num_tokens, 8);
        let seq_a = *sched
            .owner_sequences
            .get("owner-a")
            .expect("owner-a seq assigned");
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(!rt.exclusive_turn_active, "flag must reset after barrier");
            assert!(rt.coordinator.is_live_all(seq_a));
            let tel = rt.coordinator.full_adapter().block_telemetry().unwrap();
            assert_eq!(tel.max_total_blocks, 2);
            assert_eq!(tel.free_blocks, 0, "Owner A must fill the 2-block pool");
            assert!(
                rt.state_store.store.entries().count() >= 1,
                "Owner A turn >= 32 tokens must arm StateStore"
            );
            assert!(
                rt.coordinator
                    .full_adapter()
                    .turn_end_stamp(seq_a)
                    .is_some(),
                "Owner A must carry a turn-end recency stamp"
            );
        }

        // 2. Owner B runs an exclusive greedy DFlash2 turn needing all 2 blocks.
        let cfg_b = exclusive_dflash2_config("owner-b", 8, "salt-b");
        let res_b = send_session_start(&mut sched, &tx, &mut rx, user_msg("bravo2"), cfg_b)
            .expect("Owner B SessionStart must reclaim Owner A + StateStore mark and succeed");
        assert_eq!(res_b.num_tokens, 8);
        let seq_b = *sched
            .owner_sequences
            .get("owner-b")
            .expect("owner-b seq assigned");
        assert_ne!(seq_a, seq_b);
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(!rt.exclusive_turn_active, "flag must reset after barrier");
            assert!(rt.coordinator.is_live_all(seq_b), "Owner B must be live");
            assert!(
                !rt.coordinator.is_live_all(seq_a),
                "Owner A must have been reclaimed"
            );
            assert!(!rt.conv_states.contains_key(&seq_a));
            assert!(!sched.inner.dspark_turn_contexts.contains_key(&seq_a));
        }
    }

    /// Test (2): Unified `CacheRecency` stamp order.
    ///
    /// Owner A (older) and Owner C (newer) both sit idle in a 4-block (128-token) pool (2 blocks
    /// each, 0 free blocks). Owner B needs 2 blocks (1 owner's worth): Owner A must be reclaimed
    /// while Owner C is preserved live with its original KV block intact.
    #[test]
    fn exclusive_reclaim_respects_unified_cache_recency_order() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let inner = build_synthetic_dflash2_inner(128, None);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let _ = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("alpha1"),
            exclusive_dflash2_config("owner-a", 8, "salt-a"),
        )
        .expect("Owner A");
        let _ = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("gamma3"),
            exclusive_dflash2_config("owner-c", 8, "salt-c"),
        )
        .expect("Owner C");

        let seq_a = *sched.owner_sequences.get("owner-a").expect("seq_a");
        let seq_c = *sched.owner_sequences.get("owner-c").expect("seq_c");
        let owner_c_block0 = {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            let full = rt.coordinator.full_adapter();
            let stamp_a = full.turn_end_stamp(seq_a).expect("stamp_a");
            let stamp_c = full.turn_end_stamp(seq_c).expect("stamp_c");
            assert!(stamp_a < stamp_c, "Owner A must be older than Owner C");
            let tel = full.block_telemetry().unwrap();
            assert_eq!(tel.max_total_blocks, 4);
            assert_eq!(tel.free_blocks, 0, "Owner A + Owner C fill 4 blocks");
            full.block_table_for(seq_c).unwrap().blocks()[0].block_id
        };

        let res_b = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("bravo2"),
            exclusive_dflash2_config("owner-b", 8, "salt-b"),
        )
        .expect("Owner B must reclaim oldest idle owner (A) and succeed");
        assert_eq!(res_b.num_tokens, 8);

        let seq_b = *sched.owner_sequences.get("owner-b").expect("seq_b");
        let rt = sched.inner.paged.as_ref().expect("paged runtime");
        assert!(rt.coordinator.is_live_all(seq_b), "Owner B must be live");
        assert!(
            !rt.coordinator.is_live_all(seq_a),
            "Older idle Owner A must be reclaimed"
        );
        assert!(
            rt.coordinator.is_live_all(seq_c),
            "Newer idle Owner C must be preserved live"
        );
        assert_eq!(
            rt.coordinator
                .full_adapter()
                .block_table_for(seq_c)
                .unwrap()
                .blocks()[0]
                .block_id,
            owner_c_block0,
            "Owner C's live KV block must remain untouched"
        );
    }

    /// Test (3): Self-preservation on `SessionContinue`.
    ///
    /// Owner A (older) and Owner C (newer) fill a 4-block (128-token) pool. Owner A then sends
    /// `SessionContinue` extending its live prefix into a 3rd block: Owner A must NEVER reclaim
    /// itself, must keep its live prefix (identical block 0 ID), and must reclaim only Owner C.
    #[test]
    fn exclusive_reclaim_preserves_active_owner_on_session_continue() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        // Bias lm_head to emit `<|message_user|>` so Turn 2 `[user(msg1), user(msg2)]` strictly
        // extends Turn 1's `[prompt1 + <|message_user|>]` recorded tokens (`can_continue_all == true`).
        let tok = build_synthetic_inkling2_tokenizer();
        let msg_user_id = tok
            .inner()
            .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
            .expect("MESSAGE_USER id");
        let inner = build_synthetic_dflash2_inner(128, Some(msg_user_id));
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        // Route AR turns through the exclusive barrier lane so `continue_turn_all_exclusive` runs
        // directly on `SessionContinue` without DSpark draft-context length-exit mismatch.
        sched.serve_whole_turns();
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let mut cfg_a = exclusive_dflash2_config("owner-a", 1, "salt-a");
        cfg_a.enable_mtp = Some(false);
        let mut cfg_c = exclusive_dflash2_config("owner-c", 1, "salt-c");
        cfg_c.enable_mtp = Some(false);

        let _ = send_session_start(&mut sched, &tx, &mut rx, user_msg("alpha1"), cfg_a.clone())
            .expect("Owner A Turn 1");
        let _ = send_session_start(&mut sched, &tx, &mut rx, user_msg("gamma3"), cfg_c)
            .expect("Owner C Turn 1");

        let seq_a = *sched.owner_sequences.get("owner-a").expect("seq_a");
        let seq_c = *sched.owner_sequences.get("owner-c").expect("seq_c");
        let (owner_a_block0, owner_a_turn1_len) = {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            let full = rt.coordinator.full_adapter();
            assert_eq!(full.block_telemetry().unwrap().free_blocks, 0);
            assert!(rt.coordinator.is_live_all(seq_a));
            assert!(rt.coordinator.is_live_all(seq_c));
            (
                full.block_table_for(seq_a).unwrap().blocks()[0].block_id,
                rt.coordinator.request_token_count_all(seq_a).unwrap(),
            )
        };

        // Turn 2 extends Owner A's live prefix past 64 tokens (requiring a 3rd block -> must
        // reclaim idle Owner C while preserving Owner A's live block 0!).
        let mut turn2_msgs = user_msg("alpha1");
        turn2_msgs.extend(user_msg("extension-crossing-third-block-0123456789"));
        cfg_a.max_new_tokens = Some(4);
        let res_a2 = send_session_continue(&mut sched, &tx, &mut rx, turn2_msgs, cfg_a)
            .expect("Owner A SessionContinue must preserve self and reclaim Owner C");
        assert_eq!(res_a2.num_tokens, 4);

        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(rt.coordinator.is_live_all(seq_a), "Owner A must stay live");
            assert!(
                !rt.coordinator.is_live_all(seq_c),
                "Idle Owner C must be reclaimed"
            );
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_table_for(seq_a)
                    .unwrap()
                    .blocks()[0]
                    .block_id,
                owner_a_block0,
                "Owner A must keep its live prefix block 0 without cold reset"
            );
            assert!(
                rt.coordinator.request_token_count_all(seq_a).unwrap() > owner_a_turn1_len + 32,
                "Owner A must have extended into block 2"
            );
        }

        // Verify `ResetCaches` barrier clears owner tables & `owner_last_used` cleanly.
        let (rep_reset, mut rx_reset) = tokio::sync::oneshot::channel();
        tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::ResetCaches {
            reply: rep_reset,
        })))
        .expect("send ResetCaches");
        loop {
            match rx_reset.try_recv() {
                Ok(res) => {
                    res.expect("ResetCaches succeeded");
                    break;
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                    let _ = sched.drive(&mut rx);
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    panic!("ResetCaches reply closed");
                }
            }
        }
        assert!(sched.owner_sequences.is_empty());
        assert!(sched.owner_states.is_empty());
    }

    /// Test (4): Post-reclaim `SessionContinue` succeeds via cold rebuild.
    ///
    /// After Owner A's KV is reclaimed by Owner B in a capped 2-block pool, Owner A sends an
    /// exclusive greedy DFlash2 `SessionContinue`. With `has_live_session` checking
    /// `!cached_token_history.is_empty()`, Owner A must cold-rebuild cleanly instead of failing
    /// with `"requires an initialized session"`.
    #[test]
    fn exclusive_reclaim_post_reclaim_session_continue_cold_rebuilds() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let inner = build_synthetic_dflash2_inner(64, None);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let res_a1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("alpha1"),
            exclusive_dflash2_config("owner-a", 4, "salt-a"),
        )
        .expect("Owner A Turn 1");
        assert_eq!(res_a1.num_tokens, 4);
        let seq_a = *sched.owner_sequences.get("owner-a").expect("seq_a");

        // Owner B reclaims Owner A completely in the 2-block pool.
        let res_b = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("bravo2"),
            exclusive_dflash2_config("owner-b", 4, "salt-b"),
        )
        .expect("Owner B Turn 1");
        assert_eq!(res_b.num_tokens, 4);
        let seq_b = *sched.owner_sequences.get("owner-b").expect("seq_b");
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(
                !rt.coordinator.is_live_all(seq_a),
                "Owner A KV must have been reclaimed by Owner B"
            );
            assert!(
                sched.owner_sequences.contains_key("owner-a"),
                "Owner A logical session handle must remain registered"
            );
        }

        // Owner A sends exclusive greedy DFlash2 `SessionContinue` -> must cold-rebuild cleanly!
        let mut continue_msgs = user_msg("alpha1");
        continue_msgs.extend(user_msg("ok"));
        let res_a2 = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            continue_msgs,
            exclusive_dflash2_config("owner-a", 4, "salt-a"),
        )
        .expect("Post-reclaim SessionContinue must cold-rebuild instead of failing");
        assert_eq!(res_a2.num_tokens, 4);

        let rt = sched.inner.paged.as_ref().expect("paged runtime");
        assert!(rt.coordinator.is_live_all(seq_a), "Owner A is live again");
        assert!(
            !rt.coordinator.is_live_all(seq_b),
            "Owner B was reclaimed for Owner A's cold rebuild"
        );
    }

    /// Test (5): Over-context fail-fast WITHOUT evicting idle owners.
    ///
    /// A prompt exceeding `max_capacity_tokens` (64 tokens) must fail immediately with
    /// `context_length_exceeded` while leaving idle Owner A (live KV + ShortConv + DFlash2 draft
    /// context + `StateStore` mark) completely untouched.
    #[test]
    fn exclusive_reclaim_over_context_fails_fast_without_evicting_idle_owner() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let inner = build_synthetic_dflash2_inner(64, None);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let res_a = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("alpha1"),
            exclusive_dflash2_config("owner-a", 4, "salt-a"),
        )
        .expect("Owner A Turn 1");
        assert_eq!(res_a.num_tokens, 4);
        let seq_a = *sched.owner_sequences.get("owner-a").expect("seq_a");
        let (owner_a_block0, store_entries_before) = {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            (
                rt.coordinator
                    .full_adapter()
                    .block_table_for(seq_a)
                    .unwrap()
                    .blocks()[0]
                    .block_id,
                rt.state_store.store.entries().count(),
            )
        };
        assert!(store_entries_before >= 1);

        // Over-context prompt: 60 user chars + ~33 framing tokens = ~93 tokens > 64 capacity.
        let over_context_prompt = "x".repeat(60);
        let err = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg(&over_context_prompt),
            exclusive_dflash2_config("owner-b", 4, "salt-b"),
        )
        .expect_err("over-context prompt must fail fast");
        assert!(
            err.reason.contains("context_length_exceeded"),
            "expected context_length_exceeded, got: {}",
            err.reason
        );

        // Owner A must remain 100% intact (zero idle owners or StateStore entries evicted!).
        let rt = sched.inner.paged.as_ref().expect("paged runtime");
        assert!(!rt.exclusive_turn_active, "flag must reset after failure");
        assert!(
            rt.coordinator.is_live_all(seq_a),
            "idle Owner A must NOT be evicted on over-context error"
        );
        assert_eq!(
            rt.coordinator
                .full_adapter()
                .block_table_for(seq_a)
                .unwrap()
                .blocks()[0]
                .block_id,
            owner_a_block0
        );
        assert!(rt.conv_states.contains_key(&seq_a));
        assert!(sched.inner.dspark_turn_contexts.contains_key(&seq_a));
        assert_eq!(rt.state_store.store.entries().count(), store_entries_before);
    }

    /// Test (6): Ownerless `seq_id = 0` is NEVER evicted by named exclusive-turn pressure.
    ///
    /// Ownerless `SessionStart` (`cache_owner_id: None`) runs on reserved `seq_id = 0` first
    /// (carrying an older recency stamp than Named Owner A). Named Owner A fills the remaining
    /// pool capacity on `seq_id = 1`, then Named Owner B arrives under pressure and must reclaim
    /// Named Owner A without touching `seq_id = 0`. Ownerless `SessionContinue` then succeeds
    /// cleanly without failing with `"requires an initialized session"`.
    #[test]
    fn exclusive_reclaim_preserves_ownerless_seq_zero_across_named_pressure() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let inner = build_synthetic_dflash2_inner(128, None);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let mut cfg_ownerless = exclusive_dflash2_config("unused", 4, "salt-ownerless");
        cfg_ownerless.cache_owner_id = None;

        // 1. Ownerless SessionStart runs on seq_id = 0 (2 Global blocks, older stamp).
        let res_0 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("alpha0"),
            cfg_ownerless.clone(),
        )
        .expect("Ownerless SessionStart must succeed");
        assert_eq!(res_0.num_tokens, 4);
        let (seq0_block0, stamp_0) = {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            let full = rt.coordinator.full_adapter();
            assert!(rt.coordinator.is_live_all(0), "seq_id = 0 must be live");
            assert!(rt.conv_states.contains_key(&0));
            (
                full.block_table_for(0).unwrap().blocks()[0].block_id,
                full.turn_end_stamp(0).expect("seq_id = 0 stamp"),
            )
        };

        // 2. Named Owner A runs on seq_id >= 1 and fills the remaining 2 blocks (4/4 full).
        let res_a = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("alpha1"),
            exclusive_dflash2_config("owner-a", 4, "salt-a"),
        )
        .expect("Owner A SessionStart must succeed");
        assert_eq!(res_a.num_tokens, 4);
        let seq_a = *sched.owner_sequences.get("owner-a").expect("seq_a");
        assert!(seq_a >= 1, "named owners must allocate seq_id >= 1");
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            let full = rt.coordinator.full_adapter();
            let stamp_a = full.turn_end_stamp(seq_a).expect("stamp_a");
            assert!(
                stamp_0 < stamp_a,
                "ownerless seq_id = 0 must be older than Named Owner A"
            );
            assert_eq!(
                full.block_telemetry().unwrap().free_blocks,
                0,
                "seq 0 + Owner A must fill the 4-block pool"
            );
        }

        // 3. Named Owner B arrives under pressure -> must reclaim Owner A (NOT older seq 0).
        let res_b = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("bravo2"),
            exclusive_dflash2_config("owner-b", 4, "salt-b"),
        )
        .expect("Owner B SessionStart must reclaim Owner A while preserving ownerless seq 0");
        assert_eq!(res_b.num_tokens, 4);
        let seq_b = *sched.owner_sequences.get("owner-b").expect("seq_b");
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            let full = rt.coordinator.full_adapter();
            assert!(
                rt.coordinator.is_live_all(0),
                "ownerless seq_id = 0 must stay live across named pressure"
            );
            assert!(rt.conv_states.contains_key(&0));
            assert_eq!(
                full.block_table_for(0).unwrap().blocks()[0].block_id,
                seq0_block0,
                "ownerless seq_id = 0 KV block 0 must remain untouched"
            );
            assert!(
                !rt.coordinator.is_live_all(seq_a),
                "Named Owner A must be reclaimed"
            );
            assert!(rt.coordinator.is_live_all(seq_b), "Owner B must be live");
        }

        // 4. Ownerless SessionContinue runs and succeeds cleanly (no "requires an initialized session").
        let mut cont_msgs = user_msg("alpha0");
        cont_msgs.extend(user_msg("ok"));
        let res_0_cont = send_session_continue(&mut sched, &tx, &mut rx, cont_msgs, cfg_ownerless)
            .expect("Ownerless SessionContinue must succeed after named pressure");
        assert_eq!(res_0_cont.num_tokens, 4);
        let rt = sched.inner.paged.as_ref().expect("paged runtime");
        assert!(rt.coordinator.is_live_all(0), "seq_id = 0 remains live");
    }

    /// Test (7): Bounded, cancellation-aware SSD reclaim wait.
    ///
    /// With a real temporary `StateDisk` SSD tier attached to a capped 2-block pool:
    /// 1. Owner A fills both blocks and arms a `StateStore` `Ordinary` entry pinning block 0.
    ///    Owner B triggers exclusive reclaim, spilling Owner A's state blob + Global KV chain
    ///    to SSD and waiting within the bounded budget until the write lands and unmarks block 0,
    ///    allowing Owner B to succeed cleanly.
    /// 2. Setting `turn_cancel` immediately short-circuits the bounded wait and moves pending
    ///    SSD entries into `skipped` without blocking.
    #[test]
    fn exclusive_reclaim_waits_for_pending_ssd_chain_write() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-excl-ssd-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).expect("create temp_root");
        let _temp_guard = TempDirGuard(temp_root.clone());

        let mut inner = build_synthetic_dflash2_inner(64, None);
        let disk_opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root),
        };
        assert!(
            inner.attach_state_disk(&disk_opts, || None).is_some(),
            "temporary StateDisk tier must attach"
        );

        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        // 1. Owner A fills the 2-block pool and publishes a StateStore entry pinning block 0.
        let res_a = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("alpha1"),
            exclusive_dflash2_config("owner-a", 8, "salt-a"),
        )
        .expect("Owner A SessionStart must succeed");
        assert_eq!(res_a.num_tokens, 8);
        let seq_a = *sched.owner_sequences.get("owner-a").expect("seq_a");
        let entry_a = {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(rt.state_store.disk.is_some());
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                0
            );
            assert!(
                rt.state_store.store.marks().next().is_some(),
                "Owner A must publish a StateStore entry with armed chain marks"
            );
            let entry_a = rt
                .state_store
                .store
                .entries()
                .next()
                .expect("Owner A must publish a StateStore entry");
            assert!(super::store_entry_marks_chain(entry_a));
            entry_a.id()
        };

        // 2. Owner B needs all 2 blocks -> spills Owner A's StateStore entry to SSD and waits
        //    for its state blob + Global KV chain write to land and unmark block 0.
        let res_b = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("bravo2"),
            exclusive_dflash2_config("owner-b", 8, "salt-b"),
        )
        .expect("Owner B must wait for Owner A's SSD chain write to land and succeed");
        assert_eq!(res_b.num_tokens, 8);
        let seq_b = *sched.owner_sequences.get("owner-b").expect("seq_b");
        let entry_b = {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(rt.coordinator.is_live_all(seq_b), "Owner B must be live");
            assert!(
                !rt.coordinator.is_live_all(seq_a),
                "Owner A must be reclaimed"
            );
            assert!(
                rt.state_store.disk_counters().offloads >= 1,
                "Owner A's StateStore entry must have spilled and landed on SSD"
            );
            let spilled_a = rt
                .state_store
                .store
                .get(entry_a)
                .expect("Owner A entry remains indexed on SSD after spill");
            assert!(spilled_a.ram().is_none(), "Owner A RAM copy was dropped");
            assert!(
                spilled_a.disk().is_some_and(|d| d.landed && !d.chain_owed),
                "Owner A SSD state + Global KV chain must have landed cleanly"
            );
            rt.state_store
                .store
                .entries()
                .find(|e| e.id() != entry_a && super::store_entry_marks_chain(e))
                .expect("Owner B must hold a marked StateStore entry")
                .id()
        };

        // 3. Cancellation must immediately short-circuit the bounded SSD wait.
        mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::release_scheduled_cache(
            &mut sched.inner,
            seq_b,
        )
        .expect("release seq_b so only pending SSD entry remains");
        sched.inner.paged.as_mut().unwrap().exclusive_turn_active = true;
        sched.inner.turn_cancel = Some(Arc::new(AtomicBool::new(true)));

        let mut reclaim_state = super::ExclusiveReclaimState::default();
        reclaim_state.push_pending_ssd(entry_b);
        let t0 = Instant::now();
        let progressed = sched.inner.try_reclaim_one_for_exclusive(
            99,
            super::ExclusiveReclaimScope::Any,
            &mut reclaim_state,
            None,
        );
        let elapsed = t0.elapsed();

        sched.inner.turn_cancel = None;
        sched.inner.paged.as_mut().unwrap().exclusive_turn_active = false;
        assert!(
            !progressed,
            "cancelled SSD wait must return false without reclaiming"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "cancelled SSD wait must short-circuit immediately, took {elapsed:?}"
        );
        assert!(reclaim_state.pending_ssd.is_empty());
        assert!(reclaim_state.skipped.contains(&entry_b));
        assert!(
            sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .get(entry_b)
                .is_some_and(super::store_entry_marks_chain),
            "cancelled wait must leave pending entry untouched"
        );

        let _ = sched
            .inner
            .close_state_disk(Instant::now() + Duration::from_secs(5));
    }

    /// Test (8): Group-targeted `SlidingOnly` reclaim preserves Global `StateStore` checkpoints
    /// and borrows `&Inkling2StateAnchor` across SWA restore retries without deep-copying.
    #[test]
    fn exclusive_reclaim_sliding_pressure_preserves_global_checkpoints() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        // 8 Global blocks (256 tokens), while SWA (window=64, block_size=32, max_chunk=32) has a
        // tighter fixed pool so SWA exhausts while Global still has free blocks.
        let inner = build_synthetic_dflash2_inner(256, None);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let cfg_a = exclusive_dflash2_config("owner-a", 4, "salt-a");
        let cfg_c = exclusive_dflash2_config("owner-c", 4, "salt-c");
        let hit_salt =
            mlx_core::engine::backend::ChatBackend::resolve_params(&sched.inner, &cfg_a).cache_salt;
        let cp_salt =
            mlx_core::engine::backend::ChatBackend::resolve_params(&sched.inner, &cfg_c).cache_salt;

        let _ = send_session_start(&mut sched, &tx, &mut rx, user_msg("alpha1"), cfg_a)
            .expect("Owner A");
        let _ = send_session_start(&mut sched, &tx, &mut rx, user_msg("gamma3"), cfg_c)
            .expect("Owner C");
        let seq_a = *sched.owner_sequences.get("owner-a").expect("seq_a");
        let seq_c = *sched.owner_sequences.get("owner-c").expect("seq_c");

        let (tokens_a, cp_id) = {
            let rt = sched.inner.paged.as_mut().expect("paged runtime");
            let tokens_a = rt
                .coordinator
                .full_adapter()
                .request_tokens_for(seq_a)
                .expect("seq_a tokens")
                .to_vec();
            let ord_a_id = rt
                .state_store
                .store
                .entries()
                .next()
                .expect("Owner A turn must have captured an Ordinary StateStore entry")
                .id();
            // Owner C's SessionStart also published an Ordinary entry at (seq_c, cp_salt).
            // Evict that Ordinary entry so re-capturing seq_c at depth 32 inserts a genuine
            // `StateClass::Checkpoint` entry marking Global KV.
            let stale_c_ids: Vec<_> = rt
                .state_store
                .store
                .entries()
                .filter(|e| e.id() != ord_a_id)
                .map(|e| e.id())
                .collect();
            for stale_id in stale_c_ids {
                let _ = rt.state_store.reclaim_entry(&rt.coordinator, stale_id);
            }

            let tokens_c = rt
                .coordinator
                .full_adapter()
                .request_tokens_for(seq_c)
                .expect("seq_c tokens")
                .to_vec();
            let conv_c = rt.conv_states.get(&seq_c).expect("seq_c conv").clone();
            let cp_id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv_c,
                    seq_c,
                    &tokens_c,
                    32,
                    cp_salt,
                    super::StateClass::Checkpoint,
                    None,
                )
                .expect("capture unrelated Checkpoint")
                .expect("Checkpoint entry id");

            // Ensure SWA has 0 free blocks while Global still has >= 2 free blocks.
            let swa_free = rt
                .coordinator
                .sliding_adapter()
                .expect("sliding adapter")
                .block_telemetry()
                .unwrap()
                .free_blocks;
            if swa_free > 0 {
                let seq_fill = 50u32;
                let fill_tokens: Vec<u32> = (100..100 + swa_free * 32).collect();
                rt.coordinator
                    .reset_scheduled_request(seq_fill)
                    .expect("reset filler");
                rt.coordinator
                    .record_tokens_all(seq_fill, &fill_tokens)
                    .expect("fill remaining SWA blocks");
                rt.coordinator
                    .finalize_keep_live_all(seq_fill, &[], 0xF111)
                    .expect("stamp filler newer than seq_a");
            }
            let full_free = rt
                .coordinator
                .full_adapter()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            let swa_free_after = rt
                .coordinator
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            assert!(
                full_free >= 2,
                "Global must still have free blocks, got {full_free}"
            );
            assert_eq!(swa_free_after, 0, "SWA pool must be full");
            assert!(
                rt.state_store
                    .store
                    .get(cp_id)
                    .is_some_and(|e| e.checkpoint() && super::store_entry_marks_chain(e)),
                "unrelated Checkpoint must be present and marking Global KV"
            );
            assert_eq!(
                super::exclusive_reclaim_scope_for_total(rt, seq_c, 96),
                super::ExclusiveReclaimScope::SlidingOnly,
                "SWA-only shortfall with free Global blocks must select SlidingOnly"
            );
            (tokens_a, cp_id)
        };

        // End-to-end SWA restore retry via `prepare_prefix_sync` -> `install_state_hit_sync`:
        // Global restore succeeds immediately; SWA restore hits pool exhaustion, reclaims
        // oldest idle SWA owner `seq_a` under `SlidingOnly`, retries with borrowed `&anchor`,
        // and leaves the unrelated Global `StateClass::Checkpoint` completely untouched!
        let seq_b = 99u32;
        let mut query_tokens = tokens_a[..32].to_vec();
        query_tokens.extend_from_slice(&[10, 11, 12, 13]);
        sched.inner.paged.as_mut().unwrap().exclusive_turn_active = true;
        let prefix = sched
            .inner
            .prepare_prefix_sync(seq_b, &query_tokens, true, hit_salt)
            .expect("SWA restore under SlidingOnly pressure must succeed");
        sched.inner.paged.as_mut().unwrap().exclusive_turn_active = false;

        assert_eq!(
            prefix.effective_cached_prefix_len, 32,
            "StateStore hit must restore cleanly at depth 32 instead of falling back to cold"
        );
        let rt = sched.inner.paged.as_ref().expect("paged runtime");
        assert!(
            rt.state_store.store.get(cp_id).is_some(),
            "unrelated Global StateClass::Checkpoint must be preserved under SlidingOnly pressure"
        );
        let swa_live = rt.coordinator.sliding_adapter().unwrap().live_seq_ids();
        assert!(
            !swa_live.contains(&seq_a),
            "oldest idle owner holding SWA blocks (seq_a) must have been reclaimed"
        );
        assert!(
            swa_live.contains(&seq_b),
            "restored sequence seq_b must now hold SWA blocks"
        );
    }

    // =========================================================================
    // Fast Synthetic Metal Tests: Live 4-bit DraftContextWindow Capture & Restore
    // Across Scheduled DFlash2, Exclusive DFlash2 + Verify Tree, AR, & SSD
    // =========================================================================

    fn two_user_msgs(first: &str, second: &str) -> Vec<ChatMessage> {
        let mut msgs = user_msg(first);
        msgs.extend(user_msg(second));
        msgs
    }

    fn scheduled_sampled_dflash2_config(owner: &str, max_tokens: i32, salt: &str) -> ChatConfig {
        ChatConfig {
            max_new_tokens: Some(max_tokens),
            temperature: Some(0.8),
            top_p: Some(1.0),
            top_k: Some(8),
            repetition_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            enable_mtp: Some(true),
            // `mtp_depth < DFLASH2_DRAFT_PROPOSALS (7)` keeps scheduled-lane tests on the
            // scheduled DFlash2 verifier instead of routing solo sampled turns to VerifyTree.
            mtp_depth: Some(4),
            reasoning_effort: Some("none".to_string()),
            reuse_cache: Some(true),
            cache_salt: Some(salt.to_string()),
            cache_owner_id: Some(owner.to_string()),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..ChatConfig::default()
        }
    }

    fn scheduled_greedy_dflash2_config(owner: &str, max_tokens: i32, salt: &str) -> ChatConfig {
        ChatConfig {
            max_new_tokens: Some(max_tokens),
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: Some(0),
            repetition_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            enable_mtp: Some(true),
            // `mtp_depth < DFLASH2_DRAFT_PROPOSALS (7)` keeps greedy turns on the
            // scheduled DFlash2 verifier instead of routing to the exclusive verify tree.
            mtp_depth: Some(4),
            reasoning_effort: Some("none".to_string()),
            reuse_cache: Some(true),
            cache_salt: Some(salt.to_string()),
            cache_owner_id: Some(owner.to_string()),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            ..ChatConfig::default()
        }
    }

    fn send_reset_caches(
        sched: &mut Inkling2SchedulerState,
        tx: &mpsc::UnboundedSender<Inkling2Cmd>,
        rx: &mut mpsc::UnboundedReceiver<Inkling2Cmd>,
    ) {
        let (rep, mut done_rx) = tokio::sync::oneshot::channel();
        tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::ResetCaches {
            reply: rep,
        })))
        .expect("send ResetCaches");
        loop {
            match done_rx.try_recv() {
                Ok(res) => {
                    res.expect("ResetCaches succeeded");
                    return;
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                    let _ = sched.drive(rx);
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    panic!("ResetCaches reply closed");
                }
            }
        }
    }

    /// Test (9): Scheduled sampled (and greedy) DFlash2 `SessionStart` follow-up via RAM
    /// `StateStore` hit restores `DFlash2ContextCache` from the captured 4-bit
    /// `PackedDraftWindow` and keeps DFlash2 speculation ON (no AR fallback!).
    #[test]
    fn dflash2_scheduled_session_start_ram_hit_keeps_speculation_on() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        // `draft_sliding_window = 128` > Turn 2 `suffix_len` so restore MUST project from
        // `PackedDraftWindow::to_window()` (not the `suffix >= sliding_window` skip!).
        let inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 2);
        let cfg_sampled = scheduled_sampled_dflash2_config("sched-ram", 10, "salt-sched-ram");
        let params_sampled =
            mlx_core::engine::backend::ChatBackend::resolve_params(&inner, &cfg_sampled);
        assert!(
            !mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::speculative_turn_requires_exclusive_lane(
                &inner,
                &params_sampled
            ),
            "sampled DFlash2 turn must stay on the scheduled lane"
        );
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let shared_prompt = "alpha1-shared-prefix-0123456789abcdef0123456789";

        // Part A: Sampled scheduled SessionStart Turn 1 -> Turn 2 SessionStart RAM StateStore hit.
        let res1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg(shared_prompt),
            cfg_sampled.clone(),
        )
        .expect("Turn 1 sampled SessionStart");
        assert_eq!(res1.num_tokens, 10);
        let waves_t1 = sched.inner.scheduled_dspark.total_verify_waves;
        assert!(
            waves_t1 > 0,
            "Turn 1 must run scheduled DFlash2 verify waves"
        );
        assert!(
            sched.inner.scheduled_dspark.lane_decode_limit.is_none(),
            "lane decode limit must be released once no speculative lane is active"
        );
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(
                rt.state_store
                    .store
                    .entries()
                    .any(|e| e.ram().is_some_and(|a| a.draft_window.is_some())),
                "Turn 1 must capture a complete 4-bit PackedDraftWindow in StateStore"
            );
        }

        let res2 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            cfg_sampled,
        )
        .expect("Turn 2 sampled SessionStart follow-up");
        assert_eq!(res2.num_tokens, 10);
        assert!(
            res2.cached_tokens >= 32,
            "Turn 2 SessionStart must hit RAM StateStore prefix, got cached_tokens={}",
            res2.cached_tokens
        );
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > waves_t1,
            "Turn 2 SessionStart after RAM StateStore hit must keep DFlash2 speculation ON (waves stayed {waves_t1})"
        );
        assert!(sched.inner.scheduled_dspark.lane_decode_limit.is_none());

        // Part B: Greedy scheduled DFlash2 (`mtp_depth = 4`) exact token parity vs cold.
        send_reset_caches(&mut sched, &tx, &mut rx);
        let cfg_cold = scheduled_greedy_dflash2_config("sched-cold", 10, "salt-greedy-cold");
        let cold_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            cfg_cold,
        )
        .expect("Cold greedy scheduled baseline");
        assert_eq!(cold_res.cached_tokens, 0);
        send_reset_caches(&mut sched, &tx, &mut rx);

        let cfg_greedy = scheduled_greedy_dflash2_config("sched-greedy", 10, "salt-greedy-hit");
        let _ = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg(shared_prompt),
            cfg_greedy.clone(),
        )
        .expect("Greedy scheduled Turn 1");
        let waves_g1 = sched.inner.scheduled_dspark.total_verify_waves;
        let cached_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            cfg_greedy,
        )
        .expect("Greedy scheduled Turn 2 RAM hit");
        assert!(
            cached_res.cached_tokens >= 32,
            "Greedy scheduled Turn 2 must hit cached prefix"
        );
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > waves_g1,
            "Greedy scheduled Turn 2 must keep DFlash2 speculation ON"
        );
        assert_eq!(
            cached_res.raw_text, cold_res.raw_text,
            "Greedy scheduled DFlash2 after RAM DraftContextWindow restore must match cold output"
        );
    }

    /// Test (10): Scheduled sampled DFlash2 `SessionContinue` live continuation preserves
    /// its parked live draft context (`park_scheduled_dspark`) and keeps DFlash2 ON without
    /// hitting `StateStore` or cold-rebuilding.
    #[test]
    fn dflash2_scheduled_session_continue_live_continuation_keeps_speculation_on() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let tok = build_synthetic_inkling2_tokenizer();
        let msg_user_id = tok
            .inner()
            .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
            .expect("MESSAGE_USER id");
        let inner = build_synthetic_dflash2_inner_with_window(256, Some(msg_user_id), 128, 2);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let mut cfg = scheduled_sampled_dflash2_config("sched-cont", 2, "salt-sched-cont");
        // `top_k = 1` deterministically picks the biased `MESSAGE_USER` token while
        // `temperature = 0.8` keeps the turn on the scheduled sampled DFlash2 lane.
        cfg.top_k = Some(1);

        let res1 = send_session_start(&mut sched, &tx, &mut rx, user_msg("alpha1"), cfg.clone())
            .expect("Turn 1 scheduled sampled SessionStart");
        assert_eq!(res1.num_tokens, 2);
        let seq_id = *sched.owner_sequences.get("sched-cont").expect("seq_id");
        let waves_t1 = sched.inner.scheduled_dspark.total_verify_waves;
        assert!(
            waves_t1 > 0,
            "Turn 1 must execute scheduled DFlash2 verify waves"
        );
        assert!(
            sched.inner.dspark_turn_contexts.contains_key(&seq_id),
            "Clean scheduled turn close must park live draft context into dspark_turn_contexts"
        );
        assert!(sched.inner.scheduled_dspark.seq_lanes.is_empty());
        assert!(sched.inner.scheduled_dspark.lane_decode_limit.is_none());

        let (block0_before, recorded_t1, ram_hits_before) = {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            let full = rt.coordinator.full_adapter();
            (
                full.block_table_for(seq_id).unwrap().blocks()[0].block_id,
                rt.coordinator.request_token_count_all(seq_id).unwrap(),
                rt.state_store.disk_counters().ram_hits,
            )
        };
        assert_eq!(
            sched
                .inner
                .dspark_turn_contexts
                .get(&seq_id)
                .unwrap()
                .committed_len() as u32,
            recorded_t1,
            "Parked draft context cursor must match Turn 1 recorded KV length"
        );

        // Turn 2 SessionContinue strictly extends `[prompt1, MESSAGE_USER]` live!
        cfg.max_new_tokens = Some(8);
        let res2 = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs("alpha1", "next-turn"),
            cfg,
        )
        .expect("Turn 2 scheduled sampled SessionContinue");
        assert_eq!(res2.num_tokens, 8);
        assert_eq!(
            res2.cached_tokens, recorded_t1,
            "SessionContinue must reuse the exact live Turn 1 frontier"
        );
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > waves_t1,
            "SessionContinue must keep scheduled DFlash2 speculation ON via parked context"
        );
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_table_for(seq_id)
                    .unwrap()
                    .blocks()[0]
                    .block_id,
                block0_before,
                "Live continuation must preserve block 0 without StateStore restore or rebuild"
            );
            assert_eq!(
                rt.state_store.disk_counters().ram_hits,
                ram_hits_before,
                "Live continuation must not fall back to StateStore restore"
            );
        }
    }

    /// Test (11): Scheduled sampled DFlash2 SSD `StateStore` hit restores both the 8-layer
    /// Global KV chain and Span 2 4-bit `PackedDraftWindow` from SSD and keeps DFlash2 ON!
    #[test]
    fn dflash2_scheduled_ssd_statestore_hit_keeps_speculation_on() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        struct WriteBehindOverrideGuard;
        impl Drop for WriteBehindOverrideGuard {
            fn drop(&mut self) {
                mlx_core::models::inkling2::state_disk::WRITE_BEHIND_MIN_TOKENS_OVERRIDE
                    .with(|c| c.set(None));
                mlx_core::models::inkling2::state_disk::WRITE_BEHIND_DELAY_OVERRIDE
                    .with(|c| c.set(None));
            }
        }
        mlx_core::models::inkling2::state_disk::WRITE_BEHIND_MIN_TOKENS_OVERRIDE
            .with(|c| c.set(Some(32)));
        mlx_core::models::inkling2::state_disk::WRITE_BEHIND_DELAY_OVERRIDE
            .with(|c| c.set(Some(0.0)));
        let _wb_guard = WriteBehindOverrideGuard;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-dflash2-sched-ssd-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).expect("create temp_root");
        let _temp_guard = TempDirGuard(temp_root.clone());

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 2);
        let disk_opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root),
        };
        assert!(
            inner.attach_state_disk(&disk_opts, || None).is_some(),
            "temporary StateDisk tier must attach"
        );

        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();
        let shared_prompt = "alpha1-shared-prefix-0123456789abcdef0123456789";
        let cfg = scheduled_sampled_dflash2_config("sched-ssd", 10, "salt-sched-ssd");

        let res1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg(shared_prompt),
            cfg.clone(),
        )
        .expect("Turn 1 scheduled sampled SessionStart");
        assert_eq!(res1.num_tokens, 10);
        let waves_t1 = sched.inner.scheduled_dspark.total_verify_waves;
        assert!(waves_t1 > 0);
        let seq1 = *sched.owner_sequences.get("sched-ssd").expect("seq1");

        // Flush StateStore entry (with Span 2 PackedDraftWindow) to SSD, drop RAM copy,
        // and evict all hot KV blocks so Turn 2 MUST restore from SSD!
        mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::release_scheduled_cache(
            &mut sched.inner,
            seq1,
        )
        .expect("release seq1");
        {
            let rt = sched.inner.paged.as_mut().expect("paged runtime");
            let flushed = rt
                .state_store
                .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10));
            assert!(flushed, "StateDisk flush_to_disk must complete");
            assert!(
                rt.state_store.disk_counters().offloads >= 1,
                "Turn 1 state must offload to SSD"
            );
            rt.state_store.drop_all_ram_keeping_disk();
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .evict_all_hot_blocks_without_suppress()
                .expect("evict hot KV");
            rt.conv_states.clear();
            rt.block_boundary_conv.clear();
            rt.draft_windows.clear();
            rt.block_boundary_draft_window.clear();
            sched.inner.dspark_turn_contexts.clear();
        }

        let res2 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            cfg,
        )
        .expect("Turn 2 scheduled SSD StateStore hit");
        assert_eq!(res2.num_tokens, 10);
        assert!(
            res2.cached_tokens >= 32,
            "Turn 2 must hit SSD StateStore prefix, got cached_tokens={}",
            res2.cached_tokens
        );
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > waves_t1,
            "Turn 2 after SSD StateStore restore must keep DFlash2 speculation ON"
        );
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(
                rt.state_store.disk_counters().ssd_hits >= 1,
                "Turn 2 must read StateDisk blob (including 4-bit PackedDraftWindow) from SSD"
            );
        }

        let _ = sched
            .inner
            .close_state_disk(Instant::now() + Duration::from_secs(5));
    }

    /// Test (12): Exclusive greedy DFlash2 + Verify Tree `SessionStart` follow-up hits
    /// BOTH RAM and SSD `StateStore` entries WITHOUT cold re-prefill from 0, and matches
    /// cold greedy output token-for-token!
    #[test]
    fn dflash2_exclusive_greedy_session_start_ram_and_ssd_hits_avoid_cold_reprefill() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        struct WriteBehindOverrideGuard;
        impl Drop for WriteBehindOverrideGuard {
            fn drop(&mut self) {
                mlx_core::models::inkling2::state_disk::WRITE_BEHIND_MIN_TOKENS_OVERRIDE
                    .with(|c| c.set(None));
                mlx_core::models::inkling2::state_disk::WRITE_BEHIND_DELAY_OVERRIDE
                    .with(|c| c.set(None));
            }
        }
        mlx_core::models::inkling2::state_disk::WRITE_BEHIND_MIN_TOKENS_OVERRIDE
            .with(|c| c.set(Some(32)));
        mlx_core::models::inkling2::state_disk::WRITE_BEHIND_DELAY_OVERRIDE
            .with(|c| c.set(Some(0.0)));
        let _wb_guard = WriteBehindOverrideGuard;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-dflash2-excl-ssd-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).expect("create temp_root");
        let _temp_guard = TempDirGuard(temp_root.clone());

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 2);
        let disk_opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root),
        };
        assert!(
            inner.attach_state_disk(&disk_opts, || None).is_some(),
            "temporary StateDisk tier must attach"
        );

        let cfg_excl = exclusive_dflash2_config("excl-owner", 12, "salt-excl-hit");
        let params_excl = mlx_core::engine::backend::ChatBackend::resolve_params(&inner, &cfg_excl);
        assert!(
            mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::speculative_turn_requires_exclusive_lane(
                &inner,
                &params_excl
            ),
            "greedy DFlash2 must route to the exclusive verify-tree lane"
        );

        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();
        let shared_prompt = "alpha1-shared-prefix-0123456789abcdef0123456789";

        // 0. Cold greedy reference for `follow_msgs` (fresh empty cache -> cached_tokens == 0).
        let cfg_cold = exclusive_dflash2_config("excl-cold", 12, "salt-excl-cold");
        let cold_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            cfg_cold,
        )
        .expect("Cold greedy exclusive baseline");
        assert_eq!(cold_res.cached_tokens, 0);
        send_reset_caches(&mut sched, &tx, &mut rx);

        // 1. Turn 1 seeds StateStore (prompt junction + turn-end Ordinary with PackedDraftWindow).
        let res1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg(shared_prompt),
            cfg_excl.clone(),
        )
        .expect("Turn 1 exclusive greedy SessionStart");
        assert_eq!(res1.num_tokens, 12);
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(
                rt.state_store
                    .store
                    .entries()
                    .any(|e| e.ram().is_some_and(|a| a.draft_window.is_some())),
                "Exclusive Turn 1 must capture PackedDraftWindow in StateStore"
            );
        }

        // 2A. RAM StateStore hit on SessionStart follow-up (NO cold re-prefill from 0!).
        let ram_hits_before = sched
            .inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk_counters()
            .ram_hits;
        let res_ram = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            cfg_excl.clone(),
        )
        .expect("Turn 2A exclusive RAM StateStore hit");
        assert!(
            res_ram.cached_tokens >= 32,
            "Exclusive Turn 2A must reuse RAM StateStore prefix (no cold re-prefill!), got cached_tokens={}",
            res_ram.cached_tokens
        );
        assert_eq!(res_ram.num_tokens, cold_res.num_tokens);
        assert_eq!(
            res_ram.raw_text, cold_res.raw_text,
            "Exclusive greedy DFlash2 RAM restore must match cold output"
        );
        let seq_ram = *sched.owner_sequences.get("excl-owner").expect("seq");
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(rt.state_store.disk_counters().ram_hits > ram_hits_before);
            assert!(
                sched.inner.dspark_turn_contexts.contains_key(&seq_ram),
                "Exclusive verify-tree turn must leave a live DFlash2 context"
            );
        }

        // 2B. Flush to SSD, drop RAM + hot KV -> SSD StateStore hit (NO cold re-prefill from 0!).
        mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::release_scheduled_cache(
            &mut sched.inner,
            seq_ram,
        )
        .expect("release seq_ram");
        {
            let rt = sched.inner.paged.as_mut().expect("paged runtime");
            let flushed = rt
                .state_store
                .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10));
            assert!(flushed, "StateDisk flush_to_disk must complete");
            assert!(
                rt.state_store.disk_counters().offloads >= 1,
                "State must offload to SSD"
            );
            rt.state_store.drop_all_ram_keeping_disk();
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .evict_all_hot_blocks_without_suppress()
                .expect("evict hot KV");
            rt.conv_states.clear();
            rt.block_boundary_conv.clear();
            rt.draft_windows.clear();
            rt.block_boundary_draft_window.clear();
            sched.inner.dspark_turn_contexts.clear();
        }
        let ssd_hits_before = sched
            .inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk_counters()
            .ssd_hits;
        let res_ssd = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            cfg_excl,
        )
        .expect("Turn 2B exclusive SSD StateStore hit");
        assert!(
            res_ssd.cached_tokens >= 32,
            "Exclusive Turn 2B must reuse SSD StateStore prefix (no cold re-prefill!), got cached_tokens={}",
            res_ssd.cached_tokens
        );
        assert_eq!(res_ssd.num_tokens, cold_res.num_tokens);
        assert_eq!(
            res_ssd.raw_text, cold_res.raw_text,
            "Exclusive greedy DFlash2 SSD restore must match cold output"
        );
        assert!(
            sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .ssd_hits
                > ssd_hits_before,
            "Exclusive Turn 2B must restore from SSD StateDisk"
        );

        let _ = sched
            .inner
            .close_state_disk(Instant::now() + Duration::from_secs(5));
    }

    /// Test (13): Exclusive greedy DFlash2 `length`-exit `SessionContinue`:
    /// `materialize_final_token` keeps BOTH `dspark_turn_contexts` and `draft_windows`
    /// in exact lockstep with KV/ShortConv so Turn 2 `SessionContinue` reuses the live
    /// prefix with zero cold re-prefill!
    #[test]
    fn dflash2_exclusive_greedy_length_exit_session_continue_syncs_draft_ctx() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let tok = build_synthetic_inkling2_tokenizer();
        let msg_user_id = tok
            .inner()
            .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
            .expect("MESSAGE_USER id");
        let inner = build_synthetic_dflash2_inner_with_window(256, Some(msg_user_id), 128, 1);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        // `max_new_tokens = 1` guarantees `finish_reason == "length"` with `!last_in_cache`,
        // forcing `Inkling2PagedDecode::materialize_final_token` to run!
        let mut cfg = exclusive_dflash2_config("excl-len", 1, "salt-excl-len");
        let res1 = send_session_start(&mut sched, &tx, &mut rx, user_msg("alpha1"), cfg.clone())
            .expect("Turn 1 exclusive length-exit SessionStart");
        assert_eq!(res1.num_tokens, 1);
        assert_eq!(res1.finish_reason, "length");

        let seq_id = *sched.owner_sequences.get("excl-len").expect("seq_id");
        let (block0_before, recorded_t1, ram_hits_before) = {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            let recorded = rt.coordinator.request_token_count_all(seq_id).unwrap();
            let draft_len = sched
                .inner
                .dspark_turn_contexts
                .get(&seq_id)
                .expect("Turn 1 must retain live DFlash2 context")
                .committed_len() as u32;
            assert_eq!(
                draft_len, recorded,
                "materialize_final_token must keep dspark_turn_contexts in lockstep with KV"
            );
            let win_end = rt
                .draft_windows
                .get(&seq_id)
                .expect("Turn 1 must retain live DraftContextWindow")
                .end();
            assert_eq!(
                win_end, recorded,
                "materialize_final_token must keep DraftContextWindow in lockstep with KV"
            );
            (
                rt.coordinator
                    .full_adapter()
                    .block_table_for(seq_id)
                    .unwrap()
                    .blocks()[0]
                    .block_id,
                recorded,
                rt.state_store.disk_counters().ram_hits,
            )
        };

        // Turn 2 SessionContinue strictly extends `[prompt1, MESSAGE_USER]` live!
        cfg.max_new_tokens = Some(6);
        let res2 = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs("alpha1", "continued-after-length-exit"),
            cfg,
        )
        .expect("Turn 2 exclusive SessionContinue");
        assert_eq!(res2.num_tokens, 6);
        assert_eq!(
            res2.cached_tokens, recorded_t1,
            "Turn 2 SessionContinue must hit live prefix with zero cold re-prefill"
        );
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_table_for(seq_id)
                    .unwrap()
                    .blocks()[0]
                    .block_id,
                block0_before,
                "Live continuation must keep Turn 1 block 0 untouched"
            );
            assert_eq!(
                rt.state_store.disk_counters().ram_hits,
                ram_hits_before,
                "Live continuation must not fall back to StateStore"
            );
            let recorded_t2 = rt.coordinator.request_token_count_all(seq_id).unwrap();
            assert_eq!(
                sched
                    .inner
                    .dspark_turn_contexts
                    .get(&seq_id)
                    .unwrap()
                    .committed_len() as u32,
                recorded_t2,
                "Turn 2 multi-token length exit must also leave DFlash2 context synced"
            );
        }
    }

    /// Test (14): An AR turn (`enable_mtp = Some(false)`) on a DFlash2-loaded model captures
    /// a complete 4-bit `PackedDraftWindow` so subsequent scheduled AND exclusive DFlash2
    /// `SessionStart` follow-ups hit the cached prefix AND speculate with DFlash2!
    #[test]
    fn dflash2_ar_turn_captures_draft_window_for_dflash2_followup() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 2);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let shared_prompt = "alpha1-shared-prefix-0123456789abcdef0123456789";
        let mut cfg_ar = scheduled_sampled_dflash2_config("ar-turn", 10, "salt-ar-to-df2");
        cfg_ar.enable_mtp = Some(false);

        let res_ar = send_session_start(&mut sched, &tx, &mut rx, user_msg(shared_prompt), cfg_ar)
            .expect("Turn 1 AR SessionStart");
        assert_eq!(res_ar.num_tokens, 10);
        assert_eq!(
            sched.inner.scheduled_dspark.total_verify_waves, 0,
            "Turn 1 with enable_mtp=false must run pure AR"
        );
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert!(
                rt.state_store
                    .store
                    .entries()
                    .any(|e| e.ram().is_some_and(|a| a.draft_window.is_some())),
                "AR turn on DFlash2-loaded model must still capture a complete PackedDraftWindow"
            );
        }

        // Follow-up A: Scheduled sampled DFlash2 hits AR's cached prefix AND speculates!
        let cfg_sched =
            scheduled_sampled_dflash2_config("df2-sched-after-ar", 10, "salt-ar-to-df2");
        let res_sched = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            cfg_sched,
        )
        .expect("Turn 2A scheduled DFlash2 after AR");
        assert!(
            res_sched.cached_tokens >= 32,
            "Scheduled DFlash2 follow-up must hit AR's cached prefix"
        );
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > 0,
            "Scheduled DFlash2 follow-up must speculate from AR's PackedDraftWindow"
        );

        // Follow-up B: Exclusive greedy DFlash2 hits AR's cached prefix with zero cold re-prefill!
        let cfg_excl = exclusive_dflash2_config("df2-excl-after-ar", 10, "salt-ar-to-df2");
        let res_excl = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            cfg_excl,
        )
        .expect("Turn 2B exclusive DFlash2 after AR");
        assert!(
            res_excl.cached_tokens >= 32,
            "Exclusive greedy DFlash2 follow-up must hit AR's cached prefix without cold re-prefill"
        );
    }

    /// Test (15): When `suffix_len >= sliding_window`, BOTH scheduled and exclusive DFlash2
    /// lanes succeed on a `StateStore` hit via `record_only` skip EVEN WHEN the anchor has
    /// `draft_window == None` (legacy anchor without draft window).
    #[test]
    fn dflash2_suffix_ge_sliding_window_skips_window_on_both_lanes() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        // Tiny `draft_sliding_window = 16` so a ~40-token suffix satisfies `suffix >= 16`.
        let inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 2);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let shared_prompt = "alpha1-shared-prefix-0123456789abcdef0123456789";
        let long_suffix = "long-suffix-exceeding-16-tokens-0123456789";

        // Cold greedy baseline for parity verification on the exclusive lane (fresh empty cache).
        let cfg_cold = exclusive_dflash2_config("skip-cold", 10, "salt-skip-cold");
        let cold_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, long_suffix),
            cfg_cold,
        )
        .expect("Cold greedy baseline");
        assert_eq!(cold_res.cached_tokens, 0);
        send_reset_caches(&mut sched, &tx, &mut rx);

        // Turn 1 populates KV + ShortConv on `seq_1` for `shared_prompt`.
        let salt_str = "salt-skip-window";
        let cfg_seed = exclusive_dflash2_config("skip-seed", 4, salt_str);
        let salt_u64 =
            mlx_core::engine::backend::ChatBackend::resolve_params(&sched.inner, &cfg_seed)
                .cache_salt;
        let _ = send_session_start(&mut sched, &tx, &mut rx, user_msg(shared_prompt), cfg_seed)
            .expect("Seed turn");
        let seq_seed = *sched.owner_sequences.get("skip-seed").expect("seq_seed");

        // Replace all StateStore entries with a legacy anchor at the exact Turn-1 boundary
        // having `draft_window = None` (preserving exact ShortConv state at `depth_u32`)!
        let legacy_depth = {
            let rt = sched.inner.paged.as_mut().expect("paged runtime");
            let tokens_seed = rt
                .coordinator
                .full_adapter()
                .request_tokens_for(seq_seed)
                .expect("seed tokens")
                .to_vec();
            let hit = rt
                .state_store
                .lookup_deepest_restorable(&rt.coordinator, &tokens_seed, salt_u64)
                .expect("Turn 1 must have captured a StateStore entry");
            let depth_u32 = hit.depth as u32;
            let (anchor, _) = rt
                .state_store
                .load_anchor(&rt.coordinator, hit.id)
                .expect("load Turn 1 anchor");
            let geom = rt.state_store.resolve_geometry().expect("geometry").clone();
            let exact_conv = mlx_core::models::inkling2::state_disk::unpack_short_conv_state(
                &geom,
                &anchor.conv_data,
            )
            .expect("unpack exact conv at boundary");
            rt.state_store.clear_ram_and_checkpoints();
            let id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &exact_conv,
                    seq_seed,
                    &tokens_seed,
                    depth_u32,
                    salt_u64,
                    super::StateClass::Ordinary,
                    None,
                )
                .expect("capture legacy anchor without draft window")
                .expect("legacy entry id");
            assert!(
                rt.state_store
                    .store
                    .get(id)
                    .and_then(|e| e.ram())
                    .is_some_and(|a| a.draft_window.is_none()),
                "Legacy anchor must have draft_window == None"
            );
            depth_u32
        };

        // 1. Scheduled sampled DFlash2: must hit `legacy_depth` AND keep DFlash2 speculation ON!
        let waves_before = sched.inner.scheduled_dspark.total_verify_waves;
        let cfg_sched = scheduled_sampled_dflash2_config("skip-sched", 10, salt_str);
        let res_sched = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, long_suffix),
            cfg_sched,
        )
        .expect("Scheduled DFlash2 with suffix >= sliding_window");
        assert_eq!(
            res_sched.cached_tokens, legacy_depth,
            "Scheduled lane must hit legacy anchor when suffix >= sliding_window"
        );
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > waves_before,
            "Scheduled lane must keep DFlash2 speculation ON via record_only skip"
        );

        // 2. Exclusive greedy DFlash2: must hit `legacy_depth` WITHOUT cold re-prefill AND match cold!
        // Re-strip any new StateStore entries created by `res_sched` so exclusive lane ALSO hits
        // ONLY the legacy `draft_window == None` anchor at `legacy_depth`!
        {
            let rt = sched.inner.paged.as_mut().expect("paged runtime");
            let drop_ids: Vec<_> = rt
                .state_store
                .store
                .entries()
                .filter(|e| e.ram().is_some_and(|a| a.draft_window.is_some()))
                .map(|e| e.id())
                .collect();
            for id in drop_ids {
                let _ = rt.state_store.reclaim_entry(&rt.coordinator, id);
            }
            assert!(
                rt.state_store
                    .store
                    .entries()
                    .all(|e| e.ram().is_some_and(|a| a.draft_window.is_none())),
                "Only the legacy draft_window==None anchor may remain"
            );
        }
        let cfg_excl = exclusive_dflash2_config("skip-excl", 10, salt_str);
        let res_excl = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, long_suffix),
            cfg_excl,
        )
        .expect("Exclusive greedy DFlash2 with suffix >= sliding_window");
        assert_eq!(
            res_excl.cached_tokens, legacy_depth,
            "Exclusive lane must hit legacy anchor without cold re-prefill when suffix >= sliding_window"
        );
        assert_eq!(
            res_excl.raw_text, cold_res.raw_text,
            "Exclusive greedy DFlash2 via record_only skip must match cold output"
        );
    }

    /// Finding 1 regression: an exclusive greedy (and scheduled) DFlash2 turn with
    /// `reuse_cache: Some(false)` MUST NEVER publish rolling checkpoints or prompt junctions into
    /// `rt.state_store`, and a follow-up turn with the same salt must not reuse the opted-out prefix.
    #[test]
    fn dflash2_exclusive_reuse_cache_false_does_not_publish_state_store() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        struct CheckpointOverrideGuard;
        impl Drop for CheckpointOverrideGuard {
            fn drop(&mut self) {
                mlx_core::models::inkling2::state_disk::CHECKPOINT_INTERVAL_OVERRIDE
                    .with(|c| c.set(None));
            }
        }
        // Lower rolling checkpoint spacing to 32 so even our synthetic prompt crosses both
        // a rolling checkpoint AND the prompt junction!
        mlx_core::models::inkling2::state_disk::CHECKPOINT_INTERVAL_OVERRIDE
            .with(|c| c.set(Some(32)));
        let _cp_guard = CheckpointOverrideGuard;

        let inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 2);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let shared_prompt = "alpha1-optout-secret-prefix-0123456789abcdef0123456789abcdef";

        // 1. Exclusive greedy DFlash2 turn with `reuse_cache = Some(false)` via `run_paged_dspark_turn`.
        let mut cfg_optout = exclusive_dflash2_config("excl-optout", 8, "salt-optout");
        cfg_optout.reuse_cache = Some(false);
        let admitted = mlx_core::engine::session::admit_paged_turn(
            &mut sched.inner,
            user_msg(shared_prompt),
            cfg_optout,
            mlx_core::engine::session::TurnKind::Start,
            false,
        )
        .expect("admit exclusive opt-out turn");
        assert!(
            !admitted.params.reuse_cache,
            "admitted params must carry reuse_cache=false"
        );
        let prompt_tokens = admitted.tokens.clone();
        let optout_salt = admitted.params.cache_salt;
        let media = mlx_core::engine::plan::MediaInputs {
            images: &admitted.images,
            audio: &admitted.audio,
        };
        let mut args = mlx_core::engine::backend::WholeTurnArgs {
            tokenizer: &admitted.tokenizer,
            eos_id: admitted.eos_id,
            config: &admitted.config,
            params: &admitted.params,
            thinking: admitted.thinking,
            tokens: &admitted.tokens,
            media,
            plan: admitted.plan,
            sink: None,
            cancelled: None,
        };
        let out1 =
            mlx_core::engine::dspark_turn::run_paged_dspark_turn(&mut sched.inner, &mut args)
                .expect("Turn 1 exclusive opt-out must succeed");
        let res1 = match out1 {
            mlx_core::engine::backend::TurnOutput::Complete(r) => r,
            mlx_core::engine::backend::TurnOutput::Streamed => panic!("expected complete output"),
        };
        assert_eq!(res1.num_tokens, 8);
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert_eq!(
                rt.state_store.store.entries().count(),
                0,
                "reuse_cache=false exclusive DFlash2 turn must NOT insert any StateStore entry"
            );
            let c = rt.state_store.disk_counters();
            assert_eq!(c.checkpoints_published, 0);
            assert_eq!(c.ordinary_published, 0);
        }

        // Follow-up with the exact same salt & prefix must get 0 cached tokens!
        let cfg_followup = exclusive_dflash2_config("excl-followup", 8, "salt-optout");
        let res2 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "probe"),
            cfg_followup,
        )
        .expect("Turn 2 follow-up");
        assert_eq!(
            res2.cached_tokens, 0,
            "Follow-up turn with the same salt must NOT reuse an opted-out exclusive prefix"
        );

        // 2. Also verify scheduled prefill (`run_scheduled_prefill_pass` fast & resumable paths)
        //    with `reuse_cache = false` does NOT publish checkpoints or junctions into StateStore.
        send_reset_caches(&mut sched, &tx, &mut rx);
        for (seq_id, budget_ms) in [(11u32, None), (12u32, Some(0.0))] {
            let prefix = sched
                .inner
                .prepare_prefix_sync(seq_id, &prompt_tokens, false, optout_salt)
                .expect("prepare opt-out scheduled prefix");
            assert!(!prefix.reuse_cache);
            while matches!(
                mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::run_scheduled_prefill_pass(
                    &mut sched.inner,
                    seq_id,
                    &prompt_tokens,
                    &prefix,
                    0,
                    prompt_tokens.len(),
                    mlx_core::stream::Stream::generation(),
                    true,
                    budget_ms,
                )
                .expect("scheduled prefill pass"),
                mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass::Paused
            ) {}
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert_eq!(
                rt.state_store.store.entries().count(),
                0,
                "reuse_cache=false scheduled prefill (budget={budget_ms:?}) must NOT publish to StateStore"
            );
            let _ =
                mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::release_scheduled_cache(
                    &mut sched.inner,
                    seq_id,
                );
        }
    }

    /// Finding 2 regression: idle parked `dspark_turn_contexts` stay capped at
    /// `max_concurrent_sequences`, `memory_accounts().states` accounts for parked draft rings and
    /// live draft windows, and an idle owner whose parked ring was evicted still speculates on
    /// `SessionContinue` via its retained live `draft_windows`.
    #[test]
    fn dflash2_parked_contexts_bounded_and_accounted_with_window_restore() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let tok = build_synthetic_inkling2_tokenizer();
        let msg_user_id = tok
            .inner()
            .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
            .expect("MESSAGE_USER id");
        // `max_concurrent_sequences = 2`, with enough Global + SWA headroom (`max_chunk = 160` ->
        // 11 usable SWA blocks) so 4 idle owners stay resident in KV while `dspark_turn_contexts`
        // evicts down to `max_concurrent_sequences = 2`.
        let mut inner = build_synthetic_dflash2_inner_with_window(512, Some(msg_user_id), 128, 2);
        inner
            .enable_paged(mlx_core::models::inkling2::kv_cache::Inkling2PagedConfig {
                kv_format: mlx_core::models::inkling2::kv_cache::default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 512,
                max_chunk: 160,
                max_concurrent_sequences: 2,
                gpu_memory_mb: None,
            })
            .expect("enable_paged with SWA headroom");
        let max_seqs = inner
            .paged
            .as_ref()
            .expect("paged")
            .coordinator
            .max_concurrent_sequences() as usize;
        assert_eq!(max_seqs, 2);

        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let mut owner_seqs = Vec::new();
        let mut owner0_recorded = 0u32;
        for i in 0..4usize {
            let owner = format!("bounded-owner-{i}");
            let salt = format!("salt-bounded-{i}");
            let prompt = format!("alpha{i}");
            let mut cfg = scheduled_sampled_dflash2_config(&owner, 2, &salt);
            cfg.top_k = Some(1);
            let res = send_session_start(&mut sched, &tx, &mut rx, user_msg(&prompt), cfg)
                .expect("scheduled DFlash2 SessionStart");
            assert_eq!(res.num_tokens, 2);

            let seq_id = *sched.owner_sequences.get(&owner).expect("owner seq_id");
            owner_seqs.push(seq_id);
            if i == 0 {
                owner0_recorded = sched
                    .inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .request_token_count_all(seq_id)
                    .expect("owner0 recorded");
            }

            assert!(
                sched.inner.dspark_turn_contexts.len() <= max_seqs,
                "parked dspark_turn_contexts len={} must stay <= max_concurrent_sequences={max_seqs} after owner {i}",
                sched.inner.dspark_turn_contexts.len()
            );

            // Verify `memory_accounts().states` includes parked draft rings + live draft windows!
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            let parked_bytes: u64 = sched
                .inner
                .dspark_turn_contexts
                .values()
                .map(|c| c.buffer_bytes())
                .sum();
            let window_bytes = rt.draft_windows_bytes();
            let conv_bytes = (rt.conv_states.len() as u64)
                .saturating_mul(super::short_conv_state_bytes(&sched.inner.config));
            let expected_states = rt
                .state_store
                .total_ram_bytes()
                .saturating_add(conv_bytes)
                .saturating_add(window_bytes)
                .saturating_add(parked_bytes);
            assert!(parked_bytes > 0, "parked DFlash2 ring bytes must be > 0");
            assert!(
                window_bytes > 0,
                "live DraftContextWindow bytes must be > 0"
            );
            let accounts =
                mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::memory_accounts(
                    &sched.inner,
                )
                .expect("memory_accounts");
            assert_eq!(
                accounts.states, expected_states,
                "memory_accounts().states must account for StateStore + conv + draft_windows + parked draft rings"
            );
        }

        let seq0 = owner_seqs[0];
        assert_eq!(sched.inner.dspark_turn_contexts.len(), max_seqs);
        assert!(
            !sched.inner.dspark_turn_contexts.contains_key(&seq0),
            "oldest idle owner seq0={seq0} must be evicted from parked dspark_turn_contexts"
        );
        assert!(
            sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .contains_key(&seq0),
            "evicted idle owner seq0={seq0} must keep its compact live DraftContextWindow intact"
        );

        // Resuming evicted owner-0 via `SessionContinue` must restore from `draft_windows[seq0]`
        // and keep scheduled DFlash2 speculation ON!
        let waves_before = sched.inner.scheduled_dspark.total_verify_waves;
        let mut cfg0 = scheduled_sampled_dflash2_config("bounded-owner-0", 8, "salt-bounded-0");
        cfg0.top_k = Some(1);
        let res_cont = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs("alpha0", "resume-after-ring-evict"),
            cfg0,
        )
        .expect("SessionContinue for owner-0 after parked ring eviction");
        assert_eq!(res_cont.num_tokens, 8);
        assert_eq!(
            res_cont.cached_tokens, owner0_recorded,
            "SessionContinue must reuse owner-0's live KV frontier"
        );
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > waves_before,
            "owner-0 whose parked ring was evicted must still speculate on SessionContinue via live draft_windows"
        );
        assert!(
            sched.inner.dspark_turn_contexts.len() <= max_seqs,
            "parked dspark_turn_contexts must remain capped after re-parking owner-0"
        );
    }

    /// Finding 5 regression: an injected draft-window capture error on one row of an AR batched
    /// decode (and on single-row AR decode) invalidates ONLY the affected row's draft windows
    /// while returning exact bit-identical target logits and leaving unaffected peer rows' windows
    /// intact!
    #[test]
    fn dflash2_ar_batched_decode_draft_window_error_is_best_effort() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        struct FailSeqGuard;
        impl Drop for FailSeqGuard {
            fn drop(&mut self) {
                mlx_core::models::inkling2::paged_forward::FAIL_DRAFT_WINDOW_CAPTURE_SEQ
                    .with(|c| c.set(None));
            }
        }
        let _fail_guard = FailSeqGuard;

        // Build two identical synthetic DFlash2-loaded models so we can compare exact target
        // logits between an uncorrupted baseline and a run with an injected draft-window error.
        let mut baseline = build_synthetic_dflash2_inner_with_window(256, None, 128, 2);
        let mut injected = build_synthetic_dflash2_inner_with_window(256, None, 128, 2);

        let prompt_a: Vec<u32> = (10..42).collect(); // exact 32-token block boundary -> populates block_boundary_draft_window!
        let prompt_b: Vec<u32> = (15..47).collect();
        let seq_a = 1u32;
        let seq_b = 2u32;

        for inner in [&mut baseline, &mut injected] {
            inner.reset_paged_sequence(seq_a).expect("reset A");
            inner.reset_paged_sequence(seq_b).expect("reset B");
            let _ = inner
                .paged_prefill_sequence(seq_a, &prompt_a, None)
                .expect("AR prefill A");
            let _ = inner
                .paged_prefill_sequence(seq_b, &prompt_b, None)
                .expect("AR prefill B");
            let rt = inner.paged.as_ref().expect("paged");
            assert_eq!(rt.draft_windows.get(&seq_a).map(|w| w.end()), Some(32));
            assert_eq!(rt.draft_windows.get(&seq_b).map(|w| w.end()), Some(32));
            assert!(rt.block_boundary_draft_window.contains_key(&seq_a));
            assert!(rt.block_boundary_draft_window.contains_key(&seq_b));
        }

        // 1. Run batched AR decode on baseline (no error) vs injected (error ONLY on `seq_b`).
        let base_logits = baseline
            .paged_decode_step_batched(&[(seq_a, 5), (seq_b, 6)])
            .expect("baseline batched AR decode")
            .to_float32()
            .expect("base f32")
            .to_vec();

        mlx_core::models::inkling2::paged_forward::FAIL_DRAFT_WINDOW_CAPTURE_SEQ
            .with(|c| c.set(Some(seq_b)));
        let inj_logits = injected
            .paged_decode_step_batched(&[(seq_a, 5), (seq_b, 6)])
            .expect("AR batched decode must succeed even when seq_b draft-window capture fails")
            .to_float32()
            .expect("inj f32")
            .to_vec();
        mlx_core::models::inkling2::paged_forward::FAIL_DRAFT_WINDOW_CAPTURE_SEQ
            .with(|c| c.set(None));

        assert_eq!(
            inj_logits, base_logits,
            "AR batched decode must return exact target logits despite optional draft-window error"
        );
        {
            let rt = injected.paged.as_ref().expect("paged");
            assert!(
                !rt.draft_windows.contains_key(&seq_b)
                    && !rt.block_boundary_draft_window.contains_key(&seq_b),
                "affected row seq_b must have its draft_windows & block_boundary_draft_window invalidated"
            );
            assert_eq!(
                rt.draft_windows.get(&seq_a).map(|w| w.end()),
                Some(33),
                "unaffected peer row seq_a must keep its live draft window intact and updated"
            );
            assert!(
                rt.block_boundary_draft_window.contains_key(&seq_a),
                "unaffected peer row seq_a must keep its block_boundary_draft_window intact"
            );
        }

        // 2. Also verify single-row AR decode isolates a draft-window capture error cleanly.
        let base_single = baseline
            .paged_decode_step(seq_a, 7)
            .expect("baseline single AR decode")
            .to_float32()
            .expect("base single f32")
            .to_vec();
        mlx_core::models::inkling2::paged_forward::FAIL_DRAFT_WINDOW_CAPTURE_SEQ
            .with(|c| c.set(Some(seq_a)));
        let inj_single = injected
            .paged_decode_step(seq_a, 7)
            .expect("single AR decode must succeed despite draft-window capture failure")
            .to_float32()
            .expect("inj single f32")
            .to_vec();
        mlx_core::models::inkling2::paged_forward::FAIL_DRAFT_WINDOW_CAPTURE_SEQ
            .with(|c| c.set(None));
        assert_eq!(inj_single, base_single);
        {
            let rt = injected.paged.as_ref().expect("paged");
            assert!(
                !rt.draft_windows.contains_key(&seq_a)
                    && !rt.block_boundary_draft_window.contains_key(&seq_a),
                "single-row AR capture failure must invalidate seq_a's draft windows"
            );
        }
    }

    /// Round-2 Finding 2 regression: an injected draft-window capture failure during a real
    /// scheduled DFlash2 turn (crossing a 32-token block boundary in verify commit) must be
    /// best-effort — the turn completes cleanly with exact bit-identical output tokens, live
    /// speculation continues, and only the affected sequence's optional `draft_windows` /
    /// `block_boundary_draft_window` are invalidated (leaving healthy peers intact).
    #[test]
    fn dflash2_scheduled_verify_commit_draft_window_error_is_best_effort() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        struct FailSeqGuard;
        impl Drop for FailSeqGuard {
            fn drop(&mut self) {
                mlx_core::models::inkling2::paged_forward::FAIL_DRAFT_WINDOW_CAPTURE_SEQ
                    .with(|c| c.set(None));
            }
        }
        let _fail_guard = FailSeqGuard;

        let tok = build_synthetic_inkling2_tokenizer();
        let msg_user_id = tok
            .inner()
            .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
            .expect("MESSAGE_USER id");
        let inner = build_synthetic_dflash2_inner_with_window(512, Some(msg_user_id), 128, 4);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        // 1. Healthy peer turn first (keeps its draft windows intact throughout).
        let peer_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg("alpha0"),
            scheduled_greedy_dflash2_config("sched-peer", 6, "salt-sched-peer"),
        )
        .expect("healthy peer scheduled DFlash2 turn");
        assert_eq!(peer_res.num_tokens, 6);
        let peer_seq = *sched.owner_sequences.get("sched-peer").expect("peer_seq");
        assert!(
            sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .contains_key(&peer_seq),
            "peer must hold a live draft window"
        );

        // Build a prompt whose formatted length sits just below a 32-token block boundary
        // so the 16-token scheduled DFlash2 verify commit crosses a 32-token boundary!
        let prompt = "alpha1 beta2 gamma3 delta4 epsilon5 zeta6 eta7 theta8";

        // 2. Clean baseline scheduled greedy DFlash2 turn (no error injected).
        let base_cfg = scheduled_greedy_dflash2_config("sched-base", 16, "salt-sched-dw-base");
        let base_res = send_session_start(&mut sched, &tx, &mut rx, user_msg(prompt), base_cfg)
            .expect("baseline scheduled DFlash2 turn");
        assert_eq!(base_res.num_tokens, 16);
        let base_seq = *sched.owner_sequences.get("sched-base").expect("base_seq");
        let base_recorded = sched
            .inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(base_seq)
            .expect("base_recorded");
        assert!(
            base_recorded >= 32,
            "baseline turn must cross a 32-token block boundary (recorded={base_recorded})"
        );
        assert!(
            sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .block_boundary_draft_window
                .contains_key(&base_seq),
            "baseline turn must capture a block-boundary draft window when crossing 32 tokens"
        );

        // 3. Injected turn: first seed `owner-inj` with a short SessionStart (so we know its
        //    exact `seq_id` and its prompt stays below the next 32-token boundary), then arm
        //    `FAIL_DRAFT_WINDOW_CAPTURE_SEQ` during a `SessionContinue` that crosses a 32-token
        //    boundary inside scheduled DFlash2 verify commit!
        let inj_start_cfg = scheduled_greedy_dflash2_config("sched-inj", 2, "salt-sched-dw-inj");
        let _ = send_session_start(&mut sched, &tx, &mut rx, user_msg("alpha1"), inj_start_cfg)
            .expect("seed owner-inj");
        let inj_seq = *sched.owner_sequences.get("sched-inj").expect("inj_seq");

        // Compare clean SessionContinue (on a fresh identical seed) vs injected SessionContinue
        // on `inj_seq` crossing a 32-token boundary during verify commit.
        let ref_start_cfg = scheduled_greedy_dflash2_config("sched-ref", 2, "salt-sched-dw-ref");
        let _ = send_session_start(&mut sched, &tx, &mut rx, user_msg("alpha1"), ref_start_cfg)
            .expect("seed owner-ref");
        let ref_cont_cfg = scheduled_greedy_dflash2_config("sched-ref", 24, "salt-sched-dw-ref");
        let ref_cont = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs("alpha1", "beta2"),
            ref_cont_cfg,
        )
        .expect("clean reference SessionContinue");
        assert_eq!(ref_cont.num_tokens, 24);

        let waves_before = sched.inner.scheduled_dspark.total_verify_waves;
        let inj_cont_cfg = scheduled_greedy_dflash2_config("sched-inj", 24, "salt-sched-dw-inj");
        mlx_core::models::inkling2::paged_forward::FAIL_DRAFT_WINDOW_CAPTURE_SEQ
            .with(|c| c.set(Some(inj_seq)));
        let inj_cont = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs("alpha1", "beta2"),
            inj_cont_cfg,
        )
        .expect("scheduled DFlash2 turn must succeed despite draft-window capture failure");
        mlx_core::models::inkling2::paged_forward::FAIL_DRAFT_WINDOW_CAPTURE_SEQ
            .with(|c| c.set(None));

        assert_eq!(inj_cont.num_tokens, ref_cont.num_tokens);
        assert_eq!(
            inj_cont.raw_text, ref_cont.raw_text,
            "injected draft-window failure must produce exact bit-identical output tokens"
        );
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > waves_before,
            "live scheduled DFlash2 speculation must continue despite optional draft-window error"
        );
        {
            let rt = sched.inner.paged.as_ref().expect("paged");
            let inj_recorded = rt
                .coordinator
                .request_token_count_all(inj_seq)
                .expect("inj_recorded");
            assert!(
                inj_recorded >= 32,
                "injected turn must have crossed a 32-token boundary (recorded={inj_recorded})"
            );
            assert!(
                !rt.draft_windows.contains_key(&inj_seq)
                    && !rt.block_boundary_draft_window.contains_key(&inj_seq),
                "affected seq {inj_seq} must have its optional draft windows invalidated"
            );
            assert!(
                rt.draft_windows.contains_key(&peer_seq),
                "unaffected peer seq {peer_seq} must retain its draft window intact"
            );
            assert!(
                sched.inner.dspark_turn_contexts.contains_key(&inj_seq),
                "live DFlash2 ring context for seq {inj_seq} must remain valid and parked"
            );
        }
    }

    /// Round-2 Finding 5 regression:
    /// - Active SAM `LookupIndex` heap bytes are included in `Inkling2Dflash2Context::resident_bytes()`
    ///   and reflected in `draft_resident_bytes()` / `memory_accounts().states`.
    /// - Parking via `park_turn_draft_context` immediately resets `LookupIndex` to empty
    ///   (`heap_bytes() == 0`).
    /// - Long `token_history` host capacity (`DFlash2ContextCache::host_bytes()`) is reflected in
    ///   `draft_resident_bytes()` and `memory_accounts().states`.
    #[test]
    fn dflash2_lookup_freed_on_park_and_host_capacities_accounted() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 2);
        let draft_cfg = inner.dflash2.as_ref().expect("dflash2").config.clone();

        // 1. Fresh context starts with empty LookupIndex (`heap_bytes() == 0`).
        let mut dctx = mlx_core::models::inkling2::dflash2::Inkling2Dflash2Context::new(&draft_cfg);
        assert_eq!(dctx.lookup.heap_bytes(), 0);
        assert_eq!(dctx.cache.host_bytes(), 0);
        assert_eq!(dctx.resident_bytes(), 0);

        // 2. Populating long `token_history` and SAM `LookupIndex` increases both host_bytes()
        //    and lookup.heap_bytes(), and `resident_bytes()` equals their exact sum + ring bytes.
        let long_tokens: Vec<u32> = (0u32..4096u32).map(|i| (i % 197) + 1).collect();
        dctx.cache.record_only(&long_tokens).expect("record_only");
        dctx.observe_tokens(&long_tokens);
        let host_bytes = dctx.cache.host_bytes();
        let lookup_bytes = dctx.lookup.heap_bytes();
        assert!(
            host_bytes >= (long_tokens.len() * std::mem::size_of::<u32>()) as u64,
            "token_history host capacity must be accounted: {host_bytes}"
        );
        assert!(
            lookup_bytes > 0,
            "active SAM LookupIndex heap bytes must be > 0 after observing 4096 tokens"
        );
        assert_eq!(
            dctx.resident_bytes(),
            dctx.cache.buffer_bytes() + host_bytes + lookup_bytes,
            "resident_bytes() must equal ring + token_history host + lookup heap bytes"
        );

        // 3. Place into an active scheduled lane -> `draft_resident_bytes()` and
        //    `memory_accounts().states` must reflect BOTH `lookup_bytes` and `host_bytes`.
        let baseline_states =
            mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::memory_accounts(&inner)
                .expect("baseline memory_accounts")
                .states;
        let expected_active_resident = dctx.resident_bytes();
        inner.scheduled_dspark.seq_lanes.insert(
            7,
            mlx_core::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkLane::new(
                mlx_core::models::inkling2::dflash2::Inkling2DraftContext::Dflash2(Box::new(dctx)),
                draft_cfg.block_size,
            ),
        );
        assert_eq!(inner.draft_resident_bytes(), expected_active_resident);
        let active_states =
            mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::memory_accounts(&inner)
                .expect("active memory_accounts")
                .states;
        assert_eq!(
            active_states,
            baseline_states + expected_active_resident,
            "memory_accounts().states must include active lookup + token_history host capacities"
        );

        // 4. Parking via `park_turn_draft_context` drops `LookupIndex` back to 0 bytes while
        //    keeping `token_history` host capacity accounted in `draft_resident_bytes()` / `states`!
        let lane = inner
            .scheduled_dspark
            .seq_lanes
            .remove(&7)
            .expect("remove active lane");
        inner.park_turn_draft_context(7, lane.ctx);
        let parked_ctx = inner
            .dspark_turn_contexts
            .get(&7)
            .expect("parked context present");
        let mlx_core::models::inkling2::dflash2::Inkling2DraftContext::Dflash2(parked_dctx) =
            parked_ctx
        else {
            panic!("expected Dflash2 parked context");
        };
        assert_eq!(
            parked_dctx.lookup.heap_bytes(),
            0,
            "parking must immediately drop LookupIndex back to empty (heap_bytes == 0)"
        );
        assert_eq!(
            parked_dctx.cache.host_bytes(),
            host_bytes,
            "parked context retains its token_history provenance"
        );
        assert_eq!(
            parked_dctx.resident_bytes(),
            parked_dctx.cache.buffer_bytes() + host_bytes
        );
        assert_eq!(
            inner.draft_resident_bytes(),
            expected_active_resident - lookup_bytes,
            "draft_resident_bytes() must drop by exact lookup_bytes on park and retain host_bytes"
        );
        let parked_states =
            mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend::memory_accounts(&inner)
                .expect("parked memory_accounts")
                .states;
        assert_eq!(
            parked_states,
            baseline_states + parked_dctx.resident_bytes(),
            "memory_accounts().states must reflect host_bytes and drop freed lookup_bytes after park"
        );
    }

    /// Round-3 Finding 1 regression: preempting an opted-out (`reuse_cache: Some(false)`)
    /// scheduled DFlash2 turn after crossing a 32-token boundary and letting it replay to
    /// completion must NEVER publish a checkpoint or ordinary entry into `StateStore` (or
    /// register Group 0 blocks for prefix reuse), and a matching follow-up turn with the same
    /// salt must get `cached_tokens == 0`.
    #[test]
    fn dflash2_scheduled_preempt_and_replay_reuse_cache_false_does_not_publish() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        let tok = build_synthetic_inkling2_tokenizer();
        let msg_user_id = tok
            .inner()
            .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
            .expect("MESSAGE_USER id");
        let inner = build_synthetic_dflash2_inner_with_window(512, Some(msg_user_id), 128, 4);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        // Prompt long enough to cross a 32-token block boundary during prefill while leaving
        // plenty of decode waves so we can preempt mid-turn after the boundary is recorded.
        let shared_prompt = "alpha1 beta2 gamma3 delta4 epsilon5 zeta6 eta7 theta8 \
                             alpha1 beta2 gamma3 delta4 epsilon5 zeta6 eta7 theta8";
        let render_cfg =
            scheduled_greedy_dflash2_config("owner-preempt-render", 12, "salt-preempt-optout");
        let prompt_tokens = mlx_core::engine::session::admit_paged_turn(
            &mut sched.inner,
            user_msg(shared_prompt),
            render_cfg,
            mlx_core::engine::session::TurnKind::Start,
            false,
        )
        .expect("render prompt tokens")
        .tokens;
        assert!(
            prompt_tokens.len() > 32,
            "prompt must exceed 32 tokens so prefill crosses a block boundary (len={})",
            prompt_tokens.len()
        );

        // Admit a scheduled DFlash2 turn with `reuse_cache = Some(false)` on a normal
        // non-scratch scheduler (`self.scratch == false`) via `admit_scratch`, with enough
        // `max_new_tokens` (40) to cross the next 32-token block boundary during scheduled
        // DFlash2 decode while still having remaining tokens to decode after preemption.
        let mut scratch = sched
            .admit_scratch(mlx_core::engine::hybrid_scheduler::ScratchRequest {
                tokens: prompt_tokens,
                breaks: Vec::new(),
                mtp_depth: Some(4),
                owner_id: "owner-preempt-optout".to_string(),
                cache_salt: "salt-preempt-optout".to_string(),
            })
            .expect("admit opted-out scheduled DFlash2 turn");
        let seq_id = scratch.seq_id;
        {
            let turn = sched.turn_mut(seq_id).expect("admitted turn");
            assert!(
                !turn.payload.reuse_cache,
                "admitted turn must have reuse_cache == false"
            );
            turn.payload.params.max_new_tokens = 40;
        }
        assert_eq!(
            sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .seq_reuse_cache
                .get(&seq_id)
                .copied(),
            Some(false),
            "opted-out turn must record seq_reuse_cache[seq_id] == false"
        );

        // Drive until the turn has crossed a 32-token boundary (so `block_boundary_conv` is
        // populated for `seq_id`) while it is still running.
        let mut preempted = false;
        for _ in 0..64 {
            let _ = sched.drive(&mut rx);
            if let Ok(res) = scratch.reply.try_recv() {
                panic!("opted-out turn finished before preemption could be triggered: {res:?}");
            }
            let crossed_boundary = sched.inner.paged.as_ref().is_some_and(|rt| {
                rt.current_block_boundary_conv(seq_id)
                    .is_some_and(|(boundary, _)| boundary >= 32)
            });
            if crossed_boundary {
                assert!(
                    sched.preempt_running(seq_id),
                    "preempt_running must preempt the running opted-out turn"
                );
                preempted = true;
                break;
            }
        }
        assert!(
            preempted,
            "turn must cross 32-token boundary and be preempted"
        );
        assert!(sched.preemptions() >= 1);
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert_eq!(
                rt.state_store.store.entries().count(),
                0,
                "preempting a reuse_cache=false turn must NOT publish any StateStore checkpoint"
            );
            assert_eq!(
                rt.state_store.disk_counters().checkpoints_published,
                0,
                "preempting a reuse_cache=false turn must NOT increment checkpoints_published"
            );
            assert!(
                !rt.seq_reuse_cache.contains_key(&seq_id),
                "preempt_scheduled_cache must clean up seq_reuse_cache on release"
            );
        }

        // Resume preemption replay and verify replay preserves `reuse_cache == false`!
        sched.resume_preempted();
        {
            let turn = sched.turn_mut(seq_id).expect("replaying turn");
            assert!(
                !turn.payload.prefix.reuse_cache,
                "preemption replay must preserve prefix.reuse_cache == false"
            );
            assert_eq!(
                sched
                    .inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .seq_reuse_cache
                    .get(&seq_id)
                    .copied(),
                Some(false),
                "preemption replay must record seq_reuse_cache[seq_id] == false"
            );
        }
        let res1 = loop {
            match scratch.reply.try_recv() {
                Ok(res) => break res.expect("replayed opted-out turn must succeed"),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                    let _ = sched.drive(&mut rx);
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    panic!("opted-out turn reply channel closed");
                }
            }
        };
        assert_eq!(res1.num_tokens, 40);
        {
            let rt = sched.inner.paged.as_ref().expect("paged runtime");
            assert_eq!(
                rt.state_store.store.entries().count(),
                0,
                "replayed reuse_cache=false turn must leave StateStore empty after completion"
            );
            let c = rt.state_store.disk_counters();
            assert_eq!(c.checkpoints_published, 0);
            assert_eq!(c.ordinary_published, 0);
        }

        // Follow-up request with the exact same salt and prompt prefix must get `cached_tokens == 0`.
        let followup_cfg =
            scheduled_greedy_dflash2_config("owner-preempt-followup", 6, "salt-preempt-optout");
        let res2 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "probe"),
            followup_cfg,
        )
        .expect("follow-up turn");
        assert_eq!(
            res2.cached_tokens, 0,
            "follow-up turn with the same salt must get 0 cached_tokens after opted-out preempt+replay"
        );
    }

    /// Round-3 Finding 3 + Round-6 Finding 2 regression:
    /// 1. An anchor whose state blob landed on SSD with `chain_owed == true` (RAM still resident)
    ///    remains visible as `UnitKey::Store` (`bytes > 0, pages: 0, later: false`) AND as
    ///    `UnitKey::StoreChain` (`bytes: 0, pages: chain_pages, later: true`):
    ///    - A **patient** byte-only claim (`waits_for_writes == true`) with shortfall larger than
    ///      one anchor (`1.5 * anchor_bytes`) does NOT report `Short` and does NOT double-credit
    ///      `entry_a` (`later_bytes == 0`); it passes `entry_a`, reclaims `entry_b`, and reports
    ///      `FreeOutcome::Pending`.
    ///    - A **page-only** claim (`need.pages = chain_pages, need.bytes = 0`) takes
    ///      `StoreChain(entry_a)` once and returns `FreeOutcome::Pending` with `pages == 0`.
    ///    - An **urgent** byte-only claim (`NeedTiming::Immediate`, `waits_for_writes == false`)
    ///      discards the incomplete SSD blob from `tier.manager`, erases the entry, frees its RAM
    ///      + lineage immediately, and returns `FreeOutcome::Met`.
    /// 2. When `entry` has an in-flight state write (`landed: false`), `reclaim_entry` returns
    ///    `ReclaimOutcome::Pending` under a patient claim and `ledger::free` passes over it to
    ///    reclaim another eligible anchor without double-crediting `later_bytes`.
    #[test]
    fn governor_ledger_does_not_double_credit_pending_or_chain_owed_anchor() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::governor::ledger::{
            Charge, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, FreePool, Ledger, Need,
            NeedTiming, ReachClass, Room, Stage, Taken, UnitKey, Victim, VictimQuery, VictimSource,
        };
        use mlx_core::models::qwen3_5::dflash2_state::store::{DiskCopy, StateClass};
        use mlx_paged_attn::{ColdGroup, MakeRoom};

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        struct EmptyPool;
        impl FreePool for EmptyPool {
            fn charge(&self) -> Charge {
                Charge::default()
            }
            fn clear(&mut self) {}
        }
        struct RecordingSource<'a> {
            inner: &'a mut super::Inkling2Inner,
            taken: Vec<UnitKey>,
        }
        impl VictimSource for RecordingSource<'_> {
            fn units(&self, query: &VictimQuery) -> Vec<Victim> {
                self.inner.inkling2_victim_units(query, &[]).into_units()
            }
            fn take(&mut self, query: &VictimQuery, victim: &Victim) -> Taken {
                self.taken.push(victim.key.clone());
                self.inner.inkling2_take_victim(query, victim, &[])
            }
        }

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-ledger-pending-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).expect("create temp_root");
        let _temp_guard = TempDirGuard(temp_root.clone());

        let mut inner = build_synthetic_dflash2_inner(256, None);
        let disk_opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root),
        };
        assert!(
            inner.attach_state_disk(&disk_opts, || None).is_some(),
            "temporary StateDisk tier must attach"
        );

        let tokens_a: Vec<u32> = (10u32..50u32).collect();
        let tokens_b: Vec<u32> = (60u32..100u32).collect();
        let tokens_c: Vec<u32> = (110u32..150u32).collect();
        let tokens_d: Vec<u32> = (160u32..200u32).collect();
        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let (entry_a, entry_b, anchor_bytes, entry_b_ram_bytes) = {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.coordinator
                .record_tokens_all(1, &tokens_a)
                .expect("record a");
            let id_a = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    32,
                    101,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture a")
                .expect("id_a");
            rt.coordinator.reset_scheduled_request(2).expect("reset 2");
            rt.coordinator
                .record_tokens_all(2, &tokens_b)
                .expect("record b");
            let id_b = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens_b,
                    32,
                    202,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture b")
                .expect("id_b");
            let bytes = rt.state_store.store.get(id_a).unwrap().state_bytes();
            assert_eq!(bytes, rt.state_store.store.get(id_b).unwrap().state_bytes());
            let ram_bytes = rt
                .state_store
                .store
                .get(id_b)
                .unwrap()
                .ram()
                .unwrap()
                .cached_bytes;
            assert!(bytes > ram_bytes && ram_bytes > 0);
            // Release live sequence handles so both entries' Global KV blocks are cache-only
            // (pinned solely by StateStore marks, so `freed_by_marks` counts them accurately).
            rt.coordinator
                .release_request_all(1)
                .expect("release seq 1");
            rt.coordinator
                .release_request_all(2)
                .expect("release seq 2");
            (id_a, id_b, bytes, ram_bytes)
        };

        let patient_spec = ClaimSpec {
            cls: ClaimClass::InService,
            request_id: 1,
            rank: ClaimRank {
                priority: 0,
                decoding: true,
                completed_tokens: 32,
                earliness: 1,
            },
            reach: ReachClass::Ordinary,
            timing: NeedTiming::CanWait,
        };
        let urgent_spec = ClaimSpec {
            timing: NeedTiming::Immediate,
            ..patient_spec
        };

        // Part 1: Stage `entry_a`'s real state blob on SSD and let it land WITHOUT running
        // `chain_step`, so `entry_a` has `(ram = Some, disk = Some { landed: true, chain_owed: true })`.
        let (chain_pages, entry_a_key) = {
            let rt = inner.paged.as_mut().expect("paged");
            assert!(
                rt.state_store
                    .stage_entry(&rt.coordinator, entry_a, MakeRoom::Evict, true)
            );
            let deadline = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < deadline, "timed out landing entry_a blob");
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            let entry = rt.state_store.store.get(entry_a).unwrap();
            let copy = entry.disk().copied().expect("landed entry_a copy");
            assert!(copy.landed && copy.chain_owed);
            assert!(
                rt.state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .tier
                    .manager
                    .contains_in(&copy.key, ColdGroup::DFlash2State)
            );
            (entry.chain().len() as u32, copy.key)
        };
        let query = VictimQuery {
            rights: mlx_core::engine::governor::ledger::TakeRights {
                units: true,
                waits_for_writes: true,
                waits_for_landings: true,
                certain_reuse: super::CertainReuse::All,
                ..Default::default()
            },
            need: Need {
                bytes: anchor_bytes + anchor_bytes / 2,
                ..Need::default()
            },
        };
        let runs = inner.inkling2_victim_units(&query, &[]);
        let store_unit = runs
            .merged
            .iter()
            .find(|v| v.key == UnitKey::Store(entry_a))
            .expect("chain-owed landed RAM anchor must remain visible as UnitKey::Store");
        assert_eq!(store_unit.bytes, anchor_bytes);
        assert_eq!(store_unit.pages, chain_pages);
        assert_eq!(store_unit.stage, Stage::NeedsWrite);
        assert!(!store_unit.later);
        assert!(
            !runs
                .after
                .iter()
                .any(|v| v.key == UnitKey::StoreChain(entry_a)),
            "RAM-backed anchor must NOT emit a duplicate UnitKey::StoreChain"
        );

        // Part 1A: Patient byte-only shortfall (`1.5 * anchor_bytes`): `entry_a` stays visible in
        // `bound()`, returns `Pending` with `later_bytes == 0` in `take()`, and `ledger::free`
        // passes over `entry_a` to reclaim `entry_b` and returns `FreeOutcome::Pending` (NOT Short)!
        let mut ledger = Ledger::new();
        let patient_claim = ledger.open(patient_spec, 1);
        {
            let mut src = RecordingSource {
                inner: &mut inner,
                taken: Vec::new(),
            };
            let res = ledger.free(
                patient_claim,
                Need {
                    bytes: anchor_bytes + anchor_bytes / 2,
                    ..Need::default()
                },
                Room::default(),
                &mut EmptyPool,
                &mut [&mut src],
            );
            assert_eq!(
                res.outcome,
                FreeOutcome::Pending,
                "patient byte-only claim with chain-owed entry_a + eligible entry_b must NOT report Short"
            );
            assert_eq!(res.later_bytes, 0, "must never double-credit entry_a");
            assert_eq!(
                res.now_bytes, entry_b_ram_bytes,
                "must pass chain-owed entry_a and reclaim eligible victim entry_b"
            );
            assert_eq!(src.taken.first(), Some(&UnitKey::Store(entry_a)));
            assert_eq!(src.taken.get(1), Some(&UnitKey::Store(entry_b)));
        }
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                rt.state_store
                    .store
                    .get(entry_a)
                    .is_some_and(|e| e.ram().is_some()),
                "patient claim must keep chain-owed entry_a RAM intact"
            );
            assert!(
                rt.state_store
                    .store
                    .get(entry_b)
                    .is_some_and(|e| e.ram().is_none()),
                "eligible victim entry_b must have its RAM reclaimed"
            );
        }

        // Part 1B: Urgent byte-only claim (`NeedTiming::Immediate`, `waits_for_writes == false`)
        // against `entry_a` (`landed && chain_owed`): must discard `entry_a`'s incomplete SSD blob,
        // erase `entry_a`, free its RAM + lineage immediately, and report `FreeOutcome::Met`!
        let urgent_claim = ledger.open(urgent_spec, 1);
        {
            let mut src = RecordingSource {
                inner: &mut inner,
                taken: Vec::new(),
            };
            let res = ledger.free(
                urgent_claim,
                Need {
                    bytes: anchor_bytes,
                    ..Need::default()
                },
                Room::default(),
                &mut EmptyPool,
                &mut [&mut src],
            );
            assert_eq!(
                res.outcome,
                FreeOutcome::Met,
                "urgent byte-only claim must discard incomplete chain-owed SSD copy and free RAM immediately"
            );
            assert_eq!(res.now_bytes, anchor_bytes);
            assert_eq!(res.later_bytes, 0);
            assert_eq!(src.taken, vec![UnitKey::Store(entry_a)]);
        }
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                rt.state_store.store.get(entry_a).is_none(),
                "urgent reclaim must erase chain-owed entry_a"
            );
            assert!(
                !rt.state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .tier
                    .manager
                    .contains_in(&entry_a_key, ColdGroup::DFlash2State),
                "urgent reclaim must remove entry_a's incomplete SSD blob from tier.manager"
            );
        }

        // Wait for `entry_b`'s spilled write to finish cleanly before Part 1C + Part 2.
        {
            let rt = inner.paged.as_mut().expect("paged");
            let deadline = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < deadline, "timed out landing entry_b");
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            // Remove `entry_b` and purge dead leaves so Part 1C + Part 2 have a clean store and
            // KV pool with just `entry_c` + `entry_d`.
            rt.state_store.store.remove(entry_b);
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .release_all_and_purge()
                .expect("purge dead leaves");
        }

        // Part 1C: Seed a real disk-only `chain_owed` entry `entry_c` (blob landed on SSD,
        // `ram().is_none()`, Global KV chain still owed). Verify `inkling2_victim_units` emits
        // `UnitKey::StoreChain(entry_c)` with allocator-backed `pages == chain_pages`, and
        // `ledger::free` takes `StoreChain(entry_c)` ONCE without looping or double-counting.
        let entry_c = {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(1).expect("reset 1c");
            rt.coordinator
                .record_tokens_all(1, &tokens_c)
                .expect("record c");
            let id_c = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_c,
                    32,
                    303,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture c")
                .expect("id_c");
            rt.coordinator
                .release_request_all(1)
                .expect("release seq 1c");
            assert!(
                rt.state_store
                    .stage_entry(&rt.coordinator, id_c, MakeRoom::Evict, false)
            );
            let deadline = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < deadline, "timed out landing entry_c blob");
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            let entry = rt.state_store.store.get(id_c).expect("entry_c indexed");
            assert!(entry.ram().is_none());
            assert!(entry.disk().is_some_and(|c| c.landed && c.chain_owed));
            id_c
        };
        {
            let runs = inner.inkling2_victim_units(
                &VictimQuery {
                    rights: mlx_core::engine::governor::ledger::TakeRights {
                        units: true,
                        waits_for_writes: true,
                        waits_for_landings: true,
                        certain_reuse: super::CertainReuse::All,
                        ..Default::default()
                    },
                    need: Need {
                        pages: chain_pages,
                        ..Need::default()
                    },
                },
                &[],
            );
            let chain_unit = runs
                .after
                .iter()
                .find(|v| v.key == UnitKey::StoreChain(entry_c))
                .expect("disk-only chain_owed anchor must be emitted as UnitKey::StoreChain");
            assert_eq!(chain_unit.bytes, 0);
            assert_eq!(chain_unit.pages, chain_pages);
            assert_eq!(chain_unit.stage, Stage::NeedsWrite);
            assert!(chain_unit.later);
        }
        {
            let mut src = RecordingSource {
                inner: &mut inner,
                taken: Vec::new(),
            };
            let res = ledger.free(
                patient_claim,
                Need {
                    pages: chain_pages,
                    ..Need::default()
                },
                Room::default(),
                &mut EmptyPool,
                &mut [&mut src],
            );
            assert_eq!(
                src.taken,
                vec![UnitKey::StoreChain(entry_c)],
                "StoreChain(entry_c) must be taken exactly once per ledger::free pass"
            );
            match res.outcome {
                FreeOutcome::Pending => assert_eq!(res.pages, 0),
                FreeOutcome::Met => assert_eq!(res.pages, chain_pages),
                FreeOutcome::Short => {
                    panic!("page-only claim on disk-only StoreChain must never return Short")
                }
            }
        }

        // Wait for any spill started on `entry_d`, reset cleanly, and re-seed fresh `entry_c` +
        // `entry_d` for Part 2 (in-flight state write `landed: false`).
        let (entry_c, entry_d, entry_d_ram_bytes, entry_c_key) = {
            let rt = inner.paged.as_mut().expect("paged");
            let deadline = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(
                    Instant::now() < deadline,
                    "timed out landing spill before Part 2"
                );
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            rt.state_store.clear_ram_and_checkpoints();
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .release_all_and_purge()
                .expect("purge before Part 2");
            rt.coordinator
                .reset_scheduled_request(1)
                .expect("reset 1p2");
            rt.coordinator
                .record_tokens_all(1, &tokens_c)
                .expect("record c p2");
            let id_c = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_c,
                    32,
                    303,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture c p2")
                .expect("id_c p2");
            rt.coordinator
                .reset_scheduled_request(2)
                .expect("reset 2p2");
            rt.coordinator
                .record_tokens_all(2, &tokens_d)
                .expect("record d p2");
            let id_d = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens_d,
                    32,
                    404,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture d p2")
                .expect("id_d p2");
            let key_c = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .state_key(rt.state_store.store.get(id_c).unwrap())
                .expect("key_c p2");
            let ram_d = rt
                .state_store
                .store
                .get(id_d)
                .unwrap()
                .ram()
                .unwrap()
                .cached_bytes;
            rt.coordinator
                .release_request_all(1)
                .expect("release seq 1 p2");
            rt.coordinator
                .release_request_all(2)
                .expect("release seq 2 p2");
            (id_c, id_d, ram_d, key_c)
        };

        // Part 2: Mark `entry_c` as an in-flight state write (`landed: false`) so `entry_c` is
        // emitted as `UnitKey::Store(entry_c)` (older stamp than `entry_d`) and `reclaim_entry`
        // returns `ReclaimOutcome::Pending`. With a shortfall LARGER than one anchor
        // (`1.5 * anchor_bytes`), `ledger::free` must NOT double-credit `entry_c`'s `later_bytes`;
        // it must pass over `entry_c` (`order.pass`) and move on to reclaim `entry_d`!
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.state_store.store.set_disk(
                entry_c,
                Some(DiskCopy {
                    key: entry_c_key,
                    bytes: anchor_bytes,
                    landed: false,
                    window_begin: 0,
                    chain_owed: true,
                }),
            );
        }
        {
            let mut src = RecordingSource {
                inner: &mut inner,
                taken: Vec::new(),
            };
            let res = ledger.free(
                patient_claim,
                Need {
                    bytes: anchor_bytes + anchor_bytes / 2,
                    ..Need::default()
                },
                Room::default(),
                &mut EmptyPool,
                &mut [&mut src],
            );
            assert_eq!(
                res.outcome,
                FreeOutcome::Pending,
                "shortfall larger than one anchor with one pending + one reclaimed must stay Pending"
            );
            assert_eq!(
                res.later_bytes, 0,
                "pending reclaim must NOT credit later_bytes"
            );
            assert_eq!(
                res.now_bytes, entry_d_ram_bytes,
                "ledger must move past pending entry_c and credit exact freed RAM bytes for spilled entry_d"
            );
            assert_eq!(
                src.taken.first(),
                Some(&UnitKey::Store(entry_c)),
                "ledger tries older pending entry_c first"
            );
            assert_eq!(
                src.taken.get(1),
                Some(&UnitKey::Store(entry_d)),
                "after Pending with later_bytes=0, ledger must pass entry_c and move directly to entry_d"
            );
            assert_eq!(
                src.taken
                    .iter()
                    .filter(|k| **k == UnitKey::Store(entry_d))
                    .count(),
                1,
                "ledger must reclaim eligible victim entry_d"
            );
        }
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                rt.state_store
                    .store
                    .get(entry_c)
                    .is_some_and(|e| e.ram().is_some()),
                "pending entry_c keeps its RAM intact"
            );
            let entry_d_after = rt
                .state_store
                .store
                .get(entry_d)
                .expect("spilled entry_d stays indexed for its disk copy");
            assert!(
                entry_d_after.ram().is_none(),
                "eligible victim entry_d must have its RAM reclaimed"
            );
            assert_eq!(
                entry_d_after.state_bytes(),
                anchor_bytes - entry_d_ram_bytes,
                "spilled entry_d retains only its lineage_bytes in store"
            );
        }
        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
    }

    /// Round-4 Finding 4 regression: optional `DraftContextWindow` materialization failure inside
    /// `install_state_hit_sync` must be best-effort — target prefix restoration (Global KV, SWA,
    /// ShortConv) still succeeds cleanly, the affected sequence's draft windows are invalidated,
    /// and an AR follow-up turn (`enable_mtp: Some(false)`) completes from the cached target
    /// prefix (`cached_tokens > 0`) with bit-identical output!
    #[test]
    fn dflash2_cached_prefix_ar_followup_succeeds_when_draft_window_restore_fails() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        struct RestoreFailGuard;
        impl Drop for RestoreFailGuard {
            fn drop(&mut self) {
                super::FAIL_DRAFT_WINDOW_RESTORE_SEQ.with(|c| c.set(None));
                super::DRAFT_WINDOW_RESTORE_INJECTED_COUNT.with(|c| c.set(0));
            }
        }
        let _guard = RestoreFailGuard;

        let inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 4);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let shared_prompt = "alpha1-shared-prefix-0123456789abcdef0123456789";
        let greedy_ar_cfg = |owner: &str| {
            let mut cfg = scheduled_greedy_dflash2_config(owner, 10, "salt-dw-restore-best-effort");
            cfg.enable_mtp = Some(false);
            cfg
        };

        // 1. Seed a cached StateStore anchor at depth >= 32 carrying a complete PackedDraftWindow.
        let seed_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg(shared_prompt),
            greedy_ar_cfg("ar-restore-seed"),
        )
        .expect("seed AR turn");
        assert_eq!(seed_res.num_tokens, 10);
        assert!(
            sched
                .inner
                .paged
                .as_ref()
                .expect("paged")
                .state_store
                .store
                .entries()
                .any(|e| e.ram().is_some_and(|a| a.draft_window.is_some())),
            "seed turn must publish an anchor with a complete PackedDraftWindow"
        );

        // 2. Clean cached AR follow-up baseline (no error injected).
        let base_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            greedy_ar_cfg("ar-restore-base"),
        )
        .expect("clean AR follow-up");
        assert!(
            base_res.cached_tokens >= 32,
            "baseline AR follow-up must hit the cached prefix (got {})",
            base_res.cached_tokens
        );
        let base_seq = *sched
            .owner_sequences
            .get("ar-restore-base")
            .expect("base_seq");

        // 3. Inject DraftContextWindow restore failure for the next owner's `install_state_hit_sync`.
        let expected_inj_seq = base_seq + 1;
        super::DRAFT_WINDOW_RESTORE_INJECTED_COUNT.with(|c| c.set(0));
        super::FAIL_DRAFT_WINDOW_RESTORE_SEQ.with(|c| c.set(Some(expected_inj_seq)));
        let inj_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            greedy_ar_cfg("ar-restore-inj"),
        )
        .expect("AR follow-up must succeed cleanly when optional DraftContextWindow restore fails");
        super::FAIL_DRAFT_WINDOW_RESTORE_SEQ.with(|c| c.set(None));

        let inj_seq = *sched
            .owner_sequences
            .get("ar-restore-inj")
            .expect("inj_seq");
        assert_eq!(inj_seq, expected_inj_seq);
        assert_eq!(
            super::DRAFT_WINDOW_RESTORE_INJECTED_COUNT.with(|c| c.get()),
            1,
            "injected DraftContextWindow restore failure must have fired inside install_state_hit_sync"
        );
        assert_eq!(
            inj_res.cached_tokens, base_res.cached_tokens,
            "AR follow-up must still reuse the exact cached target prefix"
        );
        assert_eq!(inj_res.num_tokens, base_res.num_tokens);
        assert_eq!(
            inj_res.raw_text, base_res.raw_text,
            "AR follow-up must produce bit-identical output despite optional draft-window restore failure"
        );
        {
            let rt = sched.inner.paged.as_ref().expect("paged");
            assert!(
                !rt.block_boundary_draft_window.contains_key(&inj_seq),
                "failed optional draft-window restore must invalidate block_boundary_draft_window"
            );
        }
    }

    /// Round-5 Finding 2 regression: injecting a DFlash2 draft KV reconstruction failure
    /// (`FAIL_DRAFT_KV_RESTORE_SEQ`) on:
    /// 1. Scheduled DFlash2 prefix hit -> logs warning, invalidates draft window, falls back
    ///    cleanly to scheduled AR while KEEPING the restored target prefix (`cached_tokens > 0`),
    ///    and produces bit-identical output!
    /// 2. Exclusive greedy DFlash2 prefix hit -> logs warning, invalidates draft window, falls
    ///    back cleanly to cold prefill (`cached_tokens == 0`), and produces bit-identical output!
    #[test]
    fn dflash2_draft_kv_restore_failure_falls_back_cleanly_on_scheduled_and_exclusive() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        struct KvRestoreFailGuard;
        impl Drop for KvRestoreFailGuard {
            fn drop(&mut self) {
                super::FAIL_DRAFT_KV_RESTORE_SEQ.with(|c| c.set(None));
                super::DRAFT_KV_RESTORE_INJECTED_COUNT.with(|c| c.set(0));
            }
        }
        let _guard = KvRestoreFailGuard;

        let inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 4);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let shared_prompt = "alpha1-shared-prefix-0123456789abcdef0123456789";
        let salt = "salt-kv-restore-fail";

        // 1. Seed a cached StateStore anchor at depth >= 32 carrying a complete PackedDraftWindow.
        let seed_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            user_msg(shared_prompt),
            scheduled_greedy_dflash2_config("kv-fail-seed", 10, salt),
        )
        .expect("seed turn");
        assert_eq!(seed_res.num_tokens, 10);
        assert!(
            sched
                .inner
                .paged
                .as_ref()
                .expect("paged")
                .state_store
                .store
                .entries()
                .any(|e| e.ram().is_some_and(|a| a.draft_window.is_some())),
            "seed turn must publish an anchor with a complete PackedDraftWindow"
        );

        // 2A. Clean scheduled DFlash2 follow-up baseline (reuses target prefix AND speculates!).
        let waves_before_base = sched.inner.scheduled_dspark.total_verify_waves;
        let base_sched = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            scheduled_greedy_dflash2_config("kv-fail-sched-base", 10, salt),
        )
        .expect("clean scheduled DFlash2 follow-up");
        assert!(
            base_sched.cached_tokens >= 32,
            "baseline scheduled DFlash2 must hit cached prefix (got {})",
            base_sched.cached_tokens
        );
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > waves_before_base,
            "baseline scheduled DFlash2 must restore draft KV and speculate"
        );
        let sched_base_seq = *sched
            .owner_sequences
            .get("kv-fail-sched-base")
            .expect("sched_base_seq");

        // 2B. Inject DFlash2 draft KV restore failure on scheduled DFlash2 prefix hit -> must fall
        //     back cleanly to scheduled AR keeping `cached_tokens > 0` with identical output!
        let expected_sched_inj_seq = sched_base_seq + 1;
        let waves_before_inj = sched.inner.scheduled_dspark.total_verify_waves;
        super::DRAFT_KV_RESTORE_INJECTED_COUNT.with(|c| c.set(0));
        super::FAIL_DRAFT_KV_RESTORE_SEQ.with(|c| c.set(Some(expected_sched_inj_seq)));
        let inj_sched = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            scheduled_greedy_dflash2_config("kv-fail-sched-inj", 10, salt),
        )
        .expect("scheduled DFlash2 must fall back cleanly to AR on draft KV restore failure");
        super::FAIL_DRAFT_KV_RESTORE_SEQ.with(|c| c.set(None));

        let sched_inj_seq = *sched
            .owner_sequences
            .get("kv-fail-sched-inj")
            .expect("sched_inj_seq");
        assert_eq!(sched_inj_seq, expected_sched_inj_seq);
        assert_eq!(
            super::DRAFT_KV_RESTORE_INJECTED_COUNT.with(|c| c.get()),
            1,
            "injected failure must have fired inside begin_scheduled_dspark"
        );
        assert_eq!(
            inj_sched.cached_tokens, base_sched.cached_tokens,
            "scheduled fallback to AR must keep the restored target prefix (cached_tokens > 0)"
        );
        assert_eq!(
            sched.inner.scheduled_dspark.total_verify_waves, waves_before_inj,
            "scheduled fallback must run AR without launching speculative verify waves"
        );
        assert_eq!(inj_sched.num_tokens, base_sched.num_tokens);
        assert_eq!(
            inj_sched.raw_text, base_sched.raw_text,
            "scheduled AR fallback must match baseline greedy output"
        );

        // 3A. Clean exclusive greedy DFlash2 follow-up baseline (hits cached prefix).
        let excl_base = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            exclusive_dflash2_config("kv-fail-excl-base", 10, salt),
        )
        .expect("clean exclusive greedy DFlash2 follow-up");
        assert!(
            excl_base.cached_tokens >= 32,
            "baseline exclusive greedy DFlash2 must hit cached prefix (got {})",
            excl_base.cached_tokens
        );
        assert_eq!(excl_base.raw_text, base_sched.raw_text);
        let excl_base_seq = *sched
            .owner_sequences
            .get("kv-fail-excl-base")
            .expect("excl_base_seq");

        // 3B. Inject DFlash2 draft KV restore failure on exclusive greedy DFlash2 prefix hit ->
        //     must fall back cleanly to cold prefill (`cached_tokens == 0`) and succeed!
        let expected_excl_inj_seq = excl_base_seq + 1;
        super::DRAFT_KV_RESTORE_INJECTED_COUNT.with(|c| c.set(0));
        super::FAIL_DRAFT_KV_RESTORE_SEQ.with(|c| c.set(Some(expected_excl_inj_seq)));
        let inj_excl = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs(shared_prompt, "q2"),
            exclusive_dflash2_config("kv-fail-excl-inj", 10, salt),
        )
        .expect("exclusive greedy DFlash2 must fall back cleanly to cold prefill on draft KV restore failure");
        super::FAIL_DRAFT_KV_RESTORE_SEQ.with(|c| c.set(None));

        let excl_inj_seq = *sched
            .owner_sequences
            .get("kv-fail-excl-inj")
            .expect("excl_inj_seq");
        assert_eq!(excl_inj_seq, expected_excl_inj_seq);
        assert_eq!(
            super::DRAFT_KV_RESTORE_INJECTED_COUNT.with(|c| c.get()),
            1,
            "injected failure must have fired inside prime_dspark_prefix_state"
        );
        assert_eq!(
            inj_excl.cached_tokens, 0,
            "exclusive fallback must re-prefill cold from position 0"
        );
        assert_eq!(inj_excl.num_tokens, base_sched.num_tokens);
        assert_eq!(
            inj_excl.raw_text, base_sched.raw_text,
            "exclusive cold-prefill fallback must match baseline greedy output"
        );
    }

    /// Round-6 Finding 4 regression: once `materialize_final_token` commits the final token into
    /// target KV & ShortConv (`first_pos + 1`), any failure in the optional draft-side update
    /// (`dctx.append_taps`, `eval_state`, or missing taps) MUST be best-effort:
    /// - `materialize_final_token` returns `Ok(())` without aborting completed generation.
    /// - Target KV & ShortConv remain committed at `first_pos + 1`.
    /// - The sequence's parked draft context (`dspark_turn_contexts`) is removed and its
    ///   `draft_windows` + `block_boundary_draft_window` are invalidated so no stale draft state
    ///   survives at `first_pos`.
    #[test]
    fn materialize_final_token_survives_draft_update_failure_and_invalidates_draft_state() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::paged_stepper::PagedStepModel;
        use mlx_core::models::inkling2::dflash2::{Inkling2Dflash2Context, Inkling2DraftContext};
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedDecode;

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 1);
        let (orig_layers, width, slots) = {
            let draft = inner.dflash2.as_ref().expect("dflash2");
            (
                draft.config.target_layers.clone(),
                draft.config.context_width(),
                draft.config.sliding_window as u32,
            )
        };
        let prompt: Vec<u32> = (10u32..42u32).collect();

        // Helper: prime one sequence at `first_pos = 32` with live target KV + ShortConv,
        // matching parked DFlash2 context, and live + block-boundary draft windows.
        let prime_seq = |inner: &mut super::Inkling2Inner, seq_id: u32| {
            let prefix = mlx_core::models::inkling2::paged_forward::Inkling2PrefixState {
                effective_cached_prefix_len: 0,
                suffix_len: prompt.len(),
                full_tokens: prompt.clone(),
                cache_salt: 77 + u64::from(seq_id),
                live_continuation: false,
                reuse_cache: false,
                match_source: "none",
            };
            {
                let rt = inner.paged.as_mut().expect("paged");
                rt.active_seq = seq_id;
                rt.coordinator
                    .reset_scheduled_request(seq_id)
                    .expect("reset seq");
                rt.ensure_conv_state(seq_id, &inner.config)
                    .expect("conv state");
            }
            let draft_cfg = inner.dflash2.as_ref().expect("dflash2").config.clone();
            let mut ctx = Inkling2Dflash2Context::new(&draft_cfg);
            let _ = inner
                .paged_prefill_dflash2_with_taps(seq_id, &prompt, None, &prefix, &mut ctx)
                .expect("prefill dflash2");
            assert_eq!(ctx.committed_len() as u32, 32);
            inner
                .dspark_turn_contexts
                .insert(seq_id, Inkling2DraftContext::Dflash2(Box::new(ctx)));
            let rt = inner.paged.as_mut().expect("paged");
            let seed = mlx_core::array::MxArray::zeros(
                &[1, 32, i64::from(width)],
                Some(mlx_core::array::DType::BFloat16),
            )
            .expect("seed");
            rt.record_fused_draft_window(seq_id, 0, &seed, width, slots)
                .expect("seed draft window");
            assert_eq!(rt.coordinator.request_token_count_all(seq_id).unwrap(), 32);
            assert_eq!(rt.draft_windows.get(&seq_id).map(|w| w.end()), Some(32));
            assert!(rt.block_boundary_draft_window.contains_key(&seq_id));
        };

        // Case 1: Real `dctx.append_taps` error (extra bogus target visit -> `!taps.is_empty()`
        // but `taps.len() != draft.config.target_layers.len()`).
        prime_seq(&mut inner, 1);
        inner
            .dflash2
            .as_mut()
            .expect("dflash2")
            .config
            .target_layers
            .push(999);
        {
            let mut dec = Inkling2PagedDecode::new(&mut inner);
            dec.materialize_final_token(7)
                .expect("materialize_final_token must succeed even when draft append_taps fails");
        }
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert_eq!(
                rt.coordinator.request_token_count_all(1).unwrap(),
                33,
                "target KV sequence length must stay committed at first_pos + 1"
            );
            assert!(
                !inner.dspark_turn_contexts.contains_key(&1),
                "failed parked DFlash2 context must be dropped"
            );
            assert!(
                !rt.draft_windows.contains_key(&1)
                    && !rt.block_boundary_draft_window.contains_key(&1),
                "sequence draft windows must be invalidated after draft update failure"
            );
        }

        // Case 2: Missing taps (`taps.is_empty()`, e.g. only bogus visit in `target_layers`):
        // must also return `Ok(())`, commit `first_pos + 1`, drop parked context, and invalidate
        // draft windows rather than leaving stale draft state at `first_pos`.
        inner
            .dflash2
            .as_mut()
            .expect("dflash2")
            .config
            .target_layers = orig_layers;
        prime_seq(&mut inner, 2);
        inner
            .dflash2
            .as_mut()
            .expect("dflash2")
            .config
            .target_layers = vec![999];
        {
            let mut dec = Inkling2PagedDecode::new(&mut inner);
            dec.materialize_final_token(8)
                .expect("materialize_final_token must succeed when taps are empty");
        }
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert_eq!(
                rt.coordinator.request_token_count_all(2).unwrap(),
                33,
                "target KV sequence length must stay committed at first_pos + 1"
            );
            assert!(
                !inner.dspark_turn_contexts.contains_key(&2),
                "stale parked DFlash2 context must be dropped when taps are empty"
            );
            assert!(
                !rt.draft_windows.contains_key(&2)
                    && !rt.block_boundary_draft_window.contains_key(&2),
                "sequence draft windows must be invalidated when taps are empty"
            );
        }
    }

    /// Round-7 Finding 1 regression:
    /// 1. `inkling2_victim_units` derives `pages` from `PagedKVCacheAdapter::freed_by_marks` in
    ///    take order — blocks held by a live sequence advertise `0`, and blocks shared by two
    ///    stored anchors are counted ONCE (never double-counted).
    /// 2. Under `ram_cap > ram_len`, when a RAM-backed anchor has `(landed: true, chain_owed: true)`
    ///    and a patient page-only claim takes it (`Pending`), landing its Global KV chain MUST
    ///    automatically demote its RAM copy despite being under `ram_cap`, unmark its Global KV
    ///    blocks so they become immediately evictable, and allow a subsequent 2-block allocation.
    /// 3. An urgent page-only claim (`NeedTiming::Immediate`) against a RAM-backed
    ///    `(landed: true, chain_owed: true)` anchor erases it immediately, unmarks its Global KV
    ///    blocks, and returns `FreeOutcome::Met` with `pages == 2`.
    #[test]
    fn page_only_reclaim_demotes_under_cap_chain_owed_anchor_and_excludes_shared_blocks() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::governor::ledger::{
            Charge, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, FreePool, Ledger, Need,
            NeedTiming, ReachClass, Room, TakeRights, Taken, UnitKey, Victim, VictimQuery,
            VictimSource,
        };
        use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;
        use mlx_paged_attn::MakeRoom;

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        struct EmptyPool;
        impl FreePool for EmptyPool {
            fn charge(&self) -> Charge {
                Charge::default()
            }
            fn clear(&mut self) {}
        }
        struct RecordingSource<'a> {
            inner: &'a mut super::Inkling2Inner,
            taken: Vec<UnitKey>,
        }
        impl VictimSource for RecordingSource<'_> {
            fn units(&self, query: &VictimQuery) -> Vec<Victim> {
                self.inner.inkling2_victim_units(query, &[]).into_units()
            }
            fn take(&mut self, query: &VictimQuery, victim: &Victim) -> Taken {
                self.taken.push(victim.key.clone());
                self.inner.inkling2_take_victim(query, victim, &[])
            }
        }

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-r7-page-reclaim-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).expect("create temp_root");
        let _temp_guard = TempDirGuard(temp_root.clone());

        let mut inner = build_synthetic_dflash2_inner(256, None);
        let disk_opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root),
        };
        assert!(
            inner.attach_state_disk(&disk_opts, || None).is_some(),
            "temporary StateDisk tier must attach"
        );
        {
            let rt = inner.paged.as_mut().expect("paged");
            // Explicitly set a generous `ram_cap` (`ram_len <= ram_cap`) so `trim_ram_to_cap`
            // would NOT drop RAM on its own.
            rt.state_store.set_ram_cap(16);
        }

        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let tokens_a: Vec<u32> = (100u32..170u32).collect();
        let tokens_u: Vec<u32> = (500u32..570u32).collect();

        // 1. Seed a 2-block anchor (`entry_a`, depth 64) and a shared 1-block prefix anchor
        //    (`entry_prefix`, depth 32) on the same token lineage while `seq_id = 1` is still live.
        let (entry_prefix, entry_a) = {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.coordinator
                .record_tokens_all(1, &tokens_a)
                .expect("record a");
            let id_prefix = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    32,
                    701,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture prefix")
                .expect("id_prefix");
            let id_a = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    64,
                    701,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture a")
                .expect("id_a");
            (id_prefix, id_a)
        };

        let page_query = VictimQuery {
            rights: TakeRights {
                units: true,
                waits_for_writes: true,
                waits_for_landings: true,
                certain_reuse: super::CertainReuse::All,
                ..Default::default()
            },
            need: Need {
                pages: 2,
                ..Need::default()
            },
        };

        // While live `seq_id = 1` still holds `[B0, B1]`, NEITHER anchor can free any KV pages!
        {
            let runs = inner.inkling2_victim_units(&page_query, &[]);
            let p_prefix = runs
                .merged
                .iter()
                .find(|v| v.key == UnitKey::Store(entry_prefix))
                .expect("entry_prefix listed")
                .pages;
            let p_a = runs
                .merged
                .iter()
                .find(|v| v.key == UnitKey::Store(entry_a))
                .expect("entry_a listed")
                .pages;
            assert_eq!(
                p_prefix, 0,
                "blocks held by a live sequence must advertise 0 reclaimable pages"
            );
            assert_eq!(
                p_a, 0,
                "blocks held by a live sequence must advertise 0 reclaimable pages"
            );
        }

        // Release `seq_id = 1`: now `[B0, B1]` are cache-only and pinned ONLY by state marks.
        // Shared block `B0` must be credited ONCE in take order (`entry_prefix` first -> 0 because
        // `entry_a` still pins `B0`; `entry_a` second -> 2 for `[B0, B1]`), total == 2 (not 3!).
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator
                .release_request_all(1)
                .expect("release seq 1");
        }
        {
            let runs = inner.inkling2_victim_units(&page_query, &[]);
            let p_prefix = runs
                .merged
                .iter()
                .find(|v| v.key == UnitKey::Store(entry_prefix))
                .expect("entry_prefix listed")
                .pages;
            let p_a = runs
                .merged
                .iter()
                .find(|v| v.key == UnitKey::Store(entry_a))
                .expect("entry_a listed")
                .pages;
            assert_eq!(
                p_prefix, 0,
                "older prefix anchor cannot free shared ancestor B0 while entry_a still marks it"
            );
            assert_eq!(
                p_a, 2,
                "last anchor in take order owns the full shared closure (total 2, not 3)"
            );
        }

        // Remove `entry_prefix` so `entry_a` is the sole RAM anchor (`ram_len = 1 <= ram_cap = 16`).
        // Stage ONLY `entry_a`'s state blob and wait for it to land (`landed: true, chain_owed: true`).
        {
            let rt = inner.paged.as_mut().expect("paged");
            assert!(rt.state_store.store.remove(entry_prefix));
            rt.state_store.sync_marks(&rt.coordinator);
            assert_eq!(rt.state_store.ram_len(), 1);
            assert!(
                rt.state_store
                    .stage_entry(&rt.coordinator, entry_a, MakeRoom::Evict, true)
            );
            let deadline = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < deadline, "timed out landing entry_a blob");
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            let entry = rt.state_store.store.get(entry_a).unwrap();
            assert!(entry.ram().is_some());
            assert!(entry.disk().is_some_and(|c| c.landed && c.chain_owed));
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .evictable_blocks,
                0,
                "marked chain-owed anchor must pin its 2 Global KV blocks"
            );
        }

        let patient_spec = ClaimSpec {
            cls: ClaimClass::InService,
            request_id: 1,
            rank: ClaimRank {
                priority: 0,
                decoding: true,
                completed_tokens: 64,
                earliness: 1,
            },
            reach: ReachClass::Ordinary,
            timing: NeedTiming::CanWait,
        };
        let urgent_spec = ClaimSpec {
            timing: NeedTiming::Immediate,
            ..patient_spec
        };
        let mut ledger = Ledger::new();
        let patient_claim = ledger.open(patient_spec, 1);

        let takeable_before_claim = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();

        // 2. Patient page-only claim (`need.pages = 2, need.bytes = 0`): takes `Store(entry_a)`
        //    once, schedules under-cap RAM demotion on chain land, and ticks the owed KV chain.
        let claim_res = {
            let mut src = RecordingSource {
                inner: &mut inner,
                taken: Vec::new(),
            };
            let res = ledger.free(
                patient_claim,
                Need {
                    pages: 2,
                    ..Need::default()
                },
                Room::default(),
                &mut EmptyPool,
                &mut [&mut src],
            );
            assert_eq!(src.taken, vec![UnitKey::Store(entry_a)]);
            res
        };
        assert!(
            matches!(claim_res.outcome, FreeOutcome::Pending | FreeOutcome::Met),
            "page-only claim on chain-owed RAM anchor must never return Short (got {:?})",
            claim_res.outcome
        );

        // Finish landing the Global KV chain (still under `ram_cap = 16`!).
        {
            let rt = inner.paged.as_mut().expect("paged");
            let deadline = Instant::now() + Duration::from_secs(10);
            while rt
                .state_store
                .store
                .get(entry_a)
                .is_some_and(|e| e.disk().is_some_and(|c| c.chain_owed))
            {
                assert!(Instant::now() < deadline, "timed out landing entry_a chain");
                rt.state_store.chain_step(&rt.coordinator, deadline);
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            let entry = rt
                .state_store
                .store
                .get(entry_a)
                .expect("entry_a must stay indexed as durable SSD hit");
            assert!(
                entry.ram().is_none(),
                "under-cap RAM anchor MUST be demoted once its owed KV chain lands"
            );
            assert!(entry.disk().is_some_and(|c| c.landed && !c.chain_owed));
            assert_eq!(rt.state_store.ram_len(), 0);
            let tel = rt.coordinator.full_adapter().block_telemetry().unwrap();
            assert_eq!(
                tel.evictable_blocks, 2,
                "both Global KV blocks must immediately become evictable after under-cap demotion"
            );
            assert_eq!(
                rt.coordinator.full_adapter().takeable_blocks(),
                takeable_before_claim + 2,
                "takeable_blocks must increase by the 2 unmarked Global KV pages"
            );
            // Verify the unmarked KV blocks are genuinely allocatable for a new sequence.
            rt.coordinator.reset_scheduled_request(3).expect("reset 3");
            rt.coordinator
                .record_tokens_all(3, &(800u32..864u32).collect::<Vec<_>>())
                .expect("record new 2-block sequence");
            rt.coordinator
                .release_request_all(3)
                .expect("release seq 3");
        }

        // 3. Urgent page-only claim (`NeedTiming::Immediate`) against a RAM-backed
        //    `(landed: true, chain_owed: true)` anchor `entry_u`: must erase immediately and
        //    report `FreeOutcome::Met` with `pages == 2`!
        let entry_u = {
            let rt = inner.paged.as_mut().expect("paged");
            rt.state_store.clear_ram_and_checkpoints();
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .release_all_and_purge()
                .expect("purge before urgent page test");
            rt.coordinator.reset_scheduled_request(4).expect("reset 4");
            rt.coordinator
                .record_tokens_all(4, &tokens_u)
                .expect("record u");
            let id_u = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    4,
                    &tokens_u,
                    64,
                    702,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture u")
                .expect("id_u");
            rt.coordinator
                .release_request_all(4)
                .expect("release seq 4");
            assert!(
                rt.state_store
                    .stage_entry(&rt.coordinator, id_u, MakeRoom::Evict, true)
            );
            let deadline = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < deadline, "timed out landing entry_u blob");
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            let entry = rt.state_store.store.get(id_u).unwrap();
            assert!(entry.ram().is_some());
            assert!(entry.disk().is_some_and(|c| c.landed && c.chain_owed));
            id_u
        };

        let urgent_claim = ledger.open(urgent_spec, 1);
        let takeable_before_urgent = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();
        {
            let mut src = RecordingSource {
                inner: &mut inner,
                taken: Vec::new(),
            };
            let res = ledger.free(
                urgent_claim,
                Need {
                    pages: 2,
                    ..Need::default()
                },
                Room::default(),
                &mut EmptyPool,
                &mut [&mut src],
            );
            assert_eq!(
                res.outcome,
                FreeOutcome::Met,
                "urgent page-only claim must immediately free RAM-backed chain_owed anchor's pages"
            );
            assert_eq!(res.pages, 2);
            assert_eq!(src.taken, vec![UnitKey::Store(entry_u)]);
        }
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(rt.state_store.store.get(entry_u).is_none());
            assert_eq!(
                rt.coordinator.full_adapter().takeable_blocks(),
                takeable_before_urgent + 2
            );
        }
        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
    }

    /// Round-7 Finding 4 regression: a rolling/junction checkpoint readback or snapshot error
    /// inside `maybe_capture_rolling_checkpoint` during `paged_prefill_dflash2_with_taps` MUST be
    /// logged and treated as a non-fatal cache miss — exclusive DFlash2 prefill succeeds with
    /// bit-identical final logits and an intact live `Inkling2Dflash2Context` ready for drafting!
    #[test]
    fn exclusive_dflash2_prefill_survives_checkpoint_capture_failure() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::models::inkling2::dflash2::Inkling2Dflash2Context;
        use mlx_core::models::inkling2::paged_forward::Inkling2PrefixState;

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 1);
        let prompt: Vec<u32> = (10u32..50u32).collect(); // 40 tokens -> prompt junction at 32!
        let draft_cfg = inner.dflash2.as_ref().expect("dflash2").config.clone();

        // 1. Healthy baseline run (`reuse_cache = true`, geometry initialized):
        //    captures junction checkpoint at 32 and computes baseline final logits + draft chain.
        let prefix_base = Inkling2PrefixState {
            effective_cached_prefix_len: 0,
            suffix_len: prompt.len(),
            full_tokens: prompt.clone(),
            cache_salt: 808,
            live_continuation: false,
            reuse_cache: true,
            match_source: "none",
        };
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.active_seq = 1;
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.ensure_conv_state(1, &inner.config).expect("conv 1");
        }
        let mut ctx_base = Inkling2Dflash2Context::new(&draft_cfg);
        let logits_base = inner
            .paged_prefill_dflash2_with_taps(1, &prompt, None, &prefix_base, &mut ctx_base)
            .expect("healthy exclusive DFlash2 prefill");
        let logits_base_vec = logits_base.to_float32().expect("base logits f32").to_vec();
        assert_eq!(ctx_base.committed_len() as usize, prompt.len());
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .entries()
                .count(),
            1,
            "healthy baseline run must publish the prompt-junction checkpoint at 32"
        );
        let first_tok = logits_base
            .argmax(-1, Some(false))
            .expect("argmax")
            .item_at_int32(0)
            .expect("tok") as u32;
        let draft_base = {
            let mut view = inner.target_view();
            ctx_base
                .propose_greedy_chain(
                    inner.dflash2.as_ref().expect("dflash2"),
                    &mut view,
                    first_tok,
                    4,
                    false,
                    false,
                )
                .expect("baseline propose_greedy_chain")
                .draft_ids
        };

        // 2. Fault-injected run: clear store & unset `state_store.geometry` so
        //    `maybe_capture_rolling_checkpoint` -> `capture_boundary` fails at junction 32!
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.state_store.clear_ram_and_checkpoints();
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .release_all_and_purge()
                .expect("purge between runs");
            rt.state_store.geometry = None;
            rt.active_seq = 2;
            rt.coordinator.reset_scheduled_request(2).expect("reset 2");
            rt.ensure_conv_state(2, &inner.config).expect("conv 2");
        }
        let prefix_inj = Inkling2PrefixState {
            effective_cached_prefix_len: 0,
            suffix_len: prompt.len(),
            full_tokens: prompt.clone(),
            cache_salt: 809,
            live_continuation: false,
            reuse_cache: true,
            match_source: "none",
        };
        let mut ctx_inj = Inkling2Dflash2Context::new(&draft_cfg);
        let logits_inj = inner
            .paged_prefill_dflash2_with_taps(2, &prompt, None, &prefix_inj, &mut ctx_inj)
            .expect("exclusive DFlash2 prefill must survive rolling checkpoint capture failure");
        let logits_inj_vec = logits_inj.to_float32().expect("inj logits f32").to_vec();
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .entries()
                .count(),
            0,
            "injected capture failure must have skipped publishing into StateStore"
        );
        assert_eq!(
            logits_inj_vec, logits_base_vec,
            "final logits must be bit-identical despite checkpoint capture failure"
        );
        assert_eq!(
            ctx_inj.committed_len() as usize,
            prompt.len(),
            "live DFlash2 context must remain committed across the full prompt"
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(2)
                .unwrap(),
            prompt.len() as u32
        );
        let draft_inj = {
            let mut view = inner.target_view();
            ctx_inj
                .propose_greedy_chain(
                    inner.dflash2.as_ref().expect("dflash2"),
                    &mut view,
                    first_tok,
                    4,
                    false,
                    false,
                )
                .expect("fault-injected propose_greedy_chain must succeed")
                .draft_ids
        };
        assert_eq!(
            draft_inj, draft_base,
            "live DFlash2 context must draft bit-identical tokens after checkpoint capture failure"
        );
    }

    /// Round-8 Finding 1 regression: when the SSD writer hits a non-space I/O error and stops
    /// accepting tracked writes (`!disk.writable()`), any disk-only `chain_owed` entry can never
    /// land its Global KV blocks and must be retired immediately so its KV pages are unmarked and
    /// reclaimable, any RAM-backed `chain_owed` entry keeps its RAM copy while shedding its
    /// incomplete disk copy, and every already-durable (`landed && !chain_owed`) SSD entry is
    /// preserved and remains restorable from SSD.
    #[cfg(unix)]
    #[test]
    fn unwritable_disk_retires_disk_only_chain_owed_entry_and_preserves_durable_entry() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use std::os::unix::fs::PermissionsExt;

        use mlx_core::engine::governor::ledger::{
            Charge, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, FreePool, Ledger, Need,
            NeedTiming, ReachClass, Room, Stage, TakeRights, Taken, UnitKey, Victim, VictimQuery,
            VictimSource,
        };
        use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;
        use mlx_paged_attn::MakeRoom;

        struct PermsTempDirGuard {
            chmod_dir: Option<std::path::PathBuf>,
            root: std::path::PathBuf,
        }
        impl Drop for PermsTempDirGuard {
            fn drop(&mut self) {
                if let Some(ref dir) = self.chmod_dir {
                    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o755));
                }
                let _ = std::fs::remove_dir_all(&self.root);
            }
        }
        struct EmptyPool;
        impl FreePool for EmptyPool {
            fn charge(&self) -> Charge {
                Charge::default()
            }
            fn clear(&mut self) {}
        }
        struct RecordingSource<'a> {
            inner: &'a mut super::Inkling2Inner,
            taken: Vec<UnitKey>,
        }
        impl VictimSource for RecordingSource<'_> {
            fn units(&self, query: &VictimQuery) -> Vec<Victim> {
                self.inner.inkling2_victim_units(query, &[]).into_units()
            }
            fn take(&mut self, query: &VictimQuery, victim: &Victim) -> Taken {
                self.taken.push(victim.key.clone());
                self.inner.inkling2_take_victim(query, victim, &[])
            }
        }

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r8-unwritable-chain-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).expect("create temp_root");
        let mut guard = PermsTempDirGuard {
            chmod_dir: None,
            root: temp_root.clone(),
        };

        let mut inner = build_synthetic_dflash2_inner(512, None);
        let disk_opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root),
        };
        assert!(
            inner.attach_state_disk(&disk_opts, || None).is_some(),
            "temporary StateDisk tier must attach"
        );
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.state_store.set_ram_cap(16);
        }

        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let tokens_a: Vec<u32> = (1100u32..1170u32).collect();
        let query_a: Vec<u32> = (1100u32..1168u32).collect();
        let tokens_b: Vec<u32> = (1200u32..1270u32).collect();
        let tokens_c: Vec<u32> = (1300u32..1370u32).collect();
        let tokens_d: Vec<u32> = (1400u32..1470u32).collect();

        // 1. Entry A: durable SSD-only entry (`ram == None, landed == true, chain_owed == false`).
        let id_a = {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.coordinator
                .record_tokens_all(1, &tokens_a)
                .expect("record a");
            let id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    64,
                    811,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture a")
                .expect("id_a");
            rt.coordinator
                .release_request_all(1)
                .expect("release seq 1");
            assert!(
                rt.state_store
                    .stage_entry(&rt.coordinator, id, MakeRoom::Evict, true)
            );
            let deadline = Instant::now() + Duration::from_secs(10);
            while rt
                .state_store
                .store
                .get(id)
                .is_none_or(|e| e.disk().is_none_or(|c| !c.landed || c.chain_owed))
            {
                assert!(Instant::now() < deadline, "timed out landing durable A");
                rt.state_store.chain_step(&rt.coordinator, deadline);
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            assert_eq!(
                rt.state_store.reclaim_entry(&rt.coordinator, id),
                mlx_core::models::inkling2::state_disk::ReclaimOutcome::RamDropped
            );
            let entry_a = rt.state_store.store.get(id).expect("entry_a present");
            assert!(entry_a.ram().is_none());
            assert!(entry_a.disk().is_some_and(|c| c.landed && !c.chain_owed));
            id
        };

        // 2. Entry D: RAM-backed incomplete (`ram == Some, landed == true, chain_owed == true`)
        //    and Entry B: disk-only incomplete (`ram == None, landed == true, chain_owed == true`),
        //    both pinning their Global KV blocks in the allocator.
        let (id_b, id_d, id_c) = {
            let rt = inner.paged.as_mut().expect("paged");
            // Purge A's hot KV so only B, D, C live in the hot pool (and A is pure SSD).
            rt.coordinator.release_all_and_purge().expect("purge hot A");

            rt.coordinator.reset_scheduled_request(2).expect("reset 2");
            rt.coordinator
                .record_tokens_all(2, &tokens_b)
                .expect("record b");
            let id_b = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens_b,
                    64,
                    812,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture b")
                .expect("id_b");
            rt.coordinator
                .release_request_all(2)
                .expect("release seq 2");

            // RAM-demoting spill for B (`keep_ram = false`), wait for blob landing WITHOUT chain!
            assert_eq!(
                rt.state_store
                    .reclaim_entry_with_options(&rt.coordinator, id_b, false, false),
                mlx_core::models::inkling2::state_disk::ReclaimOutcome::Spilled
            );
            let deadline_b = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < deadline_b, "timed out landing B blob");
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline_b);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            {
                let entry_b = rt.state_store.store.get(id_b).expect("entry_b");
                assert!(entry_b.ram().is_none());
                assert!(entry_b.disk().is_some_and(|c| c.landed && c.chain_owed));
            }

            // Capture D and land ONLY its blob while keeping RAM (`ram == Some, chain_owed == true`).
            rt.coordinator.reset_scheduled_request(3).expect("reset 3");
            rt.coordinator
                .record_tokens_all(3, &tokens_d)
                .expect("record d");
            let id_d = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    3,
                    &tokens_d,
                    64,
                    813,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture d")
                .expect("id_d");
            rt.coordinator
                .release_request_all(3)
                .expect("release seq 3");
            assert!(
                rt.state_store
                    .stage_entry(&rt.coordinator, id_d, MakeRoom::Evict, true)
            );
            let deadline_d = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < deadline_d, "timed out landing D blob");
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline_d);
                rt.state_store.poll_offload(&rt.coordinator);
            }
            {
                let entry_d = rt.state_store.store.get(id_d).expect("entry_d");
                assert!(entry_d.ram().is_some());
                assert!(entry_d.disk().is_some_and(|c| c.landed && c.chain_owed));
            }

            // Capture C (RAM-only) to trigger a real terminal writer I/O error (`chmod 0555`).
            rt.coordinator.reset_scheduled_request(4).expect("reset 4");
            rt.coordinator
                .record_tokens_all(4, &tokens_c)
                .expect("record c");
            let id_c = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    4,
                    &tokens_c,
                    64,
                    814,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture c")
                .expect("id_c");
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .evictable_blocks,
                0,
                "B's 2 Global KV blocks must stay pinned before writer failure retires B"
            );

            // Make SSD directory read-only and stage C so the writer trips `tracked_failed`!
            let tier_root = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .root()
                .to_path_buf();
            std::fs::set_permissions(&tier_root, std::fs::Permissions::from_mode(0o555))
                .expect("chmod 0555");
            guard.chmod_dir = Some(tier_root);
            assert!(
                rt.state_store
                    .stage_entry(&rt.coordinator, id_c, MakeRoom::Evict, true)
            );
            let fail_deadline = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writable() {
                assert!(
                    Instant::now() < fail_deadline,
                    "timed out waiting for writer to trip tracked_failed"
                );
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(fail_deadline);
            }
            // Do NOT poll `state_store` yet: verify the Governor claim itself retires B cleanly!
            assert!(!rt.state_store.disk.as_ref().unwrap().writable());
            assert!(rt.state_store.store.get(id_b).is_some_and(
                |e| e.ram().is_none() && e.disk().is_some_and(|c| c.landed && c.chain_owed)
            ));
            (id_b, id_d, id_c)
        };

        // 3. Before any tick, `inkling2_victim_units` must list `StoreChain(id_b)` as immediately
        //    freeable (`Stage::FreeNow`, `later == false`) ahead of live RAM entries.
        let query = VictimQuery {
            rights: TakeRights {
                units: true,
                waits_for_writes: true,
                waits_for_landings: true,
                ..Default::default()
            },
            need: Need {
                pages: 2,
                ..Need::default()
            },
        };
        {
            let runs = inner.inkling2_victim_units(&query, &[]);
            let victim_b = runs
                .ahead
                .iter()
                .find(|v| v.key == UnitKey::StoreChain(id_b))
                .expect("unwritable disk-only chain_owed entry B must appear in ahead");
            assert_eq!(victim_b.stage, Stage::FreeNow);
            assert!(!victim_b.later);
            assert_eq!(victim_b.pages, 2);
        }

        // 4. Run a patient page-only Governor claim (`Need { pages: 2 }`): previously this returned
        //    `Pending` forever! Now it must retire B synchronously, unmark B's 2 Global KV pages,
        //    and return `FreeOutcome::Met` with `pages == 2`!
        let takeable_before = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();
        let mut ledger = Ledger::new();
        let claim = ledger.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 1,
                rank: ClaimRank {
                    priority: 0,
                    decoding: true,
                    completed_tokens: 64,
                    earliness: 1,
                },
                reach: ReachClass::Ordinary,
                timing: NeedTiming::CanWait,
            },
            1,
        );
        let claim_res = {
            let mut src = RecordingSource {
                inner: &mut inner,
                taken: Vec::new(),
            };
            let res = ledger.free(
                claim,
                Need {
                    pages: 2,
                    ..Need::default()
                },
                Room::default(),
                &mut EmptyPool,
                &mut [&mut src],
            );
            assert_eq!(src.taken, vec![UnitKey::StoreChain(id_b)]);
            res
        };
        assert_eq!(
            claim_res.outcome,
            FreeOutcome::Met,
            "page-only claim must resolve unwritable disk-only chain_owed entry immediately"
        );
        assert_eq!(claim_res.pages, 2);

        // 5. Verify B is retired + unmarked, D kept its RAM copy while shedding its incomplete
        //    disk copy, C kept its RAM copy, and durable entry A is preserved & restorable!
        {
            let rt = inner.paged.as_mut().expect("paged");
            assert!(
                rt.state_store.store.get(id_b).is_none(),
                "disk-only incomplete entry B must be retired when writer is unwritable"
            );
            assert_eq!(
                rt.coordinator.full_adapter().takeable_blocks(),
                takeable_before + 2,
                "B's 2 Global KV pages must become immediately evictable"
            );
            let entry_d = rt
                .state_store
                .store
                .get(id_d)
                .expect("RAM-backed entry D must survive unwritable disk retirement");
            assert!(
                entry_d.ram().is_some(),
                "entry D's RAM copy must stay intact"
            );
            assert!(
                entry_d.disk().is_none(),
                "entry D's incomplete chain_owed DiskCopy must be stripped"
            );
            assert!(
                rt.state_store
                    .store
                    .get(id_c)
                    .is_some_and(|e| e.ram().is_some() && e.disk().is_none()),
                "entry C's RAM copy must survive failed write"
            );
            let entry_a = rt
                .state_store
                .store
                .get(id_a)
                .expect("durable SSD entry A must be preserved across writer failure");
            assert!(entry_a.ram().is_none());
            assert!(entry_a.disk().is_some_and(|c| c.landed && !c.chain_owed));

            let hit_a = rt
                .state_store
                .lookup_deepest_restorable(&rt.coordinator, &query_a, 811)
                .expect("durable SSD entry A must remain restorable after writer failure");
            assert_eq!(hit_a.id, id_a);
            let (_, from_ssd) = rt
                .state_store
                .load_anchor(&rt.coordinator, hit_a.id)
                .expect("durable SSD entry A blob must still decode cleanly");
            assert!(from_ssd);
        }

        if let Some(dir) = guard.chmod_dir.take() {
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755))
                .expect("restore 0755");
        }
        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
    }

    /// Round-8 Finding 2 regression:
    /// 1. Urgent page-only Governor claim (`NeedTiming::Immediate`, `need.pages > 0, need.bytes == 0`)
    ///    against a fresh RAM-only anchor whose Global KV chain is NOT on SSD must erase it
    ///    immediately instead of starting a spill with `chain_owed == true` (which frees 0 pages
    ///    and causes `FreeOutcome::Short`), returning `FreeOutcome::Met` with `pages == 2`.
    /// 2. Urgent byte-only Governor claim (`NeedTiming::Immediate`, `need.bytes > 0, need.pages == 0`)
    ///    against a fresh RAM-only anchor still immediately spills to SSD and drops RAM.
    #[test]
    fn urgent_page_only_claim_erases_ram_only_anchor_while_byte_claim_spills() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::governor::ledger::{
            Charge, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, FreePool, Ledger, Need,
            NeedTiming, ReachClass, Room, Taken, UnitKey, Victim, VictimQuery, VictimSource,
        };
        use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        struct EmptyPool;
        impl FreePool for EmptyPool {
            fn charge(&self) -> Charge {
                Charge::default()
            }
            fn clear(&mut self) {}
        }
        struct RecordingSource<'a> {
            inner: &'a mut super::Inkling2Inner,
            taken: Vec<UnitKey>,
        }
        impl VictimSource for RecordingSource<'_> {
            fn units(&self, query: &VictimQuery) -> Vec<Victim> {
                self.inner.inkling2_victim_units(query, &[]).into_units()
            }
            fn take(&mut self, query: &VictimQuery, victim: &Victim) -> Taken {
                self.taken.push(victim.key.clone());
                self.inner.inkling2_take_victim(query, victim, &[])
            }
        }

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r8-urgent-page-vs-byte-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).expect("create temp_root");
        let _temp_guard = TempDirGuard(temp_root.clone());

        let mut inner = build_synthetic_dflash2_inner(256, None);
        let disk_opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root),
        };
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let urgent_spec = ClaimSpec {
            cls: ClaimClass::InService,
            request_id: 1,
            rank: ClaimRank {
                priority: 0,
                decoding: true,
                completed_tokens: 64,
                earliness: 1,
            },
            reach: ReachClass::Ordinary,
            timing: NeedTiming::Immediate,
        };
        let mut ledger = Ledger::new();

        // 1. Fresh RAM-only anchor `entry_p` (chain NOT on SSD) under an urgent PAGE-only claim.
        let tokens_p: Vec<u32> = (2100u32..2170u32).collect();
        let entry_p = {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.coordinator
                .record_tokens_all(1, &tokens_p)
                .expect("record p");
            let id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_p,
                    64,
                    821,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture p")
                .expect("entry_p");
            rt.coordinator
                .release_request_all(1)
                .expect("release seq 1");
            assert!(
                rt.state_store
                    .store
                    .get(id)
                    .is_some_and(|e| e.ram().is_some() && e.disk().is_none())
            );
            id
        };
        let takeable_before_p = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();
        let claim_p = ledger.open(urgent_spec, 1);
        let res_p = {
            let mut src = RecordingSource {
                inner: &mut inner,
                taken: Vec::new(),
            };
            let res = ledger.free(
                claim_p,
                Need {
                    pages: 2,
                    ..Need::default()
                },
                Room::default(),
                &mut EmptyPool,
                &mut [&mut src],
            );
            assert_eq!(src.taken, vec![UnitKey::Store(entry_p)]);
            res
        };
        assert_eq!(
            res_p.outcome,
            FreeOutcome::Met,
            "urgent page-only claim must erase fresh RAM-only anchor instead of spilling with chain_owed=true"
        );
        assert_eq!(res_p.pages, 2);
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                rt.state_store.store.get(entry_p).is_none(),
                "fresh RAM-only anchor must be erased immediately to unmark Global KV pages"
            );
            assert!(
                !rt.state_store.disk.as_ref().unwrap().writing(),
                "urgent page-only claim must not start a zero-page spill"
            );
            assert_eq!(
                rt.coordinator.full_adapter().takeable_blocks(),
                takeable_before_p + 2
            );
        }

        // 2. Fresh RAM-only anchor `entry_b` (chain NOT on SSD) under an urgent BYTE-only claim:
        //    must still immediately spill to SSD and drop RAM!
        let tokens_b: Vec<u32> = (2200u32..2270u32).collect();
        let entry_b = {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator
                .release_all_and_purge()
                .expect("purge before byte test");
            rt.coordinator.reset_scheduled_request(2).expect("reset 2");
            rt.coordinator
                .record_tokens_all(2, &tokens_b)
                .expect("record b");
            let id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens_b,
                    64,
                    822,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture b")
                .expect("entry_b");
            rt.coordinator
                .release_request_all(2)
                .expect("release seq 2");
            id
        };
        let claim_b = ledger.open(urgent_spec, 1);
        let res_b = {
            let mut src = RecordingSource {
                inner: &mut inner,
                taken: Vec::new(),
            };
            let res = ledger.free(
                claim_b,
                Need {
                    bytes: 1,
                    ..Need::default()
                },
                Room::default(),
                &mut EmptyPool,
                &mut [&mut src],
            );
            assert_eq!(src.taken, vec![UnitKey::Store(entry_b)]);
            res
        };
        assert_eq!(res_b.outcome, FreeOutcome::Met);
        assert!(
            res_b.now_bytes > 0,
            "urgent byte-only claim must reclaim RAM bytes immediately via spill"
        );
        {
            let rt = inner.paged.as_ref().expect("paged");
            let entry = rt
                .state_store
                .store
                .get(entry_b)
                .expect("byte-only urgent spill must retain entry_b on SSD");
            assert!(entry.ram().is_none(), "RAM copy must be dropped on spill");
            assert!(
                entry.disk().is_some_and(|c| c.chain_owed),
                "byte-only urgent spill starts SSD write with chain_owed"
            );
            assert!(rt.state_store.disk.as_ref().unwrap().writing());
        }

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
    }

    /// Round-8 Finding 4 regression: BOTH scheduled prefill paths in `run_paged_prefill_pass`
    /// (the fast unbounded `budget_ms == None` path AND the resumable multi-step `budget_ms ==
    /// Some(...)` path) must treat rolling/junction checkpoint capture errors as non-fatal
    /// best-effort cache misses — never aborting prefill after target KV & ShortConv commit — and
    /// produce bit-identical final logits compared to the healthy capture run.
    #[test]
    fn scheduled_prefill_paths_survive_checkpoint_capture_failure() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 128, 1);
        let prompt: Vec<u32> = (20u32..60u32).collect(); // 40 tokens -> prompt junction at 32!
        let gen_stream = mlx_core::stream::Stream::generation();

        // 1. Healthy baseline run (`budget_ms = None`, `reuse_cache = true`, geometry intact).
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.active_seq = 1;
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.ensure_conv_state(1, &inner.config).expect("conv 1");
        }
        let logits_base = match inner
            .run_paged_prefill_pass(1, &prompt, 0, prompt.len(), 901, true, gen_stream, None)
            .expect("healthy scheduled prefill")
        {
            ScheduledPrefillPass::Done(Some(l)) => l,
            ScheduledPrefillPass::Done(None) => panic!("expected final logits on full prompt"),
            ScheduledPrefillPass::Paused => panic!("unbounded prefill must not pause"),
        };
        let logits_base_vec = logits_base.to_float32().expect("base logits f32").to_vec();
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .entries()
                .count(),
            1,
            "healthy baseline run must publish the prompt-junction checkpoint at 32"
        );

        // 2. Fault-injected fast path (`budget_ms = None`, `state_store.geometry = None`).
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.state_store.clear_ram_and_checkpoints();
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .release_all_and_purge()
                .expect("purge before fast path");
            rt.state_store.geometry = None;
            rt.active_seq = 2;
            rt.coordinator.reset_scheduled_request(2).expect("reset 2");
            rt.ensure_conv_state(2, &inner.config).expect("conv 2");
        }
        let logits_fast = match inner
            .run_paged_prefill_pass(2, &prompt, 0, prompt.len(), 902, true, gen_stream, None)
            .expect("fast scheduled prefill must survive checkpoint capture failure")
        {
            ScheduledPrefillPass::Done(Some(l)) => l,
            ScheduledPrefillPass::Done(None) => panic!("expected final logits on fast path"),
            ScheduledPrefillPass::Paused => panic!("unbounded prefill must not pause"),
        };
        let logits_fast_vec = logits_fast.to_float32().expect("fast logits f32").to_vec();
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .entries()
                .count(),
            0,
            "injected capture failure must skip publishing on fast scheduled prefill"
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(2)
                .unwrap(),
            prompt.len() as u32
        );
        assert_eq!(
            logits_fast_vec, logits_base_vec,
            "fast scheduled prefill logits must be bit-identical despite checkpoint capture failure"
        );

        // 3. Fault-injected resumable multi-step path (`budget_ms = Some(0.0)`,
        //    `state_store.geometry = None`).
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.state_store.clear_ram_and_checkpoints();
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .release_all_and_purge()
                .expect("purge before resumable path");
            rt.state_store.geometry = None;
            rt.active_seq = 3;
            rt.coordinator.reset_scheduled_request(3).expect("reset 3");
            rt.ensure_conv_state(3, &inner.config).expect("conv 3");
        }
        let mut passes = 0usize;
        let logits_resumable = loop {
            passes += 1;
            assert!(
                passes < 256,
                "resumable scheduled prefill exceeded expected pass count"
            );
            match inner
                .run_paged_prefill_pass(
                    3,
                    &prompt,
                    0,
                    prompt.len(),
                    903,
                    true,
                    gen_stream,
                    Some(0.0),
                )
                .expect("resumable scheduled prefill must survive checkpoint capture failure")
            {
                ScheduledPrefillPass::Paused => {}
                ScheduledPrefillPass::Done(Some(l)) => break l,
                ScheduledPrefillPass::Done(None) => {
                    panic!("expected final logits on resumable path")
                }
            }
        };
        assert!(
            !inner.prefill_runs.contains_key(&3),
            "completed resumable prefill must clear prefill_runs entry"
        );
        let logits_resumable_vec = logits_resumable
            .to_float32()
            .expect("resumable logits f32")
            .to_vec();
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .entries()
                .count(),
            0,
            "injected capture failure must skip publishing on resumable scheduled prefill"
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(3)
                .unwrap(),
            prompt.len() as u32
        );
        assert_eq!(
            logits_resumable_vec, logits_base_vec,
            "resumable scheduled prefill logits must be bit-identical despite checkpoint capture failure"
        );
    }

    /// Round-9 Finding 1 regression:
    /// `UnitKey::DeadLeaves` is strictly a byte-reclaim unit (`pages: 0`) because
    /// `release_cached_extent` SHRINKS the pool instead of freeing allocatable pages.
    /// On a multi-victim page-only claim requesting `2 * K` pages across two `StateStore` anchors
    /// (`entry_a` and `entry_b`, each pinning `K = 2` distinct Global KV blocks) with extent
    /// growth enabled:
    /// - `DeadLeaves` is NEVER taken (so the pool is never shrunk mid-claim and pages are never
    ///   double-credited),
    /// - BOTH `Store(entry_a)` and `Store(entry_b)` are taken,
    /// - `res.outcome == FreeOutcome::Met` with `res.pages >= 2 * K`,
    /// - `full.takeable_blocks() >= 2 * K` and actually allocating a `2 * K`-block sequence
    ///   succeeds in-place without growing the pool!
    ///
    /// Also verifies that a byte-only claim still emits `DeadLeaves` with `pages == 0` and
    /// reclaims pool extent bytes when shrinkable extents exist.
    #[test]
    fn governor_multi_victim_page_claim_skips_dead_leaves_and_frees_both_anchors() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::governor::ledger::{
            Charge, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, FreePool, Ledger, Need,
            NeedTiming, ReachClass, Reserves, Room, TakeRights, Taken, UnitKey, Victim,
            VictimQuery, VictimSource,
        };
        use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;

        struct EmptyPool;
        impl FreePool for EmptyPool {
            fn charge(&self) -> Charge {
                Charge::default()
            }
            fn clear(&mut self) {}
        }
        struct RecordingSource<'a> {
            inner: &'a mut super::Inkling2Inner,
            taken: Vec<UnitKey>,
        }
        impl VictimSource for RecordingSource<'_> {
            fn units(&self, query: &VictimQuery) -> Vec<Victim> {
                self.inner.inkling2_victim_units(query, &[]).into_units()
            }
            fn take(&mut self, query: &VictimQuery, victim: &Victim) -> Taken {
                self.taken.push(victim.key.clone());
                self.inner.inkling2_take_victim(query, victim, &[])
            }
        }

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 8, 4);
        // Replace the fixed-size synthetic coordinator with an extent-grown coordinator
        // (`initial_blocks = K = 2 < max_blocks = 3 * K = 6`, `extent = K = 2`) so
        // `try_grow_pool(2 * K)` reaches the ceiling `3 * K` (2 shrinkable extents above runway)
        // and the post-reclaim `2 * K`-block allocation CANNOT grow — it MUST fit into the
        // reclaimed blocks in place!
        const K: u32 = 2;
        const BS: usize = 32;
        {
            use mlx_core::models::inkling2::kv_cache::{
                Inkling2KVCacheCoordinator, default_inkling2_kv_format,
            };
            use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
            use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;

            let recency = Arc::clone(&inner.cache_recency);
            let coord = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
                &inner.config,
                default_inkling2_kv_format(),
                BS as u32,
                256,
                32,
                4,
                K,
                3 * K,
                K,
                Arc::clone(&recency),
            )
            .expect("new_extent_grown_for_test");
            let mut rt = Inkling2PagedRuntime::from_coordinator(coord, 32, recency);
            let geom = Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator)
                .expect("geom");
            rt.state_store.set_geometry(geom);
            inner.paged = Some(rt);
        }
        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let tokens_a: Vec<u32> = (100u32..(100 + K * BS as u32)).collect();
        let tokens_b: Vec<u32> = (400u32..(400 + K * BS as u32)).collect();
        let tokens_new: Vec<u32> = (700u32..(700 + 2 * K * BS as u32)).collect();

        // Grow by 2 extents (`2 * K = 4` blocks above runway) so `cached_extent_bytes(true, &[])`
        // becomes > 0 as soon as `K = 2` blocks become evictable!
        // Pin the runway blocks with live sequences so ONLY the `2 * K = 4` newly grown blocks are
        // free for `entry_a` and `entry_b`.
        let (entry_a, entry_b, pool_blocks_before_claim) = {
            let rt = inner.paged.as_mut().expect("paged");
            let runway = rt
                .coordinator
                .full_adapter()
                .block_telemetry()
                .expect("telemetry")
                .total_blocks;
            assert!(
                rt.coordinator.full_adapter_mut().try_grow_pool(2 * K),
                "grow full KV pool by 2 extents above runway"
            );
            let total_after_grow = rt
                .coordinator
                .full_adapter()
                .block_telemetry()
                .expect("telemetry after grow")
                .total_blocks;
            assert!(
                total_after_grow >= runway + 2 * K,
                "grown pool must have at least 2*K blocks above runway"
            );

            // Pin all blocks outside the final `2 * K` blocks with live sequence(s) so initially
            // 0 free and 0 evictable blocks remain once `entry_a` and `entry_b` are captured!
            let pin_blocks = total_after_grow - 2 * K;
            let mut next_pin_seq: u32 = 10;
            let mut remaining = pin_blocks;
            let mut tok_base: u32 = 10_000;
            while remaining > 0 {
                let take = remaining.min(8); // 8 * 32 = 256 == max_model_len
                let pin_tokens: Vec<u32> = (tok_base..(tok_base + take * BS as u32)).collect();
                rt.coordinator
                    .reset_scheduled_request(next_pin_seq)
                    .expect("reset pin seq");
                rt.coordinator
                    .full_adapter_mut()
                    .activate_request(next_pin_seq)
                    .expect("activate pin seq");
                rt.coordinator
                    .full_adapter_mut()
                    .record_tokens(&pin_tokens)
                    .expect("record pin tokens");
                tok_base += take * BS as u32 + 100;
                next_pin_seq += 1;
                remaining -= take;
            }
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_telemetry()
                    .expect("tel before capture")
                    .free_blocks,
                2 * K,
                "exactly 2*K free blocks must remain for entry_a and entry_b"
            );

            // Capture `entry_a` (K = 2 blocks) and release `seq 1`.
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.coordinator
                .record_tokens_all(1, &tokens_a)
                .expect("record a");
            let id_a = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    K * BS as u32,
                    901,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture a")
                .expect("id_a");
            rt.coordinator
                .release_request_all(1)
                .expect("release seq 1");

            // Capture `entry_b` (K = 2 distinct blocks) and release `seq 2`.
            rt.coordinator.reset_scheduled_request(2).expect("reset 2");
            rt.coordinator
                .record_tokens_all(2, &tokens_b)
                .expect("record b");
            let id_b = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens_b,
                    K * BS as u32,
                    902,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture b")
                .expect("id_b");
            rt.coordinator
                .release_request_all(2)
                .expect("release seq 2");

            let tel = rt
                .coordinator
                .full_adapter()
                .block_telemetry()
                .expect("tel armed");
            assert_eq!(tel.free_blocks, 0, "0 free blocks before claim");
            assert_eq!(tel.evictable_blocks, 0, "0 evictable blocks before claim");
            assert_eq!(
                rt.coordinator.full_adapter().takeable_blocks(),
                0,
                "0 takeable blocks before claim"
            );
            (id_a, id_b, tel.total_blocks)
        };

        // Run a Governor `ledger::free` page-only claim requesting `2 * K` pages (requiring BOTH
        // `entry_a` and `entry_b`!).
        let mut ledger = Ledger::new();
        let claim = ledger.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 91,
                rank: ClaimRank {
                    priority: 0,
                    decoding: true,
                    completed_tokens: 64,
                    earliness: 1,
                },
                reach: ReachClass::Ordinary,
                timing: NeedTiming::Immediate,
            },
            1,
        );
        let mut src = RecordingSource {
            inner: &mut inner,
            taken: Vec::new(),
        };
        let res = ledger.free(
            claim,
            Need {
                pages: 2 * K,
                ..Need::default()
            },
            Room::default(),
            &mut EmptyPool,
            &mut [&mut src],
        );
        assert_eq!(
            res.outcome,
            FreeOutcome::Met,
            "multi-victim page-only claim must succeed"
        );
        assert!(
            res.pages >= 2 * K,
            "claim must credit at least 2*K pages (got {})",
            res.pages
        );
        assert!(
            !src.taken.contains(&UnitKey::DeadLeaves),
            "DeadLeaves must NEVER be taken during a page-only claim (taken={:?})",
            src.taken
        );
        assert!(
            src.taken.contains(&UnitKey::Store(entry_a)),
            "Store(entry_a) must be taken (taken={:?})",
            src.taken
        );
        assert!(
            src.taken.contains(&UnitKey::Store(entry_b)),
            "Store(entry_b) must be taken (taken={:?})",
            src.taken
        );

        // Verify the pool was NOT shrunk and actually has `>= 2 * K` allocatable pages so
        // allocating a new `2 * K`-block sequence succeeds without growing the pool!
        {
            let rt = inner.paged.as_mut().expect("paged");
            let full = rt.coordinator.full_adapter();
            let tel = full.block_telemetry().expect("tel after claim");
            assert_eq!(
                tel.total_blocks, pool_blocks_before_claim,
                "page-only claim must NOT shrink the KV pool"
            );
            assert!(
                full.takeable_blocks() >= 2 * K,
                "at least 2*K blocks must be takeable after claim (got {})",
                full.takeable_blocks()
            );

            // Also verify byte-only claim sees `DeadLeaves` with `pages == 0` and reclaims bytes!
            let byte_query = VictimQuery {
                rights: TakeRights {
                    units: true,
                    reserves: Reserves::None,
                    ..Default::default()
                },
                need: Need {
                    bytes: 1,
                    ..Need::default()
                },
            };
            let byte_runs = inner.inkling2_victim_units(&byte_query, &[]);
            let dl = byte_runs
                .ahead
                .iter()
                .find(|v| v.key == UnitKey::DeadLeaves)
                .expect("byte-only claim must emit DeadLeaves when shrinkable extent exists");
            assert!(dl.bytes > 0);
            assert_eq!(dl.pages, 0, "DeadLeaves must always advertise pages == 0");

            // Now allocate a new 2*K-block sequence in place (no growth needed!).
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(3).expect("reset 3");
            rt.coordinator
                .full_adapter_mut()
                .activate_request(3)
                .expect("activate 3");
            rt.coordinator
                .full_adapter_mut()
                .record_tokens(&tokens_new)
                .expect("allocating 2*K blocks after multi-victim page reclaim must succeed");
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_telemetry()
                    .expect("tel after alloc")
                    .total_blocks,
                pool_blocks_before_claim,
                "allocation must fit into reclaimed blocks without growing the pool"
            );

            // Release seq 3 and verify taking DeadLeaves on a byte-only claim credits `pages == 0`.
            rt.coordinator
                .full_adapter_mut()
                .activate_request(3)
                .expect("activate 3 for release");
            rt.coordinator
                .full_adapter_mut()
                .release_request()
                .expect("release 3");
            let taken_dl = inner.inkling2_take_victim(&byte_query, dl, &[]);
            assert_eq!(taken_dl.outcome, FreeOutcome::Met);
            assert!(taken_dl.now_bytes > 0);
            assert_eq!(
                taken_dl.pages, 0,
                "taking DeadLeaves must credit 0 pages because it shrinks the pool"
            );
        }
    }

    /// Round-10 Finding 1 regression:
    /// When an extent-grown Global KV pool has completely empty tail extents above the runway
    /// (`free_extent_bytes(true) > 0`, `cached_extent_bytes(true, &[]) == 0`) alongside a useful
    /// `StateStore` anchor:
    /// - A byte-only Governor `ledger::free` claim emits `UnitKey::Extent` (`bytes > 0, pages == 0`)
    ///   ahead of `Store(entry_a)`, takes ONLY `UnitKey::Extent`, returns `FreeOutcome::Met` with
    ///   `now_bytes > 0` and `pages == 0`, shrinks the pool, and leaves the useful `StateStore`
    ///   anchor completely untouched in RAM.
    /// - A page-only claim (`need.pages > 0, need.bytes == 0`) skips `UnitKey::Extent` (`pages == 0`)
    ///   and reclaims `Store(entry_a)` in place without shrinking the pool.
    #[test]
    fn governor_byte_claim_reclaims_empty_global_kv_extents_before_states() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::governor::ledger::{
            Charge, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, FreePool, Ledger, Need,
            NeedTiming, ReachClass, Reserves, Room, TakeRights, Taken, UnitKey, Victim,
            VictimQuery, VictimSource,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;
        use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;

        struct EmptyPool;
        impl FreePool for EmptyPool {
            fn charge(&self) -> Charge {
                Charge::default()
            }
            fn clear(&mut self) {}
        }
        struct RecordingSource<'a> {
            inner: &'a mut super::Inkling2Inner,
            taken: Vec<UnitKey>,
        }
        impl VictimSource for RecordingSource<'_> {
            fn units(&self, query: &VictimQuery) -> Vec<Victim> {
                self.inner.inkling2_victim_units(query, &[]).into_units()
            }
            fn take(&mut self, query: &VictimQuery, victim: &Victim) -> Taken {
                self.taken.push(victim.key.clone());
                self.inner.inkling2_take_victim(query, victim, &[])
            }
        }

        const K: u32 = 2;
        const BS: usize = 32;
        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 8, 4);
        {
            let recency = Arc::clone(&inner.cache_recency);
            let coord = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
                &inner.config,
                default_inkling2_kv_format(),
                BS as u32,
                256,
                32,
                4,
                K,
                4 * K,
                K,
                Arc::clone(&recency),
            )
            .expect("new_extent_grown_for_test");
            let mut rt = Inkling2PagedRuntime::from_coordinator(coord, 32, recency);
            let geom = Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator)
                .expect("geom");
            rt.state_store.set_geometry(geom);
            inner.paged = Some(rt);
        }
        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let tokens_a: Vec<u32> = (100u32..(100 + K * BS as u32)).collect();

        // Capture one useful StateStore anchor (`entry_a`, K blocks in runway), release seq 1,
        // then grow the Global KV pool by 3 extents (`3 * K` blocks) so the tail above
        // `runway + keep_one` is entirely empty (`free_extent_bytes > 0`, `cached_extent_bytes == 0`).
        let (entry_a, blocks_before_byte_claim, free_bytes_before) = {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.coordinator
                .record_tokens_all(1, &tokens_a)
                .expect("record a");
            let id_a = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    K * BS as u32,
                    951,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture a")
                .expect("id_a");
            rt.coordinator
                .release_request_all(1)
                .expect("release seq 1");

            assert!(
                rt.coordinator.full_adapter_mut().try_grow_pool(3 * K),
                "grow full KV pool by 3 empty extents"
            );
            let full = rt.coordinator.full_adapter();
            let free_bytes = full.free_extent_bytes(true);
            let cached_bytes = full.cached_extent_bytes(true, &[]);
            assert!(
                free_bytes > 0,
                "grown empty tail above runway+keep_one must report free_extent_bytes > 0"
            );
            assert_eq!(
                cached_bytes, 0,
                "empty tail with no dead leaves must report cached_extent_bytes == 0"
            );
            let total_blocks = full
                .block_telemetry()
                .expect("telemetry before byte claim")
                .total_blocks;
            (id_a, total_blocks, free_bytes)
        };

        // Verify `inkling2_victim_units` emits `UnitKey::Extent` (bytes > 0, pages == 0) FIRST,
        // before `Store(entry_a)`, and emits no `DeadLeaves`.
        let byte_query = VictimQuery {
            rights: TakeRights {
                units: true,
                reserves: Reserves::None,
                ..Default::default()
            },
            need: Need {
                bytes: 1,
                ..Need::default()
            },
        };
        let byte_runs = inner.inkling2_victim_units(&byte_query, &[]);
        assert_eq!(
            byte_runs.ahead.first().map(|v| &v.key),
            Some(&UnitKey::Extent),
            "UnitKey::Extent must be emitted first in runs.ahead"
        );
        let ext_victim = &byte_runs.ahead[0];
        assert_eq!(ext_victim.bytes, free_bytes_before);
        assert_eq!(ext_victim.pages, 0);
        assert!(
            !byte_runs.ahead.iter().any(|v| v.key == UnitKey::DeadLeaves),
            "DeadLeaves must not be emitted when cached_extent_bytes == 0"
        );

        // 1. Run a byte-only Governor `ledger::free` claim: must take ONLY `UnitKey::Extent`
        //    and leave `entry_a` completely untouched!
        let mut ledger = Ledger::new();
        let byte_claim = ledger.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 92,
                rank: ClaimRank {
                    priority: 0,
                    decoding: true,
                    completed_tokens: 64,
                    earliness: 1,
                },
                reach: ReachClass::Ordinary,
                timing: NeedTiming::Immediate,
            },
            1,
        );
        let mut src = RecordingSource {
            inner: &mut inner,
            taken: Vec::new(),
        };
        let byte_res = ledger.free(
            byte_claim,
            Need {
                bytes: 1,
                ..Need::default()
            },
            Room::default(),
            &mut EmptyPool,
            &mut [&mut src],
        );
        assert_eq!(
            byte_res.outcome,
            FreeOutcome::Met,
            "byte-only claim must be satisfied by releasing empty Global KV extents"
        );
        assert!(
            byte_res.now_bytes > 0,
            "byte-only claim must report positive reclaimed extent bytes"
        );
        assert_eq!(
            byte_res.pages, 0,
            "releasing empty extents must credit 0 pages"
        );
        assert_eq!(
            src.taken,
            vec![UnitKey::Extent],
            "only UnitKey::Extent should be taken; useful StateStore anchor must stay untouched"
        );
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                rt.state_store
                    .store
                    .get(entry_a)
                    .is_some_and(|e| e.ram().is_some()),
                "useful StateStore anchor must remain intact in RAM after empty-extent byte claim"
            );
            let blocks_after = rt
                .coordinator
                .full_adapter()
                .block_telemetry()
                .expect("telemetry after byte claim")
                .total_blocks;
            assert!(
                blocks_after < blocks_before_byte_claim,
                "taking UnitKey::Extent must actually shrink the KV pool ({blocks_after} < {blocks_before_byte_claim})"
            );
        }

        // 2. Grow empty extents again so `free_extent_bytes(true) > 0`, then run a page-only
        //    claim (`need.pages == K, need.bytes == 0`): must SKIP `UnitKey::Extent` (`pages == 0`)
        //    and reclaim `Store(entry_a)` without shrinking the pool!
        let blocks_before_page_claim = {
            let rt = inner.paged.as_mut().expect("paged");
            assert!(
                rt.coordinator.full_adapter_mut().try_grow_pool(2 * K),
                "re-grow empty extents before page-only claim"
            );
            let full = rt.coordinator.full_adapter();
            assert!(
                full.free_extent_bytes(true) > 0,
                "empty extents must be present before page-only claim"
            );
            full.block_telemetry()
                .expect("telemetry before page claim")
                .total_blocks
        };
        let page_claim = ledger.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 93,
                rank: ClaimRank {
                    priority: 0,
                    decoding: true,
                    completed_tokens: 64,
                    earliness: 2,
                },
                reach: ReachClass::Ordinary,
                timing: NeedTiming::Immediate,
            },
            2,
        );
        let mut page_src = RecordingSource {
            inner: &mut inner,
            taken: Vec::new(),
        };
        let page_res = ledger.free(
            page_claim,
            Need {
                pages: K,
                ..Need::default()
            },
            Room::default(),
            &mut EmptyPool,
            &mut [&mut page_src],
        );
        assert_eq!(page_res.outcome, FreeOutcome::Met);
        assert!(page_res.pages >= K);
        assert!(
            !page_src.taken.contains(&UnitKey::Extent),
            "page-only claim must skip UnitKey::Extent because it advertises pages == 0 (taken={:?})",
            page_src.taken
        );
        assert!(
            page_src.taken.contains(&UnitKey::Store(entry_a)),
            "page-only claim must take Store(entry_a) (taken={:?})",
            page_src.taken
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .expect("paged")
                .coordinator
                .full_adapter()
                .block_telemetry()
                .expect("telemetry after page claim")
                .total_blocks,
            blocks_before_page_claim,
            "page-only claim must NOT shrink the KV pool"
        );
    }

    /// Round-11 Finding 1 regression:
    /// A mixed Governor claim (`need.bytes > 0 && need.pages > 0`, e.g., when a pool grow is
    /// denied) must NEVER emit or take `UnitKey::Extent` / `UnitKey::DeadLeaves`, leaving empty
    /// tail slots intact in the Global KV pool while reclaiming `Store(anchor)` so allocating
    /// the requested pages succeeds in place.
    #[test]
    fn governor_mixed_claim_never_reclaims_global_kv_extents() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::governor::ledger::{
            Charge, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, FreePool, Ledger, Need,
            NeedTiming, ReachClass, Reserves, Room, Stage, TakeRights, Taken, UnitKey, Victim,
            VictimQuery, VictimSource,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;
        use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;

        struct EmptyPool;
        impl FreePool for EmptyPool {
            fn charge(&self) -> Charge {
                Charge::default()
            }
            fn clear(&mut self) {}
        }
        struct RecordingSource<'a> {
            inner: &'a mut super::Inkling2Inner,
            taken: Vec<UnitKey>,
        }
        impl VictimSource for RecordingSource<'_> {
            fn units(&self, query: &VictimQuery) -> Vec<Victim> {
                self.inner.inkling2_victim_units(query, &[]).into_units()
            }
            fn take(&mut self, query: &VictimQuery, victim: &Victim) -> Taken {
                self.taken.push(victim.key.clone());
                self.inner.inkling2_take_victim(query, victim, &[])
            }
        }

        const K: u32 = 2;
        const BS: usize = 32;
        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 8, 4);
        {
            let recency = Arc::clone(&inner.cache_recency);
            let coord = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
                &inner.config,
                default_inkling2_kv_format(),
                BS as u32,
                512,
                32,
                4,
                K,
                4 * K,
                K,
                Arc::clone(&recency),
            )
            .expect("new_extent_grown_for_test");
            let mut rt = Inkling2PagedRuntime::from_coordinator(coord, 32, recency);
            let geom = Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator)
                .expect("geom");
            rt.state_store.set_geometry(geom);
            inner.paged = Some(rt);
        }
        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let tokens_a: Vec<u32> = (200u32..(200 + K * BS as u32)).collect();
        let (entry_a, blocks_before, free_bytes_before) = {
            let rt = inner.paged.as_mut().expect("paged");
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.coordinator
                .record_tokens_all(1, &tokens_a)
                .expect("record a");
            let id_a = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    K * BS as u32,
                    961,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture a")
                .expect("id_a");
            rt.coordinator
                .release_request_all(1)
                .expect("release seq 1");
            assert!(
                rt.coordinator.full_adapter_mut().try_grow_pool(3 * K),
                "grow full KV pool by 3 empty extents"
            );
            let full = rt.coordinator.full_adapter();
            let free_bytes = full.free_extent_bytes(true);
            assert!(free_bytes > 0, "empty tail extents must be present");
            let total_blocks = full
                .block_telemetry()
                .expect("telemetry before mixed claim")
                .total_blocks;
            (id_a, total_blocks, free_bytes)
        };

        let mixed_need = Need {
            bytes: 1,
            pages: K,
            ..Need::default()
        };
        let mixed_query = VictimQuery {
            rights: TakeRights {
                units: true,
                reserves: Reserves::None,
                certain_reuse: super::CertainReuse::All,
                ..Default::default()
            },
            need: mixed_need,
        };
        let mixed_units = inner.inkling2_victim_units(&mixed_query, &[]).into_units();
        assert!(
            !mixed_units
                .iter()
                .any(|v| matches!(v.key, UnitKey::Extent | UnitKey::DeadLeaves)),
            "mixed claim must not emit Extent or DeadLeaves (units={:?})",
            mixed_units.iter().map(|v| &v.key).collect::<Vec<_>>()
        );
        assert!(
            mixed_units
                .iter()
                .any(|v| v.key == UnitKey::Store(entry_a) && v.bytes > 0 && v.pages == K),
            "mixed claim must emit Store(entry_a) with bytes > 0 and pages == K"
        );

        // Defense-in-depth: direct `inkling2_take_victim` on Extent/DeadLeaves under a mixed
        // query must refuse to shrink the pool.
        for key in [UnitKey::Extent, UnitKey::DeadLeaves] {
            let dummy = Victim {
                key,
                stamp: 0,
                bytes: free_bytes_before,
                pages: 0,
                stage: Stage::FreeNow,
                later: false,
            };
            let taken = inner.inkling2_take_victim(&mixed_query, &dummy, &[]);
            assert_eq!(taken, Taken::default());
        }

        let mut ledger = Ledger::new();
        let claim = ledger.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 94,
                rank: ClaimRank {
                    priority: 0,
                    decoding: true,
                    completed_tokens: 64,
                    earliness: 1,
                },
                reach: ReachClass::Ordinary,
                timing: NeedTiming::Immediate,
            },
            1,
        );
        let mut src = RecordingSource {
            inner: &mut inner,
            taken: Vec::new(),
        };
        let res = ledger.free(
            claim,
            mixed_need,
            Room::default(),
            &mut EmptyPool,
            &mut [&mut src],
        );
        assert_eq!(res.outcome, FreeOutcome::Met);
        assert!(res.now_bytes > 0);
        assert!(res.pages >= K);
        assert!(
            !src.taken
                .iter()
                .any(|k| matches!(k, UnitKey::Extent | UnitKey::DeadLeaves)),
            "mixed claim must never take Extent or DeadLeaves (taken={:?})",
            src.taken
        );
        assert!(
            src.taken.contains(&UnitKey::Store(entry_a)),
            "mixed claim must take Store(entry_a) (taken={:?})",
            src.taken
        );

        // Empty tail slots remain intact and allocating all 4*K blocks (3*K tail + K reclaimed)
        // succeeds in place without shrinking or re-growing the pool.
        let rt = inner.paged.as_mut().expect("paged");
        assert_eq!(
            rt.coordinator
                .full_adapter()
                .block_telemetry()
                .expect("telemetry after mixed claim")
                .total_blocks,
            blocks_before
        );
        assert_eq!(
            rt.coordinator.full_adapter().free_extent_bytes(true),
            free_bytes_before
        );
        let tokens_new: Vec<u32> = (500u32..(500 + 4 * K * BS as u32)).collect();
        rt.coordinator.reset_scheduled_request(2).expect("reset 2");
        rt.coordinator
            .full_adapter_mut()
            .activate_request(2)
            .expect("activate 2");
        rt.coordinator
            .full_adapter_mut()
            .record_tokens(&tokens_new)
            .expect("allocating all 4*K blocks must succeed using intact tail + reclaimed anchor");
        assert_eq!(
            rt.coordinator
                .full_adapter()
                .block_telemetry()
                .expect("telemetry after alloc")
                .total_blocks,
            blocks_before
        );
    }

    /// Round-9 Finding 4 regression:
    /// Cache-opted-out AR sequences (`reuse_cache == false`) with a loaded DFlash2 draft model
    /// must NOT capture optional `draft_windows` / `block_boundary_draft_window` snapshots across:
    /// 1. Scheduled AR prefill (fast path AND resumable multi-step pass),
    /// 2. Batched AR decode (both solo opted-out AND mixed with a `reuse_cache == true` peer in
    ///    the same batch, while the opted-in peer STILL captures its draft window!),
    /// 3. `materialize_final_token` on an opted-out AR sequence,
    /// 4. Exclusive AR prefill and single decode on an opted-out sequence.
    #[test]
    fn cache_opted_out_ar_turn_skips_draft_window_snapshots() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::{DecodeStep, PagedBackend};
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefillPass;

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 8, 4);
        assert!(
            inner.dflash2.is_some(),
            "test requires a loaded DFlash2 draft model"
        );
        let gen_stream = mlx_core::stream::Stream::generation();

        let prompt_out: Vec<u32> = (10u32..46u32).collect(); // 36 tokens -> crosses 32-token boundary
        let prompt_in: Vec<u32> = (50u32..86u32).collect();

        // Register seq 1 (opted out), seq 2 (opted in), seq 3 (opted out, resumable), seq 4 (opted out, exclusive).
        {
            let rt = inner.paged.as_mut().expect("paged");
            for (seq_id, reuse) in [(1u32, false), (2u32, true), (3u32, false), (4u32, false)] {
                rt.coordinator
                    .reset_scheduled_request(seq_id)
                    .expect("reset seq");
                rt.ensure_conv_state(seq_id, &inner.config)
                    .expect("ensure conv");
                rt.seq_reuse_cache.insert(seq_id, reuse);
            }
        }

        // 1a. Scheduled AR prefill fast path: seq 1 (`reuse_cache = false`) vs seq 2 (`reuse_cache = true`).
        assert!(matches!(
            inner
                .run_paged_prefill_pass(
                    1,
                    &prompt_out,
                    0,
                    prompt_out.len(),
                    401,
                    false,
                    gen_stream,
                    None
                )
                .expect("fast prefill seq 1"),
            ScheduledPrefillPass::Done(Some(_))
        ));
        assert!(matches!(
            inner
                .run_paged_prefill_pass(
                    2,
                    &prompt_in,
                    0,
                    prompt_in.len(),
                    402,
                    true,
                    gen_stream,
                    None
                )
                .expect("fast prefill seq 2"),
            ScheduledPrefillPass::Done(Some(_))
        ));

        // 1b. Scheduled AR prefill resumable pass: seq 3 (`reuse_cache = false`, `budget_ms = Some(0.0)`).
        let mut passes = 0usize;
        loop {
            passes += 1;
            assert!(passes < 256, "resumable prefill exceeded pass limit");
            match inner
                .run_paged_prefill_pass(
                    3,
                    &prompt_out,
                    0,
                    prompt_out.len(),
                    403,
                    false,
                    gen_stream,
                    Some(0.0),
                )
                .expect("resumable prefill seq 3")
            {
                ScheduledPrefillPass::Paused => {}
                ScheduledPrefillPass::Done(Some(_)) => break,
                ScheduledPrefillPass::Done(None) => panic!("expected final logits for seq 3"),
            }
        }
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                !rt.draft_windows.contains_key(&1)
                    && !rt.block_boundary_draft_window.contains_key(&1),
                "opted-out fast AR prefill must create ZERO draft windows for seq 1"
            );
            assert!(
                !rt.draft_windows.contains_key(&3)
                    && !rt.block_boundary_draft_window.contains_key(&3),
                "opted-out resumable AR prefill must create ZERO draft windows for seq 3"
            );
            assert_eq!(
                rt.draft_windows.get(&2).map(|w| w.end()),
                Some(prompt_in.len() as u32),
                "opted-in fast AR prefill must capture draft_windows for seq 2"
            );
            assert!(
                rt.block_boundary_draft_window.contains_key(&2),
                "opted-in fast AR prefill must snapshot block_boundary_draft_window at 32 for seq 2"
            );
        }

        // 2a. Batched AR decode — solo opted-out batch (`seq 1`).
        let _ = inner
            .paged_decode_step_batched(&[(1, 17)])
            .expect("solo opted-out batched decode");
        let _ = inner.settle_paged_step(1).expect("settle seq 1");
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                !rt.draft_windows.contains_key(&1)
                    && !rt.block_boundary_draft_window.contains_key(&1),
                "solo opted-out batched AR decode must create ZERO draft windows for seq 1"
            );
        }

        // 2b. Batched AR decode — MIXED batch (`seq 1` opted out + `seq 2` opted in).
        let seq2_end_before = inner
            .paged
            .as_ref()
            .unwrap()
            .draft_windows
            .get(&2)
            .expect("seq 2 window")
            .end();
        let _ = inner
            .paged_decode_step_batched(&[(1, 18), (2, 18)])
            .expect("mixed batched decode");
        let _ = inner.settle_paged_step(1).expect("settle seq 1 mixed");
        let _ = inner.settle_paged_step(2).expect("settle seq 2 mixed");
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                !rt.draft_windows.contains_key(&1)
                    && !rt.block_boundary_draft_window.contains_key(&1),
                "opted-out row in mixed batched AR decode must create ZERO draft windows for seq 1"
            );
            assert_eq!(
                rt.draft_windows.get(&2).map(|w| w.end()),
                Some(seq2_end_before + 1),
                "opted-in peer in the SAME mixed batch must still advance its draft window"
            );
        }

        // 3. `materialize_final_token` on opted-out AR sequence (`seq 1`).
        inner.paged.as_mut().expect("paged").active_seq = 1;
        {
            let mut stepper = inner.begin_paged_decode().expect("begin_paged_decode");
            stepper
                .materialize_final(19)
                .expect("materialize_final seq 1");
        }
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                !rt.draft_windows.contains_key(&1)
                    && !rt.block_boundary_draft_window.contains_key(&1),
                "materialize_final_token on opted-out AR seq must create ZERO draft windows"
            );
        }

        // 4. Exclusive AR prefill + single decode on opted-out sequence (`seq 4`).
        let _ = inner
            .paged_prefill_sequence(4, &prompt_out, None)
            .expect("exclusive AR prefill seq 4");
        let _ = inner
            .paged_decode_step(4, 21)
            .expect("exclusive AR decode seq 4");
        let _ = inner.settle_paged_step(4).expect("settle seq 4");
        {
            let rt = inner.paged.as_ref().expect("paged");
            assert!(
                !rt.draft_windows.contains_key(&4)
                    && !rt.block_boundary_draft_window.contains_key(&4),
                "exclusive opted-out AR prefill + decode must create ZERO draft windows for seq 4"
            );
        }
    }

    /// Round-12 Finding 1 regression:
    /// Resident Inkling2 host-RAM state anchors (`swa_data`, `conv_data`, `draft_window`, lineage)
    /// are charged into `CacheLimitCoordinator::registered_pool_bytes()` (and thus into
    /// `Governor::charge()`). When a mixed KV grow claim (`need.bytes > 0 && need.pages > 0`)
    /// reclaims an older anchor whose KV blocks are still pinned by a live sequence (0 KV pages
    /// freed), `registered_pool_bytes()` and `Governor::snapshot().charged` drop by at least
    /// `taken.now_bytes` so the grow retry succeeds (or, if still short, the ledger continues to a
    /// later anchor that frees the needed `K` KV pages).

    #[test]
    fn governor_mixed_claim_credits_host_anchor_reclaim_in_registered_pools() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::engine::governor::governor::{Failure, Governor, ModelRegistration, Scope};
        use mlx_core::engine::governor::ledger::{
            ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, Need, NeedTiming, ReachClass, Taken,
            UnitKey, Victim, VictimQuery, VictimSource,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;
        use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;

        const ACTIVE: u64 = 16 << 20;
        const K: u32 = 2;
        const BS: usize = 32;

        struct RecordingSource<'a> {
            inner: &'a mut super::Inkling2Inner,
            taken: Vec<UnitKey>,
        }
        impl VictimSource for RecordingSource<'_> {
            fn units(&self, query: &VictimQuery) -> Vec<Victim> {
                self.inner.inkling2_victim_units(query, &[]).into_units()
            }
            fn take(&mut self, query: &VictimQuery, victim: &Victim) -> Taken {
                self.taken.push(victim.key.clone());
                self.inner.inkling2_take_victim(query, victim, &[])
            }
        }

        let coord = Arc::new(CacheLimitCoordinator::new_for_test());
        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 8, 4);
        {
            let recency = Arc::clone(&inner.cache_recency);
            let kv_coord = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
                &inner.config,
                default_inkling2_kv_format(),
                BS as u32,
                512,
                32,
                4,
                K,
                4 * K,
                K,
                Arc::clone(&recency),
            )
            .expect("new_extent_grown_for_test");
            let mut rt = Inkling2PagedRuntime::from_coordinator(kv_coord, 32, recency);
            let geom = Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator)
                .expect("geom");
            rt.state_store.set_geometry(geom);
            rt.state_store.attach_host_budget_to(Arc::clone(&coord));
            inner.paged = Some(rt);
        }
        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let tokens_a: Vec<u32> = (100u32..(100 + K * BS as u32)).collect();
        let tokens_b: Vec<u32> = (300u32..(300 + K * BS as u32)).collect();
        let (entry_a, entry_b, bytes_a, bytes_b) = {
            let rt = inner.paged.as_mut().expect("paged");
            // `entry_a` (older): keep seq 1 LIVE so its Global KV blocks are pinned (0 reclaimable pages).
            rt.coordinator.reset_scheduled_request(1).expect("reset 1");
            rt.coordinator
                .record_tokens_all(1, &tokens_a)
                .expect("record a");
            let id_a = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    K * BS as u32,
                    971,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture a")
                .expect("id_a");
            // `entry_b` (newer): release seq 2 so its `K` Global KV blocks are reclaimable.
            rt.coordinator.reset_scheduled_request(2).expect("reset 2");
            rt.coordinator
                .record_tokens_all(2, &tokens_b)
                .expect("record b");
            let id_b = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens_b,
                    K * BS as u32,
                    972,
                    StateClass::Ordinary,
                    None,
                )
                .expect("capture b")
                .expect("id_b");
            rt.coordinator
                .release_request_all(2)
                .expect("release seq 2");
            let ba = rt.state_store.store.get(id_a).expect("a").state_bytes();
            let bb = rt.state_store.store.get(id_b).expect("b").state_bytes();
            assert!(ba > 0 && bb > 0);
            assert_eq!(
                coord.registered_pool_bytes(),
                ba + bb,
                "resident host anchors must be charged into CacheLimitCoordinator"
            );
            (id_a, id_b, ba, bb)
        };

        let claim_spec = ClaimSpec {
            cls: ClaimClass::InService,
            request_id: 97,
            rank: ClaimRank {
                priority: 0,
                decoding: true,
                completed_tokens: 64,
                earliness: 1,
            },
            reach: ReachClass::Ordinary,
            timing: NeedTiming::Immediate,
        };

        // Case A: Tight hard_budget where freeing `entry_a`'s host bytes covers the `EngineBudget`
        // grow deficit even though `entry_a` frees 0 KV pages — grow retry MUST succeed!
        let extent_bytes = bytes_a;
        let deficit = (bytes_a / 2).max(1);
        let pools_before = coord.registered_pool_bytes();
        let hard_budget_a = ACTIVE + pools_before + extent_bytes - deficit;
        let gov_a = Governor::new(Arc::new(TestCoordGovernorIo {
            coord: Arc::clone(&coord),
            active: ACTIVE,
        }));
        let _reg_a = gov_a
            .register_model(ModelRegistration {
                model_id: 71,
                hard_budget: hard_budget_a,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("register gov_a");
        assert_eq!(gov_a.snapshot().charged, ACTIVE + pools_before);

        let claim_a = gov_a.open(claim_spec, 71);
        let _scope_a = Scope::enter(claim_a.claim());
        assert_eq!(
            gov_a.try_reserve(extent_bytes).err(),
            Some(Failure::EngineBudget)
        );
        let mixed_need_a = gov_a.need(
            claim_a.id(),
            Need {
                pages: K,
                kv: true,
                ..Need::default()
            },
        );
        assert_eq!(mixed_need_a.bytes, extent_bytes);
        assert_eq!(mixed_need_a.pages, K);
        let mut src_a = RecordingSource {
            inner: &mut inner,
            taken: Vec::new(),
        };
        let res_a = gov_a.free(claim_a.id(), mixed_need_a, &mut [&mut src_a]);
        assert_eq!(res_a.outcome, FreeOutcome::Met);
        assert_eq!(res_a.now_bytes, bytes_a);
        assert_eq!(res_a.pages, 0);
        assert_eq!(src_a.taken, vec![UnitKey::Store(entry_a)]);
        assert_eq!(
            pools_before - coord.registered_pool_bytes(),
            bytes_a,
            "reclaiming entry_a must drop registered_pool_bytes by at least now_bytes"
        );
        assert_eq!(
            gov_a.snapshot().charged,
            ACTIVE + bytes_b,
            "Governor::charged must drop by entry_a's host bytes"
        );
        let reservation = gov_a
            .try_reserve(extent_bytes)
            .expect("grow retry MUST succeed after host anchor reclaim lowers Governor::charged");
        drop(reservation);
        drop(_scope_a);
        drop(claim_a);

        // Case B: Deficit exceeds `entry_c`'s host bytes — ledger reclaims `entry_c` (0 pages)
        // AND continues to `entry_b` (frees `K` KV pages), dropping registered host bytes to 0.
        let entry_c = {
            let rt = inner.paged.as_mut().expect("paged");
            let id_c = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    K * BS as u32,
                    971,
                    StateClass::Checkpoint,
                    None,
                )
                .expect("capture c")
                .expect("id_c");
            assert_eq!(coord.registered_pool_bytes(), bytes_a + bytes_b);
            id_c
        };
        let huge_extent = 4 * bytes_a;
        let gov_b = Governor::new(Arc::new(TestCoordGovernorIo {
            coord: Arc::clone(&coord),
            active: ACTIVE,
        }));
        let _reg_b = gov_b
            .register_model(ModelRegistration {
                model_id: 72,
                hard_budget: ACTIVE + coord.registered_pool_bytes() + 1,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("register gov_b");
        let claim_b = gov_b.open(claim_spec, 72);
        let _scope_b = Scope::enter(claim_b.claim());
        assert_eq!(
            gov_b.try_reserve(huge_extent).err(),
            Some(Failure::EngineBudget)
        );
        let mixed_need_b = gov_b.need(
            claim_b.id(),
            Need {
                pages: K,
                kv: true,
                ..Need::default()
            },
        );
        let mut src_b = RecordingSource {
            inner: &mut inner,
            taken: Vec::new(),
        };
        let res_b = gov_b.free(claim_b.id(), mixed_need_b, &mut [&mut src_b]);
        assert_eq!(res_b.outcome, FreeOutcome::Met);
        assert!(res_b.pages >= K);
        assert_eq!(
            src_b.taken,
            vec![UnitKey::Store(entry_c), UnitKey::Store(entry_b)],
            "when entry_c bytes alone do not cover deficit, ledger must continue to entry_b for pages"
        );
        assert_eq!(
            coord.registered_pool_bytes(),
            0,
            "emptied state store must release its host-pool budget guard cleanly"
        );
        assert_eq!(gov_b.snapshot().charged, ACTIVE);
    }

    /// Round-12 Finding 2 regression:
    /// When a sequence already published a rolling checkpoint WITH a complete `DraftContextWindow`
    /// at boundary `B` and a later recapture at the exact same boundary `B` fails deferred
    /// `BoundaryDraftWindow::Device` packing (e.g. during scheduled preemption or turn-end
    /// `StateClass::Ordinary` promotion), `capture_boundary_inner` must preserve the existing
    /// complete checkpoint (never retire/replace it with `draft_window == None`), upgrade it to
    /// `Ordinary` when requested, and restore `DFlash2` speculation cleanly on short-suffix replay.
    #[test]
    fn dflash2_preempt_and_finalize_preserve_complete_checkpoint_on_draft_pack_error() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::models::inkling2::state_disk::BoundaryDraftWindow;
        use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;

        let tok = build_synthetic_inkling2_tokenizer();
        let msg_user_id = tok
            .inner()
            .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
            .expect("MESSAGE_USER id");
        // Draft sliding_window = 96 > replay suffix (< 32 tokens) so losing the saved
        // `DraftContextWindow` on preemption would force replay to fall back to AR decode.
        let inner = build_synthetic_dflash2_inner_with_window(512, Some(msg_user_id), 96, 4);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        // Short prompt (< 32 tokens) + 32 new tokens so live scheduled DFlash2 decode crosses
        // boundary 32 with a real `BoundaryDraftWindow::Device` while still decoding past 32.
        let cfg = scheduled_greedy_dflash2_config("owner-r12-preempt", 32, "salt-r12-preempt");
        let (reply, mut done_rx) = tokio::sync::oneshot::channel();
        tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::SessionStart {
            messages: user_msg("a"),
            config: cfg,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })))
        .expect("send SessionStart");

        // Drive until live scheduled DFlash2 decode has crossed boundary 32 AND computed > 32
        // tokens (so preemption replay has a non-empty short suffix `< 96` past boundary 32).
        let mut crossed_seq: Option<u32> = None;
        for _ in 0..64 {
            let _ = sched.drive(&mut rx);
            if let Ok(res) = done_rx.try_recv() {
                panic!("turn finished before boundary-32 preemption: {res:?}");
            }
            let rt = sched.inner.paged.as_ref().expect("paged");
            if let Some((&seq_id, _)) = rt.block_boundary_conv.iter().find(|(sid, hist)| {
                hist.current.0 == 32
                    && rt.coordinator.request_token_count_all(**sid).unwrap_or(0) > 32
            }) {
                assert!(
                    rt.block_boundary_draft_window.get(&seq_id).is_some_and(
                        |(b, w)| *b == 32 && matches!(w, BoundaryDraftWindow::Device(_))
                    ),
                    "seq {seq_id} must hold a live BoundaryDraftWindow::Device at boundary 32"
                );
                crossed_seq = Some(seq_id);
                break;
            }
        }
        let seq_id = crossed_seq.expect("turn must cross boundary 32 during decode");
        let cache_salt = sched
            .turn_mut(seq_id)
            .expect("running turn")
            .payload
            .params
            .cache_salt;

        // Publish a rolling `StateClass::Checkpoint` at boundary 32 WITH its complete
        // `DraftContextWindow` (recording `seq_checkpoints[seq_id] = cp_id`), mirroring a
        // sequence that published a rolling checkpoint and is then preempted at the same boundary.
        let (cp_id, orig_dw_bytes) = {
            let rt = sched.inner.paged.as_mut().expect("paged");
            assert_eq!(
                rt.state_store.store.entries().count(),
                0,
                "prompt < 32 tokens must not pre-populate StateStore before rolling checkpoint"
            );
            let (_, conv) = rt
                .current_block_boundary_conv(seq_id)
                .expect("boundary conv at 32");
            let tokens = rt
                .coordinator
                .full_adapter()
                .request_tokens_for(seq_id)
                .expect("recorded tokens")
                .to_vec();
            let draft_win = rt
                .block_boundary_draft_window
                .get(&seq_id)
                .filter(|(wb, _)| *wb == 32)
                .map(|(_, w)| w);
            let cp_id = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    seq_id,
                    &tokens,
                    32,
                    cache_salt,
                    StateClass::Checkpoint,
                    draft_win,
                    None,
                )
                .expect("rolling checkpoint capture at 32")
                .expect("cp_id");
            let entry = rt.state_store.store.get(cp_id).expect("cp entry");
            assert!(entry.checkpoint());
            let dw = entry
                .ram()
                .and_then(|a| a.draft_window.as_ref())
                .expect("rolling checkpoint at 32 must have complete DraftContextWindow");
            (cp_id, Arc::clone(&dw.bytes))
        };

        // Inject a deferred `BoundaryDraftWindow::Device` pack failure and preempt at boundary 32.
        // Because `cp_id` is ALREADY complete in RAM, early reuse skips readback and draft-window
        // packing completely (leaving `fail_next_draft_window_pack` unconsumed) while preserving it.
        sched
            .inner
            .paged
            .as_mut()
            .expect("paged")
            .state_store
            .fail_next_draft_window_pack = true;
        assert!(
            sched.preempt_running(seq_id),
            "preempt_running must preempt the running turn at boundary 32"
        );
        {
            let rt = sched.inner.paged.as_mut().expect("paged");
            assert!(
                std::mem::take(&mut rt.state_store.fail_next_draft_window_pack),
                "reusing an already-complete RAM checkpoint on preemption must skip draft-window packing"
            );
            let entry = rt
                .state_store
                .store
                .get(cp_id)
                .expect("complete rolling checkpoint must NOT be retired on preemption");
            assert!(entry.checkpoint());
            let dw = entry
                .ram()
                .and_then(|a| a.draft_window.as_ref())
                .expect("complete DraftContextWindow must survive preemption");
            assert_eq!(dw.bytes, orig_dw_bytes);
        }

        // Resume preemption replay: suffix is strictly shorter than draft sliding_window (96),
        // so DFlash2 speculation ONLY engages if the checkpoint's `DraftContextWindow` survived.
        let waves_before_resume = sched.inner.scheduled_dspark.total_verify_waves;
        sched.resume_preempted();
        let (cached_prefix, suffix_len) = {
            let turn = sched.turn_mut(seq_id).expect("replaying turn");
            (
                turn.payload.prefix.effective_cached_prefix_len,
                turn.payload.prefix.suffix_len,
            )
        };
        assert_eq!(cached_prefix, 32);
        assert!(
            suffix_len > 0 && suffix_len < 96,
            "replay suffix ({suffix_len}) must be shorter than draft sliding_window (96)"
        );
        let mut saw_dflash2_lane = false;
        let res = loop {
            if sched.inner.scheduled_dspark.seq_lanes.contains_key(&seq_id) {
                saw_dflash2_lane = true;
            }
            match done_rx.try_recv() {
                Ok(res) => break res.expect("replayed turn must succeed"),
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                    let _ = sched.drive(&mut rx);
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    panic!("turn reply channel closed");
                }
            }
        };
        assert!(
            saw_dflash2_lane
                && sched.inner.scheduled_dspark.total_verify_waves > waves_before_resume,
            "short-suffix preemption replay must restore DFlash2 speculation from preserved checkpoint"
        );
        assert_eq!(res.num_tokens, 32);

        // Part 2: Failed repack during `Checkpoint -> Ordinary` promotion at the same boundary
        // must ALSO preserve the complete `DraftContextWindow` while upgrading class to `Ordinary`.
        {
            let rt = sched.inner.paged.as_mut().expect("paged");
            let tokens: Vec<u32> = (400u32..464u32).collect();
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                sched.inner.config.num_layer_visits(),
                sched.inner.config.sconv_kernel_size,
                sched.inner.config.num_key_value_heads * sched.inner.config.head_dim,
                sched.inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .expect("conv");
            let draft_cfg = sched
                .inner
                .dflash2
                .as_ref()
                .expect("dflash2")
                .config
                .clone();
            let mut win = mlx_core::models::qwen3_5::draft_context::DraftContextWindow::new(
                draft_cfg.context_width(),
                draft_cfg.sliding_window as u32,
            )
            .expect("draft window");
            win.restart(0);
            let rows = mlx_core::array::MxArray::zeros(
                &[1, 32, i64::from(draft_cfg.context_width())],
                Some(mlx_core::array::DType::BFloat16),
            )
            .expect("zeros");
            win.store_rows(&rows, 0).expect("store_rows");
            let dev_win = BoundaryDraftWindow::Device(win);

            rt.coordinator
                .reset_scheduled_request(77)
                .expect("reset 77");
            rt.coordinator
                .record_tokens_all(77, &tokens)
                .expect("record 77");
            let cp2 = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    77,
                    &tokens,
                    32,
                    777,
                    StateClass::Checkpoint,
                    Some(&dev_win),
                    None,
                )
                .expect("capture cp2")
                .expect("cp2 id");
            let orig2 = rt
                .state_store
                .store
                .get(cp2)
                .and_then(|e| e.ram())
                .and_then(|a| a.draft_window.as_ref())
                .expect("cp2 complete dw")
                .bytes
                .clone();

            rt.state_store.fail_next_draft_window_pack = true;
            let promoted = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    77,
                    &tokens,
                    32,
                    777,
                    StateClass::Ordinary,
                    Some(&dev_win),
                    None,
                )
                .expect("promote cp2 via early reuse")
                .expect("promoted id");
            assert_eq!(promoted, cp2);
            assert!(
                std::mem::take(&mut rt.state_store.fail_next_draft_window_pack),
                "promoting an already-complete RAM checkpoint must skip draft-window packing"
            );
            let entry = rt.state_store.store.get(cp2).expect("cp2 entry");
            assert!(
                !entry.checkpoint(),
                "early reuse during Ordinary recapture must still upgrade Checkpoint -> Ordinary"
            );
            assert_eq!(
                entry
                    .ram()
                    .and_then(|a| a.draft_window.as_ref())
                    .expect("complete DraftContextWindow must survive Ordinary promotion")
                    .bytes,
                orig2
            );
        }
    }

    /// Round-13 Finding 1 regression: Governor admission (`try_reserve`) gates new captures
    /// before host RAM allocation, while recapturing an already-complete RAM checkpoint reuses
    /// it immediately with zero readback/packing/refusal even under a tight budget.
    #[test]
    fn capture_boundary_governor_admission_and_early_reuse() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::{BoundaryDraftWindow, Inkling2StateGeometry};
        use mlx_core::models::qwen3_5::dflash2_state::store::StateClass;
        use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;

        const ACTIVE: u64 = 16 << 20;
        let make_dev = |w: u32, s: u32, end: u32| -> BoundaryDraftWindow {
            let mut win = DraftContextWindow::new(w, s).expect("dw");
            win.restart(0);
            let rows = mlx_core::array::MxArray::zeros(
                &[1, i64::from(end), i64::from(w)],
                Some(mlx_core::array::DType::BFloat16),
            )
            .expect("zeros");
            win.store_rows(&rows, 0).expect("store_rows");
            BoundaryDraftWindow::Device(win)
        };
        let new_gov = |coord: &Arc<CacheLimitCoordinator>| {
            Governor::new(Arc::new(TestCoordGovernorIo {
                coord: Arc::clone(coord),
                active: ACTIVE,
            }))
        };
        let reg_spec = |model_id: u64, hard_budget: u64| ModelRegistration {
            model_id,
            hard_budget,
            untracked: 0,
            page_bytes: 1 << 20,
        };

        let coord = Arc::new(CacheLimitCoordinator::new_for_test());
        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let dcfg = inner.dflash2.as_ref().expect("dflash2").config.clone();
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            4,
            4,
            16,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom = Inkling2StateGeometry::from_coordinator_with_draft(
            &inner.config,
            &rt.coordinator,
            Some(&dcfg),
        )
        .expect("geom");
        rt.state_store.set_geometry(geom.clone());
        rt.state_store.attach_host_budget_to(Arc::clone(&coord));
        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");
        let tokens: Vec<u32> = (500u32..564u32).collect();
        rt.coordinator.reset_scheduled_request(1).expect("reset");
        rt.coordinator
            .record_tokens_all(1, &tokens)
            .expect("record");

        let dev_32 = make_dev(dcfg.context_width(), dcfg.sliding_window as u32, 32);
        let dev_64 = make_dev(dcfg.context_width(), dcfg.sliding_window as u32, 64);
        let dw_bytes = DraftContextWindow::bytes(dcfg.context_width(), dcfg.sliding_window as u32);
        let peak_64 = (geom.live_swa_bytes(64).expect("swa") as u64)
            + geom.conv_span_bytes
            + dw_bytes
            + mlx_core::disk_tier::store::lineage_bytes(64, 2);

        let prev_cp = rt
            .state_store
            .capture_boundary_with_window(
                &mut rt.coordinator,
                &conv,
                1,
                &tokens,
                32,
                911,
                StateClass::Checkpoint,
                Some(&dev_32),
                None,
            )
            .expect("seed")
            .expect("prev_cp");
        let pools_32 = coord.registered_pool_bytes();

        // 1. Tight budget (`ACTIVE + pools_32 + peak_64 - 1`: `room < peak_64` with no SSD tier):
        //    Tier 1b is strictly lossless and must NOT destructively pre-retire unbacked `prev_cp`
        //    before retry succeeds, so capture skips without allocation and `prev_cp` stays intact.
        let gov_tight = new_gov(&coord);
        let _reg1 = gov_tight
            .register_model(reg_spec(81, ACTIVE + pools_32 + peak_64 - 1))
            .expect("reg1");
        assert!(
            rt.state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens,
                    64,
                    911,
                    StateClass::Checkpoint,
                    Some(&dev_64),
                    Some((&gov_tight, 81)),
                )
                .expect("tight")
                .is_none()
        );
        assert_eq!(gov_tight.publications_refused(81), 1);
        assert_eq!(gov_tight.reserved_bytes(), 0);
        assert_eq!(rt.state_store.store.entries().count(), 1);
        assert!(rt.state_store.store.get(prev_cp).is_some());
        assert_eq!(coord.registered_pool_bytes(), pools_32);

        // 2. Zero room: recapturing existing complete RAM checkpoint reuses with zero pack/refusal.
        let gov_zero = new_gov(&coord);
        let _reg2 = gov_zero
            .register_model(reg_spec(82, ACTIVE + pools_32))
            .expect("reg2");
        rt.state_store.fail_next_draft_window_pack = true;
        let reused = rt
            .state_store
            .capture_boundary_with_window(
                &mut rt.coordinator,
                &conv,
                1,
                &tokens,
                32,
                911,
                StateClass::Ordinary,
                Some(&dev_32),
                Some((&gov_zero, 82)),
            )
            .expect("reuse")
            .expect("prev_cp");
        assert_eq!(reused, prev_cp);
        assert_eq!(gov_zero.publications_refused(82), 0);
        assert!(std::mem::take(
            &mut rt.state_store.fail_next_draft_window_pack
        ));
        assert!(!rt.state_store.store.get(prev_cp).unwrap().checkpoint());

        // 3. Roomy budget (`room == peak_64`): succeeds and converts reservation to pool charge.
        let gov_roomy = new_gov(&coord);
        let _reg3 = gov_roomy
            .register_model(reg_spec(83, ACTIVE + pools_32 + peak_64))
            .expect("reg3");
        let id_64 = rt
            .state_store
            .capture_boundary_with_window(
                &mut rt.coordinator,
                &conv,
                1,
                &tokens,
                64,
                911,
                StateClass::Ordinary,
                Some(&dev_64),
                Some((&gov_roomy, 83)),
            )
            .expect("roomy")
            .expect("id_64");
        assert_eq!(gov_roomy.publications_refused(83), 0);
        assert_eq!(gov_roomy.reserved_bytes(), 0);
        assert_eq!(coord.registered_pool_bytes(), pools_32 + peak_64);
        assert!(
            rt.state_store
                .store
                .get(id_64)
                .and_then(|e| e.ram())
                .is_some_and(|a| a.draft_window.is_some())
        );
        inner.paged = Some(rt);
    }

    /// R14-3: byte-only Governor claim reclaims parked draft rings preserving target KV + draft_windows;
    /// page-only claim skips `UnitKey::DraftContext`.
    #[test]
    fn governor_byte_claim_reclaims_parked_draft_rings_preserving_window() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::governor::ledger::{
            Charge, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, FreePool, Ledger, Need,
            NeedTiming, ReachClass, Room, Stage, TakeRights, Taken, UnitKey, Victim, VictimQuery,
            VictimSource,
        };
        struct NoPool;
        impl FreePool for NoPool {
            fn charge(&self) -> Charge {
                Charge::default()
            }
            fn clear(&mut self) {}
        }
        struct Src<'a>(&'a mut super::Inkling2Inner, Vec<UnitKey>);
        impl VictimSource for Src<'_> {
            fn units(&self, q: &VictimQuery) -> Vec<Victim> {
                self.0.inkling2_victim_units(q, &[]).into_units()
            }
            fn take(&mut self, q: &VictimQuery, v: &Victim) -> Taken {
                self.1.push(v.key.clone());
                self.0.inkling2_take_victim(q, v, &[])
            }
        }
        let tok = build_synthetic_inkling2_tokenizer();
        let uid = tok
            .inner()
            .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
            .unwrap();
        let inner = build_synthetic_dflash2_inner_with_window(512, Some(uid), 128, 2);
        let mut sched = Inkling2SchedulerState::new(inner).unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();
        let mut cfg = scheduled_sampled_dflash2_config("r14-ring", 2, "salt-r14-ring");
        cfg.top_k = Some(1);
        assert_eq!(
            send_session_start(&mut sched, &tx, &mut rx, user_msg("alpha"), cfg)
                .unwrap()
                .num_tokens,
            2
        );
        let seq0 = *sched.owner_sequences.get("r14-ring").unwrap();
        let rec = sched
            .inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .request_token_count_all(seq0)
            .unwrap();
        let ctx = sched.inner.dspark_turn_contexts.get(&seq0).unwrap();
        ctx.eval_state().unwrap();
        assert!(ctx.mlx_buffer_bytes() > 0);

        let q = |need| VictimQuery {
            rights: TakeRights {
                units: true,
                ..Default::default()
            },
            need,
        };
        let byte_u = sched
            .inner
            .inkling2_victim_units(
                &q(Need {
                    bytes: 1,
                    ..Default::default()
                }),
                &[],
            )
            .into_units();
        let dc = byte_u
            .iter()
            .find(|v| v.key == UnitKey::DraftContext(seq0))
            .unwrap();
        assert!(dc.bytes > 0 && dc.pages == 0 && dc.stage == Stage::FreeNow);
        assert!(
            !sched
                .inner
                .inkling2_victim_units(
                    &q(Need {
                        pages: 1,
                        ..Default::default()
                    }),
                    &[]
                )
                .into_units()
                .iter()
                .any(|v| v.key == UnitKey::DraftContext(seq0))
        );

        let mut ledger = Ledger::new();
        let claim = ledger.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 94,
                rank: ClaimRank::default(),
                reach: ReachClass::Ordinary,
                timing: NeedTiming::Immediate,
            },
            1,
        );
        let mut src = Src(&mut sched.inner, Vec::new());
        let out = ledger.free(
            claim,
            Need {
                bytes: 1,
                ..Default::default()
            },
            Room::default(),
            &mut NoPool,
            &mut [&mut src],
        );
        assert_eq!(out.outcome, FreeOutcome::Met);
        assert!(out.now_bytes > 0 && out.pages == 0);
        assert_eq!(src.1, vec![UnitKey::DraftContext(seq0)]);
        assert!(!sched.inner.dspark_turn_contexts.contains_key(&seq0));
        let rt = sched.inner.paged.as_ref().unwrap();
        assert_eq!(rt.coordinator.request_token_count_all(seq0).unwrap(), rec);
        assert!(rt.draft_windows.contains_key(&seq0));

        let waves = sched.inner.scheduled_dspark.total_verify_waves;
        let mut cfg2 = scheduled_sampled_dflash2_config("r14-ring", 6, "salt-r14-ring");
        cfg2.top_k = Some(1);
        let cont = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            two_user_msgs("alpha", "resume-r14"),
            cfg2,
        )
        .unwrap();
        assert_eq!(cont.cached_tokens, rec);
        assert!(sched.inner.scheduled_dspark.total_verify_waves > waves);
    }

    /// R15-2: byte claim reclaims a newer parked draft ring WITH a covering `DraftContextWindow`
    /// (`Stage::FreeNow`) ahead of an older parked ring WITHOUT a covering window (`Stage::NeedsWrite`).
    #[test]
    fn governor_byte_claim_prefers_parked_draft_ring_with_covering_window() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::governor::ledger::{
            Charge, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, FreePool, Ledger, Need,
            NeedTiming, ReachClass, Room, Stage, TakeRights, Taken, UnitKey, Victim, VictimQuery,
            VictimSource,
        };
        struct NoPool;
        impl FreePool for NoPool {
            fn charge(&self) -> Charge {
                Charge::default()
            }
            fn clear(&mut self) {}
        }
        struct Src<'a>(&'a mut super::Inkling2Inner, Vec<UnitKey>);
        impl VictimSource for Src<'_> {
            fn units(&self, q: &VictimQuery) -> Vec<Victim> {
                self.0.inkling2_victim_units(q, &[]).into_units()
            }
            fn take(&mut self, q: &VictimQuery, v: &Victim) -> Taken {
                self.1.push(v.key.clone());
                self.0.inkling2_take_victim(q, v, &[])
            }
        }
        let tok = build_synthetic_inkling2_tokenizer();
        let uid = tok
            .inner()
            .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
            .unwrap();
        let inner = build_synthetic_dflash2_inner_with_window(512, Some(uid), 128, 2);
        let mut sched = Inkling2SchedulerState::new(inner).unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let mut cfg_a = scheduled_sampled_dflash2_config("r15-no-win", 2, "salt-r15-a");
        cfg_a.top_k = Some(1);
        assert_eq!(
            send_session_start(&mut sched, &tx, &mut rx, user_msg("older"), cfg_a)
                .unwrap()
                .num_tokens,
            2
        );
        let seq_a = *sched.owner_sequences.get("r15-no-win").unwrap();
        // Drop `seq_a`'s covering `DraftContextWindow` so its parked ring is unbacked.
        sched
            .inner
            .paged
            .as_mut()
            .unwrap()
            .draft_windows
            .remove(&seq_a);

        let mut cfg_b = scheduled_sampled_dflash2_config("r15-with-win", 2, "salt-r15-b");
        cfg_b.top_k = Some(1);
        assert_eq!(
            send_session_start(&mut sched, &tx, &mut rx, user_msg("newer"), cfg_b)
                .unwrap()
                .num_tokens,
            2
        );
        let seq_b = *sched.owner_sequences.get("r15-with-win").unwrap();
        assert_ne!(seq_a, seq_b);

        for seq in [seq_a, seq_b] {
            let ctx = sched.inner.dspark_turn_contexts.get(&seq).unwrap();
            ctx.eval_state().unwrap();
            assert!(ctx.mlx_buffer_bytes() > 0);
        }
        let full = sched
            .inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter();
        assert!(
            full.turn_end_stamp(seq_a).unwrap() < full.turn_end_stamp(seq_b).unwrap(),
            "seq_a must be strictly older than seq_b"
        );

        let units = sched
            .inner
            .inkling2_victim_units(
                &VictimQuery {
                    rights: TakeRights {
                        units: true,
                        ..Default::default()
                    },
                    need: Need {
                        bytes: 1,
                        ..Default::default()
                    },
                },
                &[],
            )
            .into_units();
        let pos_b = units
            .iter()
            .position(|v| v.key == UnitKey::DraftContext(seq_b))
            .unwrap();
        let pos_a = units
            .iter()
            .position(|v| v.key == UnitKey::DraftContext(seq_a))
            .unwrap();
        assert_eq!(units[pos_b].stage, Stage::FreeNow);
        assert_eq!(units[pos_a].stage, Stage::NeedsWrite);
        assert!(
            pos_b < pos_a,
            "covered newer ring seq_b must precede uncovered older ring seq_a"
        );

        let mut ledger = Ledger::new();
        let claim = ledger.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 95,
                rank: ClaimRank::default(),
                reach: ReachClass::Ordinary,
                timing: NeedTiming::Immediate,
            },
            1,
        );
        let mut src = Src(&mut sched.inner, Vec::new());
        let out = ledger.free(
            claim,
            Need {
                bytes: 1,
                ..Default::default()
            },
            Room::default(),
            &mut NoPool,
            &mut [&mut src],
        );
        assert_eq!(out.outcome, FreeOutcome::Met);
        assert_eq!(src.1, vec![UnitKey::DraftContext(seq_b)]);
        assert!(!sched.inner.dspark_turn_contexts.contains_key(&seq_b));
        assert!(sched.inner.dspark_turn_contexts.contains_key(&seq_a));
    }

    #[test]
    fn multimodal_extra_keys_isolate_prefix_registry_and_survive_live_continuation() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::PagedBackend;
        use mlx_core::tools::inkling::IMAGE_PAD_ID;

        let mut inner = build_synthetic_dflash2_inner(128, None);
        let seq_id = 0u32;
        let salt = 0xAA11u64;

        // Build a 40-token expanded multimodal prompt (>= 1 full 32-token block) containing
        // 4 IMAGE_PAD_ID placeholders at positions 4..8 inside block 0.
        let mut expanded_tokens: Vec<u32> = (100..140).collect();
        expanded_tokens[4..8].fill(IMAGE_PAD_ID);
        let img_a: Vec<Vec<u8>> = vec![b"image-A-bytes".to_vec()];
        let img_b: Vec<Vec<u8>> = vec![b"image-B-bytes".to_vec()];
        let (key_a, digests_a) = mlx_core::engine::compute_image_cache_keys(&img_a);
        let (_key_b, digests_b) = mlx_core::engine::compute_image_cache_keys(&img_b);
        let pos_a = mlx_core::engine::map_expanded_image_token_positions(
            &expanded_tokens,
            IMAGE_PAD_ID,
            &[4],
            &digests_a,
        )
        .expect("map image A positions");
        let pos_b = mlx_core::engine::map_expanded_image_token_positions(
            &expanded_tokens,
            IMAGE_PAD_ID,
            &[4],
            &digests_b,
        )
        .expect("map image B positions");

        // 1. Simulate Turn 1 multimodal prefill + finalize with image A extra_keys.
        {
            let rt = inner.paged.as_mut().expect("paged runtime");
            rt.active_seq = seq_id;
            rt.reset_sequence(seq_id, &inner.config).unwrap();
            rt.coordinator
                .record_tokens_all(seq_id, &expanded_tokens)
                .unwrap();
            let bs = rt.coordinator.block_size();
            let extra_a =
                mlx_core::engine::build_paged_extra_keys(expanded_tokens.len(), bs, &pos_a);
            rt.coordinator
                .finalize_keep_live_all(seq_id, &extra_a, salt)
                .unwrap();
            rt.cached_paged_image_token_positions = pos_a.clone();
            rt.seq_image_lineage.insert(seq_id, (key_a, pos_a.clone()));
        }
        inner.cached_image_key = Some(key_a);
        inner.cached_token_history = expanded_tokens.clone();

        let probe_prefix = |full: &mut super::PagedKVCacheAdapter,
                            tokens: &[u32],
                            extra: &[Vec<u64>],
                            salt: u64|
         -> u32 {
            let probe_seq = 777u32;
            let _ = full.release_request_for(probe_seq);
            full.begin_request(probe_seq).unwrap();
            let hit = full
                .find_cached_prefix_per_block(tokens, extra, salt, false)
                .unwrap()
                .cached_token_count;
            let _ = full.release_request_for(probe_seq);
            let _ = full.activate_request(seq_id);
            hit
        };

        // Check Group 0 PrefixRegistry isolation immediately after Turn 1:
        // - Empty extra_keys (text-only) MUST miss (0 cached tokens).
        // - Image B extra_keys MUST miss (0 cached tokens).
        // - Image A extra_keys MUST hit (32 cached tokens = 1 full block).
        {
            let full = inner.paged.as_mut().unwrap().coordinator.full_adapter_mut();
            let bs = full.block_size();
            let empty_keys =
                mlx_core::engine::build_paged_extra_keys(expanded_tokens.len(), bs, &[]);
            let keys_a =
                mlx_core::engine::build_paged_extra_keys(expanded_tokens.len(), bs, &pos_a);
            let keys_b =
                mlx_core::engine::build_paged_extra_keys(expanded_tokens.len(), bs, &pos_b);
            assert_eq!(
                probe_prefix(full, &expanded_tokens, &empty_keys, salt),
                0,
                "text-only lookup must miss image A's Group 0 blocks"
            );
            assert_eq!(
                probe_prefix(full, &expanded_tokens, &keys_b, salt),
                0,
                "image B lookup must miss image A's Group 0 blocks"
            );
            assert_eq!(
                probe_prefix(full, &expanded_tokens, &keys_a, salt),
                32,
                "image A lookup must hit image A's Group 0 block"
            );
        }

        // 2. Live continuation Turn 2 extending past block 1 (to 72 tokens = 2 full blocks):
        //    `prepare_prefix_sync_with_extra_keys` with matching image A lineage must live-continue,
        //    preserve image lineage, and `finalize_paged_turn` must re-register blocks 0..2 AND
        //    store a `StateStore` anchor under image A's extra_keys (NEVER poisoning empty or
        //    other-image extra_keys!).
        let mut turn2_tokens = expanded_tokens.clone();
        turn2_tokens.extend(200..232);
        let turn2_keys_a = {
            let bs = inner.paged.as_ref().unwrap().coordinator.block_size();
            mlx_core::engine::build_paged_extra_keys(turn2_tokens.len(), bs, &pos_a)
        };
        let p2 = inner
            .prepare_prefix_sync_with_extra_keys(
                seq_id,
                &turn2_tokens,
                true,
                salt,
                Some((key_a, &pos_a)),
                &turn2_keys_a,
            )
            .expect("live continuation");
        assert!(p2.live_continuation);
        assert_eq!(inner.cached_image_key, Some(key_a));
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .cached_paged_image_token_positions
                .is_empty()
        );
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .record_tokens_all(seq_id, &turn2_tokens[p2.effective_cached_prefix_len..])
                .unwrap();
            rt.record_block_boundary_conv(seq_id, 64);
        }
        inner.finalize_paged_turn(true, salt);
        {
            let rt = inner.paged.as_mut().unwrap();
            let bs = rt.coordinator.block_size();
            let empty_keys = mlx_core::engine::build_paged_extra_keys(turn2_tokens.len(), bs, &[]);
            let keys_a = mlx_core::engine::build_paged_extra_keys(turn2_tokens.len(), bs, &pos_a);
            let keys_b = mlx_core::engine::build_paged_extra_keys(turn2_tokens.len(), bs, &pos_b);
            {
                let full = rt.coordinator.full_adapter_mut();
                assert_eq!(
                    probe_prefix(full, &turn2_tokens, &empty_keys, salt),
                    0,
                    "live continuation must NOT poison Group 0 PrefixRegistry under empty extra_keys"
                );
                assert_eq!(
                    probe_prefix(full, &turn2_tokens, &keys_b, salt),
                    0,
                    "image B must NOT hit image A's Group 0 blocks"
                );
                assert_eq!(
                    probe_prefix(full, &turn2_tokens, &keys_a, salt),
                    64,
                    "both blocks 0 and 1 must chain image A's extra_keys"
                );
            }
            assert_eq!(
                rt.state_store.store.entries().count(),
                1,
                "multimodal live continuation must capture into image-keyed StateStore"
            );
            let mut query_t2 = turn2_tokens.clone();
            query_t2.push(999);
            let query_empty = mlx_core::engine::build_paged_extra_keys(query_t2.len(), bs, &[]);
            let query_a = mlx_core::engine::build_paged_extra_keys(query_t2.len(), bs, &pos_a);
            let query_b = mlx_core::engine::build_paged_extra_keys(query_t2.len(), bs, &pos_b);
            assert!(
                rt.state_store
                    .lookup_deepest_restorable_with_extra_keys(
                        &rt.coordinator,
                        &query_t2,
                        &query_empty,
                        salt,
                    )
                    .is_none(),
                "text-only StateStore lookup MUST miss image A's anchor"
            );
            assert!(
                rt.state_store
                    .lookup_deepest_restorable_with_extra_keys(
                        &rt.coordinator,
                        &query_t2,
                        &query_b,
                        salt,
                    )
                    .is_none(),
                "image B StateStore lookup MUST miss image A's anchor"
            );
            let hit_a = rt
                .state_store
                .lookup_deepest_restorable_with_extra_keys(
                    &rt.coordinator,
                    &query_t2,
                    &query_a,
                    salt,
                )
                .expect("image A StateStore lookup MUST hit image A's anchor");
            assert_eq!(hit_a.depth, 64);
        }
    }

    #[test]
    fn sticky_cached_image_key_clears_on_cold_fallback_state_hit_and_guards_preemption() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::PagedBackend;
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefixAdmission,
        };
        use mlx_core::engine::scheduler::PreemptionMode;

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let temp_root =
            std::env::temp_dir().join(format!("inkling2-sticky-img-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).unwrap();
        let _guard = TempDirGuard(temp_root.clone());

        let mut inner = build_synthetic_dflash2_inner(128, None);
        let disk_opts = mlx_core::disk_tier::DiskTierOptions {
            cache_disk: mlx_core::disk_tier::CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root),
        };
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let seq_id = 0u32;
        let salt = 0xBB22u64;

        // 1. Seed sticky multimodal image state on `seq_id = 0`.
        let mm_positions = vec![(4, 0x1111), (4, 0x2222)];
        let mm_tokens: Vec<u32> = (500..540).collect();
        inner.cached_image_key = Some(0xDEAD_BEEF);
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.active_seq = seq_id;
            rt.reset_sequence(seq_id, &inner.config).unwrap();
            rt.coordinator
                .record_tokens_all(seq_id, &mm_tokens)
                .unwrap();
            rt.record_block_boundary_conv(seq_id, 32);
            rt.cached_paged_image_token_positions = mm_positions.clone();
            rt.seq_image_lineage
                .insert(seq_id, (0xDEAD_BEEF, mm_positions.clone()));
        }

        // Verify `preempt_scheduled_cache` isolates image-bearing state under `extra_keys`
        // (even when another owner is installed on `self`): stored in `StateStore` under
        // `mm_positions`'s `extra_keys`, NEVER hitting empty/other-image lookups!
        inner.cached_image_key = None; // simulate another text owner installed on `self`
        inner
            .preempt_scheduled_cache(seq_id, salt, PreemptionMode::Recompute)
            .expect("preempt multimodal seq");
        {
            let rt = inner.paged.as_mut().unwrap();
            let empty = mlx_core::engine::build_paged_extra_keys(mm_tokens.len(), 32, &[]);
            let mm_keys =
                mlx_core::engine::build_paged_extra_keys(mm_tokens.len(), 32, &mm_positions);
            let other_keys = mlx_core::engine::build_paged_extra_keys(
                mm_tokens.len(),
                32,
                &[(4, 0x3333), (4, 0x4444)],
            );
            assert!(
                rt.state_store
                    .lookup_deepest_restorable_with_extra_keys(
                        &rt.coordinator,
                        &mm_tokens,
                        &empty,
                        salt,
                    )
                    .is_none(),
                "preempted image-bearing anchor MUST miss empty extra_keys lookup"
            );
            assert!(
                rt.state_store
                    .lookup_deepest_restorable_with_extra_keys(
                        &rt.coordinator,
                        &mm_tokens,
                        &other_keys,
                        salt,
                    )
                    .is_none(),
                "preempted image-bearing anchor MUST miss different-image extra_keys lookup"
            );
            assert_eq!(
                rt.state_store
                    .lookup_deepest_restorable_with_extra_keys(
                        &rt.coordinator,
                        &mm_tokens,
                        &mm_keys,
                        salt,
                    )
                    .map(|h| h.depth),
                Some(32),
                "preempted image-bearing anchor MUST hit matching extra_keys lookup"
            );
            let full = rt.coordinator.full_adapter_mut();
            full.reset_for_new_request(778).unwrap();
            let hit_empty = full
                .find_cached_prefix_per_block(&mm_tokens, &empty, salt, false)
                .unwrap()
                .cached_token_count;
            let _ = full.release_request_for(778);
            full.reset_for_new_request(778).unwrap();
            let hit_mm = full
                .find_cached_prefix_per_block(&mm_tokens, &mm_keys, salt, false)
                .unwrap()
                .cached_token_count;
            let _ = full.release_request_for(778);
            assert_eq!(
                hit_empty, 0,
                "preempt_scheduled_cache must not register image-bearing blocks under empty extra_keys"
            );
            assert_eq!(
                hit_mm, 32,
                "preempt_scheduled_cache must register image-bearing blocks under matching extra_keys"
            );
        }

        // 2. Re-arm sticky `cached_image_key` and run a cold text Turn 2 (`prepare_prefix_sync` cold branch):
        //    sticky state must be cleared, `finalize_paged_turn` must publish into StateStore,
        //    and Turn 3's `prepare_contended_prefix_impl` must have `should_park` enabled again!
        inner.cached_image_key = Some(0xCAFE_BABE);
        inner
            .paged
            .as_mut()
            .unwrap()
            .cached_paged_image_token_positions = vec![(2, 0x9999)];
        let text_turn2: Vec<u32> = (10..50).collect();
        let p_cold = inner
            .prepare_prefix_sync(seq_id, &text_turn2, true, salt)
            .expect("cold text turn 2");
        assert!(!p_cold.live_continuation);
        assert_eq!(p_cold.effective_cached_prefix_len, 0);
        assert_eq!(
            inner.cached_image_key, None,
            "cold fallback must clear sticky cached_image_key"
        );
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .cached_paged_image_token_positions
                .is_empty(),
            "cold fallback must clear cached_paged_image_token_positions"
        );
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .record_tokens_all(seq_id, &text_turn2)
                .unwrap();
            rt.record_block_boundary_conv(seq_id, 32);
        }
        inner.finalize_paged_turn(true, salt);
        let text_entry_id = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .lookup_deepest_restorable(
                &inner.paged.as_ref().unwrap().coordinator,
                &text_turn2,
                salt,
            )
            .expect("finalize_paged_turn must capture cold text Turn 2 into StateStore once sticky key is cleared")
            .id;

        // 3. Re-arm sticky `cached_image_key` on a new sequence and hit the text-only StateStore entry
        //    via `prepare_prefix_sync`: text-only StateStore hit must ALSO clear sticky image lineage!
        let seq_hit = 1u32;
        inner.cached_image_key = Some(0xFEED_FACE);
        inner
            .paged
            .as_mut()
            .unwrap()
            .cached_paged_image_token_positions = vec![(1, 0x7777)];
        let mut text_turn3 = text_turn2[..32].to_vec();
        text_turn3.extend(900..908);
        let p_hit = inner
            .prepare_prefix_sync(seq_hit, &text_turn3, true, salt)
            .expect("text StateStore hit");
        assert_eq!(p_hit.effective_cached_prefix_len, 32);
        assert_eq!(
            inner.cached_image_key, None,
            "text-only StateStore hit must clear sticky cached_image_key"
        );
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .cached_paged_image_token_positions
                .is_empty()
        );

        // 4. Verify `prepare_contended_prefix_impl` can park for async SSD restore once the hot
        //    blocks are evicted to SSD (proving `should_park` is re-enabled after cold clear!).
        {
            let rt = inner.paged.as_mut().unwrap();
            let entry_id = text_entry_id;
            let _ = rt.state_store.reclaim_entry(&rt.coordinator, entry_id);
            let deadline = Instant::now() + Duration::from_secs(5);
            while Instant::now() < deadline {
                rt.state_store.tick(
                    &rt.coordinator,
                    super::Tick::Wait {
                        deadline: Instant::now() + Duration::from_millis(25),
                    },
                );
                let landed = rt.state_store.store.get(entry_id).is_some_and(|e| {
                    e.ram().is_none() && e.disk().is_some_and(|d| d.landed && !d.chain_owed)
                });
                if landed {
                    break;
                }
            }
            let _ = rt.coordinator.evict_all_hot_blocks_without_suppress();
            rt.conv_states.clear();
        }
        let admission = inner
            .prepare_contended_prefix_impl(2, &text_turn3, true, salt)
            .expect("contended prefix admission");
        assert!(
            matches!(admission, ScheduledPrefixAdmission::Waiting { .. }),
            "Turn 3 contended admission must park for async SSD restore once sticky cached_image_key is cleared"
        );
    }

    /// Bug 1b: `inkling2_victim_units` reports exact `freed_by_marks` pages for marked `Store`
    /// entries, omits `Extent`/`DeadLeaves` when `need.pages > 0`, and `inkling2_take_victim`
    /// returns the exact `takeable_blocks` delta > 0.
    #[test]
    fn victim_units_reports_freed_by_marks_pages_and_reclaims_global_kv_on_page_only_need() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::governor::ledger::{
            CertainReuse, FreeOutcome, Need, Reserves, TakeRights, UnitKey, VictimQuery,
        };

        let mut inner = build_synthetic_dflash2_inner(256, None);
        let tokens1: Vec<u32> = (100u32..196u32).collect();
        let tokens2: Vec<u32> = (500u32..564u32).collect();
        let (e1, e2) = {
            let rt = inner.paged.as_mut().unwrap();
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                inner.config.num_layer_visits(),
                inner.config.sconv_kernel_size,
                inner.config.num_key_value_heads * inner.config.head_dim,
                inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &tokens1).unwrap();
            let e1 = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens1,
                    64,
                    0,
                    super::StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .unwrap();
            rt.release_sequence(1);

            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &tokens2).unwrap();
            let e2 = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens2,
                    64,
                    0,
                    super::StateClass::Checkpoint,
                    None,
                )
                .unwrap()
                .unwrap();
            rt.release_sequence(2);
            (e1, e2)
        };

        let query = VictimQuery {
            rights: TakeRights {
                units: true,
                waits_for_writes: true,
                waits_for_landings: true,
                in_use: false,
                certain_reuse: CertainReuse::All,
                reserves: Reserves::None,
                rebuilt_pools: false,
            },
            need: Need {
                bytes: 0,
                pages: 2,
                kv: true,
                host_refused: false,
            },
        };
        let runs = inner.inkling2_victim_units(&query, &[]);
        let units = runs.into_units();
        assert!(
            !units
                .iter()
                .any(|u| matches!(u.key, UnitKey::Extent | UnitKey::DeadLeaves)),
            "Extent/DeadLeaves must be omitted when need.pages > 0"
        );
        let cp_unit = units
            .iter()
            .find(|u| u.key == UnitKey::Store(e2))
            .expect("checkpoint entry must be listed");
        let ord_unit = units
            .iter()
            .find(|u| u.key == UnitKey::Store(e1))
            .expect("ordinary entry must be listed");
        assert_eq!(
            cp_unit.pages, 2,
            "freed_by_marks must report exact 2 Global KV pages for 64-tok checkpoint"
        );
        assert_eq!(
            ord_unit.pages, 2,
            "freed_by_marks must report exact 2 Global KV pages for 64-tok ordinary state"
        );

        let takeable_before = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();
        let taken = inner.inkling2_take_victim(&query, cp_unit, &[]);
        let takeable_after = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .takeable_blocks();
        assert_eq!(taken.outcome, FreeOutcome::Met);
        assert_eq!(taken.pages, 2);
        assert_eq!(takeable_after.saturating_sub(takeable_before), 2);
    }

    /// Bug 1c: `inkling2_take_victim` credits exact measured `host_freed + active_freed`,
    /// `Pending` returns `now_bytes=0, later_bytes=0, pages=0` (no phantom `later_bytes`), and
    /// `allocate()` continues to the next victim instead of hitting `met.contains(&need)` ->
    /// `capacity_exhausted`.
    #[test]
    fn take_victim_reports_real_governor_byte_delta_no_phantom_exhaustion() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use std::sync::Mutex;

        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::allocate::{
            Refusal, StateAdmission, UnitSources, allocate,
        };
        use mlx_core::engine::governor::governor::{
            Governor, GovernorIo, HostSample, MemoryStats, ModelRegistration,
        };
        use mlx_core::engine::governor::host::{HostMemory, Pressure};
        use mlx_core::engine::governor::ledger::{
            CertainReuse, ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, Need, NeedTiming,
            ReachClass, Reserves, TakeRights, Taken as LedgerTaken, UnitKey, Victim, VictimQuery,
            VictimSource,
        };

        struct LocalPoolIo {
            local_limit: Arc<CacheLimitCoordinator>,
            clock: Mutex<f64>,
        }

        impl GovernorIo for LocalPoolIo {
            fn stats(&self) -> MemoryStats {
                // Metal frees a finished command's buffers later, on its own thread. Without this wait
                // the captures' conv buffers can leave `active` after the baseline, and e1 alone is enough.
                mlx_core::array::memory::synchronize_checked("LocalPoolIo::stats").unwrap();
                MemoryStats {
                    active: mlx_core::array::memory::active_memory_bytes(),
                    pools: self.local_limit.registered_pool_bytes(),
                    cache: 0,
                }
            }
            fn host(&self) -> HostSample {
                HostSample {
                    memory: Some(HostMemory {
                        available: 64u64 << 30,
                        spare: 64u64 << 30,
                    }),
                    pressure: Some(Pressure::Normal),
                }
            }
            fn now(&self) -> f64 {
                *self.clock.lock().unwrap()
            }
            fn sleep(&self, _seconds: f64) {}
            fn clear_cache(&self) {}
            fn set_memory_limit(&self, _bytes: u64) -> u64 {
                0
            }
            fn physical_memory(&self) -> u64 {
                128u64 << 30
            }
        }

        struct Inkling2Source<'a>(&'a mut mlx_core::models::inkling2::Inkling2Inner);
        impl VictimSource for Inkling2Source<'_> {
            fn units(&self, query: &VictimQuery) -> Vec<Victim> {
                self.0.inkling2_victim_units(query, &[]).into_units()
            }
            fn take(&mut self, query: &VictimQuery, victim: &Victim) -> LedgerTaken {
                self.0.inkling2_take_victim(query, victim, &[])
            }
        }
        impl UnitSources for Inkling2Source<'_> {
            fn sources(&mut self) -> Vec<&mut dyn VictimSource> {
                vec![self]
            }
            fn poll_landings(&mut self) {}
        }

        let mut inner = build_synthetic_dflash2_inner(256, None);
        let local_limit = Arc::new(CacheLimitCoordinator::new_for_test());
        inner
            .paged
            .as_mut()
            .unwrap()
            .state_store
            .attach_host_budget_to(Arc::clone(&local_limit));

        // Capture 2 Ordinary entries with known host_resident_bytes.
        let io = Arc::new(LocalPoolIo {
            local_limit: Arc::clone(&local_limit),
            clock: Mutex::new(1.0),
        });
        let (e1, e2, one_host_bytes, one_entry_delta) = {
            let rt = inner.paged.as_mut().unwrap();
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                inner.config.num_layer_visits(),
                inner.config.sconv_kernel_size,
                inner.config.num_key_value_heads * inner.config.head_dim,
                inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .unwrap();
            let t1: Vec<u32> = (10u32..42u32).collect();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &t1).unwrap();
            let e1 = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &t1,
                    32,
                    0,
                    super::StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .unwrap();
            let one_host_bytes = rt.state_store.host_resident_bytes();
            assert!(one_host_bytes > 0);
            assert_eq!(local_limit.registered_pool_bytes(), one_host_bytes);
            let charge_after_e1 = io.stats().active.saturating_add(io.stats().pools);

            let t2: Vec<u32> = (200u32..232u32).collect();
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &t2).unwrap();
            let e2 = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &t2,
                    32,
                    0,
                    super::StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .unwrap();
            let charge_after_e2 = io.stats().active.saturating_add(io.stats().pools);
            let one_entry_delta = charge_after_e2
                .saturating_sub(charge_after_e1)
                .max(one_host_bytes);
            rt.release_sequence(1);
            rt.release_sequence(2);
            (e1, e2, one_host_bytes, one_entry_delta)
        };
        assert_eq!(local_limit.registered_pool_bytes(), one_host_bytes * 2);

        // Configure a local Governor whose budget sits right at current charge, then demand
        // `1.5 * one_entry_delta`: reclaiming e1 alone is NOT enough, so `allocate()` MUST keep
        // going and reclaim e2 as well without false `capacity_exhausted`!
        let baseline_charge = io.stats().active.saturating_add(io.stats().pools);
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
        let model_id = 0x1C00_0001u64;
        let reg = governor
            .register_model(ModelRegistration {
                model_id,
                hard_budget: baseline_charge,
                untracked: 0,
                page_bytes: 4096,
            })
            .expect("register");
        inner.memory_registration = Some(reg);

        let spec = ClaimSpec {
            cls: ClaimClass::Start,
            request_id: 1,
            rank: ClaimRank::default(),
            reach: ReachClass::InUse,
            timing: NeedTiming::CanWait,
        };
        let claim = governor.open(spec, model_id);
        let wanted_bytes = one_entry_delta + one_entry_delta / 2;
        let mut sources = Inkling2Source(&mut inner);
        let outcome = allocate(
            claim.claim(),
            spec,
            Refusal::Settled,
            false,
            &mut sources,
            |_src| StateAdmission(governor.try_reserve(wanted_bytes)),
        );
        assert!(
            outcome.admission.0.is_ok(),
            "allocate() must reclaim both entries sequentially instead of hitting phantom capacity_exhausted: denial={:?}, err={:?}",
            outcome.denial,
            outcome.admission.0.as_ref().err()
        );
        let rt = inner.paged.as_ref().unwrap();
        assert!(rt.state_store.store.get(e1).is_none());
        assert!(rt.state_store.store.get(e2).is_none());
        assert_eq!(local_limit.registered_pool_bytes(), 0);

        // Also verify `ReclaimOutcome::Pending` returns `now_bytes=0, later_bytes=0, pages=0`
        // (never phantom `later_bytes`).
        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-pending-zero-later-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());
        let e3 = {
            let rt = inner.paged.as_mut().unwrap();
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                inner.config.num_layer_visits(),
                inner.config.sconv_kernel_size,
                inner.config.num_key_value_heads * inner.config.head_dim,
                inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .unwrap();
            let t3: Vec<u32> = (400u32..432u32).collect();
            rt.coordinator.reset_scheduled_request(3).unwrap();
            rt.coordinator.record_tokens_all(3, &t3).unwrap();
            rt.state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    3,
                    &t3,
                    32,
                    0,
                    super::StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .unwrap()
        };
        // Hold staging buffer so `stage` returns `Busy` -> `ReclaimOutcome::Pending`.
        let held = inner
            .paged
            .as_mut()
            .unwrap()
            .state_store
            .disk
            .as_mut()
            .unwrap()
            .engine
            .staging
            .take();
        let pending_query = VictimQuery {
            rights: TakeRights {
                units: true,
                waits_for_writes: true,
                waits_for_landings: true,
                in_use: false,
                certain_reuse: CertainReuse::All,
                reserves: Reserves::None,
                rebuilt_pools: false,
            },
            need: Need {
                bytes: one_host_bytes,
                pages: 0,
                kv: false,
                host_refused: false,
            },
        };
        let pending_victim = Victim {
            key: UnitKey::Store(e3),
            stamp: 0,
            bytes: one_host_bytes,
            pages: 0,
            stage: super::Stage::NeedsWrite,
            later: false,
        };
        let taken = inner.inkling2_take_victim(&pending_query, &pending_victim, &[]);
        assert_eq!(taken.outcome, FreeOutcome::Pending);
        assert_eq!(taken.now_bytes, 0);
        assert_eq!(
            taken.later_bytes, 0,
            "Pending must NEVER report phantom non-zero later_bytes"
        );
        assert_eq!(taken.pages, 0);
        inner
            .paged
            .as_mut()
            .unwrap()
            .state_store
            .disk
            .as_mut()
            .unwrap()
            .engine
            .staging = held;
        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Bug 1d: `inkling2_victim_units` respects `kept`, `wanted_chains`, `certain_reuse` /
    /// `resume_point`, `host_refused` (`pages_only` / `states_only`), and single-staging-buffer
    /// `later` serialization.
    #[test]
    fn victim_units_respects_kept_wanted_certain_reuse_host_refused_and_later() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, stats};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::governor::ledger::{
            CertainReuse, Need, Reserves, Stage, TakeRights, UnitKey, VictimQuery,
        };

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-victim-query-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: true,
            cache_dir: Some(temp_root.join("cache")),
            temp_root: Some(temp_root.clone()),
        };

        let mut inner = build_synthetic_dflash2_inner(256, None);
        let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
        let model_id = 0x1D00_0001u64;
        inner.memory_registration = Some(
            governor
                .register_model(ModelRegistration {
                    model_id,
                    hard_budget: 16 * G,
                    untracked: 0,
                    page_bytes: 4096,
                })
                .expect("register"),
        );
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let t_kept: Vec<u32> = (100u32..140u32).collect();
        let t_wanted: Vec<u32> = (200u32..240u32).collect();
        let t_ord1: Vec<u32> = (300u32..340u32).collect();
        let t_ord2: Vec<u32> = (400u32..440u32).collect();
        let t_cp: Vec<u32> = (500u32..540u32).collect();

        let (id_kept, id_wanted, id_ord1, id_ord2, id_cp) = {
            let rt = inner.paged.as_mut().unwrap();
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                inner.config.num_layer_visits(),
                inner.config.sconv_kernel_size,
                inner.config.num_key_value_heads * inner.config.head_dim,
                inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .unwrap();
            let mut add = |seq: u32, toks: &[u32], cls: super::StateClass| {
                rt.coordinator.reset_scheduled_request(seq).unwrap();
                rt.coordinator.record_tokens_all(seq, toks).unwrap();
                let id = rt
                    .state_store
                    .capture_boundary(&mut rt.coordinator, &conv, seq, toks, 32, 0, cls, None)
                    .unwrap()
                    .unwrap();
                rt.release_sequence(seq);
                id
            };
            let id_cp = add(1, &t_cp, super::StateClass::Checkpoint);
            let id_kept = add(2, &t_kept, super::StateClass::Ordinary);
            let id_wanted = add(3, &t_wanted, super::StateClass::Ordinary);
            let id_ord1 = add(4, &t_ord1, super::StateClass::Ordinary);
            // `id_ord2` is the newest ordinary -> `resume_point`!
            let id_ord2 = add(5, &t_ord2, super::StateClass::Ordinary);
            (id_kept, id_wanted, id_ord1, id_ord2, id_cp)
        };

        // Publish `t_wanted` (with a trailing query token, since `WantedChains::keeps` excludes
        // the prompt's last token) in governor's wanted_chains.
        let mut wanted_prompt = t_wanted.clone();
        wanted_prompt.push(9999);
        governor.set_wanted_chains(
            model_id,
            mlx_core::engine::governor::ledger::WantedChains::new(vec![wanted_prompt]),
        );

        // 1. `CertainReuse::None` protects `kept`, `wanted`, AND `resume_point` (`id_ord2`).
        let q_none = VictimQuery {
            rights: TakeRights {
                units: true,
                waits_for_writes: true,
                waits_for_landings: true,
                in_use: false,
                certain_reuse: CertainReuse::None,
                reserves: Reserves::None,
                rebuilt_pools: false,
            },
            need: Need {
                bytes: 1 << 20,
                pages: 0,
                kv: false,
                host_refused: false,
            },
        };
        let u_none = inner.inkling2_victim_units(&q_none, &t_kept).into_units();
        assert!(
            !u_none.iter().any(|u| u.key == UnitKey::Store(id_kept)),
            "kept prefix entry must be excluded"
        );
        assert!(
            !u_none.iter().any(|u| u.key == UnitKey::Store(id_wanted)),
            "wanted_chains entry must be protected when CertainReuse != All"
        );
        assert!(
            !u_none.iter().any(|u| u.key == UnitKey::Store(id_ord2)),
            "newest ordinary resume_point must be protected when CertainReuse == None"
        );
        assert!(u_none.iter().any(|u| u.key == UnitKey::Store(id_ord1)));
        assert!(u_none.iter().any(|u| u.key == UnitKey::Store(id_cp)));

        // 2. `CertainReuse::All` unlocks `wanted` & `resume_point` (still excludes `kept`),
        //    and at most ONE `NeedsWrite` unit gets `later: false`!
        let q_all = VictimQuery {
            rights: TakeRights {
                certain_reuse: CertainReuse::All,
                ..q_none.rights
            },
            need: q_none.need,
        };
        let u_all = inner.inkling2_victim_units(&q_all, &t_kept).into_units();
        assert!(!u_all.iter().any(|u| u.key == UnitKey::Store(id_kept)));
        assert!(u_all.iter().any(|u| u.key == UnitKey::Store(id_wanted)));
        assert!(u_all.iter().any(|u| u.key == UnitKey::Store(id_ord2)));
        let needs_write: Vec<_> = u_all
            .iter()
            .filter(|u| u.stage == Stage::NeedsWrite)
            .collect();
        assert!(
            needs_write.len() >= 3,
            "multiple RAM-only entries need write on writable SSD"
        );
        let non_later_count = needs_write.iter().filter(|u| !u.later).count();
        assert_eq!(
            non_later_count, 1,
            "at most 1 NeedsWrite unit may have later=false (single staging buffer)"
        );

        // 3. `host_refused + pages > 0` (`pages_only`): omits checkpoints, omits Extent/DeadLeaves,
        //    and zeroes `bytes` on remaining state units.
        let q_pages_only = VictimQuery {
            rights: q_all.rights,
            need: Need {
                bytes: 1 << 20,
                pages: 1,
                kv: true,
                host_refused: true,
            },
        };
        let u_pages = inner.inkling2_victim_units(&q_pages_only, &[]).into_units();
        assert!(!u_pages.iter().any(|u| u.key == UnitKey::Store(id_cp)));
        assert!(
            !u_pages
                .iter()
                .any(|u| matches!(u.key, UnitKey::Extent | UnitKey::DeadLeaves))
        );
        for u in &u_pages {
            assert_eq!(u.bytes, 0, "pages_only must zero bytes on every unit");
        }

        // 4. `host_refused + pages == 0` (`states_only`): skips freed_by_marks (`pages == 0`)
        //    and omits Extent/DeadLeaves.
        let q_states_only = VictimQuery {
            rights: q_all.rights,
            need: Need {
                bytes: 1 << 20,
                pages: 0,
                kv: false,
                host_refused: true,
            },
        };
        let u_states = inner
            .inkling2_victim_units(&q_states_only, &[])
            .into_units();
        assert!(
            !u_states
                .iter()
                .any(|u| matches!(u.key, UnitKey::Extent | UnitKey::DeadLeaves))
        );
        assert!(!u_states.is_empty());
        for u in &u_states {
            assert_eq!(u.pages, 0, "states_only must skip freed_by_marks (pages=0)");
            assert!(u.bytes > 0);
        }

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Bug 1e: In non-exclusive scheduled mode (`exclusive_turn_active == false`),
    /// `install_state_hit_sync` reclaims the oldest **idle** SWA owner while leaving actively
    /// scheduled lanes untouched, and restores the `StateStore` hit instead of falling back cold.
    #[test]
    fn scheduled_install_state_hit_reclaims_idle_swa_owner_not_active_lane() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;

        let mut inner = build_synthetic_dflash2_inner(256, None);
        let salt = 0x1E00u64;
        let seq_active = 10u32;
        let seq_idle = 11u32;
        let seq_restore = 12u32;

        // Capture a restorable 32-token StateStore entry first (from seq_idle), then fill Group 1
        // SWA completely with `seq_active` (older stamp, ACTIVE) and `seq_idle` (newer stamp, IDLE).
        let hit_tokens: Vec<u32> = (700u32..736u32).collect();
        {
            let rt = inner.paged.as_mut().unwrap();
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                inner.config.num_layer_visits(),
                inner.config.sconv_kernel_size,
                inner.config.num_key_value_heads * inner.config.head_dim,
                inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .unwrap();

            // Populate `seq_active` first so it has the OLDEST turn_end_stamp — verifying our
            // filter protects it by `active_scheduled_seqs` rather than stamp luck!
            let active_tokens: Vec<u32> = (100u32..164u32).collect();
            rt.coordinator.reset_scheduled_request(seq_active).unwrap();
            rt.coordinator
                .record_tokens_all(seq_active, &active_tokens)
                .unwrap();
            rt.coordinator
                .finalize_keep_live_all(seq_active, &[], 0xA111)
                .unwrap();

            // Populate `seq_idle` and capture a StateStore entry at depth 32.
            rt.coordinator.reset_scheduled_request(seq_idle).unwrap();
            rt.coordinator
                .record_tokens_all(seq_idle, &hit_tokens)
                .unwrap();
            rt.state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    seq_idle,
                    &hit_tokens,
                    32,
                    salt,
                    super::StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .unwrap();
            rt.coordinator
                .finalize_keep_live_all(seq_idle, &[], salt)
                .unwrap();

            // Fill any remaining free SWA blocks with another idle filler owner (`seq_idle2`).
            let swa_free = rt
                .coordinator
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            if swa_free > 0 {
                let filler_tokens: Vec<u32> = (800..800 + swa_free * 32).collect();
                rt.coordinator.reset_scheduled_request(13).unwrap();
                rt.coordinator
                    .record_tokens_all(13, &filler_tokens)
                    .unwrap();
                rt.coordinator
                    .finalize_keep_live_all(13, &[], 0xF222)
                    .unwrap();
            }
            assert_eq!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                0,
                "SWA pool must be full"
            );
            assert!(
                rt.coordinator
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks
                    >= 2,
                "Global pool must still have free blocks"
            );
            assert!(!rt.exclusive_turn_active, "must be in scheduled mode");
        }

        // Mark ONLY `seq_active` as an active scheduled lane.
        inner.set_active_scheduled_seqs(&[seq_active]);

        let mut query = hit_tokens[..32].to_vec();
        query.extend_from_slice(&[901, 902, 903, 904]);
        let prefix = inner
            .prepare_prefix_sync(seq_restore, &query, true, salt)
            .expect("scheduled SWA restore must succeed by reclaiming idle SWA owner");
        assert_eq!(
            prefix.effective_cached_prefix_len, 32,
            "scheduled restore must hit depth 32 instead of cold fallback"
        );
        let rt = inner.paged.as_ref().unwrap();
        let swa_live = rt.coordinator.sliding_adapter().unwrap().live_seq_ids();
        assert!(
            swa_live.contains(&seq_active),
            "active scheduled lane seq_active MUST NOT be evicted"
        );
        assert!(
            !swa_live.contains(&seq_idle),
            "oldest idle SWA owner seq_idle must have been reclaimed"
        );
        assert!(swa_live.contains(&seq_restore));

        // Reclaiming `seq_idle` (2 blocks) for `seq_restore` (1 block) leaves 1 free SWA block;
        // fill any remaining free SWA blocks with another active lane (`seq_filler_active = 14`),
        // then mark ALL live SWA owners as active scheduled lanes so 0 free blocks and 0 idle
        // owners remain, and verify a scheduled restore propagates `is_paged_allocation_blocked`
        // Err (so `start_prepared` defers instead of evicting an active lane!).
        {
            let rt = inner.paged.as_mut().unwrap();
            let swa_free = rt
                .coordinator
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            if swa_free > 0 {
                let filler_tokens: Vec<u32> = (1200..1200 + swa_free * 32).collect();
                rt.coordinator.reset_scheduled_request(14).unwrap();
                rt.coordinator
                    .record_tokens_all(14, &filler_tokens)
                    .unwrap();
            }
            assert_eq!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                0,
                "SWA pool must have 0 free blocks before checking active-only deferral"
            );
        }
        let all_active = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .sliding_adapter()
            .unwrap()
            .live_seq_ids();
        inner.set_active_scheduled_seqs(&all_active);
        let Err(err) = inner.prepare_prefix_sync(99, &query, true, salt) else {
            panic!("when all SWA owners are active lanes, scheduled restore must defer via Err");
        };
        assert!(
            super::is_paged_allocation_blocked(&err.reason),
            "returned error must match is_paged_allocation_blocked, got: {}",
            err.reason
        );
        let swa_live_after = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .sliding_adapter()
            .unwrap()
            .live_seq_ids();
        for active in &all_active {
            assert!(
                swa_live_after.contains(active),
                "active lane {active} must remain untouched on deferral"
            );
        }
    }

    /// Bug 16c: Preempting a lane with a long reply (`>= prompt_replay + 2048`) publishes a
    /// non-disposable `StateClass::Ordinary` state (NOT eagerly enqueued into `write_behind`,
    /// survives Checkpoint-first eviction / spills to SSD on reclaim), while a short reply
    /// (`prompt_replay + 512`) publishes a disposable `StateClass::Checkpoint`.
    #[test]
    fn preempt_long_reply_keeps_ordinary_short_reply_keeps_checkpoint() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::ledger::{
            CertainReuse, Need, Reserves, Stage, TakeRights, UnitKey, VictimQuery,
        };
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::engine::scheduler::PreemptionMode;

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-preempt-reply-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(temp_root.join("cache")),
            temp_root: Some(temp_root.clone()),
        };

        let mut inner = build_synthetic_dflash2_inner(4096, None);
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let prompt_tokens: u32 = 64; // prompt_replay = (63 / 32) * 32 = 32
        let short_boundary: u32 = 32 + 512; // 544 < 32 + 2048
        let long_boundary: u32 = 32 + 2048; // 2080 >= 32 + 2048
        let salt = 0x16C2u64;

        let make_conv = |cfg: &mlx_core::models::inkling2::config::Inkling2Config| {
            mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                cfg.num_layer_visits(),
                cfg.sconv_kernel_size,
                cfg.num_key_value_heads * cfg.head_dim,
                cfg.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .unwrap()
        };

        let record_chunked =
            |coord: &mut mlx_core::models::inkling2::kv_cache::Inkling2KVCacheCoordinator,
             seq: u32,
             toks: &[u32]| {
                coord.reset_scheduled_request(seq).unwrap();
                for chunk in toks.chunks(32) {
                    coord.record_tokens_all(seq, chunk).unwrap();
                    coord.prune_sliding_all(seq).unwrap();
                }
            };

        // 1. Short reply lane (seq 1) at boundary 544 -> disposable Checkpoint.
        {
            let rt = inner.paged.as_mut().unwrap();
            let short_toks: Vec<u32> = (1000u32..1000 + short_boundary + 4).collect();
            record_chunked(&mut rt.coordinator, 1, &short_toks);
            rt.conv_states.insert(1, make_conv(&inner.config));
            rt.record_block_boundary_conv(1, short_boundary);
        }
        inner
            .preempt_scheduled_cache_with_prompt(1, prompt_tokens, salt, PreemptionMode::Recompute)
            .expect("preempt short reply");

        // 2. Long reply lane (seq 2) at boundary 2080 -> non-disposable Ordinary, NOT in write_behind!
        {
            let rt = inner.paged.as_mut().unwrap();
            let long_toks: Vec<u32> = (5000u32..5000 + long_boundary + 4).collect();
            record_chunked(&mut rt.coordinator, 2, &long_toks);
            rt.conv_states.insert(2, make_conv(&inner.config));
            rt.record_block_boundary_conv(2, long_boundary);
        }
        inner
            .preempt_scheduled_cache_with_prompt(2, prompt_tokens, salt, PreemptionMode::Recompute)
            .expect("preempt long reply");

        let (short_id, long_id) = {
            let rt = inner.paged.as_ref().unwrap();
            let short_entry = rt
                .state_store
                .store
                .entries()
                .find(|e| e.depth() == short_boundary as usize)
                .expect("short reply state captured");
            let long_entry = rt
                .state_store
                .store
                .entries()
                .find(|e| e.depth() == long_boundary as usize)
                .expect("long reply state captured");
            assert!(
                short_entry.checkpoint(),
                "short reply (< prompt_replay + 2048) must be disposable Checkpoint"
            );
            assert!(
                !long_entry.checkpoint(),
                "long reply (>= prompt_replay + 2048) must be non-disposable Ordinary"
            );
            assert_eq!(
                rt.state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .write_behind
                    .snapshot()
                    .waiting,
                0,
                "preempted long reply must NOT be eagerly enqueued to write_behind"
            );
            (short_entry.id(), long_entry.id())
        };

        // Verify victim ordering: short reply Checkpoint sits in `ahead` (evicted first), while
        // long reply Ordinary sits in `merged` (`Stage::NeedsWrite`, spills to SSD on reclaim).
        let q = VictimQuery {
            rights: TakeRights {
                units: true,
                waits_for_writes: true,
                waits_for_landings: true,
                in_use: false,
                certain_reuse: CertainReuse::All,
                reserves: Reserves::None,
                rebuilt_pools: false,
            },
            need: Need {
                bytes: 1 << 20,
                pages: 0,
                kv: false,
                host_refused: false,
            },
        };
        let runs = inner.inkling2_victim_units(&q, &[]);
        assert!(
            runs.ahead.iter().any(|u| u.key == UnitKey::Store(short_id)),
            "short reply Checkpoint must be in runs.ahead"
        );
        let long_unit = runs
            .merged
            .iter()
            .find(|u| u.key == UnitKey::Store(long_id))
            .expect("long reply Ordinary must be in runs.merged");
        assert_eq!(long_unit.stage, Stage::NeedsWrite);

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Bug 16d: Inkling2's shared `WriteBehind` skips superseded Turn 1/2, persists Turn 3 +
    /// persistent head, does not drop waiting entries on `Busy`, and publishes/clears
    /// `monitor::set_next_wakeup(model_id, wakeup)` in `tick_state_disk(Tick::Full)`.
    #[test]
    fn inkling2_write_behind_skips_superseded_keeps_head_survives_busy_and_sets_wakeup() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use std::sync::atomic::{AtomicU32, Ordering};

        use mlx_core::disk_tier::state_disk::DELAY_SECONDS;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, stats};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::governor::monitor;
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-wb-shared-{}", uuid::Uuid::new_v4()));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let mut inner = build_synthetic_dflash2_inner(256, None);
        let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
        let model_id = 0x16D0_0001u64;
        inner.memory_registration = Some(
            governor
                .register_model(ModelRegistration {
                    model_id,
                    hard_budget: 16 * G,
                    untracked: 0,
                    page_bytes: 4096,
                })
                .expect("register"),
        );
        let geom = mlx_core::models::inkling2::state_disk::Inkling2StateGeometry::from_coordinator(
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
        )
        .unwrap();
        let pid = mlx_core::models::inkling2::state_disk::compute_path_identity(
            &temp_root,
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
            &geom,
            Some(1024),
            None,
        );
        assert!(inner.attach_state_disk(&disk_opts, move || pid).is_some());

        let wakes = Arc::new(AtomicU32::new(0));
        let counted = Arc::clone(&wakes);
        monitor::register_waker(
            model_id,
            Box::new(move || {
                counted.fetch_add(1, Ordering::AcqRel);
                true
            }),
        );

        // Multi-turn conversation sharing a prefix:
        //   Head (32 tok, is_head=true) -> Turn 1 (64 tok) -> Turn 2 (96 tok) -> Turn 3 (128 tok).
        let tokens: Vec<u32> = (1000u32..1136u32).collect();
        let (head_id, t1_id, t2_id, t3_id) = {
            let rt = inner.paged.as_mut().unwrap();
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                inner.config.num_layer_visits(),
                inner.config.sconv_kernel_size,
                inner.config.num_key_value_heads * inner.config.head_dim,
                inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            let mut advance_and_cap = |from: usize, to: usize, is_head: bool| {
                rt.coordinator
                    .record_tokens_all(1, &tokens[from..to])
                    .unwrap();
                rt.coordinator.prune_sliding_all(1).unwrap();
                rt.state_store
                    .capture_boundary_with_window_and_options(
                        &mut rt.coordinator,
                        &conv,
                        1,
                        &tokens[..to],
                        to as u32,
                        0,
                        super::StateClass::Ordinary,
                        None,
                        None,
                        super::CaptureOptions {
                            keep_prev_checkpoint: true,
                            enqueue_write_behind: true,
                            is_head,
                            allow_staging_wait: false,
                            now: 0.0,
                        },
                    )
                    .unwrap()
                    .unwrap()
            };
            let head_id = advance_and_cap(0, 32, true);
            let t1_id = advance_and_cap(32, 64, false);
            let t2_id = advance_and_cap(64, 96, false);
            let t3_id = advance_and_cap(96, 128, false);
            (head_id, t1_id, t2_id, t3_id)
        };

        // 1. At t = 0.0: tick_state_disk(Tick::Full) must publish `monitor::set_next_wakeup(..., Some(DELAY_SECONDS))`.
        io.with(|s| s.now = 0.0);
        inner.tick_state_disk(super::Tick::Full { command_pages: 0 });
        io.with(|s| s.now = DELAY_SECONDS - 0.1);
        monitor::tick(governor);
        assert_eq!(
            wakes.load(Ordering::Acquire),
            0,
            "wakeup not due before DELAY_SECONDS"
        );
        io.with(|s| s.now = DELAY_SECONDS);
        monitor::tick(governor);
        assert_eq!(
            wakes.load(Ordering::Acquire),
            1,
            "tick_state_disk(Tick::Full) must schedule monitor wakeup at DELAY_SECONDS"
        );
        monitor::wake_taken(model_id);

        // 2. While staging buffer is held (`Busy`), stepping at t = DELAY_SECONDS must NOT drop
        //    waiting entries from write_behind!
        let held = inner
            .paged
            .as_mut()
            .unwrap()
            .state_store
            .disk
            .as_mut()
            .unwrap()
            .engine
            .staging
            .take();
        io.with(|s| s.now = DELAY_SECONDS + 1.0);
        inner.tick_state_disk(super::Tick::Full { command_pages: 0 });
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .write_behind
                .snapshot()
                .waiting
                >= 1,
            "Busy staging must NOT drop entries from write_behind"
        );
        inner
            .paged
            .as_mut()
            .unwrap()
            .state_store
            .disk
            .as_mut()
            .unwrap()
            .engine
            .staging = held;

        // 3. Drive `tick_state_disk(Tick::Full)` until write_behind drains: ONLY `head_id` and
        //    `t3_id` persist to SSD; superseded `t1_id` and `t2_id` settle as `Unneeded`!
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            inner.tick_state_disk(super::Tick::Full { command_pages: 0 });
            let waiting = inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .write_behind
                .snapshot()
                .waiting;
            if waiting == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let rt = inner.paged.as_ref().unwrap();
        let disk = rt.state_store.disk.as_ref().unwrap();
        let snap = disk.write_behind.snapshot();
        assert_eq!(snap.waiting, 0, "all write-behind entries must settle");
        assert_eq!(
            snap.durable, 2,
            "only persistent head + Turn 3 must become durable"
        );
        assert_eq!(
            snap.unneeded, 2,
            "superseded Turn 1 + Turn 2 must settle as Unneeded"
        );
        assert!(
            rt.state_store
                .store
                .get(head_id)
                .unwrap()
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "persistent head must be durable on SSD"
        );
        assert!(
            rt.state_store.store.get(t1_id).unwrap().disk().is_none(),
            "superseded Turn 1 must NOT be written to SSD"
        );
        assert!(
            rt.state_store.store.get(t2_id).unwrap().disk().is_none(),
            "superseded Turn 2 must NOT be written to SSD"
        );
        assert!(
            rt.state_store
                .store
                .get(t3_id)
                .unwrap()
                .disk()
                .is_some_and(|c| c.landed && !c.chain_owed),
            "newest Turn 3 must be durable on SSD"
        );

        // 4. Once durable, next_wakeup is cleared to `None` (monitor::tick fires no extra wake).
        assert_eq!(
            disk.write_behind
                .next_wakeup(&rt.state_store.store, disk.tier.persistent),
            None
        );
        io.with(|s| s.now = DELAY_SECONDS + 100.0);
        monitor::tick(governor);
        assert_eq!(
            wakes.load(Ordering::Acquire),
            1,
            "cleared wakeup must not trigger spurious wakes once durable"
        );

        monitor::forget_waker(model_id);
        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    struct CheckpointIntervalGuard(Option<u32>);

    impl CheckpointIntervalGuard {
        fn set(interval: u32) -> Self {
            let prev = mlx_core::models::inkling2::state_disk::CHECKPOINT_INTERVAL_OVERRIDE
                .with(|cell| cell.replace(Some(interval)));
            Self(prev)
        }
    }

    impl Drop for CheckpointIntervalGuard {
        fn drop(&mut self) {
            mlx_core::models::inkling2::state_disk::CHECKPOINT_INTERVAL_OVERRIDE
                .with(|cell| cell.set(self.0));
        }
    }

    /// Reproduces the multi-sub-slice Group 1 SWA exhaustion scenario (`20:24:10` frontier
    /// mismatch) across BOTH fast (`budget_ms = None`) and resumable (`budget_ms = Some(0.0)`)
    /// prefill paths:
    /// - Unit `[64..224)` splits across rolling checkpoint `128` and prompt junction `192`
    ///   (`sub0 = [64..128)` = 64 tok = 2 blocks, `sub1 = [128..192)` = 64 tok = 2 blocks,
    ///   `sub2 = [192..224)` = 32 tok = 1 block).
    /// - An ACTIVE peer holds Group 1 SWA blocks so `sub0` fits (2 free blocks) but `sub1` hits
    ///   `allocation_blocked`.
    /// - Verifies atomic rollback back to `unit_start = 64` (0 leaked KV tokens in Group 0 & 1,
    ///   exact `unit_initial_conv`, `block_boundary_conv <= 64`, draft lane `committed_len == 64`,
    ///   no partial checkpoint, SWA blocks `[0..64)` unpruned).
    /// - Verifies fail-closed `pos == start` guard rejects mismatched `start`.
    /// - Once SWA frees up, retrying completes cleanly at `224` with ZERO duplicate tokens and
    ///   bit-identical final logits to an uninterrupted baseline!
    #[test]
    fn multi_sub_slice_swa_exhaustion_rolls_back_atomically_and_guards_frontier() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefillPass};

        let _cp_guard = CheckpointIntervalGuard::set(128);
        let gen_stream = mlx_core::stream::Stream::generation();
        let prompt: Vec<u32> = (0u32..224u32).map(|i| 10 + (i % 80)).collect();

        let drive_unit =
            |inner: &mut mlx_core::models::inkling2::model::Inkling2Inner,
             seq_id: super::SeqId,
             start: usize,
             end: usize,
             salt: u64,
             budget_ms: Option<f64>|
             -> napi::bindgen_prelude::Result<Option<mlx_core::array::MxArray>> {
                for _ in 0..256 {
                    match inner.run_paged_prefill_pass(
                        seq_id, &prompt, start, end, salt, true, gen_stream, budget_ms,
                    )? {
                        ScheduledPrefillPass::Paused => {}
                        ScheduledPrefillPass::Done(logits) => return Ok(logits),
                    }
                }
                panic!("prefill pass did not terminate");
            };

        // 1. Uninterrupted baseline run (`[0..64)` then `[64..224)`).
        let mut baseline = build_synthetic_dflash2_inner_with_window(512, None, 64, 3);
        let seq_base = 1u32;
        baseline
            .prepare_prefix_sync(seq_base, &prompt, true, 0xB001)
            .expect("prepare baseline");
        assert!(
            baseline
                .begin_scheduled_dspark(seq_base, 0)
                .expect("dspark base")
        );
        assert!(
            drive_unit(&mut baseline, seq_base, 0, 64, 0xB001, None)
                .expect("base prefix")
                .is_none()
        );
        let base_logits = drive_unit(&mut baseline, seq_base, 64, 224, 0xB001, None)
            .expect("base unit")
            .expect("final logits");
        let base_vec = base_logits.to_float32().expect("base f32").to_vec();

        // 2. Test BOTH fast path (`None`) and resumable multi-step path (`Some(0.0)`).
        for (case_idx, budget_ms) in [None, Some(0.0)].into_iter().enumerate() {
            let mut inner = build_synthetic_dflash2_inner_with_window(512, None, 64, 3);
            let seq_id = 10u32 + case_idx as u32;
            let seq_peer = 50u32 + case_idx as u32;
            let salt = 0xC100u64 + case_idx as u64;

            inner
                .prepare_prefix_sync(seq_id, &prompt, true, salt)
                .expect("prepare seq");
            assert!(
                inner
                    .begin_scheduled_dspark(seq_id, 0)
                    .expect("begin dspark"),
                "scheduled DFlash2 lane must activate at pos=0"
            );
            assert!(
                drive_unit(&mut inner, seq_id, 0, 64, salt, None)
                    .expect("prefix [0..64)")
                    .is_none()
            );
            // Clear any pre-unit state_store entries so we can verify zero partial publications.
            {
                let rt = inner.paged.as_mut().unwrap();
                rt.state_store.clear_ram_and_checkpoints();
                rt.state_store.sync_marks(&rt.coordinator);
            }

            // Fill Group 1 SWA with an ACTIVE scheduled peer leaving EXACTLY 2 free blocks:
            // enough for sub-slice 0 (`[64..128)` = 64 tok = 2 blocks), NOT sub-slice 1 (`[128..192)`).
            inner.set_active_scheduled_seqs(&[seq_id, seq_peer]);
            {
                let rt = inner.paged.as_mut().unwrap();
                let swa_free = rt
                    .coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks;
                assert!(
                    swa_free >= 4,
                    "need >= 4 free SWA blocks before pinning active peer, got {swa_free}"
                );
                let peer_blocks = swa_free - 2;
                let peer_tokens: Vec<u32> = (0..peer_blocks * 32).map(|i| 1 + (i % 50)).collect();
                rt.coordinator.reset_scheduled_request(seq_peer).unwrap();
                rt.coordinator
                    .record_tokens_all(seq_peer, &peer_tokens)
                    .unwrap();
                let remaining_swa = rt
                    .coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks;
                assert_eq!(
                    remaining_swa, 2,
                    "Group 1 SWA must have exact room for sub-slice 0 (2 blocks) only"
                );
            }

            // Attempt `[64..224)`: sub0 fits in 2 SWA blocks, sub1 hits Group 1 allocation_blocked!
            let Err(err) = drive_unit(&mut inner, seq_id, 64, 224, salt, budget_ms) else {
                panic!("sub-slice 1 SWA exhaustion must return allocation_blocked");
            };
            assert!(
                super::is_paged_allocation_blocked(&err.reason),
                "case {case_idx}: expected allocation_blocked, got: {}",
                err.reason
            );

            // Verify atomic rollback to exact `unit_start = 64` (ZERO leaked tokens!).
            assert!(
                !inner.prefill_runs.contains_key(&seq_id),
                "case {case_idx}: failed unit must not leave stale prefill_runs entry"
            );
            {
                let rt = inner.paged.as_ref().unwrap();
                assert_eq!(
                    rt.coordinator.request_token_count_all(seq_id).unwrap(),
                    64,
                    "case {case_idx}: BOTH Group 0 and Group 1 must roll back to unit_start=64"
                );
                assert_eq!(
                    rt.current_block_boundary_conv(seq_id).map(|(b, _)| b),
                    Some(64),
                    "case {case_idx}: block_boundary_conv must stay at 64 (no stale 128)"
                );
                assert_eq!(
                    rt.state_store.store.entries().count(),
                    0,
                    "case {case_idx}: failed unit must not publish partial checkpoint at 128"
                );
            }
            assert_eq!(
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seq_id)
                    .expect("dspark lane must survive atomic rollback")
                    .ctx
                    .committed_len(),
                64,
                "case {case_idx}: draft lane must remain at exact unit_start=64"
            );

            // Verify fail-closed `pos == start` guard rejects a mismatched start without appending.
            let Err(mismatch_err) = inner.run_paged_prefill_pass(
                seq_id, &prompt, 32, 128, salt, true, gen_stream, budget_ms,
            ) else {
                panic!("mismatched start must fail closed");
            };
            assert!(
                mismatch_err.reason.contains("frontier mismatch"),
                "case {case_idx}: expected frontier mismatch error, got: {}",
                mismatch_err.reason
            );
            assert_eq!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .request_token_count_all(seq_id)
                    .unwrap(),
                64,
                "case {case_idx}: frontier mismatch guard must not append tokens"
            );

            // Release active peer so SWA space opens up, then retry `[64..224)`!
            inner
                .release_scheduled_cache(seq_peer)
                .expect("release peer");
            inner.set_active_scheduled_seqs(&[seq_id]);

            let retry_logits = drive_unit(&mut inner, seq_id, 64, 224, salt, budget_ms)
                .expect("retry after SWA frees up must succeed")
                .expect("retry must produce final logits");
            let retry_vec = retry_logits.to_float32().expect("retry f32").to_vec();
            assert_eq!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .request_token_count_all(seq_id)
                    .unwrap(),
                224,
                "case {case_idx}: retry must finish at exact end=224 with zero duplicate tokens"
            );
            assert_eq!(
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seq_id)
                    .unwrap()
                    .ctx
                    .committed_len(),
                224
            );
            assert_eq!(
                retry_vec, base_vec,
                "case {case_idx}: retried logits must be bit-identical to uninterrupted baseline"
            );
            let depths: Vec<usize> = inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .entries()
                .map(|e| e.depth())
                .collect();
            assert!(
                depths.contains(&128) && depths.contains(&192),
                "case {case_idx}: expected checkpoint 128 and junction 192, got {depths:?}"
            );
        }
    }

    /// Verifies proactive Group 1 (SWA) idle-owner reclaim runs BEFORE a multi-sub-slice prefill
    /// unit commits sub-slice 0 so an idle owner never causes spurious `allocation_blocked`.
    #[test]
    fn proactive_swa_reclaim_evicts_idle_owner_before_multi_sub_slice_prefill() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefillPass};

        let _cp_guard = CheckpointIntervalGuard::set(128);
        let gen_stream = mlx_core::stream::Stream::generation();
        let prompt: Vec<u32> = (0u32..224u32).map(|i| 15 + (i % 70)).collect();
        let mut inner = build_synthetic_dflash2_inner_with_window(512, None, 64, 3);
        let seq_id = 20u32;
        let seq_idle = 21u32;
        let salt = 0xD200u64;

        inner
            .prepare_prefix_sync(seq_id, &prompt, true, salt)
            .expect("prepare seq");
        inner
            .run_paged_prefill_pass(seq_id, &prompt, 0, 64, salt, true, gen_stream, None)
            .expect("prefix [0..64)");

        // Fill Group 1 SWA with an IDLE owner (NOT in `active_scheduled_seqs`), leaving only 2 free blocks.
        inner.set_active_scheduled_seqs(&[seq_id]);
        {
            let rt = inner.paged.as_mut().unwrap();
            let swa_free = rt
                .coordinator
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            let idle_blocks = swa_free - 2;
            let idle_tokens: Vec<u32> = (0..idle_blocks * 32).map(|i| 5 + (i % 40)).collect();
            rt.coordinator.reset_scheduled_request(seq_idle).unwrap();
            rt.coordinator
                .record_tokens_all(seq_idle, &idle_tokens)
                .unwrap();
            rt.coordinator
                .finalize_keep_live_all(seq_idle, &[], 0x1D1E)
                .unwrap();
        }

        // Prefill `[64..224)` must proactively reclaim `seq_idle` and succeed on the FIRST attempt!
        match inner
            .run_paged_prefill_pass(seq_id, &prompt, 64, 224, salt, true, gen_stream, None)
            .expect("proactive SWA reclaim must let unit finish on first try")
        {
            ScheduledPrefillPass::Done(Some(_)) => {}
            other => panic!(
                "expected Done(Some(logits)), got {}",
                matches!(other, ScheduledPrefillPass::Paused)
            ),
        }
        let rt = inner.paged.as_ref().unwrap();
        assert_eq!(rt.coordinator.request_token_count_all(seq_id).unwrap(), 224);
        assert!(
            !rt.coordinator.is_live_all(seq_idle),
            "idle SWA owner must be reclaimed proactively"
        );
    }

    /// Verifies periodic decode rolling checkpoints capture `StateClass::Checkpoint` at multiples
    /// of `checkpoint_interval_tokens()` for BOTH single-sequence and batched AR decode, using
    /// `seq_cache_salt` and respecting `seq_reuse_cache` opt-out BEFORE SWA pruning.
    #[test]
    fn decode_rolling_checkpoint_captures_at_interval_for_single_and_batched() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;

        let _cp_guard = CheckpointIntervalGuard::set(64);
        let gen_stream = mlx_core::stream::Stream::generation();

        // 1. Single-sequence AR decode crossing boundary 63 -> 64.
        {
            let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 2);
            let seq = 1u32;
            let salt = 0xE101u64;
            let prompt: Vec<u32> = (0u32..63u32).map(|i| 10 + (i % 60)).collect();
            inner
                .prepare_prefix_sync(seq, &prompt, true, salt)
                .expect("prepare single");
            inner
                .run_paged_prefill_pass(seq, &prompt, 0, prompt.len(), salt, true, gen_stream, None)
                .expect("prefill 63");
            // Clear prompt junction (32) so only decode checkpoint (64) is inspected.
            {
                let rt = inner.paged.as_mut().unwrap();
                rt.state_store.clear_ram_and_checkpoints();
                rt.state_store.sync_marks(&rt.coordinator);
            }
            let _ = inner.paged_decode_step(seq, 42).expect("decode 63->64");
            let _ = inner.settle_paged_step(seq).expect("settle single");

            let mut full = prompt.clone();
            full.push(42);
            // `lookup_deepest_restorable` requires strictly shorter prefix (`max_depth = len - 1`),
            // so append a trailing query token to probe the depth-64 checkpoint.
            full.push(99);
            let rt = inner.paged.as_ref().unwrap();
            let hit = rt
                .state_store
                .lookup_deepest_restorable(&rt.coordinator, &full, salt)
                .expect("single AR decode must capture rolling checkpoint at 64");
            assert_eq!(hit.depth, 64);
            assert!(
                rt.state_store.store.get(hit.id).unwrap().checkpoint(),
                "decode rolling capture must use StateClass::Checkpoint"
            );
            // Wrong salt must not hit.
            assert!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &full, salt ^ 1)
                    .is_none()
            );
        }

        // 2. Scheduled batched AR decode crossing 63 -> 64 with one cache-enabled lane and one
        //    cache-opted-out (`reuse_cache = false`) peer lane.
        {
            let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 2);
            let seq_ok = 2u32;
            let seq_optout = 3u32;
            let salt_ok = 0xE201u64;
            let salt_optout = 0xE202u64;
            let prompt_ok: Vec<u32> = (0u32..63u32).map(|i| 20 + (i % 50)).collect();
            let prompt_optout: Vec<u32> = (0u32..63u32).map(|i| 30 + (i % 50)).collect();

            inner
                .prepare_prefix_sync(seq_ok, &prompt_ok, true, salt_ok)
                .expect("prepare ok");
            inner
                .run_paged_prefill_pass(
                    seq_ok,
                    &prompt_ok,
                    0,
                    prompt_ok.len(),
                    salt_ok,
                    true,
                    gen_stream,
                    None,
                )
                .expect("prefill ok");

            inner
                .prepare_prefix_sync(seq_optout, &prompt_optout, false, salt_optout)
                .expect("prepare optout");
            inner
                .run_paged_prefill_pass(
                    seq_optout,
                    &prompt_optout,
                    0,
                    prompt_optout.len(),
                    salt_optout,
                    false,
                    gen_stream,
                    None,
                )
                .expect("prefill optout");

            {
                let rt = inner.paged.as_mut().unwrap();
                rt.state_store.clear_ram_and_checkpoints();
                rt.state_store.sync_marks(&rt.coordinator);
            }

            let rows = [(seq_ok, 55u32), (seq_optout, 56u32)];
            let _ = inner
                .paged_decode_step_batched(&rows)
                .expect("batched decode 63->64");
            inner
                .finish_scheduled_decode_batch(&rows)
                .expect("finish batched decode");

            let mut full_ok = prompt_ok.clone();
            full_ok.push(55);
            full_ok.push(99);
            let mut full_optout = prompt_optout.clone();
            full_optout.push(56);
            full_optout.push(99);
            let rt = inner.paged.as_ref().unwrap();
            let hit = rt
                .state_store
                .lookup_deepest_restorable(&rt.coordinator, &full_ok, salt_ok)
                .expect(
                    "batched AR decode must capture rolling checkpoint at 64 for reuse_cache=true",
                );
            assert_eq!(hit.depth, 64);
            assert!(rt.state_store.store.get(hit.id).unwrap().checkpoint());
            assert!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &full_optout, salt_optout)
                    .is_none(),
                "reuse_cache=false lane must NOT publish decode rolling checkpoint"
            );
            assert_eq!(rt.state_store.store.entries().count(), 1);
        }
    }

    /// Regression for Codex Finding 1: when a new lane is admitted via
    /// `prepare_contended_prefix` / `prepare_scheduled_prefix` AFTER `set_active_scheduled_seqs`
    /// snapshotted only older lanes, step-level Group 1 (SWA) reclaim MUST NOT evict the newly
    /// admitted live lane (even though its `turn_end_stamp` is `0`, older than finalized idle
    /// owners!). Once `scheduled_turn_closed` fires, the lane drops out of
    /// `active_scheduled_seqs` and becomes reclaimable.
    #[test]
    fn swa_reclaim_protects_newly_admitted_lane_after_stale_active_snapshot() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefillPass, ScheduledPrefixAdmission,
        };

        let _cp_guard = CheckpointIntervalGuard::set(128);
        let gen_stream = mlx_core::stream::Stream::generation();
        let mut inner = build_synthetic_dflash2_inner_with_window(512, None, 64, 3);

        let seq_a = 10u32;
        let seq_b = 11u32;
        let seq_seed = 12u32;
        let seq_idle = 13u32;
        let salt_a = 0xF101u64;
        let salt_b = 0xF102u64;

        let prompt_a: Vec<u32> = (0u32..224u32).map(|i| 10 + (i % 70)).collect();
        let prompt_b_prefix: Vec<u32> = (0u32..36u32).map(|i| 40 + (i % 60)).collect();

        // 1. Seed a restorable depth-32 StateStore entry for `prompt_b_prefix` then release seed.
        inner
            .prepare_prefix_sync(seq_seed, &prompt_b_prefix, true, salt_b)
            .expect("prepare seed");
        inner
            .run_paged_prefill_pass(
                seq_seed,
                &prompt_b_prefix,
                0,
                prompt_b_prefix.len(),
                salt_b,
                true,
                gen_stream,
                None,
            )
            .expect("prefill seed");
        inner
            .release_scheduled_cache(seq_seed)
            .expect("release seed");

        // 2. Admit & partially prefill Lane A (`[0..64)`).
        inner
            .prepare_scheduled_prefix(seq_a, &prompt_a, &[], true, salt_a, 32)
            .expect("prepare seq_a");
        inner
            .run_paged_prefill_pass(seq_a, &prompt_a, 0, 64, salt_a, true, gen_stream, None)
            .expect("prefill seq_a [0..64)");

        // 3. Mirror `HybridSchedulerState::admit_prepared`: snapshot `active_scheduled_seqs`
        //    BEFORE prefix preparation (`[seq_a]` only), then admit `seq_b` via
        //    `prepare_contended_prefix` WITHOUT refreshing `set_active_scheduled_seqs`!
        inner.set_active_scheduled_seqs(&[seq_a]);
        let admission = inner
            .prepare_contended_prefix(seq_b, &prompt_b_prefix, &[], true, salt_b, 32)
            .expect("prepare_contended_prefix seq_b");
        match admission {
            ScheduledPrefixAdmission::Ready(prefix) => {
                assert_eq!(prefix.effective_cached_prefix_len, 32);
            }
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("expected Ready RAM StateStore restore for seq_b");
            }
        }

        // 4. Fill remaining Group 1 SWA blocks with a finalized idle owner (`seq_idle` has a
        //    newer non-zero `turn_end_stamp`, whereas newly admitted `seq_b` has stamp 0!),
        //    leaving only 2 free SWA blocks so Lane A's `[64..224)` must trigger SWA reclaim.
        {
            let rt = inner.paged.as_mut().unwrap();
            assert_eq!(rt.coordinator.request_token_count_all(seq_b), Ok(32));
            assert!(
                rt.coordinator
                    .full_adapter()
                    .block_table_for(seq_b)
                    .is_some()
            );
            assert!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_table_for(seq_b)
                    .is_some()
            );
            assert!(rt.conv_states.contains_key(&seq_b));
            let swa_free = rt
                .coordinator
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            let idle_blocks = swa_free.saturating_sub(2).max(1);
            let idle_tokens: Vec<u32> = (0..idle_blocks * 32).map(|i| 5 + (i % 40)).collect();
            rt.coordinator.reset_scheduled_request(seq_idle).unwrap();
            rt.coordinator
                .record_tokens_all(seq_idle, &idle_tokens)
                .unwrap();
            rt.coordinator
                .finalize_keep_live_all(seq_idle, &[], 0x1D1E)
                .unwrap();
        }

        // 5. Run step-level SWA reclaim + prefill pass for Lane A: `seq_idle` must be reclaimed
        //    while newly admitted `seq_b` keeps both KV groups and its ShortConv state intact!
        inner.ensure_swa_headroom_for_total(seq_a, 224);
        match inner
            .run_paged_prefill_pass(seq_a, &prompt_a, 64, 224, salt_a, true, gen_stream, None)
            .expect("seq_a [64..224) must succeed by reclaiming seq_idle")
        {
            ScheduledPrefillPass::Done(Some(_)) => {}
            ScheduledPrefillPass::Done(None) | ScheduledPrefillPass::Paused => {
                panic!("expected Done(Some(logits)) for seq_a");
            }
        }
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(
                rt.coordinator.request_token_count_all(seq_b),
                Ok(32),
                "newly admitted lane seq_b must remain live in BOTH KV groups after SWA reclaim"
            );
            assert!(
                rt.coordinator
                    .full_adapter()
                    .block_table_for(seq_b)
                    .is_some()
                    && rt
                        .coordinator
                        .sliding_adapter()
                        .unwrap()
                        .block_table_for(seq_b)
                        .is_some(),
                "newly admitted lane seq_b must retain both Global and SWA block tables"
            );
            assert!(
                rt.conv_states.contains_key(&seq_b),
                "newly admitted lane seq_b must retain its ShortConv state after SWA reclaim"
            );
            assert!(
                !rt.coordinator.is_live_all(seq_idle),
                "idle owner seq_idle must be reclaimed instead of newly admitted seq_b"
            );
        }

        // 6. Once `scheduled_turn_closed(seq_b)` runs, `seq_b` drops out of
        //    `active_scheduled_seqs` and becomes eligible for SWA reclaim.
        inner.scheduled_turn_closed(seq_b);
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .active_scheduled_seqs
                .contains(&seq_b),
            "scheduled_turn_closed must remove seq_b from active_scheduled_seqs"
        );
    }

    /// Regression for Codex Finding 2: verifies scheduled speculative verification (multi-token
    /// DFlash2 accept crossing a rolling checkpoint interval, e.g. `61 -> 66` across `64`) AND
    /// scheduled AR peer verification (`63 -> 64`) both capture restorable `StateClass::Checkpoint`
    /// entries BEFORE `settle_committed` prunes SWA, carrying the 4-bit `DraftContextWindow` on
    /// DFlash2 lanes while respecting `reuse_cache = false` opt-out.
    #[test]
    fn scheduled_speculative_verify_captures_decode_rolling_checkpoint_before_swa_prune() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};

        let _cp_guard = CheckpointIntervalGuard::set(64);
        let gen_stream = mlx_core::stream::Stream::generation();
        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 4);

        let seq_spec = 1u32;
        let seq_optout = 2u32;
        let seq_ar = 3u32;
        let seq_restore = 4u32;
        let salt_spec = 0xF201u64;
        let salt_optout = 0xF202u64;
        let salt_ar = 0xF203u64;

        let prompt_spec: Vec<u32> = (0u32..61u32).map(|i| 10 + (i % 50)).collect();
        let prompt_optout: Vec<u32> = (0u32..61u32).map(|i| 25 + (i % 50)).collect();
        let prompt_ar: Vec<u32> = (0u32..63u32).map(|i| 40 + (i % 50)).collect();

        // Prefill two speculative DFlash2 lanes to 61 tokens (one cacheable, one reuse_cache=false)
        // and one AR peer lane to 63 tokens.
        inner
            .prepare_prefix_sync(seq_spec, &prompt_spec, true, salt_spec)
            .expect("prepare spec");
        assert!(
            inner
                .begin_scheduled_dspark(seq_spec, 0)
                .expect("begin spec")
        );
        inner
            .run_paged_prefill_pass(
                seq_spec,
                &prompt_spec,
                0,
                prompt_spec.len(),
                salt_spec,
                true,
                gen_stream,
                None,
            )
            .expect("prefill spec");

        inner
            .prepare_prefix_sync(seq_optout, &prompt_optout, false, salt_optout)
            .expect("prepare optout");
        assert!(
            inner
                .begin_scheduled_dspark(seq_optout, 0)
                .expect("begin optout")
        );
        inner
            .run_paged_prefill_pass(
                seq_optout,
                &prompt_optout,
                0,
                prompt_optout.len(),
                salt_optout,
                false,
                gen_stream,
                None,
            )
            .expect("prefill optout");

        inner
            .prepare_prefix_sync(seq_ar, &prompt_ar, true, salt_ar)
            .expect("prepare ar");
        inner
            .run_paged_prefill_pass(
                seq_ar,
                &prompt_ar,
                0,
                prompt_ar.len(),
                salt_ar,
                true,
                gen_stream,
                None,
            )
            .expect("prefill ar");

        // Clear prompt-time junctions so only rolling checkpoints captured by the scheduled verify
        // commit exist in `state_store`.
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.state_store.clear_ram_and_checkpoints();
            rt.state_store.sync_marks(&rt.coordinator);
        }

        let spec_verify_tokens = vec![71u32, 72, 73, 74, 75, 76, 77, 78];
        let optout_verify_tokens = vec![81u32, 82, 83, 84, 85, 86, 87, 88];
        let ar_verify_tokens = vec![91u32];

        let verify_rows = vec![
            ScheduledVerifyRow {
                seq_id: seq_spec,
                first_position: 61,
                tokens: spec_verify_tokens.clone(),
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: seq_optout,
                first_position: 61,
                tokens: optout_verify_tokens.clone(),
                speculative: true,
            },
            ScheduledVerifyRow {
                seq_id: seq_ar,
                first_position: 63,
                tokens: ar_verify_tokens.clone(),
                speculative: false,
            },
        ];
        let _ = inner
            .verify_scheduled_dspark(&verify_rows)
            .expect("scheduled verify wave");

        // Commit `keep = 5` on both speculative lanes (crossing boundary 64 -> 66, followed by
        // `settle_committed` SWA pruning) and `keep = 1` on the AR peer (63 -> 64).
        let commit_results = inner
            .commit_scheduled_dspark(&[
                ScheduledVerifyCommit {
                    seq_id: seq_spec,
                    keep: 5,
                },
                ScheduledVerifyCommit {
                    seq_id: seq_optout,
                    keep: 5,
                },
                ScheduledVerifyCommit {
                    seq_id: seq_ar,
                    keep: 1,
                },
            ])
            .expect("scheduled commit wave");
        assert!(commit_results.iter().all(Result::is_ok));

        let mut query_spec = prompt_spec.clone();
        query_spec.extend_from_slice(&spec_verify_tokens[..3]); // exact depth 64
        query_spec.push(99); // trailing query token required by lookup_deepest_restorable

        let mut query_optout = prompt_optout.clone();
        query_optout.extend_from_slice(&optout_verify_tokens[..3]);
        query_optout.push(99);

        let mut query_ar = prompt_ar.clone();
        query_ar.push(ar_verify_tokens[0]); // exact depth 64
        query_ar.push(99);

        {
            let rt = inner.paged.as_ref().unwrap();
            let hit_spec = rt
                .state_store
                .lookup_deepest_restorable(&rt.coordinator, &query_spec, salt_spec)
                .expect(
                    "scheduled DFlash2 multi-token commit must capture rolling checkpoint at 64",
                );
            assert_eq!(hit_spec.depth, 64);
            let entry_spec = rt.state_store.store.get(hit_spec.id).unwrap();
            assert!(
                entry_spec.checkpoint(),
                "scheduled speculative rolling capture must use StateClass::Checkpoint"
            );
            assert!(
                entry_spec.ram().unwrap().draft_window.is_some(),
                "DFlash2 decode rolling checkpoint must carry its 4-bit DraftContextWindow"
            );
            assert!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &query_spec, salt_spec ^ 1)
                    .is_none(),
                "wrong salt must not hit speculative checkpoint"
            );
            assert!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &query_optout, salt_optout)
                    .is_none(),
                "reuse_cache=false speculative lane must NOT publish rolling checkpoint"
            );

            let hit_ar = rt
                .state_store
                .lookup_deepest_restorable(&rt.coordinator, &query_ar, salt_ar)
                .expect("scheduled AR peer commit must capture rolling checkpoint at 64");
            assert_eq!(hit_ar.depth, 64);
            assert!(rt.state_store.store.get(hit_ar.id).unwrap().checkpoint());
            assert_eq!(rt.state_store.store.entries().count(), 2);
        }

        // Verify the captured DFlash2 rolling checkpoint actually restores onto a fresh lane
        // and resumes DFlash2 speculation at position 64!
        let restored = inner
            .prepare_prefix_sync(seq_restore, &query_spec, true, salt_spec)
            .expect("restore speculative rolling checkpoint");
        assert_eq!(restored.effective_cached_prefix_len, 64);
        assert!(
            inner
                .begin_scheduled_dspark(seq_restore, 64)
                .expect("begin_scheduled_dspark on restored rolling checkpoint"),
            "restored DFlash2 rolling checkpoint must reactivate speculation at depth 64"
        );
    }

    /// Regression for Codex Finding 3: a single-lane fault during batched DFlash2 proposal
    /// selection OR batched DFlash2 tap append MUST fail ONLY the broken lane (and discard its
    /// dirty draft owner + invalidate any gapped draft window) while every healthy peer lane in
    /// the wave succeeds and continues speculating cleanly.
    #[test]
    fn batched_dflash2_propose_and_tap_append_fault_isolation_preserves_healthy_peer() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::array::{DType, MxArray};
        use mlx_core::engine::hybrid_scheduler::{
            ScheduledProposalRequest, ScheduledVerifyCommit, ScheduledVerifyRow,
        };
        use mlx_core::engine::params::ChatParams;
        use mlx_core::models::inkling2::dflash2::Inkling2DraftContext;
        use mlx_core::models::qwen3_5::dflash2::DFlash2Model;
        use mlx_core::sampling::SamplingConfig;

        let gen_stream = mlx_core::stream::Stream::generation();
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
        let mut host_sampled_params = greedy_params.clone();
        host_sampled_params.repetition_penalty = 1.1;
        host_sampled_params.sampling_config = Some(SamplingConfig {
            temperature: Some(0.8),
            ..SamplingConfig::default()
        });

        // Part A: Single-lane selector fault during `propose_scheduled_dspark_batch`.
        {
            let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 4);
            let seq_bad = 1u32;
            let seq_ok = 2u32;
            let prompt_bad: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17];
            let prompt_ok: Vec<u32> = vec![20, 21, 22, 23, 24, 25, 26, 27];

            for (seq, prompt, salt) in [
                (seq_bad, &prompt_bad, 0xA1u64),
                (seq_ok, &prompt_ok, 0xA2u64),
            ] {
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

            // Poison `seq_bad`'s draft context with NaN taps so host-sampled selection returns Err.
            {
                let h = inner.config.hidden_size as i64;
                let draft = inner.dflash2.as_ref().unwrap();
                let n_taps = draft.config.target_layers.len();
                let nan_tap = MxArray::from_float32(&vec![f32::NAN; 2 * h as usize], &[2, h])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let nan_taps: Vec<MxArray> = (0..n_taps).map(|_| nan_tap.clone()).collect();
                let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seq_bad).unwrap();
                let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx else {
                    panic!("expected DFlash2 lane");
                };
                dctx.append_taps(draft, &nan_taps, &[30, 31]).unwrap();
            }

            let mut rng_bad = rand::rng();
            let mut rng_ok = rand::rng();
            let mut prop_iter = inner
                .propose_scheduled_dspark_batch(&mut [
                    ScheduledProposalRequest {
                        seq_id: seq_bad,
                        anchor: 31,
                        max_drafts: 7,
                        params: &host_sampled_params,
                        rng: &mut rng_bad,
                        confidence: false,
                    },
                    ScheduledProposalRequest {
                        seq_id: seq_ok,
                        anchor: 27,
                        max_drafts: 7,
                        params: &greedy_params,
                        rng: &mut rng_ok,
                        confidence: true,
                    },
                ])
                .into_iter();
            assert!(
                prop_iter.next().unwrap().is_err(),
                "NaN-poisoned lane must fail proposal cleanly"
            );
            assert!(
                !inner.scheduled_dspark.seq_lanes.contains_key(&seq_bad),
                "failing proposal lane must be discarded from seq_lanes (never parked dirty)"
            );
            let mut ok_prop = prop_iter
                .next()
                .unwrap()
                .expect("healthy peer must succeed despite sibling proposal fault");
            ok_prop.materialize_draft_ids().unwrap();
            assert_eq!(ok_prop.draft_ids.len(), 7);
            assert!(inner.scheduled_dspark.seq_lanes.contains_key(&seq_ok));

            // Confirm healthy peer verifies + commits cleanly after sibling failure.
            let mut verify_tokens = vec![27u32];
            verify_tokens.extend(ok_prop.draft_ids.iter().map(|&t| t as u32));
            let _ = inner
                .verify_scheduled_dspark(&[ScheduledVerifyRow {
                    seq_id: seq_ok,
                    first_position: 8,
                    tokens: verify_tokens,
                    speculative: true,
                }])
                .expect("healthy peer verify");
            let commit = inner
                .commit_scheduled_dspark(&[ScheduledVerifyCommit {
                    seq_id: seq_ok,
                    keep: 4,
                }])
                .expect("healthy peer commit");
            assert!(commit[0].is_ok());
            assert_eq!(
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seq_ok)
                    .unwrap()
                    .ctx
                    .committed_len(),
                12
            );
        }

        // Part B: Mid-batch ring-store fault during `commit_scheduled_dspark` (`append_committed_taps_batch`).
        {
            let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 4);
            let seqs = [10u32, 11, 12];
            for (idx, &seq) in seqs.iter().enumerate() {
                let prompt: Vec<u32> = (0u32..8u32)
                    .map(|k| ((idx as u32) * 15 + k + 5) % 100)
                    .collect();
                let salt = 0xB0u64 + idx as u64;
                inner
                    .prepare_prefix_sync(seq, &prompt, true, salt)
                    .expect("prepare");
                assert!(inner.begin_scheduled_dspark(seq, 0).expect("begin"));
                inner
                    .run_paged_prefill_pass(
                        seq,
                        &prompt,
                        0,
                        prompt.len(),
                        salt,
                        true,
                        gen_stream,
                        None,
                    )
                    .expect("prefill");
            }

            let verify_rows: Vec<ScheduledVerifyRow> = seqs
                .iter()
                .enumerate()
                .map(|(idx, &seq)| ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: 8,
                    tokens: (0u32..8u32)
                        .map(|k| ((idx as u32) * 12 + k + 40) % 100)
                        .collect(),
                    speculative: true,
                })
                .collect();
            let _ = inner
                .verify_scheduled_dspark(&verify_rows)
                .expect("3-lane verify wave");

            // Corrupt middle lane (`seqs[1]`) draft ring buffer so `append_batched` fails mid-wave
            // AFTER `seqs[0]` committed and BEFORE `seqs[2]` runs.
            {
                let last_layer = inner
                    .dflash2
                    .as_ref()
                    .unwrap()
                    .config
                    .num_hidden_layers
                    .saturating_sub(1);
                let lane = inner.scheduled_dspark.seq_lanes.get_mut(&seqs[1]).unwrap();
                let Inkling2DraftContext::Dflash2(dctx) = &mut lane.ctx else {
                    panic!("expected DFlash2 lane");
                };
                DFlash2Model::corrupt_window_buffer_for_test(&mut dctx.cache, last_layer);
            }

            let commit_results = inner
                .commit_scheduled_dspark(&[
                    ScheduledVerifyCommit {
                        seq_id: seqs[0],
                        keep: 3,
                    },
                    ScheduledVerifyCommit {
                        seq_id: seqs[1],
                        keep: 3,
                    },
                    ScheduledVerifyCommit {
                        seq_id: seqs[2],
                        keep: 4,
                    },
                ])
                .expect("commit wave returns per-lane results");
            assert!(
                commit_results[0].is_ok(),
                "lane 0 must commit cleanly: {:?}",
                commit_results[0]
            );
            assert!(
                commit_results[1].is_err(),
                "corrupted middle lane must return per-lane Err"
            );
            assert!(
                commit_results[2].is_ok(),
                "lane 2 must recover and commit cleanly: {:?}",
                commit_results[2]
            );

            assert!(
                !inner.scheduled_dspark.seq_lanes.contains_key(&seqs[1]),
                "failing tap-append lane must be discarded from seq_lanes"
            );
            assert!(
                !inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .draft_windows
                    .contains_key(&seqs[1]),
                "failing tap-append lane must have its gapped draft window invalidated"
            );
            assert_eq!(
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seqs[0])
                    .unwrap()
                    .ctx
                    .committed_len(),
                11
            );
            assert_eq!(
                inner
                    .scheduled_dspark
                    .seq_lanes
                    .get(&seqs[2])
                    .unwrap()
                    .ctx
                    .committed_len(),
                12
            );

            // Both healthy peers continue batched proposal cleanly on the very next cycle!
            let mut rng0 = rand::rng();
            let mut rng2 = rand::rng();
            let next_props = inner.propose_scheduled_dspark_batch(&mut [
                ScheduledProposalRequest {
                    seq_id: seqs[0],
                    anchor: 42,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng0,
                    confidence: false,
                },
                ScheduledProposalRequest {
                    seq_id: seqs[2],
                    anchor: 67,
                    max_drafts: 7,
                    params: &greedy_params,
                    rng: &mut rng2,
                    confidence: false,
                },
            ]);
            assert!(next_props[0].is_ok(), "lane 0 next propose must succeed");
            assert!(next_props[1].is_ok(), "lane 2 next propose must succeed");
        }
    }

    /// WS1: Preemption replay hitting a `StateClass::Checkpoint` at `depth >= write_behind_min_tokens()`
    /// (via `try_resume_preempted` -> `prepare_preemption_prefix`) upgrades it via `use_state`
    /// WITHOUT marking `prompt_heads` or enqueuing `WriteBehind(head = true)`. Also verifies zero
    /// leaked `store.in_use` pins across `finalize_paged_turn(reuse_cache = true/false)`,
    /// `ResetScope::PrefixMiss`, `ResetScope::Command`, `run_multimodal_turn`-style `reset_sequence`,
    /// and exclusive DFlash2 cold fallback.
    #[test]
    fn preemption_replay_at_write_behind_depth_does_not_mark_prompt_head_and_releases_pins() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::backend::{ChatBackend, PagedBackend, ResetScope};
        use mlx_core::engine::dspark_turn::PagedDsparkBackend;
        use mlx_core::models::inkling2::state_disk::WRITE_BEHIND_MIN_TOKENS_OVERRIDE;

        struct OverrideGuard;
        impl Drop for OverrideGuard {
            fn drop(&mut self) {
                WRITE_BEHIND_MIN_TOKENS_OVERRIDE.with(|c| c.set(None));
            }
        }
        WRITE_BEHIND_MIN_TOKENS_OVERRIDE.with(|c| c.set(Some(32)));
        let _ov = OverrideGuard;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-ws1-preempt-pins-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        // Part 1: Full `HybridSchedulerState` preemption replay via `try_resume_preempted` ->
        // `prepare_preemption_prefix`.
        {
            let tok = build_synthetic_inkling2_tokenizer();
            let msg_user_id = tok
                .inner()
                .token_to_id(mlx_core::tools::inkling::MESSAGE_USER)
                .expect("MESSAGE_USER id");
            let mut inner =
                build_synthetic_dflash2_inner_with_window(512, Some(msg_user_id), 96, 4);
            let geom =
                mlx_core::models::inkling2::state_disk::Inkling2StateGeometry::from_coordinator_with_draft(
                    &inner.config,
                    &inner.paged.as_ref().unwrap().coordinator,
                    inner.dflash2.as_ref().map(|d| &d.config),
                )
                .unwrap();
            let pid = mlx_core::models::inkling2::state_disk::compute_path_identity(
                &temp_root,
                &inner.config,
                &inner.paged.as_ref().unwrap().coordinator,
                &geom,
                Some(1024),
                Some(b"ws1-preempt-pins-v1"),
            );
            assert!(inner.attach_state_disk(&disk_opts, move || pid).is_some());

            let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
            let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();
            let cfg = scheduled_greedy_dflash2_config("owner-ws1-preempt", 32, "salt-ws1-preempt");
            let (reply, mut done_rx) = tokio::sync::oneshot::channel();
            tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::SessionStart {
                messages: user_msg("a"),
                config: cfg,
                reply,
                cancelled: Arc::new(AtomicBool::new(false)),
            })))
            .expect("send SessionStart");

            let mut crossed_seq: Option<u32> = None;
            for _ in 0..64 {
                let _ = sched.drive(&mut rx);
                if let Ok(res) = done_rx.try_recv() {
                    panic!("turn finished before boundary-32 preemption: {res:?}");
                }
                let rt = sched.inner.paged.as_ref().expect("paged");
                if let Some((&seq_id, _)) = rt.block_boundary_conv.iter().find(|(sid, hist)| {
                    hist.current.0 == 32
                        && rt.coordinator.request_token_count_all(**sid).unwrap_or(0) > 32
                }) {
                    crossed_seq = Some(seq_id);
                    break;
                }
            }
            let seq_id = crossed_seq.expect("turn must cross boundary 32 during decode");
            assert!(
                sched.preempt_running(seq_id),
                "preempt_running must preempt running turn at boundary 32"
            );

            let (cp_id, cp_mark) = {
                let rt = sched.inner.paged.as_ref().expect("paged");
                let entry = rt
                    .state_store
                    .store
                    .entries()
                    .find(|e| e.depth() == 32)
                    .expect("preemption checkpoint at 32");
                assert!(
                    entry.checkpoint(),
                    "short-reply preemption capture must start as StateClass::Checkpoint"
                );
                assert!(!rt.state_store.is_prompt_head(entry.id()));
                assert_eq!(
                    rt.state_store
                        .disk
                        .as_ref()
                        .unwrap()
                        .write_behind
                        .snapshot()
                        .waiting,
                    0
                );
                (entry.id(), entry.mark())
            };

            // Resume via `try_resume_preempted` -> `prepare_preemption_prefix`:
            // depth == 32 >= write_behind_min_tokens() == 32, yet preemption replay must upgrade
            // via `use_state` WITHOUT marking `prompt_heads` or enqueuing `WriteBehind(head=true)`!
            sched.resume_preempted();
            {
                let turn = sched.turn_mut(seq_id).expect("replaying turn");
                assert_eq!(turn.payload.prefix.effective_cached_prefix_len, 32);
            }
            {
                let rt = sched.inner.paged.as_ref().expect("paged");
                let entry = rt.state_store.store.get(cp_id).expect("cp_id");
                assert!(
                    !entry.checkpoint(),
                    "preemption replay must upgrade Checkpoint via use_state"
                );
                assert!(
                    rt.state_store.store.in_use(cp_mark),
                    "preemption replay must hold active use_state pin while turn runs"
                );
                assert!(
                    !rt.state_store.is_prompt_head(cp_id),
                    "preemption replay must NOT mark prompt_heads"
                );
                assert_eq!(
                    rt.state_store
                        .disk
                        .as_ref()
                        .unwrap()
                        .write_behind
                        .snapshot()
                        .waiting,
                    0,
                    "preemption replay must NOT enqueue WriteBehind(head = true)"
                );
            }

            // Finish resumed turn and confirm zero leaked `in_use` pins!
            let mut finished = false;
            for _ in 0..256 {
                let _ = sched.drive(&mut rx);
                if let Ok(res) = done_rx.try_recv() {
                    res.expect("resumed turn succeeds");
                    finished = true;
                    break;
                }
            }
            assert!(finished, "resumed turn must finish");
            {
                let rt = sched.inner.paged.as_ref().expect("paged");
                assert!(
                    !rt.state_store.store.in_use(cp_mark),
                    "completing resumed turn must release its use_state pin"
                );
            }
            let _ = sched
                .inner
                .close_state_disk(Instant::now() + Duration::from_secs(5));
        }

        // Part 2: Exhaustive pin-release audit across every exit path on `Inkling2Inner`.
        {
            let mut inner = build_synthetic_dflash2_inner_with_window(512, None, 96, 4);
            let make_conv = |cfg: &mlx_core::models::inkling2::config::Inkling2Config| {
                mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                    cfg.num_layer_visits(),
                    cfg.sconv_kernel_size,
                    cfg.num_key_value_heads * cfg.head_dim,
                    cfg.hidden_size,
                    mlx_core::array::DType::BFloat16,
                )
                .unwrap()
            };
            let conv = make_conv(&inner.config);
            let salt_a = 0xAA01u64;
            let salt_b = 0xAA02u64;
            let toks_a: Vec<u32> = (0u32..48u32).map(|i| 10 + (i % 50)).collect();
            let toks_b: Vec<u32> = (0u32..48u32).map(|i| 30 + (i % 50)).collect();

            // Seed two anchors without draft windows (`draft_window == None`, so exclusive
            // DFlash2 with `sliding_window = 96 > suffix = 16` takes cold fallback!).
            let (mark_a, mark_b) = {
                let rt = inner.paged.as_mut().unwrap();
                rt.coordinator.reset_scheduled_request(100).unwrap();
                rt.coordinator.record_tokens_all(100, &toks_a).unwrap();
                let id_a = rt
                    .state_store
                    .capture_boundary(
                        &mut rt.coordinator,
                        &conv,
                        100,
                        &toks_a,
                        32,
                        salt_a,
                        StateClass::Ordinary,
                        None,
                    )
                    .unwrap()
                    .unwrap();
                let mark_a = rt.state_store.store.get(id_a).unwrap().mark();
                rt.release_sequence(100);

                rt.coordinator.reset_scheduled_request(101).unwrap();
                rt.coordinator.record_tokens_all(101, &toks_b).unwrap();
                let id_b = rt
                    .state_store
                    .capture_boundary(
                        &mut rt.coordinator,
                        &conv,
                        101,
                        &toks_b,
                        32,
                        salt_b,
                        StateClass::Ordinary,
                        None,
                    )
                    .unwrap()
                    .unwrap();
                let mark_b = rt.state_store.store.get(id_b).unwrap().mark();
                rt.release_sequence(101);
                (mark_a, mark_b)
            };

            // (a) `finalize_paged_turn(reuse_cache = true)` releases pin.
            let p1 = inner
                .prepare_prefix_sync(10, &toks_a, true, salt_a)
                .expect("hit a for finalize true");
            assert_eq!(p1.effective_cached_prefix_len, 32);
            assert!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .store
                    .in_use(mark_a)
            );
            inner.finalize_paged_turn(true, salt_a);
            assert!(
                !inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .store
                    .in_use(mark_a),
                "finalize_paged_turn(true) must release use_state pin"
            );

            // (b) `finalize_paged_turn(reuse_cache = false)` releases pin.
            let p2 = inner
                .prepare_prefix_sync(11, &toks_a, true, salt_a)
                .expect("hit a for finalize false");
            assert_eq!(p2.effective_cached_prefix_len, 32);
            assert!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .store
                    .in_use(mark_a)
            );
            inner.finalize_paged_turn(false, salt_a);
            assert!(
                !inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .store
                    .in_use(mark_a),
                "finalize_paged_turn(false) must release use_state pin"
            );

            // (c) `ResetScope::PrefixMiss` releases ONLY `active_seq`, leaving other seqs' pins intact.
            let p3 = inner
                .prepare_prefix_sync(12, &toks_a, true, salt_a)
                .expect("hit a on seq 12");
            assert_eq!(p3.effective_cached_prefix_len, 32);
            let p4 = inner
                .prepare_prefix_sync(13, &toks_b, true, salt_b)
                .expect("hit b on seq 13");
            assert_eq!(p4.effective_cached_prefix_len, 32);
            inner.paged.as_mut().unwrap().active_seq = 12;
            inner
                .reset_caches(ResetScope::PrefixMiss)
                .expect("reset PrefixMiss");
            {
                let rt = inner.paged.as_ref().unwrap();
                assert!(
                    !rt.state_store.store.in_use(mark_a),
                    "ResetScope::PrefixMiss must release active_seq pin"
                );
                assert!(
                    rt.state_store.store.in_use(mark_b),
                    "ResetScope::PrefixMiss must NOT release peer seq 13's pin"
                );
            }

            // (d) `run_multimodal_turn`-style `reset_sequence(13)` releases seq 13's pin.
            {
                let cfg = inner.config.clone();
                inner
                    .paged
                    .as_mut()
                    .unwrap()
                    .reset_sequence(13, &cfg)
                    .expect("reset_sequence 13");
                assert!(
                    !inner
                        .paged
                        .as_ref()
                        .unwrap()
                        .state_store
                        .store
                        .in_use(mark_b),
                    "reset_sequence must release use_state pin"
                );
            }

            // (e) Exclusive DFlash2 cold fallback (`prime_dspark_prefix_state` on anchor
            //     missing `draft_window` with `suffix_len = 16 < sliding_window = 96`) releases pin.
            inner.paged.as_mut().unwrap().active_seq = 14;
            let cold = inner
                .prime_dspark_prefix_state(&toks_a, true, salt_a)
                .expect("exclusive DFlash2 cold fallback");
            assert_eq!(
                cold.effective_cached_prefix_len, 0,
                "missing draft window with short suffix must fall back to cold"
            );
            assert!(
                !inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .store
                    .in_use(mark_a),
                "exclusive DFlash2 cold fallback must release use_state pin via reset_sequence"
            );

            // (f) `ResetScope::Command` (`clear_ram_and_checkpoints`) releases all active pins.
            let p5 = inner
                .prepare_prefix_sync(15, &toks_a, true, salt_a)
                .expect("hit a on seq 15");
            assert_eq!(p5.effective_cached_prefix_len, 32);
            assert!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .store
                    .in_use(mark_a)
            );
            inner
                .reset_caches(ResetScope::Command)
                .expect("reset Command");
            assert!(
                !inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .store
                    .in_use(mark_a),
                "ResetScope::Command (clear_ram_and_checkpoints) must release all use_state pins"
            );
        }

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// WS2: `set_seq_prefix_breakpoints` floors raw offsets to `block_size=32`, drops `0` and
    /// `> junction`, survives cold `prepare_prefix_sync_with_mode`, and clears cleanly on
    /// `finalize_paged_turn(true/false)`, `scheduled_turn_closed`, multimodal `reset_sequence`,
    /// and `ResetScope::Command`.
    #[test]
    fn set_seq_prefix_breakpoints_normalizes_survives_cold_prepare_and_clears_on_exit() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::{ChatBackend, PagedBackend, ResetScope};
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 2);
        let seq = 7u32;
        let prompt_128: Vec<u32> = (0u32..128u32).map(|i| 10 + (i % 60)).collect();
        let salt = 0x5E70u64;

        // Normalization: for prompt_tokens=128, bs=32 -> junction = (127 / 32) * 32 = 96.
        // 0 and 31 floor to 0 (dropped); 32->32, 65->64, 95->64, 96->96, 127->96;
        // 128->128 (> junction) and 200->192 (> junction) are dropped.
        inner.set_seq_prefix_breakpoints(seq, 128, &[0, 31, 32, 65, 95, 96, 127, 128, 200]);
        {
            let rt = inner.paged.as_ref().expect("paged");
            let installed: Vec<u32> = rt
                .seq_extra_capture_boundaries
                .get(&seq)
                .expect("normalized set installed")
                .iter()
                .copied()
                .collect();
            assert_eq!(installed, vec![32, 64, 96]);
        }
        assert_eq!(
            inner.extra_prefill_breaks_for(seq, 128, 0),
            vec![32, 64, 96]
        );
        assert_eq!(inner.extra_prefill_breaks_for(seq, 128, 64), vec![96]);

        // Survives cold `prepare_prefix_sync_with_mode` (which calls `rt.reset_sequence`).
        let prefix = inner
            .prepare_prefix_sync_with_mode(seq, &prompt_128, true, salt, false)
            .expect("cold prepare_prefix_sync_with_mode");
        assert_eq!(prefix.effective_cached_prefix_len, 0);
        {
            let rt = inner.paged.as_ref().expect("paged");
            let survived: Vec<u32> = rt
                .seq_extra_capture_boundaries
                .get(&seq)
                .expect("breakpoints must survive cold prepare_prefix_sync_with_mode")
                .iter()
                .copied()
                .collect();
            assert_eq!(survived, vec![32, 64, 96]);
        }

        // Clears on `finalize_paged_turn(reuse_cache = true)`.
        inner.paged.as_mut().unwrap().active_seq = seq;
        inner.finalize_paged_turn(true, salt);
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .contains_key(&seq),
            "finalize_paged_turn(true) must clear seq_extra_capture_boundaries"
        );

        // Clears on `finalize_paged_turn(reuse_cache = false)`.
        inner.set_pending_prefix_breakpoints(128, &[65]);
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .contains_key(&seq)
        );
        inner.finalize_paged_turn(false, salt);
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .contains_key(&seq),
            "finalize_paged_turn(false) must clear seq_extra_capture_boundaries"
        );

        // Clears on `scheduled_turn_closed`.
        inner.set_seq_prefix_breakpoints(seq, 128, &[65]);
        inner.scheduled_turn_closed(seq);
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .contains_key(&seq),
            "scheduled_turn_closed must clear seq_extra_capture_boundaries"
        );

        // Clears on multimodal-style direct `rt.reset_sequence(seq, &cfg)`.
        inner.set_seq_prefix_breakpoints(seq, 128, &[65]);
        let cfg = inner.config.clone();
        inner
            .paged
            .as_mut()
            .unwrap()
            .reset_sequence(seq, &cfg)
            .expect("multimodal reset_sequence");
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .contains_key(&seq),
            "direct reset_sequence (multimodal path) must clear seq_extra_capture_boundaries"
        );

        // Clears all sequences on `ResetScope::Command`.
        inner.set_seq_prefix_breakpoints(seq, 128, &[65]);
        inner.set_seq_prefix_breakpoints(seq + 1, 128, &[65]);
        inner
            .reset_caches(ResetScope::Command)
            .expect("reset Command");
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .is_empty(),
            "ResetScope::Command must clear all seq_extra_capture_boundaries"
        );
    }

    /// WS2: `install_state_hit_sync` eagerly materializes `DraftContextWindow` when an installed
    /// extra capture boundary lies `< sliding_window` tokens past `depth`, even when the prompt
    /// junction and rolling checkpoints are `>= sliding_window` away.
    #[test]
    fn install_state_hit_sync_eagerly_materializes_draft_window_for_nearby_extra_breakpoint() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefillPass};
        use mlx_core::stream::Stream;

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 2);
        let gen_stream = Stream::generation();
        let salt = 0xD7A0u64;
        let prompt_160: Vec<u32> = (0u32..160u32).map(|i| 10 + (i % 60)).collect();

        // Seed a `StateClass::Ordinary` anchor at depth 32 carrying a complete `PackedDraftWindow`
        // (`slots = 64`, `begin = 0`, `end = 32`, `is_complete_for(32) == true`).
        let seed_33 = &prompt_160[..33];
        inner
            .prepare_prefix_sync(1, seed_33, true, salt)
            .expect("prepare seed");
        let pass = inner
            .run_paged_prefill_pass(1, seed_33, 0, 33, salt, true, gen_stream, None)
            .expect("prefill seed [0..33)");
        assert!(matches!(pass, ScheduledPrefillPass::Done(Some(_))));
        inner.scheduled_turn_closed(1);
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .entries()
                .any(|e| {
                    e.depth() == 32
                        && e.ram()
                            .and_then(|r| r.draft_window.as_ref())
                            .is_some_and(|w| w.is_complete_for(32))
                }),
            "seed turn must publish depth-32 anchor with complete PackedDraftWindow"
        );

        // 1. Without extra breakpoints: junction = 128 (`128 - 32 = 96 >= sliding_window = 64`),
        //    so `install_state_hit_sync` skips eager DraftContextWindow materialization.
        let hit_no_extra = inner
            .prepare_prefix_sync(10, &prompt_160, true, salt)
            .expect("restore without extra breakpoint");
        assert_eq!(hit_no_extra.effective_cached_prefix_len, 32);
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .contains_key(&10),
            "without nearby extra breakpoint, DraftContextWindow must not be eagerly materialized"
        );
        inner.scheduled_turn_closed(10);

        // 2. With extra breakpoint at `64` (`64 - 32 = 32 < sliding_window = 64`):
        //    `install_state_hit_sync` MUST eagerly materialize `rt.draft_windows[11]` at end=32!
        inner.set_seq_prefix_breakpoints(11, 160, &[64]);
        let hit_with_extra = inner
            .prepare_prefix_sync(11, &prompt_160, true, salt)
            .expect("restore with nearby extra breakpoint");
        assert_eq!(hit_with_extra.effective_cached_prefix_len, 32);
        {
            let rt = inner.paged.as_ref().unwrap();
            let win = rt
                .draft_windows
                .get(&11)
                .expect("nearby extra breakpoint (< sliding_window past depth) must eagerly materialize DraftContextWindow");
            assert_eq!(win.end(), 32);
        }
        inner.scheduled_turn_closed(11);
    }

    /// WS2: `land_parked_restore_impl` preserves `extra_prefill_breaks_for` across both a landed
    /// SSD restore and a cold fallback, keeping installed `seq_extra_capture_boundaries` intact.
    #[test]
    fn land_parked_restore_impl_preserves_extra_prefill_breaks_for() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefillPass, ScheduledPrefixAdmission,
        };
        use mlx_core::models::inkling2::state_disk::{
            Inkling2Restore, Inkling2RestorePhase, WRITE_BEHIND_MIN_TOKENS_OVERRIDE,
            poll_restore_ticket,
        };
        use mlx_core::stream::Stream;
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

        struct OverrideGuard;
        impl Drop for OverrideGuard {
            fn drop(&mut self) {
                WRITE_BEHIND_MIN_TOKENS_OVERRIDE.with(|c| c.set(None));
            }
        }
        WRITE_BEHIND_MIN_TOKENS_OVERRIDE.with(|c| c.set(Some(32)));
        let _ov = OverrideGuard;

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-ws2-land-breaks-{}", uuid::Uuid::new_v4()));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 2);
        let geom = mlx_core::models::inkling2::state_disk::Inkling2StateGeometry::from_coordinator_with_draft(
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
            inner.dflash2.as_ref().map(|d| &d.config),
        )
        .unwrap();
        let pid = mlx_core::models::inkling2::state_disk::compute_path_identity(
            &temp_root,
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
            &geom,
            Some(1024),
            Some(b"ws2-land-breaks-v1"),
        );
        assert!(inner.attach_state_disk(&disk_opts, move || pid).is_some());

        let gen_stream = Stream::generation();
        let salt = 0x1A4D_u64;
        let prompt_160: Vec<u32> = (0u32..160u32).map(|i| 15 + (i % 60)).collect();
        let seed_33 = &prompt_160[..33];

        // 1. Seed a depth-32 anchor with a complete PackedDraftWindow and spill both Global KV
        //    and StateDisk anchor to SSD, then drop RAM + hot KV so contended prepare parks on SSD.
        inner
            .prepare_prefix_sync(1, seed_33, true, salt)
            .expect("prepare seed");
        let pass = inner
            .run_paged_prefill_pass(1, seed_33, 0, 33, salt, true, gen_stream, None)
            .expect("prefill seed");
        assert!(matches!(pass, ScheduledPrefillPass::Done(Some(_))));
        inner.scheduled_turn_closed(1);
        inner.release_scheduled_cache(1).expect("release seed");

        {
            let rt = inner.paged.as_mut().expect("paged");
            let id = rt
                .state_store
                .store
                .entries()
                .find(|e| e.depth() == 32)
                .expect("depth-32 anchor")
                .id();
            let _ = rt.state_store.reclaim_entry(&rt.coordinator, id);
            let deadline = Instant::now() + Duration::from_secs(15);
            while Instant::now() < deadline {
                rt.state_store.tick(
                    &rt.coordinator,
                    super::Tick::Wait {
                        deadline: Instant::now() + Duration::from_millis(25),
                    },
                );
                let landed = rt.state_store.store.get(id).is_some_and(|e| {
                    e.ram().is_none() && e.disk().is_some_and(|d| d.landed && !d.chain_owed)
                });
                if landed {
                    break;
                }
            }
            assert!(
                rt.state_store.store.get(id).is_some_and(|e| {
                    e.ram().is_none() && e.disk().is_some_and(|d| d.landed && !d.chain_owed)
                }),
                "depth-32 anchor must land on SSD with chain written"
            );
            let _ = rt.coordinator.evict_all_hot_blocks_without_suppress();
            rt.conv_states.clear();
        }

        // 2. Contended prepare parks with `Inkling2Restore`, then landing preserves extra breaks
        //    `[64, 96, 128]` AND eagerly materializes `DraftContextWindow` for `64 - 32 < 64`!
        let seq_land = 20u32;
        inner.set_seq_prefix_breakpoints(seq_land, 160, &[64, 96]);
        let admission = inner
            .prepare_contended_prefix_impl(seq_land, &prompt_160, true, salt)
            .expect("prepare contended");
        let ScheduledPrefixAdmission::Waiting { mut restore, .. } = admission else {
            panic!("evicted cold SSD anchor must park in WaitingForSsd");
        };
        let mut budget = RestoreUploadBudget::chunks(usize::MAX);
        let restore_deadline = Instant::now() + Duration::from_secs(15);
        while !restore.lands() && Instant::now() < restore_deadline {
            let rt = inner.paged.as_ref().expect("paged");
            poll_restore_ticket(rt.coordinator.full_adapter(), &mut restore, &mut budget);
            if !restore.lands() {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        assert!(
            matches!(restore.phase, Inkling2RestorePhase::Landed(_)),
            "SSD restore ticket must land before deadline"
        );
        let landed = inner
            .land_parked_restore_impl(seq_land, &mut restore, &prompt_160, false)
            .expect("land_parked_restore_impl")
            .expect("landed Some");
        assert_eq!(landed.prefix.effective_cached_prefix_len, 32);
        assert_eq!(
            landed.extra_prefill_breaks,
            vec![64, 96, 128],
            "landed SSD restore must preserve extra_prefill_breaks_for"
        );
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .draft_windows
                .contains_key(&seq_land),
            "landed SSD restore must also eagerly materialize DraftContextWindow for nearby extra break"
        );
        inner.scheduled_turn_closed(seq_land);

        // 3. Explicit `Inkling2RestorePhase::Cold` fallback must ALSO keep installed extra breaks
        //    and return them in `ScheduledRestoreResult::extra_prefill_breaks`!
        let seq_cold = 21u32;
        inner.set_seq_prefix_breakpoints(seq_cold, 160, &[64, 96]);
        let mut cold_restore = Inkling2Restore {
            phase: Inkling2RestorePhase::Cold,
            cache_salt: salt,
            is_preemption_replay: false,
            retried: false,
            parked_at: Instant::now(),
            read_wait: None,
            read_wait_since: None,
        };
        let landed_cold = inner
            .land_parked_restore_impl(seq_cold, &mut cold_restore, &prompt_160, false)
            .expect("cold land_parked_restore_impl")
            .expect("cold landed Some");
        assert_eq!(landed_cold.prefix.effective_cached_prefix_len, 0);
        assert_eq!(
            landed_cold.extra_prefill_breaks,
            vec![64, 96, 128],
            "cold fallback in land_parked_restore_impl must preserve seq_extra_capture_boundaries"
        );
        inner.scheduled_turn_closed(seq_cold);

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// WS3: `Inkling2Inner::register_shared_prefill_break` accepts future aligned breaks AND
    /// exact unpublished active-run sub-slice ends (`pending_subs` + `run.end`), promoting them
    /// to durable `StateClass::Ordinary + is_head = true`, while rejecting mid-slice
    /// (`run.start < b < run.end`), zero/unaligned, already-published, image-lineage, opt-out,
    /// and `> cap` boundaries.
    #[test]
    fn inkling2_register_shared_prefill_break_handles_future_unpublished_subslice_mid_slice_and_guards()
     {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefillPass};
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2PagedConfig, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::state_disk::CHECKPOINT_INTERVAL_OVERRIDE;
        use mlx_core::stream::Stream;

        struct Guards;
        impl Drop for Guards {
            fn drop(&mut self) {
                CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.set(None));
                super::PREFIX_COALESCE_MIN_TOKENS_OVERRIDE.with(|c| c.set(None));
            }
        }
        CHECKPOINT_INTERVAL_OVERRIDE.with(|c| c.set(Some(64)));
        let _guards = Guards;

        // Build a 6-visit synthetic Inkling2Inner (layers [0..6) alternating local/global)
        // so `budget_ms = Some(0.0)` pauses mid-sub-slice at visit 4 of 6!
        let mut inner = build_synthetic_dflash2_inner_with_window(512, None, 64, 4);
        let mut extra = build_synthetic_dflash2_inner_with_window(512, None, 64, 4);
        let extra_global = extra.layers.pop().expect("layer 3");
        let extra_local = extra.layers.pop().expect("layer 2");
        inner.layers.push(extra_local);
        inner.layers.push(extra_global);
        inner.config.num_hidden_layers = 6;
        inner.config.num_physical_layers = Some(6);
        inner.config.sliding_window_pattern = vec![true, false, true, false, true, false];
        inner.config.local_layer_ids = vec![0, 2, 4];
        inner.dflash2 = None;
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 512,
                max_chunk: 256,
                max_concurrent_sequences: 4,
                gpu_memory_mb: None,
            })
            .expect("re-enable paged for 6-visit model");

        // 1. `prefix_coalesce_min_tokens` default = Some(2048) and honors test override.
        assert_eq!(
            inner.prefix_coalesce_min_tokens(),
            Some(super::INKLING2_PREFIX_COALESCE_MIN_TOKENS)
        );
        super::PREFIX_COALESCE_MIN_TOKENS_OVERRIDE.with(|c| c.set(Some(128)));
        assert_eq!(inner.prefix_coalesce_min_tokens(), Some(128));
        super::PREFIX_COALESCE_MIN_TOKENS_OVERRIDE.with(|c| c.set(None));

        let seq = 1u32;
        let salt = 0xC0A1_u64;
        let gen_stream = Stream::generation();
        // 192-token prompt with checkpoint interval 64 -> internal sub-slices [0..64), [64..128),
        // [128..160) (prompt junction = 160), [160..192).
        let prompt: Vec<u32> = (0u32..192u32).map(|i| 10 + (i % 60)).collect();
        inner
            .prepare_prefix_sync(seq, &prompt, true, salt)
            .expect("prepare seq 1");
        assert!(inner.can_lead_prefix_coalesce(seq));

        // 2. Drive resumable prefill passes with `budget_ms = Some(0.0)` until sub-slice 0
        //    `[0..64)` is buffered in `pending_subs` and sub-slice 1 `[64..128)` is paused
        //    mid-visits!
        let mut paused_on_sub1 = false;
        for _ in 0..16 {
            let pass = inner
                .run_paged_prefill_pass(
                    seq,
                    &prompt,
                    0,
                    prompt.len(),
                    salt,
                    true,
                    gen_stream,
                    Some(0.0),
                )
                .expect("paused prefill pass");
            assert!(matches!(pass, ScheduledPrefillPass::Paused));
            if let Some(run) = inner.prefill_runs.get(&seq) {
                let ends: Vec<u32> = run.unpublished_sub_ends().collect();
                if run.in_flight_end() == 128 && ends.contains(&64) && ends.contains(&128) {
                    paused_on_sub1 = true;
                    break;
                }
            }
        }
        assert!(
            paused_on_sub1,
            "must pause on sub-slice 1 [64..128) with pending_subs=[64] and run.end=128"
        );

        // 3. Validate acceptance and rejection while paused on `[64..128)` with `pending_subs=[64]`:
        // - Zero and unaligned rejected:
        assert!(!inner.register_shared_prefill_break(seq, 0));
        assert!(!inner.register_shared_prefill_break(seq, 144));
        assert!(!inner.register_shared_prefill_break(seq, 161));
        // - Mid-finished-sub-slice (0 < 32 < 64) and mid-current-sub-slice (64 < 96 < 128) rejected:
        assert!(
            !inner.register_shared_prefill_break(seq, 32),
            "mid-finished-sub-slice boundary 32 must be rejected"
        );
        assert!(
            !inner.register_shared_prefill_break(seq, 96),
            "mid-current-sub-slice boundary 96 must be rejected"
        );
        // - Exact unpublished `pending_subs` end (64), exact unpublished `run.end` (128), and
        //   future aligned boundary (160 > 128) MUST ALL be accepted!
        assert!(
            inner.register_shared_prefill_break(seq, 64),
            "exact unpublished pending_subs end 64 must be accepted"
        );
        assert!(
            inner.register_shared_prefill_break(seq, 128),
            "exact unpublished run.end 128 must be accepted"
        );
        assert!(
            inner.register_shared_prefill_break(seq, 160),
            "future aligned boundary 160 must be accepted"
        );

        // 4. Finish the paused unit (`budget_ms = None`) and verify ALL THREE boundaries
        //    (64, 128, 160) published as durable `StateClass::Ordinary` with `is_prompt_head == true`!
        let done = inner
            .run_paged_prefill_pass(seq, &prompt, 0, prompt.len(), salt, true, gen_stream, None)
            .expect("finish paused prefill");
        assert!(matches!(done, ScheduledPrefillPass::Done(Some(_))));
        {
            let rt = inner.paged.as_ref().expect("paged");
            for expected_depth in [64u32, 128, 160] {
                let entry = rt
                    .state_store
                    .store
                    .entries()
                    .find(|e| e.depth() == expected_depth as usize)
                    .unwrap_or_else(|| {
                        panic!("expected StateStore entry at depth {expected_depth}")
                    });
                assert!(
                    !entry.checkpoint(),
                    "promoted boundary {expected_depth} must publish as StateClass::Ordinary"
                );
                assert!(
                    rt.state_store.is_prompt_head(entry.id()),
                    "promoted boundary {expected_depth} must be marked in prompt_heads"
                );
            }
        }

        // 5. After unit commit (`committed == 192`, no active run): past/committed boundaries
        //    rejected while future aligned boundaries accepted; cap of 8 enforced with
        //    already-present boundaries still allowed at cap.
        assert!(!inner.register_shared_prefill_break(seq, 128));
        assert!(!inner.register_shared_prefill_break(seq, 192));
        // Currently 3 boundaries installed (`64, 128, 160`); add 5 more future boundaries to reach 8.
        for b in [224u32, 256, 288, 320, 352] {
            assert!(
                inner.register_shared_prefill_break(seq, b),
                "boundary {b} up to cap 8 must be accepted"
            );
        }
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .get(&seq)
                .unwrap()
                .len(),
            super::MAX_EXTRA_CAPTURE_BOUNDARIES_PER_SEQ
        );
        assert!(
            inner.register_shared_prefill_break(seq, 352),
            "already-present future boundary must still be allowed at cap"
        );
        assert!(
            !inner.register_shared_prefill_break(seq, 384),
            "9th distinct boundary exceeding MAX_EXTRA_CAPTURE_BOUNDARIES_PER_SEQ must be rejected"
        );

        // 6. Opt-out (`reuse_cache = false`) and image-lineage guards.
        let seq_optout = 2u32;
        inner
            .prepare_prefix_sync(seq_optout, &prompt[..64], false, salt)
            .expect("prepare optout");
        assert!(!inner.can_lead_prefix_coalesce(seq_optout));
        assert!(!inner.register_shared_prefill_break(seq_optout, 96));

        let seq_img = 3u32;
        inner
            .prepare_prefix_sync(seq_img, &prompt[..64], true, salt)
            .expect("prepare img");
        assert!(inner.can_lead_prefix_coalesce(seq_img));
        inner
            .paged
            .as_mut()
            .unwrap()
            .seq_image_lineage
            .insert(seq_img, (0x1234, vec![(10, 0xABCD)]));
        assert!(!inner.can_lead_prefix_coalesce(seq_img));
        assert!(!inner.register_shared_prefill_break(seq_img, 96));
        assert_eq!(
            rt_check_len(&inner, seq_img),
            0,
            "image-lineage seq must stay clean"
        );
    }

    fn rt_check_len(inner: &mlx_core::models::inkling2::model::Inkling2Inner, seq: u32) -> usize {
        inner
            .paged
            .as_ref()
            .and_then(|rt| rt.seq_extra_capture_boundaries.get(&seq))
            .map_or(0, |b| b.union_len())
    }

    /// C4: `Inkling2Inner::unregister_shared_prefill_break` removes only dynamic `shared`
    /// boundaries, preserves `structural` breakpoints (without double-charging the 8-cap),
    /// frees cap slots for subsequent live followers, cleans up empty entries, and suppresses
    /// `Ordinary + is_prompt_head` capture at orphaned offsets during prefill.
    #[test]
    fn inkling2_unregister_shared_prefill_break_frees_cap_suppresses_capture_and_preserves_structural()
     {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, ScheduledPrefillPass};
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2PagedConfig, default_inkling2_kv_format,
        };
        use mlx_core::stream::Stream;

        let mut inner = build_synthetic_dflash2_inner_with_window(512, None, 64, 2);
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 512,
                max_chunk: 256,
                max_concurrent_sequences: 2,
                gpu_memory_mb: None,
            })
            .expect("enable_paged");

        let seq = 1u32;
        let salt = 0xC401_u64;
        let prompt: Vec<u32> = (0u32..192u32).map(|i| 10 + (i % 60)).collect();

        // Install structural breakpoint [65] -> floors to 64.
        inner.set_seq_prefix_breakpoints(seq, 416, &[65]);
        inner
            .prepare_prefix_sync(seq, &prompt, true, salt)
            .expect("prepare seq");

        // Registering `64` (already in `structural`) succeeds without consuming a second cap slot.
        assert!(inner.register_shared_prefill_break(seq, 64));
        assert_eq!(rt_check_len(&inner, seq), 1);

        // Fill remaining 7 cap slots with distinct dynamic boundaries -> union_len == 8.
        for b in [96u32, 128, 160, 192, 224, 256, 288] {
            assert!(
                inner.register_shared_prefill_break(seq, b),
                "dynamic boundary {b} up to union cap 8 must succeed"
            );
        }
        assert_eq!(
            rt_check_len(&inner, seq),
            super::MAX_EXTRA_CAPTURE_BOUNDARIES_PER_SEQ
        );
        assert!(
            !inner.register_shared_prefill_break(seq, 320),
            "9th distinct boundary must be rejected at union cap 8"
        );

        // Unregistering `64` (structural) leaves `structural` untouched and union_len == 8.
        inner.unregister_shared_prefill_break(seq, 64);
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .get(&seq)
                .is_some_and(|b| b.structural.contains(&64) && b.contains(&64)),
            "unregister_shared_prefill_break must never remove structural breakpoint 64"
        );
        assert_eq!(rt_check_len(&inner, seq), 8);
        assert!(!inner.register_shared_prefill_break(seq, 320));

        // Unregistering dynamic boundary `96` frees a cap slot so `320` now succeeds!
        inner.unregister_shared_prefill_break(seq, 96);
        assert_eq!(rt_check_len(&inner, seq), 7);
        assert!(
            inner.register_shared_prefill_break(seq, 320),
            "freed cap slot must accept live dynamic boundary 320"
        );
        assert_eq!(rt_check_len(&inner, seq), 8);

        // Unregister all dynamic boundaries on seq (leaving ONLY structural `64`), then prefill
        // the 192-token prompt: `64` MUST publish as Ordinary+prompt_head, while orphaned `96`
        // and `128` MUST NOT publish!
        for b in [128u32, 160, 192, 224, 256, 288, 320] {
            inner.unregister_shared_prefill_break(seq, b);
        }
        assert_eq!(rt_check_len(&inner, seq), 1);
        let gen_stream = Stream::generation();
        let done = inner
            .run_paged_prefill_pass(seq, &prompt, 0, prompt.len(), salt, true, gen_stream, None)
            .expect("prefill prompt");
        assert!(matches!(done, ScheduledPrefillPass::Done(Some(_))));
        {
            let rt = inner.paged.as_ref().expect("paged");
            let mut published: Vec<(usize, bool, bool)> = rt
                .state_store
                .store
                .entries()
                .map(|e| {
                    (
                        e.depth(),
                        e.checkpoint(),
                        rt.state_store.is_prompt_head(e.id()),
                    )
                })
                .collect();
            published.sort_unstable();
            assert_eq!(
                published,
                vec![(64, false, true), (160, false, false)],
                "preserved structural 64 must capture as Ordinary+head, junction 160 as Ordinary, \
                 and unregistered dynamic boundaries (96, 128) must NOT capture"
            );
        }

        // On a seq with ONLY dynamic boundaries, unregistering the last one removes the map entry.
        let seq2 = 2u32;
        inner
            .prepare_prefix_sync(seq2, &prompt, true, salt + 1)
            .expect("prepare seq2");
        assert!(inner.register_shared_prefill_break(seq2, 96));
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .contains_key(&seq2)
        );
        inner.unregister_shared_prefill_break(seq2, 96);
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .seq_extra_capture_boundaries
                .contains_key(&seq2),
            "unregistering final dynamic boundary must remove empty map entry"
        );
    }

    /// WS4 (Test 1): End-to-end multi-phase simulation
    /// (`Parent tip -> Recon Turn 1 + sibling -> 26 intermediate Recon turns exceeding ram_cap=4 ->
    /// SSD flush & RAM/GPU purge -> Verify #1, Verify #2, Synthesize, preamble-diverged query,
    /// and older Parent tip`) on persistent SSD exercising WS1 + WS2 together.
    ///
    /// Confirms:
    /// - WS2 structural static-prefix breakpoints (`preamble` and `CLAUDE.md + skills`) publish as
    ///   durable `StateClass::Ordinary` (`is_prompt_head == true`) carrying complete 4-bit
    ///   `PackedDraftWindow`s.
    /// - WS1 `note_state_hit` does NOT mark restored `Ordinary` Recon turn anchors as prompt heads,
    ///   and `trim_ram_to_cap_inner` Priority 2b drops RAM-only superseded Recon intermediates in
    ///   RAM rather than spilling 25+ dead blobs to SSD.
    /// - After purging RAM and hot GPU KV, Verify #1, Verify #2, Synthesize, a preamble-only
    ///   diverged prompt, and the older Parent tip ALL restore from persistent SSD with valid
    ///   `DraftContextWindow` (keeping DFlash2 speculation ON), zero leaked `in_use` pins, empty
    ///   `seq_extra_capture_boundaries`, and byte-exact `HostBudgetAccount`.
    #[test]
    fn ws4_multi_phase_recon_verify_synthesize_and_parent_tip_ssd_durability() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2PagedConfig, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::render_inkling2_prompt_with_breakpoints;
        use mlx_core::models::inkling2::state_disk::{
            Inkling2StateGeometry, compute_path_identity,
        };

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let make_msg = |role: &str, content: String| ChatMessage {
            role: role.to_string(),
            content,
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        };
        let clone_msgs = |msgs: &[ChatMessage]| -> Vec<ChatMessage> {
            msgs.iter()
                .map(|m| ChatMessage {
                    role: m.role.clone(),
                    content: m.content.clone(),
                    tool_calls: None,
                    tool_call_id: m.tool_call_id.clone(),
                    is_error: m.is_error,
                    reasoning_content: m.reasoning_content.clone(),
                    thinking_enabled: m.thinking_enabled,
                    images: None,
                    audio: None,
                })
                .collect()
        };
        let make_text = |prefix: &str, len: usize, seed: u8| -> String {
            let mut s = String::with_capacity(len);
            s.push_str(prefix);
            let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789 -_";
            let mut idx = usize::from(seed);
            while s.len() < len {
                s.push(alphabet[idx % alphabet.len()] as char);
                idx = idx.wrapping_mul(31).wrapping_add(7);
            }
            s.truncate(len);
            s
        };

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-ws4-multiphase-{}", uuid::Uuid::new_v4()));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).expect("create cache_dir");
        let _temp_guard = TempDirGuard(temp_root.clone());

        // `draft_sliding_window = 128` strictly exceeds Verify/Synthesize/Parent suffix lengths
        // (~60..100 tokens), forcing DFlash2 to restore `PackedDraftWindow` from SSD on every hit.
        let mut inner = build_synthetic_dflash2_inner_with_window(8192, None, 128, 4);
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 8192,
                max_chunk: 2048,
                max_concurrent_sequences: 4,
                gpu_memory_mb: Some(64),
            })
            .expect("enable paged with max_chunk=2048");

        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(256u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };
        let geom = Inkling2StateGeometry::from_coordinator_with_draft(
            &inner.config,
            &inner.paged.as_ref().expect("paged").coordinator,
            inner.dflash2.as_ref().map(|d| &d.config),
        )
        .expect("geom");
        let pid = compute_path_identity(
            &temp_root,
            &inner.config,
            &inner.paged.as_ref().expect("paged").coordinator,
            &geom,
            Some(1024),
            Some(b"ws4-multiphase-v1"),
        );
        assert!(
            inner.attach_state_disk(&disk_opts, move || pid).is_some(),
            "persistent StateDisk must attach"
        );

        let local_limit = Arc::new(CacheLimitCoordinator::new_for_test());
        {
            let rt = inner.paged.as_mut().expect("paged");
            rt.state_store
                .attach_host_budget_to(Arc::clone(&local_limit));
            rt.state_store.set_ram_cap(4);
        }

        let tok = inner.tokenizer.clone().expect("tokenizer");
        let salt = "salt-ws4-multiphase";
        let shared_sys = make_text("SYSTEM_PREAMBLE: ", 2120, 1);
        let shared_claude_md = make_text("CLAUDE_MD_RULES: ", 1100, 2);
        let shared_skills = make_text("SKILLS_CATALOG: ", 1120, 3);

        let make_subagent_msgs = |task: &str| {
            vec![
                make_msg("system", shared_sys.clone()),
                make_msg("user", shared_claude_md.clone()),
                make_msg("user", shared_skills.clone()),
                make_msg("user", task.to_string()),
            ]
        };

        // Pre-verify WS2 emits BOTH structural breakpoints `[preamble_end, skills_end]` >= 2048.
        let recon_t1_msgs = make_subagent_msgs(
            "Recon phase 1 task: inspect Inkling2 prefix cache architecture and invariants.",
        );
        let (r1_ids, r1_raw_breaks) =
            render_inkling2_prompt_with_breakpoints(&tok, &recon_t1_msgs, None, None, Some("none"))
                .expect("render recon t1 with breakpoints");
        assert_eq!(
            r1_raw_breaks.len(),
            2,
            "expected [preamble_end, skills_end] structural breakpoints, got {r1_raw_breaks:?}"
        );
        let bs = 32u32;
        let preamble_aligned = (r1_raw_breaks[0] / bs) * bs;
        let skills_aligned = (r1_raw_breaks[1] / bs) * bs;
        assert!(preamble_aligned >= 2048);
        assert!(skills_aligned >= preamble_aligned + 2048);
        assert!((skills_aligned as usize) < r1_ids.len());

        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();

        let assert_host_budget_exact = |sched: &Inkling2SchedulerState, ctx: &str| {
            let rt = sched.inner.paged.as_ref().expect("paged");
            assert_eq!(
                local_limit.registered_pool_bytes(),
                rt.state_store.host_resident_bytes(),
                "HostBudgetAccount mismatch at {ctx}"
            );
        };

        // Phase 0: Older Parent orchestrator conversation tip (distinct prefix, same salt).
        let parent_sys = make_text("PARENT_ORCHESTRATOR_SYS: ", 64, 11);
        let parent_u1 = make_text(
            "Parent task: coordinate recon, verify, synthesize. ",
            72,
            12,
        );
        let parent_msgs = vec![
            make_msg("system", parent_sys.clone()),
            make_msg("user", parent_u1.clone()),
        ];
        let (parent_ids, _) =
            render_inkling2_prompt_with_breakpoints(&tok, &parent_msgs, None, None, Some("none"))
                .expect("render parent");
        // Pad parent prompt so `parent_ids.len() % 32` stays safely below 20 (`+ 6` decode tokens
        // never crosses the next block boundary with un-reproducible synthetic generated tokens).
        let pad_parent = (12usize + 32 - (parent_ids.len() % 32)) % 32;
        let parent_u1 = format!("{parent_u1}{}", "p".repeat(pad_parent));
        let parent_msgs = vec![make_msg("system", parent_sys), make_msg("user", parent_u1)];
        let (parent_ids, _) =
            render_inkling2_prompt_with_breakpoints(&tok, &parent_msgs, None, None, Some("none"))
                .expect("render padded parent");
        let parent_tip_depth = ((parent_ids.len() - 1) / 32) * 32;
        assert!(parent_tip_depth >= 96);

        let res_parent = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            clone_msgs(&parent_msgs),
            scheduled_greedy_dflash2_config("parent-orch", 6, salt),
        )
        .expect("Parent Turn 1");
        assert_eq!(res_parent.cached_tokens, 0);
        let parent_seq = *sched
            .owner_sequences
            .get("parent-orch")
            .expect("parent seq");
        let parent_tip_id = {
            let rt = sched.inner.paged.as_ref().expect("paged");
            let entry = rt
                .state_store
                .store
                .entries()
                .find(|e| e.depth() == parent_tip_depth)
                .expect("parent tip anchor");
            assert!(!entry.checkpoint());
            assert!(!rt.state_store.is_prompt_head(entry.id()));
            entry.id()
        };
        sched
            .inner
            .release_scheduled_cache(parent_seq)
            .expect("release parent live cache");
        assert_host_budget_exact(&sched, "after parent turn");

        // Phase 1a: Recon Turn 1 starts cold and captures BOTH structural heads (`preamble_aligned`,
        // `skills_aligned`) as `StateClass::Ordinary` + `is_prompt_head == true` with complete
        // `PackedDraftWindow`s.
        let mut recon_msgs = recon_t1_msgs;
        // Align `recon_t1` length modulo 32 to 12 so `max_new_tokens = 6` stays inside the
        // trailing partial block and every subsequent turn linearly supersedes the previous tip.
        let pad_r1 = (12usize + 32 - (r1_ids.len() % 32)) % 32;
        if let Some(last) = recon_msgs.last_mut() {
            last.content.push_str(&"r".repeat(pad_r1));
        }
        let res_r1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            clone_msgs(&recon_msgs),
            scheduled_greedy_dflash2_config("recon-main", 6, salt),
        )
        .expect("Recon Turn 1");
        assert_eq!(res_r1.cached_tokens, 0);
        assert_host_budget_exact(&sched, "after recon turn 1");

        let (preamble_head_id, skills_head_id) = {
            let rt = sched.inner.paged.as_ref().expect("paged");
            let pre = rt
                .state_store
                .store
                .entries()
                .find(|e| e.depth() == preamble_aligned as usize)
                .expect("preamble structural head");
            let skl = rt
                .state_store
                .store
                .entries()
                .find(|e| e.depth() == skills_aligned as usize)
                .expect("skills structural head");
            for (name, e, depth) in [
                ("preamble", pre, preamble_aligned),
                ("skills", skl, skills_aligned),
            ] {
                assert!(
                    !e.checkpoint(),
                    "{name} structural head must publish as StateClass::Ordinary"
                );
                assert!(
                    rt.state_store.is_prompt_head(e.id()),
                    "{name} structural head must be marked in prompt_heads"
                );
                if let Some(ram) = e.ram() {
                    assert!(
                        ram.draft_window
                            .as_ref()
                            .is_some_and(|w| w.is_complete_for(depth)),
                        "{name} structural head must carry a complete 4-bit PackedDraftWindow"
                    );
                } else {
                    assert!(
                        !rt.state_store.entry_missing_draft_window(e.id()),
                        "{name} structural head spilled without missing draft window"
                    );
                }
            }
            (pre.id(), skl.id())
        };

        // Run one sibling Recon branch off `skills_aligned` so 5 non-superseded/head entries exist
        // (`parent_tip`, `preamble_head`, `skills_head`, `recon-sibling`, `recon-main`), ensuring
        // `ram_cap = 4` actively drives BOTH Priority 2b and Priority 3 during Recon turns.
        let sib_msgs = make_subagent_msgs("Recon sibling probe: inspect state_disk module.");
        let res_sib = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            sib_msgs,
            scheduled_greedy_dflash2_config("recon-sibling", 6, salt),
        )
        .expect("Recon sibling turn");
        assert_eq!(
            res_sib.cached_tokens, skills_aligned,
            "Recon sibling must hit WS2 structural skills head"
        );
        let sib_seq = *sched
            .owner_sequences
            .get("recon-sibling")
            .expect("sibling seq");
        sched
            .inner
            .release_scheduled_cache(sib_seq)
            .expect("release sibling live cache");
        assert_host_budget_exact(&sched, "after recon sibling");

        // Phase 1b: 26 intermediate Recon turns exceeding `ram_cap = 4` (26 additional `Ordinary`
        // captures along the linear Recon chain, each restoring the prior `Ordinary` turn anchor
        // via `note_state_hit`!).
        let mut prev_recon_depth = {
            let (ids, _) = render_inkling2_prompt_with_breakpoints(
                &tok,
                &recon_msgs,
                None,
                None,
                Some("none"),
            )
            .expect("render r1");
            ((ids.len() - 1) / 32) * 32
        };
        for turn_idx in 1usize..=26 {
            recon_msgs.push(make_msg(
                "assistant",
                format!("Recon finding {turn_idx:02}: inspected subsystem."),
            ));
            let base_user = format!(
                "Recon step {turn_idx:02}: continue examining cache paths and state eviction."
            );
            recon_msgs.push(make_msg("user", base_user));
            let (cur_ids, _) = render_inkling2_prompt_with_breakpoints(
                &tok,
                &recon_msgs,
                None,
                None,
                Some("none"),
            )
            .expect("render recon step");
            let pad = (12usize + 32 - (cur_ids.len() % 32)) % 32;
            if let Some(last) = recon_msgs.last_mut() {
                last.content.push_str(&"x".repeat(pad));
            }
            let (padded_ids, _) = render_inkling2_prompt_with_breakpoints(
                &tok,
                &recon_msgs,
                None,
                None,
                Some("none"),
            )
            .expect("render padded recon step");
            let expected_depth = ((padded_ids.len() - 1) / 32) * 32;
            assert!(expected_depth > prev_recon_depth);

            let res_step = send_session_start(
                &mut sched,
                &tx,
                &mut rx,
                clone_msgs(&recon_msgs),
                scheduled_greedy_dflash2_config("recon-main", 6, salt),
            )
            .expect("Recon follow-up turn");
            assert_eq!(
                res_step.cached_tokens as usize, prev_recon_depth,
                "Recon step {turn_idx} must hit prior turn anchor {prev_recon_depth}"
            );
            prev_recon_depth = expected_depth;

            let rt = sched.inner.paged.as_ref().expect("paged");
            assert!(
                rt.state_store.ram_len() <= 6,
                "ram_len must remain bounded at ram_cap(4)+2 slack at turn {turn_idx}, got {}",
                rt.state_store.ram_len()
            );
            assert_host_budget_exact(&sched, &format!("recon turn {turn_idx}"));
        }

        // Release Recon live cache, flush queued write-behind to persistent SSD, and verify:
        // (1) Priority 2b prevented 26-turn SSD blob bloat;
        // (2) Both structural heads (`preamble_head_id`, `skills_head_id`) and `parent_tip_id`
        //     are durably SSD-restorable with valid `PackedDraftWindow`s.
        let recon_seq = *sched.owner_sequences.get("recon-main").expect("recon seq");
        sched
            .inner
            .release_scheduled_cache(recon_seq)
            .expect("release recon live cache");
        {
            let rt = sched.inner.paged.as_mut().expect("paged");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(20)),
                "persistent StateDisk flush_to_disk must complete"
            );
            assert!(
                rt.state_store.ram_len() <= 4,
                "ram_len after flush must be <= ram_cap=4, got {}",
                rt.state_store.ram_len()
            );
            let offloads = rt.state_store.disk_counters().offloads;
            assert!(
                offloads <= 8,
                "Priority 2b must prevent 26-turn SSD blob bloat (expected <= 8 offloads for \
                 2 structural heads + parent + sibling + final recon tip, got {offloads})"
            );
            let disk = rt.state_store.disk.as_ref().expect("disk");
            for (name, id) in [
                ("preamble_head", preamble_head_id),
                ("skills_head", skills_head_id),
                ("parent_tip", parent_tip_id),
            ] {
                let entry = rt
                    .state_store
                    .store
                    .get(id)
                    .unwrap_or_else(|| panic!("{name} entry must survive 26 Recon turns"));
                assert!(
                    disk.entry_disk_restorable(entry),
                    "{name} must be durably SSD-restorable"
                );
                assert!(
                    !rt.state_store.entry_missing_draft_window(id),
                    "{name} SSD blob must include complete 4-bit PackedDraftWindow"
                );
            }
            assert!(rt.state_store.is_prompt_head(preamble_head_id));
            assert!(rt.state_store.is_prompt_head(skills_head_id));
            assert!(
                !rt.state_store.is_prompt_head(parent_tip_id),
                "non-head parent tip must remain non-head while surviving on SSD"
            );
        }
        assert_host_budget_exact(&sched, "after flush_to_disk");

        // Helper simulating 12+ minutes of RAM/GPU eviction so every Phase 2/3/Parent turn MUST
        // restore directly from persistent SSD (async `WaitingForSsd` -> `land_parked_restore_impl`).
        let purge_ram_and_hot_kv = |sched: &mut Inkling2SchedulerState| {
            let live_seqs: Vec<u32> = sched.owner_sequences.values().copied().collect();
            for seq in live_seqs {
                let _ = sched.inner.release_scheduled_cache(seq);
            }
            let rt = sched.inner.paged.as_mut().expect("paged");
            rt.state_store.drop_all_ram_keeping_disk();
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .evict_all_hot_blocks_without_suppress()
                .expect("evict hot GPU KV");
            rt.conv_states.clear();
            rt.block_boundary_conv.clear();
            rt.draft_windows.clear();
            rt.block_boundary_draft_window.clear();
            sched.inner.dspark_turn_contexts.clear();
        };

        // Phase 2 & 3: Verify #1, Verify #2, Synthesize, preamble-diverged subagent, and older
        // Parent tip ALL hit persistent SSD with valid `DraftContextWindow` (DFlash2 ON)!
        let mut parent_followup_msgs = parent_msgs;
        parent_followup_msgs.push(make_msg(
            "user",
            "Parent follow-up: summarize all verification results.".to_string(),
        ));
        let preamble_only_msgs = vec![
            make_msg("system", shared_sys.clone()),
            make_msg(
                "user",
                "Different CLAUDE.md/task diverging immediately after system preamble.".to_string(),
            ),
        ];

        let ssd_cases: [(&str, Vec<ChatMessage>, u32); 5] = [
            (
                "verify-1",
                make_subagent_msgs("Verify #1: audit Gap 1 state store durability and pinning."),
                skills_aligned,
            ),
            (
                "verify-2",
                make_subagent_msgs("Verify #2: audit Gap 2 structural prefix breakpoints."),
                skills_aligned,
            ),
            (
                "synthesize",
                make_subagent_msgs("Synthesize: combine Recon and Verify reports into final plan."),
                skills_aligned,
            ),
            ("preamble-diverged", preamble_only_msgs, preamble_aligned),
            (
                "parent-resume",
                parent_followup_msgs,
                parent_tip_depth as u32,
            ),
        ];

        for (owner, msgs, expected_cached) in ssd_cases {
            purge_ram_and_hot_kv(&mut sched);
            assert_host_budget_exact(&sched, &format!("before {owner} SSD restore"));
            let (ssd_hits_before, waves_before) = (
                sched
                    .inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .disk_counters()
                    .ssd_hits,
                sched.inner.scheduled_dspark.total_verify_waves,
            );
            let res = send_session_start(
                &mut sched,
                &tx,
                &mut rx,
                msgs,
                scheduled_greedy_dflash2_config(owner, 10, salt),
            )
            .unwrap_or_else(|e| panic!("{owner} SSD restore turn failed: {e}"));
            assert_eq!(
                res.cached_tokens, expected_cached,
                "{owner} must hit durable SSD anchor at depth {expected_cached}, got {}",
                res.cached_tokens
            );
            assert_eq!(res.num_tokens, 10);
            let ssd_hits_after = sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .ssd_hits;
            assert!(
                ssd_hits_after > ssd_hits_before,
                "{owner} must load StateDisk blob from SSD (ssd_hits stayed {ssd_hits_before})"
            );
            assert!(
                sched.inner.scheduled_dspark.total_verify_waves > waves_before,
                "{owner} must restore valid DraftContextWindow from SSD and keep DFlash2 ON"
            );
            assert_host_budget_exact(&sched, &format!("after {owner} SSD restore"));
        }

        // Final hygiene audit: zero leaked `in_use` pins, empty `seq_extra_capture_boundaries`,
        // exact `HostBudgetAccount`.
        purge_ram_and_hot_kv(&mut sched);
        {
            let rt = sched.inner.paged.as_ref().expect("paged");
            assert!(
                !rt.state_store
                    .store
                    .entries()
                    .any(|e| rt.state_store.store.in_use(e.mark())),
                "zero leaked use_state pins after multi-phase workflow"
            );
            assert!(
                rt.seq_extra_capture_boundaries.is_empty(),
                "zero leaked seq_extra_capture_boundaries after multi-phase workflow"
            );
        }
        assert_host_budget_exact(&sched, "final audit");
        let _ = sched
            .inner
            .close_state_disk(Instant::now() + Duration::from_secs(5));
    }

    /// WS4 (Test 2): End-to-end 4-way concurrent cold-start `HybridSchedulerState<Inkling2Inner>`
    /// coalescing integration test exercising WS1 + WS2 + WS3 together (`max_num_seqs = 4`, real
    /// `>= 2048`-token prompts using the production `2048` coalescing and structural thresholds).
    ///
    /// Confirms:
    /// - 4 simultaneous cold subagents arriving in SJF worst-case descending length order coalesce
    ///   onto 1 leader (`sched.held.len() == 3`, zero duplicate cold prefill).
    /// - Leader prefills to BOTH WS2's structural breakpoint (`preamble_aligned`) AND WS3's aligned
    ///   shared LCP (`shared_lcp_aligned`), publishing both as `StateClass::Ordinary`
    ///   (`is_prompt_head == true`) with complete 4-bit `PackedDraftWindow`s.
    /// - All 3 held followers wake on publication, restore `cached_tokens == shared_lcp_aligned`,
    ///   keep DFlash2 speculation ON (`suffix_len < draft_sliding_window = 128`), match their cold
    ///   greedy serial baselines byte-for-byte (proving exact KV + ShortConv + `DraftContextWindow`
    ///   restoration), leak zero `in_use` pins / extra breaks, and maintain byte-exact
    ///   `HostBudgetAccount`.
    #[test]
    fn ws4_four_way_concurrent_cold_start_coalescing_restores_exact_state_and_host_budget() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2PagedConfig, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::render_inkling2_prompt_with_breakpoints;

        let make_msg = |role: &str, content: String| ChatMessage {
            role: role.to_string(),
            content,
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        };
        let clone_msgs = |msgs: &[ChatMessage]| -> Vec<ChatMessage> {
            msgs.iter()
                .map(|m| ChatMessage {
                    role: m.role.clone(),
                    content: m.content.clone(),
                    tool_calls: None,
                    tool_call_id: m.tool_call_id.clone(),
                    is_error: m.is_error,
                    reasoning_content: m.reasoning_content.clone(),
                    thinking_enabled: m.thinking_enabled,
                    images: None,
                    audio: None,
                })
                .collect()
        };
        let make_text = |prefix: &str, len: usize, seed: u8| -> String {
            let mut s = String::with_capacity(len);
            s.push_str(prefix);
            let alphabet = b"abcdefghijklmnopqrstuvwxyz0123456789 -_";
            let mut idx = usize::from(seed);
            while s.len() < len {
                s.push(alphabet[idx % alphabet.len()] as char);
                idx = idx.wrapping_mul(31).wrapping_add(7);
            }
            s.truncate(len);
            s
        };

        // `draft_sliding_window = 128` > all 4 suffixes (~50..108 tokens past `shared_lcp_aligned`)
        // so coalesced followers MUST restore `DraftContextWindow` from the leader's captured
        // 4-bit `PackedDraftWindow`.
        let mut inner = build_synthetic_dflash2_inner_with_window(4096, None, 128, 4);
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 4096,
                max_chunk: 2048,
                max_concurrent_sequences: 4,
                gpu_memory_mb: Some(64),
            })
            .expect("enable paged max_chunk=2048, max_num_seqs=4");

        let local_limit = Arc::new(CacheLimitCoordinator::new_for_test());
        inner
            .paged
            .as_mut()
            .expect("paged")
            .state_store
            .attach_host_budget_to(Arc::clone(&local_limit));

        let tok = inner.tokenizer.clone().expect("tokenizer");
        // Shared prefix >= 2,048 tokens (using real production `INKLING2_PREFIX_COALESCE_MIN_TOKENS`
        // and `MIN_STRUCTURAL_PREFIX_BREAKPOINT_TOKENS`, NO test threshold overrides!):
        // - `system` (~2120) + `CLAUDE.md` (320) + `skills` (320) -> WS2 deduplicates `bp2 - bp1 < 2048`
        //   to `bp1` (`preamble_end`, ~2120, placed before the effort block)
        // - + 64-token shared header inside the final task user message -> WS3 LCP (~2844 -> aligned 2816)
        // - + unique descending-length subagent task suffixes (SJF worst case).
        let shared_sys = make_text("COALESCE_SYSTEM_PROMPT: ", 2120, 21);
        let shared_claude_md = make_text("COALESCE_CLAUDE_MD: ", 320, 22);
        let shared_skills = make_text("COALESCE_SKILLS: ", 320, 23);
        let shared_header = make_text("SHARED_TASK_HEADER: ", 64, 24);

        let subagent_tasks = [
            format!("{shared_header}Subagent-0: {}", "a".repeat(88)),
            format!("{shared_header}Subagent-1: {}", "b".repeat(72)),
            format!("{shared_header}Subagent-2: {}", "c".repeat(56)),
            format!("{shared_header}Subagent-3: {}", "d".repeat(40)),
        ];
        let subagent_msgs: Vec<Vec<ChatMessage>> = subagent_tasks
            .iter()
            .map(|task| {
                vec![
                    make_msg("system", shared_sys.clone()),
                    make_msg("user", shared_claude_md.clone()),
                    make_msg("user", shared_skills.clone()),
                    make_msg("user", task.clone()),
                ]
            })
            .collect();

        // Compute exact expected WS2 structural breakpoint (`preamble_aligned`) and WS3 block-aligned
        // LCP (`shared_lcp_aligned`) from rendered token IDs.
        let rendered: Vec<(Vec<u32>, Vec<u32>)> = subagent_msgs
            .iter()
            .map(|m| {
                render_inkling2_prompt_with_breakpoints(&tok, m, None, None, Some("none"))
                    .expect("render subagent prompt")
            })
            .collect();
        let bs = 32u32;
        assert_eq!(
            rendered[0].1.len(),
            1,
            "close preamble & skills offsets must deduplicate to preamble_end (bp1), got {:?}",
            rendered[0].1
        );
        let preamble_aligned = (rendered[0].1[0] / bs) * bs;
        let mut lcp = rendered[0].0.len();
        for (ids, _) in &rendered[1..] {
            lcp = lcp.min(
                rendered[0]
                    .0
                    .iter()
                    .zip(ids.iter())
                    .take_while(|(a, b)| a == b)
                    .count(),
            );
        }
        let min_prompt_len = rendered.iter().map(|(ids, _)| ids.len()).min().unwrap();
        let shared_lcp_aligned = ((lcp.min(min_prompt_len - 1) as u32) / bs) * bs;
        assert!(
            shared_lcp_aligned > preamble_aligned,
            "shared header must push LCP ({shared_lcp_aligned}) strictly past structural preamble ({preamble_aligned})"
        );
        assert!(
            shared_lcp_aligned >= super::INKLING2_PREFIX_COALESCE_MIN_TOKENS,
            "shared LCP ({shared_lcp_aligned}) must exceed production 2048 coalescing threshold"
        );
        for (idx, (ids, _)) in rendered.iter().enumerate() {
            let suffix = ids.len() - shared_lcp_aligned as usize;
            assert!(
                suffix < 128,
                "subagent {idx} suffix ({suffix}) must stay < draft_sliding_window (128) to require DraftContextWindow restore"
            );
        }
        // Confirm descending lengths (SJF worst case).
        for w in rendered.windows(2) {
            assert!(w[0].0.len() > w[1].0.len());
        }

        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();
        let salt = "salt-ws4-coalesce";
        let max_new = 12;

        // 1. Cold greedy serial baselines for exact KV + ShortConv + DraftContextWindow parity.
        let mut baselines = Vec::with_capacity(4);
        for (idx, msgs) in subagent_msgs.iter().enumerate() {
            send_reset_caches(&mut sched, &tx, &mut rx);
            let res = send_session_start(
                &mut sched,
                &tx,
                &mut rx,
                clone_msgs(msgs),
                scheduled_greedy_dflash2_config(&format!("baseline-{idx}"), max_new, salt),
            )
            .expect("cold baseline turn");
            assert_eq!(res.cached_tokens, 0);
            assert_eq!(res.num_tokens, max_new as u32);
            baselines.push(res);
        }

        // Reset caches completely cold before 4-way concurrent cold-start submission.
        send_reset_caches(&mut sched, &tx, &mut rx);
        {
            let rt = sched.inner.paged.as_ref().expect("paged");
            assert_eq!(rt.state_store.ram_len(), 0);
            assert_eq!(local_limit.registered_pool_bytes(), 0);
            assert_eq!(rt.state_store.host_resident_bytes(), 0);
        }
        let waves_before = sched.inner.scheduled_dspark.total_verify_waves;
        let ram_hits_before = sched
            .inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk_counters()
            .ram_hits;

        // 2. Submit all 4 cold subagents simultaneously into `HybridSchedulerState<Inkling2Inner>`.
        let mut reply_rxs = Vec::with_capacity(4);
        for (idx, msgs) in subagent_msgs.iter().enumerate() {
            let (reply, done_rx) = tokio::sync::oneshot::channel();
            tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::SessionStart {
                messages: clone_msgs(msgs),
                config: scheduled_greedy_dflash2_config(&format!("subagent-{idx}"), max_new, salt),
                reply,
                cancelled: Arc::new(AtomicBool::new(false)),
            })))
            .expect("send concurrent SessionStart");
            reply_rxs.push(Some(done_rx));
        }

        // Drive pass 1: Leader (`subagent-0`) admits and runs its first `Measured` unit
        // (`PREFILL_CHUNK_ROWS = 2048 < shared_lcp_aligned`), while Followers 1, 2, 3 coalesce
        // into `sched.held` holding zero lanes / KV blocks!
        let _ = sched.drive(&mut rx);
        let leader_seq = *sched
            .owner_sequences
            .get("subagent-0")
            .expect("leader subagent-0 seq");
        assert_eq!(
            sched.live_turns(),
            1,
            "only 1 leader lane may be admitted while 3 followers coalesce"
        );
        assert_eq!(
            sched.held_len(),
            3,
            "all 3 concurrent cold followers must coalesce in sched.held"
        );
        for (_seq, coalesce, overtaken) in sched.held_coalesce_states() {
            let (c_leader, c_target) =
                coalesce.expect("held follower must carry PrefixCoalesce state");
            assert_eq!(c_leader, leader_seq);
            assert_eq!(c_target, shared_lcp_aligned);
            assert_eq!(overtaken, 0);
        }
        {
            let rt = sched.inner.paged.as_ref().expect("paged");
            let leader_breaks = rt
                .seq_extra_capture_boundaries
                .get(&leader_seq)
                .expect("leader must have extra capture boundaries installed");
            assert!(
                leader_breaks.contains(&preamble_aligned),
                "leader must retain WS2 structural breakpoint {preamble_aligned}, got {leader_breaks:?}"
            );
            assert!(
                leader_breaks.contains(&shared_lcp_aligned),
                "leader must register WS3 shared LCP breakpoint {shared_lcp_aligned}, got {leader_breaks:?}"
            );
            assert_eq!(
                local_limit.registered_pool_bytes(),
                rt.state_store.host_resident_bytes(),
                "HostBudgetAccount must stay exact after pass 1"
            );
        }

        // 3. Drive to completion, checking byte-exact `HostBudgetAccount` on every pass.
        let mut results: Vec<Option<ChatResult>> = vec![None; 4];
        let mut max_concurrent_after_wake = 1usize;
        for step_idx in 0..512 {
            let _ = sched.drive(&mut rx);
            let active = sched.live_turns();
            max_concurrent_after_wake = max_concurrent_after_wake.max(active);
            {
                let rt = sched.inner.paged.as_ref().expect("paged");
                assert_eq!(
                    local_limit.registered_pool_bytes(),
                    rt.state_store.host_resident_bytes(),
                    "HostBudgetAccount diverged on pass {step_idx}"
                );
            }
            for (idx, slot) in reply_rxs.iter_mut().enumerate() {
                if let Some(done_rx) = slot
                    && let Ok(res) = done_rx.try_recv()
                {
                    results[idx] = Some(res.unwrap_or_else(|e| {
                        panic!("subagent-{idx} failed during concurrent coalesced run: {e}")
                    }));
                    *slot = None;
                }
            }
            if results.iter().all(Option::is_some) {
                break;
            }
        }
        let results: Vec<ChatResult> = results
            .into_iter()
            .enumerate()
            .map(|(i, r)| r.unwrap_or_else(|| panic!("subagent-{i} did not finish")))
            .collect();

        assert!(
            max_concurrent_after_wake >= 2,
            "woken followers must execute concurrently after leader publishes shared prefix"
        );

        // 4. Verify zero duplicate cold prefill + exact greedy output parity across all 4 subagents.
        assert_eq!(
            results[0].cached_tokens, 0,
            "leader subagent-0 must prefill cold from 0"
        );
        for (idx, res) in results.iter().enumerate().skip(1) {
            assert_eq!(
                res.cached_tokens, shared_lcp_aligned,
                "coalesced follower subagent-{idx} must restore exact shared LCP {shared_lcp_aligned}, got {}",
                res.cached_tokens
            );
        }
        for idx in 0..4 {
            assert_eq!(
                results[idx].num_tokens, baselines[idx].num_tokens,
                "subagent-{idx} token count diverged from cold baseline"
            );
            assert_eq!(
                results[idx].raw_text, baselines[idx].raw_text,
                "subagent-{idx} greedy output diverged from cold baseline (KV/ShortConv/DraftContextWindow mismatch)"
            );
        }

        // Verify StateStore hits, prompt_heads + PackedDraftWindow captures, DFlash2 speculation,
        // zero leaked pins, and exact `HostBudgetAccount` both before and after sequence release.
        assert!(
            sched.inner.scheduled_dspark.total_verify_waves > waves_before,
            "leader and coalesced followers must run scheduled DFlash2 verify waves"
        );
        {
            let rt = sched.inner.paged.as_ref().expect("paged");
            assert!(
                rt.state_store.disk_counters().ram_hits >= ram_hits_before + 3,
                "all 3 coalesced followers must hit StateStore (ram_hits before={ram_hits_before}, after={})",
                rt.state_store.disk_counters().ram_hits
            );
            for (name, depth) in [
                ("WS2 structural preamble", preamble_aligned),
                ("WS3 shared LCP", shared_lcp_aligned),
            ] {
                let entry = rt
                    .state_store
                    .store
                    .entries()
                    .find(|e| e.depth() == depth as usize)
                    .unwrap_or_else(|| panic!("{name} anchor at depth {depth} must exist"));
                assert!(!entry.checkpoint(), "{name} anchor must be Ordinary");
                assert!(
                    rt.state_store.is_prompt_head(entry.id()),
                    "{name} anchor must be marked in prompt_heads"
                );
                assert!(
                    entry
                        .ram()
                        .and_then(|r| r.draft_window.as_ref())
                        .is_some_and(|w| w.is_complete_for(depth)),
                    "{name} anchor must carry a complete 4-bit PackedDraftWindow"
                );
            }
            assert!(
                !rt.state_store
                    .store
                    .entries()
                    .any(|e| rt.state_store.store.in_use(e.mark())),
                "zero leaked use_state pins after 4-way coalesced run"
            );
            assert!(
                rt.seq_extra_capture_boundaries.is_empty(),
                "zero leaked seq_extra_capture_boundaries after 4-way coalesced run"
            );
            assert_eq!(
                local_limit.registered_pool_bytes(),
                rt.state_store.host_resident_bytes()
            );
        }

        let live_seqs: Vec<u32> = sched.owner_sequences.values().copied().collect();
        for seq in live_seqs {
            sched
                .inner
                .release_scheduled_cache(seq)
                .expect("release subagent seq");
        }
        {
            let rt = sched.inner.paged.as_ref().expect("paged");
            assert_eq!(
                local_limit.registered_pool_bytes(),
                rt.state_store.host_resident_bytes(),
                "HostBudgetAccount must stay byte-exact after releasing all 4 sequences"
            );
        }
    }

    #[test]
    fn scheduled_device_id_and_greedy_argmax_verify_parity_patching_and_rollback() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::array::{DType, MxArray};
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledVerifyCommit, ScheduledVerifyRow,
        };
        use mlx_core::stream::{DeviceType, Stream};

        let make_prefilled = |seqs: &[(u32, &[u32], bool)]| {
            let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
            let stream = Stream::default(DeviceType::Gpu);
            for &(seq_id, prompt, spec) in seqs {
                let prefix = inner
                    .prepare_prefix_sync(seq_id, prompt, true, 0)
                    .expect("prepare_prefix_sync");
                if spec {
                    assert!(
                        inner
                            .begin_scheduled_speculation(seq_id, 0)
                            .expect("begin_scheduled_speculation")
                    );
                }
                let _ = inner
                    .run_scheduled_prefill_slice(
                        seq_id,
                        prompt,
                        &prefix,
                        0,
                        prompt.len(),
                        stream,
                        true,
                    )
                    .expect("prefill slice");
                inner
                    .reserve_scheduled_speculation(seq_id, 8)
                    .expect("reserve lookahead");
            }
            inner
        };

        // 1. Capability flags active on Metal paged runtime.
        let probe = make_prefilled(&[(1, &[11, 12, 13, 14, 15, 16], true)]);
        assert!(probe.supports_device_scheduled_verify());
        assert!(probe.supports_greedy_scheduled_verify());

        // 2. 1-lane wave: Device-ID + GreedyArgmax vs Host-ID FullSoftcap + argmax.
        {
            let prompt: &[u32] = &[11, 12, 13, 14, 15, 16];
            let mut host_m = make_prefilled(&[(1, prompt, true)]);
            let mut dev_m = make_prefilled(&[(1, prompt, true)]);

            let real_toks = vec![20u32, 21, 22, 23, 24];
            let host_logits = host_m
                .run_scheduled_verify(&[ScheduledVerifyRow {
                    seq_id: 1,
                    first_position: prompt.len() as u32,
                    tokens: real_toks.clone(),
                    speculative: true,
                }])
                .expect("host verify");
            let host_argmax = host_logits
                .argmax(-1, None)
                .unwrap()
                .astype(DType::Int32)
                .unwrap()
                .reshape(&[real_toks.len() as i64])
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            host_m
                .retract_open_dspark_wave()
                .expect("close host ticket");

            let dev_drafts = MxArray::from_int32(&[21, 22, 23, 24], &[4])
                .unwrap()
                .add(&MxArray::scalar_int(0).unwrap())
                .unwrap();
            assert!(!dev_drafts.is_available());
            let dev_argmax_arr = dev_m
                .run_scheduled_verify_device(
                    &[ScheduledVerifyRow {
                        seq_id: 1,
                        first_position: prompt.len() as u32,
                        tokens: vec![20, 0, 0, 0, 0],
                        speculative: true,
                    }],
                    &[Some(&dev_drafts)],
                    true,
                )
                .expect("device greedy verify");
            assert_eq!(dev_argmax_arr.dtype().unwrap(), DType::Int32);
            assert_eq!(dev_argmax_arr.shape().unwrap().as_ref(), &[5]);
            let dev_argmax = dev_argmax_arr.to_int32().unwrap().to_vec();
            assert_eq!(
                dev_argmax, host_argmax,
                "1-lane device-ID GreedyArgmax must match host FullSoftcap + argmax bit-for-bit"
            );

            // Placeholder records must exist across BOTH Global and SWA before patching.
            {
                let rt = dev_m.paged.as_ref().unwrap();
                for gid in 0..rt.coordinator.groups().len() {
                    let rec = rt
                        .coordinator
                        .adapter(gid)
                        .unwrap()
                        .request_tokens_for(1)
                        .unwrap();
                    assert_eq!(&rec[prompt.len()..], &[u32::MAX; 5]);
                }
            }

            // Patch placeholders with real host tokens and commit `keep = 3`.
            dev_m
                .patch_scheduled_verify_tokens(1, &real_toks)
                .expect("patch seq 1");
            let commit_res = dev_m
                .commit_scheduled_verify(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
                .expect("commit seq 1");
            assert!(commit_res[0].is_ok());

            // Both Global & SWA recorded histories AND DFlash2 draft context provenance must hold
            // exact real tokens (zero `u32::MAX` or placeholder `0`s).
            let mut expected = prompt.to_vec();
            expected.extend_from_slice(&real_toks[..3]);
            {
                let rt = dev_m.paged.as_ref().unwrap();
                for gid in 0..rt.coordinator.groups().len() {
                    let rec = rt
                        .coordinator
                        .adapter(gid)
                        .unwrap()
                        .request_tokens_for(1)
                        .unwrap();
                    assert_eq!(
                        rec,
                        expected.as_slice(),
                        "group {gid} recorded tokens mismatch"
                    );
                }
            }
            if let Some(lane) = dev_m.scheduled_dspark.seq_lanes.get(&1)
                && let mlx_core::models::inkling2::dflash2::Inkling2DraftContext::Dflash2(ref dctx) =
                    lane.ctx
            {
                assert_eq!(
                    dctx.cache.token_history(),
                    expected.as_slice(),
                    "on_patch_verify_tokens must update DFlash2 token provenance"
                );
            }
        }

        // 3. Multi-lane wave (2 ragged speculative lanes + 1 AR peer):
        //    (a) device-ID + GreedyArgmax, (b) host-ID + GreedyArgmax, (c) device-ID + FullSoftcap
        //    must all match host-ID FullSoftcap bit-for-bit!
        {
            let p1: &[u32] = &[10, 11, 12, 13, 14, 15];
            let p2: &[u32] = &[30, 31, 32, 33, 34, 35, 36, 37];
            let p3: &[u32] = &[50, 51, 52, 53, 54];
            let setup = [(1u32, p1, true), (2u32, p2, true), (3u32, p3, false)];

            let mut host_m = make_prefilled(&setup);
            let mut dev_greedy_m = make_prefilled(&setup);
            let mut host_greedy_m = make_prefilled(&setup);
            let mut dev_logits_m = make_prefilled(&setup);

            let r1 = vec![20u32, 21, 22, 23, 24]; // 5 rows (full accept test)
            let r2 = vec![40u32, 41, 42, 43]; // 4 rows (partial accept test)
            let r3 = vec![60u32]; // 1 row AR peer
            let total_rows = r1.len() + r2.len() + r3.len();

            let host_rows = vec![
                ScheduledVerifyRow {
                    seq_id: 1,
                    first_position: p1.len() as u32,
                    tokens: r1.clone(),
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: 2,
                    first_position: p2.len() as u32,
                    tokens: r2.clone(),
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: 3,
                    first_position: p3.len() as u32,
                    tokens: r3.clone(),
                    speculative: false,
                },
            ];
            let host_logits = host_m.run_scheduled_verify(&host_rows).expect("host wave");
            let host_logits_f32 = host_logits.to_float32().unwrap().to_vec();
            let host_argmax = host_logits
                .argmax(-1, None)
                .unwrap()
                .astype(DType::Int32)
                .unwrap()
                .reshape(&[total_rows as i64])
                .unwrap()
                .to_int32()
                .unwrap()
                .to_vec();
            host_m
                .retract_open_dspark_wave()
                .expect("close host multi-lane ticket");

            let d1 = MxArray::from_int32(&[21, 22, 23, 24], &[4]).unwrap();
            let d2 = MxArray::from_int32(&[41, 42, 43], &[3]).unwrap();
            let dev_rows = vec![
                ScheduledVerifyRow {
                    seq_id: 1,
                    first_position: p1.len() as u32,
                    tokens: vec![20, 0, 0, 0, 0],
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: 2,
                    first_position: p2.len() as u32,
                    tokens: vec![40, 0, 0, 0],
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: 3,
                    first_position: p3.len() as u32,
                    tokens: r3.clone(),
                    speculative: false,
                },
            ];

            // (a) Device-ID + GreedyArgmax
            let dev_greedy = dev_greedy_m
                .run_scheduled_verify_device(&dev_rows, &[Some(&d1), Some(&d2), None], true)
                .expect("device greedy multi-lane wave");
            assert_eq!(dev_greedy.shape().unwrap().as_ref(), &[total_rows as i64]);
            assert_eq!(
                dev_greedy.to_int32().unwrap().as_ref(),
                host_argmax.as_slice(),
                "multi-lane device-ID GreedyArgmax mismatch"
            );
            dev_greedy_m
                .patch_scheduled_verify_tokens(1, &r1)
                .expect("patch 1");
            dev_greedy_m
                .patch_scheduled_verify_tokens(2, &r2)
                .expect("patch 2");
            let commits = dev_greedy_m
                .commit_scheduled_verify(&[
                    ScheduledVerifyCommit { seq_id: 1, keep: 5 },
                    ScheduledVerifyCommit { seq_id: 2, keep: 2 },
                    ScheduledVerifyCommit { seq_id: 3, keep: 1 },
                ])
                .expect("commit wave");
            assert!(commits.iter().all(Result::is_ok));
            assert_eq!(dev_greedy_m.scheduled_dspark.multi_lane_verify_waves, 1);

            // (b) Host-ID + GreedyArgmax
            let host_greedy = host_greedy_m
                .run_scheduled_verify_device(&host_rows, &[None, None, None], true)
                .expect("host greedy multi-lane wave");
            assert_eq!(
                host_greedy.to_int32().unwrap().as_ref(),
                host_argmax.as_slice(),
                "multi-lane host-ID GreedyArgmax mismatch"
            );
            host_greedy_m
                .retract_open_dspark_wave()
                .expect("close host_greedy ticket");

            // (c) Device-ID + FullSoftcap logits parity
            let dev_full = dev_logits_m
                .run_scheduled_verify_device(&dev_rows, &[Some(&d1), Some(&d2), None], false)
                .expect("device full logits multi-lane wave");
            let dev_full_f32 = dev_full.to_float32().unwrap().to_vec();
            dev_logits_m
                .retract_open_dspark_wave()
                .expect("close dev_logits ticket");
            assert_eq!(
                dev_full_f32.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                host_logits_f32
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "multi-lane device-ID FullSoftcap logits must be bit-identical to host-ID"
            );
        }

        // 4. Clean error rollback: unpatched device lane fails commit without harming patched peer,
        //    and invalid device_draft_ids shape retracts cleanly with zero placeholder leakage.
        {
            let p1: &[u32] = &[10, 11, 12, 13, 14, 15];
            let p2: &[u32] = &[30, 31, 32, 33, 34, 35];
            let mut m = make_prefilled(&[(1, p1, true), (2, p2, true)]);

            let bad_shape = MxArray::from_int32(&[21, 22], &[2]).unwrap();
            assert!(
                m.run_scheduled_verify_device(
                    &[ScheduledVerifyRow {
                        seq_id: 1,
                        first_position: p1.len() as u32,
                        tokens: vec![20, 0, 0, 0, 0],
                        speculative: true,
                    }],
                    &[Some(&bad_shape)],
                    true,
                )
                .is_err()
            );
            assert!(m.scheduled_dspark.lane_batch.is_none());

            let d1 = MxArray::from_int32(&[21, 22, 23], &[3]).unwrap();
            let d2 = MxArray::from_int32(&[41, 42, 43], &[3]).unwrap();
            let out = m
                .run_scheduled_verify_device(
                    &[
                        ScheduledVerifyRow {
                            seq_id: 1,
                            first_position: p1.len() as u32,
                            tokens: vec![20, 0, 0, 0],
                            speculative: true,
                        },
                        ScheduledVerifyRow {
                            seq_id: 2,
                            first_position: p2.len() as u32,
                            tokens: vec![40, 0, 0, 0],
                            speculative: true,
                        },
                    ],
                    &[Some(&d1), Some(&d2)],
                    true,
                )
                .expect("open wave");
            out.eval();

            // Patch ONLY seq 2, leave seq 1 unpatched -> seq 1 must fail & retract to p1.len(),
            // while seq 2 commits cleanly!
            m.patch_scheduled_verify_tokens(2, &[40, 41, 42, 43])
                .expect("patch seq 2");
            let res = m
                .commit_scheduled_verify(&[
                    ScheduledVerifyCommit { seq_id: 1, keep: 2 },
                    ScheduledVerifyCommit { seq_id: 2, keep: 3 },
                ])
                .expect("commit");
            assert!(
                res[0]
                    .as_ref()
                    .unwrap_err()
                    .reason
                    .contains("not patched before commit")
            );
            assert!(res[1].is_ok());

            let rt = m.paged.as_ref().unwrap();
            for gid in 0..rt.coordinator.groups().len() {
                let a = rt.coordinator.adapter(gid).unwrap();
                assert_eq!(a.request_tokens_for(1).unwrap(), p1);
                assert_eq!(
                    a.request_tokens_for(2).unwrap(),
                    &[30, 31, 32, 33, 34, 35, 40, 41, 42]
                );
            }
        }
    }

    /// Build a synthetic Inkling2+DFlash2+ViT inner model with an expanded `embed_tokens` table
    /// covering Inkling2's official special token IDs (`200_000..200_058`) and a deterministic
    /// synthetic vision encoder.
    fn build_synthetic_multimodal_dflash2_inner(
        max_model_len: u32,
        draft_sliding_window: usize,
    ) -> mlx_core::models::inkling2::model::Inkling2Inner {
        use mlx_core::array::{DType, MxArray};
        use mlx_core::nn::Embedding;

        let mut inner =
            build_synthetic_dflash2_inner_with_window(max_model_len, None, draft_sliding_window, 2);
        let d = inner.config.hidden_size as i64;
        let base_w = inner.embed_tokens.get_weight();
        let mid_zeros = MxArray::zeros(&[200_000 - 128, d], Some(DType::BFloat16)).unwrap();
        let ctrl_w = det_bf16(888, &[58, d], 0.35, 0.1);
        let full_embed_w =
            MxArray::concatenate_many(vec![&base_w, &mid_zeros, &ctrl_w], Some(0)).unwrap();
        full_embed_w.eval();
        inner.embed_tokens = Embedding::from_weight(&full_embed_w).expect("expanded embed_tokens");
        inner.vision_encoder = Some(build_synthetic_vision_encoder(inner.config.hidden_size));
        inner.tokenizer = Some(Arc::new(build_synthetic_multimodal_inkling2_tokenizer()));
        inner
    }

    fn send_release_cache_owner(
        sched: &mut Inkling2SchedulerState,
        tx: &mpsc::UnboundedSender<Inkling2Cmd>,
        rx: &mut mpsc::UnboundedReceiver<Inkling2Cmd>,
        owner_id: &str,
    ) {
        let (reply, mut done_rx) = tokio::sync::oneshot::channel();
        tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::ReleaseCacheOwner {
            owner_id: owner_id.to_string(),
            reply,
        })))
        .expect("send ReleaseCacheOwner");
        loop {
            match done_rx.try_recv() {
                Ok(res) => {
                    res.expect("ReleaseCacheOwner succeeded");
                    return;
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Empty) => {
                    let _ = sched.drive(rx);
                }
                Err(tokio::sync::oneshot::error::TryRecvError::Closed) => {
                    panic!("ReleaseCacheOwner reply channel closed");
                }
            }
        }
    }

    fn make_chat_msg(role: &str, content: &str, images: Option<Vec<Vec<u8>>>) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: images.map(|imgs| imgs.into_iter().map(Into::into).collect()),
            audio: None,
        }
    }

    fn multimodal_dflash2_config(owner: &str, max_tokens: i32, salt: &str) -> ChatConfig {
        let mut cfg = exclusive_dflash2_config(owner, max_tokens, salt);
        cfg.report_performance = Some(true);
        cfg
    }

    /// E2E `/v1/messages` regression:
    /// Turn 1 image `Start` -> `ReleaseCacheOwner` (`disposeSession`) -> Turn 2 full-history
    /// image `Start` with a BRAND NEW `cacheOwnerId`:
    /// - gets `cached_tokens > 0` (covering Turn 1's image + prompt/reply full blocks)
    /// - skips ViT completely (`vision_encode_calls == 0`)
    /// - runs DFlash2 speculative decoding (`mtp_cycles > 0`)
    /// - produces bit-exact tokens/text matching a cold Turn 2!
    #[test]
    fn multimodal_turn1_dispose_turn2_new_owner_hits_state_store_skips_vit_runs_dflash2_bit_exact()
    {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::models::inkling2::vision::{reset_vision_encode_calls, vision_encode_calls};

        // 32x32 solid red PNG with synthetic alignment=8 -> 4x4 = 16 IMAGE_PAD_ID tokens.
        // Placing the image in message 0 followed by text in message 1 puts all 16 IMAGE_PAD_IDs
        // strictly inside Turn 1's cached prompt junction (`pad_end < cached_tokens`), matching
        // multi-turn `/v1/messages` sessions where Turn 1's image precedes later messages.
        let red_png = make_solid_png(32, 32, [230, 30, 20]);
        let salt = "mm-e2e-salt-1";
        let turn1_prompt = "Describe the color and pattern shown in this square image in detail.";

        // Warm scheduler: Turn 1 -> ReleaseCacheOwner -> Turn 2 (new cacheOwnerId)
        let inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel();

        reset_vision_encode_calls();
        let turn1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", turn1_prompt, None),
            ],
            multimodal_dflash2_config("messages-owner-1", 10, salt),
        )
        .expect("Turn 1 multimodal DFlash2 start");
        assert_eq!(turn1.cached_tokens, 0, "Turn 1 must be cold");
        assert_eq!(vision_encode_calls(), 1, "Turn 1 must run ViT exactly once");
        let t1_mtp_cycles = turn1
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0);
        assert!(
            t1_mtp_cycles > 0,
            "Turn 1 multimodal turn must run DFlash2 (got mtp_cycles={t1_mtp_cycles})"
        );
        assert!(
            sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .entries()
                .count()
                >= 1,
            "Turn 1 multimodal finalize must publish image-keyed anchor into StateStore"
        );

        // Simulate `/v1/messages` `finally { releaseCacheOwner }`.
        send_release_cache_owner(&mut sched, &tx, &mut rx, "messages-owner-1");

        // Build full Turn 2 conversation history (carrying Turn 1's image + reply + follow-up).
        let build_turn2_msgs = || {
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", turn1_prompt, None),
                make_chat_msg("assistant", &turn1.text, None),
                make_chat_msg("user", "Now summarize that in three short words.", None),
            ]
        };

        reset_vision_encode_calls();
        let turn2_warm = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            build_turn2_msgs(),
            multimodal_dflash2_config("messages-owner-2", 10, salt),
        )
        .expect("Turn 2 multimodal DFlash2 start with new owner");

        assert!(
            turn2_warm.cached_tokens >= 64,
            "Turn 2 with new owner must hit Turn 1's image-keyed StateStore anchor covering image+prompt (>= 64), got {}",
            turn2_warm.cached_tokens
        );
        assert_eq!(
            vision_encode_calls(),
            0,
            "Turn 2 must skip ViT completely when Turn 1's image is inside cached_tokens"
        );
        let t2_mtp_cycles = turn2_warm
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0);
        assert!(
            t2_mtp_cycles > 0,
            "Turn 2 multimodal state-hit turn must run DFlash2 (got mtp_cycles={t2_mtp_cycles})"
        );

        // Cold reference Turn 2 on an identical fresh model (empty cache -> guaranteed cold).
        let cold_inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut cold_sched = Inkling2SchedulerState::new(cold_inner).expect("cold scheduler");
        let (cold_tx, mut cold_rx) = mpsc::unbounded_channel();
        let cold_cfg = multimodal_dflash2_config("cold-owner", 10, salt);
        reset_vision_encode_calls();
        let turn2_cold = send_session_start(
            &mut cold_sched,
            &cold_tx,
            &mut cold_rx,
            build_turn2_msgs(),
            cold_cfg,
        )
        .expect("cold reference Turn 2");
        assert_eq!(turn2_cold.cached_tokens, 0);
        assert_eq!(vision_encode_calls(), 1);
        assert_eq!(
            turn2_warm.text, turn2_cold.text,
            "warm Turn 2 (StateStore hit + ViT skip + DFlash2) must match cold Turn 2 bit-exact"
        );
        assert_eq!(turn2_warm.num_tokens, turn2_cold.num_tokens);
        assert_eq!(turn2_warm.prompt_tokens, turn2_cold.prompt_tokens);
    }

    /// Cross-image and image-vs-text isolation:
    /// Same prompt tokens with different image bytes OR text-only lookup MUST NOT hit Turn 1's
    /// image-keyed `StateStore` anchor.
    #[test]
    fn multimodal_state_store_isolates_cross_image_and_image_vs_text() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::models::inkling2::vision::{reset_vision_encode_calls, vision_encode_calls};
        use mlx_core::tools::inkling::{CONTENT_IMAGE_ID, IMAGE_PAD_ID};

        let img_red = make_solid_png(32, 32, [255, 0, 0]);
        let img_blue = make_solid_png(32, 32, [0, 0, 255]);
        let salt = "mm-iso-salt";
        let prompt_text = "Identify the primary color of this exact 32x32 test patch in detail.";

        let inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel();

        // 1. Turn 1 with RED image.
        reset_vision_encode_calls();
        let t1_red = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            vec![
                make_chat_msg("user", "", Some(vec![img_red.clone()])),
                make_chat_msg("user", prompt_text, None),
            ],
            multimodal_dflash2_config("iso-red-1", 8, salt),
        )
        .expect("Turn 1 red");
        assert_eq!(vision_encode_calls(), 1);

        // Verify live image lineage & expanded token history before releasing owner.
        {
            let backend = &sched.inner;
            let expected_red_key =
                mlx_core::engine::compute_image_cache_key(std::slice::from_ref(&img_red));
            assert_eq!(backend.cached_image_key, Some(expected_red_key));
            let rt = backend.paged.as_ref().unwrap();
            let seq_id = rt.active_seq;
            let unique_pad_positions: std::collections::BTreeSet<u32> = rt
                .seq_image_lineage_positions(seq_id)
                .iter()
                .map(|&(pos, _)| pos)
                .collect();
            assert_eq!(
                unique_pad_positions.len(),
                16,
                "live image lineage must track all 16 IMAGE_PAD_ID positions"
            );

            let cached = backend.cached_token_history();
            let pad_count = cached.iter().filter(|&&t| t == IMAGE_PAD_ID).count();
            assert_eq!(
                pad_count, 16,
                "expanded history must contain 16 IMAGE_PAD_IDs"
            );
            assert!(
                cached.contains(&CONTENT_IMAGE_ID),
                "expanded history must keep <|content_image|>"
            );
        }

        let expanded_red_snapshot = sched.inner.cached_token_history().to_vec();

        // Dispose Turn 1 owner (keeping only StateStore + PrefixRegistry).
        send_release_cache_owner(&mut sched, &tx, &mut rx, "iso-red-1");

        // 2. Text-only StateStore lookup on the EXACT same expanded tokens MUST MISS!
        {
            let mut query_text = expanded_red_snapshot.clone();
            query_text.push(42);
            let rt = sched.inner.paged.as_ref().unwrap();
            let salt_u64 = mlx_core::engine::params::extract_chat_params(
                &multimodal_dflash2_config("probe", 4, salt),
            )
            .cache_salt;
            assert!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &query_text, salt_u64)
                    .is_none(),
                "text-only StateStore lookup MUST NOT hit RED image's anchor"
            );
        }

        // 3. Turn 2 with BLUE image (identical dimensions -> identical expanded token IDs!)
        //    and identical prompt/reply history MUST NOT hit RED image's anchor!
        let build_blue_turn2 = || {
            vec![
                make_chat_msg("user", "", Some(vec![img_blue.clone()])),
                make_chat_msg("user", prompt_text, None),
                make_chat_msg("assistant", &t1_red.text, None),
                make_chat_msg("user", "Confirm the color.", None),
            ]
        };

        reset_vision_encode_calls();
        let t2_blue = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            build_blue_turn2(),
            multimodal_dflash2_config("iso-blue-2", 8, salt),
        )
        .expect("Turn 2 blue");
        assert_eq!(
            t2_blue.cached_tokens, 0,
            "different image bytes with identical tokens MUST miss RED image's StateStore anchor"
        );
        assert_eq!(
            vision_encode_calls(),
            1,
            "BLUE image must run ViT because RED anchor was isolated"
        );

        // Cold reference for BLUE Turn 2 (empty fresh scheduler) must match t2_blue bit-exact.
        let cold_inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut cold_sched = Inkling2SchedulerState::new(cold_inner).expect("cold scheduler");
        let (cold_tx, mut cold_rx) = mpsc::unbounded_channel();
        let cold_cfg = multimodal_dflash2_config("cold-blue", 8, salt);
        let t2_blue_cold = send_session_start(
            &mut cold_sched,
            &cold_tx,
            &mut cold_rx,
            build_blue_turn2(),
            cold_cfg,
        )
        .expect("cold blue Turn 2");
        assert_eq!(t2_blue_cold.cached_tokens, 0);
        assert_eq!(t2_blue.text, t2_blue_cold.text);
    }

    /// Interleaved text subagent between Turn 1 and Turn 2:
    /// Turn 1 (image) -> dispose -> text subagent turn -> dispose -> Turn 2 (image, new owner)
    /// MUST STILL hit Turn 1's image-keyed `StateStore` anchor (`cached_tokens > 0`,
    /// `vision_encode_calls == 0`, `mtp_cycles > 0`, bit-exact with cold Turn 2).
    #[test]
    fn multimodal_state_store_survives_interleaved_text_subagent() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::models::inkling2::vision::{reset_vision_encode_calls, vision_encode_calls};

        let img_green = make_solid_png(32, 32, [20, 210, 40]);
        let salt = "mm-subagent-salt";
        let turn1_prompt =
            "Inspect this green calibration tile carefully and note details in full.";

        let inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel();

        // 1. Turn 1 multimodal + dispose
        reset_vision_encode_calls();
        let turn1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            vec![
                make_chat_msg("user", "", Some(vec![img_green.clone()])),
                make_chat_msg("user", turn1_prompt, None),
            ],
            multimodal_dflash2_config("mm-main-1", 10, salt),
        )
        .expect("Turn 1 green");
        assert_eq!(vision_encode_calls(), 1);
        send_release_cache_owner(&mut sched, &tx, &mut rx, "mm-main-1");

        // 2. Interleaved text-only subagent turn + dispose
        reset_vision_encode_calls();
        let sub = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            vec![make_chat_msg(
                "user",
                "Subagent task: list four prime numbers greater than twenty.",
                None,
            )],
            multimodal_dflash2_config("text-subagent", 8, salt),
        )
        .expect("interleaved text subagent");
        assert_eq!(sub.cached_tokens, 0);
        assert_eq!(vision_encode_calls(), 0);
        send_release_cache_owner(&mut sched, &tx, &mut rx, "text-subagent");

        // 3. Turn 2 multimodal with new owner MUST still hit Turn 1's image-keyed StateStore anchor!
        let build_turn2_msgs = || {
            vec![
                make_chat_msg("user", "", Some(vec![img_green.clone()])),
                make_chat_msg("user", turn1_prompt, None),
                make_chat_msg("assistant", &turn1.text, None),
                make_chat_msg("user", "What else stands out?", None),
            ]
        };

        reset_vision_encode_calls();
        let turn2 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            build_turn2_msgs(),
            multimodal_dflash2_config("mm-main-2", 10, salt),
        )
        .expect("Turn 2 after interleaved subagent");
        assert!(
            turn2.cached_tokens >= 64,
            "Turn 2 must still hit Turn 1's image-keyed anchor after interleaved text subagent, got {}",
            turn2.cached_tokens
        );
        assert_eq!(
            vision_encode_calls(),
            0,
            "Turn 2 must skip ViT after interleaved text subagent"
        );
        assert!(
            turn2
                .performance
                .as_ref()
                .and_then(|p| p.mtp_cycles)
                .unwrap_or(0)
                > 0,
            "Turn 2 must run DFlash2 after interleaved text subagent"
        );

        // Cold reference Turn 2 (empty fresh scheduler) must match bit-exact.
        let cold_inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut cold_sched = Inkling2SchedulerState::new(cold_inner).expect("cold scheduler");
        let (cold_tx, mut cold_rx) = mpsc::unbounded_channel();
        let cold_cfg = multimodal_dflash2_config("cold-sub", 10, salt);
        let turn2_cold = send_session_start(
            &mut cold_sched,
            &cold_tx,
            &mut cold_rx,
            build_turn2_msgs(),
            cold_cfg,
        )
        .expect("cold Turn 2");
        assert_eq!(turn2_cold.cached_tokens, 0);
        assert_eq!(turn2.text, turn2_cold.text);
        assert_eq!(turn2.num_tokens, turn2_cold.num_tokens);
    }

    /// Build a PNG with a valid 32x32 IHDR header (passes `probe_image_grid_bytes`) and a
    /// corrupted/truncated IDAT pixel stream (fails `preprocess_image_bytes` / `encode_image_bytes`).
    fn make_corrupt_body_png(width: u32, height: u32) -> Vec<u8> {
        let mut png = make_solid_png(width, height, [10, 200, 150]);
        // PNG signature (8 bytes) + IHDR chunk (4 len + 4 type + 13 data + 4 crc = 25 bytes) = 33 bytes.
        // Next chunk header is 4-byte length + 4-byte chunk type ("IDAT") at bytes 33..41.
        // Keep the chunk headers intact so `probe_image_grid_bytes` succeeds, and corrupt/truncate
        // the compressed IDAT payload starting at byte 42 so full pixel decode fails.
        assert!(png.len() > 50, "valid PNG must be larger than 50 bytes");
        png.truncate(48);
        for b in &mut png[42..] {
            *b ^= 0xA5;
        }
        png
    }

    /// Finding 1 regression: same-owner live image continuation with a changed `cache_salt`
    /// MUST NOT reuse the old-salt live KV (even with identical image lineage and token prefix),
    /// must NOT skip ViT when the new salt has no cache entry, and must succeed cleanly under
    /// the new salt without failing at finalize! Also verifies falling through to a pre-seeded
    /// `StateStore` anchor under the new salt.
    #[test]
    fn multimodal_same_owner_changed_cache_salt_isolates_live_cache_and_succeeds() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::models::inkling2::vision::{reset_vision_encode_calls, vision_encode_calls};

        let red_png = make_solid_png(32, 32, [220, 40, 30]);
        let prompt1 = "Inspect this red calibration square and describe its shading carefully.";

        let inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel();

        // 1. Turn 1 under salt-A on owner "salt-owner".
        reset_vision_encode_calls();
        let turn1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", prompt1, None),
            ],
            multimodal_dflash2_config("salt-owner", 8, "salt-A"),
        )
        .expect("Turn 1 under salt-A");
        assert_eq!(turn1.cached_tokens, 0);
        assert_eq!(vision_encode_calls(), 1);

        // Directly verify `can_live_continue_seq` enforces salt equality even on an exact
        // token+image-lineage extension of the live sequence!
        let seq_id = *sched.owner_sequences.get("salt-owner").expect("seq_id");
        let salt_a = mlx_core::engine::params::extract_chat_params(&multimodal_dflash2_config(
            "p", 4, "salt-A",
        ))
        .cache_salt;
        let salt_b = mlx_core::engine::params::extract_chat_params(&multimodal_dflash2_config(
            "p", 4, "salt-B",
        ))
        .cache_salt;
        assert_ne!(salt_a, salt_b);
        {
            let rt = sched.inner.paged.as_ref().unwrap();
            let mut ext = rt
                .coordinator
                .full_adapter()
                .request_tokens_for(seq_id)
                .unwrap()
                .to_vec();
            ext.push(42);
            let (key, pos) = rt.seq_image_lineage.get(&seq_id).unwrap();
            assert!(
                sched.inner.can_live_continue_seq(
                    seq_id,
                    &ext,
                    salt_a,
                    Some((*key, pos.as_slice()))
                ),
                "matching salt + image lineage + token extension must allow live continuation"
            );
            assert!(
                !sched.inner.can_live_continue_seq(
                    seq_id,
                    &ext,
                    salt_b,
                    Some((*key, pos.as_slice()))
                ),
                "changed cache_salt MUST reject live continuation BEFORE forward/finalize"
            );
        }

        // 2. Same-owner SessionContinue with CHANGED cache_salt ("salt-B"):
        //    must NOT reuse salt-A's live cache, must run ViT, and must succeed without finalize error!
        let build_turn2_msgs = || {
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", prompt1, None),
                make_chat_msg("assistant", &turn1.text, None),
                make_chat_msg("user", "Now repeat in one word.", None),
            ]
        };
        reset_vision_encode_calls();
        let turn2_salt_b = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            build_turn2_msgs(),
            multimodal_dflash2_config("salt-owner", 8, "salt-B"),
        )
        .expect("same-owner SessionContinue with changed cache_salt must succeed cleanly");
        assert_eq!(
            turn2_salt_b.cached_tokens, 0,
            "changed cache_salt must not reuse old-salt live KV or StateStore"
        );
        assert_eq!(
            vision_encode_calls(),
            1,
            "changed cache_salt with cold new domain must run ViT"
        );

        // Verify bit-exact match with a fresh cold run under salt-B.
        let cold_inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut cold_sched = Inkling2SchedulerState::new(cold_inner).expect("cold scheduler");
        let (cold_tx, mut cold_rx) = mpsc::unbounded_channel();
        let turn2_cold = send_session_start(
            &mut cold_sched,
            &cold_tx,
            &mut cold_rx,
            build_turn2_msgs(),
            multimodal_dflash2_config("cold-b", 8, "salt-B"),
        )
        .expect("cold Turn 2 salt-B");
        assert_eq!(turn2_salt_b.text, turn2_cold.text);
        assert_eq!(turn2_salt_b.num_tokens, turn2_cold.num_tokens);

        // 3. Now salt-B ALSO has a StateStore anchor (published by Turn 2).
        //    Switch owner "salt-owner" BACK to salt-A (which still has Turn 1's StateStore anchor!):
        //    must reject live continuation (bound to salt-B), fall through to step 2 (salt-A's
        //    StateStore anchor!), skip ViT, and succeed cleanly!
        let mut turn3_msgs = build_turn2_msgs();
        turn3_msgs.push(make_chat_msg("assistant", &turn2_salt_b.text, None));
        turn3_msgs.push(make_chat_msg("user", "Any final note?", None));
        reset_vision_encode_calls();
        let turn3_salt_a = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            turn3_msgs,
            multimodal_dflash2_config("salt-owner", 8, "salt-A"),
        )
        .expect("switching back to salt-A must fall through to salt-A StateStore cleanly");
        assert!(
            turn3_salt_a.cached_tokens >= 64,
            "switching back to salt-A must hit salt-A's StateStore anchor (>= 64), got {}",
            turn3_salt_a.cached_tokens
        );
        assert_eq!(
            vision_encode_calls(),
            0,
            "hitting salt-A's image-covering StateStore anchor must skip ViT"
        );
    }

    /// Finding 2 regression: when a live multimodal session exists and a subsequent turn carries
    /// an uncached suffix image whose header passes `probe_image_grid_bytes` but whose pixel body
    /// fails decode/ViT, the turn must fail BEFORE mutating `seq_id` or calling `abort_paged_turn`,
    /// leaving the established session's live KV, history, and image lineage 100% intact so a
    /// subsequent valid continuation succeeds without a fresh start!
    #[test]
    fn multimodal_corrupt_suffix_image_preserves_established_live_session() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::ChatBackend;
        use mlx_core::models::inkling2::vision::{
            preprocess_image_bytes, probe_image_grid_bytes, reset_vision_encode_calls,
            vision_encode_calls,
        };

        let red_png = make_solid_png(32, 32, [235, 30, 30]);
        let corrupt_png = make_corrupt_body_png(32, 32);
        let salt = "mm-corrupt-suffix-salt";
        let prompt1 = "Examine this red calibration tile carefully and record its color.";

        let inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        // Confirm our fixture triggers the exact bug shape: header probe passes, full decode fails.
        let vcfg = inner.vision_encoder.as_ref().unwrap().config.clone();
        assert_eq!(
            probe_image_grid_bytes(&corrupt_png, &vcfg).expect("corrupt PNG header must probe ok"),
            (4, 4)
        );
        assert!(
            preprocess_image_bytes(&corrupt_png, &vcfg).is_err(),
            "corrupt PNG pixel body must fail full decode"
        );

        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel();

        // Ownerless session (cache_owner_id: None) keeps live `seq_id = 0` across Start/Continue.
        let make_ownerless_cfg = |max_tokens: i32| {
            let mut cfg = multimodal_dflash2_config("unused", max_tokens, salt);
            cfg.cache_owner_id = None;
            cfg
        };

        // 1. Establish live multimodal session on Turn 1 with valid `red_png`.
        reset_vision_encode_calls();
        let turn1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", prompt1, None),
            ],
            make_ownerless_cfg(8),
        )
        .expect("Turn 1 valid multimodal start");
        assert_eq!(vision_encode_calls(), 1);

        let history_before = sched.inner.cached_token_history().to_vec();
        let image_key_before = sched.inner.cached_image_key;
        let (seq_id, live_len_before, lineage_before) = {
            let rt = sched.inner.paged.as_ref().unwrap();
            let seq = rt.active_seq;
            assert!(rt.coordinator.is_live_all(seq));
            (
                seq,
                rt.coordinator.request_token_count_all(seq).unwrap(),
                rt.seq_image_lineage.get(&seq).cloned(),
            )
        };
        assert!(!history_before.is_empty());
        assert!(image_key_before.is_some());
        assert!(lineage_before.is_some());

        // 2. Continuation carrying valid cached `red_png` + corrupt-body suffix image:
        //    must return Err WITHOUT mutating `seq_id` or wiping the established session!
        reset_vision_encode_calls();
        let corrupt_res = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", prompt1, None),
                make_chat_msg("assistant", &turn1.text, None),
                make_chat_msg(
                    "user",
                    "Compare with this second tile.",
                    Some(vec![corrupt_png]),
                ),
            ],
            make_ownerless_cfg(8),
        );
        assert!(
            corrupt_res.is_err(),
            "corrupt-body suffix image must fail the turn"
        );
        assert_eq!(
            vision_encode_calls(),
            0,
            "cached prefix image must NOT be re-encoded and corrupt suffix fails before ViT"
        );

        // Verify the established live session survived 100% intact!
        assert_eq!(
            sched.inner.cached_token_history(),
            history_before.as_slice(),
            "failed suffix image must NOT wipe cached_token_history"
        );
        assert_eq!(
            sched.inner.cached_image_key, image_key_before,
            "failed suffix image must NOT wipe cached_image_key"
        );
        {
            let rt = sched.inner.paged.as_ref().unwrap();
            assert!(
                rt.coordinator.is_live_all(seq_id),
                "failed suffix image must NOT release live KV sequence"
            );
            assert_eq!(
                rt.coordinator.request_token_count_all(seq_id).unwrap(),
                live_len_before,
                "failed suffix image must NOT alter live token count"
            );
            assert_eq!(
                rt.seq_image_lineage.get(&seq_id),
                lineage_before.as_ref(),
                "failed suffix image must NOT wipe seq_image_lineage"
            );
            assert!(rt.pending_multimodal.is_none());
        }

        // 3. Subsequent valid SessionContinue MUST succeed on the preserved session with zero ViT!
        reset_vision_encode_calls();
        let turn3 = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            vec![
                make_chat_msg("user", "", Some(vec![red_png])),
                make_chat_msg("user", prompt1, None),
                make_chat_msg("assistant", &turn1.text, None),
                make_chat_msg("user", "Summarize the color briefly.", None),
            ],
            make_ownerless_cfg(8),
        )
        .expect("valid SessionContinue after failed suffix image must succeed without fresh start");
        assert!(
            turn3.cached_tokens >= 64,
            "preserved session must still hit cached prefix (>= 64), got {}",
            turn3.cached_tokens
        );
        assert_eq!(
            vision_encode_calls(),
            0,
            "subsequent valid continuation must skip ViT"
        );
    }

    /// Finding 3 regression: when a RAM/SSD image-covering `StateStore` anchor exists WITHOUT a
    /// `PackedDraftWindow` (or when optional DFlash2 draft-window restore fails) and a short
    /// continuation arrives (`suffix_len < sliding_window`), `prime_dspark_prefix_state` MUST
    /// preserve the restored target KV + ShortConv frontier (`cached_tokens > 0`), MUST NOT
    /// re-run ViT (`vision_encode_calls == 0`), and MUST decode cleanly via AR fallback with
    /// bit-exact output matching a cold run!
    #[test]
    fn multimodal_missing_or_failed_draft_window_preserves_target_prefix_skips_vit_and_decodes_ar()
    {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::models::inkling2::vision::{reset_vision_encode_calls, vision_encode_calls};

        struct KvRestoreFailGuard;
        impl Drop for KvRestoreFailGuard {
            fn drop(&mut self) {
                super::FAIL_DRAFT_KV_RESTORE_SEQ.with(|c| c.set(None));
                super::DRAFT_KV_RESTORE_INJECTED_COUNT.with(|c| c.set(0));
            }
        }
        let _guard = KvRestoreFailGuard;

        let red_png = make_solid_png(32, 32, [210, 50, 25]);
        let salt = "mm-f3-nodw-salt";
        let prompt1 = "Describe the color and texture shown in this 32x32 calibration tile.";

        // Large draft_sliding_window = 128 guarantees Turn 2's short suffix satisfies
        // `suffix_len < sliding_window`.
        let mut inner = build_synthetic_multimodal_dflash2_inner(512, 128);
        // Temporarily stash DFlash2 during Turn 1 so Turn 1 runs AR and publishes an
        // image-covering StateStore anchor WITHOUT any PackedDraftWindow!
        let stashed_dflash2 = inner.dflash2.take().expect("dflash2");
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel();

        reset_vision_encode_calls();
        let turn1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", prompt1, None),
            ],
            multimodal_dflash2_config("f3-seed-ar", 8, salt),
        )
        .expect("Turn 1 AR seed");
        assert_eq!(vision_encode_calls(), 1);
        send_release_cache_owner(&mut sched, &tx, &mut rx, "f3-seed-ar");
        // Confirm the published StateStore anchor has NO draft window.
        assert!(
            sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .entries()
                .any(|e| e.ram().is_some_and(|a| a.draft_window.is_none())),
            "AR seed must publish an image-covering anchor without a PackedDraftWindow"
        );

        // Re-attach DFlash2 before Turn 2 (short continuation with `suffix_len < 128`).
        sched.inner.dflash2 = Some(stashed_dflash2);

        let build_turn2_msgs = || {
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", prompt1, None),
                make_chat_msg("assistant", &turn1.text, None),
                make_chat_msg("user", "Short reply.", None),
            ]
        };

        // 3A. Anchor missing draft_window -> must keep target prefix, skip ViT, decode AR cleanly!
        reset_vision_encode_calls();
        let turn2_nodw = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            build_turn2_msgs(),
            multimodal_dflash2_config("f3-turn2-nodw", 10, salt),
        )
        .expect("Turn 2 on image anchor without draft window must succeed via AR fallback");
        assert!(
            turn2_nodw.cached_tokens >= 64,
            "missing draft window must preserve image-covering target prefix (>= 64), got {}",
            turn2_nodw.cached_tokens
        );
        assert_eq!(
            vision_encode_calls(),
            0,
            "missing draft window must NOT force ViT to rerun"
        );
        assert_eq!(
            turn2_nodw
                .performance
                .as_ref()
                .and_then(|p| p.mtp_cycles)
                .unwrap_or(0),
            0,
            "missing draft window fallback must decode cleanly via AR (mtp_cycles == 0)"
        );

        // Cold reference Turn 2 (fresh model with DFlash2 enabled) must match bit-exact.
        let cold_inner = build_synthetic_multimodal_dflash2_inner(512, 128);
        let mut cold_sched = Inkling2SchedulerState::new(cold_inner).expect("cold scheduler");
        let (cold_tx, mut cold_rx) = mpsc::unbounded_channel();
        let turn2_cold = send_session_start(
            &mut cold_sched,
            &cold_tx,
            &mut cold_rx,
            build_turn2_msgs(),
            multimodal_dflash2_config("f3-cold", 10, salt),
        )
        .expect("cold Turn 2");
        assert_eq!(turn2_cold.cached_tokens, 0);
        assert_eq!(turn2_nodw.text, turn2_cold.text);
        assert_eq!(turn2_nodw.num_tokens, turn2_cold.num_tokens);

        // 3B. Anchor WITH a draft window whose optional restore FAILS (`FAIL_DRAFT_KV_RESTORE_SEQ`)
        //     must ALSO preserve target prefix, skip ViT, and decode cleanly via AR!
        let inner_b = build_synthetic_multimodal_dflash2_inner(512, 128);
        let mut sched_b = Inkling2SchedulerState::new(inner_b).expect("scheduler_b");
        let (tx_b, mut rx_b) = mpsc::unbounded_channel();
        let _seed_b = send_session_start(
            &mut sched_b,
            &tx_b,
            &mut rx_b,
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", prompt1, None),
            ],
            multimodal_dflash2_config("f3-seed-dw", 8, salt),
        )
        .expect("Turn 1 DFlash2 seed");
        let seed_b_seq = *sched_b
            .owner_sequences
            .get("f3-seed-dw")
            .expect("seed_b_seq");
        send_release_cache_owner(&mut sched_b, &tx_b, &mut rx_b, "f3-seed-dw");

        let expected_inj_seq = seed_b_seq + 1;
        super::DRAFT_KV_RESTORE_INJECTED_COUNT.with(|c| c.set(0));
        super::FAIL_DRAFT_KV_RESTORE_SEQ.with(|c| c.set(Some(expected_inj_seq)));
        reset_vision_encode_calls();
        let turn2_inj = send_session_start(
            &mut sched_b,
            &tx_b,
            &mut rx_b,
            build_turn2_msgs(),
            multimodal_dflash2_config("f3-turn2-inj", 10, salt),
        )
        .expect("Turn 2 with injected draft-window restore failure must fall back cleanly to AR");
        super::FAIL_DRAFT_KV_RESTORE_SEQ.with(|c| c.set(None));
        assert_eq!(
            super::DRAFT_KV_RESTORE_INJECTED_COUNT.with(|c| c.get()),
            1,
            "injected draft-window failure must have fired"
        );
        assert!(
            turn2_inj.cached_tokens >= 64,
            "failed optional draft-window restore must preserve image-covering target prefix (>= 64), got {}",
            turn2_inj.cached_tokens
        );
        assert_eq!(
            vision_encode_calls(),
            0,
            "failed optional draft-window restore must NOT force ViT to rerun"
        );
        assert_eq!(turn2_inj.text, turn2_cold.text);
        assert_eq!(turn2_inj.num_tokens, turn2_cold.num_tokens);
    }

    /// Finding 4 regression: end-to-end `ChatCmd::SessionContinue` on an Inkling2 multimodal
    /// session through the real `Inkling2SchedulerState` + `handle_chat_cmd` path:
    /// - Matching image continuation hits cached prefix, skips ViT (`vision_encode_calls == 0`),
    ///   speculates with DFlash2, and matches cold Turn 2 bit-exact.
    /// - Historical image divergence falls back cleanly to full-media replay (`cached_tokens == 0`,
    ///   `vision_encode_calls == 1`) matching cold replay bit-exact.
    /// - Supplying a new image on the pending continuation message is rejected cleanly.
    #[test]
    fn multimodal_session_continue_e2e_skips_vit_and_replays_on_divergence() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::models::inkling2::vision::{reset_vision_encode_calls, vision_encode_calls};

        let red_png = make_solid_png(32, 32, [240, 20, 20]);
        let blue_png = make_solid_png(32, 32, [20, 20, 240]);
        let salt = "mm-cont-e2e-salt";
        let prompt1 = "Inspect this calibration patch and describe its exact color in detail.";

        let inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel();

        // 1. SessionStart with red_png.
        reset_vision_encode_calls();
        let turn1 = send_session_start(
            &mut sched,
            &tx,
            &mut rx,
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", prompt1, None),
            ],
            multimodal_dflash2_config("cont-owner", 8, salt),
        )
        .expect("Turn 1 SessionStart");
        assert_eq!(turn1.cached_tokens, 0);
        assert_eq!(vision_encode_calls(), 1);

        // 2. Real ChatCmd::SessionContinue with matching history + red_png:
        //    must hit cached image prefix, skip ViT completely, speculate, and match cold!
        let build_red_cont = || {
            vec![
                make_chat_msg("user", "", Some(vec![red_png.clone()])),
                make_chat_msg("user", prompt1, None),
                make_chat_msg("assistant", &turn1.text, None),
                make_chat_msg("user", "Now state that color in two words.", None),
            ]
        };
        reset_vision_encode_calls();
        let turn2_hit = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            build_red_cont(),
            multimodal_dflash2_config("cont-owner", 10, salt),
        )
        .expect("Turn 2 SessionContinue hit");
        assert!(
            turn2_hit.cached_tokens >= 64,
            "SessionContinue must reuse image-covering prefix (>= 64), got {}",
            turn2_hit.cached_tokens
        );
        assert_eq!(
            vision_encode_calls(),
            0,
            "SessionContinue must skip ViT when cached prefix covers historical image"
        );
        assert!(
            turn2_hit
                .performance
                .as_ref()
                .and_then(|p| p.mtp_cycles)
                .unwrap_or(0)
                > 0,
            "SessionContinue on DFlash2 must speculate"
        );

        let cold_inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut cold_sched = Inkling2SchedulerState::new(cold_inner).expect("cold scheduler");
        let (cold_tx, mut cold_rx) = mpsc::unbounded_channel();
        let turn2_cold = send_session_start(
            &mut cold_sched,
            &cold_tx,
            &mut cold_rx,
            build_red_cont(),
            multimodal_dflash2_config("cold-red", 10, salt),
        )
        .expect("cold red Turn 2");
        assert_eq!(turn2_hit.text, turn2_cold.text);
        assert_eq!(turn2_hit.num_tokens, turn2_cold.num_tokens);

        // 3. Real ChatCmd::SessionContinue with DIVERGENT historical image (red_png -> blue_png):
        //    must fall back to full-media replay (cached_tokens == 0, ViT runs once) and match cold!
        let build_blue_div = || {
            vec![
                make_chat_msg("user", "", Some(vec![blue_png.clone()])),
                make_chat_msg("user", prompt1, None),
                make_chat_msg("assistant", &turn1.text, None),
                make_chat_msg("user", "Now state that color in two words.", None),
            ]
        };
        reset_vision_encode_calls();
        let turn3_div = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            build_blue_div(),
            multimodal_dflash2_config("cont-owner", 10, salt),
        )
        .expect("Turn 3 SessionContinue divergence replay");
        assert_eq!(
            turn3_div.cached_tokens, 0,
            "divergent historical image on SessionContinue must cold-replay"
        );
        assert_eq!(
            vision_encode_calls(),
            1,
            "divergent historical image on SessionContinue must re-encode blue_png via ViT"
        );

        let cold_blue_inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let mut cold_blue_sched =
            Inkling2SchedulerState::new(cold_blue_inner).expect("cold blue scheduler");
        let (cold_blue_tx, mut cold_blue_rx) = mpsc::unbounded_channel();
        let turn3_cold = send_session_start(
            &mut cold_blue_sched,
            &cold_blue_tx,
            &mut cold_blue_rx,
            build_blue_div(),
            multimodal_dflash2_config("cold-blue", 10, salt),
        )
        .expect("cold blue replay");
        assert_eq!(turn3_div.text, turn3_cold.text);
        assert_eq!(turn3_div.num_tokens, turn3_cold.num_tokens);

        // 4. Pending new image on SessionContinue's last message is rejected cleanly.
        let mut with_pending_img = build_blue_div();
        with_pending_img.push(make_chat_msg("assistant", &turn3_div.text, None));
        with_pending_img.push(make_chat_msg(
            "user",
            "New image on continue",
            Some(vec![red_png]),
        ));
        let err = send_session_continue(
            &mut sched,
            &tx,
            &mut rx,
            with_pending_img,
            multimodal_dflash2_config("cont-owner", 8, salt),
        )
        .expect_err("SessionContinue must reject new image on pending message");
        assert!(
            err.reason
                .contains(mlx_core::engine::cache::IMAGE_CHANGE_RESTART_PREFIX),
            "expected restart prefix error, got: {}",
            err.reason
        );
    }

    /// Round-2 Finding 1 regression: when a live sequence holds image A's Global KV at exact
    /// block-aligned depth `D` and switches to same-sized image B (same `cache_salt`, identical
    /// expanded token IDs) whose `StateStore` anchor exists at depth `D`, `install_state_hit_sync`
    /// MUST release image A's stale live block table BEFORE calling
    /// `prepare_turn_per_block_booking_hit_only` so Group 0 attaches image B's Global KV (NEVER
    /// mixing image A's Global KV with image B's SWA + ShortConv!), producing bit-exact output
    /// matching fresh cold image B.
    #[test]
    fn multimodal_state_store_switch_same_size_image_never_mixes_global_kv_with_shortconv() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::array::MxArray;
        use mlx_core::engine::backend::PagedBackend;
        use mlx_core::models::inkling2::vision::{
            expand_image_tokens_with_spans, probe_image_grid_bytes,
        };
        use mlx_core::stream::Stream;
        use mlx_core::tools::inkling::{CONTENT_IMAGE_ID, IMAGE_PAD_ID};

        let img_a = make_solid_png(32, 32, [255, 0, 0]);
        let img_b = make_solid_png(32, 32, [0, 0, 255]);
        let salt = 0x5A17_A0B1u64;

        // Build a 64-token (exact 2 * block_size) prompt carrying 16 IMAGE_PAD_ID tokens + suffix.
        let mut inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let vcfg = inner.vision_encoder.as_ref().unwrap().config.clone();
        let (gr, gc) = probe_image_grid_bytes(&img_a, &vcfg).unwrap();
        assert_eq!((gr, gc), (4, 4));
        assert_eq!(probe_image_grid_bytes(&img_b, &vcfg).unwrap(), (4, 4));

        // Raw prompt: 4 prefix tokens + CONTENT_IMAGE_ID + 43 tail tokens = 48 tokens ->
        // expanded with 16 IMAGE_PAD_IDs = EXACTLY 64 tokens (2 full blocks)!
        let mut raw_64 = vec![10u32, 11, 12, 13, CONTENT_IMAGE_ID];
        raw_64.extend(20u32..63u32);
        let (expanded_64, spans_64) = expand_image_tokens_with_spans(&raw_64, &[16]).unwrap();
        assert_eq!(expanded_64.len(), 64);

        let mut expanded_72 = expanded_64.clone();
        expanded_72.extend(70u32..78u32);

        let (key_a, digests_a) =
            mlx_core::engine::compute_image_cache_keys(std::slice::from_ref(&img_a));
        let (key_b, digests_b) =
            mlx_core::engine::compute_image_cache_keys(std::slice::from_ref(&img_b));
        let pos_a = mlx_core::engine::map_expanded_image_token_positions(
            &expanded_64,
            IMAGE_PAD_ID,
            &[16],
            &digests_a,
        )
        .unwrap();
        let pos_b = mlx_core::engine::map_expanded_image_token_positions(
            &expanded_64,
            IMAGE_PAD_ID,
            &[16],
            &digests_b,
        )
        .unwrap();
        let bs = inner.paged.as_ref().unwrap().coordinator.block_size();
        let extra_a_64 = mlx_core::engine::build_paged_extra_keys(64, bs, &pos_a);
        let extra_b_72 = mlx_core::engine::build_paged_extra_keys(72, bs, &pos_b);

        let emb_a = {
            let (e, _, _) = inner
                .vision_encoder
                .as_ref()
                .unwrap()
                .encode_image_bytes(&img_a)
                .unwrap();
            MxArray::eval_arrays_with_context(&[&e], "test_emb_a").unwrap();
            e
        };
        let emb_b = {
            let (e, _, _) = inner
                .vision_encoder
                .as_ref()
                .unwrap()
                .encode_image_bytes(&img_b)
                .unwrap();
            MxArray::eval_arrays_with_context(&[&e], "test_emb_b").unwrap();
            e
        };
        let gen_stream = Stream::generation();

        // 1. Seed seq 1 with Image A at exact live length 64 (finalized & kept live!).
        let seq_a = 1u32;
        let p_a = inner
            .prepare_prefix_sync_with_extra_keys(
                seq_a,
                &expanded_64,
                true,
                salt,
                Some((key_a, &pos_a)),
                &extra_a_64,
            )
            .expect("cold Image A on seq 1");
        assert_eq!(p_a.effective_cached_prefix_len, 0);
        let _ = inner
            .paged_prefill_sequence_with_taps_and_prefix(
                seq_a,
                &expanded_64,
                Some(&emb_a),
                &[],
                Some(&p_a),
                None,
            )
            .expect("prefill Image A");
        inner.finalize_paged_turn(true, salt);
        let seq_a_global_blocks: Vec<u32> = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .block_table_for(seq_a)
            .unwrap()
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(seq_a_global_blocks.len(), 2);

        // 2. Seed seq 2 with same-sized Image B on `expanded_72` under the SAME `cache_salt`,
        //    publishing Image B's StateStore anchor at exact depth 64!
        let seq_b = 2u32;
        let p_b = inner
            .prepare_prefix_sync_with_extra_keys(
                seq_b,
                &expanded_72,
                true,
                salt,
                Some((key_b, &pos_b)),
                &extra_b_72,
            )
            .expect("cold Image B on seq 2");
        assert_eq!(p_b.effective_cached_prefix_len, 0);
        let logits_cold_b = inner
            .paged_prefill_sequence_with_taps_and_prefix(
                seq_b,
                &expanded_72,
                Some(&emb_b),
                &[],
                Some(&p_b),
                None,
            )
            .expect("prefill Image B")
            .0;
        MxArray::eval_arrays_with_context(&[&logits_cold_b], "test_cold_b_logits").unwrap();
        let cold_b_vals = logits_cold_b.to_float32().unwrap().to_vec();
        inner.finalize_paged_turn(true, salt);
        let seq_b_global_blocks: Vec<u32> = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .block_table_for(seq_b)
            .unwrap()
            .blocks()
            .iter()
            .take(2)
            .map(|b| b.block_id)
            .collect();
        assert_ne!(
            seq_a_global_blocks, seq_b_global_blocks,
            "Image A and Image B must occupy distinct Global KV blocks"
        );

        // Also compute cold Image A logits on `expanded_72` to prove Image A != Image B.
        let mut cold_a_inner = build_synthetic_multimodal_dflash2_inner(512, 16);
        let p_cold_a = cold_a_inner
            .prepare_prefix_sync_with_extra_keys(
                10,
                &expanded_72,
                false,
                salt,
                Some((key_a, &pos_a)),
                &extra_a_64,
            )
            .unwrap();
        let logits_cold_a = cold_a_inner
            .paged_prefill_sequence_with_taps_and_prefix(
                10,
                &expanded_72,
                Some(&emb_a),
                &[],
                Some(&p_cold_a),
                None,
            )
            .unwrap()
            .0;
        MxArray::eval_arrays_with_context(&[&logits_cold_a], "test_cold_a_logits").unwrap();
        let cold_a_vals = logits_cold_a.to_float32().unwrap().to_vec();
        let ab_max_diff = cold_a_vals
            .iter()
            .zip(&cold_b_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            ab_max_diff > 1e-3,
            "distinct RGB images must produce distinct target logits (diff={ab_max_diff})"
        );

        // 3. Now switch LIVE seq 1 (still holding Image A's 64-token live block table!) to
        //    Image B on `expanded_72` under the SAME `cache_salt`:
        //    - Step 1 rejects live continuation (key_a != key_b)
        //    - Step 2 hits Image B's StateStore anchor at depth 64
        //    - `install_state_hit_sync` MUST release seq 1's Image A live blocks BEFORE attaching
        //      Image B's Global blocks!
        let _ = (spans_64, gen_stream);
        let p_switch = inner
            .prepare_prefix_sync_with_extra_keys(
                seq_a,
                &expanded_72,
                true,
                salt,
                Some((key_b, &pos_b)),
                &extra_b_72,
            )
            .expect("switch seq 1 from Image A to Image B via StateStore");
        assert!(
            !p_switch.live_continuation,
            "switching images must NOT take live continuation"
        );
        assert_eq!(
            p_switch.effective_cached_prefix_len, 64,
            "switching to Image B must hit Image B's 64-token StateStore anchor"
        );
        let switched_global_blocks: Vec<u32> = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .block_table_for(seq_a)
            .unwrap()
            .blocks()
            .iter()
            .take(2)
            .map(|b| b.block_id)
            .collect();
        assert_eq!(
            switched_global_blocks, seq_b_global_blocks,
            "switched seq 1 MUST attach Image B's Global KV blocks, NOT keep Image A's live Global KV blocks!"
        );

        // Prefill suffix [64..72) on seq 1 and verify logits match cold Image B bit-exact!
        let logits_switched = inner
            .paged_prefill_sequence_with_taps_and_prefix(
                seq_a,
                &expanded_72[64..],
                None,
                &[],
                Some(&p_switch),
                None,
            )
            .expect("prefill suffix on switched seq 1")
            .0;
        MxArray::eval_arrays_with_context(&[&logits_switched], "test_switched_logits").unwrap();
        let switched_vals = logits_switched.to_float32().unwrap().to_vec();
        let max_err = switched_vals
            .iter()
            .zip(&cold_b_vals)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "switched Image A -> Image B logits must match cold Image B (max_err={max_err}, ab_diff={ab_max_diff})"
        );
        let argmax_switched = switched_vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let argmax_cold_b = cold_b_vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(
            argmax_switched, argmax_cold_b,
            "switched Image A -> Image B next token must match cold Image B bit-exact"
        );
    }

    /// Round-2 Finding 3 regression: in draftless / AR-fallback mode (`dspark_ar_fallback_seqs`
    /// or after `enter_ar_fallback`), `Inkling2DsparkStepper::reserve_cycle_lookahead` MUST
    /// return `Ok(true)` immediately without reserving unused speculative lookahead or evicting
    /// unrelated idle owners under tight pool capacity.
    #[test]
    fn dspark_ar_fallback_reserve_cycle_lookahead_does_not_evict_idle_owner() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::engine::backend::{DsparkBackend, DsparkStepper};
        use mlx_core::models::qwen3_5::dflash2::DFLASH2_DRAFT_PROPOSALS;

        // 2-block (64-token) Global pool:
        // - Idle seq 1 holds block 0 (32 tokens, finalized live with turn-end stamp)
        // - Active seq 2 holds block 1 at 31 tokens (1 free slot left in block 1, 0 free blocks)
        // Reserving 8 speculative lookahead rows would cross into a 2nd block for seq 2 and
        // evict idle seq 1; draftless AR fallback writes only 1 row (fits in slot 31) and must
        // NOT call `reserve_lookahead_exclusive` or evict seq 1!
        let mut inner = build_synthetic_dflash2_inner(64, None);
        let cfg = inner.config.clone();
        let seq_idle = 1u32;
        let seq_active = 2u32;
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.exclusive_turn_active = true;
            rt.reset_sequence(seq_idle, &cfg).unwrap();
            let idle_toks: Vec<u32> = (10..42).collect();
            rt.coordinator
                .record_tokens_all(seq_idle, &idle_toks)
                .unwrap();
            rt.coordinator
                .finalize_keep_live_all(seq_idle, &[], 0x1111)
                .unwrap();

            rt.active_seq = seq_active;
            rt.reset_sequence(seq_active, &cfg).unwrap();
            let active_toks: Vec<u32> = (50..81).collect(); // 31 tokens -> 1 slot left in block 1
            rt.coordinator
                .record_tokens_all(seq_active, &active_toks)
                .unwrap();
            let tel = rt.coordinator.full_adapter().block_telemetry().unwrap();
            assert_eq!(tel.max_total_blocks, 2);
            assert_eq!(tel.free_blocks, 0, "pool must have 0 free blocks");
            assert!(rt.coordinator.is_live_all(seq_idle));

            // Mark seq_active as entering draftless AR fallback (no draft context).
            rt.dspark_ar_fallback_seqs.insert(seq_active);
        }

        // 1. Draftless AR fallback stepper: `reserve_cycle_lookahead(8)` must succeed without
        //    evicting idle seq 1!
        {
            let mut stepper = inner
                .begin_dspark_decode(DFLASH2_DRAFT_PROPOSALS)
                .expect("begin_dspark_decode in draftless AR fallback");
            assert!(
                !stepper.supports_adaptive_ar_fallback(),
                "already-in-AR-fallback stepper must not start break-even calibration"
            );
            assert!(
                stepper
                    .reserve_cycle_lookahead(DFLASH2_DRAFT_PROPOSALS + 1)
                    .expect("reserve_cycle_lookahead in AR fallback"),
                "draftless AR fallback reserve_cycle_lookahead must return Ok(true)"
            );
            stepper.finish().expect("finish AR fallback stepper");
        }
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .is_live_all(seq_idle),
            "draftless AR fallback reserve_cycle_lookahead MUST NOT evict idle seq 1!"
        );

        // 2. Contrast check: a real speculative reservation of 8 lookahead rows on the exact
        //    same tight pool WOULD reclaim idle seq 1, proving the test pool was genuinely tight!
        assert!(
            inner
                .reserve_lookahead_exclusive(seq_active, DFLASH2_DRAFT_PROPOSALS + 1)
                .expect("speculative reserve_lookahead_exclusive"),
            "speculative lookahead must succeed by reclaiming idle seq 1"
        );
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .is_live_all(seq_idle),
            "speculative lookahead on tight 2-block pool must reclaim idle seq 1"
        );
    }

    #[test]
    fn claim_step_rows_only_reclaims_idle_swa_owner_for_mandatory_linear_lookahead() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration, Scope};
        use mlx_core::engine::governor::ledger::{
            ClaimClass, ClaimRank, ClaimSpec, FreeOutcome, Need, NeedTiming, ReachClass,
        };
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::engine::scheduler::{StepKind, StepPlan, StepRow};
        use mlx_core::models::inkling2::Inkling2Inner;
        use mlx_core::models::inkling2::dflash2::Inkling2VerifyTreeMode;
        use mlx_core::models::inkling2::sampled_tree::TEST_SAMPLED_TREE_OVERRIDE;
        use mlx_core::transformer::paged_kv_cache_adapter::PoolAdmission;

        struct SampledTreeOverrideGuard(Option<bool>);
        impl Drop for SampledTreeOverrideGuard {
            fn drop(&mut self) {
                TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        let _sampled_guard = SampledTreeOverrideGuard(
            TEST_SAMPLED_TREE_OVERRIDE.with(|cell| cell.replace(Some(true))),
        );

        let inner = build_synthetic_dflash2_inner_with_window(256, Some(20), 64, 2);
        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();
        let (reply, _done_rx) = tokio::sync::oneshot::channel();
        let sampled_cfg = ChatConfig {
            max_new_tokens: Some(32),
            temperature: Some(1.0),
            top_p: Some(1.0),
            top_k: Some(16),
            min_p: Some(0.0),
            repetition_penalty: Some(1.0),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            enable_mtp: Some(true),
            mtp_depth: Some(7),
            reasoning_effort: Some("none".to_string()),
            reuse_cache: Some(true),
            cache_salt: Some("swa-mandatory-only".to_string()),
            cache_owner_id: Some("active".to_string()),
            ..ChatConfig::default()
        };
        tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::SessionStart {
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            }],
            config: sampled_cfg,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })))
        .expect("send SessionStart");

        let _ = sched.drive(&mut rx);
        let seq_active = *sched
            .owner_sequences
            .get("active")
            .expect("active owner seq");
        {
            let lane = sched
                .inner
                .scheduled_dspark
                .seq_lanes
                .get_mut(&seq_active)
                .expect("active DFlash2 lane");
            lane.tree_policy.mode = Inkling2VerifyTreeMode::Auto;
            lane.tree_policy.max_tree_rows = 16;
            lane.tree_policy.fixed_rows = None;
        }

        // Align `seq_active` to `cur % 32 == 24`: an 8-row mandatory wave fits in block 0
        // (`24 + 8 = 32`), while optional 16-row tree widening needs +1 block in both groups.
        let target_cur_24 = {
            let rt = sched.inner.paged.as_mut().unwrap();
            let cur = rt.coordinator.request_token_count_all(seq_active).unwrap();
            let pad = if cur % 32 <= 24 {
                24 - (cur % 32)
            } else {
                32 - (cur % 32) + 24
            };
            if pad > 0 {
                let pad_toks = vec![21u32; pad as usize];
                rt.coordinator
                    .record_tokens_all(seq_active, &pad_toks)
                    .unwrap();
            }
            let aligned = rt.coordinator.request_token_count_all(seq_active).unwrap();
            assert_eq!(aligned % 32, 24);
            aligned
        };

        // 1. Saturate every remaining free SWA block with finalized idle owner(s).
        let mut idle_seqs = Vec::new();
        {
            let rt = sched.inner.paged.as_mut().unwrap();
            let mut next_idle = 940u32;
            loop {
                let swa_free = rt
                    .coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks;
                if swa_free == 0 {
                    break;
                }
                let idle_toks = vec![25u32 + (next_idle - 940) % 90; 32];
                rt.coordinator.reset_scheduled_request(next_idle).unwrap();
                rt.coordinator
                    .record_tokens_all(next_idle, &idle_toks)
                    .unwrap();
                rt.coordinator
                    .finalize_keep_live_all(next_idle, &[], 0xF00D + u64::from(next_idle))
                    .unwrap();
                idle_seqs.push(next_idle);
                next_idle += 1;
            }
            assert!(!idle_seqs.is_empty());

            // 2. Drain Group 0 down to exactly 1 physically free block (the rest evictable)
            //    without touching SWA, and attach a real Governor holding that 1 free page for
            //    a higher-ranked waiter.
            let full_gid = rt.coordinator.full_group_id();
            let g0 = rt.coordinator.adapter_mut(full_gid).unwrap();
            g0.set_growth_hold(true);
            let mut next_g0_seq = 960u32;
            let pfx: Vec<u32> = (10u32..42).collect();
            loop {
                let free0 = g0.block_telemetry().unwrap().free_blocks;
                if free0 <= 1 {
                    break;
                }
                let salt = 0x6060u64 + u64::from(next_g0_seq);
                g0.begin_request(next_g0_seq).unwrap();
                g0.record_tokens(&pfx).unwrap();
                let reg = g0
                    .register_full_blocks_for_reuse_for(next_g0_seq, &[], salt, false)
                    .unwrap();
                assert!(reg >= 1);
                g0.release_request_for(next_g0_seq).unwrap();
                next_g0_seq += 1;
                assert!(next_g0_seq < 990, "Group 0 did not drain to 1 free block");
            }
            g0.activate_request(seq_active).unwrap();
            assert_eq!(g0.block_telemetry().unwrap().free_blocks, 1);
            let swa_tel = rt
                .coordinator
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap();
            assert_eq!(swa_tel.free_blocks, 0);
            assert_eq!(swa_tel.evictable_blocks, 0);
        }

        struct GovAdmission(Arc<Governor>);
        impl PoolAdmission for GovAdmission {
            fn admit_grow(
                &self,
                _bytes: u64,
                _grow: &mut dyn FnMut() -> std::result::Result<bool, String>,
            ) -> bool {
                false
            }
            fn held_blocks(&self) -> u32 {
                self.0.held_blocks()
            }
        }

        let coord = Arc::new(CacheLimitCoordinator::new_for_test());
        let gov = Arc::new(Governor::new(Arc::new(TestCoordGovernorIo {
            coord,
            active: 0,
        })));
        let _reg = gov
            .register_model(ModelRegistration {
                model_id: 77,
                hard_budget: 64 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("register model");
        let waiter_claim = gov.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 1,
                rank: ClaimRank {
                    priority: 1,
                    decoding: true,
                    completed_tokens: 128,
                    earliness: 10,
                },
                reach: ReachClass::Ordinary,
                timing: NeedTiming::CanWait,
            },
            77,
        );
        gov.publish_landing_pages(77, 1);
        let waiter_need = gov.need(
            waiter_claim.id(),
            Need {
                pages: 1,
                kv: true,
                ..Need::default()
            },
        );
        let waiter_res = gov.free(waiter_claim.id(), waiter_need, &mut []);
        assert_eq!(
            waiter_res.outcome,
            FreeOutcome::Pending,
            "higher-ranked waiter must enter Pending state holding 1 page"
        );
        let active_claim = gov.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 2,
                rank: ClaimRank {
                    priority: 0,
                    decoding: true,
                    completed_tokens: 24,
                    earliness: 1,
                },
                reach: ReachClass::Ordinary,
                timing: NeedTiming::Immediate,
            },
            77,
        );
        {
            let rt = sched.inner.paged.as_mut().unwrap();
            let full_gid = rt.coordinator.full_group_id();
            rt.coordinator
                .adapter_mut(full_gid)
                .unwrap()
                .set_admission(Arc::new(GovAdmission(Arc::clone(&gov))));
            // Outside an execution claim scope (as in `claim_step_rows`), governor reports 0 held.
            assert_eq!(rt.coordinator.adapter(full_gid).unwrap().held_blocks(), 0);
        }

        let make_plan = |token_start: u32, num_tokens: u32| StepPlan {
            global_step: 1,
            rows: vec![StepRow {
                seq_id: seq_active,
                kind: StepKind::Decode,
                token_start,
                num_tokens,
                cancel_snapshot: false,
            }],
            contended: false,
            leader_cut: None,
            prefill_pass_ms: None,
        };
        let all_idle_live = |s: &Inkling2SchedulerState| -> bool {
            let coord = &s.inner.paged.as_ref().unwrap().coordinator;
            idle_seqs.iter().all(|&seq| coord.is_live_all(seq))
        };

        // Case 1: At cursor 24 with SWA saturated (`free == 0, evictable == 0`), `claim_step_rows`
        // runs outside the governor scope while Group 0 has 1 physically free page held for a
        // higher-ranked waiter. Because optional >8 tree widening never triggers SWA idle-owner
        // reclaim in `claim_step_rows`, all idle SWA owners stay live and the 8-row wave fits in
        // the already-allocated page.
        let _ = Inkling2Inner::claim_step_rows(&mut sched, &make_plan(target_cur_24, 8));
        assert!(
            all_idle_live(&sched),
            "claim_step_rows must NOT evict idle SWA owners for optional >8 solo tree widening"
        );
        {
            let _scope = Scope::enter(active_claim.claim());
            assert!(
                sched
                    .inner
                    .try_reserve_scheduled_solo_tree_lookahead(seq_active, 8)
                    .expect("8-row fallback fits in current page"),
                "8-row fallback must succeed inside the already-allocated page"
            );
        }
        assert!(
            all_idle_live(&sched),
            "8-row fallback must preserve all idle SWA owners"
        );

        // Case 2: Advance cursor by +4 to `cur % 32 == 28` so mandatory 8-row lookahead
        // (`28 + 8 = 36`) crosses the 32-token page boundary, while `remaining = 3` (`28 + 3 = 31`)
        // still fits in block 0.
        let target_cur_28 = {
            let rt = sched.inner.paged.as_mut().unwrap();
            rt.coordinator
                .record_tokens_all(seq_active, &[22, 23, 24, 25])
                .unwrap();
            let cur = rt.coordinator.request_token_count_all(seq_active).unwrap();
            assert_eq!(cur % 32, 28);
            cur
        };
        {
            let turn = sched.turn_mut(seq_active).unwrap();
            // `pending_token_emitted == false`, `generated_tokens.len() == 0` -> `remaining = 3`.
            turn.payload.params.max_new_tokens = 4;
            let _ = Inkling2Inner::claim_step_rows(&mut sched, &make_plan(target_cur_28, 8));
            assert!(
                all_idle_live(&sched),
                "mandatory linear lookahead capped by remaining=3 (28+3=31) must not evict idle SWA owner"
            );
        }
        {
            let turn = sched.turn_mut(seq_active).unwrap();
            turn.payload.params.max_new_tokens = 32;
            let _ = Inkling2Inner::claim_step_rows(&mut sched, &make_plan(target_cur_28, 8));
            assert!(
                !all_idle_live(&sched),
                "mandatory 8-row wave crossing page boundary (28+8=36) must reclaim 1 idle SWA owner"
            );
        }

        // Case 3 (Isolated Group 0 governor hold): Case 2 reclaimed 1 idle owner, so SWA now has
        // 1 free page (`swa.free_blocks >= 1, swa.held_blocks() == 0`). Drain Group 0 back to
        // exactly 1 physically free page so SWA cannot mask the Group 0 governor hold.
        {
            let rt = sched.inner.paged.as_mut().unwrap();
            let full_gid = rt.coordinator.full_group_id();
            let g0 = rt.coordinator.adapter_mut(full_gid).unwrap();
            let pfx: Vec<u32> = (10u32..42).collect();
            let mut next_g0_seq = 990u32;
            while g0.block_telemetry().unwrap().free_blocks > 1 {
                let salt = 0x7070u64 + u64::from(next_g0_seq);
                g0.begin_request(next_g0_seq).unwrap();
                g0.record_tokens(&pfx).unwrap();
                let reg = g0
                    .register_full_blocks_for_reuse_for(next_g0_seq, &[], salt, false)
                    .unwrap();
                assert!(reg >= 1);
                g0.release_request_for(next_g0_seq).unwrap();
                next_g0_seq += 1;
                assert!(next_g0_seq < 1020);
            }
            g0.activate_request(seq_active).unwrap();
            assert_eq!(g0.block_telemetry().unwrap().free_blocks, 1);
            assert!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks
                    >= 1,
                "SWA must have >= 1 free page so only the Group 0 governor hold gates widening"
            );
        }
        {
            let _scope = Scope::enter(active_claim.claim());
            let full_gid = sched
                .inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .full_group_id();
            assert!(
                sched
                    .inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .adapter(full_gid)
                    .unwrap()
                    .held_blocks()
                    >= 1,
                "active claim scope must observe higher-ranked waiter's held page"
            );
            assert!(
                !sched
                    .inner
                    .try_reserve_scheduled_solo_tree_lookahead(seq_active, 16)
                    .expect("held 16-row probe must return Ok(false)"),
                "optional 16-row widening must refuse when sole free Group 0 page is held by waiter"
            );
            assert_eq!(
                sched
                    .inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .adapter(full_gid)
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                1,
                "refused 16-row probe must preserve the waiter's held Group 0 page"
            );

            // Contrast: once the higher-ranked waiter releases its hold, the exact same 16-row
            // probe succeeds using the 1 free page in each KV group.
            drop(waiter_claim);
            assert_eq!(
                sched
                    .inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .adapter(full_gid)
                    .unwrap()
                    .held_blocks(),
                0
            );
            assert!(
                sched
                    .inner
                    .try_reserve_scheduled_solo_tree_lookahead(seq_active, 16)
                    .expect("unheld 16-row probe must succeed"),
                "once waiter releases its hold, 16-row solo tree must succeed with 1 free page in each group"
            );
        }
    }

    struct PressureGovernorIo {
        coord: Arc<mlx_core::cache_limit::CacheLimitCoordinator>,
        active: u64,
        pressure: std::sync::atomic::AtomicU8,
    }

    impl PressureGovernorIo {
        const PHYS: u64 = 32 << 30;
        const NORMAL: u8 = 0;
        const WARNING: u8 = 1;
        const CRITICAL: u8 = 2;

        fn new(
            coord: Arc<mlx_core::cache_limit::CacheLimitCoordinator>,
            active: u64,
            pressure: mlx_core::engine::governor::host::Pressure,
        ) -> Arc<Self> {
            use mlx_core::engine::governor::host::Pressure;
            let p = match pressure {
                Pressure::Normal => Self::NORMAL,
                Pressure::Warning => Self::WARNING,
                Pressure::Critical => Self::CRITICAL,
            };
            Arc::new(Self {
                coord,
                active,
                pressure: std::sync::atomic::AtomicU8::new(p),
            })
        }

        fn set_pressure(&self, pressure: mlx_core::engine::governor::host::Pressure) {
            use mlx_core::engine::governor::host::Pressure;
            let p = match pressure {
                Pressure::Normal => Self::NORMAL,
                Pressure::Warning => Self::WARNING,
                Pressure::Critical => Self::CRITICAL,
            };
            self.pressure.store(p, std::sync::atomic::Ordering::SeqCst);
        }
    }

    impl mlx_core::engine::governor::governor::GovernorIo for PressureGovernorIo {
        fn stats(&self) -> mlx_core::engine::governor::governor::MemoryStats {
            mlx_core::engine::governor::governor::MemoryStats {
                active: self.active,
                pools: self.coord.registered_pool_bytes(),
                cache: 0,
            }
        }

        fn host(&self) -> mlx_core::engine::governor::governor::HostSample {
            use mlx_core::engine::governor::host::{HostMemory, Pressure, spare_reserve_bytes};
            let pressure = match self.pressure.load(std::sync::atomic::Ordering::SeqCst) {
                Self::WARNING => Pressure::Warning,
                Self::CRITICAL => Pressure::Critical,
                _ => Pressure::Normal,
            };
            let spare = spare_reserve_bytes(Self::PHYS) + (16 << 30);
            mlx_core::engine::governor::governor::HostSample {
                memory: Some(HostMemory {
                    available: spare,
                    spare,
                }),
                pressure: Some(pressure),
            }
        }

        fn now(&self) -> f64 {
            0.0
        }

        fn sleep(&self, _: f64) {}
        fn clear_cache(&self) {}
        fn set_memory_limit(&self, b: u64) -> u64 {
            b
        }
        fn physical_memory(&self) -> u64 {
            Self::PHYS
        }
    }

    /// Task 3 regression: `HybridSchedulerBackend::dflash2_state_status` exposes live Inkling2
    /// `entries`, `bytes`, `checkpoint_entries`, `disk_entries`, `disk_bytes`, `offloads`,
    /// `disk_state_publications`, and `disk.mode` (`Off` vs `Temp` vs `Persistent`) to the
    /// Governor `/health` surface.
    #[test]
    fn dflash2_state_status_reports_live_inkling2_entries_disk_and_mode() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::{DiskMode, Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            8,
            2,
            16,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        inner.paged = Some(rt);

        // Before attaching a disk tier, `disk.mode` is `Off` and entries are 0.
        let s0 = HybridSchedulerBackend::dflash2_state_status(&inner).expect("status");
        assert_eq!(s0.disk.mode, DiskMode::Off);
        assert_eq!(s0.entries, 0);
        assert_eq!(s0.disk_entries, 0);

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-status-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Normal);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 301,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");
        inner.memory_registration = Some(reg);

        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");
        let toks_cp: Vec<u32> = (100u32..164u32).collect();
        let toks_ssd: Vec<u32> = (200u32..264u32).collect();

        // Capture 1 RAM checkpoint under Normal pressure.
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.state_store.attach_host_budget_to(Arc::clone(&hc));
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &toks_cp).unwrap();
            rt.state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &toks_cp,
                    64,
                    801,
                    StateClass::Checkpoint,
                    None,
                    Some((gov, 301)),
                )
                .unwrap()
                .expect("ram cp");
        }

        // Capture 1 direct-to-SSD Ordinary entry under Warning pressure.
        io.set_pressure(Pressure::Warning);
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &toks_ssd).unwrap();
            rt.state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &toks_ssd,
                    64,
                    802,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 301)),
                )
                .unwrap()
                .expect("direct ssd ordinary");
            let deadline = Instant::now() + Duration::from_secs(10);
            assert!(rt.state_store.flush_to_disk(&rt.coordinator, deadline));
        }

        let s1 = HybridSchedulerBackend::dflash2_state_status(&inner).expect("status after");
        assert_eq!(s1.disk.mode, DiskMode::Temp);
        assert_eq!(s1.disk.limit_bytes, 64u64 << 20);
        assert_eq!(s1.entries, 2);
        assert_eq!(s1.checkpoint_entries, 1);
        assert!(s1.checkpoint_bytes > 0);
        assert!(s1.bytes > s1.checkpoint_bytes);
        assert_eq!(s1.disk_entries, 1);
        assert!(s1.disk_bytes > 0);
        assert_eq!(s1.disk_state_publications, 1);
        assert!(s1.offloads >= 1);

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Bug #2 regression: `install_state_hit_sync` under `Pressure::Warning` with a small initial
    /// Group 0 runway (`blockCapacity = 2 < depth / bs = 4`) wraps Group 0 restore in
    /// `governor::allocate()`, receives `host_exempt = true` for `InService`, grows the pool, and
    /// restores the full 128-token SSD chain instead of declining with `state_chain_incomplete`.
    /// Under `Pressure::Critical`, `HostRule` still rejects even with `host_exempt = true` and
    /// `install_state_hit_sync` releases `seq_id` and falls back cleanly to cold (`0` cached).
    #[test]
    fn install_state_hit_sync_under_warning_grows_pool_and_restores_full_ssd_chain() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration, Scope};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::governor::ledger::{
            ClaimClass, ClaimRank, ClaimSpec, NeedTiming, ReachClass,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-bug2-install-warning-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();

        let fp = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"inkling2-bug2-install-warning-v1".as_slice(),
        ]);
        let make_identity = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let tokens_128: Vec<u32> = (1000u32..1128u32).collect();
        let query_132: Vec<u32> = (1000u32..1132u32).collect();
        const SALT: u64 = 90210;

        // 1. Seed a durable 128-token (4-block) anchor + Global KV chain on persistent SSD.
        {
            let mut seed_inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
            let recency = Arc::clone(&seed_inner.cache_recency);
            let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
                &seed_inner.config,
                default_inkling2_kv_format(),
                32,
                512,
                32,
                8,
                2,
                16,
                4,
                Arc::clone(&recency),
            )
            .expect("seed coord");
            let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
            let geom = Inkling2StateGeometry::from_coordinator(&seed_inner.config, &rt.coordinator)
                .expect("seed geom");
            rt.state_store.set_geometry(geom);
            seed_inner.paged = Some(rt);
            assert!(
                seed_inner
                    .attach_state_disk(&disk_opts, make_identity)
                    .is_some()
            );
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                seed_inner.config.num_layer_visits(),
                seed_inner.config.sconv_kernel_size,
                seed_inner.config.num_key_value_heads * seed_inner.config.head_dim,
                seed_inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .expect("conv");
            let rt = seed_inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &tokens_128).unwrap();
            rt.state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_128,
                    128,
                    SALT,
                    StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .expect("seed anchor");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10))
            );
            assert!(seed_inner.close_state_disk(Instant::now() + Duration::from_secs(5)));
        }

        // Helper: open a fresh Inkling2Inner with a SMALL initial Group 0 runway (2 blocks = 64
        // tokens < 4 blocks = 128 tokens!), attach the persistent SSD tier, adopt the 128-token
        // anchor, and attach `gov` as `PoolAdmission` on both KV groups.
        let open_small_runway = |pressure: Pressure, model_id: u64| {
            let hc = Arc::new(CacheLimitCoordinator::new_for_test());
            let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Normal);
            let gov: &'static Governor = Box::leak(Box::new(Governor::new(
                Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
            )));
            let reg = gov
                .register_model(ModelRegistration {
                    model_id,
                    hard_budget: 512 << 20,
                    untracked: 0,
                    page_bytes: 1 << 20,
                })
                .expect("reg");

            let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
            let recency = Arc::clone(&inner.cache_recency);
            let mut kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
                &inner.config,
                default_inkling2_kv_format(),
                32,
                512,
                32,
                2,  // max_concurrent_sequences
                2,  // small initial Group 0 runway: 2 blocks (< 4 blocks needed!)
                16, // full_max_blocks (512 tokens)
                2,  // full_extent_blocks
                Arc::clone(&recency),
            )
            .expect("small-runway coord");
            for gid in 0..kv.groups().len() {
                kv.adapter_mut(gid).unwrap().set_admission(Arc::new(gov));
            }
            let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
            let geom = Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator)
                .expect("geom");
            rt.state_store.set_geometry(geom);
            rt.state_store.attach_host_budget_to(Arc::clone(&hc));
            inner.paged = Some(rt);
            inner.memory_registration = Some(reg);
            assert!(inner.attach_state_disk(&disk_opts, make_identity).is_some());
            {
                let st = &inner.paged.as_ref().unwrap().state_store;
                assert_eq!(
                    st.disk_counters().adopted,
                    1,
                    "attach_state_disk must adopt the 128-token SSD anchor"
                );
                assert_eq!(st.store.entries().count(), 1);
            }

            io.set_pressure(pressure);
            (inner, gov, io)
        };

        // 2. Under `Pressure::Warning` with an `InService` scope claim:
        //    `install_state_hit_sync` grows Group 0 from 2 -> >= 4 blocks via `allocate()`
        //    (`host_exempt = true`) and restores the FULL 128-token SSD chain!
        {
            let (mut inner, gov, _io) = open_small_runway(Pressure::Warning, 311);
            assert_eq!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .total_blocks,
                2
            );
            let claim = gov.open(
                ClaimSpec {
                    cls: ClaimClass::InService,
                    request_id: 1,
                    rank: ClaimRank::default(),
                    reach: ReachClass::InUse,
                    timing: NeedTiming::CanWait,
                },
                311,
            );
            let prefix = {
                let _scope = Scope::enter(claim.claim());
                inner
                    .prepare_prefix_sync(2, &query_132, true, SALT)
                    .expect("prepare_prefix_sync under Warning")
            };
            assert_eq!(
                prefix.effective_cached_prefix_len, 128,
                "install_state_hit_sync must grow pool under Warning and restore full 128-token SSD chain"
            );
            assert!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .total_blocks
                    >= 4,
                "Group 0 pool must have grown to hold the 4 restored blocks"
            );
            let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        }

        // 3. Under `Pressure::Critical`: even `InService` with `host_exempt = true` is rejected by
        //    `HostRule`; `install_state_hit_sync` releases `seq_id` cleanly and falls back to cold
        //    (`effective_cached_prefix_len == 0`) without growing the pool.
        {
            let (mut inner, gov, _io) = open_small_runway(Pressure::Critical, 312);
            let claim = gov.open(
                ClaimSpec {
                    cls: ClaimClass::InService,
                    request_id: 2,
                    rank: ClaimRank::default(),
                    reach: ReachClass::InUse,
                    timing: NeedTiming::CanWait,
                },
                312,
            );
            let prefix = {
                let _scope = Scope::enter(claim.claim());
                inner
                    .prepare_prefix_sync(3, &query_132, true, SALT)
                    .expect("prepare_prefix_sync under Critical must fall back cleanly to cold")
            };
            assert_eq!(
                prefix.effective_cached_prefix_len, 0,
                "Critical pressure must fall back to cold instead of blindly allocating"
            );
            assert_eq!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .coordinator
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .total_blocks,
                2,
                "Critical pressure must not grow the pool"
            );
            assert_eq!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .disk_counters()
                    .ssd_hits,
                0,
                "Critical pressure must skip transient SSD anchor decode entirely"
            );
            let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        }

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Bug #3 regression: `record_tokens_all_exclusive` and `record_verify_exclusive` under
    /// `Pressure::Warning` with a small initial runway (`initial_blocks = 2 < needed`) grow the
    /// pool via `governor::allocate()` (`host_exempt = true` for `InService`) instead of failing
    /// with bogus `context_length_exceeded`. Under `Pressure::Critical`, `HostRule` still rejects
    /// pool growth even with `host_exempt = true`.
    #[test]
    fn record_tokens_all_and_verify_exclusive_under_warning_grow_via_governor_and_reject_critical()
    {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration, Scope};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::governor::ledger::{
            ClaimClass, ClaimRank, ClaimSpec, NeedTiming, ReachClass,
        };
        use mlx_core::engine::scheduler::is_paged_allocation_blocked;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Normal);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 321,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let mut kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            2,  // max_concurrent_sequences
            2,  // small initial Group 0 runway (2 blocks = 64 tokens)
            16, // full_max_blocks (512 tokens)
            2,  // full_extent_blocks
            Arc::clone(&recency),
        )
        .expect("coord");
        for gid in 0..kv.groups().len() {
            kv.adapter_mut(gid).unwrap().set_admission(Arc::new(gov));
        }
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        rt.exclusive_turn_active = true;
        rt.coordinator.reset_scheduled_request(1).unwrap();
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);

        let claim = gov.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 1,
                rank: ClaimRank::default(),
                reach: ReachClass::InUse,
                timing: NeedTiming::CanWait,
            },
            321,
        );

        // 1. Under `Pressure::Warning`: `record_tokens_all_exclusive` for 96 tokens (3 blocks > 2)
        //    grows BOTH Group 0 and Group 1 via `governor::allocate()` (`host_exempt = true`)!
        io.set_pressure(Pressure::Warning);
        let toks_96: Vec<u32> = (10u32..106u32).collect();
        {
            let _scope = Scope::enter(claim.claim());
            inner.record_tokens_all_exclusive(1, &toks_96).expect(
                "record_tokens_all_exclusive must grow pool under Warning via governor::allocate()",
            );
        }
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(1)
                .unwrap(),
            96
        );
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .full_adapter()
                .block_telemetry()
                .unwrap()
                .total_blocks
                >= 3
        );

        // 2. Under `Pressure::Warning`: `record_verify_exclusive` pushing past the new pool
        //    capacity (another 64 tokens -> 160 tokens = 5 blocks) also grows via `allocate()`!
        let toks_64: Vec<u32> = (200u32..264u32).collect();
        {
            use mlx_core::engine::spec_paged::SpecPagedCache;
            let _scope = Scope::enter(claim.claim());
            let ticket = inner.record_verify_exclusive(1, &toks_64).expect(
                "record_verify_exclusive must grow pool under Warning via governor::allocate()",
            );
            assert_eq!(ticket.pre_attn_tokens(), 96);
            inner
                .paged
                .as_mut()
                .unwrap()
                .coordinator
                .commit_cycle(1, ticket, toks_64.len())
                .expect("commit_cycle");
        }
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .request_token_count_all(1)
                .unwrap(),
            160
        );

        // 3. Under `Pressure::Critical`: growing beyond the currently allocated pool capacity MUST
        //    fail cleanly (never blindly allocating under Critical).
        io.set_pressure(Pressure::Critical);
        let cap_before = inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .full_adapter()
            .block_telemetry()
            .unwrap()
            .total_blocks;
        let additional_tokens = (cap_before * 32).saturating_sub(160) + 32;
        assert!(160 + additional_tokens <= 512);
        let overflow_tokens: Vec<u32> = (500u32..500u32 + additional_tokens).collect();
        {
            let _scope = Scope::enter(claim.claim());
            let err = inner
                .record_tokens_all_exclusive(1, &overflow_tokens)
                .expect_err("Critical pressure must refuse pool growth");
            assert!(
                is_paged_allocation_blocked(&err),
                "unexpected error under Critical pressure: {err}"
            );
        }
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .full_adapter()
                .block_telemetry()
                .unwrap()
                .total_blocks,
            cap_before,
            "Critical pressure must not grow the pool"
        );
    }

    /// Codex Round 1 Finding 1 regression: when `prepare_contended_prefix` finds a disk-only
    /// anchor (`ram().is_none()`) whose SSD write still holds the single reusable StateDisk
    /// staging buffer (`!disk.staging_free()`), EVEN WHEN `chain_hot == true`, contended admission
    /// MUST park non-blockingly in `Inkling2RestorePhase::WaitingForStaging` (with a `ReadWait`
    /// guard) instead of blocking the model thread up to 30s inside `load_anchor`. Unrelated live
    /// decoding lanes keep advancing while the writer is stalled; cancellation drops `ReadWait`;
    /// once the writer lands, `poll_scheduled_restore` + `land_parked_restore_impl` restore cleanly
    /// (and if the writer fails while parked, `land_parked_restore_impl` falls back cleanly to
    /// cold).
    #[test]
    fn contended_admission_parks_non_blockingly_while_ssd_write_holds_staging() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefixAdmission,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::model::Inkling2Inner;
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::{Inkling2RestorePhase, Inkling2StateGeometry};
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

        const SALT_OK: u64 = 901;
        const SALT_FAIL: u64 = 902;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r1-f1-staging-park-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Normal);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 331,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            4,
            16,
            16,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        // 1. Seed an unrelated active decoding lane (`seq_id = 10`) plus a direct-to-SSD anchor
        //    for `SALT_OK` (64 tokens, hot Global KV chain) while the writer thread is paused so
        //    `!disk.staging_free()` and `entry.ram().is_none()`.
        let active_prompt: Vec<u32> = (100u32..140u32).collect();
        let cached_prefix: Vec<u32> = (200u32..264u32).collect();
        let mut query_ok = cached_prefix.clone();
        query_ok.extend(300u32..308u32);
        io.set_pressure(Pressure::Warning);
        let pause_ok = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(10).unwrap();
            rt.coordinator
                .record_tokens_all(10, &active_prompt)
                .unwrap();
            rt.conv_states.insert(10, conv.clone());
            rt.active_scheduled_seqs.insert(10);

            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &cached_prefix).unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer");
            let id_ok = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &cached_prefix,
                    64,
                    SALT_OK,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 331)),
                )
                .expect("direct ssd capture")
                .expect("id_ok");
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id_ok));
            assert!(rt.state_store.store.get(id_ok).unwrap().ram().is_none());
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            pause
        };

        // 2. Contended admission for `seq_id = 2` MUST return immediately (non-blocking!) parked
        //    in `WaitingForStaging` with a `ReadWait` guard held.
        let started = Instant::now();
        let admission = HybridSchedulerBackend::prepare_contended_prefix(
            &mut inner,
            2,
            &query_ok,
            &[],
            true,
            SALT_OK,
            32,
        )
        .expect("prepare_contended_prefix must park non-blockingly");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "prepare_contended_prefix must not block waiting on a stalled SSD writer (elapsed={:?})",
            started.elapsed()
        );
        let mut restore = match admission {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("contended admission must park while staging is held by in-flight write")
            }
        };
        assert!(matches!(
            restore.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        assert!(!<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore));
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .read_waiters(),
            1
        );

        // 3. Verify cancellation drops `ReadWait` cleanly on a second parked admission, while
        //    polling `restore` stays non-blocking and unrelated active lane `seq_id = 10` keeps
        //    decoding freely!
        let cancelled_admission = HybridSchedulerBackend::prepare_contended_prefix(
            &mut inner,
            3,
            &query_ok,
            &[],
            true,
            SALT_OK,
            32,
        )
        .expect("second parked admission");
        let cancelled_restore = match cancelled_admission {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => panic!("second contended admission must park"),
        };
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .read_waiters(),
            2
        );
        drop(cancelled_restore);
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .read_waiters(),
            1,
            "dropping a cancelled parked restore must release its ReadWait guard"
        );

        let mut uploads = RestoreUploadBudget::per_pass();
        let poll_started = Instant::now();
        assert!(
            HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                2,
                &mut restore,
                &mut uploads,
                &query_ok,
                &[],
                false,
            )
            .expect("poll while paused")
            .is_none()
        );
        assert!(poll_started.elapsed() < Duration::from_secs(1));
        assert!(matches!(
            restore.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        assert!(!<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore));

        // Unrelated active lane `seq_id = 10` advances decode steps while `seq_id = 2` is parked!
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.record_tokens_all(10, &[999]).unwrap();
            assert_eq!(
                rt.coordinator.request_token_count_all(10).unwrap(),
                active_prompt.len() as u32 + 1
            );
        }

        // 4. Release the writer and poll until staging frees -> transitions to `StagingReady`
        //    (`lands() == true`) and lands cleanly with the full 64-token SSD prefix hit!
        drop(pause_ok);
        let deadline = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
            assert!(
                Instant::now() < deadline,
                "parked WaitingForStaging restore must become ready once writer finishes"
            );
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                2,
                &mut restore,
                &mut uploads,
                &query_ok,
                &[],
                false,
            )
            .expect("poll waiting_for_staging");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(restore.phase, Inkling2RestorePhase::StagingReady));
        let landed = HybridSchedulerBackend::land_scheduled_restore(
            &mut inner,
            2,
            &mut restore,
            &query_ok,
            &[],
            false,
        )
        .expect("land_scheduled_restore")
        .expect("landed prefix result");
        drop(restore);
        assert_eq!(
            landed.prefix.effective_cached_prefix_len, 64,
            "parked restore must land full 64-token prefix once staging frees"
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .read_waiters(),
            0
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .disk_state_publications,
            0,
            "disk_state_publications must remain 0 while id_ok's Global KV chain is still owed"
        );
        {
            let rt = inner.paged.as_mut().unwrap();
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10)),
                "flushing id_ok's owed Global KV chain must succeed"
            );
        }
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .disk_state_publications,
            1
        );

        // 5. Failed in-flight write while parked: parks non-blockingly, writer fails due to disk
        //    space exhaustion, and `land_scheduled_restore` falls back cleanly to cold!
        let fail_prefix: Vec<u32> = (400u32..464u32).collect();
        let mut query_fail = fail_prefix.clone();
        query_fail.extend(500u32..508u32);
        let pause_fail = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(4).unwrap();
            rt.coordinator.record_tokens_all(4, &fail_prefix).unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer fail");
            let id_fail = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    4,
                    &fail_prefix,
                    64,
                    SALT_FAIL,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 331)),
                )
                .expect("direct ssd capture fail")
                .expect("id_fail");
            assert!(rt.state_store.store.get(id_fail).unwrap().ram().is_none());
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            pause
        };
        let fail_admission = HybridSchedulerBackend::prepare_contended_prefix(
            &mut inner,
            5,
            &query_fail,
            &[],
            true,
            SALT_FAIL,
            32,
        )
        .expect("parked admission for failing write");
        let mut fail_restore = match fail_admission {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("contended admission must park while failing write holds staging")
            }
        };
        assert!(matches!(
            fail_restore.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        {
            let mgr = &inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager;
            let model_tid = std::thread::current().id();
            mgr.set_space_override_for_test(Some(Box::new(move || {
                if std::thread::current().id() == model_tid {
                    Ok((1 << 30, 512 << 20))
                } else {
                    Ok((1 << 30, 0))
                }
            })));
        }
        drop(pause_fail);
        let fail_deadline = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&fail_restore) {
            assert!(
                Instant::now() < fail_deadline,
                "parked restore must wake after failed SSD write frees staging"
            );
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                5,
                &mut fail_restore,
                &mut uploads,
                &query_fail,
                &[],
                false,
            )
            .expect("poll failed write");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&fail_restore) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        let cold_landed = HybridSchedulerBackend::land_scheduled_restore(
            &mut inner,
            5,
            &mut fail_restore,
            &query_fail,
            &[],
            false,
        )
        .expect("failed write must fall back cleanly to cold")
        .expect("cold landing result");
        drop(fail_restore);
        assert_eq!(
            cold_landed.prefix.effective_cached_prefix_len, 0,
            "failed in-flight SSD write must fall back cleanly to cold prefill"
        );
        assert!(cold_landed.prefix.reuse_cache);
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .read_waiters(),
            0
        );
        {
            let mgr = &inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager;
            mgr.set_space_override_for_test(None);
        }

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 1 Finding 2 regression: Group 1 (SWA-only) allocation refusals in BOTH
    /// `record_tokens_all_exclusive` / `record_verify_exclusive` and `install_state_hit_sync`
    /// must NEVER route through Group 0 Governor reclaim (`Inkling2AllocateUnits`) and must NEVER
    /// evict unrelated Global prefix states (`Ordinary` or `Checkpoint`) in `StateStore`!
    #[test]
    fn swa_only_shortage_does_not_evict_unrelated_global_prefix_states() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration, Scope};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::governor::ledger::{
            ClaimClass, ClaimRank, ClaimSpec, NeedTiming, ReachClass,
        };
        use mlx_core::engine::scheduler::is_paged_allocation_blocked;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Normal);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 341,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        // Tight Group 1 SWA (`max_concurrent_sequences = 1`, `sliding_window = 64` -> 2 live
        // blocks per seq + chunk cushion, fixed at `initial == max`) paired with generous Group 0
        // Global (`32` blocks = 1024 tokens, never short!).
        let mut inner = build_synthetic_dflash2_inner_with_window(64, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let mut kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            1,  // max_concurrent_sequences -> tiny fixed Group 1 SWA pool
            32, // plenty of Group 0 Global blocks
            32,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        for gid in 0..kv.groups().len() {
            kv.adapter_mut(gid).unwrap().set_admission(Arc::new(gov));
        }
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        rt.exclusive_turn_active = true;
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);

        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        // Seed TWO unrelated Global prefix states in `StateStore` (1 Ordinary + 1 Checkpoint),
        // then release their live sequence so only `StateStore` marks pin their Global KV blocks.
        let unrelated_ord_toks: Vec<u32> = (1000u32..1064u32).collect();
        let unrelated_cp_toks: Vec<u32> = (2000u32..2064u32).collect();
        let target_hit_toks: Vec<u32> = (3000u32..3064u32).collect();
        let (unrelated_ord_id, unrelated_cp_id, target_hit_id) = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(11).unwrap();
            rt.coordinator
                .record_tokens_all(11, &unrelated_ord_toks)
                .unwrap();
            let ord_id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    11,
                    &unrelated_ord_toks,
                    64,
                    911,
                    StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .expect("ord_id");
            let _ = rt.coordinator.release_request_all(11);

            rt.coordinator.reset_scheduled_request(12).unwrap();
            rt.coordinator
                .record_tokens_all(12, &unrelated_cp_toks)
                .unwrap();
            let cp_id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    12,
                    &unrelated_cp_toks,
                    64,
                    912,
                    StateClass::Checkpoint,
                    None,
                )
                .unwrap()
                .expect("cp_id");
            let _ = rt.coordinator.release_request_all(12);

            rt.coordinator.reset_scheduled_request(13).unwrap();
            rt.coordinator
                .record_tokens_all(13, &target_hit_toks)
                .unwrap();
            let hit_id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    13,
                    &target_hit_toks,
                    64,
                    913,
                    StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .expect("hit_id");
            let _ = rt.coordinator.release_request_all(13);
            (ord_id, cp_id, hit_id)
        };

        let swa_usable = {
            let tel = inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap();
            // Exclude the reserved null sentinel block.
            tel.free_blocks
        };
        assert!(swa_usable >= 2);

        let claim = gov.open(
            ClaimSpec {
                cls: ClaimClass::InService,
                request_id: 1,
                rank: ClaimRank::default(),
                reach: ReachClass::InUse,
                timing: NeedTiming::CanWait,
            },
            341,
        );

        // Subtest A1: `record_tokens_all_exclusive` hits an SWA-only shortage caused by an
        // unreclaimable ownerless `seq_id = 0` holding all usable SWA blocks (while Group 0 has
        // plenty of free blocks). Under an active `InService` Governor scope, it must fail cleanly
        // WITHOUT evicting either unrelated Global prefix state in `StateStore`!
        let fill_swa_tokens: Vec<u32> = (4000u32..4000u32 + swa_usable * 32).collect();
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(0).unwrap();
            rt.coordinator
                .record_tokens_all(0, &fill_swa_tokens)
                .unwrap();
            assert_eq!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                0,
                "Group 1 SWA must be completely full"
            );
            assert!(
                rt.coordinator
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks
                    >= 4,
                "Group 0 Global must still have plenty of free blocks"
            );
            rt.coordinator.reset_scheduled_request(2).unwrap();
        }
        {
            let _scope = Scope::enter(claim.claim());
            let err = inner
                .record_tokens_all_exclusive(2, &[7001, 7002, 7003, 7004])
                .expect_err("SWA-only shortage with only seq 0 live must fail");
            assert!(
                is_paged_allocation_blocked(&err),
                "expected paged allocation blocked error, got: {err}"
            );
        }
        {
            let store = &inner.paged.as_ref().unwrap().state_store.store;
            assert!(
                store.get(unrelated_ord_id).is_some(),
                "SWA-only shortage in record_tokens_all_exclusive must NOT evict unrelated Ordinary StateStore entry"
            );
            assert!(
                store.get(unrelated_cp_id).is_some(),
                "SWA-only shortage in record_tokens_all_exclusive must NOT evict unrelated Checkpoint StateStore entry"
            );
        }

        // Subtest A2: `install_state_hit_sync` (via `prepare_prefix_sync`) hits an SWA-only
        // shortage while `seq_id = 0` holds all SWA blocks and even with `Pressure::Warning` +
        // `gov.failure(claim.id)` set on the claim: must fall back cleanly to cold WITHOUT
        // evicting ANY unrelated Global prefix state in `StateStore`!
        io.set_pressure(Pressure::Warning);
        let mut target_query = target_hit_toks.clone();
        target_query.extend([3901, 3902, 3903, 3904]);
        {
            let _scope = Scope::enter(claim.claim());
            // Trigger a `HostPressure` failure on `claim` so `gov.failure(claim.id).is_some()`
            // (reproducing the exact condition that previously triggered `governor_allocate`
            // inside `install_state_hit_sync`'s SWA loop!).
            let _ = gov.try_reserve(1 << 20);
            assert!(gov.failure(claim.id()).is_some());
            let prefix = inner
                .prepare_prefix_sync(3, &target_query, true, 913)
                .expect("prepare_prefix_sync SWA-short fallback");
            assert_eq!(
                prefix.effective_cached_prefix_len, 0,
                "unreclaimable SWA shortage in install_state_hit_sync must fall back to cold"
            );
        }
        {
            let store = &inner.paged.as_ref().unwrap().state_store.store;
            assert!(
                store.get(unrelated_ord_id).is_some(),
                "SWA-only shortage in install_state_hit_sync must NOT evict unrelated Ordinary StateStore entry"
            );
            assert!(
                store.get(unrelated_cp_id).is_some(),
                "SWA-only shortage in install_state_hit_sync must NOT evict unrelated Checkpoint StateStore entry"
            );
            assert!(
                store.get(target_hit_id).is_some(),
                "target StateStore entry must also remain intact"
            );
        }

        // Subtest B: Release `seq_id = 0` and hold all SWA blocks on a reclaimable idle named
        // owner `seq_id = 4`. Now `record_tokens_all_exclusive` on `seq_id = 5` MUST reclaim ONLY
        // idle SWA owner `seq_id = 4` (via `ExclusiveReclaimScope::SlidingOnly`) and succeed while
        // keeping ALL unrelated Global prefix states in `StateStore` 100% intact!
        io.set_pressure(Pressure::Normal);
        {
            let rt = inner.paged.as_mut().unwrap();
            let _ = rt.coordinator.release_request_all(0);
            let _ = rt.coordinator.release_request_all(2);
            let _ = rt.coordinator.release_request_all(3);
            rt.coordinator.reset_scheduled_request(4).unwrap();
            rt.coordinator
                .record_tokens_all(4, &fill_swa_tokens)
                .unwrap();
            rt.coordinator.reset_scheduled_request(5).unwrap();
        }
        {
            let _scope = Scope::enter(claim.claim());
            inner
                .record_tokens_all_exclusive(5, &[8001, 8002, 8003, 8004])
                .expect("SWA-only shortage must reclaim idle SWA owner seq 4 and succeed");
        }
        {
            let rt = inner.paged.as_ref().unwrap();
            assert!(
                !rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .live_seq_ids()
                    .contains(&4),
                "idle SWA owner seq 4 must have been reclaimed"
            );
            assert!(
                rt.state_store.store.get(unrelated_ord_id).is_some(),
                "SWA-only idle-owner reclaim must NOT evict unrelated Ordinary StateStore entry"
            );
            assert!(
                rt.state_store.store.get(unrelated_cp_id).is_some(),
                "SWA-only idle-owner reclaim must NOT evict unrelated Checkpoint StateStore entry"
            );
        }
    }

    /// Codex Round 2 Finding 1 wiring regression: `finalize_paged_turn` sets
    /// `CaptureOptions::allow_staging_wait = true` ONLY when no other scheduled lane is active on
    /// the shared model thread (`rt.active_scheduled_seqs.iter().all(|&id| id == seq_id)`).
    /// - Contended turn-end (another lane `seq 10` is in `active_scheduled_seqs`, even after
    ///   `scheduled_turn_closed(seq_1)` removed `seq 1` so `active_scheduled_seqs == {10}`):
    ///   `finalize_paged_turn` returns without waiting when staging is busy, allowing
    ///   `seq 10` to advance without stalling!
    /// - Uncontended turn-end (`active_scheduled_seqs` has no other lane): `finalize_paged_turn`
    ///   waits briefly for a fast-completing write (~30ms) to release staging and publishes its
    ///   turn-end `Ordinary` state direct-to-SSD!
    #[test]
    fn finalize_paged_turn_allows_staging_wait_only_when_uncontended() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::backend::PagedBackend;
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::{
            CaptureOptions, Inkling2StateGeometry, STAGING_WAIT_OVERRIDE,
        };

        // The writer stays paused through part 2, so a contended turn that waited would return
        // only at this limit; part 3's write lands far inside it however slow the disk is.
        const STAGING_WAIT: Duration = Duration::from_secs(10);
        struct StagingWaitGuard(Option<Duration>);
        impl Drop for StagingWaitGuard {
            fn drop(&mut self) {
                STAGING_WAIT_OVERRIDE.with(|cell| cell.set(self.0));
            }
        }
        let _staging_wait =
            StagingWaitGuard(STAGING_WAIT_OVERRIDE.with(|cell| cell.replace(Some(STAGING_WAIT))));

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r2-f1-finalize-wait-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Warning);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 341,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            4,
            16,
            16,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let toks_busy: Vec<u32> = (100u32..164u32).collect();
        let toks_contended: Vec<u32> = (200u32..264u32).collect();
        let toks_uncontended: Vec<u32> = (300u32..364u32).collect();
        let toks_peer: Vec<u32> = (400u32..436u32).collect();

        // 1. Seed a paused in-flight direct-to-SSD write that holds `staging`, plus peer lane 10
        //    and finalizing turns 1 (contended) and 2 (uncontended).
        let pause = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(9).unwrap();
            rt.coordinator.record_tokens_all(9, &toks_busy).unwrap();
            rt.coordinator.reset_scheduled_request(10).unwrap();
            rt.coordinator.record_tokens_all(10, &toks_peer).unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator
                .record_tokens_all(1, &toks_contended)
                .unwrap();
            rt.conv_states.insert(1, conv.clone());
            rt.record_block_boundary_conv(1, 64);
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator
                .record_tokens_all(2, &toks_uncontended)
                .unwrap();
            rt.conv_states.insert(2, conv.clone());
            rt.record_block_boundary_conv(2, 64);

            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer");
            rt.state_store
                .capture_boundary_with_window_and_options(
                    &mut rt.coordinator,
                    &conv,
                    9,
                    &toks_busy,
                    64,
                    951,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 341)),
                    CaptureOptions::default(),
                )
                .expect("seed busy staging")
                .expect("id_busy");
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            pause
        };

        // 2. Contended `finalize_paged_turn` for seq 1 while peer seq 10 is active
        //    (mirroring `finish_completed`, where `scheduled_turn_closed(1)` already removed 1,
        //    leaving `active_scheduled_seqs == {10}`!): MUST return without waiting!
        inner.set_active_scheduled_seqs(&[1, 10]);
        inner.scheduled_turn_closed(1);
        inner.activate_paged_seq(1).unwrap();
        let t_contended = Instant::now();
        inner.finalize_paged_turn(true, 952);
        let contended_elapsed = t_contended.elapsed();
        assert!(
            contended_elapsed < STAGING_WAIT,
            "contended finalize_paged_turn must NOT wait for staging while peer lane 10 is active (elapsed={contended_elapsed:?})"
        );
        {
            let rt = inner.paged.as_mut().unwrap();
            let mut q = toks_contended.clone();
            q.push(999);
            assert!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &q, 952)
                    .is_none(),
                "contended finalize_paged_turn must skip SSD capture when staging is busy"
            );
            // Peer decode lane 10 advances freely.
            rt.coordinator.record_tokens_all(10, &[888]).unwrap();
            assert_eq!(
                rt.coordinator.request_token_count_all(10).unwrap(),
                toks_peer.len() as u32 + 1
            );
        }

        // 3. Uncontended `finalize_paged_turn` for seq 2 (`active_scheduled_seqs` empty after
        //    peer seq 10 closes): MUST wait briefly (~30ms) for `pause` to release staging and
        //    publish seq 2's turn-end Ordinary state direct-to-SSD!
        inner.scheduled_turn_closed(10);
        inner.activate_paged_seq(2).unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            drop(pause);
        });
        inner.finalize_paged_turn(true, 953);
        releaser.join().expect("releaser");
        {
            let rt = inner.paged.as_mut().unwrap();
            let mut q = toks_uncontended.clone();
            q.push(999);
            assert!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &q, 953)
                    .is_some(),
                "uncontended finalize_paged_turn must wait briefly for staging and publish turn-end state"
            );
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10)),
                "flushing both direct-to-SSD publishes must succeed"
            );
            assert_eq!(rt.state_store.disk_counters().disk_state_publications, 2);
        }

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 3 Finding 1 regression:
    /// When a disk-only hit parked in `WaitingForStaging` wakes up in `StagingReady` after its
    /// hot Global KV blocks were evicted AND the Global KV pool is full so
    /// `start_global_chain_prefetch` returns `ChainPrefetchStart::Refused`, `land_parked_restore_impl`
    /// MUST NOT return `Err` (which fails the entire request without a governor lane denial).
    /// Instead it drops `ReadWait` and falls back cleanly to cold prefill (`Ok(Some(...))` with
    /// `effective_cached_prefix_len == 0` and `reuse_cache == true`).
    #[test]
    fn staging_ready_restore_falls_back_cold_on_chain_prefetch_refused() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefixAdmission,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::model::Inkling2Inner;
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::{
            Inkling2RestorePhase, Inkling2StateGeometry, start_global_chain_prefetch,
        };
        use mlx_core::transformer::paged_kv_cache_adapter::{
            ChainPrefetchStart, RestoreUploadBudget,
        };

        const SALT_HIT: u64 = 941;
        const SALT_BUSY: u64 = 942;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r3-f1-staging-refused-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Warning);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 332,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        // Tight 4-block Global KV pool (fixed max = 4) with room for 8 concurrent SWA sequences.
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            8,
            4,
            4,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let prefix_hit: Vec<u32> = (1000u32..1064u32).collect();
        let mut query_hit = prefix_hit.clone();
        query_hit.extend(1100u32..1108u32);
        let prefix_busy: Vec<u32> = (2000u32..2032u32).collect();
        let filler_a: Vec<u32> = (3000u32..3064u32).collect();
        let filler_b: Vec<u32> = (4000u32..4032u32).collect();

        // 1. Capture a 64-token (2-block) disk-only Ordinary anchor (`SALT_HIT`) and flush both
        //    its state blob AND Global KV chain durably to SSD, then release `seq 1` so its 2
        //    Global KV blocks remain hot in RAM prefix cache but evictable.
        let id_hit = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &prefix_hit).unwrap();
            let id = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &prefix_hit,
                    64,
                    SALT_HIT,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 332)),
                )
                .expect("capture id_hit")
                .expect("id_hit");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10)),
                "id_hit blob + KV chain must flush cleanly to SSD"
            );
            let _ = rt.coordinator.release_request_all(1);
            assert!(rt.state_store.store.get(id).unwrap().ram().is_none());
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id));
            id
        };

        // 2. Pause writer and trigger an unrelated 32-token (1-block) direct-to-SSD write so
        //    `staging` is busy (`!staging_free()`) while `id_hit`'s Global KV chain is still hot.
        let pause = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &prefix_busy).unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer");
            let id_busy = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &prefix_busy,
                    32,
                    SALT_BUSY,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 332)),
                )
                .expect("capture id_busy")
                .expect("id_busy");
            assert_ne!(id_busy, id_hit);
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id_hit));
            pause
        };

        // 3. Contended admission for `seq 3` querying `SALT_HIT` parks in `WaitingForStaging`.
        let admission = HybridSchedulerBackend::prepare_contended_prefix(
            &mut inner,
            3,
            &query_hit,
            &[],
            true,
            SALT_HIT,
            32,
        )
        .expect("prepare_contended_prefix must park in WaitingForStaging");
        let mut restore = match admission {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("contended admission must park while staging is held")
            }
        };
        assert!(matches!(
            restore.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .read_waiters(),
            1
        );

        // 4. While parked in `WaitingForStaging`, pin all 4 Global KV blocks across live sequences
        //    (`seq 2`: 1 block, `seq 10`: 2 blocks, `seq 11`: 1 block), evicting `id_hit`'s hot
        //    Global KV blocks from RAM AND exhausting free/evictable blocks so
        //    `start_global_chain_prefetch` MUST return `ChainPrefetchStart::Refused { blocks: 2 }`.
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(10).unwrap();
            rt.coordinator.record_tokens_all(10, &filler_a).unwrap();
            rt.coordinator.reset_scheduled_request(11).unwrap();
            rt.coordinator.record_tokens_all(11, &filler_b).unwrap();
            assert!(
                !rt.state_store.chain_is_hot(&rt.coordinator, id_hit),
                "id_hit hot Global KV blocks must have been evicted"
            );
            assert_eq!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &query_hit, SALT_HIT)
                    .map(|h| (h.id, h.depth)),
                Some((id_hit, 64)),
                "id_hit must remain restorable from SSD after RAM KV eviction"
            );
            assert_eq!(
                rt.coordinator.full_adapter().takeable_blocks(),
                0,
                "Global KV pool must be completely pinned so chain prefetch returns Refused"
            );
        }

        // 5. Release the writer and poll until staging frees -> `StagingReady`.
        drop(pause);
        let mut uploads = RestoreUploadBudget::per_pass();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
            assert!(
                Instant::now() < deadline,
                "parked WaitingForStaging restore must transition to StagingReady"
            );
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                3,
                &mut restore,
                &mut uploads,
                &query_hit,
                &[],
                false,
            )
            .expect("poll waiting_for_staging");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(restore.phase, Inkling2RestorePhase::StagingReady));

        // Prove `start_global_chain_prefetch` returns `ChainPrefetchStart::Refused { blocks: 2 }`
        // right at landing (not `Unavailable` or `Hot`).
        {
            let rt = inner.paged.as_mut().unwrap();
            assert!(!rt.state_store.chain_is_hot(&rt.coordinator, id_hit));
            assert_eq!(rt.coordinator.full_adapter().takeable_blocks(), 0);
            let state_key = rt.state_store.disk.as_ref().and_then(|d| {
                rt.state_store
                    .store
                    .get(id_hit)
                    .and_then(|e| d.state_key(e))
            });
            let probe = start_global_chain_prefetch(
                rt.coordinator.full_adapter_mut(),
                &query_hit,
                64,
                SALT_HIT,
                state_key,
            );
            assert!(
                matches!(probe, Some(ChainPrefetchStart::Refused { blocks: 2 })),
                "expected start_global_chain_prefetch to return ChainPrefetchStart::Refused {{ blocks: 2 }}"
            );
        }

        // 6. Landing MUST NOT fail with `Err` on `ChainPrefetchStart::Refused`: it must drop
        //    `ReadWait` and fall back cleanly to cold prefill (`effective_cached_prefix_len == 0`).
        let landed = inner
            .land_parked_restore_impl(3, &mut restore, &query_hit, false)
            .expect("StagingReady ChainPrefetchStart::Refused must fall back cleanly to cold")
            .expect("cold ScheduledRestoreResult");
        assert_eq!(landed.prefix.effective_cached_prefix_len, 0);
        assert_eq!(landed.prefix.suffix_len, query_hit.len());
        assert!(landed.prefix.reuse_cache);
        assert_eq!(landed.bytes_restored, 0);
        assert!(matches!(restore.phase, Inkling2RestorePhase::Cold));
        assert!(restore.read_wait.is_none());
        drop(restore);
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(rt.state_store.disk.as_ref().unwrap().read_waiters(), 0);
            assert!(
                rt.coordinator.full_adapter().block_refusal_for(3).is_none(),
                "clean cold fallback must not leave a stale block refusal on seq 3"
            );
        }
        if let Some(rt) = inner.paged.as_mut() {
            let _ = rt
                .state_store
                .close_cache(&rt.coordinator, Instant::now() + Duration::from_secs(5));
        }
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 3 Finding 3 regression (`scheduler.rs`):
    /// `HybridSchedulerBackend::tick_state_disk` AND `HybridSchedulerBackend::dflash2_state_status`
    /// both flush asynchronous direct-to-SSD failures (blob write failure OR KV-chain failure)
    /// into `Governor::publications_refused(model_id)` **exact once** per failed save, with zero
    /// double-counting across repeated calls, while a succeeding direct-to-SSD landing leaves
    /// `publications_refused` unchanged.
    #[test]
    fn dflash2_state_status_and_tick_state_disk_flush_async_direct_ssd_failures_to_governor() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::state_disk::Tick;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-r3-f3-gov-flush-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Warning);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 333,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            4,
            16,
            16,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let toks_a: Vec<u32> = (5100u32..5164u32).collect();
        let toks_b: Vec<u32> = (5200u32..5264u32).collect();
        let toks_c: Vec<u32> = (5300u32..5364u32).collect();

        // 1. Blob write failure flushed via `tick_state_disk(Tick::Poll)` -> exact +1.
        let pause_a = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &toks_a).unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer A");
            let id_a = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &toks_a,
                    64,
                    951,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 333)),
                )
                .expect("capture id_a")
                .expect("id_a");
            assert!(rt.state_store.store.get(id_a).unwrap().ram().is_none());
            let model_tid = std::thread::current().id();
            rt.state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .set_space_override_for_test(Some(Box::new(move || {
                    if std::thread::current().id() == model_tid {
                        Ok((1 << 30, 512 << 20))
                    } else {
                        Ok((1 << 30, 0))
                    }
                })));
            pause
        };
        drop(pause_a);
        let dl_a = Instant::now() + Duration::from_secs(10);
        while inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk
            .as_ref()
            .unwrap()
            .writing()
        {
            assert!(
                Instant::now() < dl_a,
                "timed out waiting for blob failure A"
            );
            let _ = inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .await_landing(dl_a);
            let _ = HybridSchedulerBackend::tick_state_disk(&mut inner, Tick::Poll);
        }
        assert_eq!(
            gov.publications_refused(333),
            1,
            "tick_state_disk must flush async direct-to-SSD blob failure to Governor (exact 1)"
        );
        // Repeated `tick_state_disk` and `dflash2_state_status` MUST NOT double-count.
        let _ = HybridSchedulerBackend::tick_state_disk(&mut inner, Tick::Poll);
        let _ = HybridSchedulerBackend::dflash2_state_status(&inner).expect("status");
        assert_eq!(gov.publications_refused(333), 1);

        // 2. KV-chain failure settled via `state_store.poll_offload` (without `tick_state_disk`)
        //    is flushed into `gov` by `dflash2_state_status(&inner)` -> exact +1 (1 -> 2).
        let id_b = {
            let rt = inner.paged.as_mut().unwrap();
            rt.state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .set_space_override_for_test(None);
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &toks_b).unwrap();
            let id_b = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &toks_b,
                    64,
                    952,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 333)),
                )
                .expect("capture id_b")
                .expect("id_b");
            let dl_blob = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < dl_blob, "timed out waiting for id_b blob");
                let _ = rt.state_store.disk.as_ref().unwrap().await_landing(dl_blob);
                let _ = rt.state_store.poll_offload(&rt.coordinator);
            }
            assert!(
                rt.state_store
                    .store
                    .get(id_b)
                    .unwrap()
                    .disk()
                    .is_some_and(|c| c.landed && c.chain_owed)
            );
            let model_tid = std::thread::current().id();
            rt.state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .set_space_override_for_test(Some(Box::new(move || {
                    if std::thread::current().id() == model_tid {
                        Ok((1 << 30, 512 << 20))
                    } else {
                        Ok((1 << 30, 0))
                    }
                })));
            let dl_chain = Instant::now() + Duration::from_secs(10);
            while rt.state_store.store.get(id_b).is_some() {
                assert!(
                    Instant::now() < dl_chain,
                    "timed out waiting for id_b KV chain failure"
                );
                let _ = rt.state_store.chain_step(&rt.coordinator, dl_chain);
                let _ = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .await_landing(dl_chain);
                let _ = rt.state_store.poll_offload(&rt.coordinator);
            }
            rt.state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .set_space_override_for_test(None);
            id_b
        };
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .get(id_b)
                .is_none()
        );
        assert_eq!(gov.publications_refused(333), 1);
        let _ = HybridSchedulerBackend::dflash2_state_status(&inner).expect("status after chain");
        assert_eq!(
            gov.publications_refused(333),
            2,
            "dflash2_state_status must flush async direct-to-SSD KV-chain failure to Governor (exact +1)"
        );
        let _ = HybridSchedulerBackend::dflash2_state_status(&inner).expect("status repeat");
        assert_eq!(
            gov.publications_refused(333),
            2,
            "repeated dflash2_state_status must not double-count"
        );

        // 3. Succeeding direct-to-SSD publish via `tick_state_disk` + `dflash2_state_status`
        //    leaves `gov.publications_refused(333)` unchanged at 2.
        let id_c = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(3).unwrap();
            rt.coordinator.record_tokens_all(3, &toks_c).unwrap();
            rt.state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    3,
                    &toks_c,
                    64,
                    953,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 333)),
                )
                .expect("capture id_c")
                .expect("id_c")
        };
        let dl_c = Instant::now() + Duration::from_secs(10);
        while inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .store
            .get(id_c)
            .is_some_and(|e| e.disk().is_some_and(|c| !c.landed || c.chain_owed))
        {
            assert!(Instant::now() < dl_c, "timed out landing id_c");
            let _ = HybridSchedulerBackend::tick_state_disk(
                &mut inner,
                Tick::Full { command_pages: 0 },
            );
            if inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .get(id_c)
                .is_some_and(|e| e.disk().is_some_and(|c| !c.landed || c.chain_owed))
            {
                let _ = inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .await_landing(dl_c);
            }
        }
        let status = HybridSchedulerBackend::dflash2_state_status(&inner).expect("final status");
        assert_eq!(status.disk_state_publications, 1);
        assert_eq!(
            gov.publications_refused(333),
            2,
            "successful direct-to-SSD landing must not advance Governor::publications_refused"
        );

        if let Some(rt) = inner.paged.as_mut() {
            let _ = rt
                .state_store
                .close_cache(&rt.coordinator, Instant::now() + Duration::from_secs(5));
        }
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 5 Finding 1 regression:
    /// When a `StagingReady` waiter wakes up with a hot Global KV chain while another active
    /// scheduled lane occupies all Group 1 SWA blocks (and SWA cannot grow), `install_state_hit_sync`
    /// returns `Err(err)` matching `is_paged_allocation_blocked(&err.reason)` without recording a
    /// Governor lane denial. `land_parked_restore_impl` MUST NOT fail the request with `Err`: it
    /// must release any partial `seq_id` allocation / `seq_use` / block refusal, drop `read_wait`,
    /// transition to `Inkling2RestorePhase::Cold`, and fall back cleanly to cold prefill
    /// (`Ok(Some(...))` with `effective_cached_prefix_len == 0` and `reuse_cache == true`), while
    /// any non-allocation error from `install_state_hit_sync` still propagates as `Err`.
    #[test]
    fn staging_ready_restore_falls_back_cold_on_temporary_swa_shortage() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefixAdmission,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::model::Inkling2Inner;
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::{
            Inkling2Restore, Inkling2RestorePhase, Inkling2StateGeometry,
        };
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

        const SALT_HIT: u64 = 951;
        const SALT_BUSY: u64 = 952;

        struct ResetInstallHookGuard;
        impl Drop for ResetInstallHookGuard {
            fn drop(&mut self) {
                super::FAIL_INSTALL_STATE_HIT_SEQ.with(|c| c.set(None));
            }
        }

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r5-f1-staging-swa-shortage-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Warning);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 351,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        // Tight fixed Group 1 SWA pool (`max_concurrent_sequences = 1`, `sliding_window = 64`)
        // paired with a generous 32-block Group 0 Global KV pool so `id_hit`'s Global KV chain
        // stays hot while an active scheduled lane can exhaust all Group 1 SWA blocks.
        let mut inner = build_synthetic_dflash2_inner_with_window(64, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            1,  // tiny fixed Group 1 SWA pool
            32, // generous Group 0 Global KV pool
            32,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let prefix_hit: Vec<u32> = (1000u32..1064u32).collect();
        let mut query_hit = prefix_hit.clone();
        query_hit.extend(1100u32..1108u32);
        let prefix_busy: Vec<u32> = (2000u32..2032u32).collect();

        // 1. Capture a 64-token disk-only Ordinary anchor (`SALT_HIT`) and flush it to SSD, then
        //    release `seq 1` so its Global KV blocks remain hot while Group 1 SWA is free.
        let id_hit = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &prefix_hit).unwrap();
            let id = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &prefix_hit,
                    64,
                    SALT_HIT,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 351)),
                )
                .expect("capture id_hit")
                .expect("id_hit");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10)),
                "id_hit blob + KV chain must flush cleanly to SSD"
            );
            let _ = rt.coordinator.release_request_all(1);
            assert!(rt.state_store.store.get(id).unwrap().ram().is_none());
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id));
            id
        };

        // 2. Pause writer and trigger an unrelated direct-to-SSD write on `seq 2` so `staging` is
        //    busy while `id_hit`'s Global KV chain stays hot.
        let pause = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &prefix_busy).unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer");
            let id_busy = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &prefix_busy,
                    32,
                    SALT_BUSY,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 351)),
                )
                .expect("capture id_busy")
                .expect("id_busy");
            assert_ne!(id_busy, id_hit);
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id_hit));
            pause
        };

        // 3. Contended admission for `seq 3` parks in `WaitingForStaging` with a `ReadWait` guard.
        let admission = HybridSchedulerBackend::prepare_contended_prefix(
            &mut inner,
            3,
            &query_hit,
            &[],
            true,
            SALT_HIT,
            32,
        )
        .expect("prepare_contended_prefix must park in WaitingForStaging");
        let mut restore = match admission {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("contended admission must park while staging is held")
            }
        };
        assert!(matches!(
            restore.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .read_waiters(),
            1
        );

        // 4. Release writer and poll until staging frees -> `StagingReady`.
        drop(pause);
        let mut uploads = RestoreUploadBudget::per_pass();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
            assert!(
                Instant::now() < deadline,
                "parked WaitingForStaging restore must transition to StagingReady"
            );
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                3,
                &mut restore,
                &mut uploads,
                &query_hit,
                &[],
                false,
            )
            .expect("poll waiting_for_staging");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(restore.phase, Inkling2RestorePhase::StagingReady));

        // 5. Occupy ALL Group 1 SWA blocks with active scheduled lanes while `id_hit`'s Global KV
        //    chain stays hot and Group 0 still has plenty of free blocks.
        let active_lanes: Vec<u32> = {
            let rt = inner.paged.as_mut().unwrap();
            let swa_free = rt
                .coordinator
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            if swa_free > 0 {
                let filler_tokens: Vec<u32> = (5000u32..5000u32 + swa_free * 32).collect();
                rt.coordinator.reset_scheduled_request(10).unwrap();
                rt.coordinator
                    .record_tokens_all(10, &filler_tokens)
                    .unwrap();
            }
            assert_eq!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                0,
                "Group 1 SWA pool must have 0 free blocks"
            );
            assert!(
                rt.coordinator
                    .full_adapter()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks
                    >= 4,
                "Group 0 Global KV pool must still have plenty of free blocks"
            );
            assert!(
                rt.state_store.chain_is_hot(&rt.coordinator, id_hit),
                "id_hit Global KV chain must still be hot at StagingReady landing"
            );
            rt.coordinator.sliding_adapter().unwrap().live_seq_ids()
        };
        assert!(!active_lanes.is_empty());
        inner.set_active_scheduled_seqs(&active_lanes);

        // Prove `install_state_hit_sync` itself hits `is_paged_allocation_blocked` right now.
        let hit_probe = {
            let rt = inner.paged.as_ref().unwrap();
            rt.state_store
                .lookup_deepest_restorable(&rt.coordinator, &query_hit, SALT_HIT)
                .expect("id_hit must remain restorable")
        };
        assert_eq!((hit_probe.id, hit_probe.depth), (id_hit, 64));
        let probe_err = inner
            .install_state_hit_sync(99, &query_hit, &[], SALT_HIT, hit_probe, false)
            .expect_err(
                "install_state_hit_sync must return Err when active lanes hold all SWA blocks",
            );
        assert!(
            super::is_paged_allocation_blocked(&probe_err.reason),
            "expected is_paged_allocation_blocked from SWA shortage, got: {}",
            probe_err.reason
        );

        // 6. Landing `seq 3` MUST NOT return `Err`: it must fall back cleanly to cold prefill with
        //    zero leaked blocks / `seq_use` / `read_wait`, while keeping active lanes untouched.
        let landed = inner
            .land_parked_restore_impl(3, &mut restore, &query_hit, false)
            .expect("StagingReady SWA shortage must fall back cleanly to cold instead of failing")
            .expect("cold ScheduledRestoreResult");
        assert_eq!(landed.prefix.effective_cached_prefix_len, 0);
        assert_eq!(landed.prefix.suffix_len, query_hit.len());
        assert!(landed.prefix.reuse_cache);
        assert_eq!(landed.bytes_restored, 0);
        assert!(matches!(restore.phase, Inkling2RestorePhase::Cold));
        assert!(restore.read_wait.is_none());
        drop(restore);

        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(
                rt.state_store.disk.as_ref().unwrap().read_waiters(),
                0,
                "read_wait must not leak after cold fallback"
            );
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_table_for(3)
                    .map_or(0, |t| t.blocks().len()),
                0,
                "seq 3 must not retain leaked Group 0 blocks"
            );
            assert_eq!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_table_for(3)
                    .map_or(0, |t| t.blocks().len()),
                0,
                "seq 3 must not retain leaked Group 1 SWA blocks"
            );
            assert!(
                !rt.state_store
                    .store
                    .in_use(rt.state_store.store.get(id_hit).unwrap().mark()),
                "seq 3 must not leak a StateStore seq_use pin on id_hit"
            );
            assert!(
                rt.coordinator.full_adapter().block_refusal_for(3).is_none(),
                "clean cold fallback must not leave a stale Group 0 refusal on seq 3"
            );
            assert!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_refusal_for(3)
                    .is_none(),
                "clean cold fallback must not leave a stale Group 1 refusal on seq 3"
            );
            let swa_live_after = rt.coordinator.sliding_adapter().unwrap().live_seq_ids();
            for active in &active_lanes {
                assert!(
                    swa_live_after.contains(active),
                    "active scheduled lane {active} must remain untouched"
                );
            }
        }

        // 7. Contrast: a non-allocation `Err` from `install_state_hit_sync` MUST still propagate!
        let _hook_guard = ResetInstallHookGuard;
        super::FAIL_INSTALL_STATE_HIT_SEQ.with(|c| c.set(Some(4)));
        let mut restore_err = Inkling2Restore::waiting_for_staging(SALT_HIT, None, 0.0, false);
        restore_err.phase = Inkling2RestorePhase::StagingReady;
        let Err(err) = inner.land_parked_restore_impl(4, &mut restore_err, &query_hit, false)
        else {
            panic!(
                "non-allocation install_state_hit_sync error must propagate out of StagingReady"
            );
        };
        assert!(
            !super::is_paged_allocation_blocked(&err.reason),
            "injected error must be non-allocation, got: {}",
            err.reason
        );
        assert!(
            err.reason
                .contains("injected non-allocation install_state_hit_sync failure"),
            "unexpected propagated error: {}",
            err.reason
        );
        drop(_hook_guard);

        if let Some(rt) = inner.paged.as_mut() {
            let _ = rt
                .state_store
                .close_cache(&rt.coordinator, Instant::now() + Duration::from_secs(5));
        }
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 6 Finding 1 regression:
    /// When a matched anchor is disk-only (`entry.ram().is_none()`), `install_state_hit_sync`
    /// MUST check `Governor` pressure BEFORE calling `load_anchor` -> `decode_from` (which would
    /// transiently allocate ~85 MiB of host RAM):
    /// - Under `Pressure::Critical`: returns `Ok(None)` immediately with `ssd_hits == 0` even when
    ///   the Global KV chain is already hot and pool capacity is ample (proving the early guard
    ///   prevented decode, not pool-growth refusal!).
    /// - Under `Pressure::Warning`: proceeds normally (`Ok(Some(depth))`, `ssd_hits == 1`).
    /// - A RAM-backed anchor (`entry.ram().is_some()`) under `Pressure::Critical` with hot Global
    ///   KV chain still succeeds via `Arc` clone (`ssd_hits` unchanged, `ram_hits` increments).
    #[test]
    fn install_state_hit_sync_skips_ssd_decode_under_critical_pressure() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::Inkling2StateGeometry;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r6-f1-critical-ssd-decode-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();

        let fp = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"inkling2-r6-f1-critical-ssd-decode-v1".as_slice(),
        ]);
        let make_identity = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Normal);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 611,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            8,
            16, // ample initial runway (16 blocks > 4 blocks needed!)
            16,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, make_identity).is_some());

        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        const SALT_SSD: u64 = 61101;
        const SALT_RAM: u64 = 61102;
        let tokens_ssd: Vec<u32> = (7100u32..7228u32).collect();
        let query_ssd: Vec<u32> = (7100u32..7232u32).collect();
        let tokens_ram: Vec<u32> = (7400u32..7464u32).collect();
        let query_ram: Vec<u32> = (7400u32..7468u32).collect();

        // 1. Capture 128-token Ordinary anchor on seq 1, flush durably to SSD, then drop RAM so
        //    the anchor is disk-only while its Global KV chain stays hot in GPU RAM!
        let ssd_id = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &tokens_ssd).unwrap();
            let id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_ssd,
                    128,
                    SALT_SSD,
                    StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .expect("ssd_id");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10))
            );
            rt.state_store.store.drop_ram(id);
            rt.state_store.sync_marks(&rt.coordinator);
            rt.state_store.sync_host_budget();
            assert!(rt.state_store.store.get(id).unwrap().ram().is_none());
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id));
            id
        };

        // Also seed a RAM-backed anchor on seq 2 for contrast.
        let ram_id = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &tokens_ram).unwrap();
            let id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens_ram,
                    64,
                    SALT_RAM,
                    StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .expect("ram_id");
            assert!(rt.state_store.store.get(id).unwrap().ram().is_some());
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id));
            id
        };

        // 2. Under `Pressure::Critical`, `install_state_hit_sync` on disk-only `ssd_id` MUST
        //    return `Ok(None)` immediately without calling `load_anchor` (`ssd_hits == 0`)!
        io.set_pressure(Pressure::Critical);
        let hit_ssd = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .lookup_deepest_restorable(
                &inner.paged.as_ref().unwrap().coordinator,
                &query_ssd,
                SALT_SSD,
            )
            .expect("disk-only hit");
        assert_eq!(hit_ssd.id, ssd_id);
        let res_critical = inner
            .install_state_hit_sync(10, &query_ssd, &[], SALT_SSD, hit_ssd, false)
            .expect("install_state_hit_sync under Critical");
        assert_eq!(
            res_critical, None,
            "disk-only anchor under Critical pressure must return Ok(None) without decoding"
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .ssd_hits,
            0,
            "Critical pressure guard must prevent load_anchor / decode_from entirely"
        );

        // 3. Contrast: RAM-backed `ram_id` under `Pressure::Critical` does NOT need SSD decode
        //    and still restores via cheap Arc clone (`ssd_hits` remains 0, `ram_hits == 1`).
        let hit_ram = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .lookup_deepest_restorable(
                &inner.paged.as_ref().unwrap().coordinator,
                &query_ram,
                SALT_RAM,
            )
            .expect("ram hit");
        assert_eq!(hit_ram.id, ram_id);
        let res_ram_critical = inner
            .install_state_hit_sync(11, &query_ram, &[], SALT_RAM, hit_ram, false)
            .expect("RAM hit under Critical");
        assert_eq!(res_ram_critical, Some(64));
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .ssd_hits,
            0
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .ram_hits,
            1
        );

        // 4. Flip to `Pressure::Warning`: disk-only `ssd_id` now decodes and restores cleanly!
        io.set_pressure(Pressure::Warning);
        let res_warning = inner
            .install_state_hit_sync(12, &query_ssd, &[], SALT_SSD, hit_ssd, false)
            .expect("install_state_hit_sync under Warning");
        assert_eq!(
            res_warning,
            Some(128),
            "disk-only anchor under Warning must decode and restore full prefix"
        );
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .ssd_hits,
            1
        );

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 7 Finding 1 regression:
    /// When `install_state_hit_sync` enters under `Pressure::Warning` while the reusable staging
    /// buffer is occupied by an in-flight write, and Governor pressure escalates to
    /// `Pressure::Critical` before staging frees (or immediately before `decode_from` inside
    /// `load_anchor_with_guard`), it MUST abort cleanly with `Ok(None)`, `ssd_hits == 0`,
    /// zero decode allocation, and the staging buffer returned (`staging_free() == true`).
    #[test]
    fn install_state_hit_sync_aborts_ssd_decode_when_pressure_escalates_to_critical_during_wait() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::{CaptureOptions, Inkling2StateGeometry};
        use std::sync::atomic::Ordering;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r7-f1-critical-escalate-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();

        let fp = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"inkling2-r7-f1-critical-escalate-v1".as_slice(),
        ]);
        let make_identity = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Normal);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 612,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            8,
            16,
            16,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, make_identity).is_some());

        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        const SALT_SSD: u64 = 61201;
        const SALT_OTHER: u64 = 61202;
        let tokens_ssd: Vec<u32> = (8100u32..8228u32).collect();
        let query_ssd: Vec<u32> = (8100u32..8232u32).collect();
        let tokens_other: Vec<u32> = (8400u32..8464u32).collect();

        // 1. Seed a disk-only SSD anchor `ssd_id` whose Global KV chain remains hot in GPU RAM.
        let ssd_id = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &tokens_ssd).unwrap();
            let id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_ssd,
                    128,
                    SALT_SSD,
                    StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .expect("ssd_id");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10))
            );
            rt.state_store.store.drop_ram(id);
            rt.state_store.sync_marks(&rt.coordinator);
            rt.state_store.sync_host_budget();
            assert!(rt.state_store.store.get(id).unwrap().ram().is_none());
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id));
            id
        };

        // 2. Escalation during staging wait:
        //    Pause the SSD writer and enqueue an unrelated direct-to-SSD write under `Warning`
        //    so `staging_free() == false && writing() == true`. Start `install_state_hit_sync`
        //    under `Pressure::Warning`; once `read_waiters > 0` proves it entered the staging
        //    wait loop, flip pressure to `Pressure::Critical` and unpause the writer.
        io.set_pressure(Pressure::Warning);
        let (pause, read_waiters) = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &tokens_other).unwrap();
            let disk = rt.state_store.disk.as_ref().unwrap();
            let pause = disk
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer");
            let read_waiters = Arc::clone(&disk.engine.read_waiters);
            let other_id = rt
                .state_store
                .capture_boundary_with_window_and_options(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens_other,
                    64,
                    SALT_OTHER,
                    StateClass::Checkpoint,
                    None,
                    Some((gov, 612)),
                    CaptureOptions::default(),
                )
                .unwrap()
                .expect("direct-to-SSD write occupying staging");
            assert!(rt.state_store.store.get(other_id).unwrap().ram().is_none());
            let disk = rt.state_store.disk.as_ref().unwrap();
            assert!(!disk.staging_free(), "staging must be busy");
            assert!(disk.writing(), "writer must have an in-flight write");
            (pause, read_waiters)
        };

        let hit_ssd = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .lookup_deepest_restorable(
                &inner.paged.as_ref().unwrap().coordinator,
                &query_ssd,
                SALT_SSD,
            )
            .expect("disk-only hit");
        assert_eq!(hit_ssd.id, ssd_id);

        let io_bg = Arc::clone(&io);
        let escalator = std::thread::spawn(move || {
            let dl = Instant::now() + Duration::from_secs(5);
            while read_waiters.load(Ordering::Acquire) == 0 {
                assert!(
                    Instant::now() < dl,
                    "timed out waiting for load_anchor_with_guard to enter staging wait"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            io_bg.set_pressure(Pressure::Critical);
            drop(pause);
        });

        let res_escalated = inner
            .install_state_hit_sync(10, &query_ssd, &[], SALT_SSD, hit_ssd, false)
            .expect("install_state_hit_sync with mid-wait escalation");
        escalator.join().expect("escalator thread");

        assert_eq!(
            res_escalated, None,
            "pressure escalating to Critical during staging wait must abort cleanly with Ok(None)"
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(
                rt.state_store.disk_counters().ssd_hits,
                0,
                "mid-wait Critical escalation must abort before decode_from (ssd_hits == 0)"
            );
            let disk = rt.state_store.disk.as_ref().unwrap();
            assert!(
                disk.staging_free(),
                "staging buffer must be free after mid-wait abort"
            );
            assert_eq!(disk.engine.read_waiters(), 0);
        }

        // 3. Escalation immediately before `decode_from` (e.g. during SSD `read_exact` I/O):
        //    With staging already free, the 1st guard check (pre-wait) sees `false` and the
        //    2nd check (inside `read_into_staging` right before `decode_from`) returns `true`.
        {
            let rt = inner.paged.as_mut().unwrap();
            let guard_calls = std::sync::atomic::AtomicUsize::new(0);
            let res_pre_decode =
                rt.state_store
                    .load_anchor_with_guard(&rt.coordinator, ssd_id, || {
                        guard_calls.fetch_add(1, Ordering::AcqRel) >= 1
                    });
            assert!(
                res_pre_decode.is_none(),
                "pre-decode guard returning true must abort before decode_from"
            );
            assert_eq!(
                guard_calls.load(Ordering::Acquire),
                2,
                "guard must be checked pre-wait (call 1) and right before decode_from (call 2)"
            );
            assert_eq!(
                rt.state_store.disk_counters().ssd_hits,
                0,
                "pre-decode abort must not decode or increment ssd_hits"
            );
            assert!(
                rt.state_store.disk.as_ref().unwrap().staging_free(),
                "read_into_staging must return staging buffer on pre-decode abort"
            );
        }

        // 4. Control: under `Pressure::Warning`, `install_state_hit_sync` still decodes cleanly!
        io.set_pressure(Pressure::Warning);
        let res_warning = inner
            .install_state_hit_sync(11, &query_ssd, &[], SALT_SSD, hit_ssd, false)
            .expect("install_state_hit_sync under Warning");
        assert_eq!(res_warning, Some(128));
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .ssd_hits,
            1
        );

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 6 Finding 2 regression:
    /// After a direct-to-SSD replacement checkpoint blob lands (`staging_free() == true`,
    /// `landed == true`, `chain_owed == true`), its rollback predecessor `retire_prev_cp` MUST be
    /// protected from ALL scheduler/governor/exclusive reclaim paths:
    /// 1. `inkling2_victim_units` does not emit `prev_cp` (nor the pending replacement `cp2`).
    /// 2. `reclaim_entry_with_options` returns `ReclaimOutcome::Protected` for all
    ///    `(allow_wait, need_pages)` modes without touching or dropping RAM on `prev_cp`.
    /// 3. `inkling2_take_victim` on synthetic `Store(prev_cp)` / `StoreChain(prev_cp)` returns
    ///    `FreeOutcome::Short` with zero bytes/pages and leaves `prev_cp` intact in RAM.
    /// 4. `try_reclaim_one_for_exclusive` skips `prev_cp` (and `cp2`) and leaves `prev_cp` intact.
    #[test]
    fn pending_direct_publish_retire_prev_cp_protected_from_victim_reclaim_and_exclusive() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::governor::ledger::{
            CertainReuse, FreeOutcome, Need, Reserves, Stage, TakeRights, UnitKey, Victim,
            VictimQuery,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::{
            CaptureOptions, Inkling2StateGeometry, ReclaimOutcome,
        };

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r6-f2-protect-prev-cp-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();

        let fp = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"inkling2-r6-f2-protect-prev-cp-v1".as_slice(),
        ]);
        let make_identity = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: false,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Normal);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 612,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            8,
            8,
            16,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, make_identity).is_some());

        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        const SALT: u64 = 61201;
        let tokens_64: Vec<u32> = (8100u32..8164u32).collect();

        // 1. Seed RAM-only checkpoint `prev_cp` at depth 32 on seq 1 under `Pressure::Normal`.
        let prev_cp = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &tokens_64).unwrap();
            rt.state_store
                .capture_boundary_with_window_and_options(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_64,
                    32,
                    SALT,
                    StateClass::Checkpoint,
                    None,
                    Some((gov, 612)),
                    CaptureOptions {
                        keep_prev_checkpoint: false,
                        ..CaptureOptions::default()
                    },
                )
                .expect("prev_cp capture")
                .expect("prev_cp")
        };

        // 2. Flip to `Pressure::Warning` and enqueue direct-to-SSD replacement checkpoint `cp2` at
        //    depth 64 (`keep_prev_checkpoint: false`), then let ONLY `cp2`'s state blob land so
        //    `staging_free() == true`, `landed == true`, and `chain_owed == true`!
        io.set_pressure(Pressure::Warning);
        let cp2 = {
            let rt = inner.paged.as_mut().unwrap();
            let id = rt
                .state_store
                .capture_boundary_with_window_and_options(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_64,
                    64,
                    SALT,
                    StateClass::Checkpoint,
                    None,
                    Some((gov, 612)),
                    CaptureOptions {
                        keep_prev_checkpoint: false,
                        ..CaptureOptions::default()
                    },
                )
                .expect("cp2 direct-to-SSD capture")
                .expect("cp2");
            let dl = Instant::now() + Duration::from_secs(10);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < dl, "timed out waiting for cp2 state blob");
                let _ = rt.state_store.disk.as_ref().unwrap().await_landing(dl);
                let _ = rt.state_store.poll_offload(&rt.coordinator);
            }
            assert!(rt.state_store.disk.as_ref().unwrap().staging_free());
            assert!(
                rt.state_store
                    .store
                    .get(id)
                    .and_then(|e| e.disk())
                    .is_some_and(|c| c.landed && c.chain_owed)
            );
            assert!(
                rt.state_store
                    .is_protected_by_pending_direct_publish(prev_cp)
            );
            assert!(rt.state_store.is_protected_by_pending_direct_publish(id));
            id
        };
        assert_ne!(cp2, prev_cp);
        let host_before = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .host_resident_bytes();
        assert!(host_before > 0);

        // 3. `inkling2_victim_units` MUST NOT enumerate `prev_cp` or `cp2` under any query mode!
        let queries = [
            VictimQuery {
                need: Need {
                    bytes: 1 << 30,
                    pages: 0,
                    kv: false,
                    host_refused: false,
                },
                rights: TakeRights {
                    units: true,
                    waits_for_writes: false,
                    waits_for_landings: false,
                    in_use: true,
                    certain_reuse: CertainReuse::All,
                    reserves: Reserves::None,
                    rebuilt_pools: false,
                },
            },
            VictimQuery {
                need: Need {
                    bytes: 1 << 30,
                    pages: 16,
                    kv: true,
                    host_refused: false,
                },
                rights: TakeRights {
                    units: true,
                    waits_for_writes: true,
                    waits_for_landings: true,
                    in_use: true,
                    certain_reuse: CertainReuse::All,
                    reserves: Reserves::None,
                    rebuilt_pools: false,
                },
            },
        ];
        for query in &queries {
            let units = inner.inkling2_victim_units(query, &[]).into_units();
            assert!(
                !units.iter().any(|u| matches!(
                    u.key,
                    UnitKey::Store(id) | UnitKey::StoreChain(id) if id == prev_cp || id == cp2
                )),
                "inkling2_victim_units must skip pending direct publish & retire_prev_cp, got {units:?}"
            );
        }

        // 4. Direct `reclaim_entry_with_options` MUST return `Protected` and keep `prev_cp` RAM
        //    intact for ALL `(allow_wait, need_pages)` combinations!
        for allow_wait in [false, true] {
            for need_pages in [false, true] {
                let rt = inner.paged.as_mut().unwrap();
                let outcome = rt.state_store.reclaim_entry_with_options(
                    &rt.coordinator,
                    prev_cp,
                    allow_wait,
                    need_pages,
                );
                assert_eq!(
                    outcome,
                    ReclaimOutcome::Protected,
                    "reclaim_entry_with_options(allow_wait={allow_wait}, need_pages={need_pages}) must return Protected"
                );
                assert!(
                    rt.state_store
                        .store
                        .get(prev_cp)
                        .is_some_and(|e| e.ram().is_some()),
                    "prev_cp RAM must remain intact"
                );
                assert_eq!(rt.state_store.host_resident_bytes(), host_before);
            }
        }

        // 5. Direct `inkling2_take_victim` on synthetic `Store(prev_cp)` / `StoreChain(prev_cp)`
        //    MUST be a no-op (`FreeOutcome::Short`, 0 bytes, 0 pages) and leave `prev_cp` intact!
        for key in [UnitKey::Store(prev_cp), UnitKey::StoreChain(prev_cp)] {
            let synthetic = Victim {
                key,
                stamp: 0,
                bytes: host_before,
                pages: 1,
                stage: Stage::FreeNow,
                later: false,
            };
            let taken = inner.inkling2_take_victim(&queries[0], &synthetic, &[]);
            assert_eq!(taken.outcome, FreeOutcome::Short);
            assert_eq!(taken.now_bytes, 0);
            assert_eq!(taken.later_bytes, 0);
            assert_eq!(taken.pages, 0);
            let rt = inner.paged.as_ref().unwrap();
            assert!(
                rt.state_store
                    .store
                    .get(prev_cp)
                    .is_some_and(|e| e.ram().is_some())
            );
            assert_eq!(rt.state_store.host_resident_bytes(), host_before);
        }

        // 6. `try_reclaim_one_for_exclusive` MUST skip `prev_cp` (and `cp2`) and leave `prev_cp`
        //    intact in RAM!
        inner.paged.as_mut().unwrap().exclusive_turn_active = true;
        let mut reclaim_state = super::ExclusiveReclaimState::default();
        let reclaimed = inner.try_reclaim_one_for_exclusive(
            1,
            super::ExclusiveReclaimScope::Any,
            &mut reclaim_state,
            None,
        );
        assert!(
            !reclaimed,
            "try_reclaim_one_for_exclusive must not reclaim protected retire_prev_cp or cp2"
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            assert!(
                rt.state_store
                    .store
                    .get(prev_cp)
                    .is_some_and(|e| e.ram().is_some()),
                "prev_cp RAM must remain intact after try_reclaim_one_for_exclusive"
            );
            assert!(rt.state_store.store.get(cp2).is_some());
            assert_eq!(rt.state_store.host_resident_bytes(), host_before);
        }

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 8 Finding 2 regression (`state_disk.rs` + `scheduler.rs`):
    /// `scheduled_turn_closed(seq_id)` clears `seq_checkpoints` BEFORE `finalize_paged_turn` runs.
    /// When `finalize_paged_turn` subsequently executes a direct-to-SSD turn-end `Ordinary` save
    /// under tight SSD quota, `capture_boundary_to_disk` MUST still look up and pin the deepest
    /// disk-backed ancestor on `lineage` (`protect_prev_cp` + `_prev_hold`) BEFORE
    /// `enqueue_state(..., MakeRoom::Evict, ...)` while keeping `retire_prev_cp == None`:
    /// 1. Tight quota at blob stage (`cp1 + ord_blob > quota`): `ord` is refused with ZERO
    ///    evictions and `cp1` remains bit-exact restorable from SSD.
    /// 2. Tight quota at KV-chain stage (`cp1 + ord_blob <= quota < cp1 + ord_blob + k1`):
    ///    `ord`'s blob lands while `_prev_hold` pins `cp1`, `k1` fails with ZERO evictions, and
    ///    `cp1` remains bit-exact restorable from SSD.
    /// 3. Ample quota (Case B commit): `ord` commits durably and `cp1` is NOT retired (both stay
    ///    restorable from SSD).
    #[test]
    fn finalize_paged_turn_after_scheduled_turn_closed_protects_rolling_ssd_checkpoint() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::{EntryId, StateClass};
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::backend::PagedBackend;
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::models::inkling2::Inkling2Inner;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::{CaptureOptions, Inkling2StateGeometry};
        use mlx_paged_attn::ColdGroup;

        const SALT: u64 = 8201;
        let toks: Vec<u32> = (9100u32..9164u32).collect();
        let query_32: Vec<u32> = (9100u32..9133u32).collect();
        let query_64: Vec<u32> = (9100u32..9165u32).collect();

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r8-f2-finalize-protect-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).unwrap();

        let open_inner = |sub: &str, quota: u64, model_id: u64| {
            let sub_root = temp_root.join(sub);
            std::fs::create_dir_all(&sub_root).unwrap();
            let disk_opts = DiskTierOptions {
                cache_disk: CacheDisk::Bytes(quota),
                persistent: false,
                cache_dir: None,
                temp_root: Some(sub_root),
            };
            let hc = Arc::new(CacheLimitCoordinator::new_for_test());
            let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Warning);
            let gov: &'static Governor = Box::leak(Box::new(Governor::new(
                Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
            )));
            let reg = gov
                .register_model(ModelRegistration {
                    model_id,
                    hard_budget: 512 << 20,
                    untracked: 0,
                    page_bytes: 1 << 20,
                })
                .expect("reg");

            let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
            let recency = Arc::clone(&inner.cache_recency);
            let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
                &inner.config,
                default_inkling2_kv_format(),
                32,
                512,
                32,
                4,
                16,
                16,
                4,
                Arc::clone(&recency),
            )
            .expect("coord");
            let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
            let geom = Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator)
                .expect("geom");
            rt.state_store.set_geometry(geom);
            rt.state_store.attach_host_budget_to(Arc::clone(&hc));
            inner.paged = Some(rt);
            inner.memory_registration = Some(reg);
            assert!(
                inner.attach_state_disk(&disk_opts, || None).is_some(),
                "attach_state_disk must succeed for quota={quota}"
            );
            let conv = Inkling2ShortConvState::new(
                inner.config.num_layer_visits(),
                inner.config.sconv_kernel_size,
                inner.config.num_key_value_heads * inner.config.head_dim,
                inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .expect("conv");
            (inner, conv, gov)
        };

        let drain_entry = |inner: &mut Inkling2Inner, id: EntryId, msg: &str| {
            let dl = Instant::now() + Duration::from_secs(10);
            let rt = inner.paged.as_mut().unwrap();
            while rt.state_store.disk.as_ref().unwrap().writing()
                || rt
                    .state_store
                    .store
                    .get(id)
                    .is_some_and(|e| e.disk().is_some_and(|c| !c.landed || c.chain_owed))
            {
                assert!(Instant::now() < dl, "timed out: {msg}");
                let _ = rt.state_store.chain_step(&rt.coordinator, dl);
                let _ = rt.state_store.disk.as_ref().unwrap().await_landing(dl);
                let _ = rt.state_store.poll_offload(&rt.coordinator);
            }
        };

        let await_writing = |inner: &mut Inkling2Inner, msg: &str| {
            let dl = Instant::now() + Duration::from_secs(10);
            let rt = inner.paged.as_mut().unwrap();
            while rt.state_store.disk.as_ref().unwrap().writing() {
                assert!(Instant::now() < dl, "timed out: {msg}");
                let _ = rt.state_store.disk.as_ref().unwrap().await_landing(dl);
                let _ = rt.state_store.poll_offload(&rt.coordinator);
            }
            let _ = rt.state_store.poll_offload(&rt.coordinator);
        };

        // 0. Measure exact SSD footprints for rolling checkpoint `cp1` (depth 32: s1 + k0) and
        //    turn-end `finalize_paged_turn` save `ord` (depth 64: s2 + k1 alongside preserved cp1).
        let (cp1_footprint, ord_blob_bytes, k1_bytes) = {
            let (mut inner, conv, gov) = open_inner("measure", 64u64 << 20, 821);
            let cp1 = {
                let rt = inner.paged.as_mut().unwrap();
                rt.coordinator.reset_scheduled_request(1).unwrap();
                rt.coordinator.record_tokens_all(1, &toks).unwrap();
                rt.conv_states.insert(1, conv.clone());
                rt.record_block_boundary_conv(1, 64);
                rt.state_store
                    .capture_boundary_with_window_and_options(
                        &mut rt.coordinator,
                        &conv,
                        1,
                        &toks,
                        32,
                        SALT,
                        StateClass::Checkpoint,
                        None,
                        Some((gov, 821)),
                        CaptureOptions {
                            keep_prev_checkpoint: false,
                            ..CaptureOptions::default()
                        },
                    )
                    .unwrap()
                    .expect("measure cp1")
            };
            drain_entry(&mut inner, cp1, "measure cp1");
            let cp1_fp = inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .total_bytes();

            inner.scheduled_turn_closed(1);
            inner.activate_paged_seq(1).unwrap();
            inner.finalize_paged_turn(true, SALT);
            await_writing(&mut inner, "measure ord blob");
            let ord = inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .lookup_deepest_restorable(
                    &inner.paged.as_ref().unwrap().coordinator,
                    &query_64,
                    SALT,
                )
                .expect("measure ord")
                .id;
            assert_ne!(ord, cp1);
            let after_ord_blob = inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .total_bytes();
            let ord_blob = after_ord_blob
                .checked_sub(cp1_fp)
                .expect("ord blob must add bytes alongside cp1");
            drain_entry(&mut inner, ord, "measure ord chain");
            let both_fp = inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .total_bytes();
            let k1 = both_fp
                .checked_sub(after_ord_blob)
                .expect("k1 block bytes must be positive");
            assert!(
                inner
                    .paged
                    .as_ref()
                    .unwrap()
                    .state_store
                    .store
                    .get(cp1)
                    .is_some(),
                "cp1 must survive finalize_paged_turn under ample quota"
            );
            assert!(cp1_fp > 0 && ord_blob > 0 && k1 > 0);
            let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
            (cp1_fp, ord_blob, k1)
        };

        // 1. Tight quota (blob stage): strictly < `cp1 + ord_blob` so both cannot coexist, while
        //    `MakeRoom::Evict` WOULD evict `cp1` without fallback `protect_prev_cp` + `_prev_hold`.
        {
            let quota_blob = cp1_footprint.saturating_add(ord_blob_bytes / 2);
            assert!(quota_blob < cp1_footprint.saturating_add(ord_blob_bytes));
            let (mut inner, conv, gov) = open_inner("tight-blob", quota_blob, 822);
            let cp1 = {
                let rt = inner.paged.as_mut().unwrap();
                rt.coordinator.reset_scheduled_request(1).unwrap();
                rt.coordinator.record_tokens_all(1, &toks).unwrap();
                rt.conv_states.insert(1, conv.clone());
                rt.record_block_boundary_conv(1, 64);
                rt.state_store
                    .capture_boundary_with_window_and_options(
                        &mut rt.coordinator,
                        &conv,
                        1,
                        &toks,
                        32,
                        SALT,
                        StateClass::Checkpoint,
                        None,
                        Some((gov, 822)),
                        CaptureOptions {
                            keep_prev_checkpoint: false,
                            ..CaptureOptions::default()
                        },
                    )
                    .unwrap()
                    .expect("cp1 direct-to-SSD")
            };
            drain_entry(&mut inner, cp1, "cp1 durable (tight-blob)");
            let (cp1_blob_key, cp1_kv_keys, expected_cp1) = {
                let rt = inner.paged.as_mut().unwrap();
                let entry = rt.state_store.store.get(cp1).unwrap();
                let blob_key = entry.disk().unwrap().key;
                let kv_keys = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .kv_chain_keys(entry);
                let (anchor, from_ssd) = rt.state_store.load_anchor(&rt.coordinator, cp1).unwrap();
                assert!(from_ssd);
                (blob_key, kv_keys, anchor)
            };

            // Simulate scheduler closing the turn (clears `seq_checkpoints`) BEFORE `finalize_paged_turn`.
            inner.scheduled_turn_closed(1);
            inner.activate_paged_seq(1).unwrap();
            let pause = inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer");
            inner.finalize_paged_turn(true, SALT);
            {
                let rt = inner.paged.as_ref().unwrap();
                let mgr = &rt.state_store.disk.as_ref().unwrap().tier.manager;
                assert!(
                    rt.state_store.is_protected_by_pending_direct_publish(cp1),
                    "cp1 must be protected during finalize_paged_turn even after scheduled_turn_closed"
                );
                assert!(
                    mgr.is_held_for_test(&cp1_blob_key),
                    "cp1 blob must be held by _prev_hold during finalize_paged_turn"
                );
                for k in &cp1_kv_keys {
                    assert!(
                        mgr.is_held_for_test(k),
                        "cp1 KV chain block must be held by _prev_hold"
                    );
                }
            }
            drop(pause);
            await_writing(&mut inner, "ord blob refused under tight quota");

            {
                let rt = inner.paged.as_mut().unwrap();
                let mgr = &rt.state_store.disk.as_ref().unwrap().tier.manager;
                assert_eq!(
                    mgr.stats().evictions,
                    0,
                    "tight-quota finalize_paged_turn refusal must perform ZERO evictions"
                );
                assert!(
                    mgr.contains_in(&cp1_blob_key, ColdGroup::DFlash2State),
                    "cp1 SSD blob must survive tight-quota finalize_paged_turn"
                );
                for k in &cp1_kv_keys {
                    assert!(mgr.contains_in(k, ColdGroup::Kv));
                }
                assert!(!mgr.is_held_for_test(&cp1_blob_key));
                for k in &cp1_kv_keys {
                    assert!(!mgr.is_held_for_test(k));
                }
                assert!(!rt.state_store.is_protected_by_pending_direct_publish(cp1));

                rt.coordinator.release_all_and_purge().unwrap();
                assert_eq!(
                    rt.state_store
                        .lookup_deepest_restorable(&rt.coordinator, &query_32, SALT)
                        .map(|h| (h.id, h.depth)),
                    Some((cp1, 32)),
                    "cp1 must remain restorable from SSD after tight-quota blob failure"
                );
                let (restored, from_ssd) =
                    rt.state_store.load_anchor(&rt.coordinator, cp1).unwrap();
                assert!(from_ssd);
                assert_eq!(restored.swa_data, expected_cp1.swa_data);
                assert_eq!(restored.conv_data, expected_cp1.conv_data);
                assert_eq!(restored.draft_window, expected_cp1.draft_window);
            }
            let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        }

        // 2. Tight quota (KV-chain stage): fits `cp1 + ord_blob`, strictly < `cp1 + ord_blob + k1`
        //    so `ord`'s blob lands (`chain_owed == true`) while `_prev_hold` stays pinned and `k1`
        //    fails with ZERO evictions.
        {
            let quota_kv = cp1_footprint
                .saturating_add(ord_blob_bytes)
                .saturating_add(k1_bytes / 2);
            assert!(
                quota_kv
                    < cp1_footprint
                        .saturating_add(ord_blob_bytes)
                        .saturating_add(k1_bytes)
            );
            let (mut inner, conv, gov) = open_inner("tight-kv", quota_kv, 823);
            let cp1 = {
                let rt = inner.paged.as_mut().unwrap();
                rt.coordinator.reset_scheduled_request(1).unwrap();
                rt.coordinator.record_tokens_all(1, &toks).unwrap();
                rt.conv_states.insert(1, conv.clone());
                rt.record_block_boundary_conv(1, 64);
                rt.state_store
                    .capture_boundary_with_window_and_options(
                        &mut rt.coordinator,
                        &conv,
                        1,
                        &toks,
                        32,
                        SALT,
                        StateClass::Checkpoint,
                        None,
                        Some((gov, 823)),
                        CaptureOptions {
                            keep_prev_checkpoint: false,
                            ..CaptureOptions::default()
                        },
                    )
                    .unwrap()
                    .expect("cp1 direct-to-SSD")
            };
            drain_entry(&mut inner, cp1, "cp1 durable (tight-kv)");
            let (cp1_blob_key, cp1_kv_keys, expected_cp1) = {
                let rt = inner.paged.as_mut().unwrap();
                let entry = rt.state_store.store.get(cp1).unwrap();
                let blob_key = entry.disk().unwrap().key;
                let kv_keys = rt
                    .state_store
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .kv_chain_keys(entry);
                let (anchor, from_ssd) = rt.state_store.load_anchor(&rt.coordinator, cp1).unwrap();
                assert!(from_ssd);
                (blob_key, kv_keys, anchor)
            };

            inner.scheduled_turn_closed(1);
            inner.activate_paged_seq(1).unwrap();
            inner.finalize_paged_turn(true, SALT);
            await_writing(&mut inner, "ord blob lands with chain_owed");

            let ord = {
                let rt = inner.paged.as_ref().unwrap();
                let hit = rt
                    .state_store
                    .lookup_deepest_restorable(&rt.coordinator, &query_64, SALT)
                    .expect("ord present while chain_owed");
                assert_ne!(hit.id, cp1);
                assert!(
                    rt.state_store
                        .store
                        .get(hit.id)
                        .unwrap()
                        .disk()
                        .is_some_and(|c| c.landed && c.chain_owed),
                    "ord blob must be landed with chain_owed before KV chain write"
                );
                let mgr = &rt.state_store.disk.as_ref().unwrap().tier.manager;
                assert!(
                    mgr.is_held_for_test(&cp1_blob_key),
                    "cp1 blob must remain held while ord KV chain is owed"
                );
                for k in &cp1_kv_keys {
                    assert!(
                        mgr.is_held_for_test(k),
                        "cp1 KV chain block must remain held while ord KV chain is owed"
                    );
                }
                hit.id
            };

            // Drain KV chain step -> `k1` fails under tight quota without evicting `cp1`.
            let dl = Instant::now() + Duration::from_secs(10);
            {
                let rt = inner.paged.as_mut().unwrap();
                while rt.state_store.store.get(ord).is_some() {
                    assert!(Instant::now() < dl, "timed out waiting for ord k1 failure");
                    let _ = rt.state_store.chain_step(&rt.coordinator, dl);
                    let _ = rt.state_store.disk.as_ref().unwrap().await_landing(dl);
                    let _ = rt.state_store.poll_offload(&rt.coordinator);
                }
                let mgr = &rt.state_store.disk.as_ref().unwrap().tier.manager;
                assert_eq!(
                    mgr.stats().evictions,
                    0,
                    "tight-quota KV chain failure must perform ZERO evictions"
                );
                assert!(mgr.contains_in(&cp1_blob_key, ColdGroup::DFlash2State));
                for k in &cp1_kv_keys {
                    assert!(mgr.contains_in(k, ColdGroup::Kv));
                }
                assert!(!mgr.is_held_for_test(&cp1_blob_key));
                for k in &cp1_kv_keys {
                    assert!(!mgr.is_held_for_test(k));
                }
                assert!(!rt.state_store.is_protected_by_pending_direct_publish(cp1));

                rt.coordinator.release_all_and_purge().unwrap();
                assert_eq!(
                    rt.state_store
                        .lookup_deepest_restorable(&rt.coordinator, &query_32, SALT)
                        .map(|h| (h.id, h.depth)),
                    Some((cp1, 32)),
                    "cp1 must remain restorable from SSD after tight-quota KV chain failure"
                );
                let (restored, from_ssd) =
                    rt.state_store.load_anchor(&rt.coordinator, cp1).unwrap();
                assert!(from_ssd);
                assert_eq!(restored.swa_data, expected_cp1.swa_data);
                assert_eq!(restored.conv_data, expected_cp1.conv_data);
                assert_eq!(restored.draft_window, expected_cp1.draft_window);
            }
            let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        }

        // 3. Ample quota (Case B commit): `ord` commits durably and `cp1` is NOT retired because
        //    `retire_prev_cp` is `None` for fallback ancestors.
        {
            let (mut inner, conv, gov) = open_inner("ample", 64u64 << 20, 824);
            let cp1 = {
                let rt = inner.paged.as_mut().unwrap();
                rt.coordinator.reset_scheduled_request(1).unwrap();
                rt.coordinator.record_tokens_all(1, &toks).unwrap();
                rt.conv_states.insert(1, conv.clone());
                rt.record_block_boundary_conv(1, 64);
                rt.state_store
                    .capture_boundary_with_window_and_options(
                        &mut rt.coordinator,
                        &conv,
                        1,
                        &toks,
                        32,
                        SALT,
                        StateClass::Checkpoint,
                        None,
                        Some((gov, 824)),
                        CaptureOptions {
                            keep_prev_checkpoint: false,
                            ..CaptureOptions::default()
                        },
                    )
                    .unwrap()
                    .expect("cp1 direct-to-SSD")
            };
            drain_entry(&mut inner, cp1, "cp1 durable (ample)");

            inner.scheduled_turn_closed(1);
            inner.activate_paged_seq(1).unwrap();
            inner.finalize_paged_turn(true, SALT);
            await_writing(&mut inner, "ord blob (ample)");
            let ord = inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .lookup_deepest_restorable(
                    &inner.paged.as_ref().unwrap().coordinator,
                    &query_64,
                    SALT,
                )
                .expect("ord (ample)")
                .id;
            assert_ne!(ord, cp1);
            drain_entry(&mut inner, ord, "ord durable (ample)");

            {
                let rt = inner.paged.as_mut().unwrap();
                rt.coordinator.release_all_and_purge().unwrap();
                assert_eq!(
                    rt.state_store
                        .lookup_deepest_restorable(&rt.coordinator, &query_32, SALT)
                        .map(|h| (h.id, h.depth)),
                    Some((cp1, 32)),
                    "cp1 must NOT be retired when finalize_paged_turn commits ord"
                );
                assert_eq!(
                    rt.state_store
                        .lookup_deepest_restorable(&rt.coordinator, &query_64, SALT)
                        .map(|h| (h.id, h.depth)),
                    Some((ord, 64)),
                    "ord must be durably restorable from SSD"
                );
            }
            let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        }

        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 8 Finding 4 regression (`scheduler.rs`):
    /// Under `Pressure::Critical`, `install_state_hit_sync` skips disk-only SSD decodes.
    /// 1. If a disk-only hit parked in `WaitingForStaging` under `Pressure::Warning` while the
    ///    writer is paused and pressure escalates to `Pressure::Critical`, the very next
    ///    `poll_waiting_for_staging` tick MUST immediately drop `restore.read_wait`
    ///    (`read_waiters() == 0`) and transition `restore.phase` to `Inkling2RestorePhase::Cold`
    ///    without waiting for staging or the 30s timeout.
    /// 2. When pressure is ALREADY `Pressure::Critical`, `prepare_contended_prefix_impl` MUST NOT
    ///    park a disk-only hit in `WaitingForStaging` (hot KV + busy staging) or start a cold KV
    ///    `ChainPrefetch` (cold KV + free staging) — it falls straight through to cold prefill
    ///    (`Ready` with `effective_cached_prefix_len == 0` and `reuse_cache == true`).
    /// 3. Under `Pressure::Critical`, `land_parked_restore_impl` on a `StagingReady` restore with
    ///    busy staging also transitions immediately to `Cold` without parking for 30s.
    #[test]
    fn critical_pressure_bypasses_disk_only_parking_and_wakes_waiting_for_staging() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions, PersistentIdentity};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::ScheduledPrefixAdmission;
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::state_disk::{
            CaptureOptions, Inkling2Restore, Inkling2RestorePhase, Inkling2StateGeometry,
        };

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r8-f4-critical-parking-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();

        let fp = mlx_paged_attn::ColdCacheFingerprint::from_components([
            b"inkling2-r8-f4-critical-parking-v1".as_slice(),
        ]);
        let make_identity = move || {
            Some(PersistentIdentity {
                namespace: fp.to_hex()[..32].to_string(),
                state: fp,
                kv: fp,
            })
        };
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Normal);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 841,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            8,
            16,
            16,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, make_identity).is_some());

        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        const SALT_SSD: u64 = 84101;
        const SALT_OTHER: u64 = 84102;
        let tokens_ssd: Vec<u32> = (8500u32..8628u32).collect();
        let query_ssd: Vec<u32> = (8500u32..8632u32).collect();
        let tokens_other: Vec<u32> = (8700u32..8764u32).collect();

        // 1. Seed disk-only SSD anchor `ssd_id` with hot Global KV chain.
        let ssd_id = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &tokens_ssd).unwrap();
            let id = rt
                .state_store
                .capture_boundary(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_ssd,
                    128,
                    SALT_SSD,
                    StateClass::Ordinary,
                    None,
                )
                .unwrap()
                .expect("ssd_id");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10))
            );
            rt.state_store.store.drop_ram(id);
            rt.state_store.sync_marks(&rt.coordinator);
            rt.state_store.sync_host_budget();
            assert!(rt.state_store.store.get(id).unwrap().ram().is_none());
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id));
            id
        };

        // 2. Under `Pressure::Warning`, pause writer and occupy staging with an unrelated write.
        io.set_pressure(Pressure::Warning);
        let pause = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &tokens_other).unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer");
            rt.state_store
                .capture_boundary_with_window_and_options(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &tokens_other,
                    64,
                    SALT_OTHER,
                    StateClass::Checkpoint,
                    None,
                    Some((gov, 841)),
                    CaptureOptions::default(),
                )
                .unwrap()
                .expect("occupy staging");
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            pause
        };

        // 3. Contended admission under `Warning` parks `seq 10` in `WaitingForStaging` with `ReadWait`.
        let mut restore = match inner
            .prepare_contended_prefix_impl(10, &query_ssd, true, SALT_SSD)
            .expect("park under Warning")
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("disk-only hit with busy staging under Warning must park")
            }
        };
        assert!(matches!(
            restore.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        assert!(restore.read_wait.is_some());
        assert!(!restore.lands());
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .engine
                .read_waiters(),
            1
        );

        // Polling while still under `Warning` keeps it parked in `WaitingForStaging`.
        inner
            .poll_waiting_for_staging(&mut restore, &query_ssd)
            .expect("poll under Warning");
        assert!(matches!(
            restore.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .engine
                .read_waiters(),
            1
        );

        // 4. Flip pressure to `Critical` while writer is STILL paused and WITHOUT advancing time:
        //    `poll_waiting_for_staging` MUST immediately drop `read_wait` and transition to `Cold`!
        io.set_pressure(Pressure::Critical);
        inner
            .poll_waiting_for_staging(&mut restore, &query_ssd)
            .expect("poll under Critical");
        assert!(
            matches!(restore.phase, Inkling2RestorePhase::Cold),
            "poll_waiting_for_staging under Critical must immediately transition to Cold"
        );
        assert!(
            restore.read_wait.is_none(),
            "poll_waiting_for_staging under Critical must release read_wait"
        );
        assert!(restore.lands(), "Cold restore must wake immediately");
        {
            let rt = inner.paged.as_ref().unwrap();
            let disk = rt.state_store.disk.as_ref().unwrap();
            assert!(!disk.staging_free(), "writer is still paused");
            assert_eq!(
                disk.engine.read_waiters(),
                0,
                "read_waiters() must drop to 0 immediately on Critical escalation"
            );
            assert_eq!(rt.state_store.disk_counters().ssd_hits, 0);
        }

        // Landing the woken `Cold` restore produces a cold prefix (`reuse_cache == true`) with 0 SSD decode.
        let landed = inner
            .land_parked_restore_impl(10, &mut restore, &query_ssd, false)
            .expect("land cold restore")
            .expect("must land immediately");
        assert_eq!(landed.prefix.effective_cached_prefix_len, 0);
        assert_eq!(landed.prefix.suffix_len, query_ssd.len());
        assert!(landed.prefix.reuse_cache);
        assert_eq!(landed.bytes_restored, 0);
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .ssd_hits,
            0
        );

        // 5. Already under `Pressure::Critical`, `prepare_contended_prefix_impl` MUST NOT park a
        //    disk-only hit in `WaitingForStaging` even when staging is busy!
        let async_before = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk_counters()
            .async_ssd_restores;
        match inner
            .prepare_contended_prefix_impl(11, &query_ssd, true, SALT_SSD)
            .expect("contended under Critical (busy staging)")
        {
            ScheduledPrefixAdmission::Ready(prefix) => {
                assert_eq!(prefix.effective_cached_prefix_len, 0);
                assert_eq!(prefix.suffix_len, query_ssd.len());
                assert!(prefix.reuse_cache);
            }
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("prepare_contended_prefix_impl must NOT park a disk-only hit under Critical")
            }
        }
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(rt.seq_reuse_cache.get(&11), Some(&true));
            assert_eq!(
                rt.state_store.disk.as_ref().unwrap().engine.read_waiters(),
                0
            );
            assert_eq!(
                rt.state_store.disk_counters().async_ssd_restores,
                async_before
            );
            assert_eq!(rt.state_store.disk_counters().ssd_hits, 0);
        }

        // 6. `land_parked_restore_impl` on a `StagingReady` restore while staging is busy and
        //    pressure is `Critical` also transitions immediately to `Cold` without parking 30s!
        let mut staging_ready = Inkling2Restore {
            phase: Inkling2RestorePhase::StagingReady,
            cache_salt: SALT_SSD,
            is_preemption_replay: false,
            retried: false,
            parked_at: Instant::now(),
            read_wait: None,
            read_wait_since: None,
        };
        let landed_sr = inner
            .land_parked_restore_impl(12, &mut staging_ready, &query_ssd, false)
            .expect("land StagingReady under Critical")
            .expect("must not stall waiting for staging under Critical");
        assert!(matches!(staging_ready.phase, Inkling2RestorePhase::Cold));
        assert_eq!(landed_sr.prefix.effective_cached_prefix_len, 0);
        assert!(landed_sr.prefix.reuse_cache);
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .engine
                .read_waiters(),
            0
        );

        // 7. Unpause writer and cool Global KV blocks so `ssd_id` has `!chain_hot` and free
        //    staging: under `Pressure::Critical`, `prepare_contended_prefix_impl` MUST NOT start
        //    `start_global_chain_prefetch` either — falls straight through to cold `Ready`.
        drop(pause);
        {
            let rt = inner.paged.as_mut().unwrap();
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10))
            );
            rt.coordinator
                .evict_all_hot_blocks_without_suppress()
                .unwrap();
            assert!(rt.state_store.disk.as_ref().unwrap().staging_free());
            assert!(!rt.state_store.chain_is_hot(&rt.coordinator, ssd_id));
            assert_eq!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &query_ssd, SALT_SSD)
                    .map(|h| h.id),
                Some(ssd_id)
            );
        }
        match inner
            .prepare_contended_prefix_impl(13, &query_ssd, true, SALT_SSD)
            .expect("contended under Critical (cold KV)")
        {
            ScheduledPrefixAdmission::Ready(prefix) => {
                assert_eq!(prefix.effective_cached_prefix_len, 0);
                assert_eq!(prefix.suffix_len, query_ssd.len());
                assert!(prefix.reuse_cache);
            }
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!(
                    "prepare_contended_prefix_impl must NOT start ChainPrefetch for disk-only hit under Critical"
                )
            }
        }
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(rt.seq_reuse_cache.get(&13), Some(&true));
            assert_eq!(
                rt.state_store.disk_counters().async_ssd_restores,
                async_before
            );
            assert_eq!(rt.state_store.disk_counters().ssd_hits, 0);
        }

        // 8. Control: back under `Pressure::Warning`, cold KV disk-only hit parks in `Reading(_)`.
        io.set_pressure(Pressure::Warning);
        match inner
            .prepare_contended_prefix_impl(14, &query_ssd, true, SALT_SSD)
            .expect("contended under Warning (cold KV)")
        {
            ScheduledPrefixAdmission::Waiting { restore, .. } => {
                assert!(matches!(restore.phase, Inkling2RestorePhase::Reading(_)));
            }
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("cold KV disk-only hit under Warning must still park in Reading")
            }
        }
        assert_eq!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk_counters()
                .async_ssd_restores,
            async_before + 1
        );

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 9 Finding 1 regression:
    /// When a `WaitingForStaging` waiter cools its Global KV chain, transitions through
    /// `StagingReady` -> `Reading` -> `Landed`, and then encounters an exhausted Group 1 SWA pool
    /// occupied by active scheduled lanes at `Landed`, `land_parked_restore_impl` MUST NOT fail
    /// the request with `Err`: it must release `seq_id` allocations/refusals/`seq_use`, drop
    /// `read_wait`, transition to `Inkling2RestorePhase::Cold` (dropping the `ChainPrefetch`),
    /// and fall back cleanly to cold prefill (`effective_cached_prefix_len == 0`,
    /// `reuse_cache == true`), while still propagating non-allocation errors.
    #[test]
    fn landed_restore_falls_back_cold_on_temporary_swa_shortage() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefixAdmission,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::model::Inkling2Inner;
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::{
            Inkling2Restore, Inkling2RestorePhase, Inkling2StateGeometry,
            start_global_chain_prefetch,
        };
        use mlx_core::transformer::paged_kv_cache_adapter::{
            ChainPrefetchStart, RestoreUploadBudget,
        };

        const SALT_HIT: u64 = 981;
        const SALT_BUSY: u64 = 982;

        struct ResetInstallHookGuard;
        impl Drop for ResetInstallHookGuard {
            fn drop(&mut self) {
                super::FAIL_INSTALL_STATE_HIT_SEQ.with(|c| c.set(None));
            }
        }

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r9-f1-landed-swa-shortage-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Warning);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 381,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        // Tight fixed Group 1 SWA pool (`max_concurrent_sequences = 1`, `sliding_window = 64`)
        // paired with a generous 32-block Group 0 Global KV pool so `ChainPrefetch` can land
        // cleanly while active scheduled lanes exhaust all Group 1 SWA blocks.
        let mut inner = build_synthetic_dflash2_inner_with_window(64, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            1,  // tiny fixed Group 1 SWA pool
            32, // generous Group 0 Global KV pool
            32,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let prefix_hit: Vec<u32> = (1200u32..1264u32).collect();
        let mut query_hit = prefix_hit.clone();
        query_hit.extend(1300u32..1308u32);
        let prefix_busy: Vec<u32> = (2200u32..2232u32).collect();

        // 1. Capture a 64-token disk-only Ordinary anchor (`SALT_HIT`), flush to SSD, release seq 1.
        let id_hit = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &prefix_hit).unwrap();
            let id = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &prefix_hit,
                    64,
                    SALT_HIT,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 381)),
                )
                .expect("capture id_hit")
                .expect("id_hit");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10)),
                "id_hit blob + KV chain must flush cleanly to SSD"
            );
            let _ = rt.coordinator.release_request_all(1);
            assert!(rt.state_store.store.get(id).unwrap().ram().is_none());
            assert!(rt.state_store.chain_is_hot(&rt.coordinator, id));
            id
        };

        // 2. Pause writer and trigger an unrelated direct-to-SSD write on `seq 2` so `staging` is
        //    busy while `id_hit`'s Global KV chain is still hot.
        let pause = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &prefix_busy).unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer");
            let id_busy = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &prefix_busy,
                    32,
                    SALT_BUSY,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 381)),
                )
                .expect("capture id_busy")
                .expect("id_busy");
            assert_ne!(id_busy, id_hit);
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            pause
        };

        // 3. Contended admission for `seq 3` parks in `WaitingForStaging` with a `ReadWait` guard.
        let admission = HybridSchedulerBackend::prepare_contended_prefix(
            &mut inner,
            3,
            &query_hit,
            &[],
            true,
            SALT_HIT,
            32,
        )
        .expect("prepare_contended_prefix must park in WaitingForStaging");
        let mut restore = match admission {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("contended admission must park while staging is held")
            }
        };
        assert!(matches!(
            restore.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));

        // 4. Release writer and poll until staging frees -> `StagingReady`.
        drop(pause);
        let mut uploads = RestoreUploadBudget::per_pass();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
            assert!(
                Instant::now() < deadline,
                "parked WaitingForStaging restore must transition to StagingReady"
            );
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                3,
                &mut restore,
                &mut uploads,
                &query_hit,
                &[],
                false,
            )
            .expect("poll waiting_for_staging");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(restore.phase, Inkling2RestorePhase::StagingReady));

        // 5. Cool `id_hit`'s Global KV chain (evicting hot KV blocks while keeping SSD blob + SSD
        //    KV chain intact), then invoke `land_parked_restore_impl`: `StagingReady` must start a
        //    background `ChainPrefetch` (`Reading`) and return `Ok(None)`.
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .evict_all_hot_blocks_without_suppress()
                .unwrap();
            assert!(!rt.state_store.chain_is_hot(&rt.coordinator, id_hit));
            assert_eq!(
                rt.state_store
                    .lookup_deepest_restorable(&rt.coordinator, &query_hit, SALT_HIT)
                    .map(|h| (h.id, h.depth)),
                Some((id_hit, 64))
            );
        }
        let started_prefetch = inner
            .land_parked_restore_impl(3, &mut restore, &query_hit, false)
            .expect("StagingReady with cold KV chain must start ChainPrefetch");
        assert!(started_prefetch.is_none());
        assert!(matches!(restore.phase, Inkling2RestorePhase::Reading(_)));

        // 6. Poll `Reading` until the Global KV `ChainPrefetch` lands (`Landed`).
        let deadline_read = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
            assert!(
                Instant::now() < deadline_read,
                "ChainPrefetch must complete to Landed"
            );
            let mut pass_uploads = RestoreUploadBudget::per_pass();
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                3,
                &mut restore,
                &mut pass_uploads,
                &query_hit,
                &[],
                false,
            )
            .expect("poll Reading");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(restore.phase, Inkling2RestorePhase::Landed(_)));

        // 7. Exhaust ALL Group 1 SWA blocks with an active scheduled lane (`seq 10`) while
        //    `restore` is in `Landed` and Group 0 still has plenty of free blocks.
        let active_lanes: Vec<u32> = {
            let rt = inner.paged.as_mut().unwrap();
            let swa_free = rt
                .coordinator
                .sliding_adapter()
                .unwrap()
                .block_telemetry()
                .unwrap()
                .free_blocks;
            assert!(swa_free > 0);
            let filler_tokens: Vec<u32> = (5200u32..5200u32 + swa_free * 32).collect();
            rt.coordinator.reset_scheduled_request(10).unwrap();
            rt.coordinator
                .record_tokens_all(10, &filler_tokens)
                .unwrap();
            assert_eq!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_telemetry()
                    .unwrap()
                    .free_blocks,
                0,
                "Group 1 SWA pool must have 0 free blocks at Landed"
            );
            rt.coordinator.sliding_adapter().unwrap().live_seq_ids()
        };
        assert!(!active_lanes.is_empty());
        inner.set_active_scheduled_seqs(&active_lanes);

        // 8. Landing `seq 3` from `Landed` MUST NOT fail with `Err`: it must fall back cleanly to
        //    cold prefill with zero leaked blocks, refusals, `seq_use`, or `read_wait`.
        let landed = inner
            .land_parked_restore_impl(3, &mut restore, &query_hit, false)
            .expect("Landed SWA shortage must fall back cleanly to cold instead of failing")
            .expect("cold ScheduledRestoreResult");
        assert_eq!(landed.prefix.effective_cached_prefix_len, 0);
        assert_eq!(landed.prefix.suffix_len, query_hit.len());
        assert!(landed.prefix.reuse_cache);
        assert_eq!(landed.bytes_restored, 0);
        assert!(matches!(restore.phase, Inkling2RestorePhase::Cold));
        assert!(restore.read_wait.is_none());
        assert_eq!(restore.held_blocks(), 0);
        drop(restore);

        {
            let rt = inner.paged.as_ref().unwrap();
            assert!(!rt.coordinator.full_adapter().landed_chain_armed());
            assert_eq!(
                rt.state_store.disk.as_ref().unwrap().read_waiters(),
                0,
                "read_wait must not leak after Landed cold fallback"
            );
            assert_eq!(
                rt.coordinator
                    .full_adapter()
                    .block_table_for(3)
                    .map_or(0, |t| t.blocks().len()),
                0,
                "seq 3 must not retain leaked Group 0 blocks"
            );
            assert_eq!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_table_for(3)
                    .map_or(0, |t| t.blocks().len()),
                0,
                "seq 3 must not retain leaked Group 1 SWA blocks"
            );
            assert!(
                !rt.state_store
                    .store
                    .in_use(rt.state_store.store.get(id_hit).unwrap().mark()),
                "seq 3 must not leak a StateStore seq_use pin on id_hit"
            );
            assert!(
                rt.coordinator.full_adapter().block_refusal_for(3).is_none(),
                "clean cold fallback must not leave a stale Group 0 refusal on seq 3"
            );
            assert!(
                rt.coordinator
                    .sliding_adapter()
                    .unwrap()
                    .block_refusal_for(3)
                    .is_none(),
                "clean cold fallback must not leave a stale Group 1 refusal on seq 3"
            );
            let swa_live_after = rt.coordinator.sliding_adapter().unwrap().live_seq_ids();
            for active in &active_lanes {
                assert!(
                    swa_live_after.contains(active),
                    "active scheduled lane {active} must remain untouched"
                );
            }
        }

        // 9. Contrast: a non-allocation `Err` from `install_state_hit_sync` in `Landed` MUST still
        //    propagate (and disarm `landed_chain`).
        let mut restore_err = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator
                .evict_all_hot_blocks_without_suppress()
                .unwrap();
            let state_key = rt.state_store.disk.as_ref().and_then(|d| {
                rt.state_store
                    .store
                    .get(id_hit)
                    .and_then(|e| d.state_key(e))
            });
            let Some(ChainPrefetchStart::Started(prefetch)) = start_global_chain_prefetch(
                rt.coordinator.full_adapter_mut(),
                &query_hit,
                64,
                SALT_HIT,
                state_key,
            ) else {
                panic!("expected fresh ChainPrefetch for non-allocation contrast");
            };
            Inkling2Restore::reading(*prefetch, SALT_HIT)
        };
        let deadline_err = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore_err) {
            assert!(Instant::now() < deadline_err);
            let mut pass_uploads = RestoreUploadBudget::per_pass();
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                4,
                &mut restore_err,
                &mut pass_uploads,
                &query_hit,
                &[],
                false,
            )
            .expect("poll contrast Reading");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore_err) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(restore_err.phase, Inkling2RestorePhase::Landed(_)));

        let _hook_guard = ResetInstallHookGuard;
        super::FAIL_INSTALL_STATE_HIT_SEQ.with(|c| c.set(Some(4)));
        let Err(err) = inner.land_parked_restore_impl(4, &mut restore_err, &query_hit, false)
        else {
            panic!("non-allocation install_state_hit_sync error must propagate out of Landed");
        };
        assert!(!super::is_paged_allocation_blocked(&err.reason));
        assert!(
            err.reason
                .contains("injected non-allocation install_state_hit_sync failure"),
            "unexpected propagated error: {}",
            err.reason
        );
        assert!(
            !inner
                .paged
                .as_ref()
                .unwrap()
                .coordinator
                .full_adapter()
                .landed_chain_armed(),
            "landed_chain must be disarmed even when install_state_hit_sync returns Err"
        );
        drop(_hook_guard);
        drop(restore_err);

        if let Some(rt) = inner.paged.as_mut() {
            let _ = rt
                .state_store
                .close_cache(&rt.coordinator, Instant::now() + Duration::from_secs(5));
        }
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 9 Finding 2 regression:
    /// When `prepare_scheduled_prefix` runs with **no active lanes** while a paused SSD writer
    /// holds the reusable `StateDisk` staging buffer (`!staging_free()`) and a disk-only hit
    /// matches (`!is_critical_pressure()`), `prepare_scheduled_prefix` MUST park immediately in
    /// `ScheduledPrefixAdmission::Waiting` (`WaitingForStaging` + `ReadWait`, `< 50ms`) instead
    /// of blocking the model thread inside `load_anchor_with_guard`, allowing unrelated requests
    /// to be admitted while staging remains paused.
    #[test]
    fn prepare_scheduled_prefix_parks_waiting_for_staging_when_no_active_lanes() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefixAdmission,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::model::Inkling2Inner;
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::{Inkling2RestorePhase, Inkling2StateGeometry};
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

        const SALT_HIT: u64 = 991;
        const SALT_BUSY: u64 = 992;
        const SALT_UNRELATED: u64 = 993;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r9-f2-uncontended-staging-wait-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&temp_root).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: false,
            cache_dir: None,
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Warning);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 391,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            4,
            32,
            32,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, || None).is_some());

        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let prefix_hit: Vec<u32> = (1400u32..1464u32).collect();
        let mut query_hit = prefix_hit.clone();
        query_hit.extend(1500u32..1508u32);
        let prefix_busy: Vec<u32> = (2400u32..2432u32).collect();
        let query_unrelated: Vec<u32> = (3400u32..3440u32).collect();

        // 1. Capture a 64-token disk-only Ordinary anchor (`SALT_HIT`) and flush it to SSD, then
        //    release `seq 1`.
        let id_hit = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &prefix_hit).unwrap();
            let id = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &prefix_hit,
                    64,
                    SALT_HIT,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 391)),
                )
                .expect("capture id_hit")
                .expect("id_hit");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10)),
                "id_hit blob + KV chain must flush cleanly to SSD"
            );
            let _ = rt.coordinator.release_request_all(1);
            assert!(rt.state_store.store.get(id).unwrap().ram().is_none());
            id
        };

        // 2. Pause writer and enqueue an unrelated direct-to-SSD write (`seq 2`) so staging is
        //    held (`!staging_free()`), then release `seq 2` and ensure ZERO active scheduled lanes.
        let pause = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &prefix_busy).unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer");
            let id_busy = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &prefix_busy,
                    32,
                    SALT_BUSY,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 391)),
                )
                .expect("capture id_busy")
                .expect("id_busy");
            assert_ne!(id_busy, id_hit);
            let _ = rt.coordinator.release_request_all(2);
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            pause
        };
        inner.set_active_scheduled_seqs(&[]);
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .active_scheduled_seqs
                .is_empty(),
            "test must start with zero active scheduled lanes"
        );

        let async_before = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk_counters()
            .async_ssd_restores;

        // 3. Call `prepare_scheduled_prefix` (uncontended path!) for `seq 3` querying the
        //    disk-only hit while staging is held by the paused writer: MUST return `Waiting`
        //    immediately (`< 50ms`) instead of blocking up to 30s!
        let started = Instant::now();
        let admission = HybridSchedulerBackend::prepare_scheduled_prefix(
            &mut inner,
            3,
            &query_hit,
            &[],
            true,
            SALT_HIT,
            32,
        )
        .expect("prepare_scheduled_prefix must park non-blockingly when staging is busy");
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(50),
            "prepare_scheduled_prefix must return immediately without blocking on paused staging \
             (elapsed={elapsed:?})"
        );
        let mut restore = match admission {
            ScheduledPrefixAdmission::Waiting {
                provisional,
                restore,
            } => {
                assert_eq!(provisional.effective_cached_prefix_len, 0);
                assert_eq!(provisional.suffix_len, query_hit.len());
                assert!(provisional.reuse_cache);
                restore
            }
            ScheduledPrefixAdmission::Ready(_) => {
                panic!(
                    "prepare_scheduled_prefix must return Waiting when disk-only hit sees busy staging"
                )
            }
        };
        assert!(matches!(
            restore.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        {
            let rt = inner.paged.as_ref().unwrap();
            assert!(
                rt.active_scheduled_seqs.contains(&3),
                "parked seq 3 must be recorded in active_scheduled_seqs"
            );
            assert_eq!(
                rt.state_store.disk.as_ref().unwrap().read_waiters(),
                1,
                "WaitingForStaging must acquire a ReadWait guard"
            );
            assert_eq!(
                rt.state_store.disk_counters().async_ssd_restores,
                async_before + 1
            );
        }

        // 4. While staging is STILL paused, an unrelated request (`seq 4`) MUST be admitted
        //    immediately as `Ready` without blocking!
        let unrelated_started = Instant::now();
        let unrelated_admission = HybridSchedulerBackend::prepare_scheduled_prefix(
            &mut inner,
            4,
            &query_unrelated,
            &[],
            true,
            SALT_UNRELATED,
            32,
        )
        .expect("unrelated request must be admitted while seq 3 waits for staging");
        assert!(
            unrelated_started.elapsed() < Duration::from_millis(50),
            "unrelated admission must stay non-blocking while staging is paused"
        );
        match unrelated_admission {
            ScheduledPrefixAdmission::Ready(prefix) => {
                assert_eq!(prefix.effective_cached_prefix_len, 0);
                assert_eq!(prefix.suffix_len, query_unrelated.len());
                assert!(prefix.reuse_cache);
            }
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("unrelated cold request must not park waiting for staging")
            }
        }
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .active_scheduled_seqs
                .contains(&4)
        );

        // 5. Under `Pressure::Critical`, `prepare_scheduled_prefix` must NOT park in
        //    `WaitingForStaging` — it skips the disk-only decode and returns `Ready` immediately.
        io.set_pressure(Pressure::Critical);
        let crit_started = Instant::now();
        let crit_admission = HybridSchedulerBackend::prepare_scheduled_prefix(
            &mut inner,
            5,
            &query_hit,
            &[],
            true,
            SALT_HIT,
            32,
        )
        .expect("prepare_scheduled_prefix under Critical must fall through to cold immediately");
        assert!(crit_started.elapsed() < Duration::from_millis(50));
        match crit_admission {
            ScheduledPrefixAdmission::Ready(prefix) => {
                assert_eq!(prefix.effective_cached_prefix_len, 0);
                assert!(prefix.reuse_cache);
            }
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("prepare_scheduled_prefix under Critical must not park in WaitingForStaging")
            }
        }
        io.set_pressure(Pressure::Warning);

        // 6. Unpause writer, poll `seq 3` to `StagingReady`, and land its SSD restore cleanly.
        drop(pause);
        let mut uploads = RestoreUploadBudget::per_pass();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
            assert!(
                Instant::now() < deadline,
                "parked WaitingForStaging restore must transition to StagingReady once writer unpauses"
            );
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                3,
                &mut restore,
                &mut uploads,
                &query_hit,
                &[],
                false,
            )
            .expect("poll waiting_for_staging");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(restore.phase, Inkling2RestorePhase::StagingReady));

        let landed = inner
            .land_parked_restore_impl(3, &mut restore, &query_hit, false)
            .expect("land seq 3 after staging frees")
            .expect("ScheduledRestoreResult");
        assert_eq!(landed.prefix.effective_cached_prefix_len, 64);
        assert_eq!(landed.prefix.suffix_len, query_hit.len() - 64);
        assert!(landed.prefix.reuse_cache);
        drop(restore);

        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(rt.state_store.disk.as_ref().unwrap().read_waiters(), 0);
            assert_eq!(rt.state_store.disk_counters().ssd_hits, 1);
        }

        if let Some(rt) = inner.paged.as_mut() {
            let _ = rt
                .state_store
                .close_cache(&rt.coordinator, Instant::now() + Duration::from_secs(5));
        }
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    /// Codex Round 10 Finding 1 regression:
    /// When `prepare_preemption_prefix` runs while a paused SSD writer holds the reusable
    /// `StateDisk` staging buffer (`!staging_free()`) and a disk-only preempted checkpoint hits:
    /// 1. `prepare_preemption_prefix` MUST return `ScheduledPrefixAdmission::Waiting`
    ///    (`WaitingForStaging` + `ReadWait`) in `< 50ms` instead of blocking up to 30s inside
    ///    `load_anchor_with_guard`, letting another request make progress immediately.
    /// 2. `is_preemption_replay = true` MUST be preserved through `WaitingForStaging` ->
    ///    `StagingReady` -> `install_state_hit_sync` (hot KV chain) AND through
    ///    `WaitingForStaging` -> `StagingReady` -> `Reading` -> `Landed` ->
    ///    `install_state_hit_sync` (cold KV chain): the hit `Checkpoint` upgrades via `use_state`
    ///    WITHOUT marking `prompt_heads` or enqueuing `LabelPromote`.
    /// 3. Under `Pressure::Critical`, `prepare_preemption_prefix` MUST fall through to cold `Ready`
    ///    immediately without parking in `WaitingForStaging`.
    #[test]
    fn prepare_preemption_prefix_parks_waiting_for_staging_and_preserves_replay_mode() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::store::StateClass;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::{
            HybridSchedulerBackend, ScheduledPrefixAdmission,
        };
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::model::Inkling2Inner;
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::models::inkling2::short_conv::Inkling2ShortConvState;
        use mlx_core::models::inkling2::state_disk::{
            Inkling2RestorePhase, Inkling2StateGeometry, WRITE_BEHIND_MIN_TOKENS_OVERRIDE,
            compute_path_identity,
        };
        use mlx_core::transformer::paged_kv_cache_adapter::RestoreUploadBudget;

        struct OverrideGuard;
        impl Drop for OverrideGuard {
            fn drop(&mut self) {
                WRITE_BEHIND_MIN_TOKENS_OVERRIDE.with(|c| c.set(None));
            }
        }
        WRITE_BEHIND_MIN_TOKENS_OVERRIDE.with(|c| c.set(Some(32)));
        let _ov = OverrideGuard;

        const SALT_HIT_HOT: u64 = 1091;
        const SALT_HIT_COLD: u64 = 1092;
        const SALT_BUSY: u64 = 1093;
        const SALT_UNRELATED: u64 = 1094;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-r10-f1-preempt-staging-wait-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(64u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 16 << 20, Pressure::Warning);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let reg = gov
            .register_model(ModelRegistration {
                model_id: 401,
                hard_budget: 512 << 20,
                untracked: 0,
                page_bytes: 1 << 20,
            })
            .expect("reg");

        let mut inner = build_synthetic_dflash2_inner_with_window(256, None, 16, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let kv = Inkling2KVCacheCoordinator::new_extent_grown_for_test(
            &inner.config,
            default_inkling2_kv_format(),
            32,
            512,
            32,
            4,
            32,
            32,
            4,
            Arc::clone(&recency),
        )
        .expect("coord");
        let mut rt = Inkling2PagedRuntime::from_coordinator(kv, 32, recency);
        let geom =
            Inkling2StateGeometry::from_coordinator(&inner.config, &rt.coordinator).expect("geom");
        let pid = compute_path_identity(
            &temp_root,
            &inner.config,
            &rt.coordinator,
            &geom,
            Some(1024),
            Some(b"r10-f1-preempt-staging-wait-v1"),
        );
        rt.state_store.set_geometry(geom);
        rt.state_store.attach_host_budget_to(Arc::clone(&hc));
        inner.paged = Some(rt);
        inner.memory_registration = Some(reg);
        assert!(inner.attach_state_disk(&disk_opts, move || pid).is_some());

        let conv = Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .expect("conv");

        let prefix_hot: Vec<u32> = (1600u32..1664u32).collect();
        let mut query_hot = prefix_hot.clone();
        query_hot.extend(1700u32..1708u32);

        let prefix_cold: Vec<u32> = (2600u32..2664u32).collect();
        let mut query_cold = prefix_cold.clone();
        query_cold.extend(2700u32..2708u32);

        let prefix_busy_a: Vec<u32> = (3600u32..3632u32).collect();
        let prefix_busy_b: Vec<u32> = (3700u32..3732u32).collect();
        let query_unrelated: Vec<u32> = (4600u32..4640u32).collect();

        // 1. Capture two 64-token disk-only `StateClass::Checkpoint` entries (depth 64 >=
        //    write_behind_min_tokens() == 32) and flush both to SSD, then release seq 1 & seq 2.
        let (id_hot, id_cold) = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &prefix_hot).unwrap();
            let id_hot = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &prefix_hot,
                    64,
                    SALT_HIT_HOT,
                    StateClass::Checkpoint,
                    None,
                    Some((gov, 401)),
                )
                .expect("capture id_hot")
                .expect("id_hot");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10)),
                "id_hot checkpoint must flush cleanly to SSD"
            );
            let _ = rt.coordinator.release_request_all(1);
            assert!(
                rt.state_store
                    .store
                    .get(id_hot)
                    .is_some_and(|e| e.ram().is_none() && e.checkpoint())
            );

            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &prefix_cold).unwrap();
            let id_cold = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    2,
                    &prefix_cold,
                    64,
                    SALT_HIT_COLD,
                    StateClass::Checkpoint,
                    None,
                    Some((gov, 401)),
                )
                .expect("capture id_cold")
                .expect("id_cold");
            assert!(
                rt.state_store
                    .flush_to_disk(&rt.coordinator, Instant::now() + Duration::from_secs(10)),
                "id_cold checkpoint must flush cleanly to SSD"
            );
            let _ = rt.coordinator.release_request_all(2);
            assert!(
                rt.state_store
                    .store
                    .get(id_cold)
                    .is_some_and(|e| e.ram().is_none() && e.checkpoint())
            );
            (id_hot, id_cold)
        };

        // 2. Part A (hot KV chain): pause writer and hold staging with an unrelated write, then
        //    call `prepare_preemption_prefix` for `seq 3`: MUST park in `WaitingForStaging` in
        //    `< 50ms` with `is_preemption_replay == true`.
        let pause_a = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(10).unwrap();
            rt.coordinator
                .record_tokens_all(10, &prefix_busy_a)
                .unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer A");
            let id_busy = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    10,
                    &prefix_busy_a,
                    32,
                    SALT_BUSY,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 401)),
                )
                .expect("capture id_busy_a")
                .expect("id_busy_a");
            assert_ne!(id_busy, id_hot);
            let _ = rt.coordinator.release_request_all(10);
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            pause
        };
        inner.set_active_scheduled_seqs(&[]);

        let async_before = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk_counters()
            .async_ssd_restores;

        let started = Instant::now();
        let admission = HybridSchedulerBackend::prepare_preemption_prefix(
            &mut inner,
            3,
            &query_hot,
            &[],
            true,
            SALT_HIT_HOT,
            32,
        )
        .expect("prepare_preemption_prefix must park non-blockingly when staging is busy");
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_millis(50),
            "prepare_preemption_prefix must return immediately without blocking on paused staging \
             (elapsed={elapsed:?})"
        );
        let mut restore_a = match admission {
            ScheduledPrefixAdmission::Waiting {
                provisional,
                restore,
            } => {
                assert_eq!(provisional.effective_cached_prefix_len, 0);
                assert_eq!(provisional.suffix_len, query_hot.len());
                assert!(provisional.reuse_cache);
                restore
            }
            ScheduledPrefixAdmission::Ready(_) => {
                panic!(
                    "prepare_preemption_prefix must return Waiting when disk-only hit sees busy staging"
                )
            }
        };
        assert!(matches!(
            restore_a.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        assert!(
            restore_a.is_preemption_replay,
            "WaitingForStaging restore from prepare_preemption_prefix must preserve is_preemption_replay=true"
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            assert!(rt.active_scheduled_seqs.contains(&3));
            assert_eq!(rt.state_store.disk.as_ref().unwrap().read_waiters(), 1);
            assert_eq!(
                rt.state_store.disk_counters().async_ssd_restores,
                async_before + 1
            );
        }

        // 3. While staging is STILL paused, another request (`seq 4`) MUST make progress
        //    immediately without blocking!
        let unrelated_started = Instant::now();
        let unrelated_admission = HybridSchedulerBackend::prepare_scheduled_prefix(
            &mut inner,
            4,
            &query_unrelated,
            &[],
            true,
            SALT_UNRELATED,
            32,
        )
        .expect("unrelated request must make progress while preempted seq 3 waits for staging");
        assert!(
            unrelated_started.elapsed() < Duration::from_millis(50),
            "unrelated admission must stay non-blocking while staging is paused"
        );
        match unrelated_admission {
            ScheduledPrefixAdmission::Ready(prefix) => {
                assert_eq!(prefix.effective_cached_prefix_len, 0);
                assert_eq!(prefix.suffix_len, query_unrelated.len());
                assert!(prefix.reuse_cache);
            }
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!("unrelated cold request must not park waiting for staging")
            }
        }
        let _ = inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .release_request_all(4);

        // 4. Under `Pressure::Critical`, `prepare_preemption_prefix` must NOT park in
        //    `WaitingForStaging` — it skips the disk-only decode and returns `Ready` immediately.
        io.set_pressure(Pressure::Critical);
        let crit_started = Instant::now();
        let crit_admission = HybridSchedulerBackend::prepare_preemption_prefix(
            &mut inner,
            5,
            &query_hot,
            &[],
            true,
            SALT_HIT_HOT,
            32,
        )
        .expect("prepare_preemption_prefix under Critical must fall through to cold immediately");
        assert!(crit_started.elapsed() < Duration::from_millis(50));
        match crit_admission {
            ScheduledPrefixAdmission::Ready(prefix) => {
                assert_eq!(prefix.effective_cached_prefix_len, 0);
                assert!(prefix.reuse_cache);
            }
            ScheduledPrefixAdmission::Waiting { .. } => {
                panic!(
                    "prepare_preemption_prefix under Critical must not park in WaitingForStaging"
                )
            }
        }
        let _ = inner
            .paged
            .as_mut()
            .unwrap()
            .coordinator
            .release_request_all(5);
        io.set_pressure(Pressure::Warning);

        // 5. Unpause writer, poll `seq 3` to `StagingReady`, and land via `land_scheduled_restore`:
        //    verify SSD hit lands cleanly AND preserves `is_preemption_replay = true` (upgrades
        //    checkpoint via `use_state` WITHOUT marking `prompt_heads` or enqueuing `LabelPromote`).
        drop(pause_a);
        let mut uploads = RestoreUploadBudget::per_pass();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore_a) {
            assert!(
                Instant::now() < deadline,
                "parked preempted WaitingForStaging restore must transition to StagingReady"
            );
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                3,
                &mut restore_a,
                &mut uploads,
                &query_hot,
                &[],
                true,
            )
            .expect("poll waiting_for_staging A");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore_a) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(
            restore_a.phase,
            Inkling2RestorePhase::StagingReady
        ));
        assert!(restore_a.is_preemption_replay);

        let landed_a = HybridSchedulerBackend::land_scheduled_restore(
            &mut inner,
            3,
            &mut restore_a,
            &query_hot,
            &[],
            true,
        )
        .expect("land preempted seq 3 after staging frees")
        .expect("ScheduledRestoreResult A");
        assert_eq!(landed_a.prefix.effective_cached_prefix_len, 64);
        assert_eq!(landed_a.prefix.suffix_len, query_hot.len() - 64);
        assert!(landed_a.prefix.reuse_cache);
        drop(restore_a);
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(rt.state_store.disk.as_ref().unwrap().read_waiters(), 0);
            assert_eq!(rt.state_store.disk_counters().ssd_hits, 1);
            let entry = rt.state_store.store.get(id_hot).expect("id_hot");
            assert!(
                !entry.checkpoint(),
                "preemption replay must upgrade hit Checkpoint via use_state"
            );
            assert!(
                !rt.state_store.is_prompt_head(id_hot),
                "StagingReady preemption replay must NOT mark prompt_heads"
            );
            assert!(
                !rt.state_store.has_pending_disk_upgrade(id_hot),
                "StagingReady preemption replay must NOT enqueue LabelPromote"
            );
        }

        // 6. Part B (cold KV chain: WaitingForStaging -> StagingReady -> Reading -> Landed):
        //    purge hot KV so `id_cold` must traverse `Reading` -> `Landed`, and confirm
        //    `is_preemption_replay = true` stays preserved across every phase transition!
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.state_store.end_all_seq_uses();
            let _ = rt.coordinator.release_request_all(3);
            rt.coordinator
                .evict_all_hot_blocks_without_suppress()
                .unwrap();
            assert!(!rt.state_store.chain_is_hot(&rt.coordinator, id_cold));
            assert!(rt.state_store.is_restorable(&rt.coordinator, id_cold));
        }
        let pause_b = {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(11).unwrap();
            rt.coordinator
                .record_tokens_all(11, &prefix_busy_b)
                .unwrap();
            let pause = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .pause_writer_for_test()
                .expect("pause writer B");
            let id_busy = rt
                .state_store
                .capture_boundary_with_window(
                    &mut rt.coordinator,
                    &conv,
                    11,
                    &prefix_busy_b,
                    32,
                    SALT_BUSY,
                    StateClass::Ordinary,
                    None,
                    Some((gov, 401)),
                )
                .expect("capture id_busy_b")
                .expect("id_busy_b");
            assert_ne!(id_busy, id_cold);
            let _ = rt.coordinator.release_request_all(11);
            assert!(!rt.state_store.disk.as_ref().unwrap().staging_free());
            pause
        };
        inner.set_active_scheduled_seqs(&[]);

        let started_b = Instant::now();
        let admission_b = HybridSchedulerBackend::prepare_preemption_prefix(
            &mut inner,
            7,
            &query_cold,
            &[],
            true,
            SALT_HIT_COLD,
            32,
        )
        .expect("prepare_preemption_prefix cold-chain must park in WaitingForStaging");
        assert!(started_b.elapsed() < Duration::from_millis(50));
        let mut restore_b = match admission_b {
            ScheduledPrefixAdmission::Waiting { restore, .. } => restore,
            ScheduledPrefixAdmission::Ready(_) => {
                panic!("prepare_preemption_prefix must return Waiting when staging is busy")
            }
        };
        assert!(matches!(
            restore_b.phase,
            Inkling2RestorePhase::WaitingForStaging
        ));
        assert!(restore_b.is_preemption_replay);

        drop(pause_b);
        let deadline_b = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore_b) {
            assert!(
                Instant::now() < deadline_b,
                "timed out waiting for StagingReady B"
            );
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                7,
                &mut restore_b,
                &mut uploads,
                &query_cold,
                &[],
                true,
            )
            .expect("poll waiting_for_staging B");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore_b) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(
            restore_b.phase,
            Inkling2RestorePhase::StagingReady
        ));
        assert!(restore_b.is_preemption_replay);

        // Landing `StagingReady` with a cold KV chain transitions to `Reading(prefetch)`!
        let step_reading = HybridSchedulerBackend::land_scheduled_restore(
            &mut inner,
            7,
            &mut restore_b,
            &query_cold,
            &[],
            true,
        )
        .expect("StagingReady with cold KV chain must start ChainPrefetch");
        assert!(step_reading.is_none());
        assert!(matches!(restore_b.phase, Inkling2RestorePhase::Reading(_)));
        assert!(
            restore_b.is_preemption_replay,
            "StagingReady -> Reading transition must preserve is_preemption_replay=true"
        );

        let deadline_read = Instant::now() + Duration::from_secs(10);
        while !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore_b) {
            assert!(
                Instant::now() < deadline_read,
                "timed out waiting for ChainPrefetch B"
            );
            uploads = RestoreUploadBudget::per_pass();
            let _ = HybridSchedulerBackend::poll_scheduled_restore(
                &mut inner,
                7,
                &mut restore_b,
                &mut uploads,
                &query_cold,
                &[],
                true,
            )
            .expect("poll Reading B");
            if !<Inkling2Inner as HybridSchedulerBackend>::scheduled_restore_lands(&restore_b) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        assert!(matches!(restore_b.phase, Inkling2RestorePhase::Landed(_)));
        assert!(
            restore_b.is_preemption_replay,
            "Reading -> Landed transition must preserve is_preemption_replay=true"
        );

        let landed_b = HybridSchedulerBackend::land_scheduled_restore(
            &mut inner,
            7,
            &mut restore_b,
            &query_cold,
            &[],
            true,
        )
        .expect("land preempted seq 7 after ChainPrefetch")
        .expect("ScheduledRestoreResult B");
        assert_eq!(landed_b.prefix.effective_cached_prefix_len, 64);
        assert_eq!(landed_b.prefix.suffix_len, query_cold.len() - 64);
        assert!(landed_b.prefix.reuse_cache);
        drop(restore_b);
        {
            let rt = inner.paged.as_ref().unwrap();
            assert_eq!(rt.state_store.disk_counters().ssd_hits, 2);
            let entry = rt.state_store.store.get(id_cold).expect("id_cold");
            assert!(!entry.checkpoint());
            assert!(
                !rt.state_store.is_prompt_head(id_cold),
                "Landed preemption replay must NOT mark prompt_heads"
            );
            assert!(
                !rt.state_store.has_pending_disk_upgrade(id_cold),
                "Landed preemption replay must NOT enqueue LabelPromote"
            );
        }

        if let Some(rt) = inner.paged.as_mut() {
            let _ = rt
                .state_store
                .close_cache(&rt.coordinator, Instant::now() + Duration::from_secs(5));
        }
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn cuda_tick_state_disk_defers_full_while_active_and_runs_at_turn_close_or_idle() {
        use super::{Tick, effective_state_disk_tick};

        let full = Tick::Full { command_pages: 4 };
        let wait = Tick::Wait {
            deadline: Instant::now() + Duration::from_millis(50),
        };

        // Metal always runs the requested tick unchanged.
        assert_eq!(effective_state_disk_tick(full, true, true, false), full);
        assert_eq!(effective_state_disk_tick(full, true, false, false), full);
        assert_eq!(effective_state_disk_tick(wait, true, true, false), wait);

        // CUDA downgrades `Tick::Full` -> `Tick::Poll` during active turns to avoid D2H sync bubbles,
        // while keeping `Tick::Full` on turn close (`allow_cuda_active_full = true`) and idle ticks,
        // and never downgrading `Tick::Wait` or `Tick::Poll`.
        assert_eq!(
            effective_state_disk_tick(full, false, true, false),
            Tick::Poll
        );
        assert_eq!(effective_state_disk_tick(full, false, true, true), full);
        assert_eq!(effective_state_disk_tick(full, false, false, false), full);
        assert_eq!(effective_state_disk_tick(wait, false, true, false), wait);
        assert_eq!(
            effective_state_disk_tick(Tick::Poll, false, true, false),
            Tick::Poll
        );
    }

    #[test]
    fn cuda_active_peer_turn_still_advances_due_write_behind_anchor_to_ssd() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use std::sync::atomic::{AtomicU32, Ordering};

        use super::CUDA_ACTIVE_FULL_TICK_INTERVAL;
        use mlx_core::disk_tier::state_disk::DELAY_SECONDS;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, stats};
        use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::governor::monitor;
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-cuda-active-peer-ssd-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let mut inner = build_synthetic_dflash2_inner(256, None);
        let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
        let model_id = 0xC0DA_0005u64;
        inner.memory_registration = Some(
            governor
                .register_model(ModelRegistration {
                    model_id,
                    hard_budget: 16 * G,
                    untracked: 0,
                    page_bytes: 4096,
                })
                .expect("register"),
        );
        let geom = mlx_core::models::inkling2::state_disk::Inkling2StateGeometry::from_coordinator(
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
        )
        .unwrap();
        let pid = mlx_core::models::inkling2::state_disk::compute_path_identity(
            &temp_root,
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
            &geom,
            Some(1024),
            None,
        );
        assert!(inner.attach_state_disk(&disk_opts, move || pid).is_some());

        let wakes = Arc::new(AtomicU32::new(0));
        let counted = Arc::clone(&wakes);
        monitor::register_waker(
            model_id,
            Box::new(move || {
                counted.fetch_add(1, Ordering::AcqRel);
                true
            }),
        );

        // Turn A (seq 1) finishes and publishes a 64-token ordinary anchor (2 Global KV blocks)
        // to WriteBehind at t = 0.0, while peer Turn B (seq 2) stays active throughout.
        let tokens_a: Vec<u32> = (2000u32..2064u32).collect();
        let tokens_b: Vec<u32> = (3000u32..3032u32).collect();
        let peer_seq = 2u32;
        let id_a = {
            let rt = inner.paged.as_mut().unwrap();
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                inner.config.num_layer_visits(),
                inner.config.sconv_kernel_size,
                inner.config.num_key_value_heads * inner.config.head_dim,
                inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            rt.coordinator.record_tokens_all(1, &tokens_a).unwrap();
            rt.coordinator.prune_sliding_all(1).unwrap();
            let id_a = rt
                .state_store
                .capture_boundary_with_window_and_options(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    tokens_a.len() as u32,
                    0,
                    super::StateClass::Ordinary,
                    None,
                    None,
                    super::CaptureOptions {
                        keep_prev_checkpoint: true,
                        enqueue_write_behind: true,
                        is_head: false,
                        allow_staging_wait: false,
                        now: 0.0,
                    },
                )
                .unwrap()
                .unwrap();
            let _ = rt.coordinator.release_request_all(1);

            rt.coordinator.reset_scheduled_request(peer_seq).unwrap();
            rt.coordinator
                .record_tokens_all(peer_seq, &tokens_b)
                .unwrap();
            rt.active_scheduled_seqs.insert(peer_seq);
            id_a
        };

        // 1. Before `DELAY_SECONDS`: CUDA active tick downgrades to `Tick::Poll` (no due work),
        //    leaves `last_cuda_active_disk_tick == None`, and arms monitor wakeup at `DELAY_SECONDS`.
        io.with(|s| s.now = 0.0);
        inner.tick_state_disk_with_host_metal(super::Tick::Full { command_pages: 0 }, false, false);
        {
            let rt = inner.paged.as_ref().unwrap();
            assert!(
                rt.last_cuda_active_disk_tick.is_none(),
                "pre-deadline active CUDA tick with no ready SSD work must downgrade to Tick::Poll"
            );
            assert!(
                rt.state_store.store.get(id_a).unwrap().disk().is_none(),
                "anchor must not start before DELAY_SECONDS"
            );
        }
        io.with(|s| s.now = DELAY_SECONDS - 0.1);
        monitor::tick(governor);
        assert_eq!(wakes.load(Ordering::Acquire), 0);
        io.with(|s| s.now = DELAY_SECONDS);
        monitor::tick(governor);
        assert_eq!(
            wakes.load(Ordering::Acquire),
            1,
            "monitor wakeup must fire at DELAY_SECONDS even while a peer turn is active"
        );
        monitor::wake_taken(model_id);

        // 2. Anti-bubble throttle check: when `last_cuda_active_disk_tick` is fresh (< 1s),
        //    even a due WriteBehind entry is deferred to `Tick::Poll` AND `monitor::set_next_wakeup`
        //    is pushed out to `now + remaining` (~1s) instead of spinning immediately or clearing.
        inner.paged.as_mut().unwrap().last_cuda_active_disk_tick = Some(Instant::now());
        inner.tick_state_disk_with_host_metal(super::Tick::Full { command_pages: 0 }, false, false);
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .store
                .get(id_a)
                .unwrap()
                .disk()
                .is_none(),
            "fresh last_cuda_active_disk_tick must throttle mid-decode Tick::Full to Tick::Poll"
        );
        io.with(|s| s.now = DELAY_SECONDS + 0.25);
        monitor::tick(governor);
        assert_eq!(
            wakes.load(Ordering::Acquire),
            1,
            "throttled active CUDA wakeup must not fire before CUDA_ACTIVE_FULL_TICK_INTERVAL"
        );
        io.with(|s| s.now = DELAY_SECONDS + CUDA_ACTIVE_FULL_TICK_INTERVAL.as_secs_f64() + 0.1);
        monitor::tick(governor);
        assert_eq!(
            wakes.load(Ordering::Acquire),
            2,
            "throttled active CUDA wakeup must fire once CUDA_ACTIVE_FULL_TICK_INTERVAL elapses"
        );
        monitor::wake_taken(model_id);

        // 3. Once the interval elapses, running ONLY `HybridSchedulerBackend::tick_state_disk`
        //    (`Tick::Full { command_pages: 0 }`, without `allow_cuda_active_full`) while peer Turn B
        //    stays active must start Turn A's state blob, advance its KV chain to landed, and make
        //    Turn A restorable purely from SSD BEFORE Turn B closes.
        let expired = Instant::now() - CUDA_ACTIVE_FULL_TICK_INTERVAL - Duration::from_millis(10);
        inner.paged.as_mut().unwrap().last_cuda_active_disk_tick = Some(expired);
        // Verify explicit CUDA-mode pass starts Turn A and stamps `last_cuda_active_disk_tick`.
        inner.tick_state_disk_with_host_metal(super::Tick::Full { command_pages: 0 }, false, false);
        {
            let rt = inner.paged.as_ref().unwrap();
            assert!(
                rt.last_cuda_active_disk_tick.is_some_and(|t| t > expired),
                "bounded CUDA active Tick::Full must refresh last_cuda_active_disk_tick"
            );
            assert!(
                rt.state_store.store.get(id_a).unwrap().disk().is_some(),
                "due anchor must start persisting while peer turn stays active"
            );
        }

        // Drive the remaining landings and KV chain via the public `HybridSchedulerBackend::tick_state_disk`
        // (backdating `last_cuda_active_disk_tick` each pass so the test completes without multi-second sleeps).
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            inner.paged.as_mut().unwrap().last_cuda_active_disk_tick =
                Some(Instant::now() - CUDA_ACTIVE_FULL_TICK_INTERVAL - Duration::from_millis(10));
            let _ = HybridSchedulerBackend::tick_state_disk(
                &mut inner,
                super::Tick::Full { command_pages: 0 },
            );
            let rt = inner.paged.as_ref().unwrap();
            let disk = rt.state_store.disk.as_ref().unwrap();
            let landed = rt
                .state_store
                .store
                .get(id_a)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.landed && !c.chain_owed);
            if landed && disk.write_behind.snapshot().waiting == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        // Peer Turn B is STILL active! Turn A must now be durable and restorable purely from SSD.
        {
            let rt = inner.paged.as_mut().unwrap();
            assert!(
                rt.active_scheduled_seqs.contains(&peer_seq),
                "peer Turn B must still be active when Turn A finishes landing to SSD"
            );
            let snap = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .write_behind
                .snapshot();
            assert_eq!(snap.waiting, 0, "WriteBehind must settle Turn A");
            assert_eq!(snap.durable, 1, "Turn A must settle as Durable");
            assert!(
                rt.state_store
                    .store
                    .get(id_a)
                    .and_then(|e| e.disk())
                    .is_some_and(|c| c.landed && !c.chain_owed),
                "Turn A state blob and full KV chain must both be landed on SSD"
            );

            // Drop Turn A's RAM copy and evict hot blocks to verify pure-SSD restorability.
            assert!(rt.state_store.store.drop_ram(id_a).is_some());
            rt.state_store.sync_marks(&rt.coordinator);
            rt.coordinator
                .evict_all_hot_blocks_without_suppress()
                .unwrap();
            assert!(
                rt.state_store.store.get(id_a).unwrap().ram().is_none(),
                "RAM copy must be dropped before SSD restorability check"
            );
            assert!(
                rt.state_store.is_restorable(&rt.coordinator, id_a),
                "Turn A must be restorable purely from SSD before peer Turn B closes"
            );
        }

        // 4. Once durable and settled, monitor wakeup clears to `None` even while peer Turn B stays active.
        inner.tick_state_disk_with_host_metal(super::Tick::Full { command_pages: 0 }, false, false);
        io.with(|s| s.now = DELAY_SECONDS + 100.0);
        monitor::tick(governor);
        assert_eq!(
            wakes.load(Ordering::Acquire),
            2,
            "cleared wakeup must not trigger spurious wakes once Turn A is durable"
        );

        monitor::forget_waker(model_id);
        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn cuda_active_peer_tick_caps_chain_captures_per_tick() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use super::{CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK, CUDA_ACTIVE_FULL_TICK_INTERVAL};
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};

        let temp_root =
            std::env::temp_dir().join(format!("inkling2-cuda-active-cap-{}", uuid::Uuid::new_v4()));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let mut inner = build_synthetic_dflash2_inner(512, None);
        let geom = mlx_core::models::inkling2::state_disk::Inkling2StateGeometry::from_coordinator(
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
        )
        .unwrap();
        let pid = mlx_core::models::inkling2::state_disk::compute_path_identity(
            &temp_root,
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
            &geom,
            Some(1024),
            None,
        );
        assert!(inner.attach_state_disk(&disk_opts, move || pid).is_some());

        // Turn A publishes a 6-block (192-token) chain (> CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK == 2)
        // and stages its state blob while peer Turn B (seq 2) stays active.
        let tokens_a: Vec<u32> = (4000u32..4192u32).collect();
        let tokens_b: Vec<u32> = (5000u32..5032u32).collect();
        let id_a = {
            let rt = inner.paged.as_mut().unwrap();
            let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
                inner.config.num_layer_visits(),
                inner.config.sconv_kernel_size,
                inner.config.num_key_value_heads * inner.config.head_dim,
                inner.config.hidden_size,
                mlx_core::array::DType::BFloat16,
            )
            .unwrap();
            rt.coordinator.reset_scheduled_request(1).unwrap();
            for chunk in tokens_a.chunks(32) {
                rt.coordinator.record_tokens_all(1, chunk).unwrap();
                rt.coordinator.prune_sliding_all(1).unwrap();
            }
            let id_a = rt
                .state_store
                .capture_boundary_with_window_and_options(
                    &mut rt.coordinator,
                    &conv,
                    1,
                    &tokens_a,
                    tokens_a.len() as u32,
                    0,
                    super::StateClass::Ordinary,
                    None,
                    None,
                    super::CaptureOptions {
                        keep_prev_checkpoint: true,
                        enqueue_write_behind: false,
                        is_head: true,
                        allow_staging_wait: false,
                        now: 0.0,
                    },
                )
                .unwrap()
                .unwrap();
            let _ = rt.coordinator.release_request_all(1);
            assert!(rt.state_store.stage_entry(
                &rt.coordinator,
                id_a,
                mlx_paged_attn::MakeRoom::Evict,
                true,
            ));
            let dl = Instant::now() + Duration::from_secs(5);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                let _ = rt.state_store.disk.as_ref().unwrap().await_landing(dl);
                let _ = rt.state_store.poll_offload(&rt.coordinator);
            }
            rt.coordinator.reset_scheduled_request(2).unwrap();
            rt.coordinator.record_tokens_all(2, &tokens_b).unwrap();
            rt.active_scheduled_seqs.insert(2);
            id_a
        };

        let enqueued_before = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk
            .as_ref()
            .unwrap()
            .tier
            .manager
            .stats()
            .enqueued;

        // One active CUDA tick must capture at most `CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK` blocks
        // (leaving remaining blocks owed instead of bursting all 6 blocks mid-decode).
        inner.paged.as_mut().unwrap().last_cuda_active_disk_tick =
            Some(Instant::now() - CUDA_ACTIVE_FULL_TICK_INTERVAL - Duration::from_millis(10));
        inner.tick_state_disk_with_host_metal(super::Tick::Full { command_pages: 0 }, false, false);

        let rt = inner.paged.as_ref().unwrap();
        let enqueued_delta = rt
            .state_store
            .disk
            .as_ref()
            .unwrap()
            .tier
            .manager
            .stats()
            .enqueued
            .saturating_sub(enqueued_before);
        assert_eq!(
            enqueued_delta, CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK as u64,
            "active CUDA peer tick must cap chain captures at CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK"
        );
        assert!(
            rt.state_store
                .store
                .get(id_a)
                .and_then(|e| e.disk())
                .is_some_and(|c| c.chain_owed),
            "remaining blocks must stay owed for subsequent ticks"
        );

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn cuda_active_peer_tick_shares_capture_budget_with_write_behind_and_nonzero_command_pages() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use super::{CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK, CUDA_ACTIVE_FULL_TICK_INTERVAL};
        use mlx_core::disk_tier::state_disk::DELAY_SECONDS;
        use mlx_core::disk_tier::{CacheDisk, DiskTierOptions};
        use mlx_core::models::inkling2::model::Inkling2Inner;

        let temp_root = std::env::temp_dir().join(format!(
            "inkling2-cuda-active-shared-budget-{}",
            uuid::Uuid::new_v4()
        ));
        let cache_dir = temp_root.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let disk_opts = DiskTierOptions {
            cache_disk: CacheDisk::Bytes(128u64 << 20),
            persistent: true,
            cache_dir: Some(cache_dir),
            temp_root: Some(temp_root.clone()),
        };

        let mut inner = build_synthetic_dflash2_inner(1024, None);
        let geom = mlx_core::models::inkling2::state_disk::Inkling2StateGeometry::from_coordinator(
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
        )
        .unwrap();
        let pid = mlx_core::models::inkling2::state_disk::compute_path_identity(
            &temp_root,
            &inner.config,
            &inner.paged.as_ref().unwrap().coordinator,
            &geom,
            Some(1024),
            None,
        );
        assert!(inner.attach_state_disk(&disk_opts, move || pid).is_some());

        let due_now = inner.governor_now() - DELAY_SECONDS - 10.0;
        let tokens_a: Vec<u32> = (6000u32..6192u32).collect(); // 6 blocks (owed chain A)
        let tokens_wb1: Vec<u32> = (7000u32..7192u32).collect(); // 6 blocks (due WriteBehind B1)
        let tokens_c: Vec<u32> = (8000u32..8032u32).collect(); // 1 block  (owed chain C for 1+1)
        let tokens_wb2: Vec<u32> = (9000u32..9192u32).collect(); // 6 blocks (due WriteBehind B2)
        let tokens_wb3: Vec<u32> = (10000u32..10192u32).collect(); // 6 blocks (due WriteBehind B3)
        let tokens_peer: Vec<u32> = (11000u32..11032u32).collect();

        let conv = mlx_core::models::inkling2::short_conv::Inkling2ShortConvState::new(
            inner.config.num_layer_visits(),
            inner.config.sconv_kernel_size,
            inner.config.num_key_value_heads * inner.config.head_dim,
            inner.config.hidden_size,
            mlx_core::array::DType::BFloat16,
        )
        .unwrap();

        let publish = |inner: &mut Inkling2Inner,
                       seq: u32,
                       tokens: &[u32],
                       enqueue_wb: bool|
         -> mlx_core::disk_tier::store::EntryId {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(seq).unwrap();
            for chunk in tokens.chunks(32) {
                rt.coordinator.record_tokens_all(seq, chunk).unwrap();
                rt.coordinator.prune_sliding_all(seq).unwrap();
            }
            let id = rt
                .state_store
                .capture_boundary_with_window_and_options(
                    &mut rt.coordinator,
                    &conv,
                    seq,
                    tokens,
                    tokens.len() as u32,
                    0,
                    super::StateClass::Ordinary,
                    None,
                    None,
                    super::CaptureOptions {
                        keep_prev_checkpoint: true,
                        enqueue_write_behind: enqueue_wb,
                        is_head: true,
                        allow_staging_wait: false,
                        now: due_now,
                    },
                )
                .unwrap()
                .unwrap();
            let _ = rt.coordinator.release_request_all(seq);
            id
        };

        let stage_and_wait_blob = |inner: &mut Inkling2Inner, id| {
            let rt = inner.paged.as_mut().unwrap();
            assert!(rt.state_store.stage_entry(
                &rt.coordinator,
                id,
                mlx_paged_attn::MakeRoom::Evict,
                true,
            ));
            let dl = Instant::now() + Duration::from_secs(5);
            while rt.state_store.disk.as_ref().unwrap().writing() {
                let _ = rt.state_store.disk.as_ref().unwrap().await_landing(dl);
                let _ = rt.state_store.poll_offload(&rt.coordinator);
            }
        };

        let count_kv_on_disk = |inner: &Inkling2Inner, id| -> usize {
            let rt = inner.paged.as_ref().unwrap();
            let disk = rt.state_store.disk.as_ref().unwrap();
            let entry = rt.state_store.store.get(id).unwrap();
            disk.engine
                .kv_chain_keys(entry)
                .iter()
                .filter(|k| {
                    disk.tier
                        .manager
                        .contains_in(k, mlx_paged_attn::ColdGroup::Kv)
                })
                .count()
        };

        // Keep an active peer turn running throughout all 3 active-CUDA passes.
        {
            let rt = inner.paged.as_mut().unwrap();
            rt.coordinator.reset_scheduled_request(99).unwrap();
            rt.coordinator.record_tokens_all(99, &tokens_peer).unwrap();
            rt.active_scheduled_seqs.insert(99);
        }

        // Case 1 (2 + 0 = 2) with nonzero `command_pages: 4`:
        // `id_a` already owes 6 KV blocks AND `id_wb1` is a due WriteBehind point with 6 missing
        // KV blocks. One active CUDA `Tick::Full { command_pages: 4 }` pass must capture 2 blocks
        // in `engine.tick` (exhausting the budget to 0), stage `id_wb1`'s state blob in
        // `WriteBehind::step`, and capture 0 additional KV blocks for `id_wb1`!
        let id_a = publish(&mut inner, 1, &tokens_a, false);
        stage_and_wait_blob(&mut inner, id_a);
        let id_wb1 = publish(&mut inner, 2, &tokens_wb1, true);

        let enqueued_before_1 = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk
            .as_ref()
            .unwrap()
            .tier
            .manager
            .stats()
            .enqueued;
        inner.paged.as_mut().unwrap().last_cuda_active_disk_tick =
            Some(Instant::now() - CUDA_ACTIVE_FULL_TICK_INTERVAL - Duration::from_millis(10));
        inner.tick_state_disk_with_host_metal(super::Tick::Full { command_pages: 4 }, false, false);
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .drain(Duration::from_secs(5))
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            let enqueued_delta = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .stats()
                .enqueued
                .saturating_sub(enqueued_before_1);
            assert!(
                rt.state_store
                    .store
                    .get(id_wb1)
                    .is_some_and(|e| e.disk().is_some()),
                "WriteBehind::step must run and stage id_wb1's state blob"
            );
            let kv_a = count_kv_on_disk(&inner, id_a);
            let kv_wb1 = count_kv_on_disk(&inner, id_wb1);
            assert_eq!(kv_a, CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK);
            assert_eq!(
                kv_wb1, 0,
                "WriteBehind::step must capture 0 KV blocks once engine.tick exhausted the shared budget"
            );
            assert_eq!(
                enqueued_delta,
                CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK as u64 + 1,
                "total enqueues must be exactly 2 KV captures + 1 state blob"
            );
        }

        // Settle `id_a` and `id_wb1` cleanly before Case 2.
        {
            let dl = Instant::now() + Duration::from_secs(10);
            let now = inner.governor_now();
            let rt = inner.paged.as_mut().unwrap();
            while rt
                .state_store
                .store
                .get(id_a)
                .and_then(|e| e.disk())
                .is_some_and(|c| !c.landed || c.chain_owed)
                || rt
                    .state_store
                    .store
                    .get(id_wb1)
                    .and_then(|e| e.disk())
                    .is_some_and(|c| !c.landed || c.chain_owed)
            {
                let _ = rt
                    .state_store
                    .tick(&rt.coordinator, super::Tick::Wait { deadline: dl });
                std::thread::sleep(Duration::from_millis(5));
            }
            // Clear `id_wb1` from write_behind queue by running one idle poll/settle.
            rt.state_store.disk.as_mut().unwrap().write_behind.step(
                &mut (),
                now,
                0,
                false,
                true,
                |_, _| false,
                |_, _| false,
                |_, _, _| mlx_core::disk_tier::state_disk::PersistStatus::Durable,
            );
        }

        // Case 2 (1 + 1 = 2) with nonzero `command_pages: 4`:
        // `id_c` owes exactly 1 KV block AND `id_wb2` is a due WriteBehind point with 6 missing KV
        // blocks. `engine.tick` uses 1 of the 2 budget on `id_c`, leaving exactly 1 for
        // `WriteBehind::step` on `id_wb2` (total = 1 + 1 = 2 <= CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK).
        let id_c = publish(&mut inner, 3, &tokens_c, false);
        stage_and_wait_blob(&mut inner, id_c);
        let id_wb2 = publish(&mut inner, 4, &tokens_wb2, true);

        let enqueued_before_2 = inner
            .paged
            .as_ref()
            .unwrap()
            .state_store
            .disk
            .as_ref()
            .unwrap()
            .tier
            .manager
            .stats()
            .enqueued;
        inner.paged.as_mut().unwrap().last_cuda_active_disk_tick =
            Some(Instant::now() - CUDA_ACTIVE_FULL_TICK_INTERVAL - Duration::from_millis(10));
        inner.tick_state_disk_with_host_metal(super::Tick::Full { command_pages: 4 }, false, false);
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .drain(Duration::from_secs(5))
        );
        {
            let rt = inner.paged.as_ref().unwrap();
            let enqueued_delta = rt
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .stats()
                .enqueued
                .saturating_sub(enqueued_before_2);
            let kv_c = count_kv_on_disk(&inner, id_c);
            let kv_wb2 = count_kv_on_disk(&inner, id_wb2);
            assert_eq!(
                kv_c, 1,
                "engine.tick must capture id_c's 1 missing KV block"
            );
            assert_eq!(
                kv_wb2, 1,
                "WriteBehind::step must capture only the remaining 1 KV block of the shared budget"
            );
            assert_eq!(
                kv_c + kv_wb2,
                CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK,
                "combined KV captures across engine.tick + WriteBehind::step must equal budget (2)"
            );
            assert_eq!(
                enqueued_delta,
                CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK as u64 + 1,
                "total enqueues must be 1 KV (id_c) + 1 state blob (id_wb2) + 1 KV (id_wb2)"
            );
        }

        // Settle `id_c` and `id_wb2` before Case 3.
        {
            let dl = Instant::now() + Duration::from_secs(10);
            let now = inner.governor_now();
            let rt = inner.paged.as_mut().unwrap();
            while rt
                .state_store
                .store
                .get(id_c)
                .and_then(|e| e.disk())
                .is_some_and(|c| !c.landed || c.chain_owed)
                || rt
                    .state_store
                    .store
                    .get(id_wb2)
                    .and_then(|e| e.disk())
                    .is_some_and(|c| !c.landed || c.chain_owed)
            {
                let _ = rt
                    .state_store
                    .tick(&rt.coordinator, super::Tick::Wait { deadline: dl });
                std::thread::sleep(Duration::from_millis(5));
            }
            rt.state_store.disk.as_mut().unwrap().write_behind.step(
                &mut (),
                now,
                0,
                false,
                true,
                |_, _| false,
                |_, _| false,
                |_, _, _| mlx_core::disk_tier::state_disk::PersistStatus::Durable,
            );
        }

        // Case 3 (0 + 2 = 2) with nonzero `command_pages: 4`:
        // No owed chain for `engine.tick`; only a due WriteBehind point `id_wb3` with 6 missing KV
        // blocks. `WriteBehind::step` itself must still cap captures at 2 (not burst all 6).
        let id_wb3 = publish(&mut inner, 5, &tokens_wb3, true);
        inner.paged.as_mut().unwrap().last_cuda_active_disk_tick =
            Some(Instant::now() - CUDA_ACTIVE_FULL_TICK_INTERVAL - Duration::from_millis(10));
        inner.tick_state_disk_with_host_metal(super::Tick::Full { command_pages: 4 }, false, false);
        assert!(
            inner
                .paged
                .as_ref()
                .unwrap()
                .state_store
                .disk
                .as_ref()
                .unwrap()
                .tier
                .manager
                .drain(Duration::from_secs(5))
        );
        assert_eq!(
            count_kv_on_disk(&inner, id_wb3),
            CUDA_ACTIVE_CHAIN_CAPTURES_PER_TICK,
            "WriteBehind::step alone under nonzero command_pages must still cap captures at 2"
        );

        let _ = inner.close_state_disk(Instant::now() + Duration::from_secs(5));
        let _ = std::fs::remove_dir_all(&temp_root);
    }

    #[test]
    fn claim_step_rows_grows_extent_backed_swa_pool_inside_governor_scope() {
        if !mlx_core::engine::persistence::paged_kv_backend_available() {
            return;
        }
        use mlx_core::cache_limit::CacheLimitCoordinator;
        use mlx_core::disk_tier::CacheDisk;
        use mlx_core::engine::governor::governor::Governor;
        use mlx_core::engine::governor::host::Pressure;
        use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
        use mlx_core::engine::memory_plan::LiveMemory;
        use mlx_core::engine::scheduler::{StepKind, StepPlan, StepRow};
        use mlx_core::models::inkling2::kv_cache::{
            Inkling2KVCacheCoordinator, default_inkling2_kv_format,
        };
        use mlx_core::models::inkling2::memory::evaluate_inkling2_plan;
        use mlx_core::models::inkling2::model::Inkling2Inner;
        use mlx_core::models::inkling2::paged_forward::Inkling2PagedRuntime;
        use mlx_core::transformer::Activations;

        let mut inner = build_synthetic_dflash2_inner_with_window(256, Some(20), 64, 4);
        let recency = Arc::clone(&inner.cache_recency);
        let plan_mem = evaluate_inkling2_plan(
            "Inkling2-swa-scope-test",
            &inner.config,
            default_inkling2_kv_format(),
            LiveMemory {
                working_set_bytes: 4u64 << 30,
                active_bytes: 64u64 << 20,
                registered_pool_bytes: 0,
            },
            None,
            Some(256),
            4,
            CacheDisk::Off,
            None,
        )
        .expect("evaluate_inkling2_plan");
        assert!(
            plan_mem.swa_runway_blocks < plan_mem.swa_max_blocks,
            "test requires extent-grown SWA runway ({}) < max ({})",
            plan_mem.swa_runway_blocks,
            plan_mem.swa_max_blocks
        );

        let hc = Arc::new(CacheLimitCoordinator::new_for_test());
        let io = PressureGovernorIo::new(Arc::clone(&hc), 64 << 20, Pressure::Normal);
        let gov: &'static Governor = Box::leak(Box::new(Governor::new(
            Arc::clone(&io) as Arc<dyn mlx_core::engine::governor::governor::GovernorIo>
        )));
        let model_id = 0x5A0A_0001u64;
        let (guard, kv) = Inkling2KVCacheCoordinator::new_with_memory_plan(
            &inner.config,
            &plan_mem,
            model_id,
            gov,
            Arc::clone(&recency),
            Activations::Auto,
        )
        .expect("new_with_memory_plan");
        inner.memory_plan = Some(plan_mem.memory_plan);
        inner.memory_registration = Some(guard);
        inner.paged = Some(Inkling2PagedRuntime::from_coordinator(
            kv,
            plan_mem.max_chunk,
            recency,
        ));

        let mut sched = Inkling2SchedulerState::new(inner).expect("scheduler");
        let (tx, mut rx) = mpsc::unbounded_channel::<Inkling2Cmd>();
        let (reply, _done_rx) = tokio::sync::oneshot::channel();
        let cfg = ChatConfig {
            max_new_tokens: Some(32),
            enable_mtp: Some(false),
            reasoning_effort: Some("none".to_string()),
            reuse_cache: Some(true),
            cache_owner_id: Some("swa-scope-active".to_string()),
            ..ChatConfig::default()
        };
        tx.send(Inkling2Cmd::Chat(Box::new(ChatCmd::SessionStart {
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_calls: None,
                tool_call_id: None,
                is_error: None,
                reasoning_content: None,
                thinking_enabled: None,
                images: None,
                audio: None,
            }],
            config: cfg,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })))
        .expect("send SessionStart");
        let _ = sched.drive(&mut rx);
        let seq_active = *sched
            .owner_sequences
            .get("swa-scope-active")
            .expect("active owner seq");
        assert!(
            sched.running_turn(seq_active).is_some(),
            "test precondition: seq_active must remain running after prefill"
        );

        // Saturate all remaining free blocks in Group 1's initial runway with active peers so
        // `ensure_swa_headroom_for_total` MUST call `swa.try_grow_pool(shortfall)` inside
        // `claim_step_rows` when `seq_active` advances by 64 tokens.
        let (swa_before, cur_pos) = {
            let rt = sched.inner.paged.as_mut().unwrap();
            let cur = rt.coordinator.request_token_count_all(seq_active).unwrap();
            let swa_before = {
                let swa = rt.coordinator.sliding_adapter_mut().unwrap();
                let before = swa.block_telemetry().unwrap().total_blocks;
                let fill_toks = vec![11u32; 32];
                let mut next_peer = 500u32;
                let mut peers = Vec::new();
                while swa.block_telemetry().unwrap().free_blocks > 0 {
                    assert!(next_peer < 1000, "SWA free_blocks did not drain");
                    swa.begin_request(next_peer).unwrap();
                    swa.record_tokens(&fill_toks).unwrap();
                    peers.push(next_peer);
                    next_peer += 1;
                }
                swa.activate_request(seq_active).unwrap();
                (before, peers)
            };
            for peer in swa_before.1 {
                rt.active_scheduled_seqs.insert(peer);
            }
            (swa_before.0, cur)
        };

        // Call `claim_step_rows` OUTSIDE any Governor `Scope` (matching `plan_and_claim`):
        // SWA pool growth must enter `seq_active`'s Governor claim scope and grow cleanly with
        // zero `Failure::OutsideScope` refusal!
        assert!(
            gov.scope_claim().is_none(),
            "test precondition: claim_step_rows must start outside any Governor Scope"
        );
        let denied_before = gov.snapshot().denied_reservations;
        let step_plan = StepPlan {
            global_step: 2,
            rows: vec![StepRow {
                seq_id: seq_active,
                kind: StepKind::Prefill,
                token_start: cur_pos,
                num_tokens: 64,
                cancel_snapshot: false,
            }],
            contended: false,
            leader_cut: None,
            prefill_pass_ms: None,
        };
        let claims = Inkling2Inner::claim_step_rows(&mut sched, &step_plan);
        assert!(
            claims.grants.iter().all(Option::is_none),
            "planned row must be granted"
        );
        let swa_after = sched
            .inner
            .paged
            .as_ref()
            .unwrap()
            .coordinator
            .sliding_adapter()
            .unwrap()
            .block_telemetry()
            .unwrap()
            .total_blocks;
        assert!(
            swa_after > swa_before,
            "claim_step_rows must grow extent-backed SWA pool inside Governor Scope ({swa_before} -> {swa_after})"
        );
        assert_eq!(
            gov.snapshot().denied_reservations,
            denied_before,
            "SWA pool growth inside claim_step_rows must not trigger Governor refusal / OutsideScope"
        );
    }
}

mod flat_dual_lane_barrier_tests {
    use std::collections::HashMap;

    use mlx_paged_attn::CacheRecency;

    use super::*;
    use mlx_core::array::DType;
    use mlx_core::disk_tier::DiskTierOptions;
    use mlx_core::engine::napi_glue::chat_stream_plumbing;
    use mlx_core::engine::types::ChatConfig;
    use mlx_core::models::inkling2::config::Inkling2Config;
    use mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat;
    use mlx_core::models::inkling2::dspark::Inkling2DsparkContext;
    use mlx_core::models::inkling2::model::{default_decode_share, next_inkling2_model_id};
    use mlx_core::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkStates;
    use mlx_core::models::quantized_linear::LinearProj;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;
    use mlx_core::models::qwen3_5::dflash2::{
        DFLASH2_DRAFT_PROPOSALS, DFlash2ContextCache, tiny_dflash2_model_with_block,
    };
    use mlx_core::nn::{Embedding, Linear};
    use mlx_core::transformer::Activations;

    fn build_minimal_flat_inner() -> Inkling2Inner {
        let hidden = 16usize;
        let vocab = 32usize;
        let cfg_raw = serde_json::json!({
            "model_type": "inkling2",
            "hidden_size": hidden,
            "num_hidden_layers": 1,
            "num_physical_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "vocab_size": vocab,
            "sliding_window": 16,
            "n_layers_per_attn_res_block": 1
        })
        .to_string();
        let config = Inkling2Config::from_json_str(&cfg_raw, true).expect("minimal Inkling2Config");

        let emb_w =
            MxArray::zeros(&[vocab as i64, hidden as i64], Some(DType::BFloat16)).expect("emb_w");
        let embed_tokens = Embedding::from_weight(&emb_w).expect("embed_tokens");
        let embed_norm = MxArray::ones(&[hidden as i64], Some(DType::Float32)).expect("embed_norm");
        let output_res_query =
            MxArray::zeros(&[1, hidden as i64], Some(DType::Float32)).expect("out_res_q");
        let output_res_query_t = output_res_query.transpose(None).expect("out_res_q_t");
        let output_norm =
            MxArray::ones(&[hidden as i64], Some(DType::Float32)).expect("output_norm");
        let lm_head = LinearProj::Standard(Linear::from_weights(&emb_w, None).expect("lm_head"));

        let draft_target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: vocab as i32,
            hidden_size: 256,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 1,
            intermediate_size: 512,
            rms_norm_eps: 1e-6,
            head_dim: 128,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: 64,
            pad_token_id: 0,
            eos_token_id: 2,
            bos_token_id: 1,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000.0,
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        let draft = tiny_dflash2_model_with_block(&draft_target, DFLASH2_DRAFT_PROPOSALS)
            .expect("tiny DFlash2 draft");

        Inkling2Inner {
            config,
            embed_tokens,
            embed_norm,
            layers: Vec::new(),
            output_res_query,
            output_res_query_t,
            output_norm,
            lm_head,
            lm_head_bf16_unpadded: None,
            vision_encoder: None,
            tokenizer: None,
            dspark: None,
            dflash2: Some(draft),
            dflash2_identity: None,
            dspark_turn_contexts: HashMap::new(),
            cuda_dflash2_ctx: None,
            cuda_verify_budget: mlx_core::models::qwen3_5::verify_tree::VerifyBudget::new(),
            cuda_lookup_acceptance: mlx_core::models::qwen3_5::verify_tree::LookupAcceptance::new(),
            cuda_dspark_ctx: None,
            scheduled_dspark: Inkling2ScheduledDsparkStates::default(),
            paged: None,
            flat_cache: None,
            cuda_cache: None,
            cuda_kv_format: Inkling2CudaKvFormat::Bf16,
            cached_token_history: Vec::new(),
            cached_image_key: None,
            turn_cancel: None,
            model_id: next_inkling2_model_id(),
            memory_plan: None,
            memory_registration: None,
            wired: None,
            cache_recency: Arc::new(CacheRecency::new()),
            decode_share: default_decode_share(),
            max_context: None,
            activations: Activations::Auto,
            disk_options: DiskTierOptions::default(),
            prefill_runs: HashMap::new(),
        }
    }

    #[test]
    fn named_flat_to_flat_session_start_preserves_cuda_cache_and_history_into_next_turn() {
        let mut inner = build_minimal_flat_inner();
        assert!(inner.paged.is_none());

        let mut owner_sequences = HashMap::new();
        let mut owner_states = HashMap::new();
        let mut next_seq_id = 1u32;

        let history = vec![10u32, 11, 12, 13];
        let mut cuda_cache = inner.new_cuda_cache().expect("cuda_cache");
        cuda_cache.commit_linear(history.len());
        let mut dflash2_ctx =
            DFlash2ContextCache::new(&inner.dflash2.as_ref().expect("dflash2").config);
        dflash2_ctx.record_only(&history).expect("record_only");
        let mut dspark_ctx = Inkling2DsparkContext::new(1);
        dspark_ctx.committed_len = history.len() as i32;

        owner_states.insert(
            "alice".to_string(),
            Inkling2OwnerState {
                cached_token_history: history.clone(),
                cached_image_key: None,
                cached_paged_image_token_positions: Vec::new(),
                flat_cache: None,
                cuda_cache: Some(cuda_cache),
                cuda_dflash2_ctx: Some(dflash2_ctx),
                cuda_dspark_ctx: Some(dspark_ctx),
            },
        );

        // 1. Sync `SessionStart` for named flat owner "alice": `execute_dual_lane_chat_barrier`
        //    must preserve `owner_states["alice"]`, install it onto `inner`, and capture it back
        //    without wiping (tested with pre-turn cancel so `session_start` does not mutate state).
        let (reply, rx) = tokio::sync::oneshot::channel();
        execute_dual_lane_chat_barrier(
            &mut inner,
            ChatCmd::SessionStart {
                messages: Vec::new(),
                config: ChatConfig {
                    cache_owner_id: Some("alice".to_string()),
                    ..ChatConfig::default()
                },
                reply,
                cancelled: Arc::new(AtomicBool::new(true)),
            },
            SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        );
        let _ = rx.blocking_recv().expect("sync reply");

        assert!(
            !owner_sequences.contains_key("alice"),
            "flat owner must stay out of paged owner_sequences"
        );
        let saved = owner_states
            .get("alice")
            .expect("flat->flat SessionStart must preserve owner state");
        assert_eq!(saved.cached_token_history, history);
        assert_eq!(
            saved.cuda_cache.as_ref().map(|c| c.pos_offset),
            Some(history.len())
        );
        assert_eq!(
            saved
                .cuda_dflash2_ctx
                .as_ref()
                .map(DFlash2ContextCache::token_history),
            Some(history.as_slice())
        );
        assert_eq!(
            saved.cuda_dspark_ctx.as_ref().map(|c| c.committed_len),
            Some(history.len() as i32)
        );
        // `capture_flat_owner_state` must drain `inner` completely.
        assert!(inner.cuda_cache.is_none());
        assert!(inner.flat_cache.is_none());
        assert!(inner.cached_token_history.is_empty());
        assert!(inner.cached_image_key.is_none());
        assert!(inner.cuda_dflash2_ctx.is_none());
        assert!(inner.cuda_dspark_ctx.is_none());

        // 2. Streaming `StreamSessionStart` for the same named flat owner also preserves state.
        let (plumbing, mut stream_rx) = chat_stream_plumbing();
        plumbing
            .cancelled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        execute_dual_lane_chat_barrier(
            &mut inner,
            ChatCmd::StreamSessionStart {
                messages: Vec::new(),
                config: ChatConfig {
                    cache_owner_id: Some("alice".to_string()),
                    ..ChatConfig::default()
                },
                stream_tx: plumbing.stream_tx,
                cancelled: plumbing.cancelled,
            },
            SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        );
        let _ = stream_rx.try_recv();

        let saved_after_stream = owner_states
            .get("alice")
            .expect("flat->flat StreamSessionStart must preserve owner state");
        assert_eq!(saved_after_stream.cached_token_history, history);
        assert_eq!(
            saved_after_stream.cuda_cache.as_ref().map(|c| c.pos_offset),
            Some(history.len())
        );
        assert!(inner.cached_token_history.is_empty());
        assert!(inner.cuda_cache.is_none());
    }

    #[test]
    fn named_flat_drains_metadata_and_ownerless_flat_preserves_cache() {
        let mut inner = build_minimal_flat_inner();
        let mut owner_sequences = HashMap::new();
        let mut owner_states = HashMap::new();
        let mut next_seq_id = 1u32;

        // 1. Named flat owner with history + image key runs and is captured back into owner_states.
        let mut named_cache = inner.new_cuda_cache().expect("named cuda_cache");
        named_cache.commit_linear(3);
        owner_states.insert(
            "named-owner".to_string(),
            Inkling2OwnerState {
                cached_token_history: vec![1, 2, 3],
                cached_image_key: Some(0xDEAD_BEEF),
                cached_paged_image_token_positions: Vec::new(),
                flat_cache: None,
                cuda_cache: Some(named_cache),
                cuda_dflash2_ctx: None,
                cuda_dspark_ctx: None,
            },
        );

        let (reply, rx) = tokio::sync::oneshot::channel();
        execute_dual_lane_chat_barrier(
            &mut inner,
            ChatCmd::SessionStart {
                messages: Vec::new(),
                config: ChatConfig {
                    cache_owner_id: Some("named-owner".to_string()),
                    ..ChatConfig::default()
                },
                reply,
                cancelled: Arc::new(AtomicBool::new(true)),
            },
            SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        );
        let _ = rx.blocking_recv().expect("named reply");

        // Named owner retained its metadata, while `inner` has ZERO leftover metadata.
        let saved = owner_states.get("named-owner").expect("named owner saved");
        assert_eq!(saved.cached_token_history, vec![1, 2, 3]);
        assert_eq!(saved.cached_image_key, Some(0xDEAD_BEEF));
        assert!(inner.cached_token_history.is_empty());
        assert!(inner.cached_image_key.is_none());
        assert!(inner.cuda_cache.is_none());

        // 2. Subsequent ownerless flat turn sees clean state (no metadata leaked from named owner).
        let (reply2, rx2) = tokio::sync::oneshot::channel();
        execute_dual_lane_chat_barrier(
            &mut inner,
            ChatCmd::SessionStart {
                messages: Vec::new(),
                config: ChatConfig::default(),
                reply: reply2,
                cancelled: Arc::new(AtomicBool::new(true)),
            },
            SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        );
        let _ = rx2.blocking_recv().expect("ownerless reply");
        assert!(inner.cached_token_history.is_empty());
        assert!(inner.cached_image_key.is_none());
        assert!(inner.cuda_cache.is_none());

        // 3. Consecutive ownerless flat turns preserve `cuda_cache` + history + draft context.
        let mut ownerless_cache = inner.new_cuda_cache().expect("ownerless cuda_cache");
        ownerless_cache.commit_linear(5);
        inner.cuda_cache = Some(ownerless_cache);
        inner.cached_token_history = vec![20, 21, 22, 23, 24];
        let mut dflash2_ctx =
            DFlash2ContextCache::new(&inner.dflash2.as_ref().expect("dflash2").config);
        dflash2_ctx
            .record_only(&inner.cached_token_history)
            .expect("record_only");
        inner.cuda_dflash2_ctx = Some(dflash2_ctx);
        let mut dspark_ctx = Inkling2DsparkContext::new(1);
        dspark_ctx.committed_len = 5;
        inner.cuda_dspark_ctx = Some(dspark_ctx);

        let (reply3, rx3) = tokio::sync::oneshot::channel();
        execute_dual_lane_chat_barrier(
            &mut inner,
            ChatCmd::SessionStart {
                messages: Vec::new(),
                config: ChatConfig::default(),
                reply: reply3,
                cancelled: Arc::new(AtomicBool::new(true)),
            },
            SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        );
        let _ = rx3.blocking_recv().expect("ownerless reuse reply");
        assert_eq!(inner.cuda_cache.as_ref().map(|c| c.pos_offset), Some(5));
        assert_eq!(inner.cached_token_history, vec![20, 21, 22, 23, 24]);
        assert_eq!(
            inner
                .cuda_dflash2_ctx
                .as_ref()
                .map(DFlash2ContextCache::token_history),
            Some([20u32, 21, 22, 23, 24].as_slice())
        );
        assert_eq!(
            inner.cuda_dspark_ctx.as_ref().map(|c| c.committed_len),
            Some(5)
        );

        // 4. `prepare_ownerless_barrier(false)` (paged lane) STILL clears history, image key, and draft ctx.
        inner.cached_image_key = Some(42);
        inner.prepare_ownerless_barrier(false);
        assert!(inner.cached_token_history.is_empty());
        assert!(inner.cached_image_key.is_none());
        assert!(
            inner
                .cuda_dflash2_ctx
                .as_ref()
                .is_some_and(|c| c.token_history().is_empty())
        );
        assert!(inner.cuda_dspark_ctx.is_none());
    }
}
