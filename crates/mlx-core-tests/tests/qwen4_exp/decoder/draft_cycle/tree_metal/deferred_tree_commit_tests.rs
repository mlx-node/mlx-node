use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::engine::backend::PagedBackend;
use mlx_core::engine::hybrid_scheduler::HybridSchedulerBackend;
use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
use mlx_core::models::qwen4_exp::decoder::draft_cycle::tree_metal::*;
use mlx_core::models::qwen4_exp::decoder::*;
use mlx_core::models::qwen4_exp::*;
use mlx_core::transformer::paged_kv_cache_adapter::SeqId;
use std::sync::Arc;

fn fixture_decoder() -> Decoder {
    let path = mlx_core_tests::fixture("qwen4-exp/bf16/paged");
    let raw_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path.join("config.json")).unwrap()).unwrap();
    let cfg = mlx_core::models::qwen4_exp::config::Config::parse(&raw_cfg).unwrap();
    let mut store = mlx_core::models::qwen4_exp::weights::Store::open_fixture(&path, None).unwrap();
    store.finish_fixture_load().unwrap();
    let mut decoder = Decoder::new(cfg.clone(), store).unwrap();
    decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
    decoder
}

fn test_tokenizer() -> Arc<mlx_core::tokenizer::Qwen3Tokenizer> {
    static TOKENIZER: std::sync::OnceLock<Arc<mlx_core::tokenizer::Qwen3Tokenizer>> =
        std::sync::OnceLock::new();
    Arc::clone(TOKENIZER.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen4-tree-metal-tok-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer_path = dir.join("tokenizer.json");
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"chat_template":"a"}"#).unwrap();
        std::fs::write(
            &tokenizer_path,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"<unk>":2},"unk_token":"<unk>"}}"#,
        )
        .unwrap();
        let tok = Arc::new(
            mlx_core::tokenizer::Qwen3Tokenizer::load_from_file_sync(
                tokenizer_path.to_str().unwrap(),
            )
            .unwrap(),
        );
        let _ = std::fs::remove_dir_all(&dir);
        tok
    }))
}

fn fixture_inner() -> Inner {
    let path = mlx_core_tests::fixture("qwen4-exp/bf16/paged");
    let raw_cfg: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path.join("config.json")).unwrap()).unwrap();
    let cfg = mlx_core::models::qwen4_exp::config::Config::parse(&raw_cfg).unwrap();
    let mut store = mlx_core::models::qwen4_exp::weights::Store::open_fixture(&path, None).unwrap();
    store.finish_fixture_load().unwrap();
    let vision = mlx_core::models::qwen4_exp::media::Vision::metadata(
        &serde_json::Value::Null,
        &store,
        &cfg,
    )
    .unwrap();
    let mut decoder = Decoder::new(cfg.clone(), store).unwrap();
    decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
    Inner {
        decoder,
        tokenizer: test_tokenizer(),
        defaults: Default::default(),
        saved_history: mlx_core::models::qwen4_exp::SavedHistory::default(),
        rows: Default::default(),
        row_access_seq: 0,
        row_last_used: Default::default(),
        evicted_barrier_seqs: Vec::new(),
        in_chat_barrier: false,
        pending_turn_salt: std::cell::Cell::new(None),
        active_seq: None,
        mtp: Default::default(),
        has_mtp: false,
        vision,
        media_prefill: None,
        media_specs: Default::default(),
        exclusive_draft_armed: false,
        _pool_guard: None,
        memory_plan: mlx_core::engine::memory_plan::MemoryPlan::with_dynamic(
            mlx_core::models::qwen4_exp::memory::WORKING_BYTES,
        ),
        max_context: None,
        open_turns: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: mlx_core::models::qwen4_exp::prefix_state::States::new(Vec::new()),
        prefill_runs: Default::default(),
        disk: None,
        telemetry: Arc::new(mlx_core::models::qwen4_exp::prefix_disk::Telemetry::default()),
        draft: None,
    }
}

fn arm_synthetic_deferred_tree_commit(decoder: &mut Decoder) -> MxArray {
    arm_synthetic_deferred_tree_commit_for(decoder, 1)
}

fn arm_synthetic_deferred_tree_commit_for(decoder: &mut Decoder, seq: SeqId) -> MxArray {
    let a = MxArray::ones(&[2, 8], Some(DType::BFloat16)).unwrap();
    let b = MxArray::ones(&[2, 8], Some(DType::BFloat16)).unwrap();
    let lazy = a.add(&b).unwrap();
    decoder.pending_tree_commit_flush.push(lazy.clone());
    decoder.has_deferred_tree_commit_pool_writes = true;
    decoder.pending_tree_commit_seq = Some(seq);
    assert!(decoder.has_pending_tree_commit());
    assert_eq!(decoder.pending_tree_commit_owner(), Some(seq));
    lazy
}

#[test]
fn deferred_tree_commit_drains_across_decoder_and_turn_switch_boundaries() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }
    // 1. `take_state` and `step` and `cell` and `verify_lanes` and `reset`
    //    must all drain `pending_tree_commit_flush` cleanly.
    let mut decoder = fixture_decoder();
    decoder.paged.as_mut().unwrap().begin_request(1).unwrap();
    let lazy = arm_synthetic_deferred_tree_commit(&mut decoder);
    let state = decoder.take_state();
    assert!(
        !decoder.has_pending_tree_commit(),
        "take_state must drain deferred tree commit"
    );
    assert_eq!(
        lazy.astype(DType::Float32).unwrap().to_float32().unwrap()[0],
        2.0
    );
    decoder.restore_state(state);

    // `step` drains deferred tree commit before running.
    let _ = arm_synthetic_deferred_tree_commit(&mut decoder);
    let _ = decoder.step(3).unwrap();
    assert!(
        !decoder.has_pending_tree_commit(),
        "step must drain deferred tree commit"
    );

    // `cell` drains deferred tree commit before taking snapshot.
    let _ = arm_synthetic_deferred_tree_commit(&mut decoder);
    let _ = decoder.cell(32).unwrap();
    assert!(
        !decoder.has_pending_tree_commit(),
        "cell must drain deferred tree commit"
    );

    // `reset` discards cleanly.
    let _ = arm_synthetic_deferred_tree_commit(&mut decoder);
    decoder.reset();
    assert!(
        !decoder.has_pending_tree_commit(),
        "reset must clear deferred tree commit"
    );

    // 2. `Inner` turn-switch (`activate_paged_seq` to peer seq 2),
    //    `scheduled_turn_closed`, `finalize_paged_turn`, `release_scheduled_*`,
    //    and `abort_paged_turn` must drain deferred tree commit cleanly.
    let mut inner = fixture_inner();
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let lazy_switch = arm_synthetic_deferred_tree_commit(&mut inner.decoder);
    // Same-seq activate keeps deferred commit intact for solo tree wave fusion.
    inner.activate_paged_seq(1).unwrap();
    assert!(
        inner.decoder.has_pending_tree_commit(),
        "same-seq activate_paged_seq must preserve deferred tree commit for fusion"
    );
    // Switching to seq 2 must drain seq 1's deferred commit before parking!
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).unwrap();
    assert!(
        !inner.decoder.has_pending_tree_commit(),
        "switching to peer sequence must drain deferred tree commit"
    );
    assert_eq!(
        lazy_switch
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()[0],
        2.0
    );

    // `scheduled_turn_closed` preserves committed deferred writes until
    // `finalize_paged_turn` flushes or invalidates them cleanly.
    let lazy_fin = arm_synthetic_deferred_tree_commit_for(&mut inner.decoder, 2);
    inner.scheduled_turn_closed(2);
    assert_eq!(
        inner.decoder.pending_tree_commit_owner(),
        Some(2),
        "scheduled_turn_closed must preserve committed deferred tree commit for finalize_paged_turn"
    );
    inner.finalize_paged_turn(true, 0);
    assert!(
        !inner.decoder.has_pending_tree_commit(),
        "finalize_paged_turn must drain deferred tree commit"
    );
    assert_eq!(
        lazy_fin
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()[0],
        2.0
    );

    // `abort_paged_turn` drains/clears cleanly.
    inner.activate_paged_seq(1).unwrap();
    let _ = arm_synthetic_deferred_tree_commit(&mut inner.decoder);
    inner.abort_paged_turn();
    assert!(
        !inner.decoder.has_pending_tree_commit(),
        "abort_paged_turn must clear deferred tree commit"
    );
}

#[test]
fn solo_tree_fallback_and_propose_failure_hook_drain_deferred_tree_commit() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }
    let mut inner = fixture_inner();
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let _ = inner.decoder.step(5).unwrap();

    // 1. Precondition miss (`try_verify_scheduled_solo_tree_metal` -> `Ok(None)`)
    //    must flush any deferred tree commit before returning `Ok(None)` so
    //    1D fallback starts clean.
    let lazy = arm_synthetic_deferred_tree_commit(&mut inner.decoder);
    let params =
        mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
            temperature: Some(0.0),
            ..Default::default()
        });
    let mut rng = rand::rng();
    let out = inner
        .try_verify_scheduled_solo_tree_metal(ScheduledSoloTreeVerifyRequest {
            seq_id: 1,
            anchor: 5,
            first_position: 1,
            token_history: &[5],
            max_nodes: 8,
            max_depth: 4,
            suppressed_open_token: None,
            stop_tokens: &[],
            params: &params,
            rng: &mut rng,
        })
        .unwrap();
    assert!(out.is_none());
    assert!(
        !inner.decoder.has_pending_tree_commit(),
        "solo tree Ok(None) fallback must flush deferred tree commit"
    );
    assert_eq!(
        lazy.astype(DType::Float32).unwrap().to_float32().unwrap()[0],
        2.0
    );

    // 2. Fault-injection guard fires once and restores cleanly on drop.
    {
        let _guard = fail_solo_tree_propose_once("injected solo tree propose failure");
        let err = check_fail_solo_tree_propose().unwrap_err();
        assert!(err.reason.contains("injected solo tree propose failure"));
        assert!(check_fail_solo_tree_propose().is_ok());
    }

    // 3. `metal_tree_capable` caches `metal_gdn_weights_f32` while keeping
    //    dynamic checks (like `self.paged.is_some()`) live.
    let mut dec = fixture_decoder();
    dec.metal_gdn_weights_f32 = Some(true);
    dec.paged = None;
    assert!(
        !dec.metal_tree_capable(),
        "dynamic paged check must stay live even when metal_gdn_weights_f32 is cached"
    );

    // 4. `check_verify_forward_headroom` throttles waves 1..63 on direct stores.
    dec.weights.plan.direct = true;
    dec.verify_headroom_wave = 0;
    for _ in 0..65 {
        dec.check_verify_forward_headroom().unwrap();
    }
    assert_eq!(dec.verify_headroom_wave, 65);

    // 5. Codex R1 + R8 regression: a failing deferred Metal tree-commit flush
    //    in `park_row` while switching to healthy peer seq 2 must quarantine
    //    ONLY outgoing owner seq 1, sync & discard seq 1's failed dirty pool
    //    writes so nothing leaks into seq 2, and allow healthy peer seq 2 to
    //    activate, validate, and step cleanly while seq 1 fails closed in
    //    `validate_verify_row` (preventing zero-draft verification from
    //    failing healthy peers) and invalidates its warm cache on turn close.
    let mut inner2 = fixture_inner();
    inner2.scheduled_turn_opened(1);
    inner2.scheduled_turn_opened(2);
    inner2.activate_paged_seq(1).unwrap();
    let _ = inner2.decoder.step(5).unwrap();
    let _lazy2 = arm_synthetic_deferred_tree_commit_for(&mut inner2.decoder, 1);
    inner2.decoder.has_deferred_tree_commit_pool_writes = true;
    {
        let _fail_park = mlx_core::array::fail_native_call_at(
            "qwen4::decoder::park_row",
            "injected_park_row_flush_fail",
        );
        inner2.activate_paged_seq(2).expect(
            "healthy peer seq 2 must activate cleanly when outgoing seq 1's park_row flush fails",
        );
    }
    assert_eq!(
        inner2.active_seq,
        Some(2),
        "active sequence must advance to healthy peer seq 2"
    );
    assert!(
        !inner2.decoder.has_pending_tree_commit(),
        "failed park_row flush must discard seq 1's dirty deferred writes before activating peer"
    );
    // Healthy peer seq 2 steps and validates cleanly!
    let _ = inner2.decoder.step(6).unwrap();
    inner2
        .validate_verify_row(&mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
            seq_id: 2,
            first_position: 1,
            tokens: vec![6],
            speculative: false,
        })
        .expect("healthy peer seq 2 must pass zero-draft validate_verify_row");
    // Quarantined seq 1 fails closed per-row in `validate_verify_row` BEFORE
    // entering a shared verification wave!
    let val_err = inner2
        .validate_verify_row(&mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
            seq_id: 1,
            first_position: 1,
            tokens: vec![5],
            speculative: false,
        })
        .expect_err("quarantined seq 1 must fail closed per-row in validate_verify_row");
    assert!(val_err.reason.contains("injected_park_row_flush_fail"));
    // Finalizing seq 1 clears its quarantine and releases its paged request.
    inner2.activate_paged_seq(1).unwrap();
    inner2.scheduled_turn_closed(1);
    inner2.finalize_paged_turn(true, 0);
    assert!(inner2.decoder.check_tree_commit_failed(1).is_ok());
    assert!(
        inner2
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "failed park_row owner seq 1 must release its paged request on turn close"
    );

    // 6. Codex R2 regression #1: normal `scheduled_turn_closed(1)` followed by
    //    `finalize_paged_turn(true, 0)` where flushing seq 1's deferred commit
    //    fails MUST invalidate seq 1's warm cache (paged block table released,
    //    decoder history & saved history cleared) rather than retaining stale
    //    KV/index state for reuse.
    let mut inner3 = fixture_inner();
    inner3.scheduled_turn_opened(1);
    inner3.activate_paged_seq(1).unwrap();
    let _ = inner3.decoder.step(5).unwrap();
    let _ = arm_synthetic_deferred_tree_commit_for(&mut inner3.decoder, 1);
    inner3.scheduled_turn_closed(1);
    // `scheduled_turn_closed` must NOT swallow or discard a committed deferred
    // commit; it remains pending until `finalize_paged_turn` flushes or invalidates it.
    assert_eq!(
        inner3.decoder.pending_tree_commit_owner(),
        Some(1),
        "scheduled_turn_closed must leave committed deferred writes to finalize_paged_turn"
    );
    {
        let _fail_fin = mlx_core::array::fail_native_call_at(
            "qwen4::decoder::finalize_paged_turn",
            "injected_finalize_flush_fail",
        );
        inner3.finalize_paged_turn(true, 0);
    }
    assert!(
        !inner3.decoder.has_pending_tree_commit(),
        "failed finalize_paged_turn must clear pending deferred commit"
    );
    assert!(
        inner3.decoder.history.is_empty(),
        "failed finalize_paged_turn must reset decoder history so warm cache is never reused"
    );
    assert!(
        inner3
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "failed finalize_paged_turn must release seq 1's paged request"
    );

    // 6b. Codex R4 regression: even when `eval_arrays_with_context` succeeds
    //     (simulating Metal's completion handler signaling the event before
    //     `array::wait()` ran), a Metal stream error caught by
    //     `synchronize_gpu_streams_checked` MUST still invalidate warm reuse.
    let mut inner3b = fixture_inner();
    inner3b.scheduled_turn_opened(1);
    inner3b.activate_paged_seq(1).unwrap();
    let _ = inner3b.decoder.step(5).unwrap();
    let _ = arm_synthetic_deferred_tree_commit_for(&mut inner3b.decoder, 1);
    inner3b.scheduled_turn_closed(1);
    {
        let _fail_sync = mlx_core::array::fail_native_call_at(
            "qwen4::decoder::finalize_paged_turn::sync",
            "injected_metal_stream_error_post_eval",
        );
        inner3b.finalize_paged_turn(true, 0);
    }
    assert!(
        !inner3b.decoder.has_pending_tree_commit(),
        "failed post-eval stream sync in finalize_paged_turn must clear pending commit"
    );
    assert!(
        inner3b.decoder.history.is_empty(),
        "failed post-eval stream sync in finalize_paged_turn must invalidate warm cache"
    );
    assert!(
        inner3b
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "failed post-eval stream sync in finalize_paged_turn must release paged request"
    );

    // 7. Codex R2 + R5 + R6 regression:
    //    (a) Evicting parked peer seq 2 via `release_scheduled_recurrent_for(2)`
    //        MUST NOT touch active seq 1's deferred commit.
    //    (b) Injecting a Metal execution failure AFTER submission during
    //        `preempt_scheduled_cache(2)` (`::sync`) MUST catch the error BEFORE
    //        `drain_paged_writes_before_release` can swallow it via unchecked
    //        `Stream::synchronize()`, latch the failure on owner seq 1, AND STILL
    //        release healthy victim seq 2's block table immediately so preemption
    //        under memory pressure never strands victim pages.
    //    (c) Even with the one-shot fault guard dropped, owner seq 1 must fail
    //        closed on further steps and invalidate its warm cache in
    //        `finalize_paged_turn(true, 0)`.
    let mut inner4 = fixture_inner();
    inner4.scheduled_turn_opened(2);
    inner4.activate_paged_seq(2).unwrap();
    let _ = inner4.decoder.step(4).unwrap();
    inner4.scheduled_turn_opened(1);
    inner4.activate_paged_seq(1).unwrap();
    let _ = inner4.decoder.step(5).unwrap();
    let _lazy4 = arm_synthetic_deferred_tree_commit_for(&mut inner4.decoder, 1);
    inner4.release_scheduled_recurrent_for(2);
    assert_eq!(
        inner4.decoder.pending_tree_commit_owner(),
        Some(1),
        "evicting parked peer seq 2 must preserve active seq 1's deferred commit"
    );
    {
        let _fail_preempt_sync = mlx_core::array::fail_native_call_at(
            "qwen4::decoder::preempt_cache::sync",
            "injected_metal_exec_fail_peer_preempt",
        );
        inner4
            .preempt_scheduled_cache(2, 0, mlx_core::engine::scheduler::PreemptionMode::Recompute)
            .expect(
                "preempting healthy victim seq 2 must succeed even if active seq 1's commit fails",
            );
    }
    assert!(
        inner4
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(2)
            .is_none(),
        "victim seq 2's paged block table must be released immediately on preemption"
    );
    assert!(
        !inner4.decoder.has_pending_tree_commit(),
        "failed owner buffers must be synced and discarded so peers are not blocked"
    );
    assert!(
        inner4.decoder.check_tree_commit_failed(1).is_err(),
        "failed owner commit during peer preemption must quarantine seq 1"
    );
    // Codex R7 regression: healthy peer seq 3 in a mixed `propose_draft_batch`
    // alongside quarantined seq 1 MUST succeed while ONLY seq 1 gets its
    // quarantined error!
    inner4.scheduled_turn_opened(3);
    inner4.activate_paged_seq(3).unwrap();
    let _ = inner4.decoder.step(7).unwrap();
    let mut rng_batch_1 = rand::rng();
    let mut rng_batch_2 = rand::rng();
    let mut batch_reqs = [
        mlx_core::engine::hybrid_scheduler::ScheduledProposalRequest {
            seq_id: 3,
            anchor: 7,
            max_drafts: 4,
            params: &params,
            rng: &mut rng_batch_1,
            confidence: false,
        },
        mlx_core::engine::hybrid_scheduler::ScheduledProposalRequest {
            seq_id: 1,
            anchor: 5,
            max_drafts: 4,
            params: &params,
            rng: &mut rng_batch_2,
            confidence: false,
        },
    ];
    let batch_out = inner4.propose_draft_batch(&mut batch_reqs);
    // `fixture_inner()` has no draft/MTP head attached, so healthy seq 3
    // proceeds past deferred-commit checks into `propose_mtp` (never seeing
    // seq 1's quarantined error) and continues decoding normally, while
    // quarantined seq 1 fails closed with its exact commit error.
    if let Err(ref err) = batch_out[0] {
        assert!(
            !err.reason.contains("injected_metal_exec_fail_peer_preempt"),
            "healthy peer seq 3 must not inherit seq 1's quarantined error: {}",
            err.reason
        );
    }
    let _ = inner4
        .decoder
        .step(8)
        .expect("healthy peer seq 3 must continue decoding while seq 1 is quarantined");
    assert!(
        batch_out[1]
            .as_ref()
            .map(|_| ())
            .unwrap_err()
            .reason
            .contains("injected_metal_exec_fail_peer_preempt"),
        "quarantined seq 1 must fail closed in mixed propose_draft_batch"
    );
    // Re-activating seq 1 and stepping fails closed; finalizing seq 1
    // invalidates its warm cache and releases its block table!
    inner4.activate_paged_seq(1).unwrap();
    let step_err = inner4
        .decoder
        .step(6)
        .map(|_| ())
        .expect_err("seq 1 must fail closed after quarantined deferred commit sync error");
    assert!(
        step_err
            .reason
            .contains("injected_metal_exec_fail_peer_preempt")
    );
    inner4.scheduled_turn_closed(1);
    inner4.finalize_paged_turn(true, 0);
    assert!(
        inner4.decoder.check_tree_commit_failed(1).is_ok(),
        "finalize_paged_turn must clear seq 1's quarantine after invalidating its cache"
    );
    assert!(
        inner4.decoder.history.is_empty(),
        "seq 1 must not retain warm decoder history after latched peer-preempt sync failure"
    );
    assert!(
        inner4
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "seq 1 must release its paged request after latched peer-preempt sync failure"
    );

    // 8. Codex R6 regression: if the paged KV adapter's `gpu_sync_faulted`
    //    latch was tripped while a deferred tree commit had pending pool
    //    writes (e.g. by a background SSD writeback or pool resize), turn
    //    close MUST still treat the deferred commit as failed and invalidate
    //    warm cache reuse.
    let mut inner5 = fixture_inner();
    inner5.scheduled_turn_opened(1);
    inner5.activate_paged_seq(1).unwrap();
    let _ = inner5.decoder.step(5).unwrap();
    let _ = arm_synthetic_deferred_tree_commit_for(&mut inner5.decoder, 1);
    inner5.decoder.has_deferred_tree_commit_pool_writes = true;
    inner5
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .mark_gpu_sync_faulted();
    inner5.scheduled_turn_closed(1);
    inner5.finalize_paged_turn(true, 0);
    assert!(
        !inner5.decoder.has_pending_tree_commit(),
        "gpu_sync_faulted deferred commit must be cleared on finalize_paged_turn"
    );
    assert!(
        inner5.decoder.history.is_empty(),
        "gpu_sync_faulted deferred commit must invalidate warm decoder history"
    );
    assert!(
        inner5
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "gpu_sync_faulted deferred commit must release paged request"
    );
}
