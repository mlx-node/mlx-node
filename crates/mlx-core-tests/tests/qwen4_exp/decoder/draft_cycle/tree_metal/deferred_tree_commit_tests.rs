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
        active_scheduled_seqs: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: mlx_core::models::qwen4_exp::prefix_state::States::new(Vec::new()),
        ssd_prefix_cells: Default::default(),
        ssd_kv_no_publish_seqs: Default::default(),
        prefill_runs: Default::default(),
        disk: None,
        telemetry: Arc::new(mlx_core::models::qwen4_exp::prefix_disk::Telemetry::default()),
        draft: None,
        ssd_kv_plan: None,
        ssd_kv_owner: None,
        paged_restore_pending: false,
        preserve_warm_paged_on_abort: false,
        preserve_warm_ssd_on_abort: None,
        turn_explicit_max_new_tokens: None,
        max_lanes: mlx_core::models::qwen4_exp::LANES,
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
    decoder.pending_tree_commit_seqs = vec![seq];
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
        !decoder.has_deferred_tree_commit_writes(),
        "take_state must flush deferred tree commit writes"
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
        !decoder.has_deferred_tree_commit_writes(),
        "step must flush deferred tree commit writes"
    );

    // `cell` drains deferred tree commit before taking snapshot.
    let _ = arm_synthetic_deferred_tree_commit(&mut decoder);
    let _ = decoder.cell(32).unwrap();
    assert!(
        !decoder.has_deferred_tree_commit_writes(),
        "cell must flush deferred tree commit writes"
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
        !inner.decoder.has_deferred_tree_commit_writes(),
        "switching to peer sequence must flush deferred tree commit writes"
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
        !inner.decoder.has_deferred_tree_commit_writes(),
        "solo tree Ok(None) fallback must flush deferred tree commit writes"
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

/// Build a tiny Metal-capable sparse QSA GGUF fixture (`head_dim = 128`,
/// `indexer_n_heads = 4`, `indexer_head_dim = 128`, `ratio = 4`,
/// `indexer_budget = 8 -> topk = 2`, `kh = 16, nh = 48, kd = 128, vd = 128`)
/// that exercises every native Metal tree kernel (GDN, Q/K prep, indexer Q/K
/// prep, Regime 2/3 top-k merge, paged tree attention, and direct commit store).
fn write_metal_tree_rope_delta_gguf(path: &std::path::Path) {
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType, parse_gguf};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    let source_path = mlx_core_tests::fixture("qwen4-exp/bf16/paged/model.gguf");
    let source = parse_gguf(&source_path).unwrap();
    let source_bytes = std::fs::read(&source_path).unwrap();
    let mut metadata: Vec<(String, GgufMetaValue)> = source
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let kh = 16usize;
    let nh = 48usize;
    let kd = 128usize;
    let vd = 128usize;
    let qkv_width = 2 * kh * kd + nh * vd;
    let v_width = nh * vd;
    let head_dim = 128usize;
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let idx_budget = 8usize;
    let overrides = [
        ("ssm.group_count", kh as u32),
        ("ssm.time_step_rank", nh as u32),
        ("ssm.state_size", kd as u32),
        ("ssm.inner_size", v_width as u32),
        ("attention.key_length", head_dim as u32),
        ("attention.indexer.head_count", idx_heads as u32),
        ("attention.indexer.key_length", idx_dim as u32),
        ("attention.indexer.top_k", idx_budget as u32),
        ("expert_feed_forward_length", 32u32),
    ];
    for (key, value) in overrides {
        let full = format!("qwen4exp.{key}");
        let (_, slot) = metadata
            .iter_mut()
            .find(|(name, _)| *name == full)
            .unwrap_or_else(|| panic!("tiny fixture missing {full}"));
        *slot = GgufMetaValue::Uint32(value);
    }
    let meta = |key: &str| {
        metadata
            .iter()
            .find(|(name, _)| name == &format!("qwen4exp.{key}"))
            .and_then(|(_, v)| v.as_u64())
            .unwrap() as usize
    };
    let h = meta("embedding_length");
    let kc = meta("ssm.conv_kernel");
    let attn_nh = meta("attention.head_count");
    let attn_kh = meta("attention.head_count_kv");
    let num_experts = meta("expert_count");

    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self, bound: f32) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * bound
        }
        fn bf16(&mut self, count: usize, bound: f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 2);
            for _ in 0..count {
                out.extend_from_slice(
                    &half::bf16::from_f32(self.next_f32(bound))
                        .to_bits()
                        .to_le_bytes(),
                );
            }
            out
        }
        fn f32_with(&mut self, count: usize, mut f: impl FnMut(&mut Self) -> f32) -> Vec<u8> {
            let mut out = Vec::with_capacity(count * 4);
            for _ in 0..count {
                out.extend_from_slice(&f(self).to_le_bytes());
            }
            out
        }
    }
    let mut rng = Rng(0x7472_6565_5153_4132);

    let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for tensor in &source.tensors {
        if let Some((layer, part)) = weights::routed_expert_tensor(&tensor.name) {
            let mut data = Vec::new();
            for block in 0..num_experts * 32 {
                data.extend(half::f16::from_f32(0.015625).to_bits().to_le_bytes());
                data.extend(half::f16::from_f32(-0.25).to_bits().to_le_bytes());
                for byte in 0..20 {
                    data.push((block * 29 + byte * 17 + layer * 31 + part * 43) as u8);
                }
            }
            tensors.push((
                tensor.name.clone(),
                vec![32, 32, num_experts as u64],
                GgufTensorType::Q5_1,
                data,
            ));
            continue;
        }
        let local = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.').map(|(_, l)| l))
            .unwrap_or(tensor.name.as_str());
        let (shape, ty, data) = match local {
            "ssm_conv1d.weight" => (
                vec![qkv_width, kc],
                GgufTensorType::F32,
                rng.f32_with(qkv_width * kc, |r| r.next_f32(0.25)),
            ),
            "ssm_a" => (
                vec![nh],
                GgufTensorType::F32,
                rng.f32_with(nh, |r| -(0.15 + r.next_f32(0.25).abs())),
            ),
            "ssm_dt.bias" => (
                vec![nh],
                GgufTensorType::F32,
                rng.f32_with(nh, |r| r.next_f32(0.3)),
            ),
            "ssm_norm.weight" => (
                vec![vd],
                GgufTensorType::F32,
                rng.f32_with(vd, |r| 1.0 + r.next_f32(0.1)),
            ),
            "attn_qkv.weight" => (
                vec![qkv_width, h],
                GgufTensorType::BF16,
                rng.bf16(qkv_width * h, 1.0 / (h as f32).sqrt()),
            ),
            "attn_gate.weight" => (
                vec![v_width, h],
                GgufTensorType::BF16,
                rng.bf16(v_width * h, 1.0 / (h as f32).sqrt()),
            ),
            "ssm_alpha.weight" | "ssm_beta.weight" => (
                vec![nh, h],
                GgufTensorType::BF16,
                rng.bf16(nh * h, 1.0 / (h as f32).sqrt()),
            ),
            "ssm_out.weight" => (
                vec![h, v_width],
                GgufTensorType::BF16,
                rng.bf16(h * v_width, 1.0 / (v_width as f32).sqrt()),
            ),
            "attn_q.weight" => (
                vec![attn_nh * 2 * head_dim, h],
                GgufTensorType::BF16,
                rng.bf16(attn_nh * 2 * head_dim * h, 0.25),
            ),
            "attn_k.weight" | "attn_v.weight" => (
                vec![attn_kh * head_dim, h],
                GgufTensorType::BF16,
                rng.bf16(attn_kh * head_dim * h, 0.25),
            ),
            "attn_output.weight" => (
                vec![h, attn_nh * head_dim],
                GgufTensorType::BF16,
                rng.bf16(h * attn_nh * head_dim, 0.0625),
            ),
            "attn_q_norm.weight" | "attn_k_norm.weight" => (
                vec![head_dim],
                GgufTensorType::F32,
                rng.f32_with(head_dim, |r| 1.0 + r.next_f32(0.1)),
            ),
            "indexer.q_proj.weight" => (
                vec![idx_heads * idx_dim, h],
                GgufTensorType::BF16,
                rng.bf16(idx_heads * idx_dim * h, 0.35),
            ),
            "indexer.k_proj.weight" => (
                vec![idx_dim, h],
                GgufTensorType::BF16,
                rng.bf16(idx_dim * h, 0.35),
            ),
            "indexer.q_norm.weight" | "indexer.k_norm.weight" => (
                vec![idx_dim],
                GgufTensorType::F32,
                rng.f32_with(idx_dim, |r| 1.0 + r.next_f32(0.1)),
            ),
            _ => {
                let start = (source.data_offset + tensor.offset) as usize;
                let end = start + tensor.data_size().unwrap() as usize;
                let row_major: Vec<usize> = tensor.dims.iter().rev().map(|&d| d as usize).collect();
                (
                    row_major,
                    tensor.tensor_type,
                    source_bytes[start..end].to_vec(),
                )
            }
        };
        let dims = shape.iter().rev().map(|&d| d as u64).collect();
        tensors.push((tensor.name.clone(), dims, ty, data));
    }
    let meta_refs: Vec<_> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let descs: Vec<_> = tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let bytes = build_minimal_gguf(&meta_refs, &descs);
    std::fs::write(path, bytes).unwrap();
}

fn make_verify_tree(
    tokens: Vec<u32>,
    parent: Vec<i32>,
) -> mlx_core::models::qwen3_5::verify_tree::VerifyTree {
    let n = tokens.len();
    let mut depth = vec![0i32; n];
    let mut mask = vec![1u32; n];
    let mut conv_taps = Vec::with_capacity(n);
    let step_back = |idx: i32| -> i32 {
        if idx >= 0 {
            parent[idx as usize]
        } else {
            idx - 1
        }
    };
    for i in 0..n {
        if i > 0 {
            let p = parent[i] as usize;
            depth[i] = depth[p] + 1;
            mask[i] = mask[p] | (1u32 << i);
        }
        let t3 = i as i32;
        let t2 = step_back(t3);
        let t1 = step_back(t2);
        let t0 = step_back(t1);
        conv_taps.push([t0, t1, t2, t3]);
    }
    mlx_core::models::qwen3_5::verify_tree::VerifyTree {
        tokens,
        parent,
        depth,
        ancestors_mask: mask,
        conv_taps,
        draft_probs: vec![1.0; n],
        estimates: vec![1.0; n],
        caps: vec![1.0; n],
        on_chain: vec![false; n],
    }
}

fn f32_vec(a: &MxArray) -> Vec<f32> {
    a.eval();
    a.to_float32().unwrap().to_vec()
}

fn argmax_u32(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn make_inner_from_gguf(
    gguf_path: &std::path::Path,
    kv_format: mlx_core::transformer::KvFormat,
    clear_ple_for_solo_tree: bool,
) -> Inner {
    let store = weights::Store::open_fixture(gguf_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    cfg.kv_format = kv_format;
    if clear_ple_for_solo_tree {
        cfg.ple_layer_ids.clear();
    }
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &cfg).unwrap();
    let mut decoder = Decoder::new(cfg.clone(), store).unwrap();
    if clear_ple_for_solo_tree {
        decoder.weights.plan_fixture_store().unwrap();
        decoder.register_cache_limit();
        decoder.weights.select_residency(0).unwrap();
        decoder.weights.prepare_hot().unwrap();
        decoder.weights.start_direct_fill().unwrap();
        let probe = MxArray::from_uint32(&[0], &[1]).unwrap();
        for layer in 0..decoder.config.num_hidden_layers {
            decoder
                .weights
                .device_expert_slots(layer, &probe)
                .unwrap()
                .expect("direct layer slots must be filled");
        }
        decoder.weights.start_direct_fill().unwrap();
        decoder.weights.publish_live();
        decoder.residency_changed();
    }
    decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
    Inner {
        decoder,
        tokenizer: test_tokenizer(),
        defaults: Default::default(),
        saved_history: SavedHistory::default(),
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
        memory_plan: mlx_core::engine::memory_plan::MemoryPlan::with_dynamic(memory::WORKING_BYTES),
        max_context: None,
        open_turns: Default::default(),
        active_scheduled_seqs: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(Vec::new()),
        ssd_prefix_cells: Default::default(),
        ssd_kv_no_publish_seqs: Default::default(),
        prefill_runs: Default::default(),
        disk: None,
        telemetry: Arc::new(prefix_disk::Telemetry::default()),
        draft: None,
        ssd_kv_plan: None,
        ssd_kv_owner: None,
        paged_restore_pending: false,
        preserve_warm_paged_on_abort: false,
        preserve_warm_ssd_on_abort: None,
        turn_explicit_max_new_tokens: None,
        max_lanes: mlx_core::models::qwen4_exp::LANES,
    }
}

/// Prefill `tokens` at unshifted positions `0..tokens.len()`, then arm a
/// post-image `rope_delta` with `positions.is_empty()`. Because cached prefill
/// KV/index keys stay at `0..base` while post-prefill decode tokens shift by
/// `rope_delta`, relative RoPE angles genuinely change (defeating RoPE
/// translation invariance so any missed `+ rope_delta` fails immediately).
fn prefill_then_arm_post_image_rope_delta(
    inner: &mut Inner,
    seq: SeqId,
    tokens: &[u32],
    rope_delta: i64,
) -> MxArray {
    inner.scheduled_turn_opened(seq);
    inner.activate_paged_seq(seq).unwrap();
    inner.decoder.positions.clear();
    inner.decoder.rope_delta = 0;
    let out = inner.decoder.prefill_chunk(tokens, None, true).unwrap();
    inner.decoder.positions.clear();
    inner.decoder.rope_delta = rope_delta;
    assert!(inner.decoder.positions.is_empty());
    assert_eq!(inner.decoder.rope_delta, rope_delta);
    out
}

/// Verifies Metal solo verify tree (`verify_tree_metal`, `commit_tree_metal`,
/// and `try_verify_scheduled_solo_tree_metal`) on post-image turns where
/// `positions.is_empty() && rope_delta != 0`:
/// 1. Matches sequential AR `step()` AND `verify_lanes` across Regime 1 (dense),
///    Regime 2 (sparse, no new blocks), and Regime 3 (sparse + straddling &
///    sibling-branch newly completed blocks) for both negative (`-48`, `-5`)
///    and positive (`+17`) `rope_delta` across BF16 and INT8 KV pools.
/// 2. Commits both non-contiguous and contiguous branches cleanly and matches
///    subsequent AR steps (including block-indexer key RoPE shift).
/// 3. Preserves the safety guard when `!positions.is_empty()`.
/// 4. Admits `try_verify_scheduled_solo_tree_metal` on both active and parked
///    sequences with `positions.is_empty() && rope_delta != 0`, and still
///    declines when `!positions.is_empty()`.
#[test]
fn verify_tree_metal_post_image_rope_delta_matches_ar_across_regimes() {
    use mlx_core::models::qwen3_5::dflash2::{
        DFLASH2_DRAFT_PROPOSALS, tiny_dflash2_model_with_block,
    };
    use mlx_core::transformer::KvFormat;
    use rand::SeedableRng;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-tree-rope-delta-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-rope-delta.gguf");
    write_metal_tree_rope_delta_gguf(&gguf_path);

    let prompt_for = |len: usize, seed: usize, vocab: usize| -> Vec<u32> {
        (0..len)
            .map(|i| ((i * 7 + seed * 13 + 3) % vocab) as u32)
            .collect()
    };

    // Deep 14-node branching tree (depths 0..7) so sibling branches complete
    // distinct Regime 3 blocks (exercising non-contiguous `block_start_pos_i32`).
    let deep_parent = vec![-1, 0, 1, 2, 3, 4, 5, 6, 2, 8, 1, 10, 11, 12];
    let deep_leaves = [7usize, 9, 13];
    // Shallow 6-node branching tree (depths 0..2) for Regime 1 (dense) and
    // Regime 2 (sparse without new blocks).
    let shallow_parent = vec![-1, 0, 1, 0, 3, 1];
    let shallow_leaves = [2usize, 4, 5];

    let mut saw_verify_delta_divergence = false;
    let mut saw_commit_delta_divergence = false;

    let cases: &[(usize, i64, KvFormat, bool, bool)] = &[
        // (base, rope_delta, kv_format, deep_tree, contiguous_commit)
        // Regime 1 (dense, negative RoPE positions [-44..-42])
        (4, -48, KvFormat::Bf16, false, true),
        // Regime 1 (dense, positive delta)
        (4, 17, KvFormat::Bf16, false, false),
        // Regime 2 (sparse no new blocks, negative RoPE positions [-36..-34])
        (12, -48, KvFormat::Bf16, false, false),
        // Regime 3 (boundary straddling, negative RoPE positions [-38..-31], BF16 + INT8)
        (10, -48, KvFormat::Bf16, true, false),
        (10, -48, KvFormat::Int8, true, false),
        // Regime 3 (negative delta with positive shifted positions [5..12])
        (10, -5, KvFormat::Bf16, true, true),
        // Regime 3 (deep sparse `pre_index_blocks > topk`, positive delta, BF16 + INT8)
        (14, 17, KvFormat::Bf16, true, false),
        (14, 17, KvFormat::Int8, true, true),
    ];

    for (case_idx, &(base, rope_delta, kv_format, is_deep, contiguous_commit)) in
        cases.iter().enumerate()
    {
        let mut tested = make_inner_from_gguf(&gguf_path, kv_format, false);
        let cfg = tested.decoder.config.clone();
        assert!(cfg.rope_dims() > 0, "fixture must have active RoPE dims");
        assert_eq!(cfg.indexer_compress_ratio, 4);
        assert_eq!(cfg.indexer_budget, 8);
        let vocab = cfg.vocab_size;

        let p = prompt_for(base, case_idx + 1, vocab);
        let _ = prefill_then_arm_post_image_rope_delta(&mut tested, 1, &p, rope_delta);

        let parent = if is_deep {
            deep_parent.clone()
        } else {
            shallow_parent.clone()
        };
        let leaves: &[usize] = if is_deep {
            &deep_leaves
        } else {
            &shallow_leaves
        };
        let tree_tokens: Vec<u32> = (0..parent.len())
            .map(|j| ((base * 5 + j * 11 + case_idx * 3 + 4) % vocab) as u32)
            .collect();
        let tree = make_verify_tree(tree_tokens, parent);
        let views = tree.to_device_views().unwrap();

        let (got_logits, ticket) = tested
            .decoder
            .verify_tree_metal(1, &tree, &views, false, false)
            .unwrap_or_else(|e| {
                panic!(
                    "verify_tree_metal must succeed for positions.is_empty() && rope_delta={rope_delta} base={base}: {e}"
                )
            });
        let got_f32 = f32_vec(&got_logits);
        assert_eq!(got_f32.len(), tree.len() * vocab);

        // Compute exact sequential AR logits along every leaf path with the same rope_delta.
        let mut ar_by_node: Vec<Option<Vec<f32>>> = vec![None; tree.len()];
        for &leaf in leaves {
            let mut path = Vec::new();
            let mut cur = leaf as i32;
            while cur >= 0 {
                path.push(cur as usize);
                cur = tree.parent[cur as usize];
            }
            path.reverse();
            let mut ar = make_inner_from_gguf(&gguf_path, kv_format, false);
            let _ = prefill_then_arm_post_image_rope_delta(&mut ar, 1, &p, rope_delta);
            for &node in &path {
                let step_out = f32_vec(&ar.decoder.step(tree.tokens[node]).unwrap());
                if let Some(prev) = &ar_by_node[node] {
                    assert_eq!(prev, &step_out);
                } else {
                    ar_by_node[node] = Some(step_out);
                }
            }
        }

        // Also cross-check linear `verify_lanes` on the main branch for the first Regime 3 case.
        if case_idx == 3 {
            let main_branch: Vec<u32> = (0..=5).map(|n| tree.tokens[n]).collect();
            let mut lanes_inner = make_inner_from_gguf(&gguf_path, kv_format, false);
            let _ = prefill_then_arm_post_image_rope_delta(&mut lanes_inner, 1, &p, rope_delta);
            let lane_state = lanes_inner.decoder.take_state();
            let mut verify_lanes = [mlx_core::models::qwen4_exp::decoder::VerifyLane {
                seq: 1,
                tokens: main_branch.clone(),
                state: lane_state,
                ticket: None,
            }];
            let lane_logits = lanes_inner
                .decoder
                .verify_lanes(&mut verify_lanes, false)
                .unwrap();
            let lane_f32 = f32_vec(&lane_logits);
            for node in 0..main_branch.len() {
                let got_row = &got_f32[node * vocab..(node + 1) * vocab];
                let lane_row = &lane_f32[node * vocab..(node + 1) * vocab];
                let max_diff = got_row
                    .iter()
                    .zip(lane_row.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 5e-2,
                    "verify_lanes parity base={base} rope_delta={rope_delta} node={node} max_diff={max_diff}"
                );
            }
        }

        for node in 0..tree.len() {
            let got_row = &got_f32[node * vocab..(node + 1) * vocab];
            let want_row = ar_by_node[node].as_ref().unwrap();
            let max_diff = got_row
                .iter()
                .zip(want_row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "verify_tree_metal parity base={base} rope_delta={rope_delta} kv={kv_format:?} node={node} depth={} max_diff={max_diff}",
                tree.depth[node]
            );
            let got_top = argmax_u32(got_row);
            let want_top = argmax_u32(want_row);
            if got_top != want_top {
                let gap = (want_row[want_top as usize] - want_row[got_top as usize]).abs();
                assert!(
                    gap <= 2.0 * max_diff + 1e-5 && max_diff < 1e-2,
                    "verify_tree_metal argmax mismatch base={base} rope_delta={rope_delta} kv={kv_format:?} node={node}: got={got_top} want={want_top} gap={gap} max_diff={max_diff}"
                );
            }
        }

        // Commit accepted branch and verify 2 follow-up AR steps match sequential AR reference.
        let keep_nodes: Vec<usize> = if is_deep {
            if contiguous_commit {
                vec![0, 1, 2, 3, 4, 5]
            } else {
                vec![0, 1, 10, 11, 12, 13]
            }
        } else if contiguous_commit {
            vec![0, 1, 2]
        } else {
            vec![0, 3, 4]
        };
        let _ = tested
            .decoder
            .commit_tree_metal(1, ticket, &keep_nodes, contiguous_commit)
            .unwrap();
        assert_eq!(tested.decoder.history.len(), base + keep_nodes.len());
        assert_eq!(tested.decoder.rope_delta, rope_delta);

        let mut ar_ref = make_inner_from_gguf(&gguf_path, kv_format, false);
        let _ = prefill_then_arm_post_image_rope_delta(&mut ar_ref, 1, &p, rope_delta);
        for &node in &keep_nodes {
            let _ = ar_ref.decoder.step(tree.tokens[node]).unwrap();
        }
        let mut post_commit_got = Vec::new();
        for step_k in 0..2usize {
            let tok = ((base + step_k * 7 + 5) % vocab) as u32;
            let g_next = f32_vec(&tested.decoder.step(tok).unwrap());
            let w_next = f32_vec(&ar_ref.decoder.step(tok).unwrap());
            let max_diff = g_next
                .iter()
                .zip(w_next.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "post-commit AR step={step_k} base={base} rope_delta={rope_delta} kv={kv_format:?} max_diff={max_diff}"
            );
            let got_top = argmax_u32(&g_next);
            let want_top = argmax_u32(&w_next);
            if got_top != want_top {
                let gap = (w_next[want_top as usize] - w_next[got_top as usize]).abs();
                assert!(
                    gap <= 2.0 * max_diff + 1e-5 && max_diff < 1e-2,
                    "post-commit AR step={step_k} argmax mismatch base={base} rope_delta={rope_delta} kv={kv_format:?}: got={got_top} want={want_top} gap={gap} max_diff={max_diff}"
                );
            }
            post_commit_got.push((tok, g_next));
        }

        // Mutation guard on BF16 Regime 3 `rope_delta = -48`: verify logits with
        // `rope_delta = -48` genuinely differ from `rope_delta = 0` in BOTH
        // tree verification AND post-commit continuation.
        if base == 10 && rope_delta == -48 && kv_format == KvFormat::Bf16 {
            let mut zero_delta = make_inner_from_gguf(&gguf_path, kv_format, false);
            let _ = prefill_then_arm_post_image_rope_delta(&mut zero_delta, 1, &p, 0);
            let (z_logits, z_ticket) = zero_delta
                .decoder
                .verify_tree_metal(1, &tree, &views, false, false)
                .unwrap();
            let z_f32 = f32_vec(&z_logits);
            let verify_diff = got_f32
                .iter()
                .zip(z_f32.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if verify_diff > 1e-2 {
                saw_verify_delta_divergence = true;
            }
            let _ = zero_delta
                .decoder
                .commit_tree_metal(1, z_ticket, &keep_nodes, contiguous_commit)
                .unwrap();
            for (tok, shifted_next) in &post_commit_got {
                let z_next = f32_vec(&zero_delta.decoder.step(*tok).unwrap());
                let c_diff = shifted_next
                    .iter()
                    .zip(z_next.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                if c_diff > 1e-2 {
                    saw_commit_delta_divergence = true;
                }
            }
        }
    }

    assert!(
        saw_verify_delta_divergence,
        "rope_delta=-48 must genuinely change verify_tree_metal logits vs rope_delta=0"
    );
    assert!(
        saw_commit_delta_divergence,
        "rope_delta=-48 must genuinely change post-commit logits vs rope_delta=0"
    );

    // Safety guard: when `!positions.is_empty()`, `verify_tree_metal` MUST still decline cleanly.
    {
        let mut guarded = make_inner_from_gguf(&gguf_path, KvFormat::Bf16, false);
        let vocab = guarded.decoder.config.vocab_size;
        let p = prompt_for(8, 99, vocab);
        let _ = prefill_then_arm_post_image_rope_delta(&mut guarded, 1, &p, -48);
        let tree = make_verify_tree(vec![1, 2, 3, 4], vec![-1, 0, 1, 2]);
        let views = tree.to_device_views().unwrap();

        guarded.decoder.positions = (0..12).map(|i| [i as i64, 0, 0]).collect();
        let err = guarded
            .decoder
            .verify_tree_metal(1, &tree, &views, false, false)
            .map(|_| ())
            .expect_err("verify_tree_metal must still decline when !positions.is_empty() with rope_delta != 0");
        assert!(err.reason.contains("MRoPE"));

        guarded.decoder.rope_delta = 0;
        let err0 = guarded
            .decoder
            .verify_tree_metal(1, &tree, &views, false, false)
            .map(|_| ())
            .expect_err("verify_tree_metal must still decline when !positions.is_empty() with rope_delta == 0");
        assert!(err0.reason.contains("MRoPE"));
    }

    // Scheduled solo tree admission (`try_verify_scheduled_solo_tree_metal` +
    // `commit_scheduled_solo_verify_tree`): admits BOTH active and parked
    // sequences with `positions.is_empty() && rope_delta != 0`, and still
    // declines when `!positions.is_empty()`.
    {
        let mut inner = make_inner_from_gguf(&gguf_path, KvFormat::Bf16, true);
        let cfg = inner.decoder.config.clone();
        assert!(
            inner.decoder.metal_tree_capable(),
            "test fixture must satisfy metal_tree_capable()"
        );
        let draft_target = mlx_core::models::qwen3_5::config::Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: cfg.vocab_size as i32,
            hidden_size: cfg.hidden_size as i32,
            num_layers: cfg.num_hidden_layers as i32,
            num_heads: cfg.num_attention_heads as i32,
            num_kv_heads: cfg.num_key_value_heads as i32,
            intermediate_size: 64,
            rms_norm_eps: cfg.rms_norm_eps,
            head_dim: 8,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: cfg.max_position_embeddings as i32,
            pad_token_id: 0,
            eos_token_id: 2,
            bos_token_id: 1,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: cfg.full_attention_interval as i32,
            partial_rotary_factor: 0.25,
            rope_theta: cfg.rope_theta(),
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        unsafe { mlx_sys::mlx_seed(0xD2B0_F1A5) };
        let draft = tiny_dflash2_model_with_block(&draft_target, DFLASH2_DRAFT_PROPOSALS).unwrap();
        let full_depth = (DRAFT_VERIFY_ROWS - 1).min(draft.config.block_size.max(1));
        inner.set_draft(Some(Arc::new(draft))).unwrap();

        let mut params =
            mlx_core::engine::params::extract_chat_params(&mlx_core::engine::types::ChatConfig {
                temperature: Some(0.0),
                enable_mtp: Some(true),
                mtp_depth: Some(full_depth as i32),
                mtp_adaptive_depth: Some(false),
                ..Default::default()
            });
        params.mtp_depth = full_depth;

        let p1 = prompt_for(10, 41, cfg.vocab_size);
        let p2 = prompt_for(10, 53, cfg.vocab_size);
        inner.scheduled_turn_opened(1);
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        let logits1 = prefill_then_arm_post_image_rope_delta(&mut inner, 1, &p1, -48);
        let anchor1 = argmax_u32(&f32_vec(&logits1));

        // 1. Active seq with `!positions.is_empty()` MUST still decline (`Ok(None)`).
        inner.decoder.positions = (0..12).map(|i| [i as i64, 0, 0]).collect();
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x1111);
        let declined_active = inner
            .try_verify_scheduled_solo_tree_metal(ScheduledSoloTreeVerifyRequest {
                seq_id: 1,
                anchor: anchor1,
                first_position: p1.len() as u32,
                token_history: &p1,
                max_nodes: 8,
                max_depth: 7,
                suppressed_open_token: None,
                stop_tokens: &[],
                params: &params,
                rng: &mut rng,
            })
            .unwrap();
        assert!(
            declined_active.is_none(),
            "active seq with non-empty 3D positions must decline solo verify tree"
        );

        // 2. Parked seq with `!positions.is_empty()` MUST still decline (`Ok(None)`).
        inner.scheduled_turn_opened(2);
        assert!(inner.begin_scheduled_speculation(2, 0).unwrap());
        let logits2 = prefill_then_arm_post_image_rope_delta(&mut inner, 2, &p2, -48);
        let anchor2 = argmax_u32(&f32_vec(&logits2));
        assert_eq!(inner.active_seq, Some(2));
        let declined_parked = inner
            .try_verify_scheduled_solo_tree_metal(ScheduledSoloTreeVerifyRequest {
                seq_id: 1,
                anchor: anchor1,
                first_position: p1.len() as u32,
                token_history: &p1,
                max_nodes: 8,
                max_depth: 7,
                suppressed_open_token: None,
                stop_tokens: &[],
                params: &params,
                rng: &mut rng,
            })
            .unwrap();
        assert!(
            declined_parked.is_none(),
            "parked seq with non-empty 3D positions must decline solo verify tree"
        );

        // 3. Active seq 2 with `positions.is_empty() && rope_delta == -48` MUST admit and commit!
        let res2 = inner
            .try_verify_scheduled_solo_tree_metal(ScheduledSoloTreeVerifyRequest {
                seq_id: 2,
                anchor: anchor2,
                first_position: p2.len() as u32,
                token_history: &p2,
                max_nodes: 8,
                max_depth: 7,
                suppressed_open_token: None,
                stop_tokens: &[],
                params: &params,
                rng: &mut rng,
            })
            .unwrap()
            .expect("active seq with positions.is_empty() && rope_delta=-48 must admit solo verify tree");
        assert!(res2.tree.tree_nodes >= 2);
        inner
            .commit_scheduled_solo_verify_tree(
                2,
                &res2.tree.accepted_nodes,
                res2.tree.is_contiguous_prefix,
                &res2.tree.emitted_tokens,
            )
            .unwrap();
        assert_eq!(
            inner.decoder.history.len(),
            p2.len() + res2.tree.accepted_nodes.len()
        );
        assert_eq!(inner.decoder.rope_delta, -48);

        // 4. Clear seq 1's `positions` (leaving `rope_delta == -48`), then re-park
        //    seq 1 by re-activating seq 2: parked seq 1 MUST now admit and commit cleanly!
        inner.activate_paged_seq(1).unwrap();
        inner.decoder.positions.clear();
        assert_eq!(inner.decoder.rope_delta, -48);
        inner.activate_paged_seq(2).unwrap();
        assert_eq!(inner.active_seq, Some(2));
        let res1 = inner
            .try_verify_scheduled_solo_tree_metal(ScheduledSoloTreeVerifyRequest {
                seq_id: 1,
                anchor: anchor1,
                first_position: p1.len() as u32,
                token_history: &p1,
                max_nodes: 8,
                max_depth: 7,
                suppressed_open_token: None,
                stop_tokens: &[],
                params: &params,
                rng: &mut rng,
            })
            .unwrap()
            .expect("parked seq with positions.is_empty() && rope_delta=-48 must admit solo verify tree");
        assert!(res1.tree.tree_nodes >= 2);
        inner
            .commit_scheduled_solo_verify_tree(
                1,
                &res1.tree.accepted_nodes,
                res1.tree.is_contiguous_prefix,
                &res1.tree.emitted_tokens,
            )
            .unwrap();
        assert_eq!(
            inner.decoder.history.len(),
            p1.len() + res1.tree.accepted_nodes.len()
        );
        assert_eq!(inner.decoder.rope_delta, -48);

        // Verify post-commit continuation of seq 1 matches a fresh sequential AR reference.
        let committed_tokens: Vec<u32> = inner.decoder.history[p1.len()..].to_vec();
        let next_tok = 9u32;
        let got_next = f32_vec(&inner.decoder.step(next_tok).unwrap());

        let mut ar_ref = make_inner_from_gguf(&gguf_path, KvFormat::Bf16, true);
        let _ = prefill_then_arm_post_image_rope_delta(&mut ar_ref, 1, &p1, -48);
        for &tok in &committed_tokens {
            let _ = ar_ref.decoder.step(tok).unwrap();
        }
        let want_next = f32_vec(&ar_ref.decoder.step(next_tok).unwrap());
        let max_diff = got_next
            .iter()
            .zip(want_next.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "solo scheduled tree post-commit AR parity max_diff={max_diff}"
        );
        assert_eq!(argmax_u32(&got_next), argmax_u32(&want_next));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn verify_tree_metal_rejects_interior_history_frontier_mismatch() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let mut decoder = fixture_decoder();
    let seq: SeqId = 1;
    let vocab = decoder.config.vocab_size;
    let history_len = 80usize;
    assert!(
        history_len > 64 && history_len + 4 <= decoder.context_window,
        "test requires n > 64 and headroom for a 4-node verify tree"
    );

    let prompt: Vec<u32> = (0..history_len)
        .map(|i| ((i * 7 + 3) % vocab) as u32)
        .collect();
    decoder.paged.as_mut().unwrap().begin_request(seq).unwrap();
    let _ = decoder.prefill_chunk(&prompt, None, true).unwrap();
    assert_eq!(decoder.history, prompt);

    let tree = make_verify_tree(vec![1, 2, 3, 4], vec![-1, 0, 1, 2]);
    let views = tree.to_device_views().unwrap();

    // Mutate interior positions strictly outside `{0, n / 2, n - 16..n}` while
    // keeping length equal and every previously sampled position identical.
    for idx in [5usize, 50usize] {
        assert!(idx != 0 && idx != history_len / 2 && idx < history_len - 16);
        let original = decoder.history[idx];
        let mutated = (original + 1) % vocab as u32;
        assert_ne!(mutated, original);
        decoder.history[idx] = mutated;

        {
            let adapter = decoder.paged.as_mut().unwrap();
            adapter.activate_request(seq).unwrap();
            let req = adapter.request_tokens();
            assert_eq!(req.len(), history_len);
            assert_eq!(decoder.history.len(), history_len);
            assert_eq!(req[0], decoder.history[0]);
            assert_eq!(req[history_len / 2], decoder.history[history_len / 2]);
            assert_eq!(
                &req[history_len - 16..],
                &decoder.history[history_len - 16..]
            );
            assert_ne!(req[idx], decoder.history[idx]);
        }

        let err = decoder
            .verify_tree_metal(seq, &tree, &views, false, false)
            .map(|_| ())
            .expect_err("verify_tree_metal must return Err on interior history mismatch");
        assert!(
            err.reason.contains("frontier mismatch"),
            "expected frontier mismatch error for idx={idx}, got: {}",
            err.reason
        );

        {
            let adapter = decoder.paged.as_mut().unwrap();
            adapter.activate_request(seq).unwrap();
            assert_eq!(
                adapter.request_tokens().len(),
                history_len,
                "verify_tree_metal must not record tree tokens on frontier mismatch (idx={idx})"
            );
            assert_eq!(
                adapter.request_tokens(),
                prompt.as_slice(),
                "paged request tokens must stay intact on frontier mismatch (idx={idx})"
            );
            assert!(
                adapter.block_table_for(seq).is_some(),
                "paged block table must remain intact on frontier mismatch (idx={idx})"
            );
        }

        decoder.history[idx] = original;
    }

    // Restored decoder and paged cache must remain completely usable.
    assert_eq!(decoder.history, prompt);
    let _ = decoder.step(1).unwrap();
    let adapter = decoder.paged.as_mut().unwrap();
    adapter.activate_request(seq).unwrap();
    assert_eq!(adapter.request_tokens().len(), history_len + 1);
    assert_eq!(decoder.history.len(), history_len + 1);
}

#[test]
fn deferred_tree_commit_direct_index_write_survives_pool_growth() {
    use mlx_core::transformer::KvFormat;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-tree-direct-index-grow-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-direct-index-grow.gguf");
    write_metal_tree_rope_delta_gguf(&gguf_path);

    let cases: &[(KvFormat, Vec<usize>, bool)] = &[
        // Contiguous commit (`compact_kv_path_for` is a no-op): ONLY the direct
        // `block_indexer_k_pool_store` index write dirties the adapter.
        (KvFormat::Int8, vec![0, 1, 2, 3, 4], true),
        // Non-contiguous commit: BOTH KV compaction and direct index write dirty
        // the adapter and must both survive pre-flush pool growth.
        (KvFormat::Bf16, vec![0, 3, 4, 5], false),
    ];

    let parent = vec![-1, 0, 1, 0, 3, 4];
    for (case_idx, (kv_format, keep_nodes, contiguous)) in cases.iter().enumerate() {
        let mut tested = make_inner_from_gguf(&gguf_path, *kv_format, true);
        let mut reference = make_inner_from_gguf(&gguf_path, *kv_format, true);
        let cfg = tested.decoder.config.clone();
        let ratio = cfg.indexer_compress_ratio;
        assert_eq!(ratio, 4);
        assert_eq!(cfg.indexer_budget, 8);
        let full_layers = (0..cfg.num_hidden_layers)
            .filter(|&l| !cfg.linear(l))
            .count() as u32;
        assert!(
            full_layers > 0,
            "fixture must have full-attention QSA layers"
        );

        // Replace `tested`'s pool with a 1-block initial pool (max 4 blocks) so
        // lookahead reservation forces `try_grow_pool`, while `reference` starts
        // at 4 blocks and never grows.
        tested.decoder.paged = Some(paged::create_with_blocks(&cfg, 1, 4).unwrap());
        reference.decoder.paged = Some(paged::create_with_blocks(&cfg, 4, 4).unwrap());

        let seq: SeqId = 1;
        let vocab = cfg.vocab_size;
        // Prefill to `3 * ratio - 1 = 11`: already sparse (`> indexer_budget`),
        // 1 token short of index block #2, and fits cleanly inside block 0 (32 slots).
        let base = 3 * ratio - 1;
        let prompt: Vec<u32> = (0..base)
            .map(|i| ((i * 7 + case_idx * 13 + 3) % vocab) as u32)
            .collect();
        let tree_tokens: Vec<u32> = (0..parent.len())
            .map(|j| ((base * 5 + j * 11 + case_idx * 3 + 4) % vocab) as u32)
            .collect();
        let tree = make_verify_tree(tree_tokens, parent.clone());
        let views = tree.to_device_views().unwrap();

        let expected_new_blocks = ((base % ratio) + keep_nodes.len()) / ratio;
        assert!(expected_new_blocks >= 1);
        let new_block_count = (base / ratio + expected_new_blocks) as u32;
        assert!(
            new_block_count as usize > cfg.indexer_budget / ratio,
            "committed index blocks ({new_block_count}) must exceed topk so AR steps read them"
        );

        for inner in [&mut tested, &mut reference] {
            inner.scheduled_turn_opened(seq);
            inner.activate_paged_seq(seq).unwrap();
            let _ = inner.decoder.prefill_chunk(&prompt, None, true).unwrap();
        }

        let (_, tested_ticket) = tested
            .decoder
            .verify_tree_metal(seq, &tree, &views, false, false)
            .unwrap();
        let (_, ref_ticket) = reference
            .decoder
            .verify_tree_metal(seq, &tree, &views, false, false)
            .unwrap();

        // Confirm verify left no dirty pool writes before commit.
        {
            let adapter = tested.decoder.paged.as_ref().unwrap();
            for layer in 0..full_layers {
                assert!(
                    adapter.pending_pool_write_arrays(layer).is_empty(),
                    "verify_tree_metal must leave no dirty pool writes before commit (layer={layer})"
                );
            }
        }

        let (initial_blocks, gen_before) = {
            let pool = tested.decoder.paged.as_ref().unwrap().layer_kv_pool();
            (pool.num_blocks(), pool.generation())
        };
        assert_eq!(initial_blocks, 1);

        let (ref_initial_blocks, ref_gen_before) = {
            let pool = reference.decoder.paged.as_ref().unwrap().layer_kv_pool();
            (pool.num_blocks(), pool.generation())
        };
        assert_eq!(ref_initial_blocks, 4);

        // Defer tree commit flush (`defer_flush = true`) crossing the index-block
        // boundary via the direct `block_indexer_k_pool_store` path.
        let _ = tested
            .decoder
            .commit_tree_metal_with_flush(seq, tested_ticket, keep_nodes, *contiguous, true)
            .unwrap();
        let _ = reference
            .decoder
            .commit_tree_metal_with_flush(seq, ref_ticket, keep_nodes, *contiguous, true)
            .unwrap();

        assert!(
            tested.decoder.has_pending_tree_commit(),
            "tested decoder must hold a deferred tree commit (case={case_idx})"
        );
        assert!(
            reference.decoder.has_pending_tree_commit(),
            "reference decoder must hold a deferred tree commit (case={case_idx})"
        );
        {
            let adapter = tested.decoder.paged.as_ref().unwrap();
            let pool = adapter.layer_kv_pool();
            assert_eq!(pool.num_blocks(), initial_blocks);
            assert_eq!(pool.generation(), gen_before);
            for layer in 0..full_layers {
                let pending = adapter.pending_pool_write_arrays(layer);
                assert!(
                    !pending.is_empty(),
                    "direct index write must register dirty pending pool write on adapter (case={case_idx}, layer={layer})"
                );
                let index_arr = pending
                    .last()
                    .expect("pending_pool_write_arrays includes state.index last");
                assert!(
                    !index_arr.is_available(),
                    "deferred direct index write must still be lazy before pool growth (case={case_idx}, layer={layer})"
                );
            }
        }

        // BEFORE calling `flush_pending_tree_commit`, force KV pool growth via a
        // lookahead reservation that exceeds the 1-block (32-token) initial pool.
        let extra_lookahead = 24u32;
        assert!(base + keep_nodes.len() + extra_lookahead as usize > 32);
        {
            let adapter = tested.decoder.paged.as_mut().unwrap();
            let added = adapter.reserve_rows(extra_lookahead).unwrap();
            assert!(
                added >= 1,
                "lookahead reservation must allocate a new block"
            );
            let pool = adapter.layer_kv_pool();
            assert!(
                pool.num_blocks() > initial_blocks,
                "pool.num_blocks() must strictly increase on growth ({} -> {})",
                initial_blocks,
                pool.num_blocks()
            );
            assert!(
                pool.generation() > gen_before,
                "pool.generation() must strictly increment on growth ({} -> {})",
                gen_before,
                pool.generation()
            );
            for layer in 0..full_layers {
                assert!(
                    adapter.pending_pool_write_arrays(layer).is_empty(),
                    "try_grow_pool must drain dirty index writes before copying (layer={layer})"
                );
            }
        }
        // Reserve the same lookahead on reference without growing its 4-block pool.
        {
            let adapter = reference.decoder.paged.as_mut().unwrap();
            let added = adapter.reserve_rows(extra_lookahead).unwrap();
            assert!(added >= 1);
            let pool = adapter.layer_kv_pool();
            assert_eq!(pool.num_blocks(), ref_initial_blocks);
            assert_eq!(pool.generation(), ref_gen_before);
        }

        // Now flush deferred tree commits on both decoders.
        tested
            .decoder
            .flush_pending_tree_commit("test::post_growth_flush")
            .unwrap();
        reference
            .decoder
            .flush_pending_tree_commit("test::ref_flush")
            .unwrap();
        assert!(!tested.decoder.has_deferred_tree_commit_writes());
        assert!(!reference.decoder.has_deferred_tree_commit_writes());

        // 1. Assert exact bit-for-bit parity of committed `index_rows` across all
        //    full-attention layers (and non-zero mutation guard on newly committed blocks).
        let prev_blocks = base / ratio;
        let idx_dim = cfg.indexer_head_dim;
        for layer in 0..full_layers {
            let got_rows = tested
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .index_rows(layer, new_block_count)
                .unwrap();
            let want_rows = reference
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .index_rows(layer, new_block_count)
                .unwrap();
            let got_f32 = f32_vec(&got_rows);
            let want_f32 = f32_vec(&want_rows);
            let got_bits: Vec<u32> = got_f32.iter().map(|v| v.to_bits()).collect();
            let want_bits: Vec<u32> = want_f32.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_bits, want_bits,
                "committed index_rows must match bit-for-bit after pool growth (case={case_idx}, kv={kv_format:?}, layer={layer})"
            );
            let new_slice = &got_f32[prev_blocks * idx_dim..new_block_count as usize * idx_dim];
            let max_abs = new_slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            assert!(
                max_abs > 1e-3,
                "newly committed index blocks must be non-zero (case={case_idx}, layer={layer}, max_abs={max_abs})"
            );
        }

        // 2. Run 2 post-commit AR steps and assert exact bit-for-bit logit parity.
        for step_k in 0..2usize {
            let tok = ((base + step_k * 7 + case_idx * 5 + 9) % vocab) as u32;
            let got_logits = f32_vec(&tested.decoder.step(tok).unwrap());
            let want_logits = f32_vec(&reference.decoder.step(tok).unwrap());
            let got_bits: Vec<u32> = got_logits.iter().map(|v| v.to_bits()).collect();
            let want_bits: Vec<u32> = want_logits.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_bits, want_bits,
                "post-growth AR step {step_k} logits must match bit-for-bit (case={case_idx}, kv={kv_format:?})"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Verifies `MetalTreeVerifyTicket` lazily slices ONLY the accepted `last_node`
/// from `hidden_x` during `commit_tree_metal` (both contiguous and branched
/// paths), matching sequential AR `last_chunk_hidden` and firing only the
/// scheduled direct-Metal `verify_tree_layer` overlap submits.
#[test]
fn verify_tree_metal_commit_lazy_hidden_x_matches_ar_contiguous_and_branched() {
    use mlx_core::transformer::KvFormat;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-tree-lazy-hidden-x-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-lazy-hidden-x.gguf");
    write_metal_tree_rope_delta_gguf(&gguf_path);

    let parent = vec![-1, 0, 1, 0, 3, 4];
    let cases: &[(&str, Vec<usize>, bool)] = &[
        ("contiguous", vec![0, 1, 2], true),
        ("branched", vec![0, 3, 4, 5], false),
    ];

    for (label, keep_nodes, contiguous) in cases {
        let mut tested = make_inner_from_gguf(&gguf_path, KvFormat::Bf16, true);
        let mut ar_ref = make_inner_from_gguf(&gguf_path, KvFormat::Bf16, true);
        let cfg = tested.decoder.config.clone();
        let vocab = cfg.vocab_size;
        let seq: SeqId = 1;
        let prompt: Vec<u32> = (0..6).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        let tree_tokens: Vec<u32> = (0..parent.len())
            .map(|j| ((j * 9 + 11) % vocab) as u32)
            .collect();
        let tree = make_verify_tree(tree_tokens.clone(), parent.clone());
        let views = tree.to_device_views().unwrap();

        for inner in [&mut tested, &mut ar_ref] {
            inner.scheduled_turn_opened(seq);
            inner.activate_paged_seq(seq).unwrap();
            let _ = inner.decoder.prefill_chunk(&prompt, None, true).unwrap();
        }

        assert!(
            tested
                .decoder
                .weights
                .direct_identity_ready(cfg.num_hidden_layers),
            "{label}: fixture must run on direct-Metal identity-ready path"
        );
        tested.decoder.submit_log.borrow_mut().clear();
        let (_logits, ticket) = tested
            .decoder
            .verify_tree_metal(seq, &tree, &views, false, false)
            .unwrap();
        let expected_layer_submits = (0..cfg.num_hidden_layers)
            .filter(|&i| {
                verify_tree_direct_metal_should_submit(
                    i,
                    cfg.num_hidden_layers,
                    tested.decoder.weights.pinned_ple_bytes() > 0,
                )
            })
            .count();
        let actual_layer_submits = tested
            .decoder
            .submit_log
            .borrow()
            .iter()
            .filter(|ctx| ctx.as_str() == "qwen4::decoder::verify_tree_layer")
            .count();
        assert_eq!(
            actual_layer_submits, expected_layer_submits,
            "{label}: direct-Metal verify_tree_layer submit count must match verify_tree_direct_metal_should_submit"
        );

        let _ = tested
            .decoder
            .commit_tree_metal(seq, ticket, keep_nodes, *contiguous)
            .unwrap();
        for &node in keep_nodes {
            let _ = ar_ref.decoder.step(tree_tokens[node]).unwrap();
        }

        assert_eq!(
            tested.decoder.last_chunk_hidden.len(),
            1,
            "{label}: commit_tree_metal must store exactly one lazily sliced last_chunk_hidden row"
        );
        assert_eq!(ar_ref.decoder.last_chunk_hidden.len(), 1);
        assert_eq!(
            tested.decoder.last_chunk_hidden[0]
                .shape()
                .unwrap()
                .as_ref(),
            ar_ref.decoder.last_chunk_hidden[0]
                .shape()
                .unwrap()
                .as_ref(),
            "{label}: lazy last_chunk_hidden shape must match AR step"
        );
        let got_hidden = f32_vec(&tested.decoder.last_chunk_hidden[0]);
        let want_hidden = f32_vec(&ar_ref.decoder.last_chunk_hidden[0]);
        let max_diff = got_hidden
            .iter()
            .zip(want_hidden.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "{label}: lazy hidden_x slice on commit drifted from AR last_chunk_hidden (max_diff={max_diff})"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
