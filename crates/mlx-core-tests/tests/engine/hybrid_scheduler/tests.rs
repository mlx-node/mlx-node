use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use mlx_core::array::MxArray;
use mlx_core::engine;
use mlx_core::engine::backend::{ChatBackend, PagedPrefix};
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::governor::allocate::Denial;
use mlx_core::engine::governor::governor::{Failure, Governor, Scope};
use mlx_core::engine::governor::ledger::{
    CertainReuse, ClaimClass, Need, Stage, UnitKey as LedgerKey, Victim, VictimQuery, VictimSource,
};
use mlx_core::engine::governor::wait::{ResourceWait, WaitReason};
use mlx_core::engine::hybrid_scheduler::*;
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::engine::plan::{DecoderPlan, MediaCapabilities, TurnPath, TurnPlan, TurnRequest};
use mlx_core::engine::scheduler::{
    BlockTelemetry, JudgePolicy, MeasuredConfig, RowStepResult, Scheduler, SchedulerAction,
    SchedulerError, StepExecutor, StepKind, StepPlan, StepResult, TurnState, TurnStatus,
};
use mlx_core::engine::types::{ChatConfig, ChatResult};
use mlx_core::model_thread::LoopControl;
use mlx_core::models::nemotron_h::config::NemotronHConfig;
use mlx_core::models::nemotron_h::model::NemotronHInner;
use mlx_core::models::qwen3_5::config::Qwen3_5Config;
use mlx_core::models::qwen3_5::model::{Qwen35Cmd, Qwen35Inner};
use mlx_core::models::qwen3_5_moe::config::Qwen3_5MoeConfig;
use mlx_core::models::qwen3_5_moe::model::Qwen35MoeInner;
use mlx_core::stream::{Stream, WiredResidency};
use mlx_core::tokenizer::Qwen3Tokenizer;
use mlx_core::transformer::paged_kv_cache_adapter::{BlockRefusal, PagedKVCacheAdapter, SeqId};
use napi::bindgen_prelude::{Error, Result};

/// The first sampled draw of a speculative turn takes the one row of a
/// final prefill slice whatever its leading ones, and the draw refuses a
/// slice of two rows.
/// MUTATION: every shape is flattened → red (two rows are refused).
#[test]
fn the_first_sampled_draw_takes_one_row_and_refuses_two() {
    use rand::SeedableRng;
    let probabilities = [0.25f32, 0.5, 0.25];
    for shape in [vec![3i64], vec![1, 3], vec![1, 1, 3]] {
        let row = one_sampling_row(MxArray::from_float32(&probabilities, &shape).unwrap()).unwrap();
        assert_eq!(row.shape().unwrap().as_ref(), [3], "{shape:?}: one row");
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let token = mlx_core::sampling::dense_draw::sample_dense_distribution(&row, &mut rng)
            .expect("one row draws");
        assert!(
            (0..3).contains(&token),
            "{shape:?}: id {token} in the vocabulary"
        );
    }
    let two = [0.25f32, 0.5, 0.25, 0.1, 0.1, 0.8];
    let rows = one_sampling_row(MxArray::from_float32(&two, &[2, 3]).unwrap()).unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    assert!(
        mlx_core::sampling::dense_draw::sample_dense_distribution_array(&rows, &mut rng).is_err(),
        "two rows are refused"
    );
}

fn tiny_config() -> Qwen3_5Config {
    Qwen3_5Config {
        rope_scaling: None,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        vocab_size: 1024,
        hidden_size: 64,
        num_layers: 8,
        num_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 128,
        rms_norm_eps: 1e-6,
        head_dim: 16,
        tie_word_embeddings: true,
        attention_bias: false,
        max_position_embeddings: 1024,
        pad_token_id: 0,
        eos_token_id: 0,
        bos_token_id: 0,
        linear_num_value_heads: 4,
        linear_num_key_heads: 2,
        linear_key_head_dim: 16,
        linear_value_head_dim: 16,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        partial_rotary_factor: 0.25,
        rope_theta: 100_000.0,
        paged_cache_memory_mb: Some(64),
        paged_block_size: Some(16),
        n_mtp_layers: 0,
    }
}

fn tiny_moe_config() -> Qwen3_5MoeConfig {
    Qwen3_5MoeConfig {
        rope_scaling: None,
        vocab_size: 1024,
        hidden_size: 64,
        num_layers: 8,
        num_heads: 4,
        num_kv_heads: 2,
        intermediate_size: 128,
        rms_norm_eps: 1e-6,
        head_dim: 16,
        tie_word_embeddings: true,
        attention_bias: false,
        max_position_embeddings: 1024,
        pad_token_id: 0,
        eos_token_id: 0,
        bos_token_id: 0,
        linear_num_value_heads: 4,
        linear_num_key_heads: 2,
        linear_key_head_dim: 16,
        linear_value_head_dim: 16,
        linear_conv_kernel_dim: 4,
        full_attention_interval: 4,
        partial_rotary_factor: 0.25,
        rope_theta: 100_000.0,
        num_experts: 4,
        num_experts_per_tok: 2,
        decoder_sparse_step: 1,
        shared_expert_intermediate_size: None,
        moe_intermediate_size: None,
        norm_topk_prob: true,
        mlp_only_layers: None,
        paged_cache_memory_mb: Some(64),
        paged_block_size: Some(16),
        n_mtp_layers: 0,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
    }
}

fn tiny_nemotron_paged_config() -> NemotronHConfig {
    NemotronHConfig {
        vocab_size: 32,
        hidden_size: 256,
        num_hidden_layers: 3,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 128,
        max_position_embeddings: 512,
        layer_norm_epsilon: 1e-5,
        layers_block_type: vec![
            "linear_attention".into(),
            "moe".into(),
            "full_attention".into(),
        ],
        mamba_num_heads: 2,
        mamba_head_dim: 2,
        ssm_state_size: 2,
        n_groups: 1,
        conv_kernel: 4,
        chunk_size: 4,
        time_step_min: 0.001,
        time_step_limit: None,
        n_routed_experts: 4,
        num_experts_per_tok: 1,
        routed_scaling_factor: 1.0,
        norm_topk_prob: true,
        intermediate_size: 6,
        moe_shared_expert_intermediate_size: 8,
        eos_token_ids: vec![2],
        mtp_layers_block_type: Vec::new(),
        n_mtp_layers: 0,
        paged_cache_memory_mb: Some(256),
        paged_block_size: Some(16),
        use_block_paged_cache: Some(true),
    }
}

/// Splash `Engine::copyDemandBytes`: the pages the running lanes' next
/// commands add beyond what they hold, a prefilling lane's next slice and
/// a decoding lane's pending token with its draft rows; a waiting lane
/// adds none. Twice those pages' bytes are the copy demand, and none
/// without a recent claim that reached an uncopied state.
/// Mutation CP1 (what a lane holds is not subtracted) → red.
#[test]
fn copy_demand_counts_the_lanes_next_commands() {
    use mlx_core::engine::governor::governor::Governor;
    use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, stats};
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::models::qwen3_5::dflash2_state::disk::copy_demand_bytes;
    let turn = |seq_id: SeqId, prompt: u32, computed: u32| {
        let mut turn = TurnState::new(
            seq_id,
            (0..prompt).collect(),
            computed,
            Vec::new(),
            None,
            (),
        )
        .expect("a turn");
        turn.status = TurnStatus::Running;
        turn
    };
    // Prefill: 100 of 300 computed, slices of 64 → rows to 164, 11 blocks
    // of 16; it holds 7.
    let prefill = turn(1, 300, 100);
    // Decode: 40 tokens with 7 draft rows → 47, 3 blocks; it holds 3.
    let mut decode = turn(2, 40, 40);
    decode.decode_draft_allowance = 7;
    // Decode past its blocks: 48 + 1 draft row → 4 blocks; it holds 3.
    let mut growing = turn(3, 48, 48);
    growing.decode_draft_allowance = 1;
    let mut waiting = turn(4, 300, 0);
    waiting.status = TurnStatus::Waiting;
    let held = |seq_id: SeqId| match seq_id {
        1 => 7,
        2 | 3 => 3,
        _ => 0,
    };
    let running = [prefill, decode, growing, waiting];
    assert_eq!(next_command_pages(&running, 64, 16, held), 4 + 1);
    assert_eq!(next_command_pages(&running, 64, 0, held), 0);

    let governor = Governor::new(FakeIo::new(stats(G), host(32 * G, Pressure::Normal)));
    assert_eq!(
        copy_demand_bytes(&governor, 0.0, 5, 1024),
        0,
        "no copy demand"
    );
}

#[test]
fn prefill_slice_ends_walks_one_grid_plus_extra_breaks() {
    // Plain grid from 0, and the same grid anchored at a cached prefix.
    assert_eq!(
        prefill_slice_ends(0, 2048, 512, []),
        [512, 1024, 1536, 2048]
    );
    assert_eq!(
        prefill_slice_ends(100, 2048, 512, []),
        [612, 1124, 1636, 2048]
    );
    // Extra breaks land strictly inside the range, merge with the grid,
    // and survive dedup: a rung coinciding with a grid point adds nothing.
    assert_eq!(
        prefill_slice_ends(0, 2048, 512, [256, 1024, 64, 4096, 100]),
        [64, 100, 256, 512, 1024, 1536, 2048]
    );
    // A degenerate or zero-length range still terminates at the target.
    assert_eq!(prefill_slice_ends(0, 7, 512, []), [7]);
    assert_eq!(prefill_slice_ends(128, 128, 512, [64]), Vec::<u32>::new());
    // A whole-prompt step: the saturating slice gives the one end.
    assert_eq!(prefill_slice_ends(0, 6219, u32::MAX, []), [6219]);
    assert_eq!(
        prefill_slice_ends(100, 6219, u32::MAX, [3000]),
        [3000, 6219]
    );
}

#[test]
fn dense_and_moe_construct_the_same_engine_scheduler() {
    let dense = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let moe = Qwen35MoeInner::new_moe(tiny_moe_config()).expect("construct tiny MoE model");
    let dense_state: HybridSchedulerState<Qwen35Inner> =
        HybridSchedulerState::new(dense).expect("construct dense scheduler");
    let moe_state: HybridSchedulerState<Qwen35MoeInner> =
        HybridSchedulerState::new(moe).expect("construct MoE scheduler");

    assert_eq!(
        dense_state.scheduler.max_num_seqs(),
        moe_state.scheduler.max_num_seqs()
    );
    assert_eq!(dense_state.scheduler.waiting_len(), 0);
    assert_eq!(moe_state.scheduler.waiting_len(), 0);
    assert!(
        !dense_state.enabled,
        "a dense load without a paged pool keeps every turn exclusive"
    );
    assert!(
        !moe_state.enabled,
        "a MoE load without a paged pool keeps every turn exclusive"
    );
}

/// With no env set, a paged dense and a paged MoE load schedule their
/// text turns: both schedulers are enabled, the plan offers eight decode
/// lanes and both models report the lanes their plan granted.
/// `MLX_SERVE_FORCE_SERIAL=1` offers and reports one lane. Each half runs in a child process with its own env,
/// so neither the shell's env nor a sibling test decides the result.
/// Mutation CB1: `new` leaves `enabled` false → red.
#[test]
fn paged_dense_and_moe_schedule_without_an_env() {
    use mlx_core::models::qwen3_5::model::qwen35_max_concurrent_sequences;
    const CHILD: &str = "MLX_QWEN35_SCHEDULE_DEFAULT_CHILD";
    const NAME: &str = "hybrid_scheduler::tests::paged_dense_and_moe_schedule_without_an_env";
    let Some(child) = std::env::var_os(CHILD) else {
        for (half, serial) in [("default", None), ("serial", Some("1"))] {
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args(["--exact", NAME])
                .env(CHILD, half)
                .env_remove("MLX_SCHED_MAX_NUM_SEQS")
                .env_remove("MLX_SERVE_FORCE_SERIAL");
            if let Some(value) = serial {
                command.env("MLX_SERVE_FORCE_SERIAL", value);
            }
            let output = command.output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("test result: ok. 1 passed"),
                "{half}: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return;
    };
    if child == "serial" {
        assert!(HybridSchedulerState::<Qwen35Inner>::force_serial());
        assert_eq!(qwen35_max_concurrent_sequences(true, 4), 1);
        assert_eq!(
            mlx_core::models::qwen3_5::load_plan::qwen35_scheduler_lanes(),
            1
        );
        return;
    }
    assert!(!HybridSchedulerState::<Qwen35Inner>::force_serial());
    assert_eq!(
        mlx_core::models::qwen3_5::load_plan::qwen35_scheduler_lanes() as usize,
        mlx_core::models::qwen3_5::load_plan::qwen35_lane_ceiling(
            mlx_core::utils::host::physical_memory()
        )
    );
    assert_eq!(qwen35_max_concurrent_sequences(true, 8), 8);
    assert_eq!(qwen35_max_concurrent_sequences(true, 2), 2);
    assert_eq!(qwen35_max_concurrent_sequences(false, 4), 1);
    if mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
        let mut dense = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
        dense.paged_adapter = Some(tiny_paged_adapter_with(Arc::clone(&recency), 4, 16));
        let mut moe = Qwen35MoeInner::new_moe(tiny_moe_config()).expect("construct tiny MoE model");
        moe.paged_adapter = Some(tiny_paged_adapter_with(recency, 4, 16));
        let dense_state: HybridSchedulerState<Qwen35Inner> =
            HybridSchedulerState::new(dense).expect("construct dense scheduler");
        let moe_state: HybridSchedulerState<Qwen35MoeInner> =
            HybridSchedulerState::new(moe).expect("construct MoE scheduler");
        assert!(dense_state.enabled, "a paged dense load schedules");
        assert!(moe_state.enabled, "a paged MoE load schedules");
    }
}

#[test]
fn shared_command_dispatch_orders_family_operations_stats_and_reset() {
    use mlx_core::models::qwen3_5::model::Qwen35FamilyCommand;

    let mut inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    inner.cached_token_history = vec![1, 2, 3];
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("owner".into(), 9);
    state.owner_states.insert("owner".into(), vec![7, 8]);
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (force_reply, mut force_result) = tokio::sync::oneshot::channel();
    let (stats_reply, mut stats_result) = tokio::sync::oneshot::channel();
    let (before_reply, mut before_result) = tokio::sync::oneshot::channel();
    let (reset_reply, mut reset_result) = tokio::sync::oneshot::channel();
    let (after_reply, mut after_result) = tokio::sync::oneshot::channel();
    for command in [
        Qwen35FamilyCommand::ForcePagedGdnMismatchForTest { reply: force_reply }.into(),
        Qwen35Cmd::scheduler_stats(stats_reply),
        Qwen35FamilyCommand::MtpPagedGdnStateForTest {
            reply: before_reply,
        }
        .into(),
        Qwen35Cmd::from_chat(ChatCmd::ResetCaches { reply: reset_reply }),
        Qwen35FamilyCommand::MtpPagedGdnStateForTest { reply: after_reply }.into(),
    ] {
        assert!(sender.send(command).is_ok());
    }

    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(matches!(force_result.try_recv(), Ok(Ok(()))));
    assert!(matches!(
        stats_result.try_recv(),
        Err(tokio::sync::oneshot::error::TryRecvError::Empty)
    ));
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(matches!(stats_result.try_recv(), Ok(Ok(_))));
    assert!(matches!(
        before_result.try_recv(),
        Err(tokio::sync::oneshot::error::TryRecvError::Empty)
    ));
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(before_result.try_recv().unwrap().unwrap().history_len > 0);
    assert!(state.owner_states.contains_key("owner"));
    assert!(matches!(
        reset_result.try_recv(),
        Err(tokio::sync::oneshot::error::TryRecvError::Empty)
    ));
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(matches!(reset_result.try_recv(), Ok(Ok(()))));
    assert!(state.owner_sequences.is_empty());
    assert!(state.owner_states.is_empty());
    assert!(matches!(
        after_result.try_recv(),
        Err(tokio::sync::oneshot::error::TryRecvError::Empty)
    ));
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert_eq!(after_result.try_recv().unwrap().unwrap().history_len, 0);
}

/// A drive iteration that runs GPU work stamps the model's residency
/// clock and closes its guard; a stats query stamps nothing (Splash
/// `Residency::use` runs only at command submit).
///
/// Mutation M4: `drive` takes no guard.
#[test]
fn drive_marks_the_wired_residency_for_gpu_work_only() {
    use mlx_core::models::qwen3_5::model::Qwen35FamilyCommand;

    let clock = mlx_paged_attn::residency::Clock::new(600.0).unwrap();
    let mut inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    inner.wired = Some(WiredResidency::for_test(clock.clone()));
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let created = clock.last_use();
    let (stats_reply, mut stats_result) = tokio::sync::oneshot::channel();
    assert!(sender.send(Qwen35Cmd::scheduler_stats(stats_reply)).is_ok());
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(matches!(stats_result.try_recv(), Ok(Ok(_))));
    assert_eq!(clock.last_use(), created);
    let (force_reply, mut force_result) = tokio::sync::oneshot::channel();
    assert!(
        sender
            .send(Qwen35FamilyCommand::ForcePagedGdnMismatchForTest { reply: force_reply }.into())
            .is_ok()
    );
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(matches!(force_result.try_recv(), Ok(Ok(()))));
    assert!(clock.last_use() > created);
    assert_eq!(clock.open_count(), 0);
}

/// Paged adapter + a complete native MTP head whose flat core has no
/// streaming arm: the shape whose lane and decoder answers used to be
/// derived in two different places.
fn tiny_nemotron_paged_mtp_config() -> NemotronHConfig {
    NemotronHConfig {
        vocab_size: 32,
        hidden_size: 256,
        num_hidden_layers: 3,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 128,
        max_position_embeddings: 512,
        layer_norm_epsilon: 1e-5,
        layers_block_type: vec![
            "linear_attention".into(),
            "moe".into(),
            "full_attention".into(),
        ],
        mamba_num_heads: 2,
        mamba_head_dim: 2,
        ssm_state_size: 2,
        n_groups: 1,
        conv_kernel: 4,
        chunk_size: 4,
        time_step_min: 0.001,
        time_step_limit: None,
        n_routed_experts: 4,
        num_experts_per_tok: 1,
        routed_scaling_factor: 1.0,
        norm_topk_prob: true,
        intermediate_size: 6,
        moe_shared_expert_intermediate_size: 8,
        eos_token_ids: vec![2],
        mtp_layers_block_type: vec!["full_attention".into(), "moe".into()],
        n_mtp_layers: 1,
        paged_cache_memory_mb: Some(256),
        paged_block_size: Some(16),
        use_block_paged_cache: Some(true),
    }
}

fn mtp_config() -> ChatConfig {
    ChatConfig {
        enable_mtp: Some(true),
        ..ChatConfig::default()
    }
}

fn sync_start(config: ChatConfig) -> (ChatCmd, tokio::sync::oneshot::Receiver<Result<ChatResult>>) {
    let (reply, result) = tokio::sync::oneshot::channel();
    (
        ChatCmd::SessionStart {
            messages: Vec::new(),
            config,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        result,
    )
}

fn streaming_start(
    config: ChatConfig,
) -> (
    ChatCmd,
    mlx_core::model_thread::StreamRx<mlx_core::engine::types::ChatStreamChunk>,
) {
    let (stream_tx, rx) = mlx_core::model_thread::stream_channel(4);
    (
        ChatCmd::StreamSessionStart {
            messages: Vec::new(),
            config,
            stream_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        },
        rx,
    )
}

/// L-LANE, the seam this whole gate exists for: whenever the scheduler
/// declines to barrier a turn, the PLANNER must resolve that same turn to
/// an autoregressive decoder. A model that speculates on the scheduled
/// lane has no per-row drafter state, so a gap here is a correctness bug,
/// not a perf one.
///
/// Driven against a REAL NemotronH plan, whose speculative decoder is
/// admitted for sync turns and refused for streaming ones — the one
/// family where the two answers can differ.
///
/// MUTATIONS:
///   * barrier on `config.enable_mtp` alone (drop the
///     `speculation_requires_exclusive_lane` conjunct) — the streaming leg
///     here reports a barrier the planner does not need. This one kills
///     BOTH this test and
///     `enable_mtp_without_a_loaded_decoder_keeps_the_scheduled_lane`,
///     whose fixture carries no head at all;
///   * drop `admits_streaming` from `speculation_requires_exclusive_lane`
///     — fails exactly this test: the streaming leg barriers while the
///     plan says autoregressive.
#[test]
fn the_barrier_gate_never_declines_a_turn_the_planner_will_speculate_on() {
    let mut inner =
        NemotronHInner::new(tiny_nemotron_paged_mtp_config()).expect("construct tiny nemotron");
    inner.mtp_weights_loaded = true;
    assert!(
        inner.paged_adapter.is_some(),
        "the seam needs the paged adapter exposed"
    );
    let state = HybridSchedulerState::new(inner).expect("construct scheduler");

    for streaming in [false, true] {
        let (command, _keepalive): (ChatCmd, Box<dyn std::any::Any>) = if streaming {
            let (command, rx) = streaming_start(mtp_config());
            (command, Box::new(rx))
        } else {
            let (command, rx) = sync_start(mtp_config());
            (command, Box::new(rx))
        };
        let barriers = state.chat_requires_barrier_for_test(&command);
        let plan = TurnPlan::resolve(
            ChatBackend::execution_plan(&state.inner),
            TurnRequest {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                speculative_requested: true,
                streaming,
            },
        );
        let speculates = matches!(plan.decoder, DecoderPlan::Speculative(_));
        assert_eq!(
            barriers, speculates,
            "lane gate and planner disagree (streaming={streaming}): \
             barriers={barriers}, plan={plan:?}"
        );
    }

    // The two answers, spelled out, so a mutation that flips BOTH in step
    // cannot pass on the equality above alone.
    let (sync, _sync_rx) = sync_start(mtp_config());
    assert!(
        state.chat_requires_barrier_for_test(&sync),
        "a sync MTP turn runs the flat speculative core and needs the exclusive lane"
    );
    let (streamed, _stream_rx) = streaming_start(mtp_config());
    assert!(
        !state.chat_requires_barrier_for_test(&streamed),
        "the flat MTP core has no streaming arm, so a streaming MTP turn is plain \
         paged AR and must not stall the whole model"
    );
    assert_eq!(
        TurnPlan::resolve(
            ChatBackend::execution_plan(&state.inner),
            TurnRequest {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                speculative_requested: true,
                streaming: true,
            },
        )
        .path(),
        TurnPath::Paged,
        "the refused streaming turn belongs to the scheduler's own paged AR lane"
    );
}

/// A model with NO speculative decoder must not barrier on `enable_mtp`:
/// the flag is a request, and the plan for it is plain autoregressive.
///
/// MUTATION: barrier on `config.enable_mtp` alone — the first assertion
/// fails, since this dense fixture carries no MTP head.
#[test]
fn moe_dflash_uses_exclusive_lane_while_disabled_draft_keeps_paged_ar() {
    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }
    let mut inner = mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_moe_inner_with_config(
        0xDFA5_3504,
        |config| config.n_mtp_layers = 0,
    );
    inner.dflash2 = Some(
        mlx_core::models::qwen3_5::dflash2::tiny_dflash2_model_for_stepper_test(&inner.config)
            .expect("tiny compatible draft"),
    );
    assert!(
        !inner.supports_scheduled_speculation(),
        "external draft is never native MTP"
    );
    let state = HybridSchedulerState::new(inner).expect("construct scheduler");
    for streaming in [false, true] {
        let (command, _keepalive): (ChatCmd, Box<dyn std::any::Any>) = if streaming {
            let (command, rx) = streaming_start(mtp_config());
            (command, Box::new(rx))
        } else {
            let (command, rx) = sync_start(mtp_config());
            (command, Box::new(rx))
        };
        assert!(state.chat_requires_barrier_for_test(&command));
        let plan = TurnPlan::resolve(
            state.inner.execution_plan(),
            TurnRequest {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                speculative_requested: true,
                streaming,
            },
        );
        assert_eq!(
            plan.decoder,
            DecoderPlan::Speculative(engine::plan::SpeculativeKind::DraftModel)
        );
        assert!(plan.use_paged_attention);
    }
    let (command, _rx) = sync_start(ChatConfig {
        enable_mtp: Some(false),
        ..ChatConfig::default()
    });
    assert!(
        !state.chat_requires_barrier_for_test(&command),
        "plain AR remains schedulable"
    );
}

/// A dense paged load with a DFlash2 draft and no native MTP head runs
/// its speculative text turns, streaming or not, as scheduled lanes; a
/// session with an image context (a rope delta) keeps the exclusive
/// lane; a turn with its draft off stays schedulable.
#[test]
fn dense_dflash2_text_turns_take_the_scheduled_lane() {
    if mlx_core::test_support::paged_prefill_unsupported(
        "dense_dflash2_text_turns_take_the_scheduled_lane",
    ) {
        return;
    }
    let inner = mlx_core::models::qwen3_5::dflash2_decode::paged_dflash2_tests::tiny_paged_int8_dflash_inner(
        0xDFA5_3505,
    );
    assert!(!inner.has_mtp_weights(), "the fixture has no native head");
    assert!(
        inner.supports_scheduled_speculation(),
        "a draft load drafts on the scheduled lane"
    );
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    for streaming in [false, true] {
        let (command, _keepalive): (ChatCmd, Box<dyn std::any::Any>) = if streaming {
            let (command, rx) = streaming_start(mtp_config());
            (command, Box::new(rx))
        } else {
            let (command, rx) = sync_start(mtp_config());
            (command, Box::new(rx))
        };
        assert!(
            !state.chat_requires_barrier_for_test(&command),
            "streaming {streaming}: a DFlash2 text turn is a scheduled lane"
        );
        let plan = TurnPlan::resolve(
            state.inner.execution_plan(),
            TurnRequest {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                speculative_requested: true,
                streaming,
            },
        );
        assert_eq!(
            plan.decoder,
            DecoderPlan::Speculative(engine::plan::SpeculativeKind::DraftModel)
        );
    }
    let (plain, _rx) = sync_start(ChatConfig {
        enable_mtp: Some(false),
        ..ChatConfig::default()
    });
    assert!(!state.chat_requires_barrier_for_test(&plain));
    state.inner.cached_rope_deltas = Some(3);
    let (command, _rx) = sync_start(mtp_config());
    assert!(
        !state.chat_requires_barrier_for_test(&command),
        "barrier seq 0's cached_rope_deltas must not force fresh text starts onto the barrier"
    );
    let (cont_tx, _cont_rx) = tokio::sync::oneshot::channel();
    let cont = ChatCmd::SessionContinue {
        messages: Vec::new(),
        config: mtp_config(),
        reply: cont_tx,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    assert!(
        state.chat_requires_barrier_for_test(&cont),
        "continuing an image context on barrier seq 0 stays on the barrier"
    );
}

#[test]
fn enable_mtp_without_a_loaded_decoder_keeps_the_scheduled_lane() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let state = HybridSchedulerState::new(inner).expect("construct scheduler");
    assert!(
        ChatBackend::execution_plan(&state.inner)
            .speculative
            .is_none(),
        "the fixture must carry no MTP head"
    );

    let (mtp_start, _mtp_result) = sync_start(mtp_config());
    assert!(
        !state.chat_requires_barrier_for_test(&mtp_start),
        "an enable_mtp turn on a model with nothing to speculate with resolves \
         autoregressive and belongs on the scheduled lane"
    );
    assert_eq!(
        TurnPlan::resolve(
            ChatBackend::execution_plan(&state.inner),
            TurnRequest {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                speculative_requested: true,
                streaming: false,
            },
        )
        .decoder,
        DecoderPlan::Autoregressive,
    );

    let (plain_start, _plain_result) = sync_start(ChatConfig::default());
    assert!(!state.chat_requires_barrier_for_test(&plain_start));
}

#[test]
fn adaptive_barrier_requires_a_decoder_that_admits_the_turn_shape() {
    fn check<B: HybridSchedulerBackend>(inner: B, sync_speculates: bool) {
        let state = HybridSchedulerState::new(inner).expect("construct scheduler");
        for streaming in [false, true] {
            for temperature in [0.0, 0.7] {
                let config = ChatConfig {
                    enable_mtp: Some(true),
                    mtp_adaptive_depth: Some(true),
                    temperature: Some(temperature),
                    ..ChatConfig::default()
                };
                let (command, _keepalive): (ChatCmd, Box<dyn std::any::Any>) = if streaming {
                    let (command, rx) = streaming_start(config);
                    (command, Box::new(rx))
                } else {
                    let (command, rx) = sync_start(config);
                    (command, Box::new(rx))
                };
                let plan = TurnPlan::resolve(
                    state.inner.execution_plan(),
                    TurnRequest {
                        is_delta: false,
                        input_media: MediaCapabilities::NONE,
                        context_media: MediaCapabilities::NONE,
                        speculative_requested: true,
                        streaming,
                    },
                );
                let expected = sync_speculates && !streaming;
                assert_eq!(
                    matches!(plan.decoder, DecoderPlan::Speculative(_)),
                    expected
                );
                assert_eq!(
                    state.chat_requires_barrier_for_test(&command),
                    expected,
                    "adaptive request routed incorrectly: streaming={streaming}, temperature={temperature}"
                );
            }
        }
    }
    check(Qwen35Inner::new(tiny_config()).unwrap(), false);
    let mut nemotron = NemotronHInner::new(tiny_nemotron_paged_mtp_config()).unwrap();
    nemotron.mtp_weights_loaded = true;
    check(nemotron, true);
}

#[test]
fn inkling2_dflash2_verify_tree_exclusive_lane_and_prepare_admitted() {
    use std::collections::HashMap;

    use mlx_core::array::DType;
    use mlx_core::disk_tier::DiskTierOptions;
    use mlx_core::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer;
    use mlx_core::models::inkling2::config::Inkling2Config;
    use mlx_core::models::inkling2::dflash2::{Inkling2VerifyTreeMode, Inkling2VerifyTreePolicy};
    use mlx_core::models::inkling2::dspark::{
        Inkling2DsparkDraftConfig, Inkling2DsparkModel, Inkling2MarkovHead,
    };
    use mlx_core::models::inkling2::kv_cache::{Inkling2PagedConfig, default_inkling2_kv_format};
    use mlx_core::models::inkling2::model::{
        Inkling2Inner, default_decode_share, next_inkling2_model_id,
    };
    use mlx_core::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkStates;
    use mlx_core::models::quantized_linear::LinearProj;
    use mlx_core::models::qwen3_5::dflash2::{
        DFLASH2_DRAFT_PROPOSALS, tiny_dflash2_model_with_block,
    };
    use mlx_core::nn::{Embedding, Linear, RoPE};
    use mlx_core::transformer::Activations;
    use mlx_paged_attn::CacheRecency;

    if !unsafe { mlx_sys::mlx_metal_is_available() } {
        return;
    }

    let d = 256usize;
    let vocab = 64usize;
    let unpadded_vocab = 60usize;
    let make_inner = |with_dflash2: bool, with_dspark: bool| -> Inkling2Inner {
        let config = Inkling2Config {
            model_type: "inkling2".to_string(),
            hidden_size: d,
            num_hidden_layers: 2,
            num_physical_layers: Some(2),
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 128,
            value_head_dim: None,
            vocab_size: vocab,
            padded_vocab_size: Some(vocab),
            unpadded_vocab_size: Some(unpadded_vocab),
            rms_norm_eps: 1e-6,
            max_position_embeddings: 256,
            sliding_window: 64,
            sliding_window_pattern: vec![true, false],
            local_layer_ids: vec![0],
            sconv_kernel_size: 4,
            n_layers_per_attn_res_block: 2,
            d_rel: 16,
            rel_extent: 64,
            qk_l2_clip_threshold: 16.0,
            rel_l2_clip_threshold: 8.0,
            log_scaling_n_floor: 4,
            log_scaling_alpha: 0.25,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: Some(64),
            intermediate_size: Some(64),
            route_scale: 1.0,
            mlp_gate_softcap: 15.0,
            mlp_up_softcap: 15.0,
            final_logit_softcapping: 30.0,
            loop_config: None,
            vision_config: None,
            dspark_config: None,
            eos_token_id: 2,
            pad_token_id: 0,
            gate_up_interleaved: false,
        };
        let emb_w = MxArray::zeros(&[vocab as i64, d as i64], Some(DType::BFloat16)).expect("emb");
        let embed_tokens = Embedding::from_weight(&emb_w).expect("Embedding::from_weight");
        let embed_norm = MxArray::ones(&[d as i64], Some(DType::Float32)).expect("embed_norm");
        let output_res_query = MxArray::zeros(&[1, d as i64], Some(DType::Float32)).expect("out_q");
        let output_res_query_t = output_res_query.transpose(None).expect("out_q_t");
        let output_norm = MxArray::ones(&[d as i64], Some(DType::Float32)).expect("out_norm");
        let lm_w = MxArray::zeros(&[vocab as i64, d as i64], Some(DType::BFloat16)).expect("lm_w");
        let lm_head = LinearProj::Standard(Linear::from_weights(&lm_w, None).expect("lm_head"));

        let dflash2 = with_dflash2.then(|| {
            let draft_target = Qwen3_5Config {
                rope_scaling: None,
                qwen35_gguf_gdn_layout: None,
                kv_format: None,
                vocab_size: vocab as i32,
                hidden_size: d as i32,
                num_layers: 4,
                num_heads: 2,
                num_kv_heads: 1,
                intermediate_size: 512,
                rms_norm_eps: 1e-6,
                head_dim: 128,
                tie_word_embeddings: false,
                attention_bias: false,
                max_position_embeddings: 256,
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
            tiny_dflash2_model_with_block(&draft_target, DFLASH2_DRAFT_PROPOSALS)
                .expect("tiny DFlash2 draft")
        });

        let dspark = with_dspark.then(|| {
            let rank = 16usize;
            let draft_cfg = Inkling2DsparkDraftConfig {
                hidden_size: d,
                intermediate_size: d,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 128,
                rope_theta: 1_000_000.0,
                rms_norm_eps: 1e-6,
                vocab_size: vocab,
                unpadded_vocab_size: unpadded_vocab,
                block_size: 8,
                target_layer_ids: vec![0, 1],
                markov_rank: rank,
                sliding_window: 64,
                sliding_window_pattern: vec![true],
                final_logit_softcapping: 30.0,
                max_position_embeddings: 256,
            };
            Inkling2DsparkModel {
                config: draft_cfg,
                layers: Vec::new(),
                output_norm: MxArray::ones(&[d as i64], Some(DType::Float32)).expect("norm"),
                mask_embd: MxArray::zeros(&[1, d as i64], Some(DType::BFloat16)).expect("mask"),
                fuse_alpha: vec![vec![0.5, 0.5], vec![0.5, 0.5]],
                markov_head: Inkling2MarkovHead {
                    markov_rank: rank,
                    dflare_norm: MxArray::ones(&[d as i64], Some(DType::Float32)).expect("dflare"),
                    markov_w1: MxArray::zeros(&[vocab as i64, rank as i64], Some(DType::BFloat16))
                        .expect("w1"),
                    rnn_bias_f32: MxArray::zeros(&[1, (3 * rank) as i64], Some(DType::Float32))
                        .expect("bias"),
                    rnn_proj_rec_w_t: MxArray::zeros(
                        &[(2 * rank) as i64, (3 * rank) as i64],
                        Some(DType::BFloat16),
                    )
                    .expect("rec"),
                    rnn_proj_ctx_w_t: MxArray::zeros(
                        &[(2 * d) as i64, (3 * rank) as i64],
                        Some(DType::BFloat16),
                    )
                    .expect("ctx"),
                    fold_weight_q8: None,
                    fold_weight_t: None,
                    fold_bias: MxArray::zeros(&[1, vocab as i64], Some(DType::BFloat16))
                        .expect("fold_bias"),
                    one_scalar: MxArray::scalar_float(1.0).expect("one"),
                },
                rope: RoPE::new(128, Some(false), Some(1_000_000.0), Some(1.0)),
            }
        });

        let mut inner = Inkling2Inner {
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
            dspark,
            dflash2,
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
            cuda_kv_format: mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat::Bf16,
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
        };
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 128,
                max_chunk: 64,
                max_concurrent_sequences: 2,
                gpu_memory_mb: None,
            })
            .expect("enable_paged");
        inner
    };

    let check_turn = |state: &mut HybridSchedulerState<Inkling2Inner>,
                      config: ChatConfig,
                      streaming: bool,
                      expect_barrier: bool,
                      label: &str| {
        let (command, _keepalive): (ChatCmd, Box<dyn std::any::Any>) = if streaming {
            let (cmd, rx) = streaming_start(config.clone());
            (cmd, Box::new(rx))
        } else {
            let (cmd, rx) = sync_start(config.clone());
            (cmd, Box::new(rx))
        };
        assert_eq!(
            state.chat_requires_barrier_for_test(&command),
            expect_barrier,
            "{label} (streaming={streaming}): chat_requires_barrier mismatch"
        );

        let params = state.inner.resolve_params(&config);
        let plan = TurnPlan::resolve(
            state.inner.execution_plan(),
            TurnRequest {
                is_delta: false,
                input_media: MediaCapabilities::NONE,
                context_media: MediaCapabilities::NONE,
                speculative_requested: params.enable_mtp,
                streaming,
            },
        );
        let thinking = state.inner.thinking_setup(&config);
        let admitted = admitted_paged_turn_for_test(
            tiny_qwen_tokenizer(),
            2,
            engine::backend::ThinkEndResolution {
                think_end_id: None,
                think_end_str: None,
                thinking_end: Arc::from(Vec::new()),
                think_end_extra_ids: Vec::new(),
                think_open_id: None,
            },
            config,
            params,
            thinking,
            false,
            vec![1, 2, 3, 4],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            plan,
            None,
            None,
        );
        let owner_id = format!("owner-{label}-{streaming}");
        let seq_id = state.next_seq_id;
        state.next_seq_id = state.next_seq_id.saturating_add(1);
        state.owner_sequences.insert(owner_id.clone(), seq_id);

        let (response, sync_rx, stream_rx) = if streaming {
            let (tx, rx) = mlx_core::model_thread::stream_channel(4);
            (ScheduledReply::Stream(tx), None, Some(rx))
        } else {
            let (tx, rx) = tokio::sync::oneshot::channel();
            (ScheduledReply::Sync(tx), Some(rx), None)
        };
        let prepared = state.prepare_admitted(
            admitted,
            TurnRoute {
                response,
                cancelled: Arc::new(AtomicBool::new(false)),
                owner_id: owner_id.clone(),
                seq_id,
                newly_assigned: true,
                arrival: state.arrival_now(),
                extra_breaks: Vec::new(),
                allow_concurrent_speculative: false,
            },
        );
        if expect_barrier {
            assert!(
                prepared.is_none(),
                "{label} (streaming={streaming}): prepare_admitted must reject exclusive turn"
            );
            assert!(
                !state.owner_sequences.contains_key(&owner_id),
                "{label} (streaming={streaming}): rejected turn must clean up new owner"
            );
            if let Some(mut rx) = sync_rx {
                assert!(matches!(rx.try_recv(), Ok(Err(_))));
            }
            if let Some(mut rx) = stream_rx {
                assert!(matches!(rx.try_recv(), Ok(Err(_))));
            }
        } else {
            assert!(
                prepared.is_some(),
                "{label} (streaming={streaming}): prepare_admitted must admit scheduled turn"
            );
            state.owner_sequences.remove(&owner_id);
            state.owner_states.remove(&owner_id);
        }
    };

    let policy = Inkling2VerifyTreePolicy::from_env();
    let expected_tree = policy.tree_path_active();
    if std::env::var_os("MLX_INKLING2_VERIFY_TREE").is_none() {
        assert!(
            expected_tree,
            "default MLX_INKLING2_VERIFY_TREE=auto must activate verify-tree routing"
        );
    }

    // 1. DFlash2-backed Inkling2Inner.
    let mut dflash_state =
        HybridSchedulerState::new(make_inner(true, false)).expect("dflash2 scheduler");
    let base_greedy = ChatConfig {
        enable_mtp: Some(true),
        max_new_tokens: Some(16),
        temperature: Some(0.0),
        ..ChatConfig::default()
    };
    for streaming in [false, true] {
        check_turn(
            &mut dflash_state,
            base_greedy.clone(),
            streaming,
            expected_tree,
            "dflash2-greedy-unpenalized",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                mtp_depth: Some(DFLASH2_DRAFT_PROPOSALS as i32),
                ..base_greedy.clone()
            },
            streaming,
            expected_tree,
            "dflash2-greedy-full-depth",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                mtp_depth: Some(1),
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dflash2-greedy-pinned-depth-1",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                mtp_depth: Some((DFLASH2_DRAFT_PROPOSALS - 1) as i32),
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dflash2-greedy-pinned-depth-6",
        );
        let expected_sampled_tree = policy.mode == Inkling2VerifyTreeMode::Always
            && mlx_core::models::inkling2::sampled_tree::sampled_tree_active();
        check_turn(
            &mut dflash_state,
            ChatConfig {
                temperature: Some(1.0),
                ..base_greedy.clone()
            },
            streaming,
            expected_sampled_tree,
            "dflash2-sampled",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                temperature: None,
                ..base_greedy.clone()
            },
            streaming,
            expected_sampled_tree,
            "dflash2-default-temp-sampled",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                temperature: Some(1.0),
                top_k: Some(512),
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dflash2-sampled-topk-over-256",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                repetition_penalty: Some(1.1),
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dflash2-greedy-rep-penalty",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                presence_penalty: Some(0.2),
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dflash2-greedy-presence-penalty",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                frequency_penalty: Some(0.2),
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dflash2-greedy-frequency-penalty",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                enable_mtp: Some(false),
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dflash2-greedy-mtp-disabled",
        );
        check_turn(
            &mut dflash_state,
            ChatConfig {
                enable_mtp: None,
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dflash2-greedy-mtp-unset",
        );
    }

    // Without paged runtime (`execution_plan().speculative.is_none()`), the
    // scheduler helper must never claim exclusive routing.
    let greedy_params = dflash_state.inner.resolve_params(&base_greedy);
    let saved_paged = dflash_state.inner.paged.take();
    assert!(!dflash_state.speculative_turn_requires_exclusive_lane(&greedy_params, false));
    assert!(!dflash_state.speculative_turn_requires_exclusive_lane(&greedy_params, true));
    dflash_state.inner.paged = saved_paged;

    // 2. DSpark-only (`dflash2 = None, dspark = Some(_)`): greedy stays on scheduled lane.
    let mut dspark_state =
        HybridSchedulerState::new(make_inner(false, true)).expect("dspark scheduler");
    for streaming in [false, true] {
        check_turn(
            &mut dspark_state,
            ChatConfig {
                mtp_adaptive_depth: Some(false),
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dspark-only-greedy-fixed",
        );
        check_turn(
            &mut dspark_state,
            base_greedy.clone(),
            streaming,
            false,
            "dspark-only-greedy-default-adaptive",
        );
        check_turn(
            &mut dspark_state,
            ChatConfig {
                temperature: Some(0.8),
                ..base_greedy.clone()
            },
            streaming,
            false,
            "dspark-only-sampled-default-adaptive",
        );
    }
}

#[test]
#[cfg(target_os = "macos")]
fn inkling2_dflash2_auto_verify_tree_concurrency_fallback_and_always_exclusive() {
    use mlx_core::models::inkling2::dflash2::{
        Inkling2VerifyTreeMode, TEST_VERIFY_TREE_MODE_OVERRIDE,
    };
    use mlx_core::models::inkling2::scheduler::tests::build_synthetic_dflash2_inner_with_window;

    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }

    struct ModeGuard(Option<Inkling2VerifyTreeMode>);
    impl ModeGuard {
        fn set(mode: Inkling2VerifyTreeMode) -> Self {
            let prev = TEST_VERIFY_TREE_MODE_OVERRIDE.with(|c| c.replace(Some(mode)));
            Self(prev)
        }
    }
    impl Drop for ModeGuard {
        fn drop(&mut self) {
            TEST_VERIFY_TREE_MODE_OVERRIDE.with(|c| c.set(self.0));
        }
    }

    let make_state = || {
        let inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 4);
        HybridSchedulerState::new(inner).expect("dflash2 scheduler")
    };
    let greedy_cfg = |owner: &str| ChatConfig {
        enable_mtp: Some(true),
        max_new_tokens: Some(16),
        temperature: Some(0.0),
        top_p: Some(1.0),
        top_k: Some(0),
        repetition_penalty: Some(1.0),
        presence_penalty: Some(0.0),
        frequency_penalty: Some(0.0),
        cache_owner_id: Some(owner.to_string()),
        ..ChatConfig::default()
    };

    // 1. Solo Auto greedy DFlash2 still takes the exclusive lane.
    {
        let _mode = ModeGuard::set(Inkling2VerifyTreeMode::Auto);
        let mut state = make_state();
        let (cmd, _rx) = sync_start(greedy_cfg("solo-auto"));
        assert!(state.chat_requires_barrier_for_test(&cmd));
        state.receive(ModelCommand::from_chat(cmd));
        let mut deferred = false;
        state.admit_pending(&mut deferred, None);
        assert!(
            state.scheduler.has_pending_control(),
            "solo Auto greedy DFlash2 must take exclusive control lane"
        );
        assert_eq!(
            state.scheduler.waiting_len() + state.scheduler.running_len(),
            0,
            "solo Auto turn must not enter scheduled multi-lane queue"
        );
    }

    // 2. Solo Auto greedy DFlash2 followed by non-chat ReleaseCacheOwner does NOT
    //    falsely trigger concurrent fallback.
    {
        let _mode = ModeGuard::set(Inkling2VerifyTreeMode::Auto);
        let mut state = make_state();
        let (cmd, _rx) = sync_start(greedy_cfg("solo-with-release"));
        let (rel_tx, _rel_rx) = tokio::sync::oneshot::channel();
        state.receive(ModelCommand::from_chat(cmd));
        state.receive(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "idle-other".to_string(),
            reply: rel_tx,
        }));
        let mut deferred = false;
        state.admit_pending(&mut deferred, None);
        assert!(
            state.scheduler.has_pending_control(),
            "non-chat command behind solo Auto must not trigger concurrent fallback"
        );
        assert_eq!(
            state.scheduler.waiting_len() + state.scheduler.running_len(),
            0
        );
    }

    // 3. 2+ pending distinct-owner Auto greedy DFlash2 turns fall back to scheduled
    //    multi-lane admission (NOT exclusive!).
    {
        let _mode = ModeGuard::set(Inkling2VerifyTreeMode::Auto);
        let mut state = make_state();
        let (cmd1, _rx1) = sync_start(greedy_cfg("auto-lane-1"));
        let (cmd2, _rx2) = sync_start(greedy_cfg("auto-lane-2"));
        let (cmd3, _rx3) = streaming_start(greedy_cfg("auto-lane-3"));
        state.receive(ModelCommand::from_chat(cmd1));
        state.receive(ModelCommand::from_chat(cmd2));
        state.receive(ModelCommand::from_chat(cmd3));
        let mut deferred = false;
        state.admit_pending(&mut deferred, None);
        assert!(
            !state.scheduler.has_pending_control(),
            "concurrent Auto greedy DFlash2 turns must not enqueue exclusive barrier"
        );
        assert_eq!(
            state.scheduler.waiting_len() + state.scheduler.running_len(),
            3,
            "all 3 concurrent Auto greedy DFlash2 turns must be admitted onto scheduled lanes"
        );
    }

    // 4. Always mode STILL forces exclusive lane even with 2+ pending turns.
    {
        let _mode = ModeGuard::set(Inkling2VerifyTreeMode::Always);
        let mut state = make_state();
        let (cmd1, _rx1) = sync_start(greedy_cfg("always-lane-1"));
        let (cmd2, _rx2) = sync_start(greedy_cfg("always-lane-2"));
        assert!(
            state.chat_requires_barrier_with_concurrency(&cmd1, true),
            "Always mode must ignore concurrent fallback"
        );
        state.receive(ModelCommand::from_chat(cmd1));
        state.receive(ModelCommand::from_chat(cmd2));
        let mut deferred = false;
        state.admit_pending(&mut deferred, None);
        assert!(
            state.scheduler.has_pending_control(),
            "Always mode must stay on exclusive lane even with 2+ pending turns"
        );
        assert_eq!(
            state.scheduler.waiting_len() + state.scheduler.running_len(),
            0
        );
        assert_eq!(
            state.pending.len(),
            1,
            "second Always turn must remain queued behind the first exclusive turn"
        );

        // 5. Direct `prepare_chat` / `prepare_admitted` guard:
        //    - Auto with `allow_concurrent_speculative=false` MUST still reject.
        //    - Auto with `allow_concurrent_speculative=true` MUST accept.
        //    - Always with `allow_concurrent_speculative=true` MUST still reject.
        let arrival = state.arrival_now();
        let (always_cmd, mut always_rx) = sync_start(greedy_cfg("always-direct"));
        assert!(
            !state.prepare_chat(always_cmd, arrival, true).is_prepared(),
            "prepare_admitted must reject Always even if allow_concurrent_speculative=true"
        );
        assert!(matches!(always_rx.try_recv(), Ok(Err(_))));
    }
    {
        let _mode = ModeGuard::set(Inkling2VerifyTreeMode::Auto);
        let mut state = make_state();
        let arrival = state.arrival_now();
        let (solo_cmd, mut solo_rx) = sync_start(greedy_cfg("auto-direct-solo"));
        assert!(
            !state.prepare_chat(solo_cmd, arrival, false).is_prepared(),
            "prepare_admitted must reject leaked solo Auto turn when allow_concurrent_speculative=false"
        );
        assert!(matches!(solo_rx.try_recv(), Ok(Err(_))));

        let (conc_cmd, _conc_rx) = sync_start(greedy_cfg("auto-direct-concurrent"));
        assert!(
            state.prepare_chat(conc_cmd, arrival, true).is_prepared(),
            "prepare_admitted must admit concurrently routed Auto turn when allow_concurrent_speculative=true"
        );
    }
}

#[test]
#[cfg(target_os = "macos")]
fn inkling2_dflash2_auto_same_owner_continuation_waits_without_rejection() {
    use mlx_core::models::inkling2::dflash2::{
        Inkling2VerifyTreeMode, TEST_VERIFY_TREE_MODE_OVERRIDE,
    };
    use mlx_core::models::inkling2::model::Inkling2Inner;
    use mlx_core::models::inkling2::scheduler::tests::build_synthetic_dflash2_inner_with_window;
    use mlx_core::tokenizer::ChatMessage;

    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }

    struct ModeGuard(Option<Inkling2VerifyTreeMode>);
    impl ModeGuard {
        fn set(mode: Inkling2VerifyTreeMode) -> Self {
            let prev = TEST_VERIFY_TREE_MODE_OVERRIDE.with(|c| c.replace(Some(mode)));
            Self(prev)
        }
    }
    impl Drop for ModeGuard {
        fn drop(&mut self) {
            TEST_VERIFY_TREE_MODE_OVERRIDE.with(|c| c.set(self.0));
        }
    }

    let _mode = ModeGuard::set(Inkling2VerifyTreeMode::Auto);
    let make_state = || {
        let inner = build_synthetic_dflash2_inner_with_window(256, None, 64, 4);
        HybridSchedulerState::new(inner).expect("dflash2 scheduler")
    };
    let user_msg = |text: &str| {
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
    };
    let ar_cfg = |owner: &str| ChatConfig {
        enable_mtp: Some(false),
        reuse_cache: Some(true),
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        cache_owner_id: Some(owner.to_string()),
        ..ChatConfig::default()
    };
    let greedy_auto_cfg = |owner: &str| ChatConfig {
        enable_mtp: Some(true),
        reuse_cache: Some(true),
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        top_p: Some(1.0),
        top_k: Some(0),
        repetition_penalty: Some(1.0),
        presence_penalty: Some(0.0),
        frequency_penalty: Some(0.0),
        cache_owner_id: Some(owner.to_string()),
        ..ChatConfig::default()
    };
    let make_start = |owner: &str, text: &str, config: ChatConfig| {
        let _ = owner;
        let (reply, rx) = tokio::sync::oneshot::channel();
        let cmd = ChatCmd::SessionStart {
            messages: user_msg(text),
            config,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        (cmd, rx)
    };
    let make_continue = |text: &str, config: ChatConfig| {
        let (reply, rx) = tokio::sync::oneshot::channel();
        let cmd = ChatCmd::SessionContinue {
            messages: user_msg(text),
            config,
            reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        (cmd, rx)
    };
    let drive_until_idle = |state: &mut HybridSchedulerState<Inkling2Inner>| {
        let (_tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        for _ in 0..128 {
            if !state.scheduler.has_work()
                && state.pending.is_empty()
                && state.prepared_waiting.is_none()
                && state.held.is_empty()
            {
                break;
            }
            assert!(matches!(state.drive(&mut rx), LoopControl::Continue));
        }
        assert!(
            !state.scheduler.has_work()
                && state.pending.is_empty()
                && state.prepared_waiting.is_none()
                && state.held.is_empty(),
            "scheduler did not drain cleanly"
        );
    };

    // Case 1: Owner A has a scheduled AR turn in flight (no distinct peer), and submits a
    // same-owner full-depth greedy DFlash2 Auto continuation. `has_concurrent_chat_demand`
    // must return `false`, queueing it behind A's active turn instead of rejecting it.
    {
        let mut state = make_state();
        let (cmd_a1, mut rx_a1) = make_start("owner-a", "turn one", ar_cfg("owner-a"));
        state.receive(ModelCommand::from_chat(cmd_a1));
        let mut deferred = false;
        state.admit_pending(&mut deferred, None);
        assert_eq!(
            state.scheduler.waiting_len() + state.scheduler.running_len(),
            1,
            "owner A's scheduled AR turn must be in flight"
        );

        let (cmd_a2, mut rx_a2) = make_continue("turn two", greedy_auto_cfg("owner-a"));
        assert!(
            !state.has_concurrent_chat_demand(0, &cmd_a2),
            "in-flight turn of the same owner must NOT count as concurrent peer demand"
        );
        state.receive(ModelCommand::from_chat(cmd_a2));
        state.admit_pending(&mut deferred, None);
        assert!(
            state.scheduler.has_pending_control(),
            "solo same-owner greedy Auto continuation must queue on exclusive lane behind owner A's active turn"
        );
        assert!(
            rx_a2.try_recv().is_err(),
            "same-owner continuation must wait cleanly and never be rejected while owner A is in flight"
        );

        drive_until_idle(&mut state);
        assert!(
            matches!(rx_a1.try_recv(), Ok(Ok(_))),
            "owner A's initial AR turn must succeed"
        );
        assert!(
            matches!(rx_a2.try_recv(), Ok(Ok(_))),
            "owner A's greedy DFlash2 Auto continuation must succeed after turn 1 completes"
        );
    }

    // Case 2: Owner A has a scheduled AR turn in flight, and BOTH a same-owner greedy
    // DFlash2 Auto continuation AND a distinct peer B arrive together. Owner B must overlap
    // concurrently with A on scheduled lanes, while owner A's continuation waits cleanly
    // until A finishes (never rejected with "already has an in-flight scheduled turn").
    {
        let mut state = make_state();
        let (cmd_a1, mut rx_a1) = make_start("owner-a", "turn one", ar_cfg("owner-a"));
        state.receive(ModelCommand::from_chat(cmd_a1));
        let mut deferred = false;
        state.admit_pending(&mut deferred, None);
        assert_eq!(
            state.scheduler.waiting_len() + state.scheduler.running_len(),
            1
        );

        let (cmd_a2, mut rx_a2) = make_continue("turn two", greedy_auto_cfg("owner-a"));
        let (cmd_b, mut rx_b) = make_start("owner-b", "peer b turn", greedy_auto_cfg("owner-b"));
        state.receive(ModelCommand::from_chat(cmd_a2));
        state.receive(ModelCommand::from_chat(cmd_b));
        state.admit_pending(&mut deferred, None);

        assert!(
            !state.scheduler.has_pending_control(),
            "owner A's deferred continuation must not enqueue a control barrier blocking peer B"
        );
        assert_eq!(
            state.scheduler.waiting_len() + state.scheduler.running_len(),
            2,
            "distinct peer B must admit immediately and overlap concurrently with owner A"
        );
        assert_eq!(
            state.pending.len(),
            1,
            "owner A's continuation must stay queued while owner A's first turn is still in flight"
        );
        assert!(
            rx_a2.try_recv().is_err(),
            "owner A's continuation must NOT be rejected while owner A is in flight"
        );

        drive_until_idle(&mut state);
        assert!(
            matches!(rx_a1.try_recv(), Ok(Ok(_))),
            "owner A's initial AR turn must succeed"
        );
        assert!(
            matches!(rx_b.try_recv(), Ok(Ok(_))),
            "distinct peer B must succeed"
        );
        assert!(
            matches!(rx_a2.try_recv(), Ok(Ok(_))),
            "owner A's continuation must admit and succeed after owner A's first turn completes"
        );
    }
}

/// Serving regression test: under default `Inkling2VerifyTreeMode::Auto` (with
/// `MLX_INKLING2_SAMPLED_TREE` enabled), a streaming sampled Inkling2 DFlash2
/// turn (`owner-a`, `T=1.0`, `enable_mtp=true`) MUST stay on the multi-lane
/// scheduler so a second owner (`owner-b`) arriving mid-turn after `owner-a`
/// has already begun streaming is admitted immediately and makes progress
/// concurrently without waiting for `owner-a` to finish (zero HOL blocking).
#[test]
#[cfg(target_os = "macos")]
fn inkling2_dflash2_auto_sampled_staggered_arrival_no_mid_turn_hol_blocking() {
    use mlx_core::models::inkling2::dflash2::{
        Inkling2VerifyTreeMode, TEST_VERIFY_TREE_MODE_OVERRIDE,
    };
    use mlx_core::models::inkling2::sampled_tree::TEST_SAMPLED_TREE_OVERRIDE;
    use mlx_core::models::inkling2::scheduler::tests::build_synthetic_dflash2_inner_with_window;
    use mlx_core::tokenizer::ChatMessage;

    if !mlx_core::engine::persistence::compiled_forward_backend_available() {
        return;
    }

    struct AutoSampledGuard {
        prev_mode: Option<Inkling2VerifyTreeMode>,
        prev_sampled: Option<bool>,
    }
    impl AutoSampledGuard {
        fn enter() -> Self {
            Self {
                prev_mode: TEST_VERIFY_TREE_MODE_OVERRIDE
                    .with(|c| c.replace(Some(Inkling2VerifyTreeMode::Auto))),
                prev_sampled: TEST_SAMPLED_TREE_OVERRIDE.with(|c| c.replace(Some(true))),
            }
        }
    }
    impl Drop for AutoSampledGuard {
        fn drop(&mut self) {
            TEST_VERIFY_TREE_MODE_OVERRIDE.with(|c| c.set(self.prev_mode));
            TEST_SAMPLED_TREE_OVERRIDE.with(|c| c.set(self.prev_sampled));
        }
    }

    let _guard = AutoSampledGuard::enter();

    // Configure a 2-axis synthetic embedding + lm_head on the zero-residual backbone:
    // - Prompt terminates with `<|end_message|>` (axis 1) -> predicts `<|content_text|>`
    //   (logit ~14.6 vs 0.0) so `InklingStreamParser` opens `Content` state on token 1
    //   instead of buffering text in `MessageHeader` until turn flush.
    // - Every other token (axis 0, including `<|content_text|>` and `'a'`) -> predicts
    //   token 65 (`'a'`, logit ~14.6 vs 0.0) so `min_p = 0.05` eliminates EOS
    //   deterministically while streaming visible `'a'` deltas immediately mid-turn.
    let mut inner = build_synthetic_dflash2_inner_with_window(512, Some(65), 64, 4);
    {
        use mlx_core::array::{DType, MxArray};
        use mlx_core::models::quantized_linear::LinearProj;
        use mlx_core::nn::{Embedding, Linear};
        use mlx_core::tools::inkling::{CONTENT_TEXT, END_MESSAGE};

        let tok = inner.tokenizer.as_ref().expect("synthetic tokenizer");
        let end_msg_id = tok
            .inner()
            .token_to_id(END_MESSAGE)
            .expect("END_MESSAGE id") as usize;
        let content_text_id = tok
            .inner()
            .token_to_id(CONTENT_TEXT)
            .expect("CONTENT_TEXT id") as usize;
        let d = inner.config.hidden_size;
        let vocab = inner.config.vocab_size;

        let mut emb_vals = vec![0.0f32; vocab * d];
        for row in 0..vocab {
            if row == end_msg_id {
                emb_vals[row * d + 1] = 1.0;
            } else {
                emb_vals[row * d] = 1.0;
            }
        }
        let emb_w = MxArray::from_float32(&emb_vals, &[vocab as i64, d as i64])
            .expect("emb_w")
            .astype(DType::BFloat16)
            .expect("emb_w bf16");
        inner.embed_tokens = Embedding::from_weight(&emb_w).expect("Embedding::from_weight");

        let mut lm_vals = vec![0.0f32; vocab * d];
        lm_vals[65 * d] = 1.0;
        lm_vals[content_text_id * d + 1] = 1.0;
        let lm_w = MxArray::from_float32(&lm_vals, &[vocab as i64, d as i64])
            .expect("lm_w")
            .astype(DType::BFloat16)
            .expect("lm_w bf16");
        inner.lm_head = LinearProj::Standard(Linear::from_weights(&lm_w, None).expect("lm_head"));
        inner.lm_head_bf16_unpadded = Some(lm_w);
    }
    // Disable wall-clock `decode_share` pacing: this test verifies
    // barrier vs scheduled-lane routing, not decode-debt pacing. When it
    // is the first Inkling2 test in a CI shard process, Drive 1's cold
    // Metal shader compile inflates `decode_debt_ms` enough to defer
    // `owner-b`'s prefill past `owner-a`'s 128-token budget once Drive 2's
    // sampling kernels are already warm.
    inner.decode_share = 0.0;
    let mut state = HybridSchedulerState::new(inner).expect("dflash2 scheduler");

    let user_msg = |text: &str| {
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
    };
    let sampled_cfg = |owner: &str, max_tokens: i32| ChatConfig {
        enable_mtp: Some(true),
        max_new_tokens: Some(max_tokens),
        temperature: Some(1.0),
        top_p: Some(1.0),
        top_k: Some(0),
        min_p: Some(0.05),
        repetition_penalty: Some(1.0),
        presence_penalty: Some(0.0),
        frequency_penalty: Some(0.0),
        cache_owner_id: Some(owner.to_string()),
        ..ChatConfig::default()
    };
    let make_stream = |text: &str, config: ChatConfig| {
        let (stream_tx, rx) = mlx_core::model_thread::stream_channel(128);
        let cmd = ChatCmd::StreamSessionStart {
            messages: user_msg(text),
            config,
            stream_tx,
            cancelled: Arc::new(AtomicBool::new(false)),
        };
        (cmd, rx)
    };

    // Give owner-a enough output budget to remain active across multiple
    // concurrent 2-lane waves even when solo sampled VerifyTree emits up to
    // 16 tokens/cycle while owner-b prepares and prefills under heavy GPU load.
    let (cmd_a, mut rx_a) = make_stream("first sampled turn", sampled_cfg("owner-a", 128));
    assert!(
        !state.chat_requires_barrier_for_test(&cmd_a),
        "solo sampled Auto Inkling2 DFlash2 turn must stay on scheduled lane (no barrier)"
    );
    state.receive(ModelCommand::from_chat(cmd_a));

    let (_cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut a_tokens = 0usize;
    let mut a_done = false;
    let mut a_finish_reason: Option<String> = None;
    for _ in 0..32 {
        assert!(matches!(state.drive(&mut cmd_rx), LoopControl::Continue));
        while let Ok(item) = rx_a.try_recv() {
            let chunk = item.expect("owner-a stream chunk");
            if chunk.done {
                a_done = true;
                a_finish_reason = chunk.finish_reason;
            } else {
                a_tokens += 1;
            }
        }
        if a_tokens > 0 {
            break;
        }
    }
    assert!(
        a_tokens > 0 && !a_done,
        "owner-a must have emitted streaming tokens while still in progress (tokens={a_tokens}, done={a_done})"
    );
    assert_eq!(
        state.scheduler.running_len(),
        1,
        "owner-a must remain actively running on a scheduled lane"
    );
    assert!(
        !state.scheduler.has_pending_control(),
        "owner-a must not have queued an exclusive barrier"
    );

    // Now submit owner-b while owner-a is mid-stream.
    let (cmd_b, mut rx_b) = make_stream("staggered second turn", sampled_cfg("owner-b", 32));
    assert!(
        !state.chat_requires_barrier_for_test(&cmd_b),
        "second sampled Auto Inkling2 DFlash2 turn must also stay on scheduled lane"
    );
    state.receive(ModelCommand::from_chat(cmd_b));

    let mut b_tokens = 0usize;
    let mut b_done = false;
    let mut b_finish_reason: Option<String> = None;
    let mut saw_concurrent_running = false;
    let mut b_emitted_while_a_active = false;
    for _ in 0..256 {
        if a_done
            && b_done
            && !state.scheduler.has_work()
            && state.pending.is_empty()
            && state.prepared_waiting.is_none()
        {
            break;
        }
        assert!(matches!(state.drive(&mut cmd_rx), LoopControl::Continue));
        if !a_done && !b_done && state.scheduler.running_len() == 2 {
            saw_concurrent_running = true;
        }
        while let Ok(item) = rx_a.try_recv() {
            let chunk = item.expect("owner-a stream chunk");
            if chunk.done {
                a_done = true;
                a_finish_reason = chunk.finish_reason;
            } else {
                a_tokens += 1;
            }
        }
        while let Ok(item) = rx_b.try_recv() {
            let chunk = item.expect("owner-b stream chunk");
            if chunk.done {
                b_done = true;
                b_finish_reason = chunk.finish_reason;
            } else {
                b_tokens += 1;
                if !a_done {
                    b_emitted_while_a_active = true;
                }
            }
        }
    }

    assert!(
        saw_concurrent_running,
        "owner-a and staggered owner-b must execute concurrently on 2 scheduled lanes"
    );
    assert!(
        b_emitted_while_a_active,
        "owner-b must stream tokens while owner-a is still active (no mid-turn HOL blocking)"
    );
    assert!(a_done && b_done, "both sampled turns must finish cleanly");
    assert_eq!(a_finish_reason.as_deref(), Some("length"));
    assert_eq!(b_finish_reason.as_deref(), Some("length"));
    assert!(a_tokens > 0 && b_tokens > 0);
}

#[test]
fn inkling2_sampled_adaptive_scheduled_vs_qwen35_exclusive() {
    use std::collections::HashMap;

    use mlx_core::array::DType;
    use mlx_core::disk_tier::DiskTierOptions;
    use mlx_core::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer;
    use mlx_core::models::inkling2::config::Inkling2Config;
    use mlx_core::models::inkling2::dflash2::{
        Inkling2VerifyTreeMode, TEST_VERIFY_TREE_MODE_OVERRIDE,
    };
    use mlx_core::models::inkling2::dspark::{
        Inkling2DsparkDraftConfig, Inkling2DsparkModel, Inkling2MarkovHead,
    };
    use mlx_core::models::inkling2::kv_cache::{Inkling2PagedConfig, default_inkling2_kv_format};
    use mlx_core::models::inkling2::model::{
        Inkling2Inner, default_decode_share, next_inkling2_model_id,
    };
    use mlx_core::models::inkling2::scheduled_dspark::Inkling2ScheduledDsparkStates;
    use mlx_core::models::quantized_linear::LinearProj;
    use mlx_core::models::qwen3_5::config::Qwen3_5Config;
    use mlx_core::models::qwen3_5::dflash2::tiny_dflash2_model_with_block;
    use mlx_core::nn::{Embedding, Linear, RoPE};
    use mlx_core::transformer::Activations;
    use mlx_paged_attn::CacheRecency;

    if mlx_core::test_support::paged_prefill_unsupported(
        "inkling2_sampled_adaptive_scheduled_vs_qwen35_exclusive",
    ) {
        return;
    }

    struct AutoModeGuard(Option<Inkling2VerifyTreeMode>);
    impl Drop for AutoModeGuard {
        fn drop(&mut self) {
            TEST_VERIFY_TREE_MODE_OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _auto_mode = AutoModeGuard(
        TEST_VERIFY_TREE_MODE_OVERRIDE.with(|c| c.replace(Some(Inkling2VerifyTreeMode::Auto))),
    );

    let make_inkling2 = |with_dflash2: bool, with_dspark: bool| {
        let d = 256usize;
        let vocab = 64usize;
        let unpadded_vocab = 60usize;
        let rank = 16usize;
        let emb_w = MxArray::zeros(&[vocab as i64, d as i64], Some(DType::BFloat16)).unwrap();
        let lm_w = MxArray::zeros(&[vocab as i64, d as i64], Some(DType::BFloat16)).unwrap();
        let out_q = MxArray::zeros(&[1, d as i64], Some(DType::Float32)).unwrap();
        let dflash2 = with_dflash2.then(|| {
            let draft_target = Qwen3_5Config {
                rope_scaling: None,
                qwen35_gguf_gdn_layout: None,
                kv_format: None,
                vocab_size: vocab as i32,
                hidden_size: d as i32,
                num_layers: 4,
                num_heads: 2,
                num_kv_heads: 1,
                intermediate_size: 512,
                rms_norm_eps: 1e-6,
                head_dim: 128,
                tie_word_embeddings: false,
                attention_bias: false,
                max_position_embeddings: 256,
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
            tiny_dflash2_model_with_block(&draft_target, 7).expect("tiny DFlash2 draft")
        });
        let dspark = with_dspark.then(|| Inkling2DsparkModel {
            config: Inkling2DsparkDraftConfig {
                hidden_size: d,
                intermediate_size: d,
                num_hidden_layers: 1,
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 128,
                rope_theta: 1_000_000.0,
                rms_norm_eps: 1e-6,
                vocab_size: vocab,
                unpadded_vocab_size: unpadded_vocab,
                block_size: 8,
                target_layer_ids: vec![0, 1],
                markov_rank: rank,
                sliding_window: 64,
                sliding_window_pattern: vec![true],
                final_logit_softcapping: 30.0,
                max_position_embeddings: 256,
            },
            layers: Vec::new(),
            output_norm: MxArray::ones(&[d as i64], Some(DType::Float32)).unwrap(),
            mask_embd: MxArray::zeros(&[1, d as i64], Some(DType::BFloat16)).unwrap(),
            fuse_alpha: vec![vec![0.5, 0.5], vec![0.5, 0.5]],
            markov_head: Inkling2MarkovHead {
                markov_rank: rank,
                dflare_norm: MxArray::ones(&[d as i64], Some(DType::Float32)).unwrap(),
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
                    &[(2 * d) as i64, (3 * rank) as i64],
                    Some(DType::BFloat16),
                )
                .unwrap(),
                fold_weight_q8: None,
                fold_weight_t: None,
                fold_bias: MxArray::zeros(&[1, vocab as i64], Some(DType::BFloat16)).unwrap(),
                one_scalar: MxArray::scalar_float(1.0).unwrap(),
            },
            rope: RoPE::new(128, Some(false), Some(1_000_000.0), Some(1.0)),
        });
        let mut inner = Inkling2Inner {
            config: Inkling2Config {
                model_type: "inkling2".to_string(),
                hidden_size: d,
                num_hidden_layers: 2,
                num_physical_layers: Some(2),
                num_attention_heads: 2,
                num_key_value_heads: 1,
                head_dim: 128,
                value_head_dim: None,
                vocab_size: vocab,
                padded_vocab_size: Some(vocab),
                unpadded_vocab_size: Some(unpadded_vocab),
                rms_norm_eps: 1e-6,
                max_position_embeddings: 256,
                sliding_window: 64,
                sliding_window_pattern: vec![true, false],
                local_layer_ids: vec![0],
                sconv_kernel_size: 4,
                n_layers_per_attn_res_block: 2,
                d_rel: 16,
                rel_extent: 64,
                qk_l2_clip_threshold: 16.0,
                rel_l2_clip_threshold: 8.0,
                log_scaling_n_floor: 4,
                log_scaling_alpha: 0.25,
                num_experts: 4,
                num_experts_per_tok: 2,
                moe_intermediate_size: Some(64),
                intermediate_size: Some(64),
                route_scale: 1.0,
                mlp_gate_softcap: 15.0,
                mlp_up_softcap: 15.0,
                final_logit_softcapping: 30.0,
                loop_config: None,
                vision_config: None,
                dspark_config: None,
                eos_token_id: 2,
                pad_token_id: 0,
                gate_up_interleaved: false,
            },
            embed_tokens: Embedding::from_weight(&emb_w).unwrap(),
            embed_norm: MxArray::ones(&[d as i64], Some(DType::Float32)).unwrap(),
            layers: Vec::new(),
            output_res_query_t: out_q.transpose(None).unwrap(),
            output_res_query: out_q,
            output_norm: MxArray::ones(&[d as i64], Some(DType::Float32)).unwrap(),
            lm_head: LinearProj::Standard(Linear::from_weights(&lm_w, None).unwrap()),
            lm_head_bf16_unpadded: None,
            vision_encoder: None,
            tokenizer: Some(tiny_qwen_tokenizer()),
            dspark,
            dflash2,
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
            cuda_kv_format: mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat::Bf16,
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
        };
        inner
            .enable_paged(Inkling2PagedConfig {
                kv_format: default_inkling2_kv_format(),
                block_size: 32,
                max_model_len: 128,
                max_chunk: 64,
                max_concurrent_sequences: 4,
                gpu_memory_mb: None,
            })
            .expect("enable_paged");
        inner
    };

    // 1. Inkling2 (Bundled DSpark: `dflash2=None, dspark=Some`): `mtp_adaptive_depth=true` +
    //    sampled temperature must stay on multi-lane scheduled verifier.
    let inkling2_dspark = make_inkling2(false, true);
    assert!(inkling2_dspark.supports_adaptive_scheduled_speculation());
    assert!(inkling2_dspark.supports_sampled_adaptive_scheduled_speculation());
    let mut inkling_state =
        HybridSchedulerState::new(inkling2_dspark).expect("inkling2 dspark scheduler");

    // 2. Inkling2 (DFlash2: `dflash2=Some`): scheduled DFlash2 does not run `AdaptiveDraftDepth`
    //    EMA, so `supports_sampled_adaptive_scheduled_speculation() == false` (even when `dspark`
    //    is also populated); explicit `mtp_adaptive_depth=true` sampled turns stay exclusive on
    //    the whole-turn break-even policy, while default `mtp_adaptive_depth=None` resolves
    //    `false` and stays scheduled.
    let inkling2_dflash2 = make_inkling2(true, false);
    assert!(inkling2_dflash2.supports_adaptive_scheduled_speculation());
    assert!(!inkling2_dflash2.supports_sampled_adaptive_scheduled_speculation());
    assert!(
        !make_inkling2(true, true).supports_sampled_adaptive_scheduled_speculation(),
        "DFlash2 takes precedence over Bundled DSpark and must not advertise sampled adaptive scheduled speculation"
    );
    let mut inkling_dflash2_state =
        HybridSchedulerState::new(inkling2_dflash2).expect("inkling2 dflash2 scheduler");

    // 3. Qwen3.5 (DFlash2): `supports_sampled_adaptive_scheduled_speculation() == false`,
    //    so sampled + `mtp_adaptive_depth=true` MUST remain on the exclusive lane.
    let qwen35 = mlx_core::models::qwen3_5::dflash2_decode::paged_dflash2_tests::tiny_paged_int8_dflash_inner(
        0xDFA5_3506,
    );
    assert!(!qwen35.supports_sampled_adaptive_scheduled_speculation());
    let mut qwen_state = HybridSchedulerState::new(qwen35).expect("qwen35 scheduler");

    let make_admitted =
        |plan: TurnPlan,
         config: ChatConfig,
         params: mlx_core::engine::params::ChatParams,
         thinking: mlx_core::engine::backend::ThinkingSetup| {
            admitted_paged_turn_for_test(
                tiny_qwen_tokenizer(),
                2,
                engine::backend::ThinkEndResolution {
                    think_end_id: None,
                    think_end_str: None,
                    thinking_end: Arc::from(Vec::new()),
                    think_end_extra_ids: Vec::new(),
                    think_open_id: None,
                },
                config,
                params,
                thinking,
                false,
                vec![1, 2, 3, 4],
                Vec::new(),
                Vec::new(),
                Vec::new(),
                plan,
                None,
                None,
            )
        };

    for temperature in [Some(0.8), Some(1.0), None] {
        // Bundled DSpark resolves `mtp_adaptive_depth = true` by default when `mtp_depth` is None.
        let cfg = ChatConfig {
            enable_mtp: Some(true),
            temperature,
            max_new_tokens: Some(16),
            cache_owner_id: Some("sampled-adaptive".to_string()),
            ..ChatConfig::default()
        };
        let explicit_adaptive_cfg = ChatConfig {
            mtp_adaptive_depth: Some(true),
            ..cfg.clone()
        };
        let inkling_params = inkling_state.inner.resolve_params(&cfg);
        assert!(
            inkling_params.mtp_adaptive_depth,
            "Bundled DSpark with mtp_depth=None must resolve mtp_adaptive_depth=true"
        );
        let df2_default_params = inkling_dflash2_state.inner.resolve_params(&cfg);
        assert!(
            !df2_default_params.mtp_adaptive_depth,
            "Inkling2 DFlash2 with mtp_adaptive_depth=None must resolve mtp_adaptive_depth=false"
        );
        let df2_adaptive_params = inkling_dflash2_state
            .inner
            .resolve_params(&explicit_adaptive_cfg);
        assert!(
            df2_adaptive_params.mtp_adaptive_depth,
            "Inkling2 DFlash2 with explicit mtp_adaptive_depth=Some(true) must preserve true"
        );
        let mut qwen_params = qwen_state.inner.resolve_params(&cfg);
        qwen_params.mtp_adaptive_depth = true;

        for streaming in [false, true] {
            let (cmd, _keep): (ChatCmd, Box<dyn std::any::Any>) = if streaming {
                let (c, rx) = streaming_start(cfg.clone());
                (c, Box::new(rx))
            } else {
                let (c, rx) = sync_start(cfg.clone());
                (c, Box::new(rx))
            };
            let (explicit_cmd, _keep_explicit): (ChatCmd, Box<dyn std::any::Any>) = if streaming {
                let (c, rx) = streaming_start(explicit_adaptive_cfg.clone());
                (c, Box::new(rx))
            } else {
                let (c, rx) = sync_start(explicit_adaptive_cfg.clone());
                (c, Box::new(rx))
            };

            // (a) Inkling2 Bundled DSpark: sampled + adaptive stays scheduled.
            assert!(
                !inkling_state.adaptive_requires_exclusive_lane(&inkling_params, streaming),
                "Inkling2 Bundled DSpark sampled adaptive (temp={temperature:?}, streaming={streaming}) must stay scheduled"
            );
            assert!(
                !inkling_state.chat_requires_barrier_for_test(&cmd),
                "Inkling2 Bundled DSpark sampled adaptive (temp={temperature:?}, streaming={streaming}) must not require barrier"
            );
            assert!(
                !inkling_state.chat_requires_barrier_for_test(&explicit_cmd),
                "Inkling2 Bundled DSpark explicit mtp_adaptive_depth=true sampled (temp={temperature:?}, streaming={streaming}) must not require barrier"
            );
            let inkling_plan = TurnPlan::resolve(
                inkling_state.inner.execution_plan(),
                TurnRequest {
                    is_delta: false,
                    input_media: MediaCapabilities::NONE,
                    context_media: MediaCapabilities::NONE,
                    speculative_requested: true,
                    streaming,
                },
            );
            let inkling_thinking = inkling_state.inner.thinking_setup(&cfg);
            let inkling_admitted = make_admitted(
                inkling_plan,
                cfg.clone(),
                inkling_params.clone(),
                inkling_thinking,
            );
            let (ink_tx, _ink_rx) = tokio::sync::oneshot::channel();
            let (ink_stx, _ink_srx) = mlx_core::model_thread::stream_channel(4);
            let ink_seq = inkling_state.next_seq_id;
            inkling_state.next_seq_id = inkling_state.next_seq_id.saturating_add(1);
            let ink_owner = format!("ink-{temperature:?}-{streaming}");
            inkling_state
                .owner_sequences
                .insert(ink_owner.clone(), ink_seq);
            let ink_prepared = inkling_state.prepare_admitted(
                inkling_admitted,
                TurnRoute {
                    response: if streaming {
                        ScheduledReply::Stream(ink_stx)
                    } else {
                        ScheduledReply::Sync(ink_tx)
                    },
                    cancelled: Arc::new(AtomicBool::new(false)),
                    owner_id: ink_owner.clone(),
                    seq_id: ink_seq,
                    newly_assigned: true,
                    arrival: inkling_state.arrival_now(),
                    extra_breaks: Vec::new(),
                    allow_concurrent_speculative: false,
                },
            );
            assert!(
                ink_prepared.is_some(),
                "Inkling2 Bundled DSpark sampled adaptive (temp={temperature:?}, streaming={streaming}) must be admitted by prepare_admitted"
            );
            inkling_state.owner_sequences.remove(&ink_owner);
            inkling_state.owner_states.remove(&ink_owner);

            // (b) Inkling2 DFlash2 + default `mtp_adaptive_depth=None` (resolves `false`):
            //     stays on the multi-lane scheduler under default `Auto` mode (zero mid-turn
            //     HOL blocking), only routing to exclusive VerifyTree under explicit `Always`.
            assert!(
                !inkling_dflash2_state
                    .adaptive_requires_exclusive_lane(&df2_default_params, streaming),
                "Inkling2 DFlash2 sampled default mtp_adaptive_depth=None (temp={temperature:?}, streaming={streaming}) must stay scheduled"
            );
            assert!(
                !inkling_dflash2_state.chat_requires_barrier_with_concurrency(&cmd, true),
                "Inkling2 DFlash2 sampled default mtp_adaptive_depth=None (temp={temperature:?}, streaming={streaming}) must stay scheduled under concurrent demand"
            );
            assert!(
                !inkling_dflash2_state.chat_requires_barrier_for_test(&cmd),
                "Inkling2 DFlash2 sampled default mtp_adaptive_depth=None (temp={temperature:?}, streaming={streaming}) must stay scheduled under default Auto mode"
            );
            let df2_plan = TurnPlan::resolve(
                inkling_dflash2_state.inner.execution_plan(),
                TurnRequest {
                    is_delta: false,
                    input_media: MediaCapabilities::NONE,
                    context_media: MediaCapabilities::NONE,
                    speculative_requested: true,
                    streaming,
                },
            );
            let df2_default_admitted = make_admitted(
                df2_plan,
                cfg.clone(),
                df2_default_params.clone(),
                inkling_dflash2_state.inner.thinking_setup(&cfg),
            );
            let (df2_d_tx, _df2_d_rx) = tokio::sync::oneshot::channel();
            let (df2_d_stx, _df2_d_srx) = mlx_core::model_thread::stream_channel(4);
            let df2_d_seq = inkling_dflash2_state.next_seq_id;
            inkling_dflash2_state.next_seq_id = inkling_dflash2_state.next_seq_id.saturating_add(1);
            let df2_d_owner = format!("ink-df2-def-{temperature:?}-{streaming}");
            inkling_dflash2_state
                .owner_sequences
                .insert(df2_d_owner.clone(), df2_d_seq);
            let df2_d_prepared = inkling_dflash2_state.prepare_admitted(
                df2_default_admitted,
                TurnRoute {
                    response: if streaming {
                        ScheduledReply::Stream(df2_d_stx)
                    } else {
                        ScheduledReply::Sync(df2_d_tx)
                    },
                    cancelled: Arc::new(AtomicBool::new(false)),
                    owner_id: df2_d_owner.clone(),
                    seq_id: df2_d_seq,
                    newly_assigned: true,
                    arrival: inkling_dflash2_state.arrival_now(),
                    extra_breaks: Vec::new(),
                    allow_concurrent_speculative: false,
                },
            );
            assert!(
                df2_d_prepared.is_some(),
                "Inkling2 DFlash2 sampled default (temp={temperature:?}, streaming={streaming}) must be admitted by prepare_admitted"
            );
            inkling_dflash2_state.owner_sequences.remove(&df2_d_owner);
            inkling_dflash2_state.owner_states.remove(&df2_d_owner);

            // (c) Inkling2 DFlash2 + explicit `mtp_adaptive_depth=Some(true)`: exclusive.
            assert!(
                inkling_dflash2_state
                    .adaptive_requires_exclusive_lane(&df2_adaptive_params, streaming),
                "Inkling2 DFlash2 sampled explicit mtp_adaptive_depth=true (temp={temperature:?}, streaming={streaming}) must remain exclusive"
            );
            assert!(
                inkling_dflash2_state.chat_requires_barrier_for_test(&explicit_cmd),
                "Inkling2 DFlash2 sampled explicit mtp_adaptive_depth=true (temp={temperature:?}, streaming={streaming}) must require barrier"
            );
            let df2_adaptive_admitted = make_admitted(
                df2_plan,
                explicit_adaptive_cfg.clone(),
                df2_adaptive_params.clone(),
                inkling_dflash2_state
                    .inner
                    .thinking_setup(&explicit_adaptive_cfg),
            );
            let (df2_a_tx, _df2_a_rx) = tokio::sync::oneshot::channel();
            let (df2_a_stx, _df2_a_srx) = mlx_core::model_thread::stream_channel(4);
            let df2_a_seq = inkling_dflash2_state.next_seq_id;
            inkling_dflash2_state.next_seq_id = inkling_dflash2_state.next_seq_id.saturating_add(1);
            let df2_a_owner = format!("ink-df2-adap-{temperature:?}-{streaming}");
            inkling_dflash2_state
                .owner_sequences
                .insert(df2_a_owner.clone(), df2_a_seq);
            let df2_a_prepared = inkling_dflash2_state.prepare_admitted(
                df2_adaptive_admitted,
                TurnRoute {
                    response: if streaming {
                        ScheduledReply::Stream(df2_a_stx)
                    } else {
                        ScheduledReply::Sync(df2_a_tx)
                    },
                    cancelled: Arc::new(AtomicBool::new(false)),
                    owner_id: df2_a_owner.clone(),
                    seq_id: df2_a_seq,
                    newly_assigned: true,
                    arrival: inkling_dflash2_state.arrival_now(),
                    extra_breaks: Vec::new(),
                    allow_concurrent_speculative: false,
                },
            );
            assert!(
                df2_a_prepared.is_none(),
                "Inkling2 DFlash2 sampled explicit mtp_adaptive_depth=true (temp={temperature:?}, streaming={streaming}) must be rejected by prepare_admitted"
            );

            // (d) Qwen3.5 (DFlash2): sampled + adaptive must remain exclusive.
            assert!(
                qwen_state.adaptive_requires_exclusive_lane(&qwen_params, streaming),
                "Qwen3.5 sampled adaptive (temp={temperature:?}, streaming={streaming}) must remain exclusive"
            );
            let qwen_plan = TurnPlan::resolve(
                qwen_state.inner.execution_plan(),
                TurnRequest {
                    is_delta: false,
                    input_media: MediaCapabilities::NONE,
                    context_media: MediaCapabilities::NONE,
                    speculative_requested: true,
                    streaming,
                },
            );
            let qwen_thinking = qwen_state.inner.thinking_setup(&cfg);
            let qwen_admitted =
                make_admitted(qwen_plan, cfg.clone(), qwen_params.clone(), qwen_thinking);
            let (q_tx, _q_rx) = tokio::sync::oneshot::channel();
            let (q_stx, _q_srx) = mlx_core::model_thread::stream_channel(4);
            let q_seq = qwen_state.next_seq_id;
            qwen_state.next_seq_id = qwen_state.next_seq_id.saturating_add(1);
            let q_owner = format!("qwen-{temperature:?}-{streaming}");
            qwen_state.owner_sequences.insert(q_owner.clone(), q_seq);
            let qwen_prepared = qwen_state.prepare_admitted(
                qwen_admitted,
                TurnRoute {
                    response: if streaming {
                        ScheduledReply::Stream(q_stx)
                    } else {
                        ScheduledReply::Sync(q_tx)
                    },
                    cancelled: Arc::new(AtomicBool::new(false)),
                    owner_id: q_owner.clone(),
                    seq_id: q_seq,
                    newly_assigned: true,
                    arrival: qwen_state.arrival_now(),
                    extra_breaks: Vec::new(),
                    allow_concurrent_speculative: false,
                },
            );
            assert!(
                qwen_prepared.is_none(),
                "Qwen3.5 sampled adaptive (temp={temperature:?}, streaming={streaming}) must be rejected by prepare_admitted"
            );
        }
    }
}

#[test]
fn recurrent_slot_eviction_skips_history_only_owners() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("history-only".into(), 1);
    for seq in 2..=9u32 {
        state.owner_sequences.insert(format!("resident-{seq}"), seq);
        state
            .inner
            .activate_scheduled_recurrent(seq)
            .expect("park the previous resident and activate the next");
    }
    assert!(!state.inner.can_activate_scheduled_recurrent(10));

    assert!(state.ensure_recurrent_slot(10));
    assert!(
        !state.inner.has_scheduled_recurrent(2),
        "the oldest actual idle resident is evicted"
    );
    for seq in 3..=9u32 {
        assert!(state.inner.has_scheduled_recurrent(seq));
    }
    assert!(state.inner.can_activate_scheduled_recurrent(10));
}

#[test]
fn memory_denial_reclaims_idle_parked_row_unit_cap_would_keep() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("history-only".into(), 3);
    state.owner_sequences.insert("parked".into(), 1);
    state
        .inner
        .activate_scheduled_recurrent(1)
        .expect("activate parked owner");
    state
        .inner
        .park_active_scheduled_recurrent()
        .expect("park seq 1");
    if let Some(adapter) = state.inner.paged_adapter_mut() {
        adapter
            .begin_request(1)
            .expect("parked owner can hold a keep-live request slot");
        assert!(adapter.block_table_for(1).is_some());
    }

    assert!(state.inner.has_scheduled_recurrent(1));
    assert!(
        state.ensure_recurrent_slot(2),
        "one parked idle row does not fill the eight-unit cap"
    );
    assert!(
        state.inner.has_scheduled_recurrent(1),
        "unit-cap eviction must not fire with a single parked owner"
    );
    assert_eq!(state.idle_recurrent_victim(2), Some(1));
    assert_ne!(
        state.idle_recurrent_victim(2),
        Some(3),
        "history-only owners are not reclaim victims"
    );

    assert!(
        state.reclaim_one_idle_scheduled(2).expect("cache release"),
        "memory-denial reclaim must evict the idle parked row"
    );
    assert!(
        !state.inner.has_scheduled_recurrent(1),
        "reclaim drops the parked GDN/Mamba row"
    );
    assert!(
        state
            .inner
            .paged_adapter()
            .and_then(|adapter| adapter.block_table_for(1))
            .is_none(),
        "reclaim unpins keep-live KV so published full blocks become evictable"
    );
    assert!(state.inner.can_activate_scheduled_recurrent(2));
    assert!(!state.inner.has_scheduled_recurrent(3));
}

#[test]
fn reclaiming_parked_recurrent_admits_usable_pool_reservation() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("parked".into(), 1);
    state
        .inner
        .activate_scheduled_recurrent(1)
        .expect("activate parked owner");
    state
        .inner
        .park_active_scheduled_recurrent()
        .expect("park seq 1");

    let rec = state.inner.recurrent_state_bytes();
    assert!(rec > 0, "tiny Qwen3.5 fixture must have GDN state");
    assert_eq!(state.inner.scheduled_recurrent_bytes(), rec);
    // Qwen3.5 unit constructors leave the paged adapter unbuilt; size a
    // synthetic pool the same way admit does: KV at usable tokens after
    // one recurrent row.
    let block_size = 16u32;
    let bytes_per_block = 1024u64;
    let rec_tokens = rec
        .div_ceil(bytes_per_block)
        .saturating_mul(u64::from(block_size))
        .min(u64::from(u32::MAX)) as u32;
    let pool_tokens = rec_tokens.saturating_add(256);
    let usable = pool_tokens_after_recurrent(pool_tokens, block_size, bytes_per_block, rec);
    let reservation_blocks = usable.div_ceil(block_size);
    let total_blocks = pool_tokens / block_size;
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks,
            free_blocks: total_blocks,
            reclaimable_blocks: 0,
            allocated_blocks: 0,
        },
        max_total_blocks: total_blocks,
        bytes_per_block,
    };
    assert!(reservation_fits_empty_pool(
        reservation_blocks,
        total_blocks,
        bytes_per_block,
        rec,
    ));

    let telemetry = engine::scheduler::MemoryTelemetry {
        capacity_bytes: u64::from(total_blocks).saturating_mul(bytes_per_block),
        free_bytes: u64::from(total_blocks).saturating_mul(bytes_per_block),
        reclaimable_bytes: 0,
    };
    assert!(
        !memory_admission_decision_for_test(
            telemetry,
            0,
            reservation_blocks,
            bytes_per_block,
            rec,
            rec,
            false,
            0.0,
        )
        .admitted,
        "parked row plus candidate overflows a usable-pool KV reservation"
    );

    let outcome = state
        .try_reserve_reclaiming_idle(2, reservation_blocks, rec, 0, snapshot)
        .expect("reserve after reclaim");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Admitted),
        "idle reclaim must admit, not defer: {outcome:?}"
    );
    assert!(!state.inner.has_scheduled_recurrent(1));
    assert!(
        memory_admission_decision_for_test(
            telemetry,
            0,
            reservation_blocks,
            bytes_per_block,
            state.inner.scheduled_recurrent_bytes(),
            rec,
            false,
            0.0,
        )
        .admitted
    );
}

#[test]
fn idle_memory_denial_without_idle_victims_rejects() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    assert!(state.idle_recurrent_victim(2).is_none());
    assert!(!state.scheduler.has_live_turns());
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 100,
            free_blocks: 0,
            reclaimable_blocks: 0,
            allocated_blocks: 100,
        },
        max_total_blocks: 100,
        bytes_per_block: 4096,
    };
    let outcome = state
        .try_reserve_reclaiming_idle(2, 10, 1, 0, snapshot)
        .expect("no snapshot refresh");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Reject { total_blocks: 100 }),
        "idle scheduler must hard-error, not spin in prepared_waiting: {outcome:?}"
    );
}

/// Off-pool state admission: a candidate above the whole budget errors
/// instead of deferring behind rows no reclaim can free enough of, and a
/// queued turn's unmaterialized reservation counts like held state.
/// MUTATION: compare the candidate with `>=` in `scheduled_state_fit`; the
/// exact-budget row below reports `Never` and its assertion fails.
/// MUTATION: drop `outstanding_bytes` from the sum; `(20, 21)` reports
/// `Fits` and its assertion fails.
#[test]
fn scheduled_state_fit_orders_fits_reclaim_and_never() {
    assert_eq!(
        scheduled_state_fit(None, u64::MAX, u64::MAX),
        ScheduledStateFit::Fits
    );
    let capacity = Some(ScheduledStateCapacity {
        budget: 100,
        held: 60,
    });
    assert_eq!(
        scheduled_state_fit(capacity, 0, 40),
        ScheduledStateFit::Fits
    );
    assert_eq!(
        scheduled_state_fit(capacity, 0, 41),
        ScheduledStateFit::AfterReclaim
    );
    assert_eq!(
        scheduled_state_fit(capacity, 0, 100),
        ScheduledStateFit::AfterReclaim
    );
    assert_eq!(
        scheduled_state_fit(capacity, 0, 101),
        ScheduledStateFit::Never
    );
    assert_eq!(
        scheduled_state_fit(capacity, 20, 20),
        ScheduledStateFit::Fits
    );
    assert_eq!(
        scheduled_state_fit(capacity, 20, 21),
        ScheduledStateFit::AfterReclaim
    );
    assert_eq!(
        scheduled_state_fit(capacity, 20, 100),
        ScheduledStateFit::AfterReclaim
    );
}

#[test]
fn reclaim_without_idle_victim_returns_ok_false() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    assert!(state.idle_memory_victim(2).is_none());
    let progress = state
        .reclaim_one_idle_scheduled(2)
        .expect("no victim does not release cache");
    assert!(!progress, "no idle victim is not reclaim progress");
}

#[test]
fn idle_reclaim_makes_no_progress_while_same_victim_eligible() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("parked".into(), 1);
    state
        .inner
        .activate_scheduled_recurrent(1)
        .expect("activate parked owner");
    state
        .inner
        .park_active_scheduled_recurrent()
        .expect("park seq 1");
    assert_eq!(state.idle_memory_victim(2), Some(1));
    assert!(
        !state.idle_reclaim_made_progress(2, 1),
        "same victim still eligible is no progress"
    );
    state.inner.release_scheduled_recurrent_for(1);
    assert!(
        state.idle_memory_victim(2).is_none(),
        "rec release drops the Qwen3.5 victim"
    );
    assert!(
        state.idle_reclaim_made_progress(2, 1),
        "cleared victim is progress"
    );
}

#[test]
fn reclaim_propagates_cache_release_error() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("parked".into(), 1);
    state
        .inner
        .activate_scheduled_recurrent(1)
        .expect("activate parked owner");
    state
        .inner
        .park_active_scheduled_recurrent()
        .expect("park seq 1");
    let error = state
        .reclaim_one_idle_scheduled_with(2, |_inner, victim| {
            assert_eq!(victim, 1);
            Err(Error::from_reason("injected cache release failure"))
        })
        .expect_err("cache release Err must propagate");
    assert_eq!(error.reason, "injected cache release failure");
}

#[test]
fn try_reserve_propagates_cache_release_error() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("parked".into(), 1);
    state
        .inner
        .activate_scheduled_recurrent(1)
        .expect("activate parked owner");
    state
        .inner
        .park_active_scheduled_recurrent()
        .expect("park seq 1");
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 100,
            free_blocks: 0,
            reclaimable_blocks: 0,
            allocated_blocks: 100,
        },
        max_total_blocks: 100,
        bytes_per_block: 4096,
    };
    let error = state
        .try_reserve_reclaiming_idle_with(2, 10, 1, 0, snapshot, |_inner, victim| {
            assert_eq!(victim, 1);
            Err(Error::from_reason("injected cache release failure"))
        })
        .expect_err("deny + failed unpin must not spin");
    assert_eq!(error.reason, "injected cache release failure");
}

#[test]
fn continuation_credits_keep_live_blocks_against_reservation() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    assert!(state.idle_recurrent_victim(2).is_none());
    assert!(state.idle_memory_victim(2).is_none());
    assert!(!state.scheduler.has_live_turns());
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 100,
            free_blocks: 40,
            reclaimable_blocks: 0,
            allocated_blocks: 60,
        },
        max_total_blocks: 100,
        bytes_per_block: 4096,
    };
    let reservation_blocks = 70u32;
    let already_materialized = 60u32;
    assert!(reservation_fits_empty_pool(
        reservation_blocks,
        snapshot.blocks.total_blocks,
        snapshot.bytes_per_block,
        0,
    ));
    let without_credit = state
        .try_reserve_reclaiming_idle(2, reservation_blocks, 0, 0, snapshot)
        .expect("no snapshot refresh");
    assert!(
        matches!(
            without_credit,
            MemoryReserveOutcome::Reject { total_blocks: 100 }
        ),
        "70 vs free 40 without keep-live credit must Reject: {without_credit:?}"
    );
    let charge = reservation_blocks.saturating_sub(already_materialized);
    assert_eq!(charge, 10);
    let with_credit = state
        .try_reserve_reclaiming_idle(2, charge, 0, 0, snapshot)
        .expect("no snapshot refresh");
    assert!(
        matches!(with_credit, MemoryReserveOutcome::Admitted),
        "charge 10 vs free 40 must admit: {with_credit:?}"
    );
}

#[test]
fn grow_needed_blocks_measures_max_fitting_shortfall() {
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 40,
            free_blocks: 10,
            reclaimable_blocks: 5,
            allocated_blocks: 25,
        },
        max_total_blocks: 100,
        bytes_per_block: 4096,
    };
    assert_eq!(
        grow_needed_blocks(&snapshot, 70, 0, 0),
        Some(55),
        "70 reserved - (10 free + 5 reclaimable) = 55 blocks to grow"
    );
    // No existing state: the byte formula matches the block formula.
    // Zero shortfall means the reservation fits current free +
    // reclaimable bytes, so there is nothing to grow for.
    assert_eq!(grow_needed_blocks(&snapshot, 15, 0, 0), None);
    // A pool already at its max cannot grow.
    let at_max = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 100,
            free_blocks: 10,
            reclaimable_blocks: 0,
            allocated_blocks: 90,
        },
        max_total_blocks: 100,
        bytes_per_block: 4096,
    };
    assert_eq!(grow_needed_blocks(&at_max, 60, 0, 0), None);
    // Above the max ceiling, admission must hard-error, not grow.
    assert_eq!(grow_needed_blocks(&snapshot, 101, 0, 0), None);
    // Candidate recurrent state can push the reservation past the max.
    assert_eq!(grow_needed_blocks(&snapshot, 70, 400_000, 0), None);
}

#[test]
fn grow_needed_blocks_covers_state_byte_overflow() {
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 40,
            free_blocks: 15,
            reclaimable_blocks: 0,
            allocated_blocks: 25,
        },
        max_total_blocks: 100,
        bytes_per_block: 4096,
    };
    // Blocks fit free exactly, but the candidate GDN state overflows the
    // shared byte budget: grow ceil(10_000 / 4096) = 3 blocks.
    assert_eq!(grow_needed_blocks(&snapshot, 15, 10_000, 0), Some(3));
    // Already-scheduled state charges the same budget.
    assert_eq!(grow_needed_blocks(&snapshot, 15, 5_000, 5_000), Some(3));
    // Positive block shortfall plus state: the grow must cover the byte
    // sum, not just the block count. 20*4096 + 10_000 - 15*4096 =
    // 30_480 bytes -> ceil = 8 blocks (block-only math would say 5).
    let needed = grow_needed_blocks(&snapshot, 20, 10_000, 0);
    assert_eq!(needed, Some(8));
    assert!(
        u64::from(needed.expect("grow blocks")) * 4096 >= 30_480,
        "grown blocks must cover the full byte shortfall"
    );
    // Recurrent state alone can push a block-fitting reservation past
    // the max-pool ceiling: hard-error, no grow.
    let fits_max_blocks = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 40,
            free_blocks: 15,
            reclaimable_blocks: 0,
            allocated_blocks: 25,
        },
        max_total_blocks: 100,
        bytes_per_block: 4096,
    };
    assert_eq!(
        grow_needed_blocks(&fits_max_blocks, 50, 300_000, 0),
        None,
        "50 blocks fit the 100-block max, but +300_000 state bytes do not"
    );
}

/// Real adapter over a 4-block pool with a 16-block max so a scheduler
/// grow is observable. Panics without Metal; callers must skip first.
fn tiny_growable_paged_adapter() -> PagedKVCacheAdapter {
    tiny_paged_adapter_with(Arc::new(mlx_paged_attn::CacheRecency::new()), 4, 16)
}

/// Real adapter over an `initial`-block pool growing to `max` blocks of
/// 16 tokens, its allocator on `recency`.
fn tiny_paged_adapter_with(
    recency: Arc<mlx_paged_attn::CacheRecency>,
    initial: u32,
    max: u32,
) -> PagedKVCacheAdapter {
    let cfg = mlx_paged_attn::PagedAttentionConfig {
        block_size: 16,
        num_kv_heads: 1,
        head_size: 128,
        num_layers: 1,
        gpu_memory_mb: 256,
        max_seq_len: Some(512),
        max_batch_size: Some(32),
    };
    let pool = mlx_paged_attn::LayerKVPool::new(
        cfg,
        initial,
        max,
        mlx_paged_attn::metal::MetalDtype::BFloat16,
    )
    .expect("growable test LayerKVPool");
    let allocator = Arc::new(std::sync::Mutex::new(
        mlx_paged_attn::BlockAllocator::with_recency(initial, max, 16, recency),
    ));
    PagedKVCacheAdapter::new(allocator, Arc::new(pool), 16).expect("growable test adapter")
}

/// Nemotron-backed scheduler whose paged adapter is the growable
/// fixture (4 live blocks, 16 max) plus its real cache snapshot.
/// Returns `None` to skip when Metal is unavailable.
fn growable_scheduler_state()
-> Option<(HybridSchedulerState<NemotronHInner>, SchedulerCacheSnapshot)> {
    let mut inner = match NemotronHInner::new(tiny_nemotron_paged_config()) {
        Ok(inner) => inner,
        Err(_) => {
            eprintln!("skipping grow-path scheduler test: inner failed");
            return None;
        }
    };
    if inner.paged_adapter().is_none() {
        eprintln!("skipping grow-path scheduler test: Metal unavailable");
        return None;
    }
    inner.paged_adapter = Some(tiny_growable_paged_adapter());
    let state = HybridSchedulerState::new(inner).expect("construct nemotron scheduler");
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("scheduler snapshot")
        .expect("paged adapter present");
    Some((state, snapshot))
}

#[test]
fn no_live_turns_reservation_grows_pool_once_and_admits() {
    let Some((mut state, snapshot)) = growable_scheduler_state() else {
        return;
    };
    assert_eq!(snapshot.blocks.total_blocks, 4);
    assert_eq!(snapshot.blocks.free_blocks, 4);
    assert_eq!(snapshot.max_total_blocks, 16);
    assert!(!state.scheduler.has_live_turns());
    assert!(state.idle_memory_victim(2).is_none());
    // Force the headroom probe to pass so the one-shot grow outcome
    // does not depend on the live Metal budget.
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    let charge = snapshot.blocks.free_blocks + 1;
    let outcome = state
        .try_reserve_reclaiming_idle(2, charge, 0, 0, snapshot)
        .expect("grow + re-reserve");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Admitted),
        "a max-fitting reservation above free+reclaimable must grow and admit: {outcome:?}"
    );
    let grown = state
        .inner
        .scheduler_cache_snapshot()
        .expect("post-grow snapshot")
        .expect("paged adapter present");
    assert_eq!(
        grown.blocks.total_blocks, 8,
        "grow target min(16, max(2*4, 4+1)) is 8 blocks"
    );
}

#[test]
fn state_overflow_reservation_grows_pool_and_admits() {
    let Some((mut state, snapshot)) = growable_scheduler_state() else {
        return;
    };
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    let bytes_per_block = snapshot.bytes_per_block;
    // The reservation blocks fit current free exactly; only the
    // candidate recurrent state overflows the shared byte budget.
    let reservation_blocks = snapshot.blocks.free_blocks;
    let candidate_state_bytes = u64::from(snapshot.blocks.free_blocks) * bytes_per_block + 1;
    let outcome = state
        .try_reserve_reclaiming_idle(2, reservation_blocks, candidate_state_bytes, 0, snapshot)
        .expect("grow + re-reserve");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Admitted),
        "a state-byte overflow within the max pool must grow and admit: {outcome:?}"
    );
    let grown = state
        .inner
        .scheduler_cache_snapshot()
        .expect("post-grow snapshot")
        .expect("paged adapter present");
    let needed = candidate_state_bytes.div_ceil(bytes_per_block) as u32;
    assert_eq!(
        grown.blocks.total_blocks,
        4 + needed,
        "grow target min(16, max(2*4, 4+{needed})) covers blocks plus state"
    );
}

#[test]
fn declined_grow_preserves_no_live_turns_reject() {
    let Some((mut state, snapshot)) = growable_scheduler_state() else {
        return;
    };
    // Probe caps the pool below the shortfall target: try_grow_pool
    // declines. (One below the DOUBLING target is partial headroom and
    // grows — the decline edge only fires below current + needed.)
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(|requested| {
            let _ = requested;
            Ok(4)
        })));
    let charge = snapshot.blocks.free_blocks + 1;
    let outcome = state
        .try_reserve_reclaiming_idle(2, charge, 0, 0, snapshot)
        .expect("declined grow keeps Reject");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Reject { total_blocks: 4 }),
        "a declined grow must keep the Reject path naming current counts: {outcome:?}"
    );
    assert_eq!(
        state
            .inner
            .scheduler_cache_snapshot()
            .expect("post-decline snapshot")
            .expect("paged adapter present")
            .blocks
            .total_blocks,
        4,
        "a declined grow must not grow the pool"
    );
}

#[test]
fn partial_headroom_grows_to_selected_and_admits() {
    let Some((mut state, snapshot)) = growable_scheduler_state() else {
        return;
    };
    // A 7-block ceiling caps the 4 -> 8 doubling target at 7: above the
    // shortfall (current 4 + needed 1 = 5), below the target. The
    // re-probe of 7 fits, so the grow must land at 7, not decline.
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(|requested| Ok(requested.min(7)))));
    let charge = snapshot.blocks.free_blocks + 1;
    let outcome = state
        .try_reserve_reclaiming_idle(2, charge, 0, 0, snapshot)
        .expect("partial grow + re-reserve");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Admitted),
        "a partial-headroom grow covering the shortfall must admit: {outcome:?}"
    );
    assert_eq!(
        state
            .inner
            .scheduler_cache_snapshot()
            .expect("post-grow snapshot")
            .expect("paged adapter present")
            .blocks
            .total_blocks,
        7,
        "the grow must land at the probe-selected 7 blocks"
    );
}

#[test]
fn above_max_reservation_rejects_without_grow() {
    let Some((mut state, snapshot)) = growable_scheduler_state() else {
        return;
    };
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    let outcome = state
        .try_reserve_reclaiming_idle(2, 17, 0, 0, snapshot)
        .expect("above-max Reject");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Reject { total_blocks: 4 }),
        "a reservation above the max pool must Reject, not grow: {outcome:?}"
    );
    assert_eq!(
        state
            .inner
            .scheduler_cache_snapshot()
            .expect("post-reject snapshot")
            .expect("paged adapter present")
            .blocks
            .total_blocks,
        4,
        "an above-max reservation must not grow the pool"
    );
}

/// Qwen3.5 dense scheduler over the growable fixture (4 live blocks, 16
/// max). Returns `None` to skip when Metal is unavailable.
fn growable_qwen35_state() -> Option<(HybridSchedulerState<Qwen35Inner>, SchedulerCacheSnapshot)> {
    let mut inner = match Qwen35Inner::new(tiny_config()) {
        Ok(inner) => inner,
        Err(_) => {
            eprintln!("skipping Qwen3.5 grow-path scheduler test: inner failed");
            return None;
        }
    };
    if !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        eprintln!("skipping Qwen3.5 grow-path scheduler test: Metal unavailable");
        return None;
    }
    inner.paged_adapter = Some(tiny_paged_adapter_with(
        Arc::clone(&inner.cache_recency),
        4,
        16,
    ));
    let state = HybridSchedulerState::new(inner).expect("construct Qwen3.5 scheduler");
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("scheduler snapshot")
        .expect("paged adapter present");
    Some((state, snapshot))
}

/// An omitted budget on the M3 Pro pool window (78,464) books its 1,000
/// prompt tokens plus one block, not the whole window.
/// Mutation: `scheduled_booking` ignores `on_demand` → red (4904 ≠ 64).
#[test]
fn on_demand_booking_charges_the_prompt_not_the_window() {
    let window = 78_464;
    let (blocks, booked) = scheduled_booking(true, 1_000, window - 1_000, 16);
    assert_eq!((blocks, booked), (64, 1_024));
    assert_eq!(
        scheduled_booking(false, 1_000, window - 1_000, 16),
        (4_904, 78_463)
    );
    assert_eq!(scheduled_booking(true, 1_000, 0, 16), (63, 1_000));
    assert_eq!(scheduled_booking(true, 1_000, 1, 16), (63, 1_000));
}

/// Mutation: the dense (or MoE) override returns `false` → red.
#[test]
fn qwen35_families_clamp_scheduled_output_to_the_rest_of_the_window() {
    let dense = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let moe = Qwen35MoeInner::new_moe(tiny_moe_config()).expect("construct tiny MoE model");
    assert!(dense.scheduler_output_budget_is_rest_of_window());
    assert!(moe.scheduler_output_budget_is_rest_of_window());
    if let Ok(nemotron) = NemotronHInner::new(tiny_nemotron_paged_config()) {
        assert!(!nemotron.scheduler_output_budget_is_rest_of_window());
    }
}

/// The window an AR scheduled turn of `state` clamps on.
fn scheduled_ar_window<B: HybridSchedulerBackend>(state: &HybridSchedulerState<B>) -> u32 {
    let block_size = state.inner.scheduler_block_size().expect("block size");
    scheduled_turn_context(
        u32::try_from(state.inner.max_position_embeddings()).expect("trained window"),
        state.scheduled_turn_window(block_size, false),
        scheduler_per_seq_context_override(),
    )
}

/// Admission's budget for a Qwen3.5 scheduled turn is the rest of the
/// window and a prompt that fills it is refused; a family without that
/// rule keeps `window - prompt + 1`.
/// Mutation: pass `false` for the backend's rule in
/// `scheduled_output_budget` → red (window - 48 + 1 ≠ window - 48).
#[test]
fn scheduled_admission_budget_follows_the_family_rule() {
    let Some((state, _)) = growable_qwen35_state() else {
        return;
    };
    let block_size = state.inner.scheduler_block_size().expect("block size");
    let window = scheduled_ar_window(&state);
    assert!(window > 48);
    assert_eq!(
        state.scheduled_output_budget(48, u32::MAX, block_size, false),
        Ok(window - 48)
    );
    let full = state
        .scheduled_output_budget(window, 1, block_size, false)
        .unwrap_err();
    assert!(full.starts_with("context_length_exceeded:"), "{full}");

    let Ok(nemotron) = NemotronHInner::new(tiny_nemotron_paged_config()) else {
        return;
    };
    if nemotron.paged_adapter.is_none() {
        return;
    }
    let state = HybridSchedulerState::new(nemotron).expect("construct nemotron scheduler");
    let block_size = state.inner.scheduler_block_size().expect("block size");
    let window = scheduled_ar_window(&state);
    assert_eq!(
        state.scheduled_output_budget(48, u32::MAX, block_size, false),
        Ok(window - 48 + 1)
    );
    assert_eq!(
        state.scheduled_output_budget(window, 1, block_size, false),
        Ok(1)
    );
}

/// Mutation: the dense override returns `false` → red.
#[test]
fn qwen35_families_book_kv_on_demand() {
    let dense = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let moe = Qwen35MoeInner::new_moe(tiny_moe_config()).expect("construct tiny MoE model");
    assert!(dense.scheduler_books_on_demand());
    assert!(moe.scheduler_books_on_demand());
    if let Ok(nemotron) = NemotronHInner::new(tiny_nemotron_paged_config()) {
        assert!(!nemotron.scheduler_books_on_demand());
    }
}

/// With live turns an on-demand reservation grows the runway pool before
/// it defers; a whole-turn family still defers.
/// Mutation: drop the live-turn grow → red (Defer). Mutation: drop the
/// `scheduler_books_on_demand` gate on it → the Nemotron twin is red.
#[test]
fn live_turn_reservation_grows_the_runway_pool_before_deferring() {
    let Some((mut state, snapshot)) = growable_qwen35_state() else {
        return;
    };
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    let charge = snapshot.blocks.free_blocks + 1;
    let outcome = state
        .try_reserve_with_policy(
            2,
            charge,
            0,
            0,
            snapshot,
            true,
            <Qwen35Inner as HybridSchedulerBackend>::release_scheduled_cache,
        )
        .expect("grow + re-reserve");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Admitted),
        "an on-demand reservation must grow the runway beside live turns: {outcome:?}"
    );
    assert_eq!(
        state
            .inner
            .scheduler_cache_snapshot()
            .expect("snapshot")
            .expect("adapter")
            .blocks
            .total_blocks,
        8
    );

    let Some((mut state, snapshot)) = growable_scheduler_state() else {
        return;
    };
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    let outcome = state
        .try_reserve_with_policy(
            2,
            snapshot.blocks.free_blocks + 1,
            0,
            0,
            snapshot,
            true,
            <NemotronHInner as HybridSchedulerBackend>::release_scheduled_cache,
        )
        .expect("defer");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Defer),
        "a whole-turn family must keep deferring beside live turns: {outcome:?}"
    );
}

/// Reserves one block more than is free for turn 2 while turn 1 is live
/// in the scheduler and holds pool blocks. Returns the outcome, the pool
/// size after it, and whether turn 1's block table is unchanged.
#[cfg(target_os = "macos")]
fn reserve_beside_a_live_turn<B: HybridSchedulerBackend>(
    mut state: HybridSchedulerState<B>,
) -> (MemoryReserveOutcome, u32, bool) {
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    let prompt: Vec<u32> = (0..40).map(|token| token % 16).collect();
    let live = super::speculative::tests::request(
        &mut state.inner,
        1,
        prompt,
        false,
        Arc::new(AtomicBool::new(false)),
    );
    let materialized = state.inner.scheduler_materialized_blocks(1);
    assert!(materialized > 0, "the live turn holds pool blocks");
    let live_blocks = |state: &HybridSchedulerState<B>| {
        state
            .inner
            .paged_adapter()
            .and_then(|adapter| adapter.block_table_for(1))
            .map(|table| table.block_ids())
    };
    let before = live_blocks(&state);
    state
        .scheduler
        .enqueue_turn(live.with_block_reservation(materialized + 1, materialized, 16))
        .expect("enqueue the live turn");
    assert!(state.scheduler.has_live_turns());
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    assert_eq!(snapshot.blocks.total_blocks, 4);
    let outcome = state
        .try_reserve_reclaiming_idle(2, snapshot.blocks.free_blocks + 1, 0, 0, snapshot)
        .expect("reserve beside the live turn");
    let total = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter")
        .blocks
        .total_blocks;
    (outcome, total, live_blocks(&state) == before)
}

/// A second turn arrives while the first is live on the runway pool: the
/// on-demand family grows the pool and admits it, with the watermark on
/// and the live turn's blocks kept; a whole-turn family still defers.
/// Mutation: drop the live-turn grow in `try_reserve_with_policy` → red
/// (Defer). Mutation: drop its `scheduler_books_on_demand` gate → red
/// (the Nemotron turn is admitted).
#[cfg(target_os = "macos")]
#[test]
fn second_turn_admits_beside_a_live_turn_by_growing_the_runway_pool() {
    let Some((state, _)) = growable_qwen35_state() else {
        return;
    };
    let (outcome, total, kept) = reserve_beside_a_live_turn(state);
    assert!(
        matches!(outcome, MemoryReserveOutcome::Admitted),
        "the runway pool must grow for a turn beside a live one: {outcome:?}"
    );
    assert!(total > 4, "pool stayed at {total} blocks");
    assert!(kept, "the grow moved the live turn's blocks");

    let Some((state, _)) = growable_scheduler_state() else {
        return;
    };
    let (outcome, total, kept) = reserve_beside_a_live_turn(state);
    assert!(
        matches!(outcome, MemoryReserveOutcome::Defer),
        "a whole-turn family must defer beside a live turn: {outcome:?}"
    );
    assert_eq!(total, 4);
    assert!(kept);
}

#[cfg(target_os = "macos")]
type GrowProbe = Arc<dyn Fn(u32) -> std::result::Result<u32, String> + Send + Sync>;

/// Reserves one block more than is free for turn 2 while idle owner 1
/// holds two pool blocks and no turn is live, the pool's grow probe
/// answering `probe`. Returns the outcome and whether owner 1 still
/// holds its block table.
#[cfg(target_os = "macos")]
fn reserve_beside_an_idle_owner<B: HybridSchedulerBackend>(
    state: &mut HybridSchedulerState<B>,
    probe: GrowProbe,
) -> (MemoryReserveOutcome, bool) {
    state.owner_sequences.insert("idle".into(), 1);
    let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
    adapter.set_grow_headroom_probe_override(Some(probe));
    adapter.begin_request(1).expect("begin idle request");
    adapter
        .allocate_suffix_blocks_for(1, 32)
        .expect("idle owner holds two blocks");
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    assert!(!state.scheduler.has_live_turns());
    let outcome = state
        .try_reserve_reclaiming_idle(2, snapshot.blocks.free_blocks + 1, 0, 0, snapshot)
        .expect("reserve beside the idle owner");
    let kept = state
        .inner
        .paged_adapter()
        .and_then(|adapter| adapter.block_table_for(1))
        .is_some();
    (outcome, kept)
}

/// Below its max the runway pool grows for a new turn before an idle
/// owner's cache is reclaimed, as Splash allocates a KV extent before it
/// reclaims; a whole-turn family keeps reclaiming first.
/// Mutation: drop the grow before `reclaim_one_idle_scheduled_with` in
/// `try_reserve_with_policy` → red (the idle owner's table is released).
/// Mutation: drop its `scheduler_books_on_demand` gate → red (the
/// Nemotron owner keeps its table).
#[cfg(target_os = "macos")]
#[test]
fn admission_grows_the_runway_pool_before_reclaiming_an_idle_owner() {
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    let (outcome, kept) = reserve_beside_an_idle_owner(&mut state, Arc::new(Ok));
    assert!(
        matches!(outcome, MemoryReserveOutcome::Admitted),
        "{outcome:?}"
    );
    assert!(kept, "the idle owner's cache was reclaimed before a grow");

    let Some((mut state, _)) = growable_scheduler_state() else {
        return;
    };
    let (outcome, kept) = reserve_beside_an_idle_owner(&mut state, Arc::new(Ok));
    assert!(
        matches!(outcome, MemoryReserveOutcome::Admitted),
        "{outcome:?}"
    );
    assert!(!kept, "a whole-turn family must reclaim before it grows");
}

/// An idle same-owner non-continue turn whose reservation exceeds free
/// blocks projects its own stale block table during planning (never
/// destroying it before commit), so the pool grows by at most 1 extent
/// instead of multi-extent jumping; an oversized turn above
/// `max_total_blocks` is rejected without destroying the prior session.
/// Mutation: skip same-owner projection (`can_release_own_stale = false`) ->
/// pool grows multiple extents (`total == 20`) instead of 1 extent (`12`).
#[cfg(target_os = "macos")]
#[test]
fn same_owner_non_continue_turn_does_not_grow_multi_extent() {
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    let adapter = tiny_paged_adapter_with(Arc::clone(&state.inner.cache_recency), 10, 30);
    state.inner.paged_adapter = Some(adapter);
    let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
    adapter.set_extent_growth(2);
    adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    // Idle seq 1 holds 9 blocks, leaving 1 free block (total = 10, extent = 2).
    adapter.begin_request(1).expect("begin idle owner");
    adapter
        .allocate_suffix_blocks_for(1, 9 * 16)
        .expect("allocate 9 blocks");
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    assert_eq!(snapshot.blocks.total_blocks, 10);
    assert_eq!(snapshot.blocks.free_blocks, 1);

    // Oversized turn (31 > max 30) must NOT release seq 1's prior session.
    let rejected = state
        .try_reserve_reclaiming_idle_for_admission(1, 31, 0, 0, snapshot, true, 0, None, None)
        .expect("oversized reject");
    assert!(matches!(
        rejected.outcome,
        MemoryReserveOutcome::Reject { .. }
    ));
    assert!(!rejected.release_own_stale);
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "oversized rejected turn must never destroy prior session"
    );

    // Non-continue turn on same seq 1 needing 11 blocks (shortfall = 1 after
    // projecting own 9 stale blocks) grows ONLY 1 extent (10 -> 12), NOT 10 -> 20,
    // and leaves seq 1's live table intact until commit.
    let plan = state
        .try_reserve_reclaiming_idle_for_admission(1, 11, 0, 0, snapshot, true, 0, None, None)
        .expect("same-owner replace");
    assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
    assert!(
        plan.release_own_stale,
        "admission relied on seq 1's own stale blocks and must release them at commit"
    );
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "zero-destruction planning must keep seq 1's table intact until commit"
    );
    let total = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter")
        .blocks
        .total_blocks;
    assert_eq!(
        total, 12,
        "same-owner replace should grow 1 extent (10 -> 12), not multi-extent ({total})"
    );
}

/// Helper for Legacy-policy (`!ledger`) `admit_prepared` tests over a real
/// `NemotronHInner` backend.
#[cfg(target_os = "macos")]
fn prepared_nemotron_turn(
    state: &mut HybridSchedulerState<NemotronHInner>,
    seq_id: SeqId,
    prompt: Vec<u32>,
) -> (
    Box<PreparedTurn>,
    tokio::sync::oneshot::Receiver<Result<ChatResult>>,
) {
    use mlx_core::models::gemma4::dspark_decode::tests::{tiny_qwen_tokenizer, tiny_turn_config};
    let config = tiny_turn_config(None, 20);
    let params = state.inner.resolve_params(&config);
    let thinking = state.inner.thinking_setup(&config);
    let prompt_tokens = prompt.len() as u32;
    let owner_id = format!("owner-{seq_id}");
    state.owner_sequences.insert(owner_id.clone(), seq_id);
    let (reply, result) = tokio::sync::oneshot::channel();
    let prepared = PreparedTurn::new_for_test(
        admitted_paged_turn_for_test(
            tiny_qwen_tokenizer(),
            999,
            engine::backend::ThinkEndResolution {
                think_end_id: None,
                think_end_str: None,
                thinking_end: Arc::from(Vec::new()),
                think_end_extra_ids: Vec::new(),
                think_open_id: None,
            },
            config,
            params,
            thinking,
            false,
            prompt,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            engine::plan::TurnPlan {
                is_delta: false,
                input_media: engine::plan::MediaCapabilities::NONE,
                context_media: engine::plan::MediaCapabilities::NONE,
                use_paged_attention: true,
                decoder: engine::plan::DecoderPlan::Autoregressive,
            },
            None,
            None,
        ),
        ScheduledReply::Sync(reply),
        Arc::new(AtomicBool::new(false)),
        owner_id,
        seq_id,
        prompt_tokens.div_ceil(16),
        16,
        state.inner.recurrent_state_bytes(),
        prompt_tokens + 19,
    );
    (Box::new(prepared), result)
}

/// Seed an idle live-continuable `NemotronHInner` session on `seq_id = 1`
/// holding `orig_tokens` (9 blocks) with `1 + state_blocks` free blocks so
/// a 10-block live continuation fits without growing while an 11-block
/// non-continue replacement needs a 1-block grow.
#[cfg(target_os = "macos")]
fn seed_legacy_live_owner_session(
    orig_tokens: &[u32],
) -> Option<(HybridSchedulerState<NemotronHInner>, u32, Vec<u32>)> {
    let (mut state, _) = growable_scheduler_state()?;
    assert_eq!(state.judge_policy(), JudgePolicy::Legacy);
    // Probe recurrent state byte overhead against the tiny adapter's block size.
    state
        .inner
        .activate_scheduled_recurrent(1)
        .expect("activate recurrent row for seq 1");
    state
        .inner
        .park_active_scheduled_recurrent()
        .expect("park recurrent row for seq 1");
    let bpb = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter")
        .bytes_per_block
        .max(1);
    let state_blocks = state.inner.scheduled_recurrent_bytes().div_ceil(bpb) as u32;
    let initial = 10 + state_blocks;
    state.inner.paged_adapter = Some(tiny_paged_adapter_with(
        Arc::new(mlx_paged_attn::CacheRecency::new()),
        initial,
        initial + 20,
    ));
    let orig_block_ids: Vec<u32> = {
        let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
        adapter.set_extent_growth(2);
        adapter.begin_request(1).expect("begin owner session");
        let _ = adapter
            .find_cached_prefix(&[], &[], 0, false)
            .expect("prefix lookup");
        adapter
            .allocate_suffix_blocks(orig_tokens.len() as u32)
            .expect("allocate 9 blocks");
        adapter
            .record_tokens(orig_tokens)
            .expect("record original session tokens");
        adapter
            .finalize_turn_keep_live(&[], 0)
            .expect("keep live session");
        adapter
            .block_table_for(1)
            .expect("live table")
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect()
    };
    state.owner_sequences.insert("owner-1".into(), 1);
    state
        .owner_states
        .insert("owner-1".into(), orig_tokens.to_vec());
    Some((state, initial, orig_block_ids))
}

/// A rejected replacement turn whose pool grow is refused must leave the
/// owner's live KV table intact so a later continuation of the original
/// session still succeeds without cold-prefilling; when growth is allowed,
/// the replacement commits, releases the stale table, and grows only 1 extent.
#[cfg(target_os = "macos")]
#[test]
fn refused_replacement_grow_preserves_owners_live_kv_table_for_continuation() {
    let orig_tokens: Vec<u32> = (10..10 + 9 * 16).collect();
    let Some((mut state, initial, orig_block_ids)) = seed_legacy_live_owner_session(&orig_tokens)
    else {
        return;
    };
    assert_eq!(orig_block_ids.len(), 9);
    {
        let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
        // Refuse any growth past the current pool.
        adapter.set_grow_headroom_probe_override(Some(Arc::new(move |_| Ok(initial))));
        assert!(
            adapter.is_live_for_continue_for(1),
            "original session must be live-continuable"
        );
    }

    // Submit a non-continue replacement turn on seq 1 needing 11 blocks (> 10).
    // Pool growth is refused -> admission rejects WITHOUT destroying seq 1's table.
    let replacement_tokens: Vec<u32> = (500..500 + 11 * 16).collect();
    let (mut replace_prepared, mut replace_rx) =
        prepared_nemotron_turn(&mut state, 1, replacement_tokens.clone());
    replace_prepared.reservation_blocks = 11;
    replace_prepared.admitted.params.reuse_cache = false;
    assert!(matches!(state.admit_prepared(replace_prepared), Ok(None)));
    let err = replace_rx
        .try_recv()
        .expect("replacement reply")
        .expect_err("refused grow must reject replacement");
    assert!(
        err.reason.contains("context_length_exceeded"),
        "unexpected rejection error: {}",
        err.reason
    );
    {
        let adapter = state.inner.paged_adapter().unwrap();
        let surviving_ids: Vec<u32> = adapter
            .block_table_for(1)
            .expect("refused replacement grow must preserve seq 1's live KV table")
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(surviving_ids, orig_block_ids);
        assert!(adapter.is_live_for_continue_for(1));
        assert_eq!(adapter.request_tokens_for(1), Some(orig_tokens.as_slice()));
        assert_eq!(adapter.block_capacity(), initial);
    }

    // Subsequent continuation of the original session (9 live blocks + 1 new block = 10)
    // must succeed and reuse the entire preserved live prefix.
    let mut continued_tokens = orig_tokens.clone();
    continued_tokens.extend(900..916);
    let (mut cont_prepared, _cont_rx) = prepared_nemotron_turn(&mut state, 1, continued_tokens);
    cont_prepared.reservation_blocks = 10;
    cont_prepared.admitted.plan.is_delta = true;
    cont_prepared.admitted.params.reuse_cache = true;
    let cont_turn = state
        .admit_prepared(cont_prepared)
        .ok()
        .flatten()
        .expect("continuation after refused replacement must be admitted");
    assert_eq!(
        cont_turn.payload.prefix.effective_cached_prefix_len(),
        orig_tokens.len(),
        "continuation must reuse the preserved live prefix"
    );
    let cont_ids: Vec<u32> = state
        .inner
        .paged_adapter()
        .unwrap()
        .block_table_for(1)
        .expect("continued live table")
        .blocks()
        .iter()
        .take(orig_block_ids.len())
        .map(|b| b.block_id)
        .collect();
    assert_eq!(cont_ids, orig_block_ids);

    // When pool growth IS allowed, committing the 11-block replacement through
    // `admit_prepared` releases seq 1's old 9-block table at commit and grows
    // only 1 extent (initial -> initial + 2).
    let Some((mut state2, initial2, _)) = seed_legacy_live_owner_session(&orig_tokens) else {
        return;
    };
    state2
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    let (mut commit_prepared, _commit_rx) =
        prepared_nemotron_turn(&mut state2, 1, replacement_tokens);
    commit_prepared.reservation_blocks = 11;
    commit_prepared.admitted.params.reuse_cache = false;
    let commit_turn = state2
        .admit_prepared(commit_prepared)
        .ok()
        .flatten()
        .expect("replacement with grow headroom must commit");
    assert_eq!(commit_turn.payload.prefix.effective_cached_prefix_len(), 0);
    assert_eq!(
        state2.inner.paged_adapter().unwrap().block_capacity(),
        initial2 + 2,
        "committed replacement should grow only 1 extent ({initial2} -> {})",
        initial2 + 2
    );
}

/// A replacement turn cancelled after reservation/pool growth but before
/// the final cancellation check must preserve the owner's live KV table so
/// a subsequent continuation succeeds.
#[cfg(target_os = "macos")]
#[test]
fn cancelled_replacement_after_reservation_preserves_owners_live_kv_table() {
    let orig_tokens: Vec<u32> = (10..10 + 9 * 16).collect();
    let Some((mut state, _initial, orig_block_ids)) = seed_legacy_live_owner_session(&orig_tokens)
    else {
        return;
    };

    let replacement_tokens: Vec<u32> = (500..500 + 11 * 16).collect();
    let (mut replace_prepared, mut replace_rx) =
        prepared_nemotron_turn(&mut state, 1, replacement_tokens);
    replace_prepared.reservation_blocks = 11;
    replace_prepared.admitted.params.reuse_cache = false;
    let cancel_on_grow = Arc::clone(&replace_prepared.cancelled);
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(Arc::new(move |target| {
            // Flip cancellation during reservation/grow so the final
            // post-reservation cancellation check rejects the replacement.
            cancel_on_grow.store(true, Ordering::Relaxed);
            Ok(target)
        })));

    assert!(matches!(state.admit_prepared(replace_prepared), Ok(None)));
    let err = replace_rx
        .try_recv()
        .expect("cancelled replacement reply")
        .expect_err("cancelled replacement must error");
    assert_eq!(err.reason, engine::session::CHAT_SESSION_CANCELLED);
    {
        let adapter = state.inner.paged_adapter().unwrap();
        let surviving_ids: Vec<u32> = adapter
            .block_table_for(1)
            .expect("cancelled replacement must preserve seq 1's live KV table")
            .blocks()
            .iter()
            .map(|b| b.block_id)
            .collect();
        assert_eq!(surviving_ids, orig_block_ids);
        assert!(adapter.is_live_for_continue_for(1));
        assert_eq!(adapter.request_tokens_for(1), Some(orig_tokens.as_slice()));
    }

    let mut continued_tokens = orig_tokens.clone();
    continued_tokens.extend(900..916);
    let (mut cont_prepared, _cont_rx) = prepared_nemotron_turn(&mut state, 1, continued_tokens);
    cont_prepared.reservation_blocks = 10;
    cont_prepared.admitted.plan.is_delta = true;
    cont_prepared.admitted.params.reuse_cache = true;
    let cont_turn = state
        .admit_prepared(cont_prepared)
        .ok()
        .flatten()
        .expect("continuation after cancelled replacement must be admitted");
    assert_eq!(
        cont_turn.payload.prefix.effective_cached_prefix_len(),
        orig_tokens.len(),
        "continuation must reuse the preserved live prefix"
    );
}

/// Zero-destruction projection separates `seq_id`'s uncached (`newly_free`)
/// vs prefix-cached (`newly_cache_only`) blocks and reconciles
/// `newly_cache_only` against `stored_credit`, so shared prefix blocks are
/// never double-counted as free capacity.
#[cfg(target_os = "macos")]
#[test]
fn same_owner_cached_prefix_projection_does_not_double_count_stored_credit() {
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    state.inner.paged_adapter = Some(tiny_paged_adapter_with(
        Arc::clone(&state.inner.cache_recency),
        10,
        30,
    ));
    // 8 full cached blocks + 8 partial tokens (9 blocks total: 8 cached, 1 uncached).
    let held_tokens: Vec<u32> = (10..10 + 8 * 16 + 8).collect();
    {
        let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
        adapter.set_extent_growth(2);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(|_| Ok(10))));
        adapter.begin_request(1).expect("begin owner");
        let _ = adapter
            .find_cached_prefix(&[], &[], 0, false)
            .expect("prefix lookup");
        adapter
            .allocate_suffix_blocks(held_tokens.len() as u32)
            .expect("allocate 9 blocks");
        adapter
            .record_tokens(&held_tokens)
            .expect("record 8 full + 1 partial blocks");
        adapter
            .finalize_turn_keep_live(&[], 0)
            .expect("register 8 full blocks in prefix cache");
        assert_eq!(adapter.releasable_block_counts_of(&[1]), (1, 8));
    }
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    assert_eq!(snapshot.blocks.total_blocks, 10);
    assert_eq!(snapshot.blocks.free_blocks, 1);
    assert_eq!(snapshot.blocks.reclaimable_blocks, 0);

    // Replacement turn needs 12 total blocks with stored_credit = 8 (charge = 4).
    // Net releasable gain = 1 uncached + (8 cached - 8 stored_credit) = 1 ->
    // effective available = 10 < 12 -> shortfall = 2. With grow refused, MUST
    // reject (not falsely admit via double-counting) and preserve seq 1's table.
    let rejected = state
        .try_reserve_reclaiming_idle_for_admission(1, 4, 0, 0, snapshot, true, 8, None, None)
        .expect("refused grow reject");
    assert!(matches!(
        rejected.outcome,
        MemoryReserveOutcome::Reject { total_blocks: 10 }
    ));
    assert!(!rejected.release_own_stale);
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_some()
    );

    // Allowing growth grows ONLY 1 extent (10 -> 12, free = 3 < charge = 4),
    // admits with `release_own_stale = true`, and keeps seq 1's table intact until commit.
    state
        .inner
        .paged_adapter_mut()
        .unwrap()
        .set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    let plan = state
        .try_reserve_reclaiming_idle_for_admission(1, 4, 0, 0, snapshot, true, 8, None, None)
        .expect("admit with 1-extent grow");
    assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
    assert!(plan.release_own_stale);
    assert_eq!(state.inner.paged_adapter().unwrap().block_capacity(), 12);
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_some()
    );
}

/// Codex R6 F2 regression: on a capped KV pool where Owner A (being
/// replaced by a new `Start`) and Idle Owner B share prefix blocks such
/// that releasing either alone is insufficient, projecting their combined
/// release jointly against the original snapshot must count the shared
/// blocks so the replacement admits cleanly at the pool ceiling (and still
/// reconciles `stored_credit` once so an unfulfillable turn never double-
/// counts or wipes the idle peer).
#[cfg(target_os = "macos")]
#[test]
fn joint_own_stale_and_idle_peer_shared_prefix_projection_admits_at_pool_ceiling() {
    let setup_shared_pool = |max_total_blocks: u32| {
        let (mut state, _) = growable_qwen35_state()?;
        state.inner.paged_adapter = Some(tiny_paged_adapter_with(
            Arc::clone(&state.inner.cache_recency),
            12,
            max_total_blocks,
        ));
        state.owner_sequences.insert("owner-a".into(), 1);
        state.owner_sequences.insert("owner-b".into(), 2);
        // 8 full cached shared prefix blocks (128 tokens) + 1 unique partial
        // uncached block per owner = 10 allocated blocks, 2 free, 0 reclaimable.
        let shared_prefix: Vec<u32> = (100..100 + 8 * 16).collect();
        let tail_a: Vec<u32> = (1000..1000 + 12).collect();
        let tail_b: Vec<u32> = (2000..2000 + 12).collect();
        {
            let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
            adapter.set_extent_growth(2);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(|_| Ok(12))));

            // Owner A allocates 8 shared blocks + 1 unique partial uncached block.
            adapter.begin_request(1).expect("begin owner A");
            let _ = adapter
                .find_cached_prefix(&[], &[], 0, false)
                .expect("prefix lookup A");
            adapter
                .allocate_suffix_blocks((shared_prefix.len() + tail_a.len()) as u32)
                .expect("allocate 9 blocks for A");
            adapter
                .record_tokens(&shared_prefix)
                .expect("record 8 shared prefix blocks for A");
            adapter
                .record_tokens(&tail_a)
                .expect("record 1 unique tail block for A");
            adapter
                .finalize_turn_keep_live(&[], 0)
                .expect("publish 8 shared blocks from A");

            // Idle Owner B shares the exact 8 cached blocks + 1 unique partial uncached block.
            adapter.begin_request(2).expect("begin owner B");
            let hit = adapter
                .find_cached_prefix(&shared_prefix, &[], 0, false)
                .expect("prefix lookup B");
            assert_eq!(hit.cached_token_count as usize, shared_prefix.len());
            adapter
                .allocate_suffix_blocks(tail_b.len() as u32)
                .expect("allocate 1 unique block for B");
            adapter
                .record_tokens(&tail_b)
                .expect("record 1 unique tail block for B");
            adapter
                .finalize_turn_keep_live(&[], 0)
                .expect("keep B live as idle peer");

            // Separately each releases only its 1 unique block; jointly
            // releasing both also frees all 8 shared cached blocks!
            assert_eq!(adapter.releasable_block_counts_of(&[1]), (1, 0));
            assert_eq!(adapter.releasable_block_counts_of(&[2]), (1, 0));
            assert_eq!(adapter.releasable_block_counts_of(&[1, 2]), (2, 8));
        }
        let snapshot = state
            .inner
            .scheduler_cache_snapshot()
            .expect("snapshot")
            .expect("adapter");
        assert_eq!(snapshot.blocks.total_blocks, 12);
        assert_eq!(snapshot.blocks.free_blocks, 2);
        assert_eq!(snapshot.blocks.reclaimable_blocks, 0);
        Some((state, snapshot))
    };

    // Case 1 (positive): Owner A replaces its stale table with a 10-block
    // turn on a strictly capped `12/12` pool (`stored_credit = 0`). Neither
    // releasing A alone (`2 + 1 = 3`) nor summing separate releases
    // (`2 + 1 + 1 = 4`) suffices, but jointly releasing A + B yields all
    // 12 blocks so admission MUST succeed instead of returning
    // `context_length_exceeded`.
    let Some((mut state, snapshot)) = setup_shared_pool(12) else {
        return;
    };
    let media_check = Some(CachedMediaReadyCheck {
        seq_id: 1,
        tokens: &[],
        reuse_cache: true,
        cache_salt: 0,
        contended: false,
    });
    let plan = state
        .try_reserve_reclaiming_idle_for_admission(
            1,
            10,
            0,
            0,
            snapshot,
            true,
            0,
            None,
            media_check,
        )
        .expect("joint stale+idle projection must succeed");
    assert!(
        matches!(plan.outcome, MemoryReserveOutcome::Admitted),
        "jointly releasing stale owner A and idle peer B must admit at pool ceiling, got {:?}",
        plan.outcome
    );
    assert!(
        plan.release_own_stale,
        "admission must commit by releasing Owner A's stale table"
    );
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(2)
            .is_none(),
        "idle peer B must have been reclaimed to free the shared blocks"
    );
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "Owner A's stale table stays intact until commit"
    );

    // Case 2 (no stored_credit double-counting): On a `12/30` pool whose
    // host headroom caps growth at 12, Owner A's replacement needs 13 total
    // blocks (`charge = 5`, `stored_credit = 8`). Joint projection must
    // reconcile the 8 shared cached blocks against `stored_credit = 8` once
    // (13 > 12 -> growth refused) and reject cleanly WITHOUT evicting Idle
    // Owner B.
    let Some((mut state2, snapshot2)) = setup_shared_pool(30) else {
        return;
    };
    let rejected = state2
        .try_reserve_reclaiming_idle_for_admission(
            1,
            5,
            0,
            0,
            snapshot2,
            true,
            8,
            None,
            media_check,
        )
        .expect("unfulfillable stored_credit turn rejects cleanly");
    assert!(
        matches!(
            rejected.outcome,
            MemoryReserveOutcome::Reject { total_blocks: 12 }
        ),
        "expected Reject without double-counting stored_credit, got {:?}",
        rejected.outcome
    );
    assert!(!rejected.release_own_stale);
    assert!(
        state2
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(2)
            .is_some(),
        "healthy idle peer B must NOT be evicted on an unfulfillable turn"
    );
    assert!(
        state2
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "Owner A's table must stay intact on rejection"
    );
}

/// (a) Cross-owner turn sharing a hot stored prefix credits `stored_prefix`
/// blocks in `admission_charge`, keeping the idle peer intact and growing
/// <= 1 extent; (b) cross-owner turn with an unrelated prompt needing > 1
/// extent reclaims the idle peer first instead of multi-extent jumping.
#[cfg(target_os = "macos")]
#[test]
fn cross_owner_shared_prefix_credits_hot_blocks_and_caps_pre_reclaim_grow() {
    // Case (a): shared prefix credited -> idle peer 1 kept, pool grows 1 extent (10 -> 12).
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    state.inner.paged_adapter = Some(tiny_paged_adapter_with(
        Arc::clone(&state.inner.cache_recency),
        10,
        30,
    ));
    state.owner_sequences.insert("peer".into(), 1);
    let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
    adapter.set_extent_growth(2);
    adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    adapter.begin_request(1).expect("begin peer");
    adapter
        .allocate_suffix_blocks_for(1, 9 * 16)
        .expect("peer holds 9 blocks");
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    let tokens = vec![1u32; 11 * 16];
    // Peer holds 9 shared blocks (144 tokens) -> charge drops 11 -> 2, shortfall = 1 <= extent(2).
    let charge = state.admission_charge(
        11,
        2,
        &tokens,
        true,
        9 * 16,
        snapshot.blocks.reclaimable_blocks,
    );
    assert_eq!(charge, 2);
    let plan = state
        .try_reserve_reclaiming_idle_for_admission(2, charge, 0, 0, snapshot, true, 9, None, None)
        .expect("shared prefix admit");
    assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
    assert!(!plan.release_own_stale);
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "shared-prefix cross-owner turn should keep idle peer intact"
    );
    assert_eq!(
        state
            .inner
            .scheduler_cache_snapshot()
            .unwrap()
            .unwrap()
            .blocks
            .total_blocks,
        12,
        "shared-prefix turn should grow only 1 extent (10 -> 12)"
    );

    // Case (b): unrelated prompt (0 shared prefix) needing 11 blocks while
    // peer holds 9 blocks and extent = 2 -> needed = 10 > extent(2) ->
    // reclaims idle peer 1 FIRST and grows only 1 extent (10 -> 12), NOT 10 -> 20!
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    state.inner.paged_adapter = Some(tiny_paged_adapter_with(
        Arc::clone(&state.inner.cache_recency),
        10,
        30,
    ));
    state.owner_sequences.insert("peer".into(), 1);
    let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
    adapter.set_extent_growth(2);
    adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    adapter.begin_request(1).expect("begin peer");
    adapter
        .allocate_suffix_blocks_for(1, 9 * 16)
        .expect("peer holds 9 blocks");
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    let charge =
        state.admission_charge(11, 2, &tokens, true, 0, snapshot.blocks.reclaimable_blocks);
    assert_eq!(charge, 11);
    let plan = state
        .try_reserve_reclaiming_idle_for_admission(2, charge, 0, 0, snapshot, true, 0, None, None)
        .expect("unrelated cross-owner admit");
    assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
    assert!(!plan.release_own_stale);
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "unrelated multi-extent shortfall must reclaim idle peer before growing"
    );
    assert_eq!(
        state
            .inner
            .scheduler_cache_snapshot()
            .unwrap()
            .unwrap()
            .blocks
            .total_blocks,
        12,
        "after reclaiming idle peer, pool should grow at most 1 extent (10 -> 12)"
    );
}

/// Geometric extent growth preserves warm idle peers on multi-extent bursts
/// up to `max_step_blocks`, and falls back to evicting idle peers when
/// `needed > max_step_blocks` or when pool growth is declined.
#[cfg(target_os = "macos")]
#[test]
fn geometric_extent_growth_preserves_idle_peer_up_to_max_step_and_evicts_above_or_on_decline() {
    let tokens: Vec<u32> = (1..=11 * 16).collect();

    // Case (a): geometric extent(2, max_step=16), peer holds 9/10 blocks (1 free),
    // unrelated prompt needs 11 blocks -> needed = 10 <= max_step(16) ->
    // grows BEFORE evicting peer, keeping idle peer 1 intact!
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    state.inner.paged_adapter = Some(tiny_paged_adapter_with(
        Arc::clone(&state.inner.cache_recency),
        10,
        40,
    ));
    state.owner_sequences.insert("peer".into(), 1);
    let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
    adapter.set_extent_growth_geometric(2, 16);
    adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    adapter.begin_request(1).expect("begin peer");
    adapter
        .allocate_suffix_blocks_for(1, 9 * 16)
        .expect("peer holds 9 blocks");
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    let charge =
        state.admission_charge(11, 2, &tokens, true, 0, snapshot.blocks.reclaimable_blocks);
    assert_eq!(charge, 11);
    let plan = state
        .try_reserve_reclaiming_idle_for_admission(2, charge, 0, 0, snapshot, true, 0, None, None)
        .expect("geometric burst admit");
    assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
    assert!(!plan.release_own_stale);
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "geometric burst <= max_step must grow and preserve warm idle peer"
    );
    assert!(
        state
            .inner
            .scheduler_cache_snapshot()
            .unwrap()
            .unwrap()
            .blocks
            .total_blocks
            >= 20,
        "pool should have grown to fit both peer (9) and new turn (11)"
    );

    // Case (b): geometric extent(2, max_step=8), same burst needs 10 > max_step(8) ->
    // falls back to reclaiming idle peer 1 first and grows only 1 extent (10 -> 12).
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    state.inner.paged_adapter = Some(tiny_paged_adapter_with(
        Arc::clone(&state.inner.cache_recency),
        10,
        40,
    ));
    state.owner_sequences.insert("peer".into(), 1);
    let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
    adapter.set_extent_growth_geometric(2, 8);
    adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    adapter.begin_request(1).expect("begin peer");
    adapter
        .allocate_suffix_blocks_for(1, 9 * 16)
        .expect("peer holds 9 blocks");
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    let charge =
        state.admission_charge(11, 2, &tokens, true, 0, snapshot.blocks.reclaimable_blocks);
    assert_eq!(charge, 11);
    let plan = state
        .try_reserve_reclaiming_idle_for_admission(2, charge, 0, 0, snapshot, true, 0, None, None)
        .expect("over-cap geometric burst admit");
    assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "burst > max_step_blocks must still reclaim idle peer before growing"
    );

    // Case (c): geometric extent(2, max_step=16), burst <= max_step, but
    // headroom probe refuses growth -> falls back to evicting idle peer 1 and admits.
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    state.inner.paged_adapter = Some(tiny_paged_adapter_with(
        Arc::clone(&state.inner.cache_recency),
        10,
        40,
    ));
    state.owner_sequences.insert("peer".into(), 1);
    let adapter = state.inner.paged_adapter_mut().expect("paged adapter");
    adapter.set_extent_growth_geometric(2, 16);
    adapter.set_grow_headroom_probe_override(Some(Arc::new(|_| Ok(0))));
    adapter.begin_request(1).expect("begin peer");
    adapter
        .allocate_suffix_blocks_for(1, 9 * 16)
        .expect("peer holds 9 blocks");
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    let plan = state
        .try_reserve_reclaiming_idle_for_admission(2, 8, 0, 0, snapshot, true, 0, None, None)
        .expect("declined geometric grow fallback admit");
    assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
    assert!(
        state
            .inner
            .paged_adapter()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "when geometric growth fails, admission must fall back to reclaiming idle peer"
    );
    assert_eq!(
        state
            .inner
            .scheduler_cache_snapshot()
            .unwrap()
            .unwrap()
            .blocks
            .total_blocks,
        10,
        "declined growth leaves pool at initial 10 blocks"
    );
}

#[test]
fn live_pool_snapshot_publishes_and_updates_lock_free() {
    use mlx_core::engine::hybrid_scheduler::LivePoolSnapshot;
    use mlx_core::engine::scheduler::BlockTelemetry;

    let snap = LivePoolSnapshot::new();
    assert_eq!(snap.read(), None);

    snap.update(BlockTelemetry {
        total_blocks: 0,
        allocated_blocks: 0,
        free_blocks: 0,
        reclaimable_blocks: 0,
    });
    assert_eq!(snap.read(), None);

    snap.update(BlockTelemetry {
        total_blocks: 128,
        allocated_blocks: 40,
        free_blocks: 72,
        reclaimable_blocks: 16,
    });
    let first = snap.read().expect("snapshot populated after update");
    assert!(first.at > 0.0);
    assert_eq!(first.block_capacity, 128);
    assert_eq!(first.allocated_blocks, 40);
    assert_eq!(first.free_blocks, 72);
    assert_eq!(first.reclaimable_blocks, 16);

    // Repeating an identical update must keep `at` stable.
    snap.update(BlockTelemetry {
        total_blocks: 128,
        allocated_blocks: 40,
        free_blocks: 72,
        reclaimable_blocks: 16,
    });
    assert_eq!(snap.read(), Some(first));

    snap.update(BlockTelemetry {
        total_blocks: 256,
        allocated_blocks: 120,
        free_blocks: 112,
        reclaimable_blocks: 24,
    });
    let second = snap.read().expect("snapshot updated");
    assert!(second.at >= first.at);
    assert_eq!(second.block_capacity, 256);
    assert_eq!(second.allocated_blocks, 120);
    assert_eq!(second.free_blocks, 112);
    assert_eq!(second.reclaimable_blocks, 24);
}

/// A running MTP turn decoded to 40,000 tokens holds draft K/V far past
/// its admission charge (its booked prompt rows), but only the few
/// hidden rows a verify keeps; admission charges what it holds, so a
/// one-block turn that fits beside the admission charge waits.
/// Mutations: return 0 from `grown_draft_state_bytes` → red (Admitted);
/// price it with `scheduled_draft_state_bytes` → red (40,000 hidden rows
/// charged).
#[cfg(target_os = "macos")]
#[test]
fn running_mtp_turn_charges_its_grown_draft_state() {
    let Some((mut state, live)) = growable_qwen35_state() else {
        return;
    };
    state.inner.config.n_mtp_layers = 1;
    let prompt: Vec<u32> = (0..40).map(|token| token % 16).collect();
    let recurrent = state.inner.recurrent_state_bytes();
    let admission = recurrent + state.inner.scheduled_draft_state_bytes(56);
    let mut turn = super::speculative::tests::request(
        &mut state.inner,
        1,
        prompt,
        true,
        Arc::new(AtomicBool::new(false)),
    )
    .with_block_reservation(0, 0, 16)
    .with_recurrent_state_reservation(admission);
    turn.num_tokens = 40_000;
    let tokens = 40_000 + turn.decode_draft_allowance;
    let hidden_row = state.inner.config.hidden_size as u64 * 8;
    let kept_hidden_rows = (mlx_core::models::qwen3_5::scheduled_mtp::MAX_DRAFTS + 3) as u64;
    let held = recurrent + state.inner.scheduled_draft_state_bytes(tokens)
        - hidden_row * (u64::from(tokens) - kept_hidden_rows);
    state.scheduler.reinstate_running(turn);
    assert_eq!(state.grown_draft_state_bytes(), held - admission);
    let bytes_per_block = live.bytes_per_block;
    let existing = admission.max(state.inner.scheduled_recurrent_bytes());
    let blocks =
        ((existing + bytes_per_block) as f64 / (0.95 * bytes_per_block as f64)).ceil() as u32 + 2;
    assert!(
        held - admission > u64::from(blocks) * bytes_per_block,
        "the grown draft state must not fit the pool"
    );
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: blocks,
            free_blocks: blocks,
            reclaimable_blocks: 0,
            allocated_blocks: 0,
        },
        max_total_blocks: blocks,
        bytes_per_block,
    };
    let outcome = state
        .try_reserve_with_policy(
            2,
            1,
            0,
            0,
            snapshot,
            true,
            <Qwen35Inner as HybridSchedulerBackend>::release_scheduled_cache,
        )
        .expect("admission decision");
    assert!(
        matches!(outcome, MemoryReserveOutcome::Defer),
        "{outcome:?}"
    );
}

/// Qwen3.5 scheduler with one MTP layer, a pool of `initial` (up to
/// `max`) 8,192 B blocks, and the admission charge of a turn booked at
/// 56 rows (435,968 B). The pool grow is declined unless
/// `set_mtp_step_probe`.
#[cfg(target_os = "macos")]
pub(crate) fn mtp_step_state_with(
    initial: u32,
    max: u32,
) -> Option<(HybridSchedulerState<Qwen35Inner>, u64)> {
    let (mut state, _) = growable_qwen35_state()?;
    state.inner.config.n_mtp_layers = 1;
    let cfg = mlx_paged_attn::PagedAttentionConfig {
        block_size: 16,
        num_kv_heads: 1,
        head_size: 128,
        num_layers: 1,
        gpu_memory_mb: 256,
        max_seq_len: Some(8_192),
        max_batch_size: Some(32),
    };
    let pool = mlx_paged_attn::LayerKVPool::new(
        cfg,
        initial,
        max,
        mlx_paged_attn::metal::MetalDtype::BFloat16,
    )
    .expect("MTP step LayerKVPool");
    let allocator = Arc::new(std::sync::Mutex::new(mlx_paged_attn::BlockAllocator::new(
        initial, max, 16,
    )));
    state.inner.paged_adapter =
        Some(PagedKVCacheAdapter::new(allocator, Arc::new(pool), 16).expect("MTP step adapter"));
    let admission =
        state.inner.recurrent_state_bytes() + state.inner.scheduled_draft_state_bytes(56);
    assert_eq!(admission, 435_968);
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("scheduler snapshot")
        .expect("paged adapter present");
    assert_eq!(snapshot.blocks.total_blocks, initial);
    assert_eq!(snapshot.bytes_per_block, 8_192);
    set_mtp_step_probe(&mut state, false);
    Some((state, admission))
}

#[cfg(target_os = "macos")]
fn set_mtp_step_probe(state: &mut HybridSchedulerState<Qwen35Inner>, grows: bool) {
    let probe: Arc<dyn Fn(u32) -> std::result::Result<u32, String> + Send + Sync> = if grows {
        Arc::new(Ok)
    } else {
        Arc::new(|_| Err("no headroom".to_string()))
    };
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_grow_headroom_probe_override(Some(probe));
}

/// Every planned row blocks, as a step whose KV or draft state did not fit.
#[cfg(target_os = "macos")]
struct BlockEveryRow;

#[cfg(target_os = "macos")]
impl<P> StepExecutor<P> for BlockEveryRow {
    type Error = Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        _running: &mut [TurnState<P>],
    ) -> std::result::Result<StepResult, Self::Error> {
        Ok(StepResult {
            rows: plan
                .rows
                .iter()
                .map(HybridStepExecutor::<Qwen35Inner>::blocked)
                .collect(),
            executed_decode_batch: 0,
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 0,
            prefill_io_wait_micros: 0,
            decode_wall_micros: 0,
        })
    }
}

/// Admits `turn`, runs one step in which it blocks, and settles it.
#[cfg(target_os = "macos")]
fn settle_blocked_step<B: HybridSchedulerBackend>(
    state: &mut HybridSchedulerState<B>,
    turn: TurnState<ScheduledTurn<B::PrefixState>>,
) {
    state.scheduler.enqueue_turn(turn).expect("enqueue");
    let step = state.step_with(&mut BlockEveryRow).expect("a step");
    assert!(matches!(step, SchedulerAction::Stepped { .. }));
    assert!(!state.settle_step(step));
}

/// Every planned row runs one decode or prefill slice.
#[cfg(target_os = "macos")]
struct RunEveryRow;

#[cfg(target_os = "macos")]
impl<P> StepExecutor<P> for RunEveryRow {
    type Error = Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        _running: &mut [TurnState<P>],
    ) -> std::result::Result<StepResult, Self::Error> {
        Ok(StepResult {
            rows: plan
                .rows
                .iter()
                .map(|row| RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: row.num_tokens,
                    generated_token: (row.kind == StepKind::Decode).then_some(7),
                    speculative: None,
                    finished: false,
                    allocation_blocked: false,
                    prefill_micros: 0,
                    prefill_in_flight: false,
                })
                .collect(),
            executed_decode_batch: plan
                .rows
                .iter()
                .filter(|row| row.kind == StepKind::Decode)
                .count(),
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 0,
            prefill_io_wait_micros: 0,
            decode_wall_micros: 0,
        })
    }
}

/// A running turn decoding past its `16`-token prompt of `seq`'s own
/// tokens, which holds one block.
#[cfg(target_os = "macos")]
fn decoding_turn(state: &mut HybridSchedulerState<Qwen35Inner>, seq: u32) -> Turn<Qwen35Inner> {
    let mut turn = super::speculative::tests::request(
        &mut state.inner,
        seq,
        (0..16).map(|token| seq * 100 + token).collect(),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    turn.num_computed_tokens = 16;
    turn.token_history.push(3);
    turn.num_tokens = 17;
    turn
}

/// Splash `Engine::growLane` claims a decode row's write end: at a
/// block boundary (31 rows written, the pending token in `num_tokens`)
/// the row writes into the two blocks it holds, so with no budget left
/// to grow the pool it is granted, not refused.
/// Mutation DC1: the decode claim adds one token past `num_tokens` →
/// red (a third block is claimed and refused).
#[cfg(target_os = "macos")]
#[test]
fn a_decode_row_at_a_block_boundary_claims_only_its_rows() {
    use mlx_core::engine::governor::governor::harness::{G, model};
    let Some((mut state, governor, io)) = ledger_state(16 * G, 0) else {
        return;
    };
    let mut adapter = tiny_paged_adapter_with(Arc::clone(&state.inner.cache_recency), 2, 8);
    adapter.set_grow_headroom_probe_override(Some(passing()));
    adapter.set_extent_growth(1);
    let pools = adapter.layer_kv_pool().total_bytes();
    io.with(|fake| fake.stats.pools = pools);
    let notified = Arc::clone(&io);
    adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
        notified.with(|fake| fake.stats.pools = bytes);
    })));
    state.inner.paged_adapter = Some(adapter);
    state.inner.memory_registration = None;
    state.inner.memory_registration =
        Some(governor.register_model(model(pools, 0)).expect("register"));
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .set_admission(Arc::new(governor));
    let prompt: Vec<u32> = (0..31).map(|token| 100 + token).collect();
    let mut turn = super::speculative::tests::request(
        &mut state.inner,
        1,
        prompt.clone(),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .record_tokens_for(1, &prompt)
        .expect("the prompt's rows");
    turn.num_computed_tokens = 31;
    turn.token_history.push(3);
    turn.num_tokens = 32;
    state.scheduler.reinstate_running(turn);
    assert_eq!(state.inner.scheduler_materialized_blocks(1), 2);
    let plan = StepPlan {
        global_step: 0,
        rows: vec![engine::scheduler::StepRow {
            seq_id: 1,
            kind: StepKind::Decode,
            token_start: 31,
            num_tokens: 1,
            cancel_snapshot: false,
        }],
        contended: false,
        leader_cut: None,
        prefill_pass_ms: None,
    };
    let claims = state.claim_rows_in_order(&plan);
    assert!(claims.grants[0].is_none(), "{:?}", claims.grants[0]);
    assert!(!state.row_work_ends.contains_key(&1));
    assert_eq!(state.inner.scheduler_materialized_blocks(1), 2);
}

/// Splash `Engine::commit` ends a lane at its stop or length token: a
/// decode row whose pending token is EOS, or reaches `max_new_tokens`,
/// at a block boundary (32 rows written) with no budget to grow the
/// pool is granted without a claim, so its step finishes it.
/// Mutation TB1: the terminal row claims its pending token's row → red
/// (a third block is claimed and refused).
#[cfg(target_os = "macos")]
#[test]
fn a_terminal_decode_row_claims_nothing() {
    use mlx_core::engine::governor::governor::harness::{G, model};
    for at_length in [false, true] {
        let Some((mut state, governor, io)) = ledger_state(16 * G, 0) else {
            return;
        };
        let mut adapter = tiny_paged_adapter_with(Arc::clone(&state.inner.cache_recency), 2, 8);
        adapter.set_grow_headroom_probe_override(Some(passing()));
        adapter.set_extent_growth(1);
        let pools = adapter.layer_kv_pool().total_bytes();
        io.with(|fake| fake.stats.pools = pools);
        state.inner.paged_adapter = Some(adapter);
        state.inner.memory_registration = None;
        state.inner.memory_registration =
            Some(governor.register_model(model(pools, 0)).expect("register"));
        state
            .inner
            .paged_adapter_mut()
            .expect("paged adapter")
            .set_admission(Arc::new(governor));
        let prompt: Vec<u32> = (0..32).map(|token| 100 + token).collect();
        let mut turn = super::speculative::tests::request(
            &mut state.inner,
            1,
            prompt.clone(),
            false,
            Arc::new(AtomicBool::new(false)),
        );
        state
            .inner
            .paged_adapter_mut()
            .expect("paged adapter")
            .record_tokens_for(1, &prompt)
            .expect("the prompt's rows");
        turn.num_computed_tokens = 32;
        if at_length {
            turn.payload.params.max_new_tokens = 1;
            turn.token_history.push(3);
        } else {
            turn.token_history.push(turn.payload.eos_id);
        }
        turn.num_tokens = 33;
        state.scheduler.reinstate_running(turn);
        assert_eq!(state.inner.scheduler_materialized_blocks(1), 2);
        let plan = StepPlan {
            global_step: 0,
            rows: vec![engine::scheduler::StepRow {
                seq_id: 1,
                kind: StepKind::Decode,
                token_start: 32,
                num_tokens: 1,
                cancel_snapshot: false,
            }],
            contended: false,
            leader_cut: None,
            prefill_pass_ms: None,
        };
        let claims = state.claim_rows_in_order(&plan);
        assert!(
            claims.grants[0].is_none(),
            "at_length={at_length}: {:?}",
            claims.grants[0]
        );
        assert!(!state.row_work_ends.contains_key(&1));
        assert_eq!(state.inner.scheduler_materialized_blocks(1), 2);
    }
}

/// Two decode rows (the live GDN unit cap) at the max pool with room for
/// one: the row that claims first runs, the other is refused with its
/// denial and replans at the next step, and no turn is preempted
/// (Splash `Engine::prepare`: a refused lane leaves the plan).
/// Mutation P2m: the hook refuses every row when one is refused → red
/// (no row runs; replans 0).
#[cfg(target_os = "macos")]
#[test]
fn one_refused_row_does_not_stall_the_wave() {
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    state.inner.paged_adapter = Some(tiny_paged_adapter_with(
        Arc::clone(&state.inner.cache_recency),
        3,
        3,
    ));
    for seq in 1..=2 {
        let turn = decoding_turn(&mut state, seq);
        state.scheduler.reinstate_running(turn);
    }
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    assert_eq!(
        snapshot.blocks.free_blocks + snapshot.blocks.reclaimable_blocks,
        1
    );
    let step = state.step_with(&mut RunEveryRow).expect("a step");
    let SchedulerAction::Stepped {
        blocked,
        progressed,
        ..
    } = &step
    else {
        panic!("expected a step");
    };
    assert!(*progressed);
    assert_eq!(blocked.len(), 1);
    assert_eq!(blocked[0].0, 2);
    assert!(blocked[0].1.blocks.is_some());
    assert_eq!(state.scheduler.stats().replans, 1);
    assert!(!state.settle_step(step));
    assert_eq!(state.scheduler.stats().preemptions, 0);
    assert_eq!(state.scheduler.running_len(), 2);
    let computed: Vec<u32> = state
        .scheduler
        .running()
        .iter()
        .map(|turn| turn.num_computed_tokens)
        .collect();
    assert_eq!(computed, vec![17, 16]);
}

/// A Qwen3.5 state registered on a governor of its own, with `lanes`
/// running, each with its reply; lane 1 has prefilled 8 tokens, so a
/// later lane yields first.
#[cfg(target_os = "macos")]
#[allow(clippy::type_complexity)]
fn judged_state(
    lanes: &[u32],
) -> Option<(
    HybridSchedulerState<Qwen35Inner>,
    &'static Governor,
    Vec<tokio::sync::oneshot::Receiver<Result<ChatResult>>>,
)> {
    use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, model, stats};
    let (mut state, _) = growable_qwen35_state()?;
    let io = FakeIo::new(
        stats(0),
        host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
    );
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
    state.inner.memory_registration =
        Some(governor.register_model(model(16 * G, 0)).expect("register"));
    let mut replies = Vec::new();
    for &seq in lanes {
        let mut turn = super::speculative::tests::request(
            &mut state.inner,
            seq,
            (0..16).map(|token| seq * 100 + token).collect(),
            false,
            Arc::new(AtomicBool::new(false)),
        );
        if seq == 1 {
            turn.num_computed_tokens = 8;
        }
        let (reply, result) = tokio::sync::oneshot::channel();
        turn.payload.response = ScheduledReply::Sync(reply);
        replies.push(result);
        state.scheduler.reinstate_running(turn);
    }
    Some((state, governor, replies))
}

fn kv_denial(failure: Failure) -> Denial {
    Denial {
        failure: Some(failure),
        pending: false,
        blocks: Some(BlockRefusal {
            additional: 3,
            available: 1,
        }),
        settled: false,
    }
}

/// Splash `Engine::refuse` / `judge` when no row ran: a pending denial
/// waits (every refused row deferred, nothing preempted); beside
/// another lane the lane to yield first is suspended to the KV it
/// holds; a lone lane the host refused is suspended to its own work
/// end; a lone lane the limit refused fails `capacity_exhausted`.
/// Mutation J1: a lone lane the host refused fails → red (the third
/// case's lane fails instead of yielding).
#[cfg(target_os = "macos")]
#[test]
fn judge_waits_yields_or_fails() {
    // Pending → Wait.
    let Some((mut state, _, _replies)) = judged_state(&[1, 2]) else {
        return;
    };
    let pending = Denial {
        pending: true,
        ..Denial::default()
    };
    let blocked = vec![(1, pending), (2, kv_denial(Failure::EngineBudget))];
    assert!(!state.settle_blocked(blocked, false, &[1, 2]));
    assert_eq!(state.scheduler.stats().preemptions, 0);
    assert_eq!(state.scheduler.running_len(), 2);
    for turn in state.scheduler.running() {
        assert!(
            turn.resource_wait.retry_at > 0.0,
            "{} deferred",
            turn.seq_id
        );
    }

    // Another resident → Yield the lane to yield first, to its KV.
    let Some((mut state, governor, _replies)) = judged_state(&[1, 2]) else {
        return;
    };
    assert_eq!(state.scheduler.lane_to_yield(), Some(2));
    let blocked = vec![(1, kv_denial(Failure::EngineBudget))];
    assert!(!state.settle_blocked(blocked, false, &[1, 2]));
    assert_eq!(state.scheduler.stats().preemptions, 1);
    assert_eq!(
        state
            .scheduler
            .running()
            .iter()
            .map(|turn| turn.seq_id)
            .collect::<Vec<_>>(),
        vec![1]
    );
    let yielded = state.scheduler.turn_mut(2).expect("suspended turn");
    assert_eq!(yielded.resume_target, 16);
    assert!(yielded.resource_wait.retry_at > 0.0);
    assert_eq!(governor.suspensions(7), 1);
    assert!(governor.draining_for_recovery(7, governor.now(), true));

    // Lone + HostPressure → Yield to its own work end.
    let Some((mut state, governor, _replies)) = judged_state(&[1]) else {
        return;
    };
    state.row_work_ends.insert(1, 33);
    let blocked = vec![(1, kv_denial(Failure::HostPressure))];
    assert!(!state.settle_blocked(blocked, false, &[1]));
    assert_eq!(state.scheduler.stats().preemptions, 1);
    assert_eq!(state.scheduler.running_len(), 0);
    assert_eq!(
        state
            .scheduler
            .turn_mut(1)
            .expect("suspended turn")
            .resume_target,
        33
    );
    assert_eq!(governor.suspensions(7), 1);

    // Lone + EngineBudget → Fail.
    let Some((mut state, _, mut replies)) = judged_state(&[1]) else {
        return;
    };
    let blocked = vec![(1, kv_denial(Failure::EngineBudget))];
    assert!(!state.settle_blocked(blocked, false, &[1]));
    let error = replies[0]
        .try_recv()
        .expect("the turn has ended")
        .expect_err("the turn fails");
    assert!(
        error.reason.starts_with(
            "capacity_exhausted: could not allocate KV target: engine memory budget exceeded \
             (additional_pages=3, free_pages=1)"
        ),
        "{}",
        error.reason
    );
    assert_eq!(state.scheduler.stats().preemptions, 0);
    assert_eq!(state.live_turns(), 0);
}

/// A refused scratch row fails its turn in the same pass, also when
/// another row ran in the step: nothing is suspended or preempted, and
/// its failure is left for the start. The same refusal on a serving
/// scheduler is replanned.
#[cfg(target_os = "macos")]
#[test]
fn a_refused_scratch_row_fails_its_turn_at_once() {
    use mlx_core::engine::governor::governor::{START_WARMUP, StartScope, take_start_refusal};
    let Some((mut state, governor, mut replies)) = judged_state(&[1, 2]) else {
        return;
    };
    state.scratch = true;
    let start = StartScope::enter();
    let _ = take_start_refusal();
    let denial = Denial {
        settled: true,
        ..kv_denial(Failure::EngineBudget)
    };
    assert!(!state.settle_blocked(vec![(2, denial)], true, &[1, 2]));
    let error = replies[1]
        .try_recv()
        .expect("lane 2 has ended")
        .expect_err("lane 2 fails");
    assert!(
        error.reason.starts_with("capacity_exhausted:"),
        "{}",
        error.reason
    );
    assert!(replies[0].try_recv().is_err(), "lane 1 runs on");
    assert_eq!(
        state
            .scheduler
            .running()
            .iter()
            .map(|turn| turn.seq_id)
            .collect::<Vec<_>>(),
        vec![1]
    );
    assert_eq!(state.scheduler.stats().preemptions, 0);
    assert_eq!(governor.suspensions(7), 0);
    assert_eq!(
        take_start_refusal(),
        Some((Failure::EngineBudget, START_WARMUP))
    );
    drop(start);

    let Some((mut state, governor, mut replies)) = judged_state(&[1, 2]) else {
        return;
    };
    let blocked = vec![(2, kv_denial(Failure::EngineBudget))];
    assert!(!state.settle_blocked(blocked, true, &[1, 2]));
    assert!(replies[1].try_recv().is_err(), "lane 2 runs on");
    assert_eq!(state.scheduler.running_len(), 2);
    assert_eq!(state.scheduler.stats().preemptions, 0);
    assert_eq!(governor.suspensions(7), 0);
}

/// An executor-reported `BlockRefusal::default()` (with `failure: None`, e.g.
/// Inkling2 Group 1 SWA shortfall after Group 0's ledger claim passed) must
/// reclaim idle owners immediately even when `progressed == true`, so decoding
/// peers cannot starve a blocked prefill until they finish.
#[cfg(target_os = "macos")]
#[test]
fn settle_blocked_reclaims_idle_owner_for_default_block_refusal_even_when_progressed() {
    let Some((mut state, governor, mut replies)) = judged_state(&[1, 2]) else {
        return;
    };
    drop(super::speculative::tests::request(
        &mut state.inner,
        99,
        (0..16).map(|token| 900 + token).collect(),
        false,
        Arc::new(AtomicBool::new(false)),
    ));
    state.owner_sequences.insert("idle-swa-owner".into(), 99);

    let free_and_reclaimable = |s: &HybridSchedulerState<Qwen35Inner>| {
        let snap = s
            .inner
            .scheduler_cache_snapshot()
            .expect("snapshot")
            .expect("adapter");
        snap.blocks.free_blocks + snap.blocks.reclaimable_blocks
    };
    let available_before = free_and_reclaimable(&state);
    assert_eq!(state.idle_memory_victim(2), Some(99));
    assert!(
        state
            .inner
            .paged_adapter()
            .expect("adapter")
            .block_table_for(99)
            .is_some()
    );

    let swa_denial = Denial {
        failure: None,
        pending: false,
        blocks: Some(BlockRefusal::default()),
        settled: false,
    };
    assert!(!state.settle_blocked(vec![(2, swa_denial)], true, &[1, 2]));
    assert!(
        state
            .inner
            .paged_adapter()
            .expect("adapter")
            .block_table_for(99)
            .is_none(),
        "idle owner's KV table must be reclaimed immediately when progressed == true"
    );
    assert_eq!(
        state.idle_memory_victim(2),
        None,
        "reclaimed idle owner must no longer hold reclaimable resources"
    );
    assert!(
        free_and_reclaimable(&state) > available_before,
        "reclaiming the idle owner must free blocks"
    );
    assert!(replies[0].try_recv().is_err(), "lane 1 keeps running");
    assert!(replies[1].try_recv().is_err(), "lane 2 keeps running");
    assert_eq!(state.scheduler.running_len(), 2);
    assert_eq!(state.scheduler.stats().preemptions, 0);
    assert_eq!(governor.suspensions(7), 0);
}

/// Splash `Engine::prepare`: before a step that ran no row refuses its
/// lanes, a refusal that is not KV and that nothing returns yields the
/// lane to yield first when that lane is outside the plan and yields
/// before the refused row, even beside a pending refusal.
/// Mutation F8 (the exception only when a row ran) → red (the pending
/// denial defers every row, nothing yields).
#[cfg(target_os = "macos")]
#[test]
fn a_draft_refusal_yields_the_outside_lane_when_no_row_ran() {
    let Some((mut state, governor, _replies)) = judged_state(&[1, 2]) else {
        return;
    };
    // A third lane past the live GDN unit cap: lane 1's cell goes, as
    // nothing here runs a forward.
    state.inner.release_scheduled_recurrent_for(1);
    let mut third = super::speculative::tests::request(
        &mut state.inner,
        3,
        (0..16).map(|token| 300 + token).collect(),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    third.num_computed_tokens = 4;
    state.scheduler.reinstate_running(third);
    assert_eq!(state.scheduler.lane_to_yield(), Some(2));
    let pending = Denial {
        pending: true,
        ..kv_denial(Failure::EngineBudget)
    };
    let draft = Denial {
        failure: Some(Failure::EngineBudget),
        pending: false,
        blocks: None,
        settled: false,
    };
    let blocked = vec![(1, pending), (3, draft)];
    assert!(!state.settle_blocked(blocked, false, &[1, 3]));
    assert_eq!(state.scheduler.stats().preemptions, 1);
    assert_eq!(
        state
            .scheduler
            .running()
            .iter()
            .map(|turn| turn.seq_id)
            .collect::<Vec<_>>(),
        vec![1, 3]
    );
    assert_eq!(governor.suspensions(7), 1);
}

/// A cancelled lane whose rows the ledger refuses ends between steps
/// (Splash `Engine::cancel`), its claim and memory with it.
/// Mutation RC1 (only waiting turns are reaped) → red (the lane stays
/// running, its reply open).
#[cfg(target_os = "macos")]
#[test]
fn a_cancelled_refused_lane_ends_between_steps() {
    let Some((mut state, _governor, mut replies)) = judged_state(&[1, 2]) else {
        return;
    };
    let turn = state.scheduler.running_turn_mut(2).expect("lane 2");
    turn.resource_wait.retry_at = f64::MAX;
    turn.cancelled
        .as_ref()
        .expect("cancel flag")
        .store(true, Ordering::Relaxed);
    state.reap_cancelled_waiters();
    assert_eq!(
        state
            .scheduler
            .running()
            .iter()
            .map(|turn| turn.seq_id)
            .collect::<Vec<_>>(),
        vec![1]
    );
    let error = replies[1]
        .try_recv()
        .expect("the turn has ended")
        .expect_err("cancelled");
    assert_eq!(error.reason, engine::session::CHAT_SESSION_CANCELLED);
    assert!(replies[0].try_recv().is_err(), "lane 1 runs on");
}

/// A lane suspended before its first step was granted gives back its
/// admission's GDN cell bytes: its resume reserves them again.
/// Mutation CL1 (the suspended lane keeps its cell reservation) → red
/// (the bytes stay reserved).
#[cfg(target_os = "macos")]
#[test]
fn a_lane_vacated_before_its_first_step_drops_its_cell() {
    let Some((mut state, governor, _replies)) = judged_state(&[1, 2]) else {
        return;
    };
    let claim = governor.open(mlx_core::engine::governor::governor::whole_turn_spec(9), 7);
    let cell = {
        let _scope = Scope::enter(claim.claim());
        governor.try_reserve(1 << 20).expect("the cell's bytes")
    };
    state
        .scheduler
        .running_turn_mut(2)
        .expect("lane 2")
        .payload
        .cell = Some(cell);
    assert_eq!(governor.reserved_bytes(), 1 << 20);
    let blocked = vec![(1, kv_denial(Failure::EngineBudget))];
    assert!(!state.settle_blocked(blocked, false, &[1, 2]));
    assert_eq!(state.scheduler.stats().preemptions, 1);
    assert_eq!(governor.reserved_bytes(), 0);
}

/// A row's work runs in its request's claim (Splash
/// `Engine::stateClaim`), so what it publishes claims with the lane's
/// request and rank, not the engine's.
/// Mutation RQ1 (no row scope) → red.
#[cfg(target_os = "macos")]
#[test]
fn a_rows_work_runs_in_its_requests_claim() {
    let Some((mut state, governor, _replies)) = judged_state(&[1]) else {
        return;
    };
    let claim = governor.open(mlx_core::engine::governor::governor::whole_turn_spec(11), 7);
    let id = claim.id();
    let turn = state.scheduler.running_turn_mut(1).expect("lane 1");
    turn.payload.claim = Some(claim);
    let _row = HybridStepExecutor::<Qwen35Inner>::request_scope(turn);
    assert_eq!(governor.scope_claim(), Some(id));
    assert_eq!(governor.spec(id).map(|spec| spec.request_id), Some(11));
}

/// A Qwen3.5 scheduler registered on a governor of its own whose limit
/// is `hard_budget`, its counters reading `pools` bytes of pools.
#[cfg(target_os = "macos")]
#[allow(clippy::type_complexity)]
fn ledger_state(
    hard_budget: u64,
    pools: u64,
) -> Option<(
    HybridSchedulerState<Qwen35Inner>,
    &'static Governor,
    Arc<mlx_core::engine::governor::governor::harness::FakeIo>,
)> {
    use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, model, stats};
    let (mut state, _) = growable_qwen35_state()?;
    let io = FakeIo::new(
        stats(0),
        host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
    );
    io.with(|fake| fake.stats.pools = pools);
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
    state.inner.memory_registration = Some(
        governor
            .register_model(model(hard_budget, 0))
            .expect("register"),
    );
    Some((state, governor, io))
}

/// A plain text turn of `prompt` for owner `seq_id`, prepared for
/// admission, and its reply.
#[cfg(target_os = "macos")]
fn prepared_turn(
    state: &mut HybridSchedulerState<Qwen35Inner>,
    seq_id: SeqId,
    prompt: Vec<u32>,
) -> (
    Box<PreparedTurn>,
    tokio::sync::oneshot::Receiver<Result<ChatResult>>,
) {
    use mlx_core::models::gemma4::dspark_decode::tests::{tiny_qwen_tokenizer, tiny_turn_config};
    let config = tiny_turn_config(None, 20);
    let params = state.inner.resolve_params(&config);
    let thinking = state.inner.thinking_setup(&config);
    let prompt_tokens = prompt.len() as u32;
    let owner_id = format!("owner-{seq_id}");
    state.owner_sequences.insert(owner_id.clone(), seq_id);
    let (reply, result) = tokio::sync::oneshot::channel();
    let prepared = PreparedTurn::new_for_test(
        admitted_paged_turn_for_test(
            tiny_qwen_tokenizer(),
            999,
            engine::backend::ThinkEndResolution {
                think_end_id: None,
                think_end_str: None,
                thinking_end: Arc::from(Vec::new()),
                think_end_extra_ids: Vec::new(),
                think_open_id: None,
            },
            config,
            params,
            thinking,
            false,
            prompt,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            engine::plan::TurnPlan {
                is_delta: false,
                input_media: engine::plan::MediaCapabilities::NONE,
                context_media: engine::plan::MediaCapabilities::NONE,
                use_paged_attention: true,
                decoder: engine::plan::DecoderPlan::Autoregressive,
            },
            None,
            None,
        ),
        ScheduledReply::Sync(reply),
        Arc::new(AtomicBool::new(false)),
        owner_id,
        seq_id,
        prompt_tokens.div_ceil(16) + 1,
        16,
        state.inner.recurrent_state_bytes(),
        prompt_tokens + 19,
    );
    (Box::new(prepared), result)
}

/// Splash `Engine::admit`: a request alone claims its GDN cell in
/// service, one beside a resident lane as a Start. With room below the
/// cell and nothing to take, the cell's reservation is refused and the
/// lone start fails `capacity_exhausted`.
/// Mutation S1: the admission claim is always InService → red (the
/// second turn's claim is InService). Mutation S2: the cell is not
/// reserved (its arrays are allocated lazily) → red (the lone start is
/// admitted).
#[cfg(target_os = "macos")]
#[test]
fn admission_is_start_beside_a_lane() {
    use mlx_core::engine::governor::governor::harness::G;
    let Some((mut state, governor, _io)) = ledger_state(16 * G, 0) else {
        return;
    };
    let cell = state.inner.recurrent_state_bytes();
    assert!(cell > 0);
    let class = |turn: &Turn<Qwen35Inner>| {
        governor
            .spec(turn.payload.claim.as_ref().expect("a claim").id())
            .expect("an open claim")
            .cls
    };
    let (prepared, _alone) = prepared_turn(&mut state, 1, tokens_of(1, 1));
    let turn = state
        .admit_prepared(prepared)
        .ok()
        .flatten()
        .expect("admitted alone");
    assert_eq!(class(&turn), ClaimClass::InService);
    assert!(turn.payload.cell.is_some(), "the cell is reserved");
    assert_eq!(turn.admission, 1);
    state.scheduler.reinstate_running(turn);
    let (prepared, _beside) = prepared_turn(&mut state, 2, tokens_of(2, 1));
    let turn = state
        .admit_prepared(prepared)
        .ok()
        .flatten()
        .expect("admitted beside a lane");
    assert_eq!(class(&turn), ClaimClass::Start);
    assert_eq!(turn.admission, 2);

    let Some((mut state, _, _io)) = ledger_state(cell - 1, 0) else {
        return;
    };
    let (prepared, mut result) = prepared_turn(&mut state, 1, tokens_of(1, 1));
    assert!(matches!(state.admit_prepared(prepared), Ok(None)));
    let error = result
        .try_recv()
        .expect("the turn has ended")
        .expect_err("the turn fails");
    assert!(
        error.reason.starts_with(
            "capacity_exhausted: could not allocate request state: engine memory budget \
             exceeded"
        ),
        "{}",
        error.reason
    );
}

/// Splash `Engine::admit` claims a speculative lane's whole state at
/// its start (`CompositeStateLayout::laneBytes`): an MTP turn's
/// admission reserves its GDN cell and its draft state's fixed part, so
/// with room one byte below both the lone start fails
/// `capacity_exhausted`, and with room for both it is admitted.
/// Mutation MB1: the admission reserves the GDN cell only → red (the
/// start is admitted one byte short).
#[cfg(target_os = "macos")]
#[test]
fn a_speculative_start_claims_its_draft_state() {
    use mlx_core::engine::governor::governor::harness::G;
    let Some((state, _, _io)) = ledger_state(16 * G, 0) else {
        return;
    };
    let lane =
        state.inner.recurrent_state_bytes() + state.inner.scheduled_draft_state_held_bytes(0);
    assert!(state.inner.scheduled_draft_state_held_bytes(0) > 0);
    drop(state);
    for (budget, admitted) in [(lane - 1, false), (lane, true)] {
        let Some((mut state, _, _io)) = ledger_state(budget, 0) else {
            return;
        };
        let (mut prepared, mut result) = prepared_turn(&mut state, 1, tokens_of(1, 1));
        prepared.admitted.plan.decoder =
            engine::plan::DecoderPlan::Speculative(engine::plan::SpeculativeKind::NativeMtp);
        let turn = state.admit_prepared(prepared).ok().flatten();
        assert_eq!(turn.is_some(), admitted, "budget {budget}");
        if !admitted {
            let error = result
                .try_recv()
                .expect("the turn has ended")
                .expect_err("the turn fails");
            assert!(
                error
                    .reason
                    .starts_with("capacity_exhausted: could not allocate request state"),
                "{}",
                error.reason
            );
        }
    }
}

/// On the ledger an MTP turn's state is claimed beside the pool, so a
/// turn whose KV fills the whole max pool is admitted; one block past
/// the max pool is refused `context_length_exceeded`.
/// Mutation PC1: the ceiling counts the state inside the pool → red.
#[cfg(target_os = "macos")]
#[test]
fn a_speculative_turn_may_fill_the_max_pool_on_the_ledger() {
    use mlx_core::engine::governor::governor::harness::G;
    for (extra_blocks, admitted) in [(0u32, true), (1, false)] {
        let Some((mut state, _, _io)) = ledger_state(16 * G, 0) else {
            return;
        };
        let snapshot = state
            .inner
            .scheduler_cache_snapshot()
            .expect("scheduler snapshot")
            .expect("paged adapter present");
        let blocks = snapshot.max_total_blocks + extra_blocks;
        let (mut prepared, mut result) =
            prepared_turn(&mut state, 1, tokens_of(1, snapshot.max_total_blocks - 1));
        prepared.admitted.plan.decoder =
            engine::plan::DecoderPlan::Speculative(engine::plan::SpeculativeKind::NativeMtp);
        prepared.reservation_blocks = blocks;
        prepared.reservation_state_bytes = state.inner.recurrent_state_bytes()
            + state.inner.scheduled_draft_state_bytes(blocks * 16);
        assert!(state.inner.scheduled_draft_state_bytes(blocks * 16) > 0);
        let turn = state.admit_prepared(prepared).ok().flatten();
        assert_eq!(turn.is_some(), admitted, "{blocks} blocks");
        if !admitted {
            let error = result
                .try_recv()
                .expect("the turn has ended")
                .expect_err("the turn fails");
            assert!(
                error.reason.starts_with("context_length_exceeded"),
                "{}",
                error.reason
            );
        }
    }
}

/// Splash `Engine::suspendLane` → `admit`: a lone lane the host refused
/// at its slice end E is suspended to E and, once its retry time came,
/// resumes holding E's KV at once. A lane suspended beside another
/// keeps the KV it held as its target and waits out the drain while
/// the other runs.
/// Mutation V1: the resume claims its chain only → red (no block past
/// the chain). Mutation V2: a waiting resume is retried every
/// iteration → red (resumed before its retry time).
#[cfg(target_os = "macos")]
#[test]
fn a_victim_resumes_to_its_suspended_target() {
    let Some((mut state, governor, _replies)) = judged_state(&[1]) else {
        return;
    };
    state.row_work_ends.insert(1, 33);
    let blocked = vec![(1, kv_denial(Failure::HostPressure))];
    assert!(!state.settle_blocked(blocked, false, &[1]));
    assert_eq!(
        state
            .scheduler
            .turn_mut(1)
            .expect("suspended")
            .resume_target,
        33
    );
    state.resume_preempted();
    assert!(state.scheduler.has_preempted(), "not before its retry time");
    governor.sleep(0.2);
    state.resume_preempted();
    assert!(!state.scheduler.has_preempted(), "resumed");
    assert_eq!(state.inner.scheduler_materialized_blocks(1), 3);
    let resumed = state.scheduler.turn_mut(1).expect("resumed");
    assert_eq!(resumed.resume_target, 0);
    assert!(resumed.payload.cell.is_some());
    assert_eq!(governor.resumptions(7), 1);

    let Some((mut state, governor, _replies)) = judged_state(&[1, 2]) else {
        return;
    };
    let blocked = vec![(1, kv_denial(Failure::EngineBudget))];
    assert!(!state.settle_blocked(blocked, false, &[1, 2]));
    assert_eq!(
        state
            .scheduler
            .turn_mut(2)
            .expect("suspended")
            .resume_target,
        16
    );
    governor.sleep(0.2);
    state.resume_preempted();
    assert!(
        state.scheduler.has_preempted(),
        "not while the resident lane drains"
    );
    let lane = state.scheduler.take_running(1).expect("lane 1");
    state.fail_preempted(lane, "done".into());
    state.resume_preempted();
    assert!(!state.scheduler.has_preempted(), "resumed");
    assert_eq!(state.inner.scheduler_materialized_blocks(2), 1);
    assert_eq!(governor.resumptions(7), 1);
}

/// Splash `Engine::tick`: a start the host refused, with no lane
/// working before it, waits out the 30 s limit and then fails
/// `resource_timeout`, not before.
/// Mutation T1 (no deadline) → red (never times out).
#[cfg(target_os = "macos")]
#[test]
fn start_times_out_at_30s_without_competitor_work() {
    use mlx_core::engine::governor::governor::harness::{G, host};
    use mlx_core::engine::governor::host::Pressure;
    let Some((mut state, _, io)) = ledger_state(16 * G, 0) else {
        return;
    };
    io.with(|fake| fake.host = host(32 * G, Pressure::Critical));
    let (prepared, mut result) = prepared_turn(&mut state, 1, tokens_of(1, 1));
    let Err(prepared) = state.admit_prepared(prepared) else {
        panic!("the host refused it: it waits");
    };
    assert_eq!(prepared.resource_wait.failure, Some(Failure::HostPressure));
    state.prepared_waiting = Some(prepared);
    for at in 1..30 {
        io.with(|fake| fake.now = f64::from(at));
        state.tick_waits();
        assert!(result.try_recv().is_err(), "ended at {at} s");
        assert!(state.has_prepared_waiting());
    }
    io.with(|fake| fake.now = 30.0);
    state.tick_waits();
    assert!(!state.has_prepared_waiting());
    let error = result
        .try_recv()
        .expect("the turn has ended")
        .expect_err("the turn fails");
    assert_eq!(
        error.reason,
        "resource_timeout: memory did not become available within the resource wait limit: \
         macOS is short of memory; close memory-heavy applications"
    );
}

/// Splash `Engine::admit`'s `droppedLease`: a lone start whose own kept
/// table pins the pool's top extent, with nothing else to take, gives
/// the table up, takes the extent its blocks leave, and starts.
/// Mutation D2: no dropped-lease retry → red (`capacity_exhausted`).
#[cfg(target_os = "macos")]
#[test]
fn a_lone_start_drops_its_own_chain_and_starts() {
    use mlx_core::engine::governor::governor::harness::G;
    let Some((mut state, governor, io)) = ledger_state(G, 0) else {
        return;
    };
    let mut adapter = tiny_paged_adapter_with(Arc::clone(&state.inner.cache_recency), 2, 8);
    adapter.set_grow_headroom_probe_override(Some(passing()));
    adapter.set_extent_growth(2);
    assert!(adapter.try_grow_pool(2));
    adapter.begin_request(9).expect("begin");
    adapter
        .allocate_suffix_blocks_for(9, 32)
        .expect("the runway");
    let chain = tokens_of(40, 2);
    adapter.begin_request(1).expect("begin");
    adapter
        .allocate_suffix_blocks_for(1, 32)
        .expect("the extent");
    adapter.record_tokens(&chain).expect("record");
    adapter
        .register_full_blocks_for_reuse_for(1, &[], 0, false)
        .expect("publish the chain");
    adapter.release_request_for(9).expect("release");
    assert_eq!(
        adapter.free_extent_bytes(false),
        0,
        "the kept table pins it"
    );
    let pools = adapter.layer_kv_pool().total_bytes();
    io.with(|fake| fake.stats.pools = pools);
    let notified = Arc::clone(&io);
    adapter.set_pool_growth_notifier(Some(Arc::new(move |bytes| {
        notified.with(|fake| fake.stats.pools = bytes);
    })));
    state.inner.paged_adapter = Some(adapter);
    let cell = state.inner.recurrent_state_bytes();
    let model = mlx_core::engine::governor::governor::harness::model(pools + cell - 1, 0);
    state.inner.memory_registration = None;
    state.inner.memory_registration = Some(governor.register_model(model).expect("register"));
    let mut prompt = chain.clone();
    prompt.push(3);
    let (prepared, mut result) = prepared_turn(&mut state, 1, prompt);
    let turn = state.admit_prepared(prepared).ok().flatten();
    assert!(turn.is_some(), "not admitted: {:?}", result.try_recv());
    assert!(turn.expect("admitted").payload.cell.is_some());
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    assert_eq!(snapshot.blocks.total_blocks, 2, "the extent was cut");
}

/// The only running turn blocks at the max pool with nothing idle to
/// release: it fails with `capacity_exhausted`, its KV and row are
/// released, and nothing is preempted.
/// Mutation: preempt the lone turn in `drive_once` as before → red (no
/// reply: the victim waits to replay; 1 preemption).
#[cfg(target_os = "macos")]
#[test]
fn lone_blocked_turn_fails_capacity_exhausted_without_a_preempt() {
    let Some((mut state, _)) = mtp_step_state_with(64, 64) else {
        return;
    };
    let mut turn = super::speculative::tests::request(
        &mut state.inner,
        1,
        (0..40).map(|token| token % 16).collect(),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    let (reply, mut result) = tokio::sync::oneshot::channel();
    turn.payload.response = ScheduledReply::Sync(reply);
    assert_eq!(state.inner.scheduler_materialized_blocks(1), 3);
    assert_eq!(
        state.inner.scheduled_recurrent_bytes(),
        state.inner.recurrent_state_bytes()
    );
    settle_blocked_step(&mut state, turn);
    let error = result
        .try_recv()
        .expect("the turn has ended")
        .expect_err("the turn fails");
    assert!(
        error.reason.starts_with("capacity_exhausted:"),
        "{}",
        error.reason
    );
    assert_eq!(state.scheduler.stats().preemptions, 0);
    assert_eq!(state.live_turns(), 0);
    assert_eq!(state.inner.scheduler_materialized_blocks(1), 0);
    assert_eq!(state.inner.scheduled_recurrent_bytes(), 0);
}

/// The same lone blocked turn on a serving scheduler moves the governor's
/// process-wide `capacity_exhausted` counter by one; on a scratch
/// scheduler it fails the same way and moves nothing. In its own
/// process: the counter is the global governor's.
/// Mutation ms (scratch refusals counted) → red (2 ≠ 1).
#[cfg(target_os = "macos")]
#[test]
fn a_scratch_refusal_moves_no_governor_counter() {
    const NAME: &str = "hybrid_scheduler::tests::a_scratch_refusal_moves_no_governor_counter";
    if !mlx_core::test_support::in_own_process(NAME) {
        return;
    }
    let counted = || {
        mlx_core::engine::governor::governor()
            .metrics()
            .capacity_exhausted
    };
    let start = counted();
    for scratch in [false, true] {
        let Some((state, _)) = mtp_step_state_with(64, 64) else {
            return;
        };
        let (inner, _) = state.into_parts();
        let mut state = if scratch {
            HybridSchedulerState::scratch(inner)
        } else {
            HybridSchedulerState::new(inner)
        }
        .expect("state");
        let mut turn = super::speculative::tests::request(
            &mut state.inner,
            1,
            (0..40).map(|token| token % 16).collect(),
            false,
            Arc::new(AtomicBool::new(false)),
        );
        let (reply, mut result) = tokio::sync::oneshot::channel();
        turn.payload.response = ScheduledReply::Sync(reply);
        settle_blocked_step(&mut state, turn);
        let error = result
            .try_recv()
            .expect("the turn has ended")
            .expect_err("the turn fails");
        assert!(
            error.reason.starts_with("capacity_exhausted:"),
            "{}",
            error.reason
        );
        assert_eq!(counted() - start, 1, "scratch: {scratch}");
    }
}

/// Every turn takes the pool lane's one window: the plan prices the MTP
/// state and the DFlash2 state into that lane, so an MTP turn, an AR
/// turn, a DFlash2 turn, the limits the model reports and the window it
/// publishes agree. On a 64-block pool of 2 MiB blocks in the 27B's bf16
/// pages (two 64 MiB extents, 2,041 rows after the scratch). A DFlash2
/// turn one token past the window fails before it books a block.
/// Mutation O2: the dense `planned_turn_window` prices the held draft
/// state on top of the pool window for a speculative turn → red
/// (mtp < ar). Mutation O3: the DFlash2 arm of `run_paged_turn` skips
/// `preflight_paged_context` → red (the prompt reaches the prime).
#[test]
fn every_turn_takes_the_pool_window() {
    use mlx_core::engine::backend::{ChatBackend, WholeTurnArgs};
    use mlx_core::engine::plan::{
        DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPlan,
    };
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    state.inner.config.n_mtp_layers = 1;
    state.inner.config.max_position_embeddings = 4_096;
    state.inner.dflash2 = Some(
        mlx_core::models::qwen3_5::dflash2::tiny_dflash2_model_for_stepper_test(
            &state.inner.config,
        )
        .expect("tiny DFlash2 companion"),
    );
    state.inner.memory_plan = Some(mlx_core::engine::memory_plan::MemoryPlan::with_pool_window(
        64,
        2 << 20,
        0,
        2_041,
    ));
    let ar = state.scheduled_turn_window(16, false);
    let mtp = state.scheduled_turn_window(16, true);
    assert_eq!(ar, 2_041);
    assert_eq!(mtp, ar);
    assert_eq!(state.inner.paged_context_limits().1, ar);
    assert_eq!(
        state
            .inner
            .context_limits_snapshot()
            .effective_window_tokens,
        ar
    );

    let tokenizer = mlx_core::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer();
    let tokens: Vec<u32> = (0..=ar).map(|i| i % 15 + 1).collect();
    let config = mlx_core::engine::types::ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(2),
        ..Default::default()
    };
    let params = ChatBackend::resolve_params(&state.inner, &config);
    let thinking = ChatBackend::thinking_setup(&state.inner, &config);
    let mut args = WholeTurnArgs {
        tokens: &tokens,
        tokenizer: &tokenizer,
        eos_id: u32::MAX,
        config: &config,
        params: &params,
        thinking,
        plan: TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        },
        sink: None,
        cancelled: None,
        media: MediaInputs {
            images: &[],
            audio: &[],
        },
    };
    let err = match ChatBackend::run_paged_turn(&mut state.inner, &mut args) {
        Ok(_) => panic!("a DFlash2 prompt past the window must fail"),
        Err(err) => err,
    };
    assert!(
        err.reason.contains("context_length_exceeded")
            && err
                .reason
                .contains(&format!("effective active context is {ar} tokens")),
        "{}",
        err.reason
    );
    let adapter = state.inner.paged_adapter.as_ref().expect("pool");
    assert_eq!(adapter.current_token_count(), 0);
    assert!(
        adapter
            .block_table()
            .is_none_or(|table| table.num_blocks() == 0),
        "no block booked"
    );
}

/// A planned window is not capped by `MLX_PAGED_PER_SEQ_CTX`; without a
/// plan the pool window is.
/// Mutation: pass `override_cap` on the planned arm of `scheduled_window`
/// → red (1).
#[test]
fn planned_window_ignores_the_per_seq_cap() {
    assert_eq!(
        scheduled_window(262_144, Some(50_585), 1_000, Some(1)),
        50_585
    );
    assert_eq!(scheduled_window(262_144, None, 1_000, Some(1)), 1);
    assert_eq!(scheduled_window(40_960, Some(50_585), 1_000, None), 40_960);
}

/// 40 of 100 blocks, 10 free, 20 booked, 5% watermark (2 blocks'
/// worth): every grown block adds 0.95 of a block, so 13 blocks fit and
/// 12 do not.
/// Mutation: size the grow as the plain shortfall → red (12 ≠ 13).
#[test]
fn live_turn_grow_covers_the_watermark_it_raises() {
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 40,
            free_blocks: 10,
            reclaimable_blocks: 0,
            allocated_blocks: 30,
        },
        max_total_blocks: 100,
        bytes_per_block: 1_000,
    };
    let decision = engine::scheduler::MemoryAdmission {
        admitted: false,
        watermark_bytes: 2_000,
        reserved_block_bytes: 20_000,
        reserved_state_bytes: 0,
    };
    assert_eq!(grow_needed_blocks_for(&snapshot, &decision, 0.05), Some(13));
    let fits = |grown: u64| {
        let capacity = (40 + grown) * 1_000;
        let watermark = (capacity as f64 * 0.05).ceil() as u64;
        20_000 + watermark <= (10 + grown) * 1_000
    };
    assert!(fits(13) && !fits(12));
    let near_max = SchedulerCacheSnapshot {
        max_total_blocks: 45,
        ..snapshot
    };
    assert_eq!(grow_needed_blocks_for(&near_max, &decision, 0.05), None);
}

type Probe = Arc<dyn Fn(u32) -> std::result::Result<u32, String> + Send + Sync>;

// ---- the ledger's units on the scheduled lane ----

/// Qwen3.5 dense scheduler (no draft) over an `initial`-block pool
/// growing to `max`, on the model's clock, with `probe`.
fn qwen35_pool_state(
    initial: u32,
    max: u32,
    probe: Probe,
) -> Option<HybridSchedulerState<Qwen35Inner>> {
    let (mut state, _) = growable_qwen35_state()?;
    let recency = Arc::clone(&state.inner.cache_recency);
    let mut adapter = tiny_paged_adapter_with(recency, initial, max);
    adapter.set_grow_headroom_probe_override(Some(probe));
    state.inner.paged_adapter = Some(adapter);
    Some(state)
}

fn passing() -> Probe {
    Arc::new(Ok)
}

fn tokens_of(seed: u32, blocks: u32) -> Vec<u32> {
    (0..blocks * 16)
        .map(|i| (seed * 11 + i * 7) % 15 + 1)
        .collect()
}

/// Caches `tokens` as a chain nothing holds; returns its block hashes.
fn cache_dead_chain<B: HybridSchedulerBackend>(
    state: &HybridSchedulerState<B>,
    tokens: &[u32],
) -> Vec<u64> {
    let adapter = state.inner.paged_adapter().expect("paged adapter");
    let mut allocator = adapter.allocator().lock().expect("allocator");
    let blocks: Vec<_> = (0..tokens.len() / 16)
        .map(|_| allocator.allocate().expect("a chain block"))
        .collect();
    allocator
        .cache_full_blocks(tokens, &blocks, 16, &[], 0)
        .expect("cache the chain");
    for block in blocks {
        allocator.free(block);
    }
    mlx_paged_attn::chain_hashes(tokens, 16, &[], 0)
}

/// A ladder rung marking a cached `blocks`-block chain.
fn rung(
    state: &mut HybridSchedulerState<Qwen35Inner>,
    seed: u32,
    blocks: u32,
    last_used: u64,
) -> Vec<u64> {
    let tokens = tokens_of(seed, blocks);
    let hashes = cache_dead_chain(state, &tokens);
    state.inner.push_ladder_entry_for_test(
        tokens.len() as u32,
        hashes.clone(),
        tokens,
        Vec::new(),
        last_used,
    );
    hashes
}

/// A finished owned turn records its table's turn-end stamp for its
/// owner, and drops the stamps of owners no longer kept.
/// Mutations: drop the `owner_last_used` insert in `finish_completed` →
/// red (no stamp for owner 1); drop the `retain` there → red (seq 7's
/// stamp stays).
#[cfg(target_os = "macos")]
#[test]
fn finished_turn_stamps_its_owner_and_drops_stale_stamps() {
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    let mut turn = super::speculative::tests::request(
        &mut state.inner,
        1,
        (0..20).map(|token| token % 15 + 1).collect(),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    turn.payload.reuse_cache = true;
    let (reply, mut result) = tokio::sync::oneshot::channel();
    turn.payload.response = ScheduledReply::Sync(reply);
    state
        .owner_sequences
        .insert(turn.payload.owner_id.clone(), 1);
    state.owner_last_used.insert(7, 3);
    state.finish_completed(turn);
    result
        .try_recv()
        .expect("the turn replied")
        .expect("the turn completes");
    let stamp = state.owner_last_used.get(&1).copied();
    assert!(stamp.is_some(), "owner 1 is stamped");
    let table = state
        .inner
        .paged_adapter()
        .and_then(|adapter| adapter.turn_end_stamp(1));
    if table.is_some() {
        assert_eq!(stamp, table);
    }
    assert!(!state.owner_last_used.contains_key(&7));
}

/// A step whose GPU command exhausted Metal memory.
#[cfg(target_os = "macos")]
struct OutOfMemoryStep;

#[cfg(target_os = "macos")]
impl<P> StepExecutor<P> for OutOfMemoryStep {
    type Error = Error;

    fn execute(
        &mut self,
        _plan: &StepPlan,
        _running: &mut [TurnState<P>],
    ) -> std::result::Result<StepResult, Self::Error> {
        Err(Error::from_reason(
            "[METAL] Command buffer execution failed: Insufficient Memory \
             (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).",
        ))
    }
}

/// Splash's engine restart after `metal_out_of_memory`, the thread
/// kept: a step that fails with MLX's command-buffer OOM fails both
/// running turns `metal_out_of_memory:`, empties the ladder and the
/// prefix cache, and the loop goes on; a new turn on the rung's prompt
/// admits with no prefix hit.
/// Mutations K4 (the loop ends) → red; K5 (no cache reset) → red (the
/// new turn hits the cached prefix).
#[cfg(target_os = "macos")]
#[test]
fn metal_oom_fails_running_rows_and_resets_caches() {
    let Some((mut state, governor, mut replies)) = judged_state(&[1, 2]) else {
        return;
    };
    let r = *rung(&mut state, 30, 2, 0).last().expect("R");
    let Err(SchedulerError::Executor(error)) = state.step_with(&mut OutOfMemoryStep) else {
        panic!("the step fails");
    };
    assert!(matches!(
        state.executor_failed(error),
        LoopControl::Continue
    ));
    for result in &mut replies {
        let error = result
            .try_recv()
            .expect("the turn replied")
            .expect_err("the turn fails");
        assert!(
            error.reason.starts_with(
                "metal_out_of_memory: a GPU command exhausted Metal memory ([METAL] Command \
                 buffer execution failed: Insufficient Memory"
            ),
            "{}",
            error.reason
        );
    }
    assert_eq!(state.scheduler.running_len(), 0);
    assert!(!has_rung(&state, r), "the ladder is reset");
    assert_eq!(state.inner.dflash2_states.store.entries().count(), 0);
    assert_eq!(governor.metal_out_of_memory(7), 1);
    let mut prompt = tokens_of(30, 2);
    prompt.push(3);
    let (prepared, mut result) = prepared_turn(&mut state, 3, prompt);
    let turn = state
        .admit_prepared(prepared)
        .ok()
        .flatten()
        .unwrap_or_else(|| panic!("not admitted: {:?}", result.try_recv()));
    assert_eq!(
        turn.payload.prefix.effective_cached_prefix_len(),
        0,
        "no prefix hit after the reset"
    );
}

/// A step whose every row ends: row 2 with MLX's allocation failure,
/// the others as completed turns.
#[cfg(target_os = "macos")]
struct OneRowOutOfMemory;

#[cfg(target_os = "macos")]
impl<P> StepExecutor<ScheduledTurn<P>> for OneRowOutOfMemory {
    type Error = Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<ScheduledTurn<P>>],
    ) -> std::result::Result<StepResult, Self::Error> {
        for turn in running.iter_mut().filter(|turn| turn.seq_id == 2) {
            turn.payload.failure = Some(Error::from_reason(
                "[malloc] Unable to allocate 1073741824 bytes.",
            ));
        }
        Ok(StepResult {
            rows: plan
                .rows
                .iter()
                .map(|row| RowStepResult {
                    seq_id: row.seq_id,
                    num_computed_tokens: row.num_tokens,
                    generated_token: None,
                    speculative: None,
                    finished: true,
                    allocation_blocked: false,
                    prefill_micros: 0,
                    prefill_in_flight: false,
                })
                .collect(),
            executed_decode_batch: 0,
            executed_greedy_epilogue_batch: 0,
            rows_alloc_evicted: 0,
            prefill_wall_micros: 0,
            prefill_io_wait_micros: 0,
            decode_wall_micros: 0,
        })
    }
}

/// Splash restarts on `metal_out_of_memory` however the step's requests
/// ended: one row's GPU allocation failure fails the peer the same step
/// completed too, and the caches reset.
/// Mutation E4 (the step's completed peers finish before the OOM is
/// seen) → red (row 1 replies a result).
#[cfg(target_os = "macos")]
#[test]
fn one_rows_oom_fails_the_peer_its_step_completed() {
    let Some((mut state, governor, mut replies)) = judged_state(&[1, 2]) else {
        return;
    };
    // Make lane 1 a decoding lane beside prefilling lane 2 so both rows run
    // in the same step even with serial single-lane prefill planning.
    if let Some(lane1) = state.scheduler.turns_mut().find(|t| t.seq_id == 1) {
        lane1.num_computed_tokens = lane1.prompt_tokens;
        lane1.token_history.push(1);
        lane1.num_tokens = lane1.prompt_tokens + 1;
    }
    let step = state
        .step_with(&mut OneRowOutOfMemory)
        .unwrap_or_else(|_| panic!("the step runs"));
    let SchedulerAction::Stepped { completed, .. } = &step else {
        panic!("the step runs");
    };
    assert_eq!(completed.len(), 2, "both rows end in the step");
    state.settle_step(step);
    state.recover_if_gpu_oom();
    for (seq, result) in replies.iter_mut().enumerate() {
        let error = result
            .try_recv()
            .expect("the turn replied")
            .expect_err("the turn fails");
        assert!(
            error
                .reason
                .starts_with("metal_out_of_memory: a GPU command exhausted Metal memory ([malloc]"),
            "row {}: {}",
            seq + 1,
            error.reason
        );
    }
    assert_eq!(state.scheduler.running_len(), 0);
    assert_eq!(governor.metal_out_of_memory(7), 1);
}

/// The reply of a request a GPU memory restart ended.
#[cfg(target_os = "macos")]
fn assert_metal_oom(result: &mut tokio::sync::oneshot::Receiver<Result<ChatResult>>, who: &str) {
    let error = result
        .try_recv()
        .unwrap_or_else(|_| panic!("{who} replied"))
        .expect_err("the request fails");
    assert!(
        error.reason.starts_with(
            "metal_out_of_memory: a GPU command exhausted Metal memory ([METAL] Command \
             buffer execution failed: Insufficient Memory"
        ),
        "{who}: {}",
        error.reason
    );
}

/// Splash `NativeRuntime::executionFailed` around `Engine::tick`'s
/// admission: a new turn whose prefix preparation MLX failed for Metal
/// memory, and a suspended lane whose resume did, fail
/// `metal_out_of_memory:` and restart the model at once: the resident
/// lanes fail and the ladder resets.
/// Mutation E7 (a prefix preparation's error is not classified) → red
/// (the new turn gets MLX's text); E7b (the resume's is not) → red (the
/// resumed lane gets MLX's text).
#[cfg(target_os = "macos")]
#[test]
fn a_prefix_preparation_oom_restarts_the_model() {
    const OOM: &str = "[METAL] Command buffer execution failed: Insufficient Memory \
                       (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).";
    let Some((mut state, governor, mut replies)) = judged_state(&[1]) else {
        return;
    };
    let r = *rung(&mut state, 30, 2, 0).last().expect("R");
    state.prefix_failure = Some(OOM);
    let mut prompt = tokens_of(40, 2);
    prompt.push(3);
    let (prepared, mut result) = prepared_turn(&mut state, 3, prompt);
    assert!(matches!(state.admit_prepared(prepared), Ok(None)));
    assert!(state.prefix_failure.is_none(), "the prefix was prepared");
    assert_metal_oom(&mut result, "the new turn");
    assert_metal_oom(&mut replies[0], "the resident lane");
    assert_eq!(state.scheduler.running_len(), 0);
    assert!(!has_rung(&state, r), "the ladder is reset");
    assert_eq!(governor.metal_out_of_memory(7), 1);

    let Some((mut state, governor, mut replies)) = judged_state(&[1]) else {
        return;
    };
    state.row_work_ends.insert(1, 33);
    let blocked = vec![(1, kv_denial(Failure::HostPressure))];
    assert!(!state.settle_blocked(blocked, false, &[1]));
    let r = *rung(&mut state, 30, 2, 0).last().expect("R");
    governor.sleep(0.2);
    state.prefix_failure = Some(OOM);
    state.resume_preempted();
    assert!(state.prefix_failure.is_none(), "the resume was prepared");
    assert!(!state.scheduler.has_preempted());
    assert_metal_oom(&mut replies[0], "the resumed lane");
    assert!(!has_rung(&state, r), "the ladder is reset");
    assert_eq!(governor.metal_out_of_memory(7), 1);
}

/// Splash's engine restart fails every queued start: a held start's
/// prefix preparation that MLX failed for Metal memory restarts the
/// model, and a later held start the retry has not tried yet fails
/// `metal_out_of_memory:` too, never admitted without its owner.
/// Mutation HR1 (the retry takes the held starts out first) → red (the
/// later start is admitted).
#[cfg(target_os = "macos")]
#[test]
fn a_restart_fails_the_held_starts_not_yet_tried() {
    const OOM: &str = "[METAL] Command buffer execution failed: Insufficient Memory \
                       (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).";
    let Some((mut state, _governor, mut replies)) = judged_state(&[1]) else {
        return;
    };
    let mut prompt = tokens_of(40, 2);
    prompt.push(3);
    let (first, mut first_result) = prepared_turn(&mut state, 2, prompt);
    let (second, mut second_result) = prepared_turn(&mut state, 3, tokens_of(3, 1));
    state.held.push_back(first);
    state.held.push_back(second);
    state.prefix_failure = Some(OOM);
    assert!(!state.retry_held(None));
    assert!(state.prefix_failure.is_none(), "the first was prepared");
    assert_metal_oom(&mut first_result, "the first held start");
    assert_metal_oom(&mut second_result, "the second held start");
    assert_metal_oom(&mut replies[0], "the resident lane");
    assert!(state.held.is_empty());
    assert!(state.prepared_waiting.is_none());
    assert_eq!(
        state.scheduler.running_len() + state.scheduler.waiting_len(),
        0
    );
    assert!(!state.owner_sequences.contains_key("owner-3"));
}

/// A step that tells the test it runs, then waits for its release.
#[cfg(target_os = "macos")]
struct HeldStep {
    entered: std::sync::mpsc::Sender<Option<&'static Governor>>,
    governor: &'static Governor,
    release: std::sync::mpsc::Receiver<()>,
}

#[cfg(target_os = "macos")]
impl<P> StepExecutor<P> for HeldStep {
    type Error = Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<P>],
    ) -> std::result::Result<StepResult, Self::Error> {
        let _ = self.entered.send(Some(self.governor));
        let _ = self.release.recv();
        RunEveryRow.execute(plan, running)
    }
}

/// The governor's status is read from the governor alone: it returns
/// while a scheduled turn's step runs on the model thread, and its
/// accounts (the model's published ones, the MLX free pool and
/// "fixed") sum to charged.
/// Mutation Z3: the step holds what the status reads (as a status sent
/// to the model thread would wait for it) → red (no status before the
/// step is released).
#[cfg(target_os = "macos")]
#[test]
fn status_reads_while_a_turn_runs() {
    use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, model, stats};
    use std::sync::mpsc;
    let (entered, step_running) = mpsc::channel();
    let (release, held) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let Some((mut state, _)) = growable_qwen35_state() else {
            let _ = entered.send(None);
            return None;
        };
        let io = FakeIo::new(
            stats(4 * G),
            host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
        );
        io.with(|fake| fake.stats.cache = G);
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
        state.inner.memory_registration =
            Some(governor.register_model(model(16 * G, 0)).expect("register"));
        let accounts = state.inner.memory_accounts().expect("accounts");
        assert!(accounts.kv > 0, "{accounts:?}");
        governor.publish_accounts(7, accounts);
        let mut turn = super::speculative::tests::request(
            &mut state.inner,
            1,
            (0..16).collect(),
            false,
            Arc::new(AtomicBool::new(false)),
        );
        let (reply, result) = tokio::sync::oneshot::channel();
        turn.payload.response = ScheduledReply::Sync(reply);
        state.scheduler.reinstate_running(turn);
        let mut step = HeldStep {
            entered,
            governor,
            release: held,
        };
        state.step_with(&mut step).expect("the step runs");
        drop(result);
        Some(accounts)
    });
    let Some(governor) = step_running.recv().expect("the worker reports") else {
        return;
    };
    let (status_tx, status_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = status_tx.send(mlx_core::engine::governor::status::status(governor));
    });
    let status = status_rx.recv_timeout(Duration::from_secs(5));
    release.send(()).expect("release the step");
    let accounts = worker.join().expect("the worker ends").expect("accounts");
    let status = status
        .expect("the status returns while the step runs")
        .expect("a model is registered");
    let rows = &status.snapshot.ledger.accounts;
    let current = |name: &str| {
        rows.iter()
            .find(|row| row.name == name)
            .map_or(0, |row| row.bytes)
    };
    assert_eq!(current("kv"), accounts.kv, "{rows:?}");
    assert_eq!(current("free_pool"), G, "{rows:?}");
    assert!(current("fixed") > 0, "{rows:?}");
    assert_eq!(
        rows.iter().map(|row| row.bytes).sum::<u64>(),
        status.snapshot.charged,
        "{rows:?}"
    );
}

// ---- the lone blocked turn reaches in-use points (Splash `growthClass`) ----

fn has_rung(state: &HybridSchedulerState<Qwen35Inner>, final_hash: u64) -> bool {
    state
        .inner
        .ladder_entries_for_test()
        .iter()
        .any(|&(_, hash, _)| hash == final_hash)
}

/// Puts `turn` (its 40-token prompt recorded) at its 49th token, so its
/// next decode row writes into a 4th block, then runs and settles one
/// step.
#[cfg(target_os = "macos")]
fn claim_lone_step<B: HybridSchedulerBackend>(
    state: &mut HybridSchedulerState<B>,
    mut turn: TurnState<ScheduledTurn<B::PrefixState>>,
) {
    turn.token_history.extend([3; 9]);
    turn.num_computed_tokens = 48;
    turn.num_tokens = 49;
    state.scheduler.reinstate_running(turn);
    let step = state.step_with(&mut RunEveryRow).expect("a step");
    state.settle_step(step);
}

/// A running turn over a 40-token prompt (3 blocks) whose reply is
/// `result`, on a pool of exactly `max` blocks.
#[cfg(target_os = "macos")]
fn running_turn<B: HybridSchedulerBackend>(
    state: &mut HybridSchedulerState<B>,
    seq: u32,
) -> (
    TurnState<ScheduledTurn<B::PrefixState>>,
    tokio::sync::oneshot::Receiver<Result<ChatResult>>,
) {
    let mut turn = super::speculative::tests::request(
        &mut state.inner,
        seq,
        (0..40).map(|token| (token + seq) % 16).collect(),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    let (reply, result) = tokio::sync::oneshot::channel();
    turn.payload.response = ScheduledReply::Sync(reply);
    assert_eq!(state.inner.scheduler_materialized_blocks(seq), 3);
    (turn, result)
}

/// The step's only running turn T (3 blocks) claims one more block at
/// the max pool; the rest of the pool is the 2-block cache-only chain
/// of rung R, which suspended turn 7 restored from. The lone lane's
/// claim reaches R (Splash `Engine::growthClass`), takes it, and runs.
/// Mutation GC1: `growth_class` is always Ordinary → red (T fails
/// `capacity_exhausted`).
#[cfg(target_os = "macos")]
#[test]
fn lone_turn_takes_a_suspended_turns_replay_point_last() {
    let Some(mut state) = qwen35_pool_state(5, 5, passing()) else {
        return;
    };
    let (turn, mut result) = running_turn(&mut state, 1);
    let r = *rung(&mut state, 30, 2, 0).last().expect("R");
    state.inner.use_ladder_entry_for_test(7, r);
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    assert_eq!(snapshot.blocks.total_blocks, snapshot.max_total_blocks);
    let adapter = state.inner.paged_adapter().expect("paged adapter");
    assert_eq!(adapter.takeable_blocks(), 0);
    claim_lone_step(&mut state, turn);
    assert!(
        matches!(
            result.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ),
        "the turn is still running"
    );
    assert_eq!(state.scheduler.running().len(), 1);
    assert!(!has_rung(&state, r), "R was taken");
}

/// The kept prompt wins over the in-use reach: R, the replay point
/// suspended turn 7 uses, is an `InUse` unit of every claim but the one
/// whose prompt restores through it.
/// Mutation KP1: drop the `kept.keeps` filter in dense
/// `gdn_state_units` → red (R listed for its own prompt).
#[test]
fn kept_prompt_beats_in_use_reach() {
    let Some(mut state) = qwen35_pool_state(4, 4, passing()) else {
        return;
    };
    let r = *rung(&mut state, 30, 2, 0).last().expect("R");
    state.inner.use_ladder_entry_for_test(7, r);
    let mut prompt = tokens_of(30, 2);
    prompt.push(1);
    let query = VictimQuery {
        rights: mlx_core::engine::governor::ledger::TakeRights {
            in_use: true,
            certain_reuse: CertainReuse::All,
            ..Default::default()
        },
        need: Need {
            pages: 1,
            kv: true,
            ..Need::default()
        },
    };
    let listed = |kept: &[u32]| {
        state.inner.victim_units(&query, kept).into_units().into_iter().any(|unit| {
            unit.stage == Stage::InUse
                && matches!(unit.key, LedgerKey::Ladder { final_block_hash, .. } if final_block_hash == r)
        })
    };
    assert!(!listed(&prompt));
    assert!(listed(&[]));
}

/// Stored checkpoints go first among the model's units (Splash
/// `Cache::nextUnit`: `Phase::Checkpoints` before `Phase::Ordinary`),
/// ahead of an older idle owner; the rest stays in stamp order. A
/// bytes need one unit covers takes the checkpoint. A pages-only walk
/// lists no checkpoint.
/// Mutation CF1 (`SchedUnits` merges checkpoints into the stamp order)
/// → red (the owner is listed first).
#[cfg(target_os = "macos")]
#[test]
fn checkpoints_go_before_ordinary_states() {
    use mlx_core::engine::governor::ledger::TakeRights;
    use mlx_core::models::qwen3_5::dflash2_state::paged::PagedAnchor;
    use mlx_core::models::qwen3_5::dflash2_state::store::{Lineage, StateClass};
    use mlx_core::models::qwen3_5::dflash2_turn::{Keep, model_units};
    use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
    let Some(mut state) = qwen35_pool_state(8, 8, passing()) else {
        return;
    };
    drop(super::speculative::tests::request(
        &mut state.inner,
        2,
        (0..20).map(|token| 400 + token).collect(),
        false,
        Arc::new(AtomicBool::new(false)),
    ));
    state.owner_sequences.insert("idle".into(), 2);
    state.owner_last_used.insert(2, 0);
    let anchor = || PagedAnchor {
        linear: Vec::new(),
        window: Some(DraftContextWindow::new(64, 8).expect("window")),
    };
    let (ordinary, checkpoint) = (tokens_of(41, 1), tokens_of(42, 1));
    let store = &mut state.inner.dflash2_states.store;
    let o = store
        .insert(Lineage::text(&ordinary, 0), anchor(), StateClass::Ordinary)
        .expect("ordinary")
        .id;
    let c = store
        .insert(
            Lineage::text(&checkpoint, 0),
            anchor(),
            StateClass::Checkpoint,
        )
        .expect("checkpoint")
        .id;
    store.touch(c);
    let stamp = |id| store.get(id).expect("stored").last_used();
    let (o_stamp, c_stamp) = (stamp(o), stamp(c));
    assert!(o_stamp + 1 < c_stamp);
    let r = rung(&mut state, 43, 1, o_stamp + 1)[0];
    let r_key = LedgerKey::Ladder {
        owner_id: String::new(),
        prefix_len: 16,
        final_block_hash: r,
    };
    let query = |need: Need| VictimQuery {
        rights: TakeRights {
            units: true,
            certain_reuse: CertainReuse::All,
            ..TakeRights::default()
        },
        need,
    };
    let bytes = query(Need {
        bytes: 1,
        ..Need::default()
    });
    let keys = |units: Vec<Victim>| -> Vec<LedgerKey> {
        units
            .into_iter()
            .map(|unit| match unit.key {
                LedgerKey::Ladder {
                    prefix_len,
                    final_block_hash,
                    ..
                } => LedgerKey::Ladder {
                    owner_id: String::new(),
                    prefix_len,
                    final_block_hash,
                },
                key => key,
            })
            .filter(|key| *key != LedgerKey::Extent)
            .collect()
    };
    assert_eq!(
        keys(model_units(&state.inner, Keep::default(), &bytes).into_units()),
        vec![LedgerKey::Store(c), LedgerKey::Store(o), r_key.clone()]
    );
    let pages = query(Need {
        pages: 1,
        kv: true,
        host_refused: true,
        ..Need::default()
    });
    assert!(
        !keys(model_units(&state.inner, Keep::default(), &pages).into_units())
            .contains(&LedgerKey::Store(c)),
        "a pages-only walk skips checkpoints"
    );
    let mut units = SchedUnits {
        state: &mut state,
        claimant: 1,
        kept: &[],
    };
    let listed = keys(units.units(&bytes));
    assert_eq!(
        listed,
        vec![
            LedgerKey::Store(c),
            LedgerKey::Owner(2),
            LedgerKey::Store(o),
            r_key
        ]
    );
    let head = units
        .units(&bytes)
        .into_iter()
        .find(|unit| unit.key != LedgerKey::Extent)
        .expect("a unit");
    units.take(&bytes, &head);
    let after = keys(units.units(&bytes));
    assert!(!after.contains(&LedgerKey::Store(c)), "the checkpoint went");
    assert!(after.contains(&LedgerKey::Owner(2)), "the owner stays");
}

/// A state that needs a write goes after every unit that frees memory
/// now, idle owners included whatever their stamps, and after the
/// image features (Splash `Cache::peek` over `ReclaimPhase`, then
/// `MemoryLedger::Order::stage`): a need both cover takes the owner or
/// the image first, then stages the state's write.
/// Mutation NW1 (a writable state frees now, in the stamp order) → red
/// (`[StoreWrite, Idle]` with the newer owner, `[StoreWrite, Vision]`).
#[cfg(target_os = "macos")]
#[test]
fn a_state_that_needs_a_write_goes_after_vision() {
    use mlx_core::engine::governor::ledger::{
        Charge, ClaimClass, ClaimRank, ClaimSpec, FreePool, Ledger, NeedTiming, ReachClass, Room,
        take_rights,
    };
    use mlx_core::models::qwen3_5::dflash2_state::disk::tests::{
        attach_tier, test_tier, writable_anchor,
    };
    use mlx_core::models::qwen3_5::dflash2_state::store::{EntryId, Lineage, StateClass};
    use mlx_core::models::qwen3_5::dflash2_turn::{
        GrowReclaim, Keep, ModelUnits, clear_grow_reclaim_log, grow_reclaim_log,
    };
    use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
    struct NoPool;
    impl FreePool for NoPool {
        fn charge(&self) -> Charge {
            Charge::default()
        }
        fn clear(&mut self) {}
    }
    let spec = ClaimSpec {
        cls: ClaimClass::InService,
        request_id: 1,
        rank: ClaimRank::default(),
        reach: ReachClass::InUse,
        timing: NeedTiming::CanWait,
    };
    let free = |sources: &mut dyn VictimSource| {
        let probe = Need {
            bytes: 1,
            ..Need::default()
        };
        let query = VictimQuery {
            rights: take_rights(&spec, &probe, false),
            need: probe,
        };
        let bytes = sources
            .units(&query)
            .iter()
            .filter(|unit| unit.key != LedgerKey::Extent && unit.key != LedgerKey::DeadLeaves)
            .map(|unit| unit.bytes)
            .sum();
        let mut ledger = Ledger::new();
        let claim = ledger.open(spec, 7);
        clear_grow_reclaim_log();
        ledger.free(
            claim,
            Need {
                bytes,
                ..Need::default()
            },
            Room {
                bytes: 0,
                critical: false,
                exempts: false,
            },
            &mut NoPool,
            &mut [sources],
        );
        grow_reclaim_log()
    };
    let park = |state: &mut HybridSchedulerState<Qwen35Inner>| -> EntryId {
        let tokens = tokens_of(41, 1);
        cache_dead_chain(state, &tokens);
        let anchor = writable_anchor(
            &state.inner.config,
            DraftContextWindow::new(64, 8).expect("window"),
        );
        let id = state
            .inner
            .dflash2_states
            .store
            .insert(Lineage::text(&tokens, 0), anchor, StateClass::Ordinary)
            .expect("a whole-block state")
            .id;
        state.inner.sync_gdn_state_marks();
        id
    };
    let written = |state: &HybridSchedulerState<Qwen35Inner>, id: EntryId| {
        state
            .inner
            .dflash2_states
            .store
            .get(id)
            .is_some_and(|entry| entry.ram().is_none() && entry.disk().is_some())
    };
    let with_tier = |state: &mut HybridSchedulerState<Qwen35Inner>| {
        let tier = test_tier("state-tier-after-vision", 1 << 30);
        attach_tier(
            &mut state.inner.dflash2_states,
            &state.inner.config,
            state.inner.paged_adapter.as_ref().expect("pool"),
            &tier,
            DraftContextWindow::bytes(64, 8),
            8,
        );
        tier
    };

    for owner_newer in [true, false] {
        let Some(mut state) = qwen35_pool_state(8, 8, passing()) else {
            return;
        };
        let _tier = with_tier(&mut state);
        drop(super::speculative::tests::request(
            &mut state.inner,
            2,
            (0..20).map(|token| 400 + token).collect(),
            false,
            Arc::new(AtomicBool::new(false)),
        ));
        state.owner_sequences.insert("idle".into(), 2);
        let id = park(&mut state);
        let stamp = state
            .inner
            .dflash2_states
            .store
            .get(id)
            .expect("parked")
            .last_used();
        state
            .owner_last_used
            .insert(2, if owner_newer { stamp + 4 } else { 0 });
        let mut units = SchedUnits {
            state: &mut state,
            claimant: 1,
            kept: &[],
        };
        assert_eq!(
            free(&mut units),
            vec![GrowReclaim::Idle, GrowReclaim::StoreWrite],
            "owner newer: {owner_newer}"
        );
        assert!(written(&state, id));
    }

    let Some(mut state) = qwen35_pool_state(8, 8, passing()) else {
        return;
    };
    let _tier = with_tier(&mut state);
    let id = park(&mut state);
    let features = MxArray::zeros(&[1024], Some(mlx_core::array::DType::Float32)).expect("zeros");
    features.eval();
    state
        .inner
        .vision_cache
        .lock()
        .expect("vision cache")
        .insert_for_test(9, features, 4096);
    let mut units = ModelUnits {
        target: &mut state.inner,
        keep: Keep::default(),
    };
    assert_eq!(
        free(&mut units),
        vec![GrowReclaim::Vision, GrowReclaim::StoreWrite]
    );
    assert!(written(&state, id));
}

/// An idle model moves a written state's owed chain with no request:
/// each tracked landing wakes its thread (Splash `Engine::tick` polls
/// its transfers), whose tick hands the writer the next blocks, until
/// the chain is on the tier and its mark goes. An allocation polls the
/// landings and reads no block. On a persistent tier a copy ahead due
/// at 10 s is made when the monitor's wake for the model's published
/// wakeup fires (Splash `WriteBehind::nextWakeup`), with no request.
/// Mutations WK1 (the tier's landing wake is not installed) → red (no
/// wake reaches the idle model); WD2 (the tick publishes no wakeup) →
/// red (the due point is never copied).
#[cfg(target_os = "macos")]
#[test]
fn idle_model_drains_the_chain() {
    use std::sync::atomic::AtomicU32;

    use mlx_core::engine::governor::allocate::{Admission, Refusal, StateAdmission, allocate};
    use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, lane, stats};
    use mlx_core::engine::governor::governor::{Governor, ModelRegistration};
    use mlx_core::engine::governor::host::Pressure;
    use mlx_core::engine::governor::ledger::ClaimClass;
    use mlx_core::engine::governor::monitor;
    use mlx_core::models::qwen3_5::dflash2_state::disk::tests::{
        attach_tier, test_tier, writable_anchor,
    };
    use mlx_core::models::qwen3_5::dflash2_state::disk::{Staged, stage};
    use mlx_core::models::qwen3_5::dflash2_state::store::{Lineage, StateClass};
    use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
    const MODEL: u64 = 0x5713_3301;
    let Some(mut state) = qwen35_pool_state(24, 24, passing()) else {
        return;
    };
    let io = FakeIo::new(stats(G), host(32 * G, Pressure::Normal));
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
    state.inner.memory_registration = Some(
        governor
            .register_model(ModelRegistration {
                model_id: MODEL,
                hard_budget: 16 * G,
                untracked: 0,
                page_bytes: G / 4,
            })
            .expect("register"),
    );
    let tier = test_tier("state-tier-idle-drain", 1 << 30);
    attach_tier(
        &mut state.inner.dflash2_states,
        &state.inner.config,
        state.inner.paged_adapter.as_ref().expect("pool"),
        &tier,
        DraftContextWindow::bytes(64, 8),
        8,
    );
    state
        .inner
        .dflash2_states
        .disk
        .as_ref()
        .expect("tier")
        .wake_model_on_landing(MODEL);
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let direct = sender.clone();
    let wakes = Arc::new(AtomicU32::new(0));
    let counted = Arc::clone(&wakes);
    monitor::register_waker(
        MODEL,
        Box::new(move || {
            counted.fetch_add(1, Ordering::AcqRel);
            sender.send(ModelCommand::MemoryControl).is_ok()
        }),
    );

    let tokens = tokens_of(43, 20);
    cache_dead_chain(&state, &tokens);
    let anchor = writable_anchor(
        &state.inner.config,
        DraftContextWindow::new(64, 8).expect("window"),
    );
    let id = state
        .inner
        .dflash2_states
        .store
        .insert(Lineage::text(&tokens, 0), anchor, StateClass::Ordinary)
        .expect("a whole-block state")
        .id;
    state.inner.sync_gdn_state_marks();
    assert_eq!(
        stage(&mut state.inner, id, mlx_paged_attn::MakeRoom::Evict, false),
        Staged::Started
    );
    let copy = |state: &HybridSchedulerState<Qwen35Inner>| {
        state
            .inner
            .dflash2_states
            .store
            .get(id)
            .and_then(|entry| entry.disk().copied())
    };
    let drained = || assert!(tier.tier.manager.drain(std::time::Duration::from_secs(10)));
    drained();

    let written = tier.tier.manager.stats().enqueued;
    let spec = lane(ClaimClass::InService, 1, 0);
    let claim = governor.open(spec, MODEL);
    let allocation = allocate(
        claim.claim(),
        spec,
        Refusal::Settled,
        false,
        &mut SchedUnits {
            state: &mut state,
            claimant: SeqId::MAX,
            kept: &[],
        },
        |_| StateAdmission(governor.try_reserve(1)),
    );
    assert!(allocation.admission.granted());
    drop(allocation);
    drop(claim);
    assert!(
        copy(&state).is_some_and(|copy| copy.landed && copy.chain_owed),
        "the allocation polled the state's landing"
    );
    assert_eq!(
        tier.tier.manager.stats().enqueued,
        written,
        "a poll reads no block"
    );

    for _ in 0..64 {
        assert!(!receiver.is_empty(), "a landing woke the idle model");
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        drained();
        if !copy(&state).is_some_and(|copy| copy.chain_owed) {
            break;
        }
    }
    assert!(copy(&state).is_some_and(|copy| copy.landed && !copy.chain_owed));
    assert!(wakes.load(Ordering::Acquire) >= 2);
    assert_eq!(
        state
            .inner
            .paged_adapter
            .as_ref()
            .expect("pool")
            .marked_blocks(),
        0
    );

    // A copy ahead on a persistent tier, due at 10 s.
    use mlx_core::models::qwen3_5::dflash2_state::disk::tests::persistent_test_tier;
    use mlx_core::models::qwen3_5::dflash2_state::write_behind::{DELAY_SECONDS, published};
    let persistent = persistent_test_tier("state-tier-idle-copy", 1 << 30);
    attach_tier(
        &mut state.inner.dflash2_states,
        &state.inner.config,
        state.inner.paged_adapter.as_ref().expect("pool"),
        &persistent,
        DraftContextWindow::bytes(64, 8),
        8,
    );
    state
        .inner
        .dflash2_states
        .disk
        .as_ref()
        .expect("tier")
        .wake_model_on_landing(MODEL);
    let tokens = tokens_of(44, 3);
    cache_dead_chain(&state, &tokens);
    let anchor = writable_anchor(
        &state.inner.config,
        DraftContextWindow::new(64, 8).expect("window"),
    );
    let point = state
        .inner
        .dflash2_states
        .store
        .insert(Lineage::text(&tokens, 0), anchor, StateClass::Ordinary)
        .expect("a whole-block state")
        .id;
    state.inner.sync_gdn_state_marks();
    published(
        &mut state.inner.dflash2_states,
        point,
        tokens.len() as u32,
        0.0,
    );
    let copied = |state: &HybridSchedulerState<Qwen35Inner>| {
        state
            .inner
            .dflash2_states
            .store
            .get(point)
            .is_some_and(|entry| entry.disk().is_some())
    };
    while receiver.try_recv().is_ok() {}
    monitor::wake_taken(MODEL);
    direct
        .send(ModelCommand::MemoryControl)
        .expect("the model's channel");
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(!copied(&state), "not due yet");
    monitor::tick(governor);
    assert!(receiver.is_empty(), "no wake before the point falls due");
    io.with(|fake| fake.now = DELAY_SECONDS);
    monitor::tick(governor);
    assert!(!receiver.is_empty(), "the due wakeup woke the idle model");
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(copied(&state), "the due point is copied");
    monitor::forget_waker(MODEL);
}

/// MoE twin of `lone_turn_takes_a_suspended_turns_replay_point_last`.
/// Mutation GC1: `growth_class` is always Ordinary → red (T fails
/// `capacity_exhausted`).
#[cfg(target_os = "macos")]
#[test]
fn moe_lone_turn_takes_a_suspended_turns_replay_point_last() {
    if !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    let mut inner = Qwen35MoeInner::new_moe(tiny_moe_config()).expect("construct tiny MoE");
    let mut adapter = tiny_paged_adapter_with(Arc::clone(&inner.cache_recency), 5, 5);
    adapter.set_grow_headroom_probe_override(Some(passing()));
    inner.paged_adapter = Some(adapter);
    let mut state = HybridSchedulerState::new(inner).expect("construct MoE scheduler");
    let (turn, mut result) = running_turn(&mut state, 1);
    let tokens = tokens_of(30, 2);
    let hashes = cache_dead_chain(&state, &tokens);
    let r = *hashes.last().expect("R");
    state
        .inner
        .push_ladder_entry_for_test(32, hashes, tokens, Vec::new(), 0);
    state.inner.use_ladder_entry_for_test(7, r);
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("adapter");
    assert_eq!(snapshot.blocks.total_blocks, snapshot.max_total_blocks);
    let adapter = state.inner.paged_adapter().expect("paged adapter");
    assert_eq!(adapter.takeable_blocks(), 0);
    claim_lone_step(&mut state, turn);
    assert!(
        matches!(
            result.try_recv(),
            Err(tokio::sync::oneshot::error::TryRecvError::Empty)
        ),
        "the turn is still running"
    );
    assert_eq!(state.scheduler.running().len(), 1);
    assert!(
        !state
            .inner
            .ladder_entries_for_test()
            .iter()
            .any(|&(_, hash, _)| hash == r),
        "R was taken"
    );
}

/// Marked chains are out of the snapshot's reclaimable blocks.
/// Mutation: fill it from `reclaimable_blocks` (reusable) → red (2).
#[test]
fn scheduler_snapshot_counts_only_takeable_blocks() {
    let Some(state) = qwen35_pool_state(2, 2, passing()) else {
        return;
    };
    let hashes = cache_dead_chain(&state, &tokens_of(12, 2));
    let reclaimable = |state: &HybridSchedulerState<Qwen35Inner>| {
        state
            .inner
            .scheduler_cache_snapshot()
            .expect("snapshot")
            .expect("adapter")
            .blocks
            .reclaimable_blocks
    };
    let adapter = state.inner.paged_adapter().expect("paged adapter");
    adapter.set_state_marks([hashes[1]]);
    assert_eq!(reclaimable(&state), 0);
    state
        .inner
        .paged_adapter()
        .expect("paged adapter")
        .set_state_marks([]);
    assert_eq!(reclaimable(&state), 2);
}

/// Admission's must-fit hard-reject is measured against the MAX pool the
/// grow hook can reach during turn execution, not the CURRENT block
/// count. A reservation above the current pool but below the max must
/// NOT be hard-rejected at admission (the live free-blocks logic then
/// admits or defers it exactly as before); only a reservation above the
/// max is rejected, with the `context_length_exceeded` family marker
/// naming the max pool size.
#[test]
fn admission_ceiling_uses_max_pool_not_current_pool() {
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 40,
            free_blocks: 40,
            reclaimable_blocks: 0,
            allocated_blocks: 0,
        },
        max_total_blocks: 100,
        bytes_per_block: 4096,
    };
    let reservation_blocks = 70u32;
    // Guards the regression: the old current-pool ceiling would have
    // hard-rejected 70 blocks against a 40-block live pool.
    assert!(
        !reservation_fits_empty_pool(
            reservation_blocks,
            snapshot.blocks.total_blocks,
            snapshot.bytes_per_block,
            0,
        ),
        "70 blocks do not fit the CURRENT 40-block pool"
    );
    assert!(
        !exceeds_max_pool_ceiling(&snapshot, reservation_blocks, 0),
        "70 blocks fit the 100-block MAX pool: admission must not hard-reject, \
         so the turn can defer/admit while the grow hook reaches it"
    );
    assert!(
        exceeds_max_pool_ceiling(&snapshot, 101, 0),
        "101 blocks exceed the max pool: admission must reject"
    );
    let error = HybridSchedulerState::<Qwen35Inner>::context_length_exceeded_max(101, 100).reason;
    assert!(
        error.starts_with("context_length_exceeded"),
        "max-ceiling reject keeps the family marker: {error}"
    );
    assert!(
        error.contains("max pool holds 100"),
        "max-ceiling reject states the max pool size, not the current one: {error}"
    );
}

#[test]
fn reusable_keep_live_credits_prefix_match_not_mismatch() {
    assert_eq!(
        reusable_keep_live_blocks(None, 1, &[1, 2, 3], true),
        0,
        "no adapter credits 0"
    );
    let inner = match NemotronHInner::new(tiny_nemotron_paged_config()) {
        Ok(inner) => inner,
        Err(_) => {
            eprintln!(
                "skipping reusable_keep_live_credits_prefix_match_not_mismatch: inner failed"
            );
            return;
        }
    };
    let mut state = HybridSchedulerState::new(inner).expect("construct nemotron scheduler");
    let Some(adapter) = state.inner.paged_adapter_mut() else {
        eprintln!(
            "skipping reusable_keep_live_credits_prefix_match_not_mismatch: Metal unavailable"
        );
        return;
    };
    let held: Vec<u32> = (1..33).collect();
    adapter.begin_request(1).expect("begin keep-live request");
    let _ = adapter
        .find_cached_prefix(&[], &[], 0, false)
        .expect("prefix lookup");
    adapter
        .allocate_suffix_blocks(held.len() as u32)
        .expect("allocate held blocks");
    adapter.record_tokens(&held).expect("record held tokens");
    adapter
        .finalize_turn_keep_live(&[], 0)
        .expect("keep-live finalize");
    let num_blocks = adapter
        .block_table_for(1)
        .expect("keep-live table")
        .num_blocks() as u32;
    assert!(num_blocks > 0, "held tokens must occupy blocks");
    let mut continued = held.clone();
    continued.extend_from_slice(&[99, 100]);
    let mut mismatch = held.clone();
    mismatch[0] = 0;
    mismatch.extend_from_slice(&[99, 100]);
    let adapter = state.inner.paged_adapter();
    assert_eq!(
        reusable_keep_live_blocks(adapter, 1, &continued, true),
        num_blocks,
        "prompt starting with held credits num_blocks"
    );
    assert_eq!(
        reusable_keep_live_blocks(adapter, 1, &mismatch, true),
        0,
        "mismatch credits 0; prefix will rebuild"
    );
    assert_eq!(
        reusable_keep_live_blocks(adapter, 1, &continued, false),
        0,
        "!reuse credits 0"
    );
}

#[test]
fn cache_only_idle_owner_is_memory_victim_not_unit_cap_victim() {
    let inner = match NemotronHInner::new(tiny_nemotron_paged_config()) {
        Ok(inner) => inner,
        Err(_) => {
            eprintln!(
                "skipping cache_only_idle_owner_is_memory_victim_not_unit_cap_victim: inner failed"
            );
            return;
        }
    };
    if inner.paged_adapter().is_none() {
        eprintln!(
            "skipping cache_only_idle_owner_is_memory_victim_not_unit_cap_victim: Metal unavailable"
        );
        return;
    }
    let mut state = HybridSchedulerState::new(inner).expect("construct nemotron scheduler");
    state.owner_sequences.insert("cache-only".into(), 1);
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .begin_request(1)
        .expect("begin cache-only request");
    state.inner.release_scheduled_recurrent_for(1);
    assert!(
        !state.inner.has_scheduled_recurrent(1),
        "recurrent row is gone"
    );
    assert!(
        state
            .inner
            .paged_adapter()
            .and_then(|adapter| adapter.block_table_for(1))
            .is_some(),
        "block table remains after rec release"
    );
    assert!(
        state.idle_recurrent_victim(2).is_none(),
        "cache-only owner is not a unit-cap victim"
    );
    assert_eq!(
        state.idle_memory_victim(2),
        Some(1),
        "cache-only keep-live table is a memory victim"
    );
    assert!(
        state.reclaim_one_idle_scheduled(2).expect("cache release"),
        "memory-denial reclaim must unpin the cache-only table"
    );
    assert!(
        state
            .inner
            .paged_adapter()
            .and_then(|adapter| adapter.block_table_for(1))
            .is_none(),
        "reclaim unpins the keep-live table"
    );
    assert!(
        state.idle_memory_victim(2).is_none(),
        "successful cache-only reclaim must drop the victim"
    );
}

#[test]
fn exclusive_seq_zero_keep_live_is_a_memory_victim() {
    let inner = match NemotronHInner::new(tiny_nemotron_paged_config()) {
        Ok(inner) => inner,
        Err(_) => {
            eprintln!("skipping exclusive_seq_zero_keep_live_is_a_memory_victim: inner failed");
            return;
        }
    };
    if inner.paged_adapter().is_none() {
        eprintln!("skipping exclusive_seq_zero_keep_live_is_a_memory_victim: Metal unavailable");
        return;
    }
    let mut state = HybridSchedulerState::new(inner).expect("construct nemotron scheduler");
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .begin_request(0)
        .expect("exclusive lane keep-live");
    assert!(
        state.owner_sequences.is_empty(),
        "seq 0 is not entered in owner_sequences"
    );
    assert!(
        state.idle_recurrent_victim(1).is_none(),
        "seq 0 without rec is not a unit-cap victim"
    );
    assert_eq!(
        state.idle_memory_victim(1),
        Some(0),
        "exclusive keep-live table must be reclaimable"
    );
    assert!(
        state.reclaim_one_idle_scheduled(1).expect("unpin seq 0"),
        "memory-denial reclaim must unpin sequence 0"
    );
    assert!(
        state
            .inner
            .paged_adapter()
            .and_then(|adapter| adapter.block_table_for(0))
            .is_none(),
        "seq 0 table is gone after reclaim"
    );
}

#[test]
fn cache_only_unpin_that_leaves_victim_is_not_progress() {
    let inner = match NemotronHInner::new(tiny_nemotron_paged_config()) {
        Ok(inner) => inner,
        Err(_) => {
            eprintln!("skipping cache_only_unpin_that_leaves_victim_is_not_progress: inner failed");
            return;
        }
    };
    if inner.paged_adapter().is_none() {
        eprintln!(
            "skipping cache_only_unpin_that_leaves_victim_is_not_progress: Metal unavailable"
        );
        return;
    }
    let mut state = HybridSchedulerState::new(inner).expect("construct nemotron scheduler");
    state.owner_sequences.insert("cache-only".into(), 1);
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .begin_request(1)
        .expect("begin cache-only request");
    state.inner.release_scheduled_recurrent_for(1);
    assert_eq!(state.idle_memory_victim(2), Some(1));
    let mut unpin_calls = 0u32;
    let progress = state
        .reclaim_one_idle_scheduled_with(2, |_inner, victim| {
            unpin_calls += 1;
            assert_eq!(victim, 1);
            Ok(())
        })
        .expect("noop unpin is Ok");
    assert_eq!(unpin_calls, 1);
    assert!(
        !progress,
        "same idle victim after a no-op unpin is not progress"
    );
    assert_eq!(state.idle_memory_victim(2), Some(1));
}

#[test]
fn try_reserve_rejects_when_cache_only_unpin_makes_no_progress() {
    let inner = match NemotronHInner::new(tiny_nemotron_paged_config()) {
        Ok(inner) => inner,
        Err(_) => {
            eprintln!(
                "skipping try_reserve_rejects_when_cache_only_unpin_makes_no_progress: inner failed"
            );
            return;
        }
    };
    if inner.paged_adapter().is_none() {
        eprintln!(
            "skipping try_reserve_rejects_when_cache_only_unpin_makes_no_progress: Metal unavailable"
        );
        return;
    }
    let mut state = HybridSchedulerState::new(inner).expect("construct nemotron scheduler");
    state.owner_sequences.insert("cache-only".into(), 1);
    state
        .inner
        .paged_adapter_mut()
        .expect("paged adapter")
        .begin_request(1)
        .expect("begin cache-only request");
    state.inner.release_scheduled_recurrent_for(1);
    assert_eq!(state.idle_memory_victim(2), Some(1));
    let snapshot = SchedulerCacheSnapshot {
        blocks: BlockTelemetry {
            total_blocks: 100,
            free_blocks: 0,
            reclaimable_blocks: 0,
            allocated_blocks: 100,
        },
        max_total_blocks: 100,
        bytes_per_block: 4096,
    };
    let mut unpin_calls = 0u32;
    let outcome = state
        .try_reserve_reclaiming_idle_with(2, 10, 0, 0, snapshot, |_inner, victim| {
            unpin_calls += 1;
            assert!(
                unpin_calls <= 2,
                "reclaim loop must stop when the victim remains"
            );
            assert_eq!(victim, 1);
            Ok(())
        })
        .expect("noop unpin is Ok");
    assert_eq!(
        unpin_calls, 1,
        "no-progress reclaim must not retry the same victim"
    );
    assert!(
        matches!(outcome, MemoryReserveOutcome::Reject { total_blocks: 100 }),
        "no-progress reclaim must Reject, not spin: {outcome:?}"
    );
    assert_eq!(state.idle_memory_victim(2), Some(1));
}

#[test]
fn cache_owner_release_drops_history_sequence_and_recurrent_state() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("stateless-owner".into(), 9);
    state
        .owner_states
        .insert("stateless-owner".into(), vec![7, 8]);
    state
        .inner
        .activate_scheduled_recurrent(9)
        .expect("activate owner recurrent state");

    state
        .release_cache_owner_now("stateless-owner")
        .expect("release owner");

    assert!(!state.owner_sequences.contains_key("stateless-owner"));
    assert!(!state.owner_states.contains_key("stateless-owner"));
    assert!(!state.inner.has_scheduled_recurrent(9));
}

#[test]
fn failed_cache_owner_release_preserves_registries_for_retry() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("retry-owner".into(), 11);
    state
        .owner_states
        .insert("retry-owner".into(), vec![3, 5, 8]);

    let error = state
        .release_cache_owner_with("retry-owner", |_inner, seq_id, owner_state| {
            assert_eq!(seq_id, Some(11));
            assert_eq!(owner_state.map(Vec::as_slice), Some(&[3, 5, 8][..]));
            Err(Error::from_reason("injected release failure"))
        })
        .expect_err("injected release must fail");

    assert_eq!(error.reason, "injected release failure");
    assert_eq!(state.owner_sequences.get("retry-owner"), Some(&11));
    assert_eq!(
        state.owner_states.get("retry-owner").map(Vec::as_slice),
        Some(&[3, 5, 8][..])
    );

    state
        .release_cache_owner_with("retry-owner", |_inner, seq_id, owner_state| {
            assert_eq!(seq_id, Some(11));
            assert_eq!(owner_state.map(Vec::as_slice), Some(&[3, 5, 8][..]));
            Ok(())
        })
        .expect("retry release succeeds");
    assert!(!state.owner_sequences.contains_key("retry-owner"));
    assert!(!state.owner_states.contains_key("retry-owner"));
}

#[test]
fn deferred_admission_processes_idle_owner_release_behind_ordinary_work() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("completed-owner".into(), 9);
    state
        .owner_states
        .insert("completed-owner".into(), vec![7, 8]);
    state
        .inner
        .activate_scheduled_recurrent(9)
        .expect("activate completed owner recurrent state");

    let (ordinary_reply, _ordinary_result) = tokio::sync::oneshot::channel();
    state.pending.push_back(
        Qwen35Cmd::from_chat(ChatCmd::SessionStart {
            messages: Vec::new(),
            config: ChatConfig::default(),
            reply: ordinary_reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })
        .into(),
    );
    let (release_reply, mut release_result) = tokio::sync::oneshot::channel();
    state.pending.push_back(
        Qwen35Cmd::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "completed-owner".into(),
            reply: release_reply,
        })
        .into(),
    );

    assert_eq!(
        state.process_deferred_cleanup("blocked-owner"),
        DeferredCleanupProgress::OwnerReleaseProcessed
    );
    assert_eq!(
        state.pending.len(),
        1,
        "ordinary work stays queued in place"
    );
    assert!(state.pending.front().is_some_and(|command| {
        command
            .as_chat()
            .is_some_and(|chat| matches!(chat, ChatCmd::SessionStart { .. }))
    }));
    assert!(matches!(release_result.try_recv(), Ok(Ok(()))));
    assert!(!state.owner_sequences.contains_key("completed-owner"));
    assert!(!state.owner_states.contains_key("completed-owner"));
    assert!(!state.inner.has_scheduled_recurrent(9));
}

#[test]
fn deferred_cleanup_does_not_cross_an_earlier_global_reset() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("completed-owner".into(), 9);
    state
        .owner_states
        .insert("completed-owner".into(), vec![7, 8]);
    let (ordinary_reply, _ordinary_result) = tokio::sync::oneshot::channel();
    state.pending.push_back(
        Qwen35Cmd::from_chat(ChatCmd::SessionStart {
            messages: Vec::new(),
            config: ChatConfig::default(),
            reply: ordinary_reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })
        .into(),
    );
    let (reset_reply, _reset_result) = tokio::sync::oneshot::channel();
    state
        .pending
        .push_back(Qwen35Cmd::from_chat(ChatCmd::ResetCaches { reply: reset_reply }).into());
    let (release_reply, mut release_result) = tokio::sync::oneshot::channel();
    state.pending.push_back(
        Qwen35Cmd::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "completed-owner".into(),
            reply: release_reply,
        })
        .into(),
    );

    assert_eq!(
        state.process_deferred_cleanup("blocked-owner"),
        DeferredCleanupProgress::None
    );
    assert_eq!(state.pending.len(), 3);
    assert!(matches!(
        release_result.try_recv(),
        Err(tokio::sync::oneshot::error::TryRecvError::Empty)
    ));
    assert_eq!(state.owner_sequences.get("completed-owner"), Some(&9));
}

#[test]
fn deferred_cleanup_does_not_overtake_an_earlier_turn_for_the_same_owner() {
    let inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let mut state = HybridSchedulerState::new(inner).expect("construct scheduler");
    state.owner_sequences.insert("continued-owner".into(), 9);
    state
        .owner_states
        .insert("continued-owner".into(), vec![7, 8]);
    let (turn_reply, _turn_result) = tokio::sync::oneshot::channel();
    state.pending.push_back(
        Qwen35Cmd::from_chat(ChatCmd::SessionContinue {
            messages: Vec::new(),
            config: ChatConfig {
                cache_owner_id: Some("continued-owner".into()),
                ..ChatConfig::default()
            },
            reply: turn_reply,
            cancelled: Arc::new(AtomicBool::new(false)),
        })
        .into(),
    );
    let (release_reply, mut release_result) = tokio::sync::oneshot::channel();
    state.pending.push_back(
        Qwen35Cmd::from_chat(ChatCmd::ReleaseCacheOwner {
            owner_id: "continued-owner".into(),
            reply: release_reply,
        })
        .into(),
    );

    assert_eq!(
        state.process_deferred_cleanup("blocked-owner"),
        DeferredCleanupProgress::None
    );
    assert_eq!(state.pending.len(), 2);
    assert!(matches!(
        release_result.try_recv(),
        Err(tokio::sync::oneshot::error::TryRecvError::Empty)
    ));
    assert_eq!(state.owner_sequences.get("continued-owner"), Some(&9));
    assert_eq!(
        state.owner_states.get("continued-owner").map(Vec::as_slice),
        Some(&[7, 8][..])
    );
}

/// Word-level `t0`..`t15` plus `<|im_end|>` (16, outside the 16-token
/// head) and a fixed 8-token chat template.
fn vacated_stop_tokenizer() -> Arc<Qwen3Tokenizer> {
    let vocab = (0..16)
        .map(|i| format!("\"t{i}\": {i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let json = format!(
        r#"{{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {{ "type": "Whitespace" }},
            "post_processor": null,
            "decoder": null,
            "model": {{
                "type": "WordLevel",
                "vocab": {{ {vocab}, "<|im_end|>": 16 }},
                "unk_token": "t0"
            }}
        }}"#
    );
    let tokenizer = mlx_tokenizer::Tokenizer::from_bytes(json.as_bytes())
        .unwrap_or_else(|error| panic!("fixture tokenizer: {error}"));
    Arc::new(
        Qwen3Tokenizer::from_tokenizer(tokenizer, Some("t1 t2 t3 t4 t5 t6 t7 t8".to_string()))
            .expect("tokenizer"),
    )
}

fn vacated_stop_config(owner: &str) -> ChatConfig {
    ChatConfig {
        max_new_tokens: Some(40),
        temperature: Some(0.0),
        enable_mtp: Some(false),
        max_consecutive_tokens: Some(0),
        max_ngram_repeats: Some(0),
        reasoning_effort: Some("none".to_string()),
        cache_owner_id: Some(owner.to_string()),
        ..ChatConfig::default()
    }
}

fn vacated_stop_message() -> Vec<mlx_core::tokenizer::ChatMessage> {
    vec![
        serde_json::from_value(serde_json::json!({"role": "user", "content": "t1"}))
            .expect("message"),
    ]
}

fn sync_peer(owner: &str) -> (ChatCmd, tokio::sync::oneshot::Receiver<Result<ChatResult>>) {
    let (reply, result) = tokio::sync::oneshot::channel();
    let command = ChatCmd::SessionStart {
        messages: vacated_stop_message(),
        config: ChatConfig {
            max_new_tokens: Some(2),
            ..vacated_stop_config(owner)
        },
        reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    (command, result)
}

/// Splash `Engine::stop` on a suspended request: `settle` → `finish(Stop)`
/// takes no lane back. Turn A generates beside owner B, which finishes and
/// parks its recurrent row; A is preempted (its row dropped, its full
/// blocks registered) and peers C.. hold the other recurrent units. A
/// stop on A ends it "stop" on the tokens it had, the full blocks through
/// the cut stay in the cache, and B and C keep their rows. `in_reap`: the
/// pass's reap settles it at once, not its resume.
fn a_vacated_stop_completes_beside_resident_peers<B: HybridSchedulerBackend>(
    mut state: HybridSchedulerState<B>,
    in_reap: bool,
) {
    state.enabled = true;
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (plumbing, mut rx) = mlx_core::engine::napi_glue::chat_stream_plumbing();
    let mut chunks = Vec::new();
    let command = ChatCmd::StreamSessionStart {
        messages: vacated_stop_message(),
        config: vacated_stop_config("a"),
        stream_tx: plumbing.stream_tx.clone(),
        cancelled: plumbing.cancelled.clone(),
    };
    assert!(
        sender
            .send(ModelCommand::<B::FamilyCommand>::from_chat(command))
            .is_ok()
    );
    let (command, mut b_result) = sync_peer("b");
    assert!(sender.send(ModelCommand::from_chat(command)).is_ok());
    let mut b_done = None;
    for _ in 0..64 {
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        while let Ok(chunk) = rx.try_recv() {
            chunks.push(chunk);
        }
        if b_done.is_none() {
            b_done = b_result.try_recv().ok();
        }
        let seq = state.owner_sequences["a"];
        if b_done.is_some()
            && state
                .turn_mut(seq)
                .is_some_and(|turn| turn.payload.generated_tokens.len() >= 20)
        {
            break;
        }
    }
    let b = b_done
        .expect("B did not finish")
        .unwrap_or_else(|error| panic!("B failed: {}", error.reason));
    assert_eq!(b.num_tokens, 2);
    let seq = state.owner_sequences["a"];
    let seq_b = state.owner_sequences["b"];
    let (prompt, cut, salt) = {
        let turn = state.turn_mut(seq).expect("A still runs");
        (
            turn.payload.prompt_tokens.clone(),
            turn.payload.generated_tokens.clone(),
            turn.payload.params.cache_salt,
        )
    };
    assert!(cut.len() >= 20, "{} tokens", cut.len());
    assert!(state.preempt_running(seq));
    assert!(!state.inner.has_scheduled_recurrent(seq));

    // Admission waits behind a preempted turn (on-demand booking), so the
    // other resident rows are pinned for peers C.. directly.
    let mut seq_c = None;
    while state.inner.can_activate_scheduled_recurrent(seq) {
        let peer = state.next_seq_id;
        state.next_seq_id += 1;
        state.owner_sequences.insert(format!("c{peer}"), peer);
        state
            .inner
            .activate_scheduled_recurrent(peer)
            .expect("a peer takes a free unit");
        state
            .inner
            .park_active_scheduled_recurrent()
            .expect("the peer parks");
        seq_c.get_or_insert(peer);
    }
    let seq_c = seq_c.expect("at least one peer fills a unit");
    assert!(state.inner.has_scheduled_recurrent(seq_b), "B stays parked");
    assert!(
        !state.inner.can_activate_scheduled_recurrent(seq),
        "B and the peers hold every recurrent unit"
    );

    let model = state.inner.memory_model();
    assert_ne!(model, 0, "the fixture registers its memory");
    let epoch = state.memory_governor().epoch(model);
    plumbing.handle.stop();
    if in_reap {
        state.reap_cancelled_waiters();
    } else {
        state.resume_preempted();
    }
    assert!(
        state.memory_governor().epoch(model) > epoch,
        "the suspended request's end wakes the waits"
    );
    while let Ok(chunk) = rx.try_recv() {
        chunks.push(chunk);
    }
    drop(plumbing);
    let done = chunks
        .into_iter()
        .map(|chunk| chunk.unwrap_or_else(|error| panic!("stopped turn failed: {}", error.reason)))
        .find(|chunk| chunk.done)
        .expect("the stopped turn sent no done chunk");
    assert_eq!(done.finish_reason.as_deref(), Some("stop"));
    assert_eq!(done.num_tokens, Some(cut.len() as u32));
    assert!(!state.owner_sequences.contains_key("a"));

    let mut history = prompt;
    history.extend_from_slice(&cut[..cut.len() - 1]);
    let adapter = state.inner.paged_adapter().expect("adapter");
    let block_size = adapter.block_size();
    let (_, hit) =
        adapter
            .allocator()
            .lock()
            .unwrap()
            .find_longest_cache_hit(&history, block_size, &[], salt);
    assert_eq!(
        hit,
        history.len() / block_size as usize * block_size as usize
    );
    assert!(hit >= block_size as usize);

    assert!(state.inner.has_scheduled_recurrent(seq_b));
    assert!(state.inner.has_scheduled_recurrent(seq_c));
}

/// A governor of its own with room for the fixtures, and its clock.
pub(crate) fn roomy_governor() -> (
    Arc<mlx_core::engine::governor::governor::harness::FakeIo>,
    &'static mlx_core::engine::governor::governor::Governor,
) {
    use mlx_core::engine::governor::governor::Governor;
    use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, stats};
    let io = FakeIo::new(
        stats(0),
        host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
    );
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io.clone())));
    (io, governor)
}

/// Mutation F4: `finish_completed` activates the vacated turn before it
/// reads `vacated_stop` → red (the recurrent-unit cap error). SP1 (a
/// suspended request's end signals no progress) → red. PS1 (the reap
/// leaves a stopped suspended turn to its resume) → red (no wake, no
/// done chunk).
#[cfg(target_os = "macos")]
#[test]
fn a_vacated_stop_completes_beside_resident_qwen35_peers() {
    if mlx_core::test_support::paged_prefill_unsupported(
        "a_vacated_stop_completes_beside_resident_qwen35_peers",
    ) {
        return;
    }
    use mlx_core::engine::governor::governor::harness::{G, model};
    if !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    for in_reap in [false, true] {
        let mut inner = mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_inner(0x5730_0002);
        inner.tokenizer = Some(vacated_stop_tokenizer());
        inner.memory_registration = Some(
            roomy_governor()
                .1
                .register_model(model(16 * G, 0))
                .expect("register"),
        );
        a_vacated_stop_completes_beside_resident_peers(
            HybridSchedulerState::new(inner).expect("scheduler"),
            in_reap,
        );
    }
}

/// Mutation F4, SP1, PS1: as the dense test → red.
#[cfg(target_os = "macos")]
#[test]
fn a_vacated_stop_completes_beside_resident_qwen35_moe_peers() {
    if mlx_core::test_support::paged_prefill_unsupported(
        "a_vacated_stop_completes_beside_resident_qwen35_moe_peers",
    ) {
        return;
    }
    use mlx_core::engine::governor::governor::harness::{G, model};
    if !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    for in_reap in [false, true] {
        let mut inner =
            mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_moe_inner(0x5730_0003);
        inner.tokenizer = Some(vacated_stop_tokenizer());
        inner.memory_registration = Some(
            roomy_governor()
                .1
                .register_model(model(16 * G, 0))
                .expect("register"),
        );
        a_vacated_stop_completes_beside_resident_peers(
            HybridSchedulerState::new(inner).expect("scheduler"),
            in_reap,
        );
    }
}

/// Splash `NativeRuntime::executionFailed`: a GPU OOM thrown natively at
/// the first sample's eval or at the synchronize after it fails the turn
/// `metal_out_of_memory:` with MLX's text, and the ledger counts it.
/// Mutations F1_SAMPLE_EVAL (the sample eval drops its error) → red;
/// F1_SCHED_SYNC (the synchronize after the sample drops its error) → red.
#[cfg(target_os = "macos")]
#[test]
fn a_native_gpu_oom_at_the_first_sample_fails_the_turn() {
    if mlx_core::test_support::paged_prefill_unsupported(
        "a_native_gpu_oom_at_the_first_sample_fails_the_turn",
    ) {
        return;
    }
    a_native_gpu_oom_fails_the_turn(
        "scheduled_prefill_sample",
        "MLX eval failed in scheduled_prefill_sample while materializing 1 arrays: ",
    );
    a_native_gpu_oom_fails_the_turn(
        "scheduled_prefill_sample_sync",
        "MLX synchronize failed in scheduled_prefill_sample_sync: ",
    );
}

/// The same at the batched greedy decode sample: MLX throws a failed GPU
/// command's error once, so it fails the turn instead of decode going on.
/// Mutations F1_GREEDY_EVAL (the eval's error is ignored) and
/// F1_GREEDY_FALLBACK (a failed eval falls back to per-row sampling) → red.
#[cfg(target_os = "macos")]
#[test]
fn a_native_gpu_oom_at_the_decode_sample_fails_the_turn() {
    if mlx_core::test_support::paged_prefill_unsupported(
        "a_native_gpu_oom_at_the_decode_sample_fails_the_turn",
    ) {
        return;
    }
    a_native_gpu_oom_fails_the_turn(
        "scheduled_greedy_sampling",
        "MLX eval failed in scheduled_greedy_sampling while materializing 1 arrays: ",
    );
}

#[cfg(target_os = "macos")]
fn a_native_gpu_oom_fails_the_turn(at: &str, failed: &str) {
    use mlx_core::engine::governor::governor::harness::{G, model};
    if !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    const OOM: &str = "[malloc] Unable to allocate 1073741824 bytes.";
    let mut inner = mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_inner(0x5730_0002);
    inner.tokenizer = Some(vacated_stop_tokenizer());
    let governor = roomy_governor().1;
    let registration = governor.register_model(model(16 * G, 0)).expect("register");
    let model_id = registration.model_id();
    inner.memory_registration = Some(registration);
    let mut state = HybridSchedulerState::new(inner).expect("scheduler");
    state.enabled = true;
    let _armed = mlx_core::array::fail_native_call_at(at, OOM);
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (command, mut result) = sync_peer("native-oom");
    assert!(sender.send(ModelCommand::from_chat(command)).is_ok());
    let mut reply = None;
    for _ in 0..64 {
        let _ = state.drive(&mut receiver);
        if let Ok(done) = result.try_recv() {
            reply = Some(done);
            break;
        }
    }
    let Some(Err(error)) = reply else {
        panic!("{at}: the native OOM fails the turn");
    };
    assert_eq!(
        error.reason,
        metal_out_of_memory_for_test(&format!("{failed}{OOM}")),
        "{at}"
    );
    assert_eq!(governor.metal_out_of_memory(model_id), 1, "{at}");
}

/// When a running turn is stopped.
#[derive(Clone, Copy, Debug, PartialEq)]
enum StopAt {
    /// Its memory wait has not reached its retry.
    Waiting,
    /// Its memory wait is past its limit too.
    Expired,
    /// Its last prefill slice sampled a token no decode row took yet.
    FirstToken,
}

/// Splash `Engine::stop` on a running lane: `settle` ends it at the pass
/// boundary as `finish(Stop)`, and a lane whose claim waits is no
/// exception. A running turn whose memory wait has not reached its
/// retry, or has passed its limit, is stopped: the next pass ends it in
/// its step, done "stop" on the tokens it generated (Splash
/// `generatedTokens` counts the prefill's sampled token), its owner state
/// parked (a completion, not the ordinary cancel's failure, nor
/// `resource_timeout`).
fn a_stopped_running_turn_ends_in_its_step<B: HybridSchedulerBackend>(
    mut state: HybridSchedulerState<B>,
    io: &mlx_core::engine::governor::governor::harness::FakeIo,
    at: StopAt,
) {
    state.enabled = true;
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (plumbing, mut rx) = mlx_core::engine::napi_glue::chat_stream_plumbing();
    let command = ChatCmd::StreamSessionStart {
        messages: vacated_stop_message(),
        config: vacated_stop_config("a"),
        stream_tx: plumbing.stream_tx.clone(),
        cancelled: plumbing.cancelled.clone(),
    };
    assert!(
        sender
            .send(ModelCommand::<B::FamilyCommand>::from_chat(command))
            .is_ok()
    );
    let mut chunks = Vec::new();
    for _ in 0..32 {
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        while let Ok(chunk) = rx.try_recv() {
            chunks.push(chunk);
        }
        let Some(&seq) = state.owner_sequences.get("a") else {
            continue;
        };
        if state.turn_mut(seq).is_some_and(|turn| match at {
            StopAt::FirstToken => turn.token_history.len() > turn.prompt_tokens as usize,
            _ => turn.payload.generated_tokens.len() >= 3,
        }) {
            break;
        }
    }
    let seq = state.owner_sequences["a"];
    let governor = state.memory_governor();
    let model = state.inner.memory_model();
    let (now, epoch) = (governor.now(), governor.epoch(model));
    {
        let turn = state.turn_mut(seq).expect("A runs");
        if at == StopAt::FirstToken {
            assert!(turn.payload.generated_tokens.is_empty());
            assert_eq!(turn.token_history.len(), turn.prompt_tokens as usize + 1);
        } else {
            assert!(turn.payload.generated_tokens.len() >= 3);
            turn.resource_wait.retry_at = now + 1_000.0;
            turn.resource_wait.epoch = epoch;
        }
        if at == StopAt::Expired {
            turn.resource_wait.pending = false;
            turn.resource_wait.deadline = now + 1.0;
            turn.resource_wait.earlier_lane_work = 0.0;
        }
    }
    if at == StopAt::Expired {
        io.with(|state| state.now = now + 100.0);
    }
    plumbing.handle.stop();
    for _ in 0..4 {
        if state.turn_mut(seq).is_none() {
            break;
        }
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    }
    while let Ok(chunk) = rx.try_recv() {
        chunks.push(chunk);
    }
    drop(plumbing);
    let done = chunks
        .into_iter()
        .map(|chunk| chunk.unwrap_or_else(|error| panic!("stopped turn failed: {}", error.reason)))
        .find(|chunk| chunk.done)
        .expect("the stopped turn sent no done chunk");
    assert_eq!(done.finish_reason.as_deref(), Some("stop"), "{at:?}");
    if at == StopAt::FirstToken {
        assert_eq!(done.num_tokens, Some(1));
    } else {
        assert!(done.num_tokens.is_some_and(|tokens| tokens >= 3), "{at:?}");
    }
    assert_eq!(
        state.owner_sequences.get("a"),
        Some(&seq),
        "{at:?}: the stop completes and parks its owner"
    );
}

/// Mutation RS1 (the ledger's reap fails a stopped running turn as a
/// cancel) → red (the cancel error); RS2 (the step plans no stopped row
/// whose wait has not reached its retry) → red (no done chunk); FS1 (the
/// wait of a stopped turn still times out) → red (`resource_timeout`);
/// FT1 (the reap counts only decoded tokens) → red (the cancel error at
/// the first token).
#[cfg(target_os = "macos")]
#[test]
fn a_stopped_running_turn_ends_in_its_qwen35_step() {
    if mlx_core::test_support::paged_prefill_unsupported(
        "a_stopped_running_turn_ends_in_its_qwen35_step",
    ) {
        return;
    }
    use mlx_core::engine::governor::governor::harness::{G, model};
    if !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    for at in [StopAt::Waiting, StopAt::Expired, StopAt::FirstToken] {
        let mut inner = mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_inner(0x5730_0004);
        inner.tokenizer = Some(vacated_stop_tokenizer());
        let (io, governor) = roomy_governor();
        inner.memory_registration =
            Some(governor.register_model(model(16 * G, 0)).expect("register"));
        a_stopped_running_turn_ends_in_its_step(
            HybridSchedulerState::new(inner).expect("scheduler"),
            &io,
            at,
        );
    }
}

/// Mutation RS1, RS2, FS1, FT1: as the dense test → red.
#[cfg(target_os = "macos")]
#[test]
fn a_stopped_running_turn_ends_in_its_qwen35_moe_step() {
    if mlx_core::test_support::paged_prefill_unsupported(
        "a_stopped_running_turn_ends_in_its_qwen35_moe_step",
    ) {
        return;
    }
    use mlx_core::engine::governor::governor::harness::{G, model};
    if !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device() {
        return;
    }
    for at in [StopAt::Waiting, StopAt::Expired, StopAt::FirstToken] {
        let mut inner =
            mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_moe_inner(0x5730_0005);
        inner.tokenizer = Some(vacated_stop_tokenizer());
        let (io, governor) = roomy_governor();
        inner.memory_registration =
            Some(governor.register_model(model(16 * G, 0)).expect("register"));
        a_stopped_running_turn_ends_in_its_step(
            HybridSchedulerState::new(inner).expect("scheduler"),
            &io,
            at,
        );
    }
}

/// Splash restarts on `metal_out_of_memory` however the request ended: a
/// stopped turn whose prefill slice fails with a GPU OOM keeps the
/// failure that `settle_step` reads for the restart; any other slice
/// failure of the stopped turn ends it `Stop`.
/// Mutation OS1 (the stop vacates an OOM slice) → red.
#[cfg(target_os = "macos")]
#[test]
fn a_stopped_slice_keeps_its_gpu_oom() {
    let Some((mut state, _)) = growable_qwen35_state() else {
        return;
    };
    let oom = Error::from_reason(
        "[METAL] Command buffer execution failed: Insufficient Memory \
         (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).",
    );
    for (error, vacates) in [
        (oom, false),
        (Error::from_reason("prefill cancelled"), true),
    ] {
        let (plumbing, _rx) = mlx_core::engine::napi_glue::chat_stream_plumbing();
        let mut turn = decoding_turn(&mut state, 1);
        turn.payload.response = ScheduledReply::Stream(plumbing.stream_tx.clone());
        turn.payload.generated_tokens.push(3);
        plumbing.handle.stop();
        assert_eq!(
            failed_slice_vacates(&mut turn, &error),
            vacates,
            "{}",
            error.reason
        );
        assert_eq!(turn.payload.vacated_stop, vacates, "{}", error.reason);
    }
}

/// Only Qwen3.5 dense and MoE plan the measured prefill cut; every other
/// family keeps the fixed step budget.
/// Mutation M1: `new` never applies the hook → red (dense false).
#[test]
fn only_qwen35_measures_the_prefill_cut() {
    let dense = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    let dense = HybridSchedulerState::new(dense).expect("dense scheduler");
    assert!(dense.measures_prefill_cut_for_test());
    let moe = Qwen35MoeInner::new_moe(tiny_moe_config()).expect("construct tiny MoE model");
    let moe = HybridSchedulerState::new(moe).expect("MoE scheduler");
    assert!(moe.measures_prefill_cut_for_test());
    if let Ok(nemotron) = NemotronHInner::new(tiny_nemotron_paged_config()) {
        let nemotron = HybridSchedulerState::new(nemotron).expect("nemotron scheduler");
        assert!(!nemotron.measures_prefill_cut_for_test());
    }
}

/// Splash `Engine::Engine` refuses a negative or non-finite decode
/// share and defaults it to 0.5; the share a load takes is the one its
/// measured cut owes decoders.
/// Mutation D2: the dense hook ignores the load's share → red (0.5).
#[test]
fn a_load_decode_share_reaches_the_cut() {
    use mlx_core::engine::hybrid_scheduler::decode_share_option_for_test as decode_share_option;
    assert_eq!(
        decode_share_option("Qwen3.5", None).expect("unset"),
        engine::scheduler::DEFAULT_DECODE_SHARE
    );
    for refused in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(
            decode_share_option("Qwen3.5", Some(refused)).is_err(),
            "{refused}"
        );
    }
    let share = decode_share_option("Qwen3.5", Some(0.0)).expect("zero");
    let mut dense = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    dense.decode_share = share;
    let cut = dense.measured_prefill_cut().expect("dense measures");
    assert_eq!(cut.decode_share, 0.0);
    let mut moe = Qwen35MoeInner::new_moe(tiny_moe_config()).expect("construct tiny MoE model");
    moe.decode_share = share;
    let cut = moe.measured_prefill_cut().expect("MoE measures");
    assert_eq!(cut.decode_share, 0.0);
}

/// Splash `Engine::workEndOf`: a prefill row claims to its own end, cut
/// or past a pinned break, not to the next break.
/// Mutation W2: the prefill claim ends at the next pinned break → red
/// (2048 and 2048).
#[test]
fn a_prefill_claim_ends_at_its_row_end() {
    let prefill =
        TurnState::new(1, vec![1; 8192], 512, vec![2048, 4096], None, ()).expect("prefill turn");
    let row = |kind, token_start, num_tokens| engine::scheduler::StepRow {
        seq_id: 1,
        kind,
        token_start,
        num_tokens,
        cancel_snapshot: false,
    };
    assert_eq!(
        row_work_end(&row(StepKind::Prefill, 512, 512), &prefill),
        1024
    );
    assert_eq!(
        row_work_end(&row(StepKind::Prefill, 512, 2048), &prefill),
        2560
    );
    let mut decoder = TurnState::new(2, vec![1; 16], 16, Vec::new(), None, ()).expect("decoder");
    decoder.token_history.push(3);
    decoder.num_tokens = 17;
    decoder.decode_draft_allowance = 4;
    assert_eq!(row_work_end(&row(StepKind::Decode, 16, 5), &decoder), 21);
}

/// The executor's step result carries what it ran.
#[cfg(target_os = "macos")]
struct Recorded<'a, B: HybridSchedulerBackend> {
    executor: HybridStepExecutor<'a, B>,
    result: Option<StepResult>,
}

#[cfg(target_os = "macos")]
impl<B: HybridSchedulerBackend> StepExecutor<ScheduledTurn<B::PrefixState>> for Recorded<'_, B> {
    type Error = Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<ScheduledTurn<B::PrefixState>>],
    ) -> std::result::Result<StepResult, Self::Error> {
        let result = self.executor.execute(plan, running)?;
        self.result = Some(result.clone());
        Ok(result)
    }
}

/// One step of `scheduler` on `inner`'s executor: its plan and result.
#[cfg(target_os = "macos")]
fn timed_step<B: HybridSchedulerBackend>(
    scheduler: &mut Scheduler<ScheduledTurn<B::PrefixState>, (), ()>,
    inner: &mut B,
) -> (StepPlan, StepResult) {
    let mut recorded = Recorded {
        executor: HybridStepExecutor::new(inner),
        result: None,
    };
    let SchedulerAction::Stepped { plan, .. } = scheduler.drive_once(&mut recorded).unwrap() else {
        panic!("expected a step");
    };
    (plan, recorded.result.expect("the step ran"))
}

/// The step's prefill phase wall covers its prefill rows and its decode
/// phase wall its decode rows, and it times the measured unit; a
/// decode-only step has no prefill wall. No decode share, so the unit
/// owes the first lane no decode-only step.
/// Mutation T1m: the prefill wall is left 0 → red.
#[cfg(target_os = "macos")]
#[test]
fn the_step_times_its_prefill_phase() {
    use mlx_core::models::gemma4::dspark_decode::tests::seeded_tiny_paged_inner_with_draft;
    let mut inner =
        seeded_tiny_paged_inner_with_draft(1729).expect("the tiny paged gemma4 fixture");
    let mut scheduler = Scheduler::<_, (), ()>::new(2, 12)
        .unwrap()
        .with_measured_prefill_cut(MeasuredConfig {
            native_window: 262_144,
            decode_share: 0.0,
        });
    let first = super::speculative::tests::request(
        &mut inner,
        41,
        (0..7).collect(),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    scheduler.enqueue_turn(first).unwrap();
    let (plan, _) = timed_step(&mut scheduler, &mut inner);
    assert_eq!(plan.rows.len(), 1);
    assert_eq!(plan.rows[0].kind, StepKind::Prefill);
    assert_eq!(scheduler.measured_rows(), Some(7));
    let second = super::speculative::tests::request(
        &mut inner,
        42,
        (4..13).collect(),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    scheduler.enqueue_turn(second).unwrap();
    let (plan, result) = timed_step(&mut scheduler, &mut inner);
    let kinds: Vec<_> = plan.rows.iter().map(|row| (row.seq_id, row.kind)).collect();
    assert_eq!(kinds, vec![(41, StepKind::Decode), (42, StepKind::Prefill)]);
    assert!(result.rows[1].prefill_micros > 0, "{result:?}");
    assert!(result.prefill_wall_micros >= result.rows[1].prefill_micros);
    assert!(result.decode_wall_micros > 0);
    assert!(plan.contended);
    assert_eq!(scheduler.measured_rows(), Some(9));
    let (plan, result) = timed_step(&mut scheduler, &mut inner);
    assert!(plan.rows.iter().all(|row| row.kind == StepKind::Decode));
    assert_eq!(result.prefill_wall_micros, 0);
    assert!(result.decode_wall_micros > 0);
}

/// Every planned row runs; the prefill rows take `0` µs each, which is
/// also the step's prefill phase wall.
#[cfg(target_os = "macos")]
struct PrefillWall(u64);

#[cfg(target_os = "macos")]
impl<P> StepExecutor<P> for PrefillWall {
    type Error = Error;

    fn execute(
        &mut self,
        plan: &StepPlan,
        running: &mut [TurnState<P>],
    ) -> std::result::Result<StepResult, Self::Error> {
        let mut result = RunEveryRow.execute(plan, running)?;
        for (row, output) in plan.rows.iter().zip(&mut result.rows) {
            if row.kind == StepKind::Prefill {
                output.prefill_micros = self.0;
                result.prefill_wall_micros = self.0;
            }
        }
        Ok(result)
    }
}

/// A ledger state with a running prefill of `prompt_tokens`, none of
/// them computed.
#[cfg(target_os = "macos")]
fn state_prefilling(prompt_tokens: u32) -> (HybridSchedulerState<Qwen35Inner>, &'static Governor) {
    use mlx_core::engine::governor::governor::harness::G;
    let (mut state, governor, _io) = ledger_state(16 * G, 0).expect("a ledger state");
    let mut lead = super::speculative::tests::request(
        &mut state.inner,
        1,
        tokens_of(1, 1),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    lead.prompt_tokens = prompt_tokens;
    lead.num_tokens = prompt_tokens;
    state.scheduler.reinstate_running(lead);
    (state, governor)
}

/// Splash's batch completion adds a prefill command's wall to every lane
/// outside it: the step's prefill phase reaches the decoding lane's gap
/// clock, not the prefilling lane's.
/// Mutation G2: the pass keeps no prefill wall → red (0 s).
#[cfg(target_os = "macos")]
#[test]
fn a_step_prefill_wall_reaches_the_lanes_beside_it() {
    use mlx_core::engine::governor::governor::harness::G;
    let (mut state, _governor, _io) = ledger_state(16 * G, 0).expect("a ledger state");
    let decoder = decoding_turn(&mut state, 1);
    state.scheduler.reinstate_running(decoder);
    let prefill = super::speculative::tests::request(
        &mut state.inner,
        2,
        tokens_of(2, 1),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    state.scheduler.reinstate_running(prefill);
    let mut step = state.step_with(&mut PrefillWall(600_000)).expect("a step");
    let SchedulerAction::Stepped { plan, .. } = &step else {
        panic!("expected a step");
    };
    let kinds: Vec<_> = plan.rows.iter().map(|row| (row.seq_id, row.kind)).collect();
    assert_eq!(kinds, vec![(1, StepKind::Decode), (2, StepKind::Prefill)]);
    state.close_step_pass(&mut step);
    let gap = |seq_id: SeqId| {
        state
            .scheduler
            .running()
            .iter()
            .find(|turn| turn.seq_id == seq_id)
            .map(|turn| turn.payload.gap_prefill_seconds_for_test())
    };
    assert_eq!(gap(1), Some(0.6));
    assert_eq!(gap(2), Some(0.0));
}

/// Regression for mixed-pass TTFT/ITL accounting: when a pass runs decode
/// (emitting decode tokens) followed by peer prefill, the post-emission
/// `OtherPrefill` must NOT be charged to the already-emitted token's TTFT or
/// closing ITL gap, and must instead carry into the subsequent ITL gap.
#[cfg(target_os = "macos")]
#[test]
fn mixed_pass_excludes_post_emission_prefill_from_ttft_and_charges_next_gap() {
    use mlx_core::engine::governor::governor::harness::G;
    use mlx_core::engine::governor::metrics::{GapCause, TtftPart};

    struct MixedEmitExecutor {
        decode_micros: u64,
        prefill_micros: u64,
        emit_decode_token: bool,
    }

    impl<P> StepExecutor<ScheduledTurn<P>> for MixedEmitExecutor {
        type Error = Error;

        fn execute(
            &mut self,
            plan: &StepPlan,
            running: &mut [TurnState<ScheduledTurn<P>>],
        ) -> std::result::Result<StepResult, Self::Error> {
            let mut result = RunEveryRow.execute(plan, running)?;
            let mut ran_decode = false;
            for (row, output) in plan.rows.iter().zip(&mut result.rows) {
                match row.kind {
                    StepKind::Decode => {
                        ran_decode = true;
                        if self.emit_decode_token
                            && let Some(turn) = running.iter_mut().find(|t| t.seq_id == row.seq_id)
                        {
                            turn.payload.token_event_for_test();
                        }
                    }
                    StepKind::Prefill => {
                        output.prefill_micros = self.prefill_micros;
                        result.prefill_wall_micros = self.prefill_micros;
                    }
                }
            }
            if ran_decode {
                result.decode_wall_micros = self.decode_micros;
            }
            Ok(result)
        }
    }

    let (mut state, governor, io) = ledger_state(16 * G, 0).expect("a ledger state");
    let mut decoder = decoding_turn(&mut state, 1);
    decoder.payload.enable_perf_clock_for_test();
    state.scheduler.reinstate_running(decoder);
    let prefill = super::speculative::tests::request(
        &mut state.inner,
        2,
        tokens_of(2, 1),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    state.scheduler.reinstate_running(prefill);

    // Pass 1 (mixed: 40 ms decode emits lane 1's first token, then 600 ms peer prefill on lane 2).
    state.pass_start = 0.0;
    io.with(|fake| fake.now = 0.640);
    let mut step1 = state
        .step_with(&mut MixedEmitExecutor {
            decode_micros: 40_000,
            prefill_micros: 600_000,
            emit_decode_token: true,
        })
        .expect("mixed pass 1");
    let SchedulerAction::Stepped { plan, .. } = &step1 else {
        panic!("expected a stepped action");
    };
    let kinds: Vec<_> = plan.rows.iter().map(|r| (r.seq_id, r.kind)).collect();
    assert_eq!(kinds, vec![(1, StepKind::Decode), (2, StepKind::Prefill)]);
    state.close_step_pass(&mut step1);

    let lane1 = state
        .scheduler
        .running()
        .iter()
        .find(|t| t.seq_id == 1)
        .expect("lane 1");
    let (ttft1, gaps1) = lane1.payload.perf_snapshot_for_test();
    let ttft1 = ttft1.expect("lane 1 ttft snapshot");
    let gaps1 = gaps1.expect("lane 1 gap snapshot");
    assert!(
        (ttft1.decode - 40.0).abs() < 1e-6,
        "first-token TTFT decode should be 40 ms: {ttft1:?}"
    );
    assert!(
        ttft1.other_prefill.abs() < 1e-6,
        "post-emission peer prefill must not be charged to first-token TTFT: {ttft1:?}"
    );
    assert_eq!(gaps1.prefill_unit, 0, "first token has no closing gap");
    assert!(
        (lane1.payload.gap_prefill_seconds_for_test() - 0.6).abs() < 1e-9,
        "post-emission 600 ms peer prefill must carry into lane 1's next ITL gap: {}",
        lane1.payload.gap_prefill_seconds_for_test()
    );
    let gov_m1 = governor.metrics();
    assert!(
        (gov_m1.ttft_parts[TtftPart::Decode as usize] - 0.040).abs() < 1e-9,
        "governor TTFT decode: {:?}",
        gov_m1.ttft_parts
    );
    assert!(
        gov_m1.ttft_parts[TtftPart::OtherPrefill as usize].abs() < 1e-9,
        "governor TTFT other_prefill must exclude post-emission prefill: {:?}",
        gov_m1.ttft_parts
    );

    // Pass 2 (decode-only, 340 ms): lane 1 emits token 2 at t=0.980 (and pays off
    // Pass 1's prefill decode debt so Pass 3 can run a second mixed step).
    // Gap(tok1 at 0.040 -> tok2 at 0.980) = 940 ms (> 500 ms target) with 600 ms PrefillUnit!
    // Remove lane 2 so pass 2 is decode-only.
    let _ = state.scheduler.take_running(2);
    state.pass_start = 0.640;
    io.with(|fake| fake.now = 0.980);
    let mut step2 = state
        .step_with(&mut MixedEmitExecutor {
            decode_micros: 340_000,
            prefill_micros: 0,
            emit_decode_token: true,
        })
        .expect("decode pass 2");
    state.close_step_pass(&mut step2);

    let lane1 = state
        .scheduler
        .running()
        .iter()
        .find(|t| t.seq_id == 1)
        .expect("lane 1 after pass 2");
    let (_, gaps2) = lane1.payload.perf_snapshot_for_test();
    let gaps2 = gaps2.expect("lane 1 gaps after pass 2");
    assert_eq!(
        gaps2.prefill_unit, 1,
        "subsequent ITL gap must see PrefillUnit: {gaps2:?}"
    );
    assert!(
        (gaps2.prefill_ms - 600.0).abs() < 1e-6,
        "subsequent ITL gap must record 600 ms prefill: {gaps2:?}"
    );
    let gov_m2 = governor.metrics();
    assert_eq!(
        gov_m2.gaps[GapCause::PrefillUnit as usize],
        1,
        "governor gap counts: {:?}",
        gov_m2.gaps
    );
    assert!(
        (gov_m2.gap_prefill_seconds - 0.6).abs() < 1e-9,
        "governor gap_prefill_seconds: {}",
        gov_m2.gap_prefill_seconds
    );

    // Pass 3 (mixed again: 40 ms decode emits token 3 at t=1.020, then 600 ms peer prefill on lane 3).
    // Closing gap(tok2 at 0.980 -> tok3 at 1.020) = 40 ms (within target, NO prefill cause!).
    let prefill3 = super::speculative::tests::request(
        &mut state.inner,
        3,
        tokens_of(3, 1),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    state.scheduler.reinstate_running(prefill3);
    state.pass_start = 0.980;
    io.with(|fake| fake.now = 1.620);
    let mut step3 = state
        .step_with(&mut MixedEmitExecutor {
            decode_micros: 40_000,
            prefill_micros: 600_000,
            emit_decode_token: true,
        })
        .expect("mixed pass 3");
    let SchedulerAction::Stepped { plan: plan3, .. } = &step3 else {
        panic!("expected a stepped action on pass 3");
    };
    let kinds3: Vec<_> = plan3.rows.iter().map(|r| (r.seq_id, r.kind)).collect();
    assert_eq!(kinds3, vec![(1, StepKind::Decode), (3, StepKind::Prefill)]);
    state.close_step_pass(&mut step3);

    let lane1 = state
        .scheduler
        .running()
        .iter()
        .find(|t| t.seq_id == 1)
        .expect("lane 1 after pass 3");
    let (_, gaps3) = lane1.payload.perf_snapshot_for_test();
    let gaps3 = gaps3.expect("lane 1 gaps after pass 3");
    assert_eq!(
        gaps3.prefill_unit, 1,
        "40 ms closing gap before peer prefill must not count as PrefillUnit: {gaps3:?}"
    );
    assert_eq!(
        gaps3.other, 0,
        "40 ms closing gap before peer prefill must not count as Other: {gaps3:?}"
    );
    assert!(
        (lane1.payload.gap_prefill_seconds_for_test() - 0.6).abs() < 1e-9,
        "pass 3 post-emission prefill must carry into next gap: {}",
        lane1.payload.gap_prefill_seconds_for_test()
    );

    // Pass 4 (decode-only, 40 ms): lane 1 emits token 4 at t=1.660 -> 640 ms gap with PrefillUnit.
    let _ = state.scheduler.take_running(3);
    state.pass_start = 1.620;
    io.with(|fake| fake.now = 1.660);
    let mut step4 = state
        .step_with(&mut MixedEmitExecutor {
            decode_micros: 40_000,
            prefill_micros: 0,
            emit_decode_token: true,
        })
        .expect("decode pass 4");
    state.close_step_pass(&mut step4);

    let lane1 = state
        .scheduler
        .running()
        .iter()
        .find(|t| t.seq_id == 1)
        .expect("lane 1 after pass 4");
    let (_, gaps4) = lane1.payload.perf_snapshot_for_test();
    let gaps4 = gaps4.expect("lane 1 gaps after pass 4");
    assert_eq!(gaps4.prefill_unit, 2, "{gaps4:?}");
    assert!((gaps4.prefill_ms - 1200.0).abs() < 1e-6, "{gaps4:?}");
}

/// Splash `Scheduler::prefillAdmissionOrder` gates admission: a 50,000
/// token start beside a 40,000 token prefill would join a unit it does
/// not end and then wait out the other's prompt, so it stays prepared
/// and takes no memory.
/// Mutation S3: admission skips the gate → red (the start is tried).
#[cfg(target_os = "macos")]
#[test]
fn admission_holds_a_start_its_unit_would_not_serve() {
    let (mut state, _governor) = state_prefilling(40_000);
    let (prepared, _reply) = prepared_turn(&mut state, 2, vec![1; 50_000]);
    let Err(prepared) = state.admit_prepared(prepared) else {
        panic!("the start was tried");
    };
    assert!(prepared.claim.is_none());
}

/// Regression for Codex Finding 1 via `HybridSchedulerState::admission_waits`:
/// beside an exact-pinned 2,500-row leader with `chunk_rows = 4096`, a
/// 5,000-row candidate is evaluated using its leading exact slice (not its
/// 904-row tail), so `admission_waits` holds it in `SlotPrefillOrder` while
/// a 1,500-row candidate that fits within 4,096 rows is admitted immediately.
#[cfg(target_os = "macos")]
#[test]
fn admission_waits_for_exact_candidate_first_slice_with_4096_chunks() {
    let (mut state, _governor) = state_prefilling(2_500);
    state.scheduler = state.scheduler.with_measured_chunk_rows(4_096);
    {
        let leader = state
            .scheduler
            .turns_mut()
            .find(|t| t.seq_id == 1)
            .expect("leader turn");
        leader.exact_prefill_breaks = true;
        leader.pinned_prefill_breaks = vec![2_500];
    }
    let (cand_5000, _r1) = prepared_turn(&mut state, 2, vec![1; 5_000]);
    assert!(
        state.admission_waits(&cand_5000),
        "exact 5,000-row candidate must wait behind 2,500-row exact leader instead of probing its 904-row tail"
    );
    let (cand_1500, _r2) = prepared_turn(&mut state, 3, vec![1; 1_500]);
    assert!(
        !state.admission_waits(&cand_1500),
        "1,500-row candidate fits beside 2,500-row leader within 4,096 chunk rows"
    );
}

/// Splash `Engine::admitQueued` queues a start the scheduler does not
/// want, and it holds back nothing: beside a 40,000 token prefill a held
/// 50,000 token start leaves a later short start to be admitted at once.
/// Mutation AQ1: a held start is kept as a refused one → red (deferred).
#[cfg(target_os = "macos")]
#[test]
fn a_held_start_holds_back_no_later_start() {
    let (mut state, _governor) = state_prefilling(40_000);
    let (long, _long_reply) = prepared_turn(&mut state, 2, vec![1; 50_000]);
    assert!(!state.start_prepared(long));
    let (short, _short_reply) = prepared_turn(&mut state, 3, tokens_of(3, 1));
    assert!(!state.start_prepared(short));
    assert!(state.prepared_waiting.is_none());
    assert_eq!(
        state
            .held
            .iter()
            .map(|held| held.seq_id)
            .collect::<Vec<_>>(),
        vec![2]
    );
    assert!(state.scheduler.contains_seq(3));
}

/// Splash `Scheduler::complete` overtakes a queued request with each
/// prefill unit that serves a later submission; once overdue it leads,
/// so a held start is not starved by the short starts that pass it.
/// Mutation AQ2: held starts are not overtaken → red (0).
#[cfg(target_os = "macos")]
#[test]
fn a_passed_held_start_turns_overdue() {
    let (mut state, _governor) = state_prefilling(40_000);
    let (long, _long_reply) = prepared_turn(&mut state, 2, vec![1; 50_000]);
    assert!(!state.start_prepared(long));
    let (short, _short_reply) = prepared_turn(&mut state, 3, tokens_of(3, 1));
    assert!(!state.start_prepared(short));
    let step = state.step_with(&mut PrefillWall(1_000)).expect("a step");
    assert!(matches!(step, SchedulerAction::Stepped { .. }));
    state.count_held_overtakes();
    let held = state.held.front().expect("held");
    assert_eq!(held.overtaken, 1);
    assert!(state.admission_waits(held));
    state.held[0].overtaken = MAX_OVERTAKES_FOR_TEST;
    assert!(!state.admission_waits(&state.held[0]));
}

/// Splash ranks a candidate by its cached tokens: a live continuation
/// that keeps 32 of its 2,050 tokens has fewer left than a 2,047 token
/// prefill, so it leads and is served at once.
/// Mutation H1: the kept tokens are not counted → red (it waits).
#[cfg(target_os = "macos")]
#[test]
fn a_live_continuation_is_ranked_by_what_it_keeps() {
    use mlx_core::engine::governor::governor::harness::G;
    let (mut state, _governor, _io) = ledger_state(16 * G, 0).expect("a ledger state");
    let held = tokens_of(2, 2);
    let adapter = state.inner.paged_adapter_mut().expect("a paged adapter");
    adapter.begin_request(2).expect("begin keep-live request");
    adapter
        .find_cached_prefix(&[], &[], 0, false)
        .expect("prefix lookup");
    adapter
        .allocate_suffix_blocks(held.len() as u32)
        .expect("allocate held blocks");
    adapter.record_tokens(&held).expect("record held tokens");
    adapter
        .finalize_turn_keep_live(&[], 0)
        .expect("keep-live finalize");
    let mut lead = super::speculative::tests::request(
        &mut state.inner,
        1,
        tokens_of(1, 1),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    lead.prompt_tokens = 2_047;
    lead.num_tokens = 2_047;
    state.scheduler.reinstate_running(lead);
    let mut prompt = held;
    prompt.extend((0..2_018).map(|token| token % 15 + 1));
    let (mut prepared, _reply) = prepared_turn(&mut state, 2, prompt);
    prepared.admitted.params.reuse_cache = true;
    assert!(!state.admission_waits(&prepared));
}

/// Splash ranks a start by what a cache probe finds: a start whose
/// first 32 of 2,050 tokens sit under a stored state resumes there, so
/// it has fewer left than a 2,047 token prefill, leads and is served at
/// once. Once the state goes, it ranks as uncached again and waits.
#[cfg(target_os = "macos")]
#[test]
fn a_stored_state_start_is_ranked_by_what_it_resumes() {
    use mlx_core::engine::governor::governor::harness::G;
    use mlx_core::models::qwen3_5::dflash2_state::paged::PagedAnchor;
    use mlx_core::models::qwen3_5::dflash2_state::store::{Lineage, StateClass};
    use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
    let (mut state, _governor, _io) = ledger_state(16 * G, 0).expect("a ledger state");
    let stored = tokens_of(2, 2);
    let mut prompt = stored.clone();
    prompt.extend((0..2_018).map(|token| token % 15 + 1));
    let (mut prepared, _reply) = prepared_turn(&mut state, 2, prompt);
    prepared.admitted.params.reuse_cache = true;
    let anchor = PagedAnchor {
        linear: Vec::new(),
        window: Some(DraftContextWindow::new(64, 8).expect("window")),
    };
    let id = state
        .inner
        .dflash2_states
        .store
        .insert(
            Lineage::text(&stored, prepared.admitted.params.cache_salt),
            anchor,
            StateClass::Ordinary,
        )
        .expect("a stored state")
        .id;
    let mut lead = super::speculative::tests::request(
        &mut state.inner,
        1,
        tokens_of(1, 1),
        false,
        Arc::new(AtomicBool::new(false)),
    );
    lead.prompt_tokens = 2_047;
    lead.num_tokens = 2_047;
    state.scheduler.reinstate_running(lead);
    assert!(!state.admission_waits(&prepared));
    assert!(state.inner.dflash2_states.store.remove(id));
    assert!(state.admission_waits(&prepared));
}

/// Splash `Engine::admitQueued` queues a start the scheduler does not
/// want (`deferWait`): its claim stops waiting, and its wait keeps only
/// when it began.
/// Mutation D3: the held start keeps its wait → red (claim waiting).
#[cfg(target_os = "macos")]
#[test]
fn a_held_start_stops_its_memory_wait() {
    let (mut state, governor) = state_prefilling(40_000);
    let (mut prepared, _reply) = prepared_turn(&mut state, 2, vec![1; 50_000]);
    let claim = governor.open(
        mlx_core::engine::governor::governor::whole_turn_spec(0),
        state.inner.memory_model(),
    );
    let id = claim.id();
    governor.ledger(|ledger| ledger.set_waiting(id, true));
    prepared.claim = Some(claim);
    prepared.resource_wait = ResourceWait {
        reason: WaitReason::Memory,
        started: Some(1.0),
        pending: true,
        pending_since: Some(1.0),
        retry_at: 5.0,
        deadline: 31.0,
        ..ResourceWait::default()
    };
    let Err(prepared) = state.admit_prepared(prepared) else {
        panic!("the start was tried");
    };
    let waiting = governor.ledger(|ledger| ledger.claim(id).map(|state| state.waiting));
    assert_eq!(waiting, Some(false));
    assert_eq!(
        prepared.resource_wait,
        ResourceWait {
            started: Some(1.0),
            pending_since: Some(1.0),
            ..ResourceWait::default()
        }
    );
}

/// Splash `Engine::deferWait` resets a held start's allocation failure,
/// so `Engine::syncClaims` no longer counts it: a start the host refused
/// leaves the host deficit once held.
/// Mutation HD1: the held start keeps its host refusal → red (1 G).
#[cfg(target_os = "macos")]
#[test]
fn a_held_start_leaves_the_host_deficit() {
    use mlx_core::engine::governor::governor::harness::G;
    let (mut state, governor) = state_prefilling(40_000);
    let (mut prepared, _reply) = prepared_turn(&mut state, 2, vec![1; 50_000]);
    let claim = governor.open(
        mlx_core::engine::governor::governor::whole_turn_spec(0),
        state.inner.memory_model(),
    );
    let id = claim.id();
    governor.ledger(|ledger| {
        ledger.refused(
            id,
            mlx_core::engine::governor::ledger::Need {
                bytes: G,
                host_refused: true,
                ..Default::default()
            },
        );
        ledger.set_host_refused_waiting(id, true);
    });
    assert_eq!(
        governor.ledger(|ledger| ledger.host_refused_waiting_bytes()),
        G
    );
    prepared.claim = Some(claim);
    let Err(prepared) = state.admit_prepared(prepared) else {
        panic!("the start was tried");
    };
    assert!(prepared.held);
    assert_eq!(
        governor.ledger(|ledger| ledger.host_refused_waiting_bytes()),
        0
    );
}

/// Splash `Scheduler::snapshot` counts the requests not yet started: a
/// prepared start is queued, and waits for resources once refused.
/// Mutation P1: the prepared start is left out → red.
#[cfg(target_os = "macos")]
#[test]
fn the_prepared_start_is_in_the_gauges() {
    let (mut state, _governor) = state_prefilling(40_000);
    let counters = state.scheduler.counters();
    let (prepared, _reply) = prepared_turn(&mut state, 2, tokens_of(2, 1));
    state.prepared_waiting = Some(prepared);
    let gauges = |state: &HybridSchedulerState<Qwen35Inner>| {
        state.publish_gauges();
        let snapshot = counters.snapshot();
        (
            snapshot.queued,
            snapshot.waiting_resources,
            snapshot.prefilling,
        )
    };
    assert_eq!(gauges(&state), (1, 0, 1));
    state
        .prepared_waiting
        .as_mut()
        .expect("prepared")
        .resource_wait
        .reason = WaitReason::Memory;
    assert_eq!(gauges(&state), (0, 1, 1));
}

/// A model on the governor hands it its scheduler's counters when its
/// scheduler is built.
/// Mutation R1: the scheduler is not registered → red (none).
#[cfg(target_os = "macos")]
#[test]
fn a_registered_model_publishes_its_scheduler() {
    use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, model, stats};
    let io = FakeIo::new(
        stats(0),
        host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
    );
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
    let mut inner = Qwen35Inner::new(tiny_config()).expect("construct tiny dense model");
    inner.memory_registration = Some(governor.register_model(model(16 * G, 0)).expect("register"));
    let model_id = inner.memory_model();
    let _state = HybridSchedulerState::new(inner).expect("construct Qwen3.5 scheduler");
    let schedulers = governor.schedulers();
    assert_eq!(schedulers.len(), 1);
    assert_eq!(schedulers[0].model_id, model_id);
}

// ---- the pass budget and the parked-restore landing ----

#[cfg(target_os = "macos")]
type Qwen35Channel = (
    tokio::sync::mpsc::UnboundedSender<Qwen35Cmd>,
    tokio::sync::mpsc::UnboundedReceiver<Qwen35Cmd>,
);

#[cfg(target_os = "macos")]
fn chat_start(
    owner: &str,
    max_new_tokens: i32,
) -> (ChatCmd, tokio::sync::oneshot::Receiver<Result<ChatResult>>) {
    let (reply, result) = tokio::sync::oneshot::channel();
    let command = ChatCmd::SessionStart {
        messages: vacated_stop_message(),
        config: ChatConfig {
            max_new_tokens: Some(max_new_tokens),
            ..vacated_stop_config(owner)
        },
        reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    (command, result)
}

/// The tokens `owner`'s turn generated so far; 0 when it has none.
#[cfg(target_os = "macos")]
fn generated(state: &mut HybridSchedulerState<Qwen35Inner>, owner: &str) -> usize {
    let Some(&seq) = state.owner_sequences.get(owner) else {
        return 0;
    };
    state
        .turn_mut(seq)
        .map_or(0, |turn| turn.payload.generated_tokens.len())
}

/// A Qwen3.5 scheduler on a governor with a fake clock; with
/// `decoding`, lane "a" (40 tokens) runs and has decoded 3 tokens.
#[cfg(target_os = "macos")]
#[allow(clippy::type_complexity)]
fn budget_state(
    name: &str,
    decoding: bool,
) -> Option<(
    HybridSchedulerState<Qwen35Inner>,
    Arc<mlx_core::engine::governor::governor::harness::FakeIo>,
    Qwen35Channel,
    Option<tokio::sync::oneshot::Receiver<Result<ChatResult>>>,
)> {
    use mlx_core::engine::governor::governor::harness::{G, model};
    if mlx_core::test_support::paged_prefill_unsupported(name)
        || !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device()
    {
        return None;
    }
    let mut inner = mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_inner(0x5730_0201);
    inner.tokenizer = Some(vacated_stop_tokenizer());
    inner.grant_scheduled_lanes(4);
    let (io, governor) = roomy_governor();
    inner.memory_registration = Some(governor.register_model(model(16 * G, 0)).expect("register"));
    let mut state = HybridSchedulerState::new(inner).expect("scheduler");
    state.enabled = true;
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    if !decoding {
        return Some((state, io, (sender, receiver), None));
    }
    let (command, result) = chat_start("a", 40);
    assert!(sender.send(ModelCommand::from_chat(command)).is_ok());
    for _ in 0..64 {
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        if generated(&mut state, "a") >= 3 {
            return Some((state, io, (sender, receiver), Some(result)));
        }
    }
    panic!("lane a never decoded");
}

/// Each prefix prepare costs `ms` on the fake clock; the returned
/// counter counts them.
#[cfg(target_os = "macos")]
fn costly_prepares(
    state: &mut HybridSchedulerState<Qwen35Inner>,
    io: &Arc<mlx_core::engine::governor::governor::harness::FakeIo>,
    ms: f64,
) -> Arc<std::sync::atomic::AtomicU32> {
    let starts = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let (clock, counted) = (Arc::clone(io), Arc::clone(&starts));
    state.after_prefix_prepare = Some(Box::new(move || {
        counted.fetch_add(1, Ordering::SeqCst);
        clock.with(|fake| fake.now += ms / 1000.0);
    }));
    starts
}

/// Beside a decoding lane, a start whose prepare took 60 ms
/// ends the pass's prefix work. The second start that arrived with it
/// stays queued, not rendered and not refused, while the lane decodes
/// in that pass's step; it starts in the next pass.
#[cfg(target_os = "macos")]
#[test]
fn two_starts_beside_a_running_lane_have_a_decode_step_between_them() {
    let Some((mut state, io, (sender, mut receiver), _a)) = budget_state(
        "two_starts_beside_a_running_lane_have_a_decode_step_between_them",
        true,
    ) else {
        return;
    };
    let starts = costly_prepares(&mut state, &io, 60.0);
    let (b, _b) = chat_start("b", 2);
    let (c, _c) = chat_start("c", 2);
    assert!(sender.send(ModelCommand::from_chat(b)).is_ok());
    assert!(sender.send(ModelCommand::from_chat(c)).is_ok());
    let before = generated(&mut state, "a");
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert_eq!(starts.load(Ordering::SeqCst), 1, "one start in the pass");
    assert!(state.prefix_spent_ms >= PREFIX_PASS_MS);
    assert_eq!(state.pending.len(), 1, "the second start stays queued");
    assert!(
        state.prepared_waiting.is_none() && state.held.is_empty(),
        "a start the budget defers is not refused"
    );
    assert!(!state.owner_sequences.contains_key("c"), "nor rendered");
    assert!(
        generated(&mut state, "a") > before,
        "the lane decoded in the pass's step"
    );
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(state.pending.is_empty(), "the second start ran next pass");
}

/// The held starts obey the same budget: one 60 ms start ends the
/// pass's starts; the start held after it keeps its place, its hold
/// unchanged, and is tried in the next pass.
#[cfg(target_os = "macos")]
#[test]
fn held_starts_obey_the_pass_budget() {
    let Some((mut state, io, _channel, _a)) =
        budget_state("held_starts_obey_the_pass_budget", true)
    else {
        return;
    };
    let starts = costly_prepares(&mut state, &io, 60.0);
    let (first, _first) = prepared_turn(&mut state, 90, tokens_of(5, 1));
    let (second, _second) = prepared_turn(&mut state, 91, tokens_of(6, 1));
    state.held.push_back(first);
    state.held.push_back(second);
    state.prefix_spent_ms = 0.0;
    assert!(!state.retry_held(None));
    assert_eq!(starts.load(Ordering::SeqCst), 1, "one held start ran");
    assert_eq!(state.held.len(), 1);
    assert_eq!(state.held[0].seq_id, 91);
    assert!(!state.held[0].held, "the budget did not hold it");
    assert!(state.held[0].resource_wait.reason == WaitReason::None);
    assert!(state.prepared_waiting.is_none());
    state.prefix_spent_ms = 0.0;
    assert!(!state.retry_held(None));
    assert!(
        starts.load(Ordering::SeqCst) == 2 || state.held.iter().any(|held| held.held),
        "the next pass tries it"
    );
}

/// Lone behaviour: with nothing running there is no budget and no
/// clock read. Two starts that arrive together on an idle model both
/// start in the first pass, however long their prepares
/// take; the first takes the lone prepare, the second (beside the
/// first, admitted) the contended one.
#[cfg(target_os = "macos")]
#[test]
fn a_lone_start_takes_the_unbudgeted_path() {
    let Some((mut state, io, (sender, mut receiver), _)) =
        budget_state("a_lone_start_takes_the_unbudgeted_path", false)
    else {
        return;
    };
    let starts = costly_prepares(&mut state, &io, 60.0);
    let (b, _b) = chat_start("b", 2);
    let (c, _c) = chat_start("c", 2);
    assert!(sender.send(ModelCommand::from_chat(b)).is_ok());
    assert!(sender.send(ModelCommand::from_chat(c)).is_ok());
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert_eq!(starts.load(Ordering::SeqCst), 2, "both start in one pass");
    assert!(state.pending.is_empty());
    assert_eq!(state.prefix_spent_ms, 0.0, "nothing ran: nothing charged");
    assert_eq!(state.contended_prepares, 1, "only the second is beside");
}

/// The state tier's tick counts against the pass's prefix budget: a
/// tick of 60 ms beside a decoding lane leaves no budget for a start,
/// which stays queued while the lane decodes in that pass's step.
#[cfg(target_os = "macos")]
#[test]
fn the_state_tick_counts_against_the_pass_budget() {
    let Some((mut state, io, (sender, mut receiver), _a)) =
        budget_state("the_state_tick_counts_against_the_pass_budget", true)
    else {
        return;
    };
    let starts = costly_prepares(&mut state, &io, 0.0);
    let clock = Arc::clone(&io);
    state.after_state_tick = Some(Box::new(move || {
        clock.with(|fake| fake.now += 0.060);
    }));
    let (b, _b) = chat_start("b", 2);
    assert!(sender.send(ModelCommand::from_chat(b)).is_ok());
    let before = generated(&mut state, "a");
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(
        state.prefix_spent_ms >= PREFIX_PASS_MS,
        "the tick was charged"
    );
    assert_eq!(starts.load(Ordering::SeqCst), 0, "no start in the pass");
    assert_eq!(state.pending.len(), 1, "the start stays queued");
    assert!(
        generated(&mut state, "a") > before,
        "the lane decoded in the pass's step"
    );
}

/// A landing runs in its parked turn's context. Lane "a" is
/// active when Y lands: the helper activates Y first, installs Y's
/// owner state, and a landing that writes the active sequence's GDN
/// cells leaves lane a's cells and KV bit for bit. A landing error
/// ends the turn through `take_waiting` + `finish_completed`.
#[cfg(target_os = "macos")]
#[test]
fn a_landing_runs_in_its_turns_context_and_leaves_the_other_lanes_alone() {
    use mlx_core::models::qwen3_5::dflash2_decode::paged_dflash2_tests::cell_bits;
    let Some((mut state, _io, _channel, _a)) = budget_state(
        "a_landing_runs_in_its_turns_context_and_leaves_the_other_lanes_alone",
        true,
    ) else {
        return;
    };
    let a = state.owner_sequences["a"];
    let y = state.next_seq_id;
    state.next_seq_id += 1;
    let prompt = tokens_of(7, 2);
    let y_cancel = Arc::new(AtomicBool::new(false));
    let mut turn = super::speculative::tests::request(
        &mut state.inner,
        y,
        prompt.clone(),
        false,
        Arc::clone(&y_cancel),
    );
    let (reply, mut ended) = tokio::sync::oneshot::channel();
    turn.payload.response = ScheduledReply::Sync(reply);
    let owner = turn.payload.owner_id.clone();
    state.owner_sequences.insert(owner.clone(), y);
    state.owner_states.insert(owner, vec![5, 6, 7]);
    state.scheduler.enqueue_turn(turn).expect("enqueue");
    state.scheduler.park_waiting_for_ssd(y).expect("park");

    HybridSchedulerBackend::activate_paged_seq(&mut state.inner, a).expect("a active");
    state.inner.turn_cancel = Some(Arc::new(AtomicBool::new(false)));
    let cells = cell_bits(state.inner.caches.as_ref().expect("a's cells")).unwrap();
    let kv = state
        .inner
        .paged_adapter()
        .and_then(|adapter| adapter.current_token_count_for(a));
    let landed = state.land_parked_restore(y, |inner, tokens, history, replay| {
        assert_eq!(inner.active_scheduled_seq, Some(y), "Y is active");
        assert!(
            inner
                .turn_cancel
                .as_ref()
                .is_some_and(|flag| Arc::ptr_eq(flag, &y_cancel)),
            "the landing sees Y's cancel flag"
        );
        assert_eq!(inner.cached_token_history, vec![5, 6, 7]);
        assert_eq!(history, &[5, 6, 7]);
        assert_eq!(tokens, &prompt[..]);
        assert!(!replay);
        inner.caches.as_mut().expect("Y's cells").reverse();
        Ok(11u32)
    });
    assert_eq!(landed.expect("landed"), 11);
    HybridSchedulerBackend::activate_paged_seq(&mut state.inner, a).expect("a active");
    assert!(
        cell_bits(state.inner.caches.as_ref().expect("a's cells")).unwrap() == cells,
        "lane a's cells are untouched"
    );
    assert_eq!(
        state
            .inner
            .paged_adapter()
            .and_then(|adapter| adapter.current_token_count_for(a)),
        kv
    );

    let failure = state.landing_failed(y, Error::from_reason("landing failed"));
    let Some((error, gpu_oom)) = failure else {
        panic!("a plain error ends the turn");
    };
    assert!(!gpu_oom);
    state.fail_parked(y, error);
    assert!(state.scheduler.turns().all(|turn| turn.seq_id != y));
    let reply = ended.try_recv().expect("the turn ended");
    assert_eq!(reply.expect_err("it failed").reason, "landing failed");
    assert!(state.scheduler.turns().any(|turn| turn.seq_id == a));
}

#[cfg(target_os = "macos")]
#[test]
fn synchronize_and_maybe_clear_cache_checked_fails_generation_stream_without_clearing_cache() {
    use mlx_core::array::memory::TEST_CLEAR_CACHE_CALLS;

    if !mlx_core::models::forward::supports_secondary_gpu_streams() {
        return;
    }
    let gen_stream = Stream::generation();
    let active_default = Stream::default(mlx_core::accelerator::default_stream_device());
    assert_ne!(
        gen_stream.inner.index, active_default.inner.index,
        "generation stream must be distinct from the default GPU stream"
    );

    let clears_before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    {
        let _armed = mlx_core::array::fail_native_call_at(
            "test_sched_gen_stream_sync_fail",
            "synthetic metal oom on generation stream",
        );
        let err = synchronize_and_maybe_clear_cache_checked(
            gen_stream,
            "test_sched_gen_stream_sync_fail",
        )
        .expect_err("distinct generation_stream sync failure must propagate");
        assert!(
            err.reason
                .contains("synthetic metal oom on generation stream"),
            "unexpected error: {}",
            err.reason
        );
    }
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before,
        "failed generation_stream sync must return Err without wiping cache"
    );
    synchronize_and_maybe_clear_cache_checked(gen_stream, "test_sched_gen_stream_sync_fail")
        .expect("unarmed synchronize succeeds");
}

#[cfg(target_os = "macos")]
#[test]
fn synchronize_and_maybe_clear_cache_checked_gates_metal_clear_on_threshold() {
    use mlx_core::array::memory::{TEST_CLEAR_CACHE_CALLS, TEST_TRIM_CACHE_CALLS};

    if !mlx_core::accelerator::metal_ops_available() {
        return;
    }
    let default_stream = Stream::default(mlx_core::accelerator::default_stream_device());
    // Start from an empty freelist so `get_cache_memory()` is well below
    // `metal_cache_clear_threshold_bytes()`.
    mlx_core::array::clear_cache();
    assert!(
        mlx_core::array::get_cache_memory() <= metal_cache_clear_threshold_bytes_for_test(),
        "freshly cleared Metal cache must be below clear threshold"
    );
    let clears_before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    let trims_before = TEST_TRIM_CACHE_CALLS.with(std::cell::Cell::get);
    synchronize_and_maybe_clear_cache_checked(default_stream, "test_metal_below_threshold")
        .expect("below-threshold Metal sync succeeds");
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before,
        "below-threshold Metal sync must keep warm freelist without calling clear_cache"
    );
    assert_eq!(
        TEST_TRIM_CACHE_CALLS.with(std::cell::Cell::get),
        trims_before,
        "below-threshold Metal sync must skip trim_cache on the fast path"
    );

    // A failing default-stream sync must still clear cache on error.
    let clears_before_err = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    {
        let _armed = mlx_core::array::fail_native_call_at(
            "test_metal_sync_err_clears",
            "synthetic metal oom on default stream",
        );
        let err = synchronize_default_and_maybe_clear_cache_checked("test_metal_sync_err_clears")
            .expect_err("default-stream sync failure must propagate");
        assert!(
            err.reason.contains("synthetic metal oom on default stream"),
            "unexpected error: {}",
            err.reason
        );
    }
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before_err + 1,
        "default-stream sync failure must still clear Metal cache"
    );
}

#[test]
fn synchronize_and_maybe_clear_cache_checked_gates_cuda_trim_on_threshold() {
    use mlx_core::array::memory::{
        SoftTrimPhase, TEST_CLEAR_CACHE_CALLS, TEST_TRIM_CACHE_CALLS, soft_trim_bounds,
    };

    if !mlx_core::accelerator::cuda_ops_available() {
        return;
    }
    let default_stream = Stream::default(mlx_core::accelerator::default_stream_device());
    mlx_core::array::clear_cache();
    let (high_water, _) = soft_trim_bounds(SoftTrimPhase::Prefill);
    assert!(
        mlx_core::array::memory::cache_memory_bytes() <= high_water,
        "freshly cleared CUDA cache must be below soft-trim high-water mark"
    );
    let clears_before = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    let trims_before = TEST_TRIM_CACHE_CALLS.with(std::cell::Cell::get);
    synchronize_and_maybe_clear_cache_checked(default_stream, "test_cuda_below_threshold")
        .expect("below-threshold CUDA sync succeeds");
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before,
        "below-threshold CUDA sync must keep warm freelist without calling clear_cache"
    );
    assert_eq!(
        TEST_TRIM_CACHE_CALLS.with(std::cell::Cell::get),
        trims_before,
        "below-threshold CUDA sync must skip trim_cache on the fast path"
    );

    // A failing default-stream sync must still clear cache on error.
    let clears_before_err = TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    {
        let _armed = mlx_core::array::fail_native_call_at(
            "test_cuda_sync_err_clears",
            "synthetic cuda oom on default stream",
        );
        let err = synchronize_default_and_maybe_clear_cache_checked("test_cuda_sync_err_clears")
            .expect_err("default-stream sync failure must propagate");
        assert!(
            err.reason.contains("synthetic cuda oom on default stream"),
            "unexpected error: {}",
            err.reason
        );
    }
    assert_eq!(
        TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get),
        clears_before_err + 1,
        "default-stream sync failure must still clear CUDA cache"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn first_token_device_rows_preserves_support_determinism_and_fallbacks() {
    use mlx_core::array::DType;
    use mlx_core::sampling::SamplingConfig;
    use rand::{RngExt, SeedableRng};

    if !mlx_core::accelerator::metal_ops_available()
        || !unsafe { mlx_sys::mlx_dflash2_sampled_rows_supported() }
        || !default_filter_order_for_test()
    {
        return;
    }
    let vocab = 1024usize;
    let mut raw = vec![-12.0f32; vocab];
    for (idx, val) in [(7, 4.5f32), (42, 4.1), (119, 3.8), (512, 3.4), (999, 2.9)] {
        raw[idx] = val;
    }
    let logits_bf16 = MxArray::from_float32(&raw, &[1, 1, vocab as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let logits_2d = logits_bf16.reshape(&[1, vocab as i64]).unwrap();
    let logits_1d = logits_bf16.reshape(&[vocab as i64]).unwrap();

    for config in [
        SamplingConfig {
            temperature: Some(0.6),
            top_k: Some(4),
            top_p: Some(0.95),
            min_p: Some(0.0),
        },
        SamplingConfig {
            temperature: Some(0.8),
            top_k: Some(0),
            top_p: Some(0.9),
            min_p: Some(0.05),
        },
    ] {
        let ref_dist = mlx_core::sampling::sampling_distribution(&logits_2d, Some(config))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        for row in [&logits_bf16, &logits_2d, &logits_1d] {
            let mut r1 = rand::rngs::StdRng::seed_from_u64(0xCAFE_1234);
            let mut r2 = rand::rngs::StdRng::seed_from_u64(0xCAFE_1234);
            let t1 = try_sample_first_token_device_rows(row, Some(config), &mut r1)
                .unwrap()
                .expect("BF16 single row must take device_rows path");
            let t2 = try_sample_first_token_device_rows(row, Some(config), &mut r2)
                .unwrap()
                .expect("BF16 single row must take device_rows path");
            assert_eq!(t1.dtype().unwrap(), DType::Int32);
            assert_eq!(t1.shape().unwrap().as_ref(), [1]);
            let id1 = t1.item_at_int32(0).unwrap();
            let id2 = t2.item_at_int32(0).unwrap();
            assert_eq!(id1, id2, "same seed must repeat drawn token");
            assert!(
                (0..vocab as i32).contains(&id1) && ref_dist[id1 as usize] > 0.0,
                "drawn token {id1} must lie in positive support (prob={})",
                ref_dist.get(id1 as usize).copied().unwrap_or(-1.0)
            );
        }
    }

    // All -inf logits must return -1 (same invalid-mass sentinel as dense draw).
    let empty = MxArray::from_float32(&vec![f32::NEG_INFINITY; vocab], &[1, vocab as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let mut r_empty = rand::rngs::StdRng::seed_from_u64(7);
    let invalid = try_sample_first_token_device_rows(
        &empty,
        Some(SamplingConfig {
            temperature: Some(0.7),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: Some(0.0),
        }),
        &mut r_empty,
    )
    .unwrap()
    .expect("empty row still dispatches on device_rows");
    assert_eq!(invalid.item_at_int32(0).unwrap(), -1);

    // Ineligible shapes/configs must return Ok(None) without advancing RNG.
    let two_rows = MxArray::from_float32(&vec![1.0f32; 2 * vocab], &[2, vocab as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let ineligible: [(&MxArray, SamplingConfig); 5] = [
        (
            &two_rows,
            SamplingConfig {
                temperature: Some(0.6),
                top_k: Some(20),
                top_p: Some(0.95),
                min_p: Some(0.0),
            },
        ),
        (
            &logits_2d,
            SamplingConfig {
                temperature: Some(0.6),
                top_k: Some(300),
                top_p: Some(0.95),
                min_p: Some(0.0),
            },
        ),
        (
            &logits_2d,
            SamplingConfig {
                temperature: Some(0.0),
                top_k: Some(20),
                top_p: Some(0.95),
                min_p: Some(0.0),
            },
        ),
        (
            &logits_2d,
            SamplingConfig {
                temperature: Some(0.6),
                top_k: Some(20),
                top_p: Some(0.0),
                min_p: Some(0.0),
            },
        ),
        (
            &logits_2d,
            SamplingConfig {
                temperature: Some(0.6),
                top_k: Some(20),
                top_p: Some(0.95),
                min_p: Some(1.0),
            },
        ),
    ];
    for (arr, cfg) in ineligible {
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x99);
        let mut expected = rand::rngs::StdRng::seed_from_u64(0x99);
        assert!(
            try_sample_first_token_device_rows(arr, Some(cfg), &mut rng)
                .unwrap()
                .is_none(),
            "ineligible input/config must fall back cleanly"
        );
        assert_eq!(
            rng.random::<u64>(),
            expected.random::<u64>(),
            "fallback must not consume RNG state"
        );
    }
}

/// Reproducing Qwen4 state reclaim: `reclaim_for_scheduled_state` evicts
/// the candidate's matched RAM recurrent cell while another active turn
/// still pins its KV pages (`reclaimable_blocks` stays 0 -> `delta == 0`).
/// Admission must re-probe `scheduled_prefix_probe` and add the lost
/// `stored_credit` back to `reservation_blocks` instead of admitting with a
/// stale prefix discount.
#[test]
fn reclaim_for_scheduled_state_reprobes_stored_credit_when_kv_pages_stay_pinned() {
    struct DummyDecode;
    impl mlx_core::engine::backend::DecodeStep for DummyDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            unreachable!("decode unused")
        }
    }
    struct DummyPrefix {
        cached: usize,
        suffix: usize,
    }
    impl mlx_core::engine::backend::PagedPrefix for DummyPrefix {
        fn effective_cached_prefix_len(&self) -> usize {
            self.cached
        }
        fn suffix_len(&self) -> usize {
            self.suffix
        }
    }
    struct StateReclaimDropsPrefixBackend {
        block_size: u32,
        snapshot: SchedulerCacheSnapshot,
        state_capacity: ScheduledStateCapacity,
        matched_prefix_tokens: u32,
        reclaim_drops_prefix_to: u32,
        reclaim_calls: usize,
        cached_history: Vec<u32>,
    }

    impl ChatBackend for StateReclaimDropsPrefixBackend {
        type Decode<'a> = DummyDecode;
        fn family_name(&self) -> &'static str {
            "StateReclaimDropsPrefixMock"
        }
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            unreachable!("tokenizer unused")
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(0)
        }
        fn cached_token_history(&self) -> &[u32] {
            &self.cached_history
        }
        fn reset_caches(&mut self, _scope: mlx_core::engine::backend::ResetScope) -> Result<()> {
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: mlx_core::engine::backend::SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            unreachable!("prefill unused")
        }
        fn begin_decode(
            &mut self,
            _turn: &mlx_core::engine::backend::TurnSetup<'_>,
        ) -> Result<Self::Decode<'_>> {
            Ok(DummyDecode)
        }
        fn execution_plan(&self) -> mlx_core::engine::plan::ExecutionPlan {
            mlx_core::engine::plan::ExecutionPlan::TEXT_ONLY
        }
    }

    impl mlx_core::engine::backend::PagedBackend for StateReclaimDropsPrefixBackend {
        type PagedDecode<'a> = DummyDecode;
        type PrefixState = DummyPrefix;
        fn prime_prefix_state(
            &mut self,
            plan: &[u32],
            _reuse_cache: bool,
            _block_size: usize,
            _extra_keys: &[u64],
            _cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            Ok(DummyPrefix {
                cached: 0,
                suffix: plan.len(),
            })
        }
        fn paged_prefill(
            &mut self,
            _suffix_tokens: &[u32],
            _prefix: &Self::PrefixState,
            _stream: Stream,
        ) -> Result<MxArray> {
            unreachable!("paged_prefill unused")
        }
        fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
            Ok(DummyDecode)
        }
        fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {}
        fn abort_paged_turn(&mut self) {}
        fn save_paged_history(
            &mut self,
            _save_tokens: &[u32],
            _generated: &[u32],
            _keep_all: bool,
            _reuse_cache: bool,
        ) -> Result<()> {
            Ok(())
        }
    }

    impl HybridSchedulerBackend for StateReclaimDropsPrefixBackend {
        type FamilyCommand = std::convert::Infallible;
        type RestoreTicket = NoRestoreTicket;
        type OwnerState = Vec<u32>;
        type StepExecutor<'a> = HybridStepExecutor<'a, Self>;
        const SCHEDULER_NAME: &'static str = "StateReclaimDropsPrefixMock";

        fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
            None
        }
        fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
            None
        }
        fn scheduler_cache_available(&self) -> bool {
            true
        }
        fn scheduler_block_size(&self) -> Result<u32> {
            Ok(self.block_size)
        }
        fn scheduler_cache_snapshot(&self) -> Result<Option<SchedulerCacheSnapshot>> {
            Ok(Some(self.snapshot))
        }
        fn scheduled_state_capacity(&self) -> Option<ScheduledStateCapacity> {
            Some(self.state_capacity)
        }
        fn reclaim_for_scheduled_state(&mut self, shortfall: u64) -> bool {
            if self.state_capacity.held == 0 {
                return false;
            }
            self.reclaim_calls += 1;
            // Evict the matched RAM recurrent cell to satisfy `shortfall`,
            // while leaving `snapshot.blocks.reclaimable_blocks` unchanged
            // (another active turn still pins the KV pages in the pool!).
            self.state_capacity.held = self.state_capacity.held.saturating_sub(shortfall);
            self.matched_prefix_tokens =
                self.matched_prefix_tokens.min(self.reclaim_drops_prefix_to);
            true
        }
        fn scheduled_prefix_probe(&self, _tokens: &[u32], _cache_salt: u64) -> u32 {
            self.matched_prefix_tokens
        }
        fn cached_media_prefix_ready(
            &self,
            _seq_id: SeqId,
            _tokens: &[u32],
            _reuse_cache: bool,
            _cache_salt: u64,
            _contended: bool,
        ) -> bool {
            self.matched_prefix_tokens > 0
        }
        fn has_scheduled_recurrent(&self, seq_id: SeqId) -> bool {
            seq_id == 1
        }
        fn max_position_embeddings(&self) -> i32 {
            1024
        }
        fn activate_paged_seq(&mut self, _seq_id: SeqId) -> Result<()> {
            Ok(())
        }
        fn run_paged_decode_step_batched(&mut self, _rows: &[(SeqId, u32)]) -> Result<MxArray> {
            unreachable!("batched decode unused")
        }
        fn replace_cached_token_history(&mut self, history: Vec<u32>) {
            self.cached_history = history;
        }
        fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
            state
        }
        fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
            self.cached_history.clone()
        }
        fn release_owner_resources(
            &mut self,
            _seq_id: Option<SeqId>,
            _state: Option<&Self::OwnerState>,
        ) -> Result<()> {
            Ok(())
        }
        fn build_scheduled_prefix(
            &self,
            _base: &Self::PrefixState,
            effective_cached_prefix_len: usize,
            suffix_len: usize,
            _full_tokens: Vec<u32>,
            _first_chunk: bool,
        ) -> Self::PrefixState {
            DummyPrefix {
                cached: effective_cached_prefix_len,
                suffix: suffix_len,
            }
        }
        fn step_executor(&mut self) -> Self::StepExecutor<'_> {
            HybridStepExecutor::new(self)
        }
    }

    let make_state = |free_blocks: u32, drop_to_tokens: u32| {
        let snapshot = SchedulerCacheSnapshot {
            blocks: BlockTelemetry {
                total_blocks: 20,
                free_blocks,
                reclaimable_blocks: 0,
                allocated_blocks: 20 - free_blocks,
            },
            max_total_blocks: 20,
            bytes_per_block: 1024,
        };
        let backend = StateReclaimDropsPrefixBackend {
            block_size: 16,
            snapshot,
            // held(80) + candidate(30) > budget(100) triggers reclaim_for_scheduled_state(10).
            state_capacity: ScheduledStateCapacity {
                budget: 100,
                held: 80,
            },
            matched_prefix_tokens: 8 * 16,
            reclaim_drops_prefix_to: drop_to_tokens,
            reclaim_calls: 0,
            cached_history: Vec::new(),
        };
        (
            HybridSchedulerState::new(backend).expect("scheduler"),
            snapshot,
        )
    };

    let prompt: Vec<u32> = (1..=12 * 16).collect();
    let probe = Some(PrefixCreditProbe {
        seq_id: 2,
        tokens: &prompt,
        cache_salt: 0,
        keep_live: 0,
    });

    // Case 1: Reclaim evicts the matched recurrent cell completely (8 -> 0 blocks)
    // while KV pages stay pinned (`reclaimable_blocks == 0`). Discounted charge (4)
    // fit in `free_blocks = 6` (4 + 5% watermark 1 = 5 <= 6), but full charge (12)
    // does NOT fit -> MUST NOT admit!
    {
        let (mut state, snapshot) = make_state(6, 0);
        let charge = state.admission_charge(12, 2, &prompt, true, 8 * 16, 0);
        assert_eq!(charge, 4);
        let stored_credit = 12 - charge;
        assert_eq!(stored_credit, 8);

        let plan = state
            .try_reserve_reclaiming_idle_for_admission(
                2,
                charge,
                0,
                30,
                snapshot,
                true,
                stored_credit,
                probe,
                None,
            )
            .expect("reserve outcome");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(plan.reclaimed_state);
        assert!(
            matches!(
                plan.outcome,
                MemoryReserveOutcome::Reject { total_blocks: 20 }
            ),
            "evicting the matched recurrent cell must revoke stale stored_credit, got {:?}",
            plan.outcome
        );

        // With another live turn pinning those KV pages (`may_wait = true`),
        // revoking stale credit must defer rather than admit.
        let (mut state, snapshot) = make_state(6, 0);
        let deferred = state
            .try_reserve_with_policy_inner(
                2,
                charge,
                0,
                30,
                snapshot,
                true,
                true,
                stored_credit,
                probe,
                None,
                StateReclaimDropsPrefixBackend::release_scheduled_cache,
            )
            .expect("defer outcome");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(deferred.reclaimed_state);
        assert!(
            matches!(deferred.outcome, MemoryReserveOutcome::Defer),
            "evicting the matched recurrent cell with live turn pinning KV must defer, got {:?}",
            deferred.outcome
        );
    }

    // Case 2: Reclaim drops prefix partially (8 -> 5 blocks, lost = 3 -> charge 4 -> 7).
    // With `free_blocks = 6` (7 + watermark 1 = 8 > 6): rejected; with `free_blocks = 8`: admitted.
    {
        let (mut state, snapshot) = make_state(6, 5 * 16);
        let plan = state
            .try_reserve_reclaiming_idle_for_admission(2, 4, 0, 30, snapshot, true, 8, probe, None)
            .expect("partial drop reject");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(matches!(
            plan.outcome,
            MemoryReserveOutcome::Reject { total_blocks: 20 }
        ));

        let (mut state, snapshot) = make_state(8, 5 * 16);
        let plan = state
            .try_reserve_reclaiming_idle_for_admission(2, 4, 0, 30, snapshot, true, 8, probe, None)
            .expect("partial drop fits");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
    }

    // Case 3 (control): Reclaim frees unrelated state while keeping the matched
    // recurrent cell intact (8 -> 8 blocks) -> retains credit and admits in `free_blocks = 6`.
    {
        let (mut state, snapshot) = make_state(6, 8 * 16);
        let plan = state
            .try_reserve_reclaiming_idle_for_admission(2, 4, 0, 30, snapshot, true, 8, probe, None)
            .expect("control admit");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
    }

    // Case 4 (Codex F2 regression): When a cached-media candidate triggers
    // `reclaim_for_scheduled_state` and reclamation drops its covering media
    // cell (`cached_media_prefix_ready` flips false), admission MUST return
    // `MemoryReserveOutcome::FallbackExclusive` immediately BEFORE
    // `reclaim_one_idle_scheduled_with` can evict an unrelated idle peer!
    {
        let (mut state, snapshot) = make_state(2, 0);
        // Register an unrelated idle peer (seq 1) so `reclaim_one_idle_scheduled_with`
        // WOULD evict it if the loop reached idle-peer eviction.
        state.owner_sequences.insert("idle-peer".into(), 1);
        assert_eq!(state.idle_memory_victim(2), Some(1));
        let mut evicted_peers: Vec<SeqId> = Vec::new();
        let media_check = Some(CachedMediaReadyCheck {
            seq_id: 2,
            tokens: &prompt,
            reuse_cache: true,
            cache_salt: 0,
            contended: false,
        });
        let plan = state
            .try_reserve_with_policy_inner(
                2,
                4,
                0,
                30,
                snapshot,
                false,
                true,
                8,
                probe,
                media_check,
                |_backend, victim| {
                    evicted_peers.push(victim);
                    Ok(())
                },
            )
            .expect("cached media state-reclaim fallback");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(plan.reclaimed_state);
        assert!(
            matches!(plan.outcome, MemoryReserveOutcome::FallbackExclusive),
            "state reclaim dropping covering media prefix must return FallbackExclusive, got {:?}",
            plan.outcome
        );
        assert!(
            evicted_peers.is_empty(),
            "unrelated idle peer must NOT be evicted when cached-media state reclaim drops prefix: {evicted_peers:?}"
        );
    }
}

/// Codex R7 F1 regression: when `!may_wait` pre-eviction feasibility
/// grows the KV pool (`try_grow_pool(min_growth)`), the larger pool
/// reduces the dynamic state budget so `reclaim_for_scheduled_state`
/// releases the freshly grown empty extents right back to the original
/// size. `try_reserve_with_policy_inner` MUST NOT loop growing and
/// shrinking forever: after one cycle (`pre_evict_grown`), it terminates
/// cleanly with `Reject` and preserves every idle peer.
#[cfg(target_os = "macos")]
#[test]
fn pre_evict_grow_reclaimed_by_state_budget_terminates_and_preserves_idle_peers() {
    struct DummyDecode;
    impl mlx_core::engine::backend::DecodeStep for DummyDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            unreachable!("decode unused")
        }
    }
    struct DummyPrefix {
        cached: usize,
        suffix: usize,
    }
    impl mlx_core::engine::backend::PagedPrefix for DummyPrefix {
        fn effective_cached_prefix_len(&self) -> usize {
            self.cached
        }
        fn suffix_len(&self) -> usize {
            self.suffix
        }
    }
    struct GrowShrinkStateBudgetBackend {
        adapter: PagedKVCacheAdapter,
        base_budget_bytes: u64,
        held_state_bytes: u64,
        reclaim_calls: usize,
        cached_history: Vec<u32>,
    }

    impl ChatBackend for GrowShrinkStateBudgetBackend {
        type Decode<'a> = DummyDecode;
        fn family_name(&self) -> &'static str {
            "GrowShrinkStateBudgetMock"
        }
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            unreachable!("tokenizer unused")
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(0)
        }
        fn cached_token_history(&self) -> &[u32] {
            &self.cached_history
        }
        fn reset_caches(&mut self, _scope: mlx_core::engine::backend::ResetScope) -> Result<()> {
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: mlx_core::engine::backend::SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            unreachable!("prefill unused")
        }
        fn begin_decode(
            &mut self,
            _turn: &mlx_core::engine::backend::TurnSetup<'_>,
        ) -> Result<Self::Decode<'_>> {
            Ok(DummyDecode)
        }
        fn execution_plan(&self) -> mlx_core::engine::plan::ExecutionPlan {
            mlx_core::engine::plan::ExecutionPlan::TEXT_ONLY
        }
    }

    impl mlx_core::engine::backend::PagedBackend for GrowShrinkStateBudgetBackend {
        type PagedDecode<'a> = DummyDecode;
        type PrefixState = DummyPrefix;
        fn prime_prefix_state(
            &mut self,
            plan: &[u32],
            _reuse_cache: bool,
            _block_size: usize,
            _extra_keys: &[u64],
            _cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            Ok(DummyPrefix {
                cached: 0,
                suffix: plan.len(),
            })
        }
        fn paged_prefill(
            &mut self,
            _suffix_tokens: &[u32],
            _prefix: &Self::PrefixState,
            _stream: Stream,
        ) -> Result<MxArray> {
            unreachable!("paged_prefill unused")
        }
        fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
            Ok(DummyDecode)
        }
        fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {}
        fn abort_paged_turn(&mut self) {}
        fn save_paged_history(
            &mut self,
            _save_tokens: &[u32],
            _generated: &[u32],
            _keep_all: bool,
            _reuse_cache: bool,
        ) -> Result<()> {
            Ok(())
        }
    }

    impl HybridSchedulerBackend for GrowShrinkStateBudgetBackend {
        type FamilyCommand = std::convert::Infallible;
        type RestoreTicket = NoRestoreTicket;
        type OwnerState = Vec<u32>;
        type StepExecutor<'a> = HybridStepExecutor<'a, Self>;
        const SCHEDULER_NAME: &'static str = "GrowShrinkStateBudgetMock";

        fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
            Some(&self.adapter)
        }
        fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
            Some(&mut self.adapter)
        }
        fn scheduler_cache_available(&self) -> bool {
            true
        }
        fn scheduler_books_on_demand(&self) -> bool {
            true
        }
        fn scheduler_block_size(&self) -> Result<u32> {
            Ok(self.adapter.block_size())
        }
        fn scheduled_state_capacity(&self) -> Option<ScheduledStateCapacity> {
            let blocks = self.adapter.block_telemetry().ok()?;
            let bpb = self.adapter.bytes_per_block().ok()?;
            let pool_bytes = u64::from(blocks.total_blocks).saturating_mul(bpb);
            Some(ScheduledStateCapacity {
                budget: self.base_budget_bytes.saturating_sub(pool_bytes),
                held: self.held_state_bytes,
            })
        }
        fn scheduled_state_budget_at_pool_blocks(&self, total_blocks: u32) -> Option<u64> {
            let bpb = self.adapter.bytes_per_block().ok()?;
            let pool_bytes = u64::from(total_blocks).saturating_mul(bpb);
            Some(self.base_budget_bytes.saturating_sub(pool_bytes))
        }
        fn reclaim_for_scheduled_state(&mut self, shortfall: u64) -> bool {
            if self.adapter.try_release_pool_extents(shortfall, false) > 0 {
                self.reclaim_calls += 1;
                true
            } else {
                false
            }
        }
        fn has_scheduled_recurrent(&self, seq_id: SeqId) -> bool {
            seq_id == 1
        }
        fn max_position_embeddings(&self) -> i32 {
            1024
        }
        fn activate_paged_seq(&mut self, _seq_id: SeqId) -> Result<()> {
            Ok(())
        }
        fn run_paged_decode_step_batched(&mut self, _rows: &[(SeqId, u32)]) -> Result<MxArray> {
            unreachable!("batched decode unused")
        }
        fn replace_cached_token_history(&mut self, history: Vec<u32>) {
            self.cached_history = history;
        }
        fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
            state
        }
        fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
            self.cached_history.clone()
        }
        fn release_owner_resources(
            &mut self,
            _seq_id: Option<SeqId>,
            _state: Option<&Self::OwnerState>,
        ) -> Result<()> {
            Ok(())
        }
        fn build_scheduled_prefix(
            &self,
            _base: &Self::PrefixState,
            effective_cached_prefix_len: usize,
            suffix_len: usize,
            _full_tokens: Vec<u32>,
            _first_chunk: bool,
        ) -> Self::PrefixState {
            DummyPrefix {
                cached: effective_cached_prefix_len,
                suffix: suffix_len,
            }
        }
        fn step_executor(&mut self) -> Self::StepExecutor<'_> {
            HybridStepExecutor::new(self)
        }
    }

    if mlx_paged_attn::metal::MetalState::get().is_err() {
        return;
    }
    let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
    let mut adapter = tiny_paged_adapter_with(recency, 8, 24);
    adapter.set_extent_growth(4);
    adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    adapter.begin_request(1).expect("begin idle peer");
    adapter
        .allocate_suffix_blocks_for(1, 6 * 16)
        .expect("peer holds 6 blocks");
    let bpb = adapter.bytes_per_block().expect("bytes per block");

    // At 8 blocks: budget = 13*bpb >= held(6*bpb) + candidate(4*bpb) = 10*bpb (Fits).
    // Growing 8 -> 16 blocks drops budget to 5*bpb < 10*bpb (AfterReclaim), so
    // `reclaim_for_scheduled_state` releases the empty extents right back to 8 blocks.
    let backend = GrowShrinkStateBudgetBackend {
        adapter,
        base_budget_bytes: 21u64.saturating_mul(bpb),
        held_state_bytes: 6u64.saturating_mul(bpb),
        reclaim_calls: 0,
        cached_history: Vec::new(),
    };
    let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
    state.owner_sequences.insert("idle-peer".into(), 1);
    let snapshot = state
        .inner
        .scheduler_cache_snapshot()
        .expect("snapshot")
        .expect("some snapshot");
    assert_eq!(snapshot.blocks.total_blocks, 8);
    assert_eq!(snapshot.blocks.free_blocks, 2);

    let mut evicted_peers: Vec<SeqId> = Vec::new();
    let plan = state
        .try_reserve_with_policy_inner(
            2,
            12,
            0,
            4u64.saturating_mul(bpb),
            snapshot,
            false,
            true,
            0,
            None,
            Some(CachedMediaReadyCheck {
                seq_id: 2,
                tokens: &[],
                reuse_cache: true,
                cache_salt: 0,
                contended: false,
            }),
            |_backend, victim| {
                evicted_peers.push(victim);
                Ok(())
            },
        )
        .expect("grow-then-state-reclaim cycle must terminate cleanly");
    assert_eq!(
        state.inner.reclaim_calls, 1,
        "must execute at most one grow/state-reclaim cycle"
    );
    assert!(plan.reclaimed_state);
    assert!(!plan.release_own_stale);
    assert!(
        matches!(
            plan.outcome,
            MemoryReserveOutcome::Reject { total_blocks: 8 }
        ),
        "expected Reject at restored 8-block pool, got {:?}",
        plan.outcome
    );
    assert!(
        evicted_peers.is_empty(),
        "idle peers must be preserved on state-budget-bound Reject: {evicted_peers:?}"
    );
    assert!(
        state.inner.adapter.block_table_for(1).is_some(),
        "idle peer 1 block table must remain intact"
    );
    assert_eq!(
        state
            .inner
            .scheduler_cache_snapshot()
            .unwrap()
            .unwrap()
            .blocks
            .total_blocks,
        8
    );
}

/// Codex R8 F1 regression: when `!may_wait` pre-eviction feasibility grows
/// the KV pool BEFORE evicting idle peers and the enlarged pool temporarily
/// pushes off-pool state over budget (`reclaim_for_scheduled_state` shrinks
/// the empty extents back), Pass 2 must check whether releasing idle peers'
/// off-pool state (`scheduled_state_held_bytes`) makes the grown pool +
/// candidate fit:
/// - Case (a) Feasible joint KV + off-pool state reclaim: evicts the idle
///   peer, frees both its KV blocks and off-pool state, grows, and admits.
/// - Case (b) Partially reclaimable but still over projected budget:
///   terminates cleanly with `Reject` and preserves the idle peer.
/// - Case (c) Multi-peer mixed state (peer 1 holds state, peer 2 holds only
///   KV blocks): evicts both peers in sequence and admits cleanly.
#[cfg(target_os = "macos")]
#[test]
fn pre_evict_grow_reclaimed_by_state_budget_admits_when_idle_peer_frees_state_and_kv() {
    struct DummyDecode;
    impl mlx_core::engine::backend::DecodeStep for DummyDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            unreachable!("decode unused")
        }
    }
    struct DummyPrefix {
        cached: usize,
        suffix: usize,
    }
    impl mlx_core::engine::backend::PagedPrefix for DummyPrefix {
        fn effective_cached_prefix_len(&self) -> usize {
            self.cached
        }
        fn suffix_len(&self) -> usize {
            self.suffix
        }
    }
    struct JointStateBudgetBackend {
        adapter: PagedKVCacheAdapter,
        base_budget_bytes: u64,
        base_held_state_bytes: u64,
        peer_held_state: HashMap<SeqId, u64>,
        reclaim_calls: usize,
        cached_history: Vec<u32>,
    }

    impl ChatBackend for JointStateBudgetBackend {
        type Decode<'a> = DummyDecode;
        fn family_name(&self) -> &'static str {
            "JointStateBudgetMock"
        }
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            unreachable!("tokenizer unused")
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(0)
        }
        fn cached_token_history(&self) -> &[u32] {
            &self.cached_history
        }
        fn reset_caches(&mut self, _scope: mlx_core::engine::backend::ResetScope) -> Result<()> {
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: mlx_core::engine::backend::SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            unreachable!("prefill unused")
        }
        fn begin_decode(
            &mut self,
            _turn: &mlx_core::engine::backend::TurnSetup<'_>,
        ) -> Result<Self::Decode<'_>> {
            Ok(DummyDecode)
        }
        fn execution_plan(&self) -> mlx_core::engine::plan::ExecutionPlan {
            mlx_core::engine::plan::ExecutionPlan::TEXT_ONLY
        }
    }

    impl mlx_core::engine::backend::PagedBackend for JointStateBudgetBackend {
        type PagedDecode<'a> = DummyDecode;
        type PrefixState = DummyPrefix;
        fn prime_prefix_state(
            &mut self,
            plan: &[u32],
            _reuse_cache: bool,
            _block_size: usize,
            _extra_keys: &[u64],
            _cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            Ok(DummyPrefix {
                cached: 0,
                suffix: plan.len(),
            })
        }
        fn paged_prefill(
            &mut self,
            _suffix_tokens: &[u32],
            _prefix: &Self::PrefixState,
            _stream: Stream,
        ) -> Result<MxArray> {
            unreachable!("paged_prefill unused")
        }
        fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
            Ok(DummyDecode)
        }
        fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {}
        fn abort_paged_turn(&mut self) {}
        fn save_paged_history(
            &mut self,
            _save_tokens: &[u32],
            _generated: &[u32],
            _keep_all: bool,
            _reuse_cache: bool,
        ) -> Result<()> {
            Ok(())
        }
    }

    impl HybridSchedulerBackend for JointStateBudgetBackend {
        type FamilyCommand = std::convert::Infallible;
        type RestoreTicket = NoRestoreTicket;
        type OwnerState = Vec<u32>;
        type StepExecutor<'a> = HybridStepExecutor<'a, Self>;
        const SCHEDULER_NAME: &'static str = "JointStateBudgetMock";

        fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
            Some(&self.adapter)
        }
        fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
            Some(&mut self.adapter)
        }
        fn scheduler_cache_available(&self) -> bool {
            true
        }
        fn scheduler_books_on_demand(&self) -> bool {
            true
        }
        fn scheduler_block_size(&self) -> Result<u32> {
            Ok(self.adapter.block_size())
        }
        fn scheduled_state_capacity(&self) -> Option<ScheduledStateCapacity> {
            let blocks = self.adapter.block_telemetry().ok()?;
            let bpb = self.adapter.bytes_per_block().ok()?;
            let pool_bytes = u64::from(blocks.total_blocks).saturating_mul(bpb);
            let peer_bytes: u64 = self.peer_held_state.values().copied().sum();
            Some(ScheduledStateCapacity {
                budget: self.base_budget_bytes.saturating_sub(pool_bytes),
                held: self.base_held_state_bytes.saturating_add(peer_bytes),
            })
        }
        fn scheduled_state_budget_at_pool_blocks(&self, total_blocks: u32) -> Option<u64> {
            let bpb = self.adapter.bytes_per_block().ok()?;
            let pool_bytes = u64::from(total_blocks).saturating_mul(bpb);
            Some(self.base_budget_bytes.saturating_sub(pool_bytes))
        }
        fn scheduled_state_held_bytes(&self, seq_id: SeqId) -> u64 {
            self.peer_held_state.get(&seq_id).copied().unwrap_or(0)
        }
        fn reclaim_for_scheduled_state(&mut self, shortfall: u64) -> bool {
            if self.adapter.try_release_pool_extents(shortfall, false) > 0 {
                self.reclaim_calls += 1;
                true
            } else {
                false
            }
        }
        fn has_scheduled_recurrent(&self, seq_id: SeqId) -> bool {
            self.peer_held_state.contains_key(&seq_id)
        }
        fn release_scheduled_recurrent_for(&mut self, seq_id: SeqId) {
            self.peer_held_state.remove(&seq_id);
        }
        fn max_position_embeddings(&self) -> i32 {
            1024
        }
        fn activate_paged_seq(&mut self, _seq_id: SeqId) -> Result<()> {
            Ok(())
        }
        fn run_paged_decode_step_batched(&mut self, _rows: &[(SeqId, u32)]) -> Result<MxArray> {
            unreachable!("batched decode unused")
        }
        fn replace_cached_token_history(&mut self, history: Vec<u32>) {
            self.cached_history = history;
        }
        fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
            state
        }
        fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
            self.cached_history.clone()
        }
        fn release_owner_resources(
            &mut self,
            _seq_id: Option<SeqId>,
            _state: Option<&Self::OwnerState>,
        ) -> Result<()> {
            Ok(())
        }
        fn build_scheduled_prefix(
            &self,
            _base: &Self::PrefixState,
            effective_cached_prefix_len: usize,
            suffix_len: usize,
            _full_tokens: Vec<u32>,
            _first_chunk: bool,
        ) -> Self::PrefixState {
            DummyPrefix {
                cached: effective_cached_prefix_len,
                suffix: suffix_len,
            }
        }
        fn step_executor(&mut self) -> Self::StepExecutor<'_> {
            HybridStepExecutor::new(self)
        }
    }

    if mlx_paged_attn::metal::MetalState::get().is_err() {
        return;
    }

    // Case (a): Single idle peer owns both 6 KV blocks and 6*bpb off-pool state.
    // Growing 8 -> 12 before evicting peer 1 temporarily exceeds state budget
    // (6 + 4 = 10 > 21 - 12 = 9) and shrinks back, but evicting peer 1 frees
    // both its KV blocks and its 6*bpb state so 0 + 4 <= 9 admits cleanly.
    {
        let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
        let mut adapter = tiny_paged_adapter_with(recency, 8, 24);
        adapter.set_extent_growth(4);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        adapter.begin_request(1).expect("begin idle peer");
        adapter
            .allocate_suffix_blocks_for(1, 6 * 16)
            .expect("peer holds 6 blocks");
        let bpb = adapter.bytes_per_block().expect("bytes per block");

        let mut peer_held_state = HashMap::new();
        peer_held_state.insert(1, 6u64.saturating_mul(bpb));
        let backend = JointStateBudgetBackend {
            adapter,
            base_budget_bytes: 21u64.saturating_mul(bpb),
            base_held_state_bytes: 0,
            peer_held_state,
            reclaim_calls: 0,
            cached_history: Vec::new(),
        };
        let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
        state.owner_sequences.insert("idle-peer".into(), 1);
        let snapshot = state
            .inner
            .scheduler_cache_snapshot()
            .expect("snapshot")
            .expect("some snapshot");
        let mut evicted_peers: Vec<SeqId> = Vec::new();
        let plan = state
            .try_reserve_with_policy_inner(
                2,
                12,
                0,
                4u64.saturating_mul(bpb),
                snapshot,
                false,
                true,
                0,
                None,
                Some(CachedMediaReadyCheck {
                    seq_id: 2,
                    tokens: &[],
                    reuse_cache: true,
                    cache_salt: 0,
                    contended: false,
                }),
                |backend, victim| {
                    evicted_peers.push(victim);
                    backend.release_scheduled_cache(victim)
                },
            )
            .expect("feasible joint KV + state reclaim must succeed");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(plan.reclaimed_state);
        assert!(
            matches!(plan.outcome, MemoryReserveOutcome::Admitted),
            "expected Admitted after joint idle KV + state reclaim, got {:?}",
            plan.outcome
        );
        assert_eq!(evicted_peers, vec![1]);
        assert!(state.inner.adapter.block_table_for(1).is_none());
        assert_eq!(state.inner.scheduled_state_held_bytes(1), 0);
        assert_eq!(
            state
                .inner
                .scheduler_cache_snapshot()
                .unwrap()
                .unwrap()
                .blocks
                .total_blocks,
            12
        );
        assert_eq!(
            scheduled_state_fit(
                state.inner.scheduled_state_capacity(),
                0,
                4u64.saturating_mul(bpb),
            ),
            ScheduledStateFit::Fits
        );
    }

    // Case (b): Idle peer owns 1*bpb state while 5*bpb is non-evictable.
    // At 12 blocks, projected budget = 9*bpb, projected held = 5*bpb, and
    // candidate = 5*bpb (5 + 5 = 10 > 9): infeasible -> Reject & preserve peer 1.
    {
        let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
        let mut adapter = tiny_paged_adapter_with(recency, 8, 24);
        adapter.set_extent_growth(4);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        adapter.begin_request(1).expect("begin idle peer");
        adapter
            .allocate_suffix_blocks_for(1, 6 * 16)
            .expect("peer holds 6 blocks");
        let bpb = adapter.bytes_per_block().expect("bytes per block");

        let mut peer_held_state = HashMap::new();
        peer_held_state.insert(1, bpb);
        let backend = JointStateBudgetBackend {
            adapter,
            base_budget_bytes: 21u64.saturating_mul(bpb),
            base_held_state_bytes: 5u64.saturating_mul(bpb),
            peer_held_state,
            reclaim_calls: 0,
            cached_history: Vec::new(),
        };
        let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
        state.owner_sequences.insert("idle-peer".into(), 1);
        let snapshot = state
            .inner
            .scheduler_cache_snapshot()
            .expect("snapshot")
            .expect("some snapshot");
        let mut evicted_peers: Vec<SeqId> = Vec::new();
        let plan = state
            .try_reserve_with_policy_inner(
                2,
                12,
                0,
                5u64.saturating_mul(bpb),
                snapshot,
                false,
                true,
                0,
                None,
                Some(CachedMediaReadyCheck {
                    seq_id: 2,
                    tokens: &[],
                    reuse_cache: true,
                    cache_salt: 0,
                    contended: false,
                }),
                |backend, victim| {
                    evicted_peers.push(victim);
                    backend.release_scheduled_cache(victim)
                },
            )
            .expect("infeasible partial state reclaim must terminate cleanly");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(matches!(
            plan.outcome,
            MemoryReserveOutcome::Reject { total_blocks: 8 }
        ));
        assert!(
            evicted_peers.is_empty(),
            "peer 1 must be preserved when releasing its state still exceeds projected budget"
        );
        assert!(state.inner.adapter.block_table_for(1).is_some());
        assert_eq!(state.inner.scheduled_state_held_bytes(1), bpb);
    }

    // Case (c): Two idle peers — peer 1 holds 3 KV blocks + 6*bpb state,
    // peer 2 holds 3 KV blocks + 0 state. After evicting peer 1 frees the
    // state, Pass 4 must still evict peer 2 (even though peer 2 holds 0
    // off-pool state) and admit cleanly at 12 blocks.
    {
        let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
        let mut adapter = tiny_paged_adapter_with(recency, 8, 24);
        adapter.set_extent_growth(4);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        adapter.begin_request(1).expect("begin idle peer 1");
        adapter
            .allocate_suffix_blocks_for(1, 3 * 16)
            .expect("peer 1 holds 3 blocks");
        adapter.begin_request(2).expect("begin idle peer 2");
        adapter
            .allocate_suffix_blocks_for(2, 3 * 16)
            .expect("peer 2 holds 3 blocks");
        let bpb = adapter.bytes_per_block().expect("bytes per block");

        let mut peer_held_state = HashMap::new();
        peer_held_state.insert(1, 6u64.saturating_mul(bpb));
        let backend = JointStateBudgetBackend {
            adapter,
            base_budget_bytes: 21u64.saturating_mul(bpb),
            base_held_state_bytes: 0,
            peer_held_state,
            reclaim_calls: 0,
            cached_history: Vec::new(),
        };
        let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
        state.owner_sequences.insert("idle-peer-1".into(), 1);
        state.owner_sequences.insert("idle-peer-2".into(), 2);
        let snapshot = state
            .inner
            .scheduler_cache_snapshot()
            .expect("snapshot")
            .expect("some snapshot");
        let mut evicted_peers: Vec<SeqId> = Vec::new();
        let plan = state
            .try_reserve_with_policy_inner(
                3,
                12,
                0,
                4u64.saturating_mul(bpb),
                snapshot,
                false,
                true,
                0,
                None,
                Some(CachedMediaReadyCheck {
                    seq_id: 3,
                    tokens: &[],
                    reuse_cache: true,
                    cache_salt: 0,
                    contended: false,
                }),
                |backend, victim| {
                    evicted_peers.push(victim);
                    backend.release_scheduled_cache(victim)
                },
            )
            .expect("mixed-state multi-peer reclaim must succeed");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
        assert_eq!(evicted_peers, vec![1, 2]);
        assert!(state.inner.adapter.block_table_for(1).is_none());
        assert!(state.inner.adapter.block_table_for(2).is_none());
        assert_eq!(
            state
                .inner
                .scheduler_cache_snapshot()
                .unwrap()
                .unwrap()
                .blocks
                .total_blocks,
            12
        );
    }
}

#[cfg(target_os = "macos")]
mod pre_evict_budget_tests {
    use super::*;

    struct DummyDecode;
    impl mlx_core::engine::backend::DecodeStep for DummyDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            unreachable!("decode unused")
        }
    }
    struct DummyPrefix {
        cached: usize,
        suffix: usize,
    }
    impl mlx_core::engine::backend::PagedPrefix for DummyPrefix {
        fn effective_cached_prefix_len(&self) -> usize {
            self.cached
        }
        fn suffix_len(&self) -> usize {
            self.suffix
        }
    }

    struct GrowthCopyStateBudgetBackend {
        adapter: PagedKVCacheAdapter,
        base_budget_bytes: u64,
        base_held_state_bytes: u64,
        reclaimable_prefix_state_bytes: u64,
        peer_held_state: HashMap<SeqId, u64>,
        full_layers: u64,
        allow_extent_reclaim: bool,
        reclaim_drops_media_prefix: bool,
        media_prefix_ready: bool,
        snapshot_total_cap: Option<u32>,
        reclaim_calls: usize,
        cached_history: Vec<u32>,
    }

    impl GrowthCopyStateBudgetBackend {
        fn pool_charge_bytes(&self, total_blocks: u32, max_blocks: u32, bpb: u64) -> u64 {
            let base = u64::from(total_blocks).saturating_mul(bpb);
            let growth_copy = if total_blocks < max_blocks {
                base / self.full_layers.max(1)
            } else {
                0
            };
            base.saturating_add(growth_copy)
        }
    }

    impl ChatBackend for GrowthCopyStateBudgetBackend {
        type Decode<'a> = DummyDecode;
        fn family_name(&self) -> &'static str {
            "GrowthCopyStateBudgetMock"
        }
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            unreachable!("tokenizer unused")
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(0)
        }
        fn cached_token_history(&self) -> &[u32] {
            &self.cached_history
        }
        fn reset_caches(&mut self, _scope: mlx_core::engine::backend::ResetScope) -> Result<()> {
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: mlx_core::engine::backend::SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            unreachable!("prefill unused")
        }
        fn begin_decode(
            &mut self,
            _turn: &mlx_core::engine::backend::TurnSetup<'_>,
        ) -> Result<Self::Decode<'_>> {
            Ok(DummyDecode)
        }
        fn execution_plan(&self) -> mlx_core::engine::plan::ExecutionPlan {
            mlx_core::engine::plan::ExecutionPlan::TEXT_ONLY
        }
    }

    impl mlx_core::engine::backend::PagedBackend for GrowthCopyStateBudgetBackend {
        type PagedDecode<'a> = DummyDecode;
        type PrefixState = DummyPrefix;
        fn prime_prefix_state(
            &mut self,
            plan: &[u32],
            _reuse_cache: bool,
            _block_size: usize,
            _extra_keys: &[u64],
            _cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            Ok(DummyPrefix {
                cached: 0,
                suffix: plan.len(),
            })
        }
        fn paged_prefill(
            &mut self,
            _suffix_tokens: &[u32],
            _prefix: &Self::PrefixState,
            _stream: Stream,
        ) -> Result<MxArray> {
            unreachable!("paged_prefill unused")
        }
        fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
            Ok(DummyDecode)
        }
        fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {}
        fn abort_paged_turn(&mut self) {}
        fn save_paged_history(
            &mut self,
            _save_tokens: &[u32],
            _generated: &[u32],
            _keep_all: bool,
            _reuse_cache: bool,
        ) -> Result<()> {
            Ok(())
        }
    }

    impl HybridSchedulerBackend for GrowthCopyStateBudgetBackend {
        type FamilyCommand = std::convert::Infallible;
        type RestoreTicket = NoRestoreTicket;
        type OwnerState = Vec<u32>;
        type StepExecutor<'a> = HybridStepExecutor<'a, Self>;
        const SCHEDULER_NAME: &'static str = "GrowthCopyStateBudgetMock";

        fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
            Some(&self.adapter)
        }
        fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
            Some(&mut self.adapter)
        }
        fn scheduler_cache_available(&self) -> bool {
            true
        }
        fn scheduler_books_on_demand(&self) -> bool {
            true
        }
        fn scheduler_block_size(&self) -> Result<u32> {
            Ok(self.adapter.block_size())
        }
        fn scheduler_cache_snapshot(&self) -> Result<Option<SchedulerCacheSnapshot>> {
            let blocks = self.adapter.block_telemetry().map_err(Error::from_reason)?;
            let bytes_per_block = self.adapter.bytes_per_block().map_err(Error::from_reason)?;
            let mut total_blocks = blocks.total_blocks;
            let mut free_blocks = blocks.free_blocks;
            if let Some(cap) = self.snapshot_total_cap
                && total_blocks > cap
            {
                let overflow = total_blocks.saturating_sub(cap);
                total_blocks = cap;
                free_blocks = free_blocks.saturating_sub(overflow);
            }
            Ok(Some(SchedulerCacheSnapshot {
                blocks: BlockTelemetry {
                    total_blocks,
                    free_blocks,
                    reclaimable_blocks: blocks.evictable_blocks,
                    allocated_blocks: blocks.allocated_blocks,
                },
                max_total_blocks: blocks.max_total_blocks,
                bytes_per_block,
            }))
        }
        fn scheduled_state_capacity(&self) -> Option<ScheduledStateCapacity> {
            let blocks = self.adapter.block_telemetry().ok()?;
            let bpb = self.adapter.bytes_per_block().ok()?;
            let charge = self.pool_charge_bytes(blocks.total_blocks, blocks.max_total_blocks, bpb);
            let peer_bytes: u64 = self.peer_held_state.values().copied().sum();
            Some(ScheduledStateCapacity {
                budget: self.base_budget_bytes.saturating_sub(charge),
                held: self
                    .base_held_state_bytes
                    .saturating_add(self.reclaimable_prefix_state_bytes)
                    .saturating_add(peer_bytes),
            })
        }
        fn scheduled_state_budget_at_pool_blocks(&self, total_blocks: u32) -> Option<u64> {
            let blocks = self.adapter.block_telemetry().ok()?;
            let bpb = self.adapter.bytes_per_block().ok()?;
            let charge = self.pool_charge_bytes(total_blocks, blocks.max_total_blocks, bpb);
            Some(self.base_budget_bytes.saturating_sub(charge))
        }
        fn scheduled_state_held_bytes(&self, seq_id: SeqId) -> u64 {
            self.peer_held_state.get(&seq_id).copied().unwrap_or(0)
        }
        fn reclaim_for_scheduled_state(&mut self, shortfall: u64) -> bool {
            if self.reclaimable_prefix_state_bytes > 0 {
                let drop = shortfall.min(self.reclaimable_prefix_state_bytes).max(1);
                self.reclaimable_prefix_state_bytes =
                    self.reclaimable_prefix_state_bytes.saturating_sub(drop);
                if self.reclaim_drops_media_prefix {
                    self.media_prefix_ready = false;
                }
                self.reclaim_calls += 1;
                return true;
            }
            if self.allow_extent_reclaim
                && self.adapter.try_release_pool_extents(shortfall, false) > 0
            {
                self.reclaim_calls += 1;
                true
            } else {
                false
            }
        }
        fn cached_media_prefix_ready(
            &self,
            _seq_id: SeqId,
            _tokens: &[u32],
            _reuse_cache: bool,
            _cache_salt: u64,
            _contended: bool,
        ) -> bool {
            self.media_prefix_ready
        }
        fn has_scheduled_recurrent(&self, seq_id: SeqId) -> bool {
            self.peer_held_state.contains_key(&seq_id)
        }
        fn release_scheduled_recurrent_for(&mut self, seq_id: SeqId) {
            self.peer_held_state.remove(&seq_id);
        }
        fn max_position_embeddings(&self) -> i32 {
            1024
        }
        fn activate_paged_seq(&mut self, _seq_id: SeqId) -> Result<()> {
            Ok(())
        }
        fn run_paged_decode_step_batched(&mut self, _rows: &[(SeqId, u32)]) -> Result<MxArray> {
            unreachable!("batched decode unused")
        }
        fn replace_cached_token_history(&mut self, history: Vec<u32>) {
            self.cached_history = history;
        }
        fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
            state
        }
        fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
            self.cached_history.clone()
        }
        fn release_owner_resources(
            &mut self,
            _seq_id: Option<SeqId>,
            _state: Option<&Self::OwnerState>,
        ) -> Result<()> {
            Ok(())
        }
        fn build_scheduled_prefix(
            &self,
            _base: &Self::PrefixState,
            effective_cached_prefix_len: usize,
            suffix_len: usize,
            _full_tokens: Vec<u32>,
            _first_chunk: bool,
        ) -> Self::PrefixState {
            DummyPrefix {
                cached: effective_cached_prefix_len,
                suffix: suffix_len,
            }
        }
        fn step_executor(&mut self) -> Self::StepExecutor<'_> {
            HybridStepExecutor::new(self)
        }
    }

    /// Codex R9 F1 regression (below ceiling + post-final-grow state guard):
    /// Below `max_total_blocks`, growing 8 -> 12 with `full_layers = 4` adds
    /// 4 physical blocks + 1 growth-copy block (5*bpb total, not 4*bpb).
    /// - Subcase 1: With an idle peer, `pre_evict_grown` uses the exact
    ///   `scheduled_state_budget_at_pool_blocks(12)` (= 10*bpb, not naive
    ///   11*bpb), rejects infeasible `projected_held(6) + candidate(5) = 11`,
    ///   and preserves peer 1 untouched.
    /// - Subcase 2: On the no-idle-peer final grow path, growing 8 -> 12
    ///   drops state budget below `held + candidate`. When extent reclaim is
    ///   allowed, empty extents shrink back and it returns `Reject`; when
    ///   nothing can be reclaimed, it returns `Err(scheduled_state_exceeded)`
    ///   instead of admitting over budget; when RAM prefix state covers the
    ///   shortfall, it admits cleanly (or falls back exclusive if the media
    ///   prefix was evicted).
    #[test]
    fn below_ceiling_growth_copy_charge_rejects_infeasible_and_guards_final_grow() {
        if mlx_paged_attn::metal::MetalState::get().is_err() {
            return;
        }

        // Subcase 1: Pre-eviction feasibility check with idle peer.
        {
            let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
            let mut adapter = tiny_paged_adapter_with(recency, 8, 24);
            adapter.set_extent_growth(4);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
            adapter.begin_request(1).expect("begin idle peer");
            adapter
                .allocate_suffix_blocks_for(1, 6 * 16)
                .expect("peer holds 6 blocks");
            let bpb = adapter.bytes_per_block().expect("bytes per block");

            let mut peer_held_state = HashMap::new();
            peer_held_state.insert(1, 4u64.saturating_mul(bpb));
            let backend = GrowthCopyStateBudgetBackend {
                adapter,
                base_budget_bytes: 25u64.saturating_mul(bpb),
                base_held_state_bytes: 6u64.saturating_mul(bpb),
                reclaimable_prefix_state_bytes: 0,
                peer_held_state,
                full_layers: 4,
                allow_extent_reclaim: true,
                reclaim_drops_media_prefix: false,
                media_prefix_ready: true,
                snapshot_total_cap: None,
                reclaim_calls: 0,
                cached_history: Vec::new(),
            };
            let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
            state.owner_sequences.insert("idle-peer".into(), 1);
            let snapshot = state
                .inner
                .scheduler_cache_snapshot()
                .expect("snapshot")
                .expect("some snapshot");
            let mut evicted_peers = Vec::new();
            let plan = state
                .try_reserve_with_policy_inner(
                    2,
                    12,
                    0,
                    5u64.saturating_mul(bpb),
                    snapshot,
                    false,
                    true,
                    0,
                    None,
                    Some(CachedMediaReadyCheck {
                        seq_id: 2,
                        tokens: &[],
                        reuse_cache: true,
                        cache_salt: 0,
                        contended: false,
                    }),
                    |backend, victim| {
                        evicted_peers.push(victim);
                        backend.release_scheduled_cache(victim)
                    },
                )
                .expect("below-ceiling infeasible turn must reject cleanly");
            assert_eq!(state.inner.reclaim_calls, 1);
            assert!(matches!(
                plan.outcome,
                MemoryReserveOutcome::Reject { total_blocks: 8 }
            ));
            assert!(
                evicted_peers.is_empty(),
                "idle peer must not be evicted when below-ceiling growth-copy charge makes turn infeasible"
            );
            assert!(state.inner.adapter.block_table_for(1).is_some());
            assert_eq!(
                state.inner.scheduled_state_held_bytes(1),
                4u64.saturating_mul(bpb)
            );
        }

        // Subcase 2a: Final grow path (no idle peers), extent reclaim restores 8 blocks -> Reject.
        {
            let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
            let mut adapter = tiny_paged_adapter_with(recency, 8, 24);
            adapter.set_extent_growth(4);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
            let bpb = adapter.bytes_per_block().expect("bytes per block");
            let backend = GrowthCopyStateBudgetBackend {
                adapter,
                base_budget_bytes: 25u64.saturating_mul(bpb),
                base_held_state_bytes: 6u64.saturating_mul(bpb),
                reclaimable_prefix_state_bytes: 0,
                peer_held_state: HashMap::new(),
                full_layers: 4,
                allow_extent_reclaim: true,
                reclaim_drops_media_prefix: false,
                media_prefix_ready: true,
                snapshot_total_cap: None,
                reclaim_calls: 0,
                cached_history: Vec::new(),
            };
            let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
            let snapshot = state
                .inner
                .scheduler_cache_snapshot()
                .expect("snapshot")
                .expect("some snapshot");
            let plan = state
                .try_reserve_with_policy_inner(
                    2,
                    12,
                    0,
                    5u64.saturating_mul(bpb),
                    snapshot,
                    false,
                    true,
                    0,
                    None,
                    None,
                    |_, _| Ok(()),
                )
                .expect("post-final-grow shrink must return Reject");
            assert_eq!(state.inner.reclaim_calls, 1);
            assert!(plan.reclaimed_state);
            assert!(matches!(
                plan.outcome,
                MemoryReserveOutcome::Reject { total_blocks: 8 }
            ));
            assert_eq!(state.inner.adapter.block_capacity(), 8);
        }

        // Subcase 2b: Final grow path (no idle peers), nothing reclaimable -> Err(working memory).
        {
            let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
            let mut adapter = tiny_paged_adapter_with(recency, 8, 24);
            adapter.set_extent_growth(4);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
            let bpb = adapter.bytes_per_block().expect("bytes per block");
            let backend = GrowthCopyStateBudgetBackend {
                adapter,
                base_budget_bytes: 25u64.saturating_mul(bpb),
                base_held_state_bytes: 6u64.saturating_mul(bpb),
                reclaimable_prefix_state_bytes: 0,
                peer_held_state: HashMap::new(),
                full_layers: 4,
                allow_extent_reclaim: false,
                reclaim_drops_media_prefix: false,
                media_prefix_ready: true,
                snapshot_total_cap: None,
                reclaim_calls: 0,
                cached_history: Vec::new(),
            };
            let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
            let snapshot = state
                .inner
                .scheduler_cache_snapshot()
                .expect("snapshot")
                .expect("some snapshot");
            let err = state
                .try_reserve_with_policy_inner(
                    2,
                    12,
                    0,
                    5u64.saturating_mul(bpb),
                    snapshot,
                    false,
                    true,
                    0,
                    None,
                    None,
                    |_, _| Ok(()),
                )
                .expect_err("must never admit over off-pool state budget after final grow");
            assert!(
                err.to_string().contains("working memory"),
                "expected scheduled_state_exceeded error, got: {err}"
            );
            let grown_capacity = state.inner.adapter.block_capacity();
            assert!(
                grown_capacity > 8,
                "final grow must have resized pool before state error, got {grown_capacity}"
            );
            assert_eq!(
                state.scheduler.stats().block_capacity,
                grown_capacity,
                "post-grow scheduled_state_exceeded error must update scheduler memory telemetry"
            );
        }

        // Subcase 2c: Final grow path reclaims RAM prefix state -> Admitted (and FallbackExclusive when media prefix is dropped).
        for (drops_media, expect_fallback) in [(false, false), (true, true)] {
            let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
            let mut adapter = tiny_paged_adapter_with(recency, 8, 24);
            adapter.set_extent_growth(4);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
            let bpb = adapter.bytes_per_block().expect("bytes per block");
            let backend = GrowthCopyStateBudgetBackend {
                adapter,
                base_budget_bytes: 25u64.saturating_mul(bpb),
                base_held_state_bytes: 5u64.saturating_mul(bpb),
                reclaimable_prefix_state_bytes: bpb,
                peer_held_state: HashMap::new(),
                full_layers: 4,
                allow_extent_reclaim: true,
                reclaim_drops_media_prefix: drops_media,
                media_prefix_ready: true,
                snapshot_total_cap: None,
                reclaim_calls: 0,
                cached_history: Vec::new(),
            };
            let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
            let snapshot = state
                .inner
                .scheduler_cache_snapshot()
                .expect("snapshot")
                .expect("some snapshot");
            let tokens = [1u32, 2, 3, 4];
            let media_check = drops_media.then_some(CachedMediaReadyCheck {
                seq_id: 2,
                tokens: &tokens,
                reuse_cache: true,
                cache_salt: 0,
                contended: false,
            });
            let plan = state
                .try_reserve_with_policy_inner(
                    2,
                    12,
                    0,
                    5u64.saturating_mul(bpb),
                    snapshot,
                    false,
                    true,
                    0,
                    None,
                    media_check,
                    |_, _| Ok(()),
                )
                .expect("post-final-grow RAM state reclaim must succeed");
            assert_eq!(state.inner.reclaim_calls, 1);
            assert!(plan.reclaimed_state);
            if expect_fallback {
                assert!(matches!(
                    plan.outcome,
                    MemoryReserveOutcome::FallbackExclusive
                ));
                assert_eq!(
                    state.scheduler.stats().block_capacity,
                    state.inner.adapter.block_capacity(),
                    "post-grow FallbackExclusive must update scheduler memory telemetry"
                );
            } else {
                assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
                assert_eq!(state.inner.adapter.block_capacity(), 12);
                assert_eq!(
                    scheduled_state_fit(
                        state.inner.scheduled_state_capacity(),
                        0,
                        5u64.saturating_mul(bpb),
                    ),
                    ScheduledStateFit::Fits
                );
            }
        }
    }

    /// Codex R9 F1 regression (at pool ceiling):
    /// At `max_total_blocks = 12` (`full_layers = 4`), growing 8 -> 12
    /// drops the growth-copy charge from 2*bpb to 0, so budget only drops
    /// by 2*bpb (10 -> 8) rather than 4*bpb (10 -> 6). A feasible turn
    /// (`projected_held(3) + candidate(4) = 7 <= 8`) must admit cleanly
    /// instead of false-rejecting against the naive 6*bpb estimate.
    #[test]
    fn at_ceiling_released_growth_copy_charge_admits_feasible_turn() {
        if mlx_paged_attn::metal::MetalState::get().is_err() {
            return;
        }
        let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
        let mut adapter = tiny_paged_adapter_with(recency, 8, 12);
        adapter.set_extent_growth(4);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
        adapter.begin_request(1).expect("begin idle peer");
        adapter
            .allocate_suffix_blocks_for(1, 6 * 16)
            .expect("peer holds 6 blocks");
        let bpb = adapter.bytes_per_block().expect("bytes per block");

        let mut peer_held_state = HashMap::new();
        peer_held_state.insert(1, 3u64.saturating_mul(bpb));
        let backend = GrowthCopyStateBudgetBackend {
            adapter,
            base_budget_bytes: 20u64.saturating_mul(bpb),
            base_held_state_bytes: 3u64.saturating_mul(bpb),
            reclaimable_prefix_state_bytes: 0,
            peer_held_state,
            full_layers: 4,
            allow_extent_reclaim: true,
            reclaim_drops_media_prefix: false,
            media_prefix_ready: true,
            snapshot_total_cap: None,
            reclaim_calls: 0,
            cached_history: Vec::new(),
        };
        let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
        state.owner_sequences.insert("idle-peer".into(), 1);
        let snapshot = state
            .inner
            .scheduler_cache_snapshot()
            .expect("snapshot")
            .expect("some snapshot");
        let mut evicted_peers = Vec::new();
        let plan = state
            .try_reserve_with_policy_inner(
                2,
                12,
                0,
                4u64.saturating_mul(bpb),
                snapshot,
                false,
                true,
                0,
                None,
                Some(CachedMediaReadyCheck {
                    seq_id: 2,
                    tokens: &[],
                    reuse_cache: true,
                    cache_salt: 0,
                    contended: false,
                }),
                |backend, victim| {
                    evicted_peers.push(victim);
                    backend.release_scheduled_cache(victim)
                },
            )
            .expect("at-ceiling turn must admit cleanly");
        assert_eq!(state.inner.reclaim_calls, 1);
        assert!(plan.reclaimed_state);
        assert!(
            matches!(plan.outcome, MemoryReserveOutcome::Admitted),
            "expected Admitted at pool ceiling, got {:?}",
            plan.outcome
        );
        assert_eq!(evicted_peers, vec![1]);
        assert_eq!(state.inner.adapter.block_capacity(), 12);
        assert_eq!(
            scheduled_state_fit(
                state.inner.scheduled_state_capacity(),
                0,
                4u64.saturating_mul(bpb),
            ),
            ScheduledStateFit::Fits
        );
    }

    /// Partial headroom-capped grow (`before_total = 6`, `min_growth = 2`,
    /// cap = `7`) must reject immediately without looping into
    /// `pre_evict_grown` and evicting idle peers.
    #[test]
    fn partial_headroom_capped_grow_rejects_without_evicting_idle_peers() {
        if mlx_paged_attn::metal::MetalState::get().is_err() {
            return;
        }

        // Case 1: `try_grow_pool(2)` returns `Some(grown)` capped at 7 (< 6 + 2 = 8).
        // Idle peer holds off-pool state so looping into `pre_evict_grown`
        // would falsely set `pre_evict_reclaiming_state` and evict peer 1.
        {
            let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
            let mut adapter = tiny_paged_adapter_with(recency, 6, 12);
            adapter.set_extent_growth(1);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
            adapter.begin_request(1).expect("begin idle peer");
            adapter
                .allocate_suffix_blocks_for(1, 4 * 16)
                .expect("peer holds 4 blocks");
            let bpb = adapter.bytes_per_block().expect("bytes per block");

            let mut peer_held_state = HashMap::new();
            peer_held_state.insert(1, 4u64.saturating_mul(bpb));
            let backend = GrowthCopyStateBudgetBackend {
                adapter,
                base_budget_bytes: 20u64.saturating_mul(bpb),
                base_held_state_bytes: 0,
                reclaimable_prefix_state_bytes: 0,
                peer_held_state,
                full_layers: 4,
                allow_extent_reclaim: true,
                reclaim_drops_media_prefix: false,
                media_prefix_ready: true,
                snapshot_total_cap: Some(7),
                reclaim_calls: 0,
                cached_history: Vec::new(),
            };
            let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
            state.owner_sequences.insert("idle-peer".into(), 1);
            let snapshot = state
                .inner
                .scheduler_cache_snapshot()
                .expect("snapshot")
                .expect("some snapshot");
            assert_eq!(snapshot.blocks.total_blocks, 6);
            let mut evicted_peers = Vec::new();
            let plan = state
                .try_reserve_with_policy_inner(
                    2,
                    8,
                    0,
                    2u64.saturating_mul(bpb),
                    snapshot,
                    false,
                    true,
                    0,
                    None,
                    Some(CachedMediaReadyCheck {
                        seq_id: 2,
                        tokens: &[],
                        reuse_cache: true,
                        cache_salt: 0,
                        contended: false,
                    }),
                    |backend, victim| {
                        evicted_peers.push(victim);
                        backend.release_scheduled_cache(victim)
                    },
                )
                .expect("partial grow must reject cleanly");
            assert!(
                matches!(
                    plan.outcome,
                    MemoryReserveOutcome::Reject { total_blocks: 7 }
                ),
                "expected Reject at partial cap 7, got {:?}",
                plan.outcome
            );
            assert!(
                evicted_peers.is_empty(),
                "idle peer must be preserved when grow stops below min_growth: {evicted_peers:?}"
            );
            assert!(state.inner.adapter.block_table_for(1).is_some());
            assert_eq!(
                state.inner.scheduled_state_held_bytes(1),
                4u64.saturating_mul(bpb)
            );
        }

        // Case 2: Live headroom probe cap = 7 declines `try_grow_pool(2)` -> Reject at 6, peer preserved.
        {
            let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
            let mut adapter = tiny_paged_adapter_with(recency, 6, 12);
            adapter.set_extent_growth(1);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(|req| Ok(req.min(7)))));
            adapter.begin_request(1).expect("begin idle peer");
            adapter
                .allocate_suffix_blocks_for(1, 4 * 16)
                .expect("peer holds 4 blocks");
            let bpb = adapter.bytes_per_block().expect("bytes per block");

            let mut peer_held_state = HashMap::new();
            peer_held_state.insert(1, 4u64.saturating_mul(bpb));
            let backend = GrowthCopyStateBudgetBackend {
                adapter,
                base_budget_bytes: 20u64.saturating_mul(bpb),
                base_held_state_bytes: 0,
                reclaimable_prefix_state_bytes: 0,
                peer_held_state,
                full_layers: 4,
                allow_extent_reclaim: true,
                reclaim_drops_media_prefix: false,
                media_prefix_ready: true,
                snapshot_total_cap: None,
                reclaim_calls: 0,
                cached_history: Vec::new(),
            };
            let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
            state.owner_sequences.insert("idle-peer".into(), 1);
            let snapshot = state
                .inner
                .scheduler_cache_snapshot()
                .expect("snapshot")
                .expect("some snapshot");
            let mut evicted_peers = Vec::new();
            let plan = state
                .try_reserve_with_policy_inner(
                    2,
                    8,
                    0,
                    2u64.saturating_mul(bpb),
                    snapshot,
                    false,
                    true,
                    0,
                    None,
                    Some(CachedMediaReadyCheck {
                        seq_id: 2,
                        tokens: &[],
                        reuse_cache: true,
                        cache_salt: 0,
                        contended: false,
                    }),
                    |backend, victim| {
                        evicted_peers.push(victim);
                        backend.release_scheduled_cache(victim)
                    },
                )
                .expect("headroom-declined grow must reject cleanly");
            assert!(matches!(
                plan.outcome,
                MemoryReserveOutcome::Reject { total_blocks: 6 }
            ));
            assert!(evicted_peers.is_empty());
            assert!(state.inner.adapter.block_table_for(1).is_some());
        }
    }

    /// Codex R10 F1 regression: a text-only turn (`cached_media_check = None`)
    /// skips the cached-media pre-eviction feasibility check, so when the
    /// headroom probe declines growth while an idle peer still holds off-pool
    /// state, admission reclaims the idle peer first and admits cleanly when
    /// the subsequent final pool grow succeeds.
    #[test]
    fn text_only_headroom_declined_grow_reclaims_idle_peer_and_admits() {
        use std::sync::atomic::{AtomicU32, AtomicUsize};

        if mlx_paged_attn::metal::MetalState::get().is_err() {
            return;
        }
        let headroom_cap = Arc::new(AtomicU32::new(6));
        let declined_probes = Arc::new(AtomicUsize::new(0));
        let admitted_probes = Arc::new(AtomicUsize::new(0));

        let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
        let mut adapter = tiny_paged_adapter_with(recency, 6, 12);
        adapter.set_extent_growth(4);
        {
            let cap = Arc::clone(&headroom_cap);
            let declined = Arc::clone(&declined_probes);
            let admitted = Arc::clone(&admitted_probes);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(move |req| {
                let limit = cap.load(Ordering::Relaxed);
                let granted = req.min(limit);
                if granted < req {
                    declined.fetch_add(1, Ordering::Relaxed);
                } else {
                    admitted.fetch_add(1, Ordering::Relaxed);
                }
                Ok(granted)
            })));
        }
        adapter.begin_request(1).expect("begin idle peer");
        adapter
            .allocate_suffix_blocks_for(1, 2 * 16)
            .expect("peer holds 2 blocks");
        let bpb = adapter.bytes_per_block().expect("bytes per block");

        let mut peer_held_state = HashMap::new();
        peer_held_state.insert(1, 4u64.saturating_mul(bpb));
        let backend = GrowthCopyStateBudgetBackend {
            adapter,
            base_budget_bytes: 20u64.saturating_mul(bpb),
            base_held_state_bytes: 0,
            reclaimable_prefix_state_bytes: 0,
            peer_held_state,
            full_layers: 4,
            allow_extent_reclaim: true,
            reclaim_drops_media_prefix: false,
            media_prefix_ready: true,
            snapshot_total_cap: None,
            reclaim_calls: 0,
            cached_history: Vec::new(),
        };
        let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
        state.owner_sequences.insert("idle-peer".into(), 1);
        let snapshot = state
            .inner
            .scheduler_cache_snapshot()
            .expect("snapshot")
            .expect("some snapshot");
        assert_eq!(snapshot.blocks.total_blocks, 6);
        assert_eq!(snapshot.blocks.free_blocks, 4);

        let mut evicted_peers = Vec::new();
        let cap_on_reclaim = Arc::clone(&headroom_cap);
        let plan = state
            .try_reserve_with_policy_inner(
                2,
                7,
                0,
                2u64.saturating_mul(bpb),
                snapshot,
                false,
                true,
                0,
                None,
                None,
                |backend, victim| {
                    // `reclaim_one_idle_scheduled_with` releases off-pool
                    // state before `release_cache`; freeing it opens host
                    // headroom for the subsequent final pool grow.
                    assert_eq!(backend.scheduled_state_held_bytes(victim), 0);
                    evicted_peers.push(victim);
                    backend.release_scheduled_cache(victim)?;
                    cap_on_reclaim.store(12, Ordering::Relaxed);
                    Ok(())
                },
            )
            .expect("text-only turn must reclaim idle peer and admit after final grow");
        assert_eq!(declined_probes.load(Ordering::Relaxed), 1);
        assert_eq!(admitted_probes.load(Ordering::Relaxed), 1);
        assert_eq!(evicted_peers, vec![1]);
        assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
        assert!(state.inner.adapter.block_table_for(1).is_none());
        assert_eq!(state.inner.scheduled_state_held_bytes(1), 0);
        assert_eq!(state.inner.adapter.block_capacity(), 10);
        assert_eq!(
            scheduled_state_fit(
                state.inner.scheduled_state_capacity(),
                0,
                2u64.saturating_mul(bpb),
            ),
            ScheduledStateFit::Fits
        );
    }

    #[test]
    fn pre_growth_probe_admitting_after_try_grow_pool_does_not_count_as_deferred() {
        if mlx_paged_attn::metal::MetalState::get().is_err() {
            return;
        }
        for may_wait in [false, true] {
            let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
            let mut adapter = tiny_paged_adapter_with(recency, 6, 12);
            adapter.set_extent_growth(4);
            adapter.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
            let bpb = adapter.bytes_per_block().expect("bytes per block");

            let backend = GrowthCopyStateBudgetBackend {
                adapter,
                base_budget_bytes: 100u64.saturating_mul(bpb),
                base_held_state_bytes: 0,
                reclaimable_prefix_state_bytes: 0,
                peer_held_state: HashMap::new(),
                full_layers: 4,
                allow_extent_reclaim: false,
                reclaim_drops_media_prefix: false,
                media_prefix_ready: true,
                snapshot_total_cap: None,
                reclaim_calls: 0,
                cached_history: Vec::new(),
            };
            let mut state = HybridSchedulerState::new(backend).expect("scheduler state");
            let snapshot = state
                .inner
                .scheduler_cache_snapshot()
                .expect("snapshot")
                .expect("some snapshot");
            assert_eq!(snapshot.blocks.total_blocks, 6);
            assert_eq!(snapshot.blocks.free_blocks, 6);

            let plan = state
                .try_reserve_with_policy_inner(
                    1,
                    8,
                    0,
                    0,
                    snapshot,
                    may_wait,
                    true,
                    0,
                    None,
                    None,
                    GrowthCopyStateBudgetBackend::release_scheduled_cache,
                )
                .expect("grow-and-admit reserve outcome");
            assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
            assert_eq!(state.inner.adapter.block_capacity(), 10);
            assert_eq!(state.scheduler.stats().admission_deferred_state, 0);
            assert_eq!(state.scheduler.stats().admission_deferred_blocks, 0);
            assert_eq!(state.scheduler.stats().block_capacity, 10);
        }
    }

    #[test]
    fn genuine_block_and_state_deferrals_increment_distinct_counters() {
        if mlx_paged_attn::metal::MetalState::get().is_err() {
            return;
        }
        let make_fixed_state = |base_budget_blocks: u64, base_held_blocks: u64| {
            let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
            let adapter = tiny_paged_adapter_with(recency, 6, 6);
            let bpb = adapter.bytes_per_block().expect("bytes per block");
            let backend = GrowthCopyStateBudgetBackend {
                adapter,
                base_budget_bytes: base_budget_blocks.saturating_mul(bpb),
                base_held_state_bytes: base_held_blocks.saturating_mul(bpb),
                reclaimable_prefix_state_bytes: 0,
                peer_held_state: HashMap::new(),
                full_layers: 4,
                allow_extent_reclaim: false,
                reclaim_drops_media_prefix: false,
                media_prefix_ready: true,
                snapshot_total_cap: None,
                reclaim_calls: 0,
                cached_history: Vec::new(),
            };
            let state = HybridSchedulerState::new(backend).expect("scheduler state");
            let snapshot = state
                .inner
                .scheduler_cache_snapshot()
                .expect("snapshot")
                .expect("some snapshot");
            (state, snapshot, bpb)
        };

        // Case 1: Genuine KV block shortfall -> `admission_deferred_blocks == 1`.
        {
            let (mut state, snapshot, _bpb) = make_fixed_state(100, 0);
            let plan = state
                .try_reserve_with_policy_inner(
                    2,
                    8,
                    0,
                    0,
                    snapshot,
                    true,
                    true,
                    0,
                    None,
                    None,
                    GrowthCopyStateBudgetBackend::release_scheduled_cache,
                )
                .expect("block defer");
            assert!(matches!(plan.outcome, MemoryReserveOutcome::Defer));
            assert_eq!(state.scheduler.stats().admission_deferred_blocks, 1);
            assert_eq!(state.scheduler.stats().admission_deferred_state, 0);
        }

        // Case 2: Genuine scheduled-state shortfall -> `admission_deferred_state == 1`.
        // Pool charge is 6*bpb (at max), so budget = 16*bpb - 6*bpb = 10*bpb;
        // held (7*bpb) + candidate (5*bpb) > 10*bpb while candidate <= 10*bpb.
        {
            let (mut state, snapshot, bpb) = make_fixed_state(16, 7);
            let plan = state
                .try_reserve_with_policy_inner(
                    2,
                    2,
                    0,
                    5u64.saturating_mul(bpb),
                    snapshot,
                    true,
                    true,
                    0,
                    None,
                    None,
                    GrowthCopyStateBudgetBackend::release_scheduled_cache,
                )
                .expect("scheduled-state defer");
            assert!(matches!(plan.outcome, MemoryReserveOutcome::Defer));
            assert_eq!(state.scheduler.stats().admission_deferred_state, 1);
            assert_eq!(state.scheduler.stats().admission_deferred_blocks, 0);
        }

        // Case 3: Unified-memory candidate_state_bytes pushes total over while
        // KV blocks alone fit -> `admission_deferred_state == 1`.
        {
            let (mut state, snapshot, bpb) = make_fixed_state(100, 0);
            let plan = state
                .try_reserve_with_policy_inner(
                    2,
                    2,
                    5u64.saturating_mul(bpb),
                    0,
                    snapshot,
                    true,
                    true,
                    0,
                    None,
                    None,
                    GrowthCopyStateBudgetBackend::release_scheduled_cache,
                )
                .expect("unified-state defer");
            assert!(matches!(plan.outcome, MemoryReserveOutcome::Defer));
            assert_eq!(state.scheduler.stats().admission_deferred_state, 1);
            assert_eq!(state.scheduler.stats().admission_deferred_blocks, 0);
        }

        // Case 4: Reject (`may_wait = false`) does not increment either deferral counter.
        {
            let (mut state, snapshot, _bpb) = make_fixed_state(100, 0);
            let plan = state
                .try_reserve_with_policy_inner(
                    2,
                    8,
                    0,
                    0,
                    snapshot,
                    false,
                    true,
                    0,
                    None,
                    None,
                    GrowthCopyStateBudgetBackend::release_scheduled_cache,
                )
                .expect("reject");
            assert!(matches!(
                plan.outcome,
                MemoryReserveOutcome::Reject { total_blocks: 6 }
            ));
            assert_eq!(state.scheduler.stats().admission_deferred_blocks, 0);
            assert_eq!(state.scheduler.stats().admission_deferred_state, 0);
        }
    }

    /// Regression for Codex Finding 3: when `project_own_stale_release` computes
    /// a non-zero `own_transfer` (cached blocks on the owner's idle stale table
    /// colliding with `stored_credit`) and the reservation ALREADY fits without
    /// releasing that stale table (`release_own_stale == false`), telemetry must
    /// record the actual unprojected `reservation_blocks` (not overstated by
    /// `own_transfer`) on both the main-loop and post-grow admission paths.
    #[test]
    fn admission_telemetry_uses_actual_reservation_when_own_stale_not_released() {
        if mlx_paged_attn::metal::MetalState::get().is_err() {
            return;
        }
        // Helper: seed idle seq 1 with 1 uncached block (newly_free = 1) + 2 cached
        // blocks (newly_cache_only = 2) so releasing seq 1 yields `net_gain >= 1`
        // AND `own_transfer = min(2, stored_credit) = 2`.
        let make_stale_owner_state = |initial_blocks: u32, max_blocks: u32| {
            let recency = Arc::new(mlx_paged_attn::CacheRecency::new());
            let mut adapter = tiny_paged_adapter_with(recency, initial_blocks, max_blocks);
            adapter.set_extent_growth(4);
            let bpb = adapter.bytes_per_block().expect("bytes per block");
            let tokens: Vec<u32> = (100..136).collect(); // 2 full blocks (32 tok) + 1 partial (4 tok)
            adapter.reset_for_new_request(1).expect("seq 1");
            assert_eq!(
                adapter.allocate_suffix_blocks(tokens.len() as u32).unwrap(),
                3
            );
            adapter.record_tokens(&tokens).unwrap();
            assert_eq!(adapter.register_full_blocks_for_reuse(&[], 0).unwrap(), 2);
            // Seq 1 stays allocated/idle (3 held blocks: 2 cached + 1 uncached).
            let (newly_free, newly_cache_only) = adapter.releasable_block_counts_of(&[1]);
            assert_eq!((newly_free, newly_cache_only), (1, 2));

            let backend = GrowthCopyStateBudgetBackend {
                adapter,
                base_budget_bytes: 1_000u64.saturating_mul(bpb),
                base_held_state_bytes: 0,
                reclaimable_prefix_state_bytes: 0,
                peer_held_state: HashMap::new(),
                full_layers: 4,
                allow_extent_reclaim: false,
                reclaim_drops_media_prefix: false,
                media_prefix_ready: true,
                snapshot_total_cap: None,
                reclaim_calls: 0,
                cached_history: Vec::new(),
            };
            let state = HybridSchedulerState::new(backend).expect("scheduler state");
            let snapshot = state
                .inner
                .scheduler_cache_snapshot()
                .expect("snapshot")
                .expect("some snapshot");
            (state, snapshot, bpb)
        };

        // 1. Main-loop Admitted path: pool has 10 total, 7 free (3 held by idle seq 1).
        //    `reservation_blocks = 3`, `stored_credit = 2` -> `own_transfer = 2`
        //    (projected reservation = 5), fits WITHOUT releasing seq 1 (`3 <= 7`).
        {
            let (mut state, snapshot, bpb) = make_stale_owner_state(10, 10);
            assert_eq!(snapshot.blocks.free_blocks, 7);
            let plan = state
                .try_reserve_with_policy_inner(
                    1,
                    3,
                    0,
                    0,
                    snapshot,
                    false,
                    true,
                    2,
                    None,
                    None,
                    GrowthCopyStateBudgetBackend::release_scheduled_cache,
                )
                .expect("main-loop admit");
            assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
            assert!(
                !plan.release_own_stale,
                "must fit without releasing idle seq 1's stale table"
            );
            assert_eq!(state.scheduler.stats().free_blocks, 7);
            assert_eq!(
                state.scheduler.stats().reserved_blocks,
                3,
                "reserved_blocks must reflect actual reservation (3), not projected 3 + own_transfer(2)"
            );
            assert_eq!(state.scheduler.stats().reserved_block_bytes, 3 * bpb);
        }

        // 2. Post-grow Admitted path: pool starts at 6 total, 3 free (3 held by idle seq 1),
        //    max = 12, extent = 4. Request wants `reservation_blocks = 5`, `stored_credit = 2`
        //    (`own_transfer = 2`, projected = 7 > 3+3). Pool grows 6 -> 10 (7 free), after which
        //    actual reservation `5 <= 7` fits WITHOUT releasing seq 1!
        {
            let (mut state, snapshot, bpb) = make_stale_owner_state(6, 12);
            assert_eq!(snapshot.blocks.free_blocks, 3);
            let plan = state
                .try_reserve_with_policy_inner(
                    1,
                    5,
                    0,
                    0,
                    snapshot,
                    false,
                    true,
                    2,
                    None,
                    None,
                    GrowthCopyStateBudgetBackend::release_scheduled_cache,
                )
                .expect("post-grow admit");
            assert!(matches!(plan.outcome, MemoryReserveOutcome::Admitted));
            assert!(
                !plan.release_own_stale,
                "post-grow pool (7 free) must fit 5 blocks without releasing stale table"
            );
            assert_eq!(state.inner.adapter.block_capacity(), 10);
            assert_eq!(state.scheduler.stats().block_capacity, 10);
            assert_eq!(state.scheduler.stats().free_blocks, 7);
            assert_eq!(
                state.scheduler.stats().reserved_blocks,
                5,
                "post-grow reserved_blocks must reflect actual reservation (5), not projected 5 + own_transfer(2)"
            );
            assert_eq!(state.scheduler.stats().reserved_block_bytes, 5 * bpb);
        }
    }
}

#[test]
fn preemption_replay_preserves_initial_prompt_tokens_for_penalties() {
    use std::convert::Infallible;

    use mlx_core::decode_profiler::DecodeProfiler;
    use mlx_core::engine::backend::{
        DecodeStep, PagedBackend, ResetScope, SaveStateArgs, TurnOutput, TurnSetup, WholeTurnArgs,
    };
    use mlx_core::engine::penalties::{ReasoningTracker, apply_all_penalties_with_prompt_len};
    use mlx_core::engine::plan::{ExecutionPlan, PagedAttentionPlan};
    use mlx_core::engine::scheduler::install_preemption_replay;
    use mlx_core::models::gemma4::dspark_decode::tests::tiny_qwen_tokenizer;
    use mlx_core::stream::DeviceType;
    use mlx_core::tokenizer::ChatMessage;

    const VOCAB: usize = 16;
    const EOS_ID: u32 = 15;
    // Distinct token ids outside prompt [0, 1, 2, 3]:
    // base logits: tok 5 = 10.0, tok 6 = 9.0, tok 7 = 8.0, tok 8 = 7.0.
    // With presence_penalty = 2.0, frequency_penalty = 1.5 (total drop 3.5 on first emit):
    //   step 0 (prefill): 5 wins (10.0)
    //   step 1 (decode):  5 -> 6.5, 6 wins (9.0)
    //   <preempt + replay [0,1,2,3,5], turn.prompt_tokens = 5, initial_prompt_tokens = 4>
    //   step 2 (decode):
    //     with initial_prompt_tokens=4: generated=[5, 6] => 5->6.5, 6->5.5, 7 wins (8.0)
    //     if mutated prompt_tokens=5 were used: generated=[6] => 5 stays 10.0 and WINS AGAIN (bug!)
    fn fixed_logits() -> Vec<f32> {
        let mut logits = vec![0.0f32; VOCAB];
        logits[5] = 10.0;
        logits[6] = 9.0;
        logits[7] = 8.0;
        logits[8] = 7.0;
        logits
    }

    struct DummyDecode;
    impl DecodeStep for DummyDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            unreachable!("unused")
        }
    }

    #[derive(Clone, Debug, Default)]
    struct Prefix {
        cached: usize,
        suffix: usize,
    }
    impl PagedPrefix for Prefix {
        fn effective_cached_prefix_len(&self) -> usize {
            self.cached
        }
        fn suffix_len(&self) -> usize {
            self.suffix
        }
    }

    struct PenaltyPreemptionBackend {
        tokenizer: Arc<Qwen3Tokenizer>,
    }
    impl PenaltyPreemptionBackend {
        fn new() -> Self {
            Self {
                tokenizer: tiny_qwen_tokenizer(),
            }
        }
    }

    impl ChatBackend for PenaltyPreemptionBackend {
        type Decode<'a> = DummyDecode;
        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            Ok(Arc::clone(&self.tokenizer))
        }
        fn family_name(&self) -> &'static str {
            "penalty_preemption_mock"
        }
        fn has_live_session(&self) -> bool {
            false
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(EOS_ID)
        }
        fn render_prompt(
            &self,
            _tok: &Qwen3Tokenizer,
            _messages: &[ChatMessage],
            _config: &ChatConfig,
            _preserve_thinking: bool,
        ) -> Result<Vec<u32>> {
            Ok(vec![0, 1, 2, 3])
        }
        fn cached_token_history(&self) -> &[u32] {
            &[]
        }
        fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: Stream) -> Result<MxArray> {
            MxArray::from_float32(&fixed_logits(), &[1, VOCAB as i64])
        }
        fn begin_decode(&mut self, _turn: &TurnSetup<'_>) -> Result<Self::Decode<'_>> {
            Ok(DummyDecode)
        }
        fn execution_plan(&self) -> ExecutionPlan {
            ExecutionPlan {
                paged_attention: Some(PagedAttentionPlan {
                    supports_delta: false,
                }),
                ..ExecutionPlan::TEXT_ONLY
            }
        }
        fn run_paged_turn(&mut self, _args: &mut WholeTurnArgs<'_>) -> Result<TurnOutput> {
            unreachable!("unused")
        }
    }

    impl PagedBackend for PenaltyPreemptionBackend {
        type PagedDecode<'a> = DummyDecode;
        type PrefixState = Prefix;
        fn prime_prefix_state(
            &mut self,
            plan: &[u32],
            _reuse_cache: bool,
            _block_size: usize,
            _extra_keys: &[u64],
            _cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            Ok(Prefix {
                cached: 0,
                suffix: plan.len(),
            })
        }
        fn paged_prefill(
            &mut self,
            _suffix_tokens: &[u32],
            _prefix: &Self::PrefixState,
            _stream: Stream,
        ) -> Result<MxArray> {
            MxArray::from_float32(&fixed_logits(), &[1, VOCAB as i64])
        }
        fn begin_paged_decode(&mut self) -> Result<Self::PagedDecode<'_>> {
            Ok(DummyDecode)
        }
        fn finalize_paged_turn(&mut self, _reuse_cache: bool, _cache_salt: u64) {}
        fn abort_paged_turn(&mut self) {}
        fn save_paged_history(
            &mut self,
            _save_tokens: &[u32],
            _generated: &[u32],
            _keep_all: bool,
            _reuse_cache: bool,
        ) -> Result<()> {
            Ok(())
        }
    }

    impl HybridSchedulerBackend for PenaltyPreemptionBackend {
        type FamilyCommand = Infallible;
        type RestoreTicket = NoRestoreTicket;
        type OwnerState = Vec<u32>;
        type StepExecutor<'a> = HybridStepExecutor<'a, Self>;
        const SCHEDULER_NAME: &'static str = "PenaltyPreemptionMock";

        fn paged_adapter(&self) -> Option<&PagedKVCacheAdapter> {
            None
        }
        fn paged_adapter_mut(&mut self) -> Option<&mut PagedKVCacheAdapter> {
            None
        }
        fn max_position_embeddings(&self) -> i32 {
            1024
        }
        fn activate_paged_seq(&mut self, _seq_id: SeqId) -> Result<()> {
            Ok(())
        }
        fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
            let mut flat = Vec::with_capacity(rows.len() * VOCAB);
            let row = fixed_logits();
            for _ in rows {
                flat.extend_from_slice(&row);
            }
            MxArray::from_float32(&flat, &[rows.len() as i64, 1, VOCAB as i64])
        }
        fn replace_cached_token_history(&mut self, _history: Vec<u32>) {}
        fn owner_tokens(state: &Self::OwnerState) -> &[u32] {
            state
        }
        fn capture_owner_state(&mut self, _seq_id: SeqId) -> Self::OwnerState {
            Vec::new()
        }
        fn release_owner_resources(
            &mut self,
            _seq_id: Option<SeqId>,
            _state: Option<&Self::OwnerState>,
        ) -> Result<()> {
            Ok(())
        }
        fn build_scheduled_prefix(
            &self,
            _base: &Self::PrefixState,
            effective_cached_prefix_len: usize,
            suffix_len: usize,
            _full_tokens: Vec<u32>,
            _first_chunk: bool,
        ) -> Self::PrefixState {
            Prefix {
                cached: effective_cached_prefix_len,
                suffix: suffix_len,
            }
        }
        fn step_executor(&mut self) -> Self::StepExecutor<'_> {
            HybridStepExecutor::new(self)
        }
    }

    let prompt = vec![0u32, 1, 2, 3];
    let original_prompt_len = prompt.len();

    let make_turn = |inner: &PenaltyPreemptionBackend| {
        let config = ChatConfig {
            max_new_tokens: Some(4),
            temperature: Some(0.0),
            presence_penalty: Some(2.0),
            frequency_penalty: Some(1.5),
            repetition_penalty: Some(1.0),
            ..Default::default()
        };
        let params = inner.resolve_params(&config);
        let thinking = inner.thinking_setup(&config);
        let (reply, _rx) = tokio::sync::oneshot::channel();
        let payload = ScheduledTurn::new_for_test(
            "owner-1".to_string(),
            None,
            Arc::clone(&inner.tokenizer),
            EOS_ID,
            config,
            params,
            thinking,
            prompt.clone(),
            Prefix {
                cached: 0,
                suffix: original_prompt_len,
            },
            false,
            ScheduledReply::Sync(reply),
            ReasoningTracker::new(false, None, &[]),
            Stream::default(DeviceType::Gpu),
            DecodeProfiler::new("preemption-penalty-test", "mock"),
            16,
        );
        TurnState::new(
            1,
            prompt.clone(),
            0,
            Vec::new(),
            Some(Arc::new(AtomicBool::new(false))),
            payload,
        )
        .unwrap()
    };

    // 1. Uninterrupted baseline turn.
    let baseline = {
        let mut inner = PenaltyPreemptionBackend::new();
        let mut scheduler = Scheduler::<_, (), ()>::new(1, 16).unwrap();
        let turn = make_turn(&inner);
        assert_eq!(turn.initial_prompt_tokens, original_prompt_len);
        scheduler.enqueue_turn(turn).unwrap();
        let mut out = None;
        for _ in 0..32 {
            if let SchedulerAction::Stepped { completed, .. } = scheduler
                .drive_once(&mut HybridStepExecutor::new(&mut inner))
                .unwrap()
                && let Some(done) = completed.into_iter().next()
            {
                assert!(done.payload.failure.is_none(), "{:?}", done.payload.failure);
                out = Some(done.payload.generated_tokens);
                break;
            }
        }
        out.expect("baseline turn must complete")
    };
    assert_eq!(baseline, vec![5, 6, 7, 8]);

    // 2. Preempt mid-decode after tokens [5, 6] are in token_history so
    //    `install_preemption_replay` sets `turn.prompt_tokens = 5` (covering
    //    original prompt [0,1,2,3] + earlier generated token 5) while
    //    `turn.initial_prompt_tokens` stays 4.
    let mut inner = PenaltyPreemptionBackend::new();
    let mut scheduler = Scheduler::<_, (), ()>::new(1, 16).unwrap();
    scheduler.enqueue_turn(make_turn(&inner)).unwrap();

    let mut preempted_once = false;
    let mut resumed = None;
    for _ in 0..64 {
        if !preempted_once
            && scheduler
                .running_turn_mut(1)
                .is_some_and(|t| t.num_tokens as usize == original_prompt_len + 2)
        {
            let mut victim = scheduler.preempt_running(1).expect("preempt running turn");
            let replay = install_preemption_replay(&mut victim, &prompt, 16)
                .expect("install decode preemption replay");
            assert!(replay.suppress_sample);
            assert_eq!(replay.tokens, vec![0, 1, 2, 3, 5]);
            assert_eq!(victim.prompt_tokens, 5);
            assert_eq!(
                victim.initial_prompt_tokens, original_prompt_len,
                "initial_prompt_tokens must stay at original prompt length after preemption replay"
            );

            // Direct check: using `initial_prompt_tokens` penalizes earlier
            // generated token 5; using mutated `prompt_tokens` would miss it.
            let logits = MxArray::from_float32(&fixed_logits(), &[1, VOCAB as i64]).unwrap();
            let penalized_initial = apply_all_penalties_with_prompt_len(
                logits.clone(),
                &victim.token_history,
                victim.initial_prompt_tokens,
                &victim.payload.params,
            )
            .unwrap()
            .to_float32()
            .unwrap();
            let penalized_mutated = apply_all_penalties_with_prompt_len(
                logits,
                &victim.token_history,
                victim.prompt_tokens as usize,
                &victim.payload.params,
            )
            .unwrap()
            .to_float32()
            .unwrap();
            assert!((penalized_initial[5] - 6.5).abs() < 1e-4);
            assert!((penalized_mutated[5] - 10.0).abs() < 1e-4);

            victim.payload.prefix = Prefix {
                cached: 0,
                suffix: replay.tokens.len(),
            };
            victim.payload.preemption_replay = Some(replay);
            victim.status = TurnStatus::Waiting;
            scheduler.enqueue_turn(victim).unwrap();
            preempted_once = true;
        }

        if let SchedulerAction::Stepped { completed, .. } = scheduler
            .drive_once(&mut HybridStepExecutor::new(&mut inner))
            .unwrap()
            && let Some(done) = completed.into_iter().next()
        {
            assert!(done.payload.failure.is_none(), "{:?}", done.payload.failure);
            resumed = Some(done.payload.generated_tokens);
            break;
        }
    }
    assert!(preempted_once, "turn must have been preempted mid-decode");
    assert_eq!(
        resumed.expect("preempted turn must complete"),
        baseline,
        "post-preemption decode must match uninterrupted turn when presence/frequency penalties are active"
    );
}
