//! End-to-end tests for Qwen3.5 scheduled DFlash2 turn-end state publication
//! (Design B: rolling decode `StateClass::Checkpoint` promoted to
//! `StateClass::Ordinary` at `finalize_paged_turn`).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use super::*;
use crate::dflash2_decode::tests::{
    content_tokenizer, metal_is_default_device, tiny_dflash_inner_with_config,
};
use crate::dflash2_state::disk::tests::{TestTier, attach_tier, persistent_test_tier, window};
use crate::model::dflash2_park_tests::{install_pool, passing_probe};
use mlx_core::array::DType;
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::governor::governor::Governor;
use mlx_core::engine::governor::governor::harness::{FakeIo, G, host, model, stats};
use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, HybridSchedulerState};
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::engine::types::{ChatConfig, ChatResult};
use mlx_core::model_thread::LoopControl;
use mlx_core::models::qwen3_5::dflash2_state::disk::{adopt_all, close_cache};
use mlx_core::models::qwen3_5::dflash2_state::plan::STATE_WINDOW_OVERRIDE;
use mlx_core::models::qwen3_5::dflash2_state::store::{EntryId, Lineage};
use mlx_core::models::qwen3_5::paged_forward::PREFILL_CHUNK_ROWS_OVERRIDE;

const VOCAB: u32 = 16;

struct SmallPlanGuard;

impl SmallPlanGuard {
    fn new() -> Self {
        STATE_WINDOW_OVERRIDE.with(|w| w.set(Some(32)));
        PREFILL_CHUNK_ROWS_OVERRIDE.with(|r| r.set(Some(16)));
        Self
    }
}

impl Drop for SmallPlanGuard {
    fn drop(&mut self) {
        STATE_WINDOW_OVERRIDE.with(|w| w.set(None));
        PREFILL_CHUNK_ROWS_OVERRIDE.with(|r| r.set(None));
        AWAIT_READERS.with(|a| a.set(false));
        mlx_core::models::qwen3_5::dflash2_turn::STATE_CLAIM_SCRIPT
            .with(|s| s.borrow_mut().clear());
        mlx_core::models::qwen3_5::scheduled_dflash2::FAIL_OPTIONAL_TAP_SLICE
            .with(|f| f.set(false));
    }
}

fn skip(name: &str) -> bool {
    !metal_is_default_device() || mlx_core::test_support::paged_prefill_unsupported(name)
}

fn make_body(len: usize, seed_mul: u32, seed_add: u32) -> Vec<u32> {
    (0..len)
        .map(|i| (((i as u32).wrapping_mul(seed_mul).wrapping_add(seed_add)) % 13) + 1)
        .collect()
}

fn lift_last_token(inner: &mut Qwen35Inner, lift_value: f32) -> Result<()> {
    let mut lift = vec![0.0f32; VOCAB as usize];
    lift[VOCAB as usize - 1] = lift_value;
    let bias = MxArray::from_float32(&lift, &[i64::from(VOCAB)])?.astype(DType::BFloat16)?;
    match inner.lm_head.as_mut() {
        Some(LinearProj::Standard(head)) => head.set_bias(Some(&bias)),
        _ => Err(Error::from_reason("fixture head is not standard linear")),
    }
}

fn scheduled_dflash2_inner(
    seed: u64,
    max_pos: i32,
    pool_blocks: u32,
    lift: f32,
    tier: Option<&TestTier>,
) -> Result<Qwen35Inner> {
    let mut inner = tiny_dflash_inner_with_config(seed, |cfg| {
        cfg.linear_key_head_dim = 128;
        cfg.linear_value_head_dim = 128;
        cfg.max_position_embeddings = max_pos;
    });
    inner.dflash2.as_mut().expect("draft").config.sliding_window = 32;
    lift_last_token(&mut inner, lift)?;
    install_pool(&mut inner, pool_blocks, pool_blocks, passing_probe())?;
    assert_eq!(inner.paged_adapter.as_ref().expect("pool").block_size(), 16);
    if let Some(tier) = tier {
        let win = window(&inner);
        attach_tier(
            &mut inner.dflash2_states,
            &inner.config,
            inner.paged_adapter.as_ref().expect("pool"),
            tier,
            win.nbytes(),
            win.slots(),
        );
        inner.paged_adapter.as_mut().expect("pool").set_cold_tier(
            mlx_core::models::qwen3_5::dflash2_state::disk::state_context(&tier.tier),
        );
    }
    inner.tokenizer = Some(content_tokenizer());
    inner.grant_scheduled_lanes(2);
    let io = FakeIo::new(
        stats(0),
        host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
    );
    let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
    inner.memory_registration = Some(
        governor
            .register_model(model(16 * G, 0))
            .map_err(Error::from_reason)?,
    );
    Ok(inner)
}

fn scheduler_on(inner: Qwen35Inner) -> Result<HybridSchedulerState<Qwen35Inner>> {
    let mut state = HybridSchedulerState::new(inner)?;
    state.enable_continuous_batching();
    Ok(state)
}

fn start_cmd_with(
    owner: &str,
    body: &[u32],
    max_new_tokens: i32,
    reuse_cache: bool,
    speculate: bool,
) -> Result<(
    ChatCmd,
    tokio::sync::oneshot::Receiver<Result<ChatResult>>,
    Arc<AtomicBool>,
)> {
    let content = body
        .iter()
        .map(|id| format!("t{id}"))
        .collect::<Vec<_>>()
        .join(" ");
    let message: mlx_core::tokenizer::ChatMessage =
        serde_json::from_value(serde_json::json!({"role": "user", "content": content}))
            .map_err(|error| Error::from_reason(error.to_string()))?;
    let (reply, result) = tokio::sync::oneshot::channel();
    let cancelled = Arc::new(AtomicBool::new(false));
    let command = ChatCmd::SessionStart {
        messages: vec![message],
        config: ChatConfig {
            max_new_tokens: Some(max_new_tokens),
            temperature: Some(0.0),
            enable_mtp: Some(speculate),
            report_performance: Some(true),
            reuse_cache: Some(reuse_cache),
            max_consecutive_tokens: Some(0),
            max_ngram_repeats: Some(0),
            reasoning_effort: Some("none".to_string()),
            cache_owner_id: Some(owner.to_string()),
            ..Default::default()
        },
        reply,
        cancelled: Arc::clone(&cancelled),
    };
    Ok((command, result, cancelled))
}

fn drive_commands(
    state: &mut HybridSchedulerState<Qwen35Inner>,
    commands: Vec<(
        ChatCmd,
        tokio::sync::oneshot::Receiver<Result<ChatResult>>,
        Arc<AtomicBool>,
    )>,
    mut on_pass: impl FnMut(&mut HybridSchedulerState<Qwen35Inner>, &[Arc<AtomicBool>]),
) -> Result<(Vec<Result<ChatResult>>, bool)> {
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut replies = Vec::with_capacity(commands.len());
    let mut cancels = Vec::with_capacity(commands.len());
    for (cmd, reply, cancel) in commands {
        sender
            .send(ModelCommand::from_chat(cmd))
            .map_err(|_| Error::from_reason("command channel closed"))?;
        replies.push(reply);
        cancels.push(cancel);
    }
    drop(sender);
    let mut done: Vec<Option<Result<ChatResult>>> = (0..replies.len()).map(|_| None).collect();
    let mut saw_lane = false;
    for _ in 0..4096 {
        if !matches!(state.drive(&mut receiver), LoopControl::Continue) {
            return Err(Error::from_reason("scheduler stopped unexpectedly"));
        }
        saw_lane |= !state.inner.dflash2_states.seq_lanes.is_empty();
        on_pass(state, &cancels);
        for (reply, slot) in replies.iter_mut().zip(done.iter_mut()) {
            if slot.is_none()
                && let Ok(res) = reply.try_recv()
            {
                *slot = Some(res);
            }
        }
        if done.iter().all(Option::is_some) {
            return Ok((
                done.into_iter().map(|slot| slot.expect("done")).collect(),
                saw_lane,
            ));
        }
    }
    Err(Error::from_reason("scheduled turns did not finish"))
}

fn drafted_cycles(result: &ChatResult) -> u64 {
    result
        .performance
        .as_ref()
        .and_then(|m| m.mtp_cycles)
        .map_or(0, u64::from)
}

fn accepted_drafts(result: &ChatResult) -> u64 {
    result.performance.as_ref().map_or(0, |metrics| {
        (metrics.mtp_mean_accepted_tokens.unwrap_or(0.0)
            * f64::from(metrics.mtp_cycles.unwrap_or(0)))
        .round() as u64
    })
}

fn entry_id_for(inner: &Qwen35Inner, prefix: &[u32]) -> Option<EntryId> {
    inner
        .dflash2_states
        .store
        .locate(Lineage::text(prefix, 0))
        .1
}

fn assert_clean_turn_end(inner: &Qwen35Inner, label: &str) {
    let states = &inner.dflash2_states;
    assert!(states.seq_lanes.is_empty(), "{label}: seq_lanes leaked");
    assert!(states.seq_windows.is_empty(), "{label}: seq_windows leaked");
    assert!(states.turns.is_empty(), "{label}: turns leaked");
    assert!(
        states.pending_turn_end_checkpoints.is_empty(),
        "{label}: pending_turn_end_checkpoints leaked"
    );
    assert!(
        states.pending_dedup_checkpoints.is_empty(),
        "{label}: pending_dedup_checkpoints leaked"
    );
    assert!(
        states.seq_decode_anchors.is_empty(),
        "{label}: seq_decode_anchors leaked"
    );
    assert!(
        states.seq_committed_chains.is_empty(),
        "{label}: seq_committed_chains leaked"
    );
    assert!(states.lane_batch.is_none(), "{label}: lane_batch leaked");
    assert!(states.peer_cells.is_empty(), "{label}: peer_cells leaked");
}

fn cold_greedy_text(seed: u64, lift: f32, body: &[u32], max_new_tokens: i32) -> Result<String> {
    let inner = scheduled_dflash2_inner(seed, 1024, 128, lift, None)?;
    let mut state = scheduler_on(inner)?;
    // Brand-new model & empty cache, so `SessionStart` runs 100% cold.
    let cmd = start_cmd_with("cold-ref", body, max_new_tokens, true, true)?;
    let (mut results, _) = drive_commands(&mut state, vec![cmd], |_, _| {})?;
    let res = results.remove(0)?;
    assert_eq!(res.cached_tokens, 0, "cold reference must not reuse cache");
    Ok(res.text)
}

/// Exact `/v1/messages` regression: Turn 1 on scheduled DFlash2 generates more
/// than 2 blocks of assistant reply; Turn 2 arrives with a **fresh**
/// `cacheOwnerId` extending `prompt1 + reply1_committed` and MUST resume at
/// `floor((prompt1 + reply1_committed) / block_size) * block_size` with
/// bit-exact greedy parity and active DFlash2 drafting (`drafted > 0 && accepted > 0`).
#[test]
fn scheduled_dflash2_fresh_owner_resumes_past_prompt_and_reply_with_greedy_parity() -> Result<()> {
    if skip("scheduled_dflash2_fresh_owner_resumes_past_prompt_and_reply_with_greedy_parity") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D01_0001;
    let lift = 1.4;

    let mut state = scheduler_on(scheduled_dflash2_inner(seed, 1024, 128, lift, None)?)?;
    // 42 body tokens + [2, 3] generation prompt = 44 prompt tokens (`prompt_replay = 32`).
    let body1 = make_body(42, 5, 3);
    let cmd1 = start_cmd_with("owner-1", &body1, 40, true, true)?;
    let (mut results1, saw_lane1) = drive_commands(&mut state, vec![cmd1], |_, _| {})?;
    let turn1 = results1.remove(0)?;
    assert!(saw_lane1, "Turn 1 must run on a scheduled DFlash2 lane");
    assert!(
        drafted_cycles(&turn1) > 0 && accepted_drafts(&turn1) > 0,
        "Turn 1 must actively draft and accept tokens"
    );
    assert_clean_turn_end(&state.inner, "after Turn 1");

    let seq1 = state.owner_sequences["owner-1"];
    let history1 = state
        .inner
        .paged_adapter
        .as_ref()
        .expect("pool")
        .request_tokens_for(seq1)
        .expect("Turn 1 request stays live")
        .to_vec();
    let block_size = state
        .inner
        .paged_adapter
        .as_ref()
        .expect("pool")
        .block_size() as usize;
    let expected_depth = (history1.len() / block_size) * block_size;
    assert!(
        expected_depth >= 80,
        "Turn 1 committed {} tokens -> expected turn-end block >= 80, got {expected_depth}",
        history1.len()
    );

    let end_id = entry_id_for(&state.inner, &history1[..expected_depth])
        .expect("Turn 1 must publish promoted turn-end state at last full block");
    let end_entry = state.inner.dflash2_states.store.get(end_id).unwrap();
    assert!(
        !end_entry.checkpoint(),
        "promoted turn-end state must be Ordinary"
    );
    assert!(
        !state.inner.dflash2_states.is_prompt_head(end_id),
        "turn-end state must have is_prompt_head == false"
    );

    // Turn 2 with a FRESH `cacheOwnerId` extending Turn 1's full committed history + follow-up.
    let mut body2 = history1.clone();
    body2.extend(make_body(10, 7, 1));
    let cmd2 = start_cmd_with("owner-2-fresh", &body2, 20, true, true)?;
    let (mut results2, saw_lane2) = drive_commands(&mut state, vec![cmd2], |_, _| {})?;
    let turn2 = results2.remove(0)?;
    assert!(saw_lane2, "Turn 2 must run on a scheduled DFlash2 lane");
    assert_eq!(
        turn2.cached_tokens as usize, expected_depth,
        "fresh owner Turn 2 must resume at floor((prompt1 + reply1) / bs) * bs"
    );
    assert!(
        drafted_cycles(&turn2) > 0 && accepted_drafts(&turn2) > 0,
        "Turn 2 must actively draft and accept tokens after turn-end resume"
    );
    assert_clean_turn_end(&state.inner, "after Turn 2");

    let cold = cold_greedy_text(seed, lift, &body2, 20)?;
    assert_eq!(
        turn2.text, cold,
        "fresh owner Turn 2 resuming from turn-end state must match cold prefill bit-exactly"
    );
    Ok(())
}

/// Persistent SSD round-trip: a lineage has an explicit `BP1 = 64` prompt
/// head (`is_prompt_head == true`), then Turn 1 on scheduled DFlash2 extends
/// it and publishes a promoted turn-end state (`is_prompt_head == false`).
/// After `close_cache` + reopen + `adopt_all`, BOTH `BP1` and the turn-end
/// state survive on SSD: a fresh continuing owner resumes full `prompt + reply`
/// from SSD (`GDN + DraftContextWindow`) with bit-exact greedy parity, and a
/// fresh divergent owner still resumes at `BP1 = 64`.
#[test]
fn scheduled_dflash2_turn_end_persists_to_ssd_and_resumes_after_cold_restart() -> Result<()> {
    if skip("scheduled_dflash2_turn_end_persists_to_ssd_and_resumes_after_cold_restart") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    const TAG: &str = "qwen35-sched-turn-end-ssd-roundtrip";
    let seed = 0x5D02_0002;
    let lift = 1.4;
    let tier = persistent_test_tier(TAG, 1 << 30);

    let bp1_prefix = make_body(64, 5, 3);
    let mut body1 = bp1_prefix.clone();
    body1.extend(make_body(22, 7, 1)); // rendered = 88 tokens (`prompt_replay = 80`)
    let history1: Vec<u32>;
    let expected_depth: usize;
    {
        let mut inner = scheduled_dflash2_inner(seed, 1024, 128, lift, Some(&tier))?;
        // Seed explicit structural prompt head BP1 = 64 on the same lineage so
        // we verify turn-end publication (`is_prompt_head == false`) never
        // suppresses or strips protection from `BP1` (`is_prompt_head == true`).
        {
            let mut seed_prompt = bp1_prefix.clone();
            seed_prompt.extend(make_body(16, 11, 4));
            seed_prompt.extend([2, 3]);
            let tokenizer = content_tokenizer();
            let cfg = ChatConfig {
                temperature: Some(0.0),
                max_new_tokens: Some(2),
                reasoning_effort: Some("none".to_string()),
                ..ChatConfig::default()
            };
            let params = mlx_core::engine::backend::ChatBackend::resolve_params(&inner, &cfg);
            let thinking = mlx_core::engine::backend::ChatBackend::thinking_setup(&inner, &cfg);
            mlx_core::engine::backend::ChatBackend::set_pending_prefix_breakpoints(
                &mut inner,
                seed_prompt.len() as u32,
                &[64],
            );
            let mut args = mlx_core::engine::backend::WholeTurnArgs {
                tokens: &seed_prompt,
                tokenizer: &tokenizer,
                eos_id: u32::MAX,
                config: &cfg,
                params: &params,
                thinking,
                plan: mlx_core::engine::plan::TurnPlan {
                    is_delta: false,
                    input_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                    context_media: mlx_core::engine::plan::MediaCapabilities::NONE,
                    use_paged_attention: true,
                    decoder: mlx_core::engine::plan::DecoderPlan::Speculative(
                        mlx_core::engine::plan::SpeculativeKind::DraftModel,
                    ),
                },
                sink: None,
                cancelled: None,
                media: mlx_core::engine::plan::MediaInputs {
                    images: &[],
                    audio: &[],
                },
            };
            let _ = mlx_core::engine::backend::ChatBackend::run_paged_turn(&mut inner, &mut args)?;
        }
        let bp1_id = entry_id_for(&inner, &bp1_prefix).expect("BP1=64 head must be published");
        assert!(
            inner.dflash2_states.is_prompt_head(bp1_id),
            "BP1=64 must be marked as a prompt head"
        );

        let mut state = scheduler_on(inner)?;
        let cmd1 = start_cmd_with("ssd-owner-1", &body1, 40, true, true)?;
        let (mut results1, saw_lane1) = drive_commands(&mut state, vec![cmd1], |_, _| {})?;
        let turn1 = results1.remove(0)?;
        assert!(saw_lane1);
        assert_eq!(turn1.cached_tokens, 64, "Turn 1 resumes from BP1=64");
        assert!(drafted_cycles(&turn1) > 0);
        assert_clean_turn_end(&state.inner, "SSD Turn 1");

        let seq1 = state.owner_sequences["ssd-owner-1"];
        history1 = state
            .inner
            .paged_adapter
            .as_ref()
            .expect("pool")
            .request_tokens_for(seq1)
            .expect("Turn 1 live")
            .to_vec();
        expected_depth = (history1.len() / 16) * 16;
        assert!(expected_depth >= 112);

        let end_id = entry_id_for(&state.inner, &history1[..expected_depth])
            .expect("promoted turn-end state must exist before close_cache");
        assert!(
            !state
                .inner
                .dflash2_states
                .store
                .get(end_id)
                .unwrap()
                .checkpoint(),
            "turn-end state must be Ordinary before close_cache"
        );
        assert!(
            !state.inner.dflash2_states.is_prompt_head(end_id),
            "turn-end state must NOT be marked as a prompt head"
        );
        assert!(
            state.inner.dflash2_states.is_prompt_head(bp1_id),
            "existing BP1=64 prompt head must remain protected"
        );

        assert!(
            close_cache(&mut state.inner, Instant::now() + Duration::from_secs(30)),
            "close_cache must flush both BP1 and promoted turn-end state to SSD"
        );
    }

    // Reopen on a brand-new model & pool against the SAME persistent SSD tier.
    let tier = tier.reopen(TAG, 1 << 30);
    let mut inner2 = scheduled_dflash2_inner(seed, 1024, 128, lift, Some(&tier))?;
    let adopted = adopt_all(&mut inner2);
    assert!(
        adopted >= 2,
        "cold restart must adopt both BP1 and turn-end states from SSD (got {adopted})"
    );
    let adopted_bp1 =
        entry_id_for(&inner2, &bp1_prefix).expect("BP1=64 must survive SSD persistence");
    let adopted_end = entry_id_for(&inner2, &history1[..expected_depth])
        .expect("turn-end state must be adopted from SSD after cold restart");
    for (label, id) in [("BP1", adopted_bp1), ("turn-end", adopted_end)] {
        let entry = inner2.dflash2_states.store.get(id).unwrap();
        assert!(
            entry.ram().is_none(),
            "{label}: adopted state starts disk-only"
        );
        assert!(
            entry.disk().is_some(),
            "{label}: adopted state has SSD copy"
        );
        assert!(!entry.checkpoint(), "{label}: adopted state is Ordinary");
    }

    AWAIT_READERS.with(|a| a.set(true));
    let mut state2 = scheduler_on(inner2)?;
    let mut body2 = history1.clone();
    body2.extend(make_body(10, 11, 2));
    let cmd2 = start_cmd_with("ssd-owner-2-fresh", &body2, 20, true, true)?;
    let (mut results2, saw_lane2) = drive_commands(&mut state2, vec![cmd2], |_, _| {})?;
    let turn2 = results2.remove(0)?;
    assert!(
        saw_lane2,
        "SSD-resumed Turn 2 must run on scheduled DFlash2 lane"
    );
    assert_eq!(
        turn2.cached_tokens as usize, expected_depth,
        "cold restart fresh owner must resume full prompt+reply from SSD"
    );
    assert!(
        drafted_cycles(&turn2) > 0 && accepted_drafts(&turn2) > 0,
        "SSD-resumed Turn 2 must actively draft and accept tokens"
    );
    assert_clean_turn_end(&state2.inner, "after SSD Turn 2");

    let cold = cold_greedy_text(seed, lift, &body2, 20)?;
    assert_eq!(
        turn2.text, cold,
        "SSD-resumed Turn 2 must match cold prefill bit-exactly"
    );

    // Divergent fresh owner sharing only BP1 = 64 still resumes at 64 from SSD!
    let mut divergent = bp1_prefix.clone();
    divergent.extend(make_body(24, 13, 9));
    assert_ne!(&divergent[64..80], &history1[64..80]);
    let cmd3 = start_cmd_with("ssd-owner-3-diverge", &divergent, 8, true, true)?;
    let (mut results3, _) = drive_commands(&mut state2, vec![cmd3], |_, _| {})?;
    let turn3 = results3.remove(0)?;
    assert_eq!(
        turn3.cached_tokens, 64,
        "BP1=64 prompt head must remain protected on SSD for divergent sessions"
    );
    Ok(())
}

/// Two concurrent scheduled DFlash2 lanes execute concurrent verify waves,
/// both publish their own turn-end `Ordinary` states, and two fresh owners
/// extending each resume at their respective `prompt + reply` full-block
/// boundary with bit-exact greedy parity.
#[test]
fn scheduled_dflash2_two_concurrent_lanes_publish_and_resume_independently() -> Result<()> {
    if skip("scheduled_dflash2_two_concurrent_lanes_publish_and_resume_independently") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D03_0003;
    let lift = 1.4;

    let mut state = scheduler_on(scheduled_dflash2_inner(seed, 1024, 160, lift, None)?)?;
    let body_a = make_body(42, 5, 1);
    let body_b = make_body(46, 7, 4);
    let cmd_a = start_cmd_with("lane-a", &body_a, 36, true, true)?;
    let cmd_b = start_cmd_with("lane-b", &body_b, 36, true, true)?;
    let mut max_live_lanes = 0usize;
    let (mut results, saw_lane) = drive_commands(&mut state, vec![cmd_a, cmd_b], |st, _| {
        max_live_lanes = max_live_lanes.max(st.inner.dflash2_states.seq_lanes.len());
    })?;
    let res_a = results.remove(0)?;
    let res_b = results.remove(0)?;
    assert!(saw_lane);
    assert_eq!(
        max_live_lanes, 2,
        "both scheduled DFlash2 lanes must decode concurrently"
    );
    assert!(drafted_cycles(&res_a) > 0 && drafted_cycles(&res_b) > 0);
    assert_clean_turn_end(&state.inner, "after 2-lane concurrent decode");

    let seq_a = state.owner_sequences["lane-a"];
    let seq_b = state.owner_sequences["lane-b"];
    let hist_a = state
        .inner
        .paged_adapter
        .as_ref()
        .expect("pool")
        .request_tokens_for(seq_a)
        .expect("a live")
        .to_vec();
    let hist_b = state
        .inner
        .paged_adapter
        .as_ref()
        .expect("pool")
        .request_tokens_for(seq_b)
        .expect("b live")
        .to_vec();
    let depth_a = (hist_a.len() / 16) * 16;
    let depth_b = (hist_b.len() / 16) * 16;
    assert!(depth_a > body_a.len() + 2);
    assert!(depth_b > body_b.len() + 2);

    let mut next_a = hist_a.clone();
    next_a.extend(make_body(10, 3, 2));
    let mut next_b = hist_b.clone();
    next_b.extend(make_body(10, 9, 5));

    let cmd_a2 = start_cmd_with("lane-a-fresh", &next_a, 16, true, true)?;
    let cmd_b2 = start_cmd_with("lane-b-fresh", &next_b, 16, true, true)?;
    let (mut results2, _) = drive_commands(&mut state, vec![cmd_a2, cmd_b2], |_, _| {})?;
    let res_a2 = results2.remove(0)?;
    let res_b2 = results2.remove(0)?;
    assert_eq!(res_a2.cached_tokens as usize, depth_a);
    assert_eq!(res_b2.cached_tokens as usize, depth_b);
    assert_clean_turn_end(&state.inner, "after 2-lane fresh resume");

    let cold_a = cold_greedy_text(seed, lift, &next_a, 16)?;
    let cold_b = cold_greedy_text(seed, lift, &next_b, 16)?;
    assert_eq!(res_a2.text, cold_a, "lane-a fresh resume parity");
    assert_eq!(res_b2.text, cold_b, "lane-b fresh resume parity");
    Ok(())
}

/// When `reuse_cache = false`, zero states are published across exact-block
/// prefill and scheduled DFlash2 decode crossing multiple block boundaries,
/// and zero pending checkpoints leak.
#[test]
fn scheduled_dflash2_reuse_false_publishes_no_turn_end_state() -> Result<()> {
    if skip("scheduled_dflash2_reuse_false_publishes_no_turn_end_state") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D04_0004;

    let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, None)?;
    let mut prompt = make_body(46, 5, 3);
    prompt.extend([2, 3]);
    assert_eq!(prompt.len(), 48, "exact block-multiple prompt");

    let seq: SeqId = 1;
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));
    HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, seq)?;
    HybridSchedulerBackend::activate_paged_seq(&mut inner, seq)?;
    let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
        &mut inner,
        &prompt,
        false,
        16,
        &[],
        0,
    )?;
    assert_eq!(prefix.effective_cached_prefix_len(), 0);
    assert!(HybridSchedulerBackend::begin_scheduled_speculation(
        &mut inner, seq, 0
    )?);
    let logits = HybridSchedulerBackend::run_scheduled_prefill_slice(
        &mut inner,
        seq,
        &prompt,
        &prefix,
        0,
        prompt.len(),
        Stream::generation(),
        true,
    )?
    .expect("final slice returns logits");
    assert_eq!(
        inner.dflash2_states.store.bytes().entries,
        0,
        "reuse_cache=false exact-block prefill must publish zero states"
    );

    // Run 3 real scheduled DFlash2 verify+commit cycles crossing block 64 (`48 -> 64+`).
    let mut anchor = logits.argmax(-1, Some(false))?.to_uint32()?[0];
    let params = mlx_core::engine::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    });
    let mut rng = rand::rng();
    let mut pos = prompt.len() as u32;
    for _ in 0..3 {
        assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
            &mut inner, seq, 8
        )?);
        let prop = HybridSchedulerBackend::propose_scheduled(
            &mut inner, seq, anchor, 7, &params, &mut rng, false,
        )?;
        let mut row_tokens = Vec::with_capacity(8);
        row_tokens.push(anchor);
        if let Some(dev) = &prop.device_draft_ids {
            let ids = dev.astype(DType::Int32)?.to_int32()?;
            row_tokens.extend(ids.iter().map(|&id| id as u32));
        } else {
            row_tokens.extend(prop.draft_ids.iter().map(|&id| id as u32));
        }
        let verify_row = mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
            seq_id: seq,
            first_position: pos,
            tokens: row_tokens,
            speculative: true,
        };
        let verify_logits =
            HybridSchedulerBackend::run_scheduled_verify(&mut inner, &[verify_row])?;
        let keep = 6usize;
        let next_row = verify_logits.slice_axis(0, (keep - 1) as i64, keep as i64)?;
        anchor = next_row.argmax(-1, Some(false))?.to_uint32()?[0];
        let commits = HybridSchedulerBackend::commit_scheduled_verify(
            &mut inner,
            &[mlx_core::engine::hybrid_scheduler::ScheduledVerifyCommit { seq_id: seq, keep }],
        )?;
        commits.into_iter().next().unwrap()?;
        pos += keep as u32;
    }
    assert!(pos >= 64, "decode must cross block 64 (pos={pos})");

    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, seq);
    HybridSchedulerBackend::activate_paged_seq(&mut inner, seq)?;
    mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, false, 0);
    assert_eq!(
        inner.dflash2_states.store.bytes().entries,
        0,
        "reuse_cache=false must publish zero states across prefill and decode"
    );
    assert_eq!(inner.dflash2_states.counters.checkpoint_publications, 0);
    assert_clean_turn_end(&inner, "reuse_cache=false");
    Ok(())
}

/// Exact-block prompt (`prompt_len % block_size == 0`) + short reply
/// (`< block_size` tokens, never crossing another block boundary during decode):
/// publishes turn-end `Ordinary` state at `prompt_len` so a fresh owner resumes
/// at `prompt_len` instead of `prompt_replay = prompt_len - block_size`.
#[test]
fn scheduled_dflash2_exact_block_prompt_short_reply_publishes_at_prompt_len() -> Result<()> {
    if skip("scheduled_dflash2_exact_block_prompt_short_reply_publishes_at_prompt_len") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D05_0005;
    let lift = 1.4;

    let mut state = scheduler_on(scheduled_dflash2_inner(seed, 1024, 128, lift, None)?)?;
    // 46 body tokens + [2, 3] = 48 tokens (exact multiple of block_size=16; prompt_replay = 32).
    let body1 = make_body(46, 5, 3);
    // Short reply: 4 tokens -> committed = 48 + 3 = 51 (< 64, never crosses block 64 in decode!).
    let cmd1 = start_cmd_with("exact-owner-1", &body1, 4, true, true)?;
    let (mut results1, saw_lane1) = drive_commands(&mut state, vec![cmd1], |_, _| {})?;
    let _turn1 = results1.remove(0)?;
    assert!(saw_lane1);
    assert_clean_turn_end(&state.inner, "exact-block Turn 1");

    let seq1 = state.owner_sequences["exact-owner-1"];
    let history1 = state
        .inner
        .paged_adapter
        .as_ref()
        .expect("pool")
        .request_tokens_for(seq1)
        .expect("exact Turn 1 live")
        .to_vec();
    assert_eq!(history1.len(), 51, "48 prompt + 3 committed reply tokens");
    let exact_id = entry_id_for(&state.inner, &history1[..48])
        .expect("exact-block prompt must publish Ordinary state at prompt_len=48");
    assert!(
        !state
            .inner
            .dflash2_states
            .store
            .get(exact_id)
            .unwrap()
            .checkpoint(),
        "exact-block prompt state must be promoted to Ordinary at finalize"
    );

    // Fresh owner extending Turn 1 resumes at 48 (not prompt_replay=32!).
    let mut body2 = history1.clone();
    body2.extend(make_body(10, 7, 2));
    let cmd2 = start_cmd_with("exact-owner-2-fresh", &body2, 16, true, true)?;
    let (mut results2, _) = drive_commands(&mut state, vec![cmd2], |_, _| {})?;
    let turn2 = results2.remove(0)?;
    assert_eq!(
        turn2.cached_tokens, 48,
        "fresh owner must resume at exact prompt_len=48 instead of prompt_replay=32"
    );
    let cold = cold_greedy_text(seed, lift, &body2, 16)?;
    assert_eq!(turn2.text, cold, "exact-block prompt resume greedy parity");
    Ok(())
}

/// Reconcile truncation below checkpoint depth refuses to promote the stale
/// checkpoint and retires it; `abort_paged_turn` and `release_scheduled_cache`
/// (`vacated_stop`) clear `pending_turn_end_checkpoints` and retire disposable
/// checkpoints with zero leaks.
#[test]
fn scheduled_dflash2_reconcile_truncation_abort_and_release_retire_pending_checkpoints()
-> Result<()> {
    if skip("scheduled_dflash2_reconcile_truncation_abort_and_release_retire_pending_checkpoints") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D06_0006;

    // Helper: run a scheduled exact-block prompt prefill on `seq` so a genuine
    // rolling decode `StateClass::Checkpoint` is published at `48`, then invoke
    // `scheduled_turn_closed(seq)` so it is handed off into
    // `pending_turn_end_checkpoints[seq]`.
    let prepare_pending = |inner: &mut Qwen35Inner, seq: SeqId| -> Result<(EntryId, Vec<u32>)> {
        let mut prompt = make_body(46, 5, 3);
        prompt.extend([2, 3]);
        assert_eq!(prompt.len(), 48);
        inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));
        HybridSchedulerBackend::activate_scheduled_recurrent(inner, seq)?;
        HybridSchedulerBackend::activate_paged_seq(inner, seq)?;
        let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            inner,
            &prompt,
            true,
            16,
            &[],
            0,
        )?;
        let cached = prefix.effective_cached_prefix_len();
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            inner,
            seq,
            cached as u32
        )?);
        let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
            inner,
            seq,
            &prompt,
            &prefix,
            cached,
            prompt.len(),
            Stream::generation(),
            true,
        )?;
        let cp_id = entry_id_for(inner, &prompt[..48])
            .expect("exact-block prefill must publish rolling Checkpoint at 48");
        assert!(
            inner.dflash2_states.store.get(cp_id).unwrap().checkpoint(),
            "checkpoint must start disposable before finalize"
        );
        HybridSchedulerBackend::scheduled_turn_closed(inner, seq);
        assert_eq!(
            inner
                .dflash2_states
                .pending_turn_end_checkpoints
                .get(&seq)
                .map(|&(id, _)| id),
            Some(cp_id),
            "scheduled_turn_closed must hand off rolling checkpoint to pending_turn_end_checkpoints"
        );
        Ok((cp_id, prompt))
    };

    // (a) Reconcile truncation below checkpoint depth: finalize refuses to
    //     promote and retires the stale disposable checkpoint.
    {
        let mut inner = scheduled_dflash2_inner(seed, 1024, 64, 1.4, None)?;
        let (cp_id, _) = prepare_pending(&mut inner, 1)?;
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 1)?;
        // Roll adapter tokens back from 48 -> 44 (last_full_block = 32 < cp depth 48).
        inner
            .paged_adapter
            .as_mut()
            .unwrap()
            .rollback_last_tokens(4)
            .map_err(Error::from_reason)?;
        let retirements_before = inner.dflash2_states.counters.checkpoint_retirements;
        mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
        assert_clean_turn_end(&inner, "reconcile truncation");
        assert!(
            inner.dflash2_states.store.get(cp_id).is_none(),
            "stale checkpoint past truncated request_tokens must be retired, not promoted"
        );
        assert!(
            inner.dflash2_states.counters.checkpoint_retirements > retirements_before,
            "stale checkpoint retirement must be counted"
        );
    }

    // (b) `abort_paged_turn` cleans up `pending_turn_end_checkpoints` and
    //     retires the disposable checkpoint.
    {
        let mut inner = scheduled_dflash2_inner(seed, 1024, 64, 1.4, None)?;
        let (cp_id, _) = prepare_pending(&mut inner, 2)?;
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
        mlx_core::engine::backend::PagedBackend::abort_paged_turn(&mut inner);
        assert_clean_turn_end(&inner, "abort_paged_turn");
        assert!(
            inner.dflash2_states.store.get(cp_id).is_none(),
            "abort_paged_turn must retire pending disposable checkpoint"
        );
    }

    // (c) `release_scheduled_cache` (`vacated_stop` path) cleans up
    //     `pending_turn_end_checkpoints` and retires the disposable checkpoint.
    {
        let mut inner = scheduled_dflash2_inner(seed, 1024, 64, 1.4, None)?;
        let (cp_id, _) = prepare_pending(&mut inner, 3)?;
        HybridSchedulerBackend::release_scheduled_cache(&mut inner, 3)?;
        assert_clean_turn_end(&inner, "release_scheduled_cache");
        assert!(
            inner.dflash2_states.store.get(cp_id).is_none(),
            "release_scheduled_cache must retire pending disposable checkpoint"
        );
    }

    Ok(())
}

/// Long-reply preemption (`>= prompt_replay + 2048`): verifies that a REAL
/// rolling decode `StateClass::Checkpoint` produced during scheduled DFlash2
/// decode is automatically promoted to `StateClass::Ordinary` by
/// `preempt_scheduled_cache_with_prompt`.
#[test]
fn scheduled_dflash2_long_reply_preemption_promotes_rolling_decode_checkpoint() -> Result<()> {
    if skip("scheduled_dflash2_long_reply_preemption_promotes_rolling_decode_checkpoint") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D08_0008;
    // Strong bias lift so DFlash2 accepts full 8-token verify blocks (~260 cycles for 2080 tokens).
    let mut state = scheduler_on(scheduled_dflash2_inner(seed, 4096, 256, 4.0, None)?)?;
    // 22 body tokens + [2, 3] = 24 tokens (`prompt_replay = 16`, threshold = 16 + 2048 = 2064).
    let body = make_body(22, 5, 3);
    let cmd = start_cmd_with("long-preempt", &body, 2100, true, true)?;
    let mut preempted_cp: Option<(EntryId, usize)> = None;
    let (mut results, saw_lane) = drive_commands(&mut state, vec![cmd], |st, cancels| {
        if preempted_cp.is_some() {
            return;
        }
        let Some(&seq) = st.owner_sequences.get("long-preempt") else {
            return;
        };
        let cp = st.inner.dflash2_states.turns.get(&seq).and_then(|turn| {
            let (id, _) = turn.latest_checkpoint?;
            let entry = st.inner.dflash2_states.store.get(id)?;
            (entry.checkpoint() && entry.depth() >= turn.plan.prompt_replay as usize + 2048)
                .then_some((id, entry.depth()))
        });
        if let Some((cp_id, cp_depth)) = cp {
            assert!(
                st.preempt_running(seq),
                "long-reply lane must preempt cleanly"
            );
            let entry = st
                .inner
                .dflash2_states
                .store
                .get(cp_id)
                .expect("promoted checkpoint must stay in store after preemption");
            assert!(
                !entry.checkpoint(),
                "rolling decode checkpoint at depth {cp_depth} (>= prompt_replay + 2048) must be promoted to Ordinary on preemption"
            );
            assert!(
                st.inner
                    .dflash2_states
                    .pending_turn_end_checkpoints
                    .is_empty(),
                "preemption must not leak pending_turn_end_checkpoints"
            );
            preempted_cp = Some((cp_id, cp_depth));
            // Cancel the preempted turn so the test finishes immediately without replaying 2064 tokens.
            cancels[0].store(true, std::sync::atomic::Ordering::Relaxed);
            st.resume_preempted();
        }
    })?;
    assert!(saw_lane);
    let (cp_id, cp_depth) = preempted_cp.expect("turn must cross prompt_replay + 2048 and preempt");
    assert!(cp_depth >= 2064);
    assert!(
        state
            .inner
            .dflash2_states
            .store
            .get(cp_id)
            .is_some_and(|e| !e.checkpoint()),
        "promoted long-reply checkpoint must survive as Ordinary after cancelled preempted turn ends"
    );
    let _ = results.remove(0);
    assert_clean_turn_end(&state.inner, "after long-reply preemption");
    Ok(())
}

/// Drive one scheduled DFlash2 propose + verify + commit cycle of `keep` rows
/// on `seq`, returning the next `(anchor, pos)`.
fn run_one_scheduled_cycle(
    inner: &mut Qwen35Inner,
    seq: SeqId,
    anchor: u32,
    pos: u32,
    keep: usize,
) -> Result<(u32, u32)> {
    let params = mlx_core::engine::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    });
    let mut rng = rand::rng();
    assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
        inner, seq, 8
    )?);
    let prop =
        HybridSchedulerBackend::propose_scheduled(inner, seq, anchor, 7, &params, &mut rng, false)?;
    let mut row_tokens = Vec::with_capacity(8);
    row_tokens.push(anchor);
    if let Some(dev) = &prop.device_draft_ids {
        let ids = dev.astype(DType::Int32)?.to_int32()?;
        row_tokens.extend(ids.iter().map(|&id| id as u32));
    } else {
        row_tokens.extend(prop.draft_ids.iter().map(|&id| id as u32));
    }
    let verify_row = mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
        seq_id: seq,
        first_position: pos,
        tokens: row_tokens,
        speculative: true,
    };
    let verify_logits = HybridSchedulerBackend::run_scheduled_verify(inner, &[verify_row])?;
    let next_row = verify_logits.slice_axis(0, (keep - 1) as i64, keep as i64)?;
    let next_anchor = next_row.argmax(-1, Some(false))?.to_uint32()?[0];
    let commits = HybridSchedulerBackend::commit_scheduled_verify(
        inner,
        &[mlx_core::engine::hybrid_scheduler::ScheduledVerifyCommit { seq_id: seq, keep }],
    )?;
    commits.into_iter().next().unwrap()?;
    Ok((next_anchor, pos + keep as u32))
}

/// Two concurrent lanes sharing the same boundary `StateClass::Checkpoint`
/// `(id, pub)` (identical exact-block prompt): when lane A advances to a
/// deeper block and drops its reference, the shared checkpoint MUST NOT be
/// retired while lane B still holds it, so lane B promotes it to `Ordinary`
/// at finalize and lane A also promotes its deeper checkpoint. Also verifies
/// incremental `seq_committed_chains` matches `store.chain(...)`.
#[test]
fn scheduled_dflash2_shared_boundary_checkpoint_survives_peer_advancement() -> Result<()> {
    if skip("scheduled_dflash2_shared_boundary_checkpoint_survives_peer_advancement") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D09_0009;

    let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, None)?;
    let mut prompt = make_body(46, 5, 3);
    prompt.extend([2, 3]);
    assert_eq!(prompt.len(), 48);
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

    let prefill_seq = |inner: &mut Qwen35Inner, seq: SeqId| -> Result<u32> {
        HybridSchedulerBackend::activate_scheduled_recurrent(inner, seq)?;
        HybridSchedulerBackend::activate_paged_seq(inner, seq)?;
        let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            inner,
            &prompt,
            true,
            16,
            &[],
            0,
        )?;
        let cached = prefix.effective_cached_prefix_len();
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            inner,
            seq,
            cached as u32
        )?);
        let logits = HybridSchedulerBackend::run_scheduled_prefill_slice(
            inner,
            seq,
            &prompt,
            &prefix,
            cached,
            prompt.len(),
            Stream::generation(),
            true,
        )?
        .expect("final prefill slice returns logits");
        Ok(logits.argmax(-1, Some(false))?.to_uint32()?[0])
    };

    // Both seq 1 and seq 2 prefill the exact same 48-token prompt and share
    // the exact same disposable Checkpoint `(cp48_id, cp48_pub)` at row 48.
    let mut anchor_a = prefill_seq(&mut inner, 1)?;
    let _anchor_b = prefill_seq(&mut inner, 2)?;
    let cp_a = inner
        .dflash2_states
        .turns
        .get(&1)
        .and_then(|t| t.latest_checkpoint)
        .expect("seq 1 must hold rolling checkpoint at 48");
    let cp_b = inner
        .dflash2_states
        .turns
        .get(&2)
        .and_then(|t| t.latest_checkpoint)
        .expect("seq 2 must share rolling checkpoint at 48");
    assert_eq!(cp_a, cp_b, "concurrent peers must share the same (id, pub)");
    let cp48_id = cp_a.0;
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp48_id)
            .unwrap()
            .checkpoint(),
        "shared checkpoint starts disposable"
    );

    // Advance seq 1 across block 64 (`48 -> 66`) while seq 2 stays at 48.
    let mut pos_a = prompt.len() as u32;
    for _ in 0..3 {
        (anchor_a, pos_a) = run_one_scheduled_cycle(&mut inner, 1, anchor_a, pos_a, 6)?;
    }
    assert_eq!(pos_a, 66);
    let cp64 = inner
        .dflash2_states
        .turns
        .get(&1)
        .and_then(|t| t.latest_checkpoint)
        .expect("seq 1 must advance to rolling checkpoint at 64");
    assert_ne!(cp64.0, cp48_id, "seq 1 must hold new checkpoint at 64");
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp48_id)
            .is_some_and(|e| e.checkpoint()),
        "shared checkpoint at 48 MUST NOT be retired while seq 2 still references it"
    );
    let chain_a = inner
        .dflash2_states
        .seq_committed_chains
        .get(&1)
        .expect("seq 1 incremental chain tracked");
    assert_eq!(
        chain_a.hashes.as_slice(),
        inner.dflash2_states.store.get(cp64.0).unwrap().chain(),
        "incremental seq_committed_chains must match store block chain"
    );

    // Close and finalize seq 2 first: shared checkpoint at 48 promotes to Ordinary.
    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 2);
    HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
    mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp48_id)
            .is_some_and(|e| !e.checkpoint()),
        "seq 2 must promote the surviving shared checkpoint at 48 to Ordinary"
    );

    // Close and finalize seq 1: deeper checkpoint at 64 also promotes to Ordinary.
    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 1);
    HybridSchedulerBackend::activate_paged_seq(&mut inner, 1)?;
    mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp64.0)
            .is_some_and(|e| !e.checkpoint()),
        "seq 1 must promote its deeper checkpoint at 64 to Ordinary"
    );
    assert_clean_turn_end(&inner, "shared-boundary concurrent checkpoints");
    Ok(())
}

/// Governor refusal during a scheduled decode block crossing must NOT fail
/// decode, must skip GDN snapshot publication and increment
/// `checkpoint_publication_failures`, must preserve any earlier checkpoint on
/// subsequent refusal, and must keep `seq_windows` contiguous so later
/// admitted boundaries still publish and promote cleanly.
#[test]
fn scheduled_dflash2_governor_refusal_skips_decode_checkpoint_and_recovers() -> Result<()> {
    if skip("scheduled_dflash2_governor_refusal_skips_decode_checkpoint_and_recovers") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D0A_000A;

    use mlx_core::models::qwen3_5::dflash2_turn::{STATE_CLAIM_SCRIPT, ScriptedClaim};

    let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, None)?;
    // 42 body tokens + [2, 3] = 44 tokens (`prompt_replay = 32`, next decode block = 48).
    let mut prompt = make_body(42, 5, 3);
    prompt.extend([2, 3]);
    assert_eq!(prompt.len(), 44);
    let seq: SeqId = 1;
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

    HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, seq)?;
    HybridSchedulerBackend::activate_paged_seq(&mut inner, seq)?;
    let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
        &mut inner,
        &prompt,
        true,
        16,
        &[],
        0,
    )?;
    assert!(HybridSchedulerBackend::begin_scheduled_speculation(
        &mut inner, seq, 0
    )?);
    let logits = HybridSchedulerBackend::run_scheduled_prefill_slice(
        &mut inner,
        seq,
        &prompt,
        &prefix,
        0,
        prompt.len(),
        Stream::generation(),
        true,
    )?
    .expect("final prefill slice returns logits");
    let mut anchor = logits.argmax(-1, Some(false))?.to_uint32()?[0];
    let mut pos = prompt.len() as u32;

    // 1. Refuse block boundary 48 (`44 -> 50`): decode commits cleanly, failure
    //    is counted, no checkpoint is stored at 48.
    let failures_before = inner
        .dflash2_states
        .counters
        .checkpoint_publication_failures;
    STATE_CLAIM_SCRIPT.with(|script| script.borrow_mut().push_back(ScriptedClaim::Refuse));
    (anchor, pos) = run_one_scheduled_cycle(&mut inner, seq, anchor, pos, 6)?;
    assert_eq!(pos, 50);
    assert_eq!(
        inner
            .dflash2_states
            .counters
            .checkpoint_publication_failures,
        failures_before + 1,
        "refused decode boundary must increment checkpoint_publication_failures"
    );
    let tokens_50 = inner
        .paged_adapter
        .as_ref()
        .unwrap()
        .request_tokens_for(seq)
        .unwrap()
        .to_vec();
    assert!(
        entry_id_for(&inner, &tokens_50[..48]).is_none(),
        "refused decode boundary 48 must not publish a checkpoint"
    );
    assert!(
        inner
            .dflash2_states
            .turns
            .get(&seq)
            .and_then(|t| t.latest_checkpoint)
            .is_none(),
        "no rolling checkpoint should be recorded after refusal at 48"
    );

    // 2. Subsequent boundary 64 (`50 -> 68`) is admitted normally: `seq_windows`
    //    remained contiguous across the refused boundary and publishes at 64.
    for _ in 0..3 {
        (anchor, pos) = run_one_scheduled_cycle(&mut inner, seq, anchor, pos, 6)?;
    }
    assert_eq!(pos, 68);
    let cp64 = inner
        .dflash2_states
        .turns
        .get(&seq)
        .and_then(|t| t.latest_checkpoint)
        .expect("admitted boundary 64 must publish rolling checkpoint after earlier refusal");
    assert_eq!(
        inner.dflash2_states.store.get(cp64.0).unwrap().depth(),
        64,
        "rolling checkpoint must sit at block 64"
    );

    // 3. Refuse next boundary 80 (`68 -> 80`): earlier checkpoint at 64 must
    //    survive intact (not prematurely retired) and promote at finalize.
    let failures_before_80 = inner
        .dflash2_states
        .counters
        .checkpoint_publication_failures;
    (anchor, pos) = run_one_scheduled_cycle(&mut inner, seq, anchor, pos, 6)?; // 68 -> 74
    STATE_CLAIM_SCRIPT.with(|script| script.borrow_mut().push_back(ScriptedClaim::Refuse));
    let (_, pos) = run_one_scheduled_cycle(&mut inner, seq, anchor, pos, 6)?; // 74 -> 80
    assert_eq!(pos, 80);
    assert_eq!(
        inner
            .dflash2_states
            .counters
            .checkpoint_publication_failures,
        failures_before_80 + 1
    );
    assert_eq!(
        inner
            .dflash2_states
            .turns
            .get(&seq)
            .and_then(|t| t.latest_checkpoint),
        Some(cp64),
        "refusal at 80 must preserve prior rolling checkpoint at 64"
    );

    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, seq);
    HybridSchedulerBackend::activate_paged_seq(&mut inner, seq)?;
    mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp64.0)
            .is_some_and(|e| !e.checkpoint()),
        "preserved checkpoint at 64 must promote cleanly to Ordinary at finalize"
    );
    assert_clean_turn_end(&inner, "governor refusal recovery");
    Ok(())
}

/// Rewinding a sequence into an already-published KV page (`rollback_last_tokens`)
/// MUST detach the writable partial page onto a fresh private COW block so
/// continuing with a divergent suffix never mutates the prefix-cached or
/// peer-shared physical block in place.
#[test]
fn scheduled_dflash2_rollback_detaches_published_page_preserving_peer_and_prefix_cache()
-> Result<()> {
    if skip("scheduled_dflash2_rollback_detaches_published_page_preserving_peer_and_prefix_cache") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D0B_000B;

    let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, None)?;
    let mut prompt = make_body(46, 5, 3);
    prompt.extend([2, 3]);
    assert_eq!(prompt.len(), 48);
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

    let prefill_seq = |inner: &mut Qwen35Inner, seq: SeqId, tokens: &[u32]| -> Result<()> {
        HybridSchedulerBackend::activate_scheduled_recurrent(inner, seq)?;
        HybridSchedulerBackend::activate_paged_seq(inner, seq)?;
        let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            inner,
            tokens,
            true,
            16,
            &[],
            0,
        )?;
        let cached = prefix.effective_cached_prefix_len();
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            inner,
            seq,
            cached as u32
        )?);
        let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
            inner,
            seq,
            tokens,
            &prefix,
            cached,
            tokens.len(),
            Stream::generation(),
            true,
        )?;
        Ok(())
    };

    // Seq 1 publishes block 2 (tokens 32..48) in prefix_cache during prefill;
    // Seq 2 extends those 48 tokens so prefix reuse resumes at 48 and shares
    // exact physical block P2 with Seq 1 and prefix_cache.
    let mut peer_prompt = prompt.clone();
    peer_prompt.extend([1, 2]);
    prefill_seq(&mut inner, 1, &prompt)?;
    prefill_seq(&mut inner, 2, &peer_prompt)?;
    let cp48_id = entry_id_for(&inner, &prompt[..48]).expect("cp48 stored");
    let hash_48 = inner.dflash2_states.store.get(cp48_id).unwrap().mark();
    let (p2_id, p2_bytes_before) = {
        let adapter = inner.paged_adapter.as_mut().unwrap();
        adapter
            .eval_pending_pool_writes()
            .map_err(Error::from_reason)?;
        let b1 = adapter.block_table_for(1).unwrap().blocks()[2].block_id;
        let b2 = adapter.block_table_for(2).unwrap().blocks()[2].block_id;
        assert_eq!(b1, b2, "seq 1 and seq 2 must share published block P2");
        let bytes = adapter
            .layer_kv_pool()
            .read_block_all_layers(b2)
            .map_err(Error::from_reason)?;
        assert!(adapter.prefix_cached(hash_48));
        (b2, bytes)
    };

    // Rewind seq 1 from 48 -> 44 (into published block P2).
    HybridSchedulerBackend::activate_paged_seq(&mut inner, 1)?;
    inner
        .paged_adapter
        .as_mut()
        .unwrap()
        .rollback_last_tokens(4)
        .map_err(Error::from_reason)?;
    let detached_id = inner
        .paged_adapter
        .as_ref()
        .unwrap()
        .block_table_for(1)
        .unwrap()
        .blocks()[2]
        .block_id;
    assert_ne!(
        detached_id, p2_id,
        "rollback into a published page must detach seq 1 onto a private COW block"
    );
    assert_eq!(
        inner
            .paged_adapter
            .as_ref()
            .unwrap()
            .block_table_for(2)
            .unwrap()
            .blocks()[2]
            .block_id,
        p2_id,
        "peer seq 2 must keep original published block P2"
    );

    // Continue seq 1 with a DIVERGENT suffix writing real GPU KV into slots
    // 44..48 of seq 1's detached block (and into block 3).
    let mut divergent_full = prompt[..44].to_vec();
    let divergent_tail: Vec<u32> = (0..8).map(|i| ((i + 9) % 13) + 1).collect();
    assert_ne!(&divergent_tail[..4], &prompt[44..48]);
    divergent_full.extend_from_slice(&divergent_tail);
    let prefix_div = mlx_core::models::qwen3_5::model::paged_backend::Qwen35PrefixState {
        effective_cached_prefix_len: 44,
        suffix_len: divergent_tail.len(),
        full_tokens: divergent_full.clone(),
        cache_salt: 0,
        gdn_prefix_already_primed: true,
    };
    HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, 1)?;
    HybridSchedulerBackend::activate_paged_seq(&mut inner, 1)?;
    let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
        &mut inner,
        1,
        &divergent_full,
        &prefix_div,
        44,
        divergent_full.len(),
        Stream::generation(),
        true,
    )?;

    // Peer's physical block P2 and original 48-token prefix cache hash MUST be
    // completely bit-identical after seq 1 wrote divergent KV into slots 44..48!
    let adapter = inner.paged_adapter.as_mut().unwrap();
    adapter
        .eval_pending_pool_writes()
        .map_err(Error::from_reason)?;
    let p2_bytes_after = adapter
        .layer_kv_pool()
        .read_block_all_layers(p2_id)
        .map_err(Error::from_reason)?;
    assert_eq!(
        p2_bytes_after, p2_bytes_before,
        "divergent continuation after rollback must NEVER mutate peer/cached block P2 in place"
    );
    assert!(
        adapter.prefix_cached(hash_48),
        "original 48-token prefix cache entry must remain intact"
    );

    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 1);
    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 2);
    HybridSchedulerBackend::release_scheduled_cache(&mut inner, 1)?;
    HybridSchedulerBackend::release_scheduled_cache(&mut inner, 2)?;
    assert_clean_turn_end(&inner, "rollback COW detach");
    Ok(())
}

/// Same-wave dedup lease regression: Lane 1 holds rolling checkpoint `cp48`;
/// in a SINGLE combined verify wave (`[Lane 1, Lane 2]`), Lane 1 crosses
/// block 64 (advancing past and trying to retire `cp48` FIRST in
/// `append_committed_taps_batch`) while Lane 2 crosses block 48 and selects
/// `cp48` via deferred dedup. The dedup lease acquired during
/// `commit_target_state` MUST keep `cp48` alive until Lane 2 attaches it.
#[test]
fn scheduled_dflash2_same_wave_dedup_lease_prevents_peer_retirement() -> Result<()> {
    if skip("scheduled_dflash2_same_wave_dedup_lease_prevents_peer_retirement") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D0C_000C;

    let mut inner = scheduled_dflash2_inner(seed, 1024, 160, 1.4, None)?;
    let mut prompt_48 = make_body(46, 5, 3);
    prompt_48.extend([2, 3]);
    assert_eq!(prompt_48.len(), 48);
    let prompt_44 = prompt_48[..44].to_vec();
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

    let prefill_seq = |inner: &mut Qwen35Inner, seq: SeqId, prompt: &[u32]| -> Result<u32> {
        HybridSchedulerBackend::activate_scheduled_recurrent(inner, seq)?;
        HybridSchedulerBackend::activate_paged_seq(inner, seq)?;
        let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            inner,
            prompt,
            true,
            16,
            &[],
            0,
        )?;
        let cached = prefix.effective_cached_prefix_len();
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            inner,
            seq,
            cached as u32
        )?);
        let logits = HybridSchedulerBackend::run_scheduled_prefill_slice(
            inner,
            seq,
            prompt,
            &prefix,
            cached,
            prompt.len(),
            Stream::generation(),
            true,
        )?
        .expect("final slice returns logits");
        Ok(logits.argmax(-1, Some(false))?.to_uint32()?[0])
    };

    // Seq 1 prefills 48 tokens -> publishes rolling checkpoint `cp48`.
    let mut anchor_1 = prefill_seq(&mut inner, 1, &prompt_48)?;
    let cp48 = inner
        .dflash2_states
        .turns
        .get(&1)
        .and_then(|t| t.latest_checkpoint)
        .expect("seq 1 must hold rolling checkpoint at 48");
    assert!(inner.dflash2_states.store.get(cp48.0).unwrap().checkpoint());

    // Advance seq 1 from 48 -> 60 (still holding `cp48`, next 6-row commit crosses 64).
    let mut pos_1 = 48u32;
    for _ in 0..2 {
        (anchor_1, pos_1) = run_one_scheduled_cycle(&mut inner, 1, anchor_1, pos_1, 6)?;
    }
    assert_eq!(pos_1, 60);
    assert_eq!(
        inner
            .dflash2_states
            .turns
            .get(&1)
            .and_then(|t| t.latest_checkpoint),
        Some(cp48)
    );

    // Seq 2 prefills 44-token prefix (`prompt_replay = 32`, no checkpoint at 48 yet).
    let _anchor_2 = prefill_seq(&mut inner, 2, &prompt_44)?;
    assert!(
        inner
            .dflash2_states
            .turns
            .get(&2)
            .and_then(|t| t.latest_checkpoint)
            .is_none()
    );

    // Single combined verify wave `[seq 1, seq 2]`:
    // - Seq 1 verifies `[60..68]`, keeps 6 -> crosses 64 and retires `cp48` FIRST.
    // - Seq 2 verifies `[44..52]` with tokens `44..48 == prompt_48[44..48]`, keeps 6 ->
    //   crosses 48 and selects `cp48` via deferred dedup!
    let mut row1_tokens = vec![anchor_1];
    row1_tokens.extend(make_body(7, 3, 1));
    let mut row2_tokens = prompt_48[44..48].to_vec();
    row2_tokens.extend(make_body(4, 7, 2));
    assert_eq!(row1_tokens.len(), 8);
    assert_eq!(row2_tokens.len(), 8);

    assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
        &mut inner, 1, 8
    )?);
    assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
        &mut inner, 2, 8
    )?);
    let _ = HybridSchedulerBackend::run_scheduled_verify(
        &mut inner,
        &[
            mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
                seq_id: 1,
                first_position: 60,
                tokens: row1_tokens,
                speculative: true,
            },
            mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
                seq_id: 2,
                first_position: 44,
                tokens: row2_tokens,
                speculative: true,
            },
        ],
    )?;
    let commits = HybridSchedulerBackend::commit_scheduled_verify(
        &mut inner,
        &[
            mlx_core::engine::hybrid_scheduler::ScheduledVerifyCommit { seq_id: 1, keep: 6 },
            mlx_core::engine::hybrid_scheduler::ScheduledVerifyCommit { seq_id: 2, keep: 6 },
        ],
    )?;
    for res in commits {
        res?;
    }

    assert!(
        inner.dflash2_states.pending_dedup_checkpoints.is_empty(),
        "same-wave dedup lease must be consumed cleanly during tap commit"
    );
    let cp64 = inner
        .dflash2_states
        .turns
        .get(&1)
        .and_then(|t| t.latest_checkpoint)
        .expect("seq 1 must advance to checkpoint at 64");
    assert_ne!(cp64.0, cp48.0);
    assert_eq!(
        inner
            .dflash2_states
            .turns
            .get(&2)
            .and_then(|t| t.latest_checkpoint),
        Some(cp48),
        "seq 2 must retain cp48 via same-wave dedup lease even though seq 1 advanced first"
    );
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp48.0)
            .is_some_and(|e| e.checkpoint()),
        "cp48 must survive seq 1's retirement attempt in the same wave"
    );

    // Finalize both lanes: both cp48 and cp64 promote cleanly to Ordinary!
    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 2);
    HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
    mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp48.0)
            .is_some_and(|e| !e.checkpoint()),
        "seq 2 must promote surviving cp48 to Ordinary"
    );

    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 1);
    HybridSchedulerBackend::activate_paged_seq(&mut inner, 1)?;
    mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp64.0)
            .is_some_and(|e| !e.checkpoint()),
        "seq 1 must promote cp64 to Ordinary"
    );
    assert_clean_turn_end(&inner, "same-wave dedup lease");
    Ok(())
}

/// Prompt replay (`publish_boundary` with `replay = true`) reaching a block
/// where a peer previously spilled a `StateClass::Checkpoint` to SSD MUST
/// detect `was_checkpoint` BEFORE `use_replay_block` mutates the RAM class and
/// schedule `promote_disk_checkpoint`, so reopening the SSD tier adopts the
/// state as `StateClass::Ordinary`.
#[test]
fn scheduled_dflash2_replay_promotes_spilled_ssd_checkpoint_to_ordinary() -> Result<()> {
    if skip("scheduled_dflash2_replay_promotes_spilled_ssd_checkpoint_to_ordinary") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    const TAG: &str = "qwen35-sched-replay-relabel-ssd";
    let seed = 0x5D0D_000D;
    let tier = persistent_test_tier(TAG, 1 << 30);

    let mut prompt_48 = make_body(46, 5, 3);
    prompt_48.extend([2, 3]);
    assert_eq!(prompt_48.len(), 48);

    {
        let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, Some(&tier))?;
        inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

        let mut prompt_60 = prompt_48.clone();
        prompt_60.extend(make_body(10, 11, 2));
        prompt_60.extend([2, 3]);
        assert_eq!(prompt_60.len(), 60);

        // Seq 2 starts its turn BEFORE `cp48` exists (`cached2 = 0`, `prompt_replay = 48`),
        // modeling a concurrent prefill whose replay row (48) will be reached
        // AFTER Seq 1 has already published and spilled `cp48` to SSD.
        HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, 2)?;
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
        let prefix2 = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            &mut inner,
            &prompt_60,
            true,
            16,
            &[],
            0,
        )?;
        assert_eq!(prefix2.effective_cached_prefix_len(), 0);
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            &mut inner, 2, 0
        )?);

        // Seq 1 now publishes a rolling disposable Checkpoint at row 48.
        HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, 1)?;
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 1)?;
        let prefix1 = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            &mut inner,
            &prompt_48,
            true,
            16,
            &[],
            0,
        )?;
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            &mut inner, 1, 0
        )?);
        let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
            &mut inner,
            1,
            &prompt_48,
            &prefix1,
            0,
            prompt_48.len(),
            Stream::generation(),
            true,
        )?;
        let cp48_id = entry_id_for(&inner, &prompt_48).expect("cp48 published");
        assert!(
            inner
                .dflash2_states
                .store
                .get(cp48_id)
                .unwrap()
                .checkpoint()
        );

        // Spill `cp48` to SSD as a disposable Checkpoint (`checkpoint: true`).
        assert_eq!(
            mlx_core::models::qwen3_5::dflash2_state::disk::reclaim(&mut inner, cp48_id),
            mlx_core::models::qwen3_5::dflash2_state::disk::Reclaimed::Written
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while inner
            .dflash2_states
            .store
            .get(cp48_id)
            .and_then(|e| e.disk())
            .is_none_or(|d| !d.landed)
        {
            assert!(
                inner
                    .dflash2_states
                    .disk
                    .as_ref()
                    .unwrap()
                    .engine
                    .await_landing(deadline),
                "spilled checkpoint write timed out"
            );
            mlx_core::models::qwen3_5::dflash2_state::disk::poll_offload(&mut inner);
        }
        let disk_key = inner
            .dflash2_states
            .store
            .get(cp48_id)
            .unwrap()
            .disk()
            .unwrap()
            .key;
        let (_, pre_label) = tier
            .tier
            .manager
            .state_label(disk_key, tier.tier.state_fingerprint)
            .expect("spilled checkpoint header on SSD");
        assert!(
            pre_label.checkpoint,
            "spilled SSD header starts checkpoint=true"
        );

        // Now Seq 2 runs its prefill from 0 through row 48, hitting
        // `publish_boundary(..., replay = true)` directly on the spilled
        // checkpoint `cp48`. It must read `was_checkpoint` BEFORE
        // `use_replay_block` mutates RAM and schedule `promote_disk_checkpoint`.
        HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, 2)?;
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
        let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
            &mut inner,
            2,
            &prompt_60,
            &prefix2,
            0,
            prompt_60.len(),
            Stream::generation(),
            true,
        )?;
        assert!(
            !inner
                .dflash2_states
                .store
                .get(cp48_id)
                .unwrap()
                .checkpoint(),
            "cp48 must be Ordinary in RAM after Seq 2 replay"
        );

        // Register KV blocks & flush SSD tier cleanly (including pending relabels!).
        HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 2);
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
        mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
        HybridSchedulerBackend::release_scheduled_cache(&mut inner, 1)?;
        assert!(
            close_cache(&mut inner, Instant::now() + Duration::from_secs(30)),
            "close_cache must flush SSD checkpoint->ordinary relabel"
        );
        let (_, post_label) = tier
            .tier
            .manager
            .state_label(disk_key, tier.tier.state_fingerprint)
            .expect("relabeled SSD header");
        assert!(
            !post_label.checkpoint,
            "SSD header must be relabeled checkpoint=false after replay promotion"
        );
    }

    // Reopen persistent SSD tier on a fresh model and verify `cp48` adopts as Ordinary.
    let tier = tier.reopen(TAG, 1 << 30);
    let mut inner2 = scheduled_dflash2_inner(seed, 1024, 128, 1.4, Some(&tier))?;
    assert!(adopt_all(&mut inner2) >= 1);
    let adopted =
        entry_id_for(&inner2, &prompt_48).expect("promoted checkpoint must survive SSD reopen");
    assert!(
        !inner2
            .dflash2_states
            .store
            .get(adopted)
            .unwrap()
            .checkpoint(),
        "reopened state must adopt as Ordinary, not disposable checkpoint"
    );
    Ok(())
}

/// Stale window recovery regression: if a transient error leaves
/// `seq_windows[seq]` behind the lane's committed position, the next decode
/// update restarts `seq_windows[seq]` at `prev` instead of permanently
/// disabling checkpoint capture, so once a full window accumulates, later
/// block crossings publish and promote cleanly.
#[test]
fn scheduled_dflash2_stale_window_recovers_and_publishes_later_checkpoint() -> Result<()> {
    if skip("scheduled_dflash2_stale_window_recovers_and_publishes_later_checkpoint") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D0E_000E;

    let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, None)?;
    // 42 body tokens + [2, 3] = 44 tokens (`sliding_window = 32`, `block_size = 16`).
    let mut prompt = make_body(42, 5, 3);
    prompt.extend([2, 3]);
    assert_eq!(prompt.len(), 44);
    let seq: SeqId = 1;
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

    HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, seq)?;
    HybridSchedulerBackend::activate_paged_seq(&mut inner, seq)?;
    let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
        &mut inner,
        &prompt,
        true,
        16,
        &[],
        0,
    )?;
    assert!(HybridSchedulerBackend::begin_scheduled_speculation(
        &mut inner, seq, 0
    )?);
    let logits = HybridSchedulerBackend::run_scheduled_prefill_slice(
        &mut inner,
        seq,
        &prompt,
        &prefix,
        0,
        prompt.len(),
        Stream::generation(),
        true,
    )?
    .expect("final prefill slice returns logits");
    let mut anchor = logits.argmax(-1, Some(false))?.to_uint32()?[0];
    let mut pos = prompt.len() as u32;

    // Simulate a prior cycle's window write failure that left `seq_windows[1]`
    // stale (`end = 36 != 44`).
    inner
        .dflash2_states
        .seq_windows
        .get_mut(&seq)
        .expect("window active")
        .restart(36);

    // Cycle 1 (`44 -> 50`): detects stale `win.end() == 36 != 44`, recovers by
    // restarting at `44` and writing `[44..50]`.
    (anchor, pos) = run_one_scheduled_cycle(&mut inner, seq, anchor, pos, 6)?;
    assert_eq!(pos, 50);
    {
        let win = inner.dflash2_states.seq_windows.get(&seq).unwrap();
        assert_eq!(win.begin(), 44, "stale window must restart at prev=44");
        assert_eq!(
            win.end(),
            50,
            "recovered window must track committed pos=50"
        );
    }
    assert!(
        inner
            .dflash2_states
            .turns
            .get(&seq)
            .and_then(|t| t.latest_checkpoint)
            .is_none(),
        "boundary 48 must not publish with an incomplete restarted window"
    );

    // Continue decoding across block 80 (`50 -> 86`): by row 80, `[44..80]`
    // covers >= 32 slots (`begin = 44 <= 80 - 32 = 48`), so rolling decode
    // checkpoint capture resumes automatically and publishes at block 80!
    for _ in 0..6 {
        (anchor, pos) = run_one_scheduled_cycle(&mut inner, seq, anchor, pos, 6)?;
    }
    assert_eq!(pos, 86);
    let cp80 = inner
        .dflash2_states
        .turns
        .get(&seq)
        .and_then(|t| t.latest_checkpoint)
        .expect("recovered window must resume checkpoint capture at block 80");
    assert_eq!(
        inner.dflash2_states.store.get(cp80.0).unwrap().depth(),
        80,
        "recovered checkpoint must sit at block 80"
    );

    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, seq);
    HybridSchedulerBackend::activate_paged_seq(&mut inner, seq)?;
    mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp80.0)
            .is_some_and(|e| !e.checkpoint()),
        "recovered checkpoint at 80 must promote cleanly to Ordinary at finalize"
    );
    assert_clean_turn_end(&inner, "stale window recovery");
    Ok(())
}

/// Block-aligned rewind crossing a published page with a private trailing page
/// (`50 -> 32`, published block 2 at `32..48` + private tail block 3 at
/// `48..50`): `rollback_last_tokens` MUST drain pending native pool writes
/// BEFORE freeing blocks 2 and 3, and on drain failure MUST preserve both
/// `block_table` and `request_tokens` untouched.
#[test]
fn scheduled_dflash2_aligned_rollback_drains_pending_writes_before_freeing_tail_blocks()
-> Result<()> {
    if skip("scheduled_dflash2_aligned_rollback_drains_pending_writes_before_freeing_tail_blocks") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D0F_000F;

    let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, None)?;
    let mut prompt = make_body(46, 5, 3);
    prompt.extend([2, 3]);
    assert_eq!(prompt.len(), 48);
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

    HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, 1)?;
    HybridSchedulerBackend::activate_paged_seq(&mut inner, 1)?;
    let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
        &mut inner,
        &prompt,
        true,
        16,
        &[],
        0,
    )?;
    assert!(HybridSchedulerBackend::begin_scheduled_speculation(
        &mut inner, 1, 0
    )?);
    let logits = HybridSchedulerBackend::run_scheduled_prefill_slice(
        &mut inner,
        1,
        &prompt,
        &prefix,
        0,
        prompt.len(),
        Stream::generation(),
        true,
    )?
    .expect("final slice returns logits");
    let anchor = logits.argmax(-1, Some(false))?.to_uint32()?[0];
    // Run a verify step writing 8 lookahead tokens into private block 3 (`48 -> 56`)
    // so native pool writes on private block 3 are genuinely pending!
    let mut verify_tokens = vec![anchor];
    verify_tokens.extend(make_body(7, 3, 1));
    assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
        &mut inner, 1, 8
    )?);
    let _ = HybridSchedulerBackend::run_scheduled_verify(
        &mut inner,
        &[mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
            seq_id: 1,
            first_position: 48,
            tokens: verify_tokens,
            speculative: true,
        }],
    )?;
    let (pub_block_2, priv_block_3) = {
        let adapter = inner.paged_adapter.as_ref().unwrap();
        let blocks = adapter.block_table_for(1).unwrap().blocks();
        assert_eq!(blocks.len(), 4, "56 tokens occupy 4 blocks (0..3)");
        assert_eq!(blocks[2].get_ref_count(), 2, "block 2 is published");
        assert_eq!(blocks[3].get_ref_count(), 1, "block 3 is private");
        (Arc::clone(&blocks[2]), Arc::clone(&blocks[3]))
    };

    // (a) Aligned rollback `56 -> 32` when pending-write drain fails MUST NOT
    //     free blocks or mutate `block_table` / `request_tokens`.
    HybridSchedulerBackend::activate_paged_seq(&mut inner, 1)?;
    {
        let _fault = mlx_core::array::fail_native_call_at(
            "eval_pending_pool_writes",
            "injected pool write drain failure",
        );
        let err = inner
            .paged_adapter
            .as_mut()
            .unwrap()
            .rollback_last_tokens(24)
            .expect_err("aligned rollback with pending writes must fail if drain fails");
        assert!(
            err.contains("eval_pending_pool_writes"),
            "error must come from pending-write drain, got: {err}"
        );
    }
    {
        let adapter = inner.paged_adapter.as_ref().unwrap();
        let table = adapter.block_table_for(1).unwrap();
        assert_eq!(table.num_tokens(), 56, "drain failure must preserve cursor");
        assert_eq!(table.num_blocks(), 4, "drain failure must preserve blocks");
        assert_eq!(adapter.request_tokens_for(1).unwrap().len(), 56);
        assert_eq!(priv_block_3.get_ref_count(), 1);
    }

    // (b) Clean aligned rollback `56 -> 32` drains pending pool writes FIRST,
    //     pops blocks 2 and 3, leaves block 2 cached (refcount 1), and frees
    //     private block 3 (refcount 0).
    inner
        .paged_adapter
        .as_mut()
        .unwrap()
        .rollback_last_tokens(24)
        .map_err(Error::from_reason)?;
    {
        let adapter = inner.paged_adapter.as_ref().unwrap();
        let table = adapter.block_table_for(1).unwrap();
        assert_eq!(table.num_tokens(), 32);
        assert_eq!(table.num_blocks(), 2, "blocks 2 and 3 must be detached");
        assert_eq!(adapter.request_tokens_for(1).unwrap().len(), 32);
        assert_eq!(
            pub_block_2.get_ref_count(),
            1,
            "published block 2 remains pinned only by prefix_cache"
        );
        assert_eq!(
            priv_block_3.get_ref_count(),
            0,
            "private tail block 3 returned cleanly to free pool after drain"
        );
    }

    // The open verify ticket was intentionally bypassed to leave real pending
    // pool writes on private block 3 during the rollback above; disarm its
    // debug Drop guard before closing the turn.
    std::mem::forget(inner.dflash2_states.lane_batch.take());
    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 1);
    HybridSchedulerBackend::release_scheduled_cache(&mut inner, 1)?;
    assert_clean_turn_end(&inner, "aligned rollback drain");
    Ok(())
}

/// Same-wave pre-lease under tight governor pressure: Lane 1 holds `cp48` and
/// crosses 64 while Lane 2 crosses 48 in the SAME verify wave `[Lane 1, Lane 2]`.
/// Under a full governor budget where Lane 1's first `try_reserve` fails and
/// triggers `retry == true` BEFORE Lane 2's `commit_target_state` runs,
/// `pre_lease_scheduled_decode_dedup` MUST already hold Lane 2's lease on
/// `cp48` so Lane 1's retry does NOT erase `cp48`, allowing Lane 2 to
/// deduplicate and promote `cp48` to `Ordinary`.
#[test]
fn scheduled_dflash2_same_wave_pre_lease_protects_checkpoint_under_tight_governor() -> Result<()> {
    if skip("scheduled_dflash2_same_wave_pre_lease_protects_checkpoint_under_tight_governor") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D10_0010;

    let mut inner = scheduled_dflash2_inner(seed, 1024, 160, 1.4, None)?;
    let mut prompt_48 = make_body(46, 5, 3);
    prompt_48.extend([2, 3]);
    let prompt_44 = prompt_48[..44].to_vec();
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

    let prefill_seq = |inner: &mut Qwen35Inner, seq: SeqId, prompt: &[u32]| -> Result<u32> {
        HybridSchedulerBackend::activate_scheduled_recurrent(inner, seq)?;
        HybridSchedulerBackend::activate_paged_seq(inner, seq)?;
        let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            inner,
            prompt,
            true,
            16,
            &[],
            0,
        )?;
        let cached = prefix.effective_cached_prefix_len();
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            inner,
            seq,
            cached as u32
        )?);
        let logits = HybridSchedulerBackend::run_scheduled_prefill_slice(
            inner,
            seq,
            prompt,
            &prefix,
            cached,
            prompt.len(),
            Stream::generation(),
            true,
        )?
        .expect("final slice returns logits");
        Ok(logits.argmax(-1, Some(false))?.to_uint32()?[0])
    };

    let mut anchor_1 = prefill_seq(&mut inner, 1, &prompt_48)?;
    let cp48 = inner
        .dflash2_states
        .turns
        .get(&1)
        .and_then(|t| t.latest_checkpoint)
        .expect("seq 1 holds cp48");
    let mut pos_1 = 48u32;
    for _ in 0..2 {
        (anchor_1, pos_1) = run_one_scheduled_cycle(&mut inner, 1, anchor_1, pos_1, 6)?;
    }
    assert_eq!(pos_1, 60);
    let _anchor_2 = prefill_seq(&mut inner, 2, &prompt_44)?;

    // Tighten the governor right before the combined wave so Lane 1's first
    // `try_reserve` fails with `EngineBudget` and enters `retry == true`!
    let tight_io = FakeIo::new(
        stats(16 * G - 1),
        host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
    );
    let tight_gov: &'static Governor = Box::leak(Box::new(Governor::new(tight_io)));
    inner.memory_registration = Some(
        tight_gov
            .register_model(model(16 * G, 0))
            .map_err(Error::from_reason)?,
    );

    let mut row1_tokens = vec![anchor_1];
    row1_tokens.extend(make_body(7, 3, 1));
    let mut row2_tokens = prompt_48[44..48].to_vec();
    row2_tokens.extend(make_body(4, 7, 2));

    assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
        &mut inner, 1, 8
    )?);
    assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
        &mut inner, 2, 8
    )?);
    let _ = HybridSchedulerBackend::run_scheduled_verify(
        &mut inner,
        &[
            mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
                seq_id: 1,
                first_position: 60,
                tokens: row1_tokens,
                speculative: true,
            },
            mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
                seq_id: 2,
                first_position: 44,
                tokens: row2_tokens,
                speculative: true,
            },
        ],
    )?;
    let commits = HybridSchedulerBackend::commit_scheduled_verify(
        &mut inner,
        &[
            mlx_core::engine::hybrid_scheduler::ScheduledVerifyCommit { seq_id: 1, keep: 6 },
            mlx_core::engine::hybrid_scheduler::ScheduledVerifyCommit { seq_id: 2, keep: 6 },
        ],
    )?;
    for res in commits {
        res?;
    }

    // Lane 1's claim at 64 hit retry under the tight governor, saw Lane 2's
    // pre-lease on `cp48`, and MUST NOT have erased `cp48`! Lane 2 now owns
    // `cp48` via dedup (zero extra allocation required) and promotes it.
    assert!(
        inner.dflash2_states.pending_dedup_checkpoints.is_empty(),
        "pre-lease must be cleanly consumed by commit"
    );
    assert_eq!(
        inner
            .dflash2_states
            .turns
            .get(&2)
            .and_then(|t| t.latest_checkpoint),
        Some(cp48),
        "Lane 2 must retain cp48 via wave pre-lease even when Lane 1 hit governor retry first"
    );
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp48.0)
            .is_some_and(|e| e.checkpoint()),
        "cp48 must survive Lane 1's tight-governor retry"
    );

    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 2);
    HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
    mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp48.0)
            .is_some_and(|e| !e.checkpoint()),
        "Lane 2 must promote surviving cp48 to Ordinary at finalize"
    );

    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 1);
    HybridSchedulerBackend::release_scheduled_cache(&mut inner, 1)?;
    assert_clean_turn_end(&inner, "same-wave pre-lease under tight governor");
    Ok(())
}

/// Optional draft-window flush failure MUST NOT fail `commit_scheduled_verify`
/// or disturb healthy peers: (a) injecting a batched window barrier failure on
/// a 2-lane wave isolates per-lane and commits both lanes cleanly, and
/// (b) injecting a per-lane `draft_context_window` eval failure replaces ONLY
/// that lane's broken window buffer with a fresh materialized window (`end=0`),
/// counts the failure, commits the lane cleanly, and recovers on later cycles.
#[test]
fn scheduled_dflash2_optional_window_flush_fault_is_isolated_per_lane() -> Result<()> {
    if skip("scheduled_dflash2_optional_window_flush_fault_is_isolated_per_lane") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D11_0011;

    let mut inner = scheduled_dflash2_inner(seed, 1024, 160, 1.4, None)?;
    let mut prompt_a = make_body(42, 5, 3);
    prompt_a.extend([2, 3]);
    let mut prompt_b = make_body(42, 7, 1);
    prompt_b.extend([2, 3]);
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

    let prefill_seq = |inner: &mut Qwen35Inner, seq: SeqId, prompt: &[u32]| -> Result<u32> {
        HybridSchedulerBackend::activate_scheduled_recurrent(inner, seq)?;
        HybridSchedulerBackend::activate_paged_seq(inner, seq)?;
        let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            inner,
            prompt,
            true,
            16,
            &[],
            0,
        )?;
        let cached = prefix.effective_cached_prefix_len();
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            inner,
            seq,
            cached as u32
        )?);
        let logits = HybridSchedulerBackend::run_scheduled_prefill_slice(
            inner,
            seq,
            prompt,
            &prefix,
            cached,
            prompt.len(),
            Stream::generation(),
            true,
        )?
        .expect("final slice returns logits");
        Ok(logits.argmax(-1, Some(false))?.to_uint32()?[0])
    };

    let mut anchor_1 = prefill_seq(&mut inner, 1, &prompt_a)?;
    let anchor_2 = prefill_seq(&mut inner, 2, &prompt_b)?;

    // (a) 2-lane wave with injected batched optional window barrier failure:
    //     both lanes commit Ok(()), per-lane fallback preserves both windows!
    {
        let mut r1 = vec![anchor_1];
        r1.extend(make_body(7, 3, 1));
        let mut r2 = vec![anchor_2];
        r2.extend(make_body(7, 5, 2));
        assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
            &mut inner, 1, 8
        )?);
        assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
            &mut inner, 2, 8
        )?);
        let logits = HybridSchedulerBackend::run_scheduled_verify(
            &mut inner,
            &[
                mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
                    seq_id: 1,
                    first_position: 44,
                    tokens: r1,
                    speculative: true,
                },
                mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
                    seq_id: 2,
                    first_position: 44,
                    tokens: r2,
                    speculative: true,
                },
            ],
        )?;
        anchor_1 = logits
            .slice_axis(0, 4, 5)?
            .argmax(-1, Some(false))?
            .to_uint32()?[0];
        let _fault = mlx_core::array::fail_native_call_at(
            "scheduled_dflash2_commit_windows",
            "injected optional window barrier failure",
        );
        let commits = HybridSchedulerBackend::commit_scheduled_verify(
            &mut inner,
            &[
                mlx_core::engine::hybrid_scheduler::ScheduledVerifyCommit { seq_id: 1, keep: 5 },
                mlx_core::engine::hybrid_scheduler::ScheduledVerifyCommit { seq_id: 2, keep: 5 },
            ],
        )?;
        for res in commits {
            res?;
        }
        assert_eq!(inner.dflash2_states.seq_windows[&1].end(), 49);
        assert_eq!(inner.dflash2_states.seq_windows[&2].end(), 49);
    }

    // (b) Per-lane `draft_context_window` eval failure on seq 1 (`49 -> 55`,
    //     staying inside block 3 so `draft_context_window` fires directly inside
    //     `flush_optional_decode_windows`): commit still succeeds Ok(()), seq 1's
    //     window is replaced with a fresh buffer (`end = 0`), failure is counted,
    //     healthy peer seq 2 is untouched, and seq 1 recovers cleanly next cycle.
    let failures_before = inner
        .dflash2_states
        .counters
        .checkpoint_publication_failures;
    {
        let _fault = mlx_core::array::fail_native_call_at(
            "draft_context_window",
            "injected per-lane window eval failure",
        );
        let (next_anchor, pos) = run_one_scheduled_cycle(&mut inner, 1, anchor_1, 49, 6)?;
        anchor_1 = next_anchor;
        assert_eq!(pos, 55);
    }
    assert_eq!(
        inner
            .dflash2_states
            .counters
            .checkpoint_publication_failures,
        failures_before + 1,
        "failed optional window eval must increment checkpoint_publication_failures"
    );
    assert_eq!(
        inner.dflash2_states.seq_windows[&1].end(),
        0,
        "failed window must be replaced with a fresh materialized window (end=0)"
    );
    assert_eq!(
        inner.dflash2_states.seq_windows[&2].end(),
        49,
        "healthy peer seq 2's window must remain completely untouched"
    );

    // Subsequent cycle on seq 1 recovers cleanly on the fresh window buffer!
    let (_, pos) = run_one_scheduled_cycle(&mut inner, 1, anchor_1, 55, 6)?;
    assert_eq!(pos, 61);
    assert_eq!(inner.dflash2_states.seq_windows[&1].begin(), 55);
    assert_eq!(inner.dflash2_states.seq_windows[&1].end(), 61);

    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 1);
    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 2);
    HybridSchedulerBackend::release_scheduled_cache(&mut inner, 1)?;
    HybridSchedulerBackend::release_scheduled_cache(&mut inner, 2)?;
    assert_clean_turn_end(&inner, "optional window flush fault isolation");
    Ok(())
}

/// Optional fused tap slice failure in `append_single_lane_taps` (after the
/// draft ring already appended and `next_position` advanced) MUST NOT fail
/// the lane's verify commit; it counts any skipped boundary capture and
/// subsequent cycles restart and recover the draft context window cleanly.
#[test]
fn scheduled_dflash2_single_lane_optional_slice_failure_preserves_commit_and_recovers() -> Result<()>
{
    if skip("scheduled_dflash2_single_lane_optional_slice_failure_preserves_commit_and_recovers") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    let seed = 0x5D12_0012;

    let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, None)?;
    // Match Qwen3.8 production draft `block_size` (7) and keep
    // `sliding_window = 64 > prompt.len() (44)` so `append_single_lane_taps`
    // takes the full-width 8-row NAX path where `fused.slice_axis(1, 0, keep)`
    // runs solely for the optional draft window.
    {
        let draft_cfg = &mut inner.dflash2.as_mut().expect("draft").config;
        draft_cfg.block_size = mlx_core::models::qwen3_5::dflash2::DFLASH2_DRAFT_PROPOSALS;
        draft_cfg.sliding_window = 64;
    }
    // 42 body tokens + [2, 3] = 44 tokens (`sliding_window = 64`, `block_size = 16`).
    let mut prompt = make_body(42, 5, 3);
    prompt.extend([2, 3]);
    let seq: SeqId = 1;
    inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

    HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, seq)?;
    HybridSchedulerBackend::activate_paged_seq(&mut inner, seq)?;
    let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
        &mut inner,
        &prompt,
        true,
        16,
        &[],
        0,
    )?;
    assert!(HybridSchedulerBackend::begin_scheduled_speculation(
        &mut inner, seq, 0
    )?);
    let logits = HybridSchedulerBackend::run_scheduled_prefill_slice(
        &mut inner,
        seq,
        &prompt,
        &prefix,
        0,
        prompt.len(),
        Stream::generation(),
        true,
    )?
    .expect("final slice returns logits");
    let mut anchor = logits.argmax(-1, Some(false))?.to_uint32()?[0];
    let mut pos = prompt.len() as u32;

    // Cycle 1 (`44 -> 50`, crosses block 48): inject failure on the optional
    // window slice inside `append_single_lane_taps`. Decode commit MUST still
    // succeed Ok(()), `checkpoint_publication_failures` increments, and the
    // draft ring advances to 50 while `seq_windows[1]` stays at 44.
    let failures_before = inner
        .dflash2_states
        .counters
        .checkpoint_publication_failures;
    mlx_core::models::qwen3_5::scheduled_dflash2::FAIL_OPTIONAL_TAP_SLICE.with(|f| f.set(true));
    (anchor, pos) = run_one_scheduled_cycle(&mut inner, seq, anchor, pos, 6)?;
    assert!(
        !mlx_core::models::qwen3_5::scheduled_dflash2::FAIL_OPTIONAL_TAP_SLICE
            .with(std::cell::Cell::get),
        "optional tap slice fault must have been triggered on the full-width path"
    );
    assert_eq!(pos, 50);
    assert_eq!(
        inner.dflash2_states.seq_lanes[&seq].next_position, 50,
        "draft ring must remain committed at 50 despite optional slice error"
    );
    assert_eq!(
        inner
            .dflash2_states
            .counters
            .checkpoint_publication_failures,
        failures_before + 1,
        "skipped boundary capture must be counted"
    );
    assert_eq!(
        inner.dflash2_states.seq_windows[&seq].end(),
        44,
        "window stayed behind at 44 after skipped slice"
    );

    // Cycle 2 (`50 -> 56`): stale window automatically restarts at 50 and
    // accumulates a fresh 64-slot window; continuing past block 128
    // (`50 + 64 = 114`, next block = 128) publishes and promotes a rolling
    // decode checkpoint!
    for _ in 0..14 {
        (anchor, pos) = run_one_scheduled_cycle(&mut inner, seq, anchor, pos, 6)?;
    }
    assert_eq!(pos, 134);
    let cp128 = inner
        .dflash2_states
        .turns
        .get(&seq)
        .and_then(|t| t.latest_checkpoint)
        .expect("window recovered after optional slice failure and published at block 128");
    assert_eq!(
        inner.dflash2_states.store.get(cp128.0).unwrap().depth(),
        128
    );

    HybridSchedulerBackend::scheduled_turn_closed(&mut inner, seq);
    HybridSchedulerBackend::activate_paged_seq(&mut inner, seq)?;
    mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
    assert!(
        inner
            .dflash2_states
            .store
            .get(cp128.0)
            .is_some_and(|e| !e.checkpoint()),
        "recovered checkpoint at 128 must promote to Ordinary at finalize"
    );
    assert_clean_turn_end(&inner, "single-lane optional slice fault recovery");
    Ok(())
}

/// When two lanes share a rolling checkpoint on a persistent SSD tier and one
/// lane is preempted in `Recompute` mode (promoting the shared RAM entry to
/// `Ordinary` without enqueueing write-behind), the surviving peer finishing
/// at that shared boundary MUST still schedule turn-end SSD write-behind
/// idempotently so `close_cache` persists the anchor and cold restart restores
/// it.
#[test]
fn scheduled_dflash2_preempted_peer_still_enqueues_turn_end_ssd_write_behind() -> Result<()> {
    if skip("scheduled_dflash2_preempted_peer_still_enqueues_turn_end_ssd_write_behind") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    const TAG: &str = "qwen35-sched-preempt-peer-ssd-wb";
    let seed = 0x5D13_0013;
    let tier = persistent_test_tier(TAG, 1 << 30);

    // 46 body tokens + [2, 3] = 48 tokens (exact multiple of block_size=16).
    let mut prompt = make_body(46, 5, 3);
    prompt.extend([2, 3]);
    assert_eq!(prompt.len(), 48);

    {
        let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, Some(&tier))?;
        inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

        let prefill_seq = |inner: &mut Qwen35Inner, seq: SeqId| -> Result<()> {
            HybridSchedulerBackend::activate_scheduled_recurrent(inner, seq)?;
            HybridSchedulerBackend::activate_paged_seq(inner, seq)?;
            let prefix = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
                inner,
                &prompt,
                true,
                16,
                &[],
                0,
            )?;
            let cached = prefix.effective_cached_prefix_len();
            assert!(HybridSchedulerBackend::begin_scheduled_speculation(
                inner,
                seq,
                cached as u32
            )?);
            let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
                inner,
                seq,
                &prompt,
                &prefix,
                cached,
                prompt.len(),
                Stream::generation(),
                true,
            )?;
            Ok(())
        };

        // Both seq 1 and seq 2 share the exact same rolling Checkpoint `(cp48_id, cp48_pub)`
        // at row 48 with NO disk copy yet.
        prefill_seq(&mut inner, 1)?;
        prefill_seq(&mut inner, 2)?;
        let cp1 = inner
            .dflash2_states
            .turns
            .get(&1)
            .and_then(|t| t.latest_checkpoint)
            .expect("seq 1 holds cp48");
        let cp2 = inner
            .dflash2_states
            .turns
            .get(&2)
            .and_then(|t| t.latest_checkpoint)
            .expect("seq 2 shares cp48");
        assert_eq!(cp1, cp2);
        let cp48_id = cp1.0;
        assert!(
            inner
                .dflash2_states
                .store
                .get(cp48_id)
                .unwrap()
                .checkpoint()
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(cp48_id)
                .unwrap()
                .disk()
                .is_none()
        );

        // Simulate seq 1 preempting in Recompute mode after reaching the reply
        // retention threshold: RAM entry flips to Ordinary WITHOUT enqueueing
        // write-behind (`disk().is_none()`).
        assert!(inner.dflash2_states.store.reuse(cp48_id, false));
        assert!(
            !inner
                .dflash2_states
                .store
                .get(cp48_id)
                .unwrap()
                .checkpoint()
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(cp48_id)
                .unwrap()
                .disk()
                .is_none()
        );
        HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 1);
        HybridSchedulerBackend::release_scheduled_cache(&mut inner, 1)?;

        // Now seq 2 finishes at the shared boundary 48: `was_checkpoint` is
        // already `false`, yet finalize MUST still enqueue SSD write-behind
        // idempotently so `close_cache` persists `cp48` to SSD!
        HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 2);
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
        mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
        assert!(
            close_cache(&mut inner, Instant::now() + Duration::from_secs(30)),
            "close_cache must flush shared turn-end anchor to SSD"
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(cp48_id)
                .and_then(|e| e.disk())
                .is_some_and(|d| d.landed),
            "cp48 must land on SSD even when peer preemption promoted RAM first"
        );
    }

    // Reopen persistent SSD tier on a fresh model and verify `cp48` adopts as Ordinary.
    let tier = tier.reopen(TAG, 1 << 30);
    let mut inner2 = scheduled_dflash2_inner(seed, 1024, 128, 1.4, Some(&tier))?;
    assert!(adopt_all(&mut inner2) >= 1);
    let adopted = entry_id_for(&inner2, &prompt)
        .expect("shared checkpoint must survive SSD restart after peer preemption");
    assert!(
        !inner2
            .dflash2_states
            .store
            .get(adopted)
            .unwrap()
            .checkpoint(),
        "adopted anchor must be Ordinary"
    );
    Ok(())
}

/// If Lane 1 promotes a RAM-only reply checkpoint to `Ordinary` (as Recompute
/// preemption does without write-behind) BEFORE Lane 2 reaches that same
/// boundary and deduplicates it, Lane 2's `seq_decode_anchors` STILL tracks
/// the already-`Ordinary` entry so `scheduled_turn_closed` ->
/// `finalize_paged_turn` enqueues SSD write-behind and cold restart restores
/// the anchor.
#[test]
fn scheduled_dflash2_dedup_after_peer_preemption_still_persists_to_ssd() -> Result<()> {
    if skip("scheduled_dflash2_dedup_after_peer_preemption_still_persists_to_ssd") {
        return Ok(());
    }
    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    const TAG: &str = "qwen35-sched-dedup-after-preempt-ssd";
    let seed = 0x5D14_0014;
    let tier = persistent_test_tier(TAG, 1 << 30);

    let mut prompt = make_body(46, 5, 3);
    prompt.extend([2, 3]);
    assert_eq!(prompt.len(), 48);

    {
        let mut inner = scheduled_dflash2_inner(seed, 1024, 128, 1.4, Some(&tier))?;
        inner.dflash2_states.generation_suffix = Some(Arc::from([2u32, 3u32].as_slice()));

        // Lane 1 publishes rolling checkpoint `cp48` at row 48, then simulates
        // Recompute preemption promoting `cp48` to RAM-only `Ordinary` (no
        // write-behind, `disk().is_none()`) BEFORE Lane 2 ever reaches row 48!
        HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, 1)?;
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 1)?;
        let prefix1 = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            &mut inner,
            &prompt,
            true,
            16,
            &[],
            0,
        )?;
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            &mut inner, 1, 0
        )?);
        let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
            &mut inner,
            1,
            &prompt,
            &prefix1,
            0,
            prompt.len(),
            Stream::generation(),
            true,
        )?;
        let cp48_id = entry_id_for(&inner, &prompt).expect("cp48 published by Lane 1");
        assert!(inner.dflash2_states.store.reuse(cp48_id, false));
        assert!(
            !inner
                .dflash2_states
                .store
                .get(cp48_id)
                .unwrap()
                .checkpoint()
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(cp48_id)
                .unwrap()
                .disk()
                .is_none()
        );
        HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 1);
        HybridSchedulerBackend::release_scheduled_cache(&mut inner, 1)?;

        // Lane 2 prefills the 44-token prefix (`prompt_replay = 32`), then
        // decodes across block 48 (tokens `44..48 == prompt[44..48]`),
        // deduplicating the already-`Ordinary` `cp48_id`!
        let prompt_44 = prompt[..44].to_vec();
        HybridSchedulerBackend::activate_scheduled_recurrent(&mut inner, 2)?;
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
        let prefix2 = mlx_core::engine::backend::PagedBackend::prime_prefix_state(
            &mut inner,
            &prompt_44,
            true,
            16,
            &[],
            0,
        )?;
        let cached2 = prefix2.effective_cached_prefix_len();
        assert!(HybridSchedulerBackend::begin_scheduled_speculation(
            &mut inner,
            2,
            cached2 as u32
        )?);
        let _ = HybridSchedulerBackend::run_scheduled_prefill_slice(
            &mut inner,
            2,
            &prompt_44,
            &prefix2,
            cached2,
            prompt_44.len(),
            Stream::generation(),
            true,
        )?;
        let mut row2_tokens = prompt[44..48].to_vec();
        row2_tokens.extend(make_body(4, 7, 2));
        assert!(HybridSchedulerBackend::reserve_scheduled_speculation(
            &mut inner, 2, 8
        )?);
        let _ = HybridSchedulerBackend::run_scheduled_verify(
            &mut inner,
            &[mlx_core::engine::hybrid_scheduler::ScheduledVerifyRow {
                seq_id: 2,
                first_position: 44,
                tokens: row2_tokens,
                speculative: true,
            }],
        )?;
        let commits = HybridSchedulerBackend::commit_scheduled_verify(
            &mut inner,
            &[mlx_core::engine::hybrid_scheduler::ScheduledVerifyCommit { seq_id: 2, keep: 6 }],
        )?;
        commits.into_iter().next().unwrap()?;

        // `latest_checkpoint` is None because `cp48_id` was already Ordinary,
        // while `seq_decode_anchors[2]` records `(cp48_id, publication)`!
        assert!(
            inner
                .dflash2_states
                .turns
                .get(&2)
                .and_then(|t| t.latest_checkpoint)
                .is_none()
        );
        assert_eq!(
            inner
                .dflash2_states
                .seq_decode_anchors
                .get(&2)
                .map(|&(id, _)| id),
            Some(cp48_id),
            "dedup against already-Ordinary entry must record seq_decode_anchors"
        );

        // Close & finalize Lane 2: MUST hand off `cp48_id` and enqueue SSD
        // write-behind so `close_cache` persists it to SSD!
        HybridSchedulerBackend::scheduled_turn_closed(&mut inner, 2);
        HybridSchedulerBackend::activate_paged_seq(&mut inner, 2)?;
        mlx_core::engine::backend::PagedBackend::finalize_paged_turn(&mut inner, true, 0);
        assert!(
            close_cache(&mut inner, Instant::now() + Duration::from_secs(30)),
            "close_cache must persist deduped Ordinary anchor to SSD"
        );
        assert!(
            inner
                .dflash2_states
                .store
                .get(cp48_id)
                .and_then(|e| e.disk())
                .is_some_and(|d| d.landed),
            "cp48 must land on SSD after Lane 2 finalizes"
        );
        assert_clean_turn_end(&inner, "dedup after peer preemption");
    }

    let tier = tier.reopen(TAG, 1 << 30);
    let mut inner2 = scheduled_dflash2_inner(seed, 1024, 128, 1.4, Some(&tier))?;
    assert!(adopt_all(&mut inner2) >= 1);
    let adopted = entry_id_for(&inner2, &prompt)
        .expect("deduped anchor must survive SSD restart after peer preemption");
    assert!(
        !inner2
            .dflash2_states
            .store
            .get(adopted)
            .unwrap()
            .checkpoint(),
        "reopened anchor must adopt as Ordinary"
    );
    Ok(())
}

/// Finding 1 (cold-restart split-BPE regression): Using a REAL ByteLevel BPE
/// tokenizer with merge `("x", "x") -> "xx"` and structured `ChatMessage`s:
/// - Turn 1 on scheduled DFlash2 greedily emits split `[id("x"), id("x"), ...]`
///   and persists the full `prompt + reply` turn-end anchor to SSD via `close_cache`.
/// - After reopening a brand-new model + fresh tokenizer (`adopt_all`), standard
///   BPE without adopted history would merge every `"xx"` pair and miss the
///   turn-end SSD anchor.
/// - Because `adopt_all` seeds `TurnTokenHistory`, Turn 2 rendered from
///   structured `ChatMessage`s preserves the exact split `[id("x"), id("x"), ...]`
///   tokens and hits the full `prompt + reply` SSD turn-end anchor!
#[test]
fn scheduled_dflash2_cold_restart_recovers_split_bpe_turn_end_anchor_from_chat_messages()
-> Result<()> {
    if skip("scheduled_dflash2_cold_restart_recovers_split_bpe_turn_end_anchor_from_chat_messages")
    {
        return Ok(());
    }
    use tokenizers::AddedToken;
    use tokenizers::decoders::fuse::Fuse;

    let _plan = SmallPlanGuard::new();
    let _ctx = StreamContext::new(Stream::generation());
    const TAG: &str = "qwen35-sched-turn-end-cold-restart-bpe";
    // Compact ChatML template over the 16-token BPE fixture vocabulary so
    // `vocab_size == VOCAB (16)` matches `tiny_dflash_inner_with_config`.
    const CHATML_TEMPLATE: &str = "{%- for message in messages -%}\
<|im_start|>{%- if message.role == 'user' -%}a{%- else -%}b{%- endif -%}\n\
{{ message.content }}<|im_end|>\n\
{%- endfor -%}\
{%- if add_generation_prompt -%}<|im_start|>b\n{%- endif -%}";

    let build_real_bpe_tokenizer = || -> (Arc<mlx_core::tokenizer::Qwen3Tokenizer>, u32, u32) {
        let model: tokenizers::models::bpe::BPE = serde_json::from_str(
            &serde_json::json!({
                "type": "BPE",
                "vocab": {
                    "a": 0, "b": 1, "c": 2, "d": 3,
                    "e": 4, "f": 5, "g": 6, "h": 7,
                    " ": 8, "\n": 9, "xx": 10, "x": 11
                },
                "merges": [["x", "x"]]
            })
            .to_string(),
        )
        .expect("build BPE model");
        let mut raw = tokenizers::Tokenizer::new(model);
        raw.with_decoder(Some(Fuse::new()));
        raw.add_special_tokens([
            AddedToken::from("<|im_start|>", true),
            AddedToken::from("<|im_end|>", true),
            AddedToken::from("<think>", true),
            AddedToken::from("</think>", true),
        ])
        .expect("add special tokens");
        assert_eq!(raw.get_vocab_size(true) as u32, VOCAB);
        let tok = mlx_core::tokenizer::Qwen3Tokenizer::from_tokenizer(
            raw,
            Some(CHATML_TEMPLATE.to_string()),
        )
        .expect("wrap Qwen3Tokenizer");
        (Arc::new(tok), 11u32, 10u32)
    };

    let (tok1, id_x, id_xx) = build_real_bpe_tokenizer();
    // Sanity check: standard BPE merges "xxxx" into [id_xx, id_xx], NOT [id_x; 4].
    assert_eq!(tok1.encode_sync("xxxx", Some(false))?, vec![id_xx, id_xx]);
    assert_eq!(tok1.decode_sync(&[id_x, id_x, id_x, id_x], false)?, "xxxx");

    let seed = 0x5D02_00A1;
    let build_bpe_inner = |tier: &TestTier,
                           tok: Arc<mlx_core::tokenizer::Qwen3Tokenizer>|
     -> Result<Qwen35Inner> {
        let mut inner = tiny_dflash_inner_with_config(seed, |cfg| {
            cfg.linear_key_head_dim = 128;
            cfg.linear_value_head_dim = 128;
            cfg.max_position_embeddings = 1024;
        });
        inner.dflash2.as_mut().expect("draft").config.sliding_window = 32;
        // Strongly bias `id_x` so greedy generation deterministically emits
        // split `[id_x, id_x, id_x, ...]` tokens whose decoded text `"xxxx..."`
        // standard BPE would merge into `[id_xx, id_xx, ...]`.
        let mut lift = vec![0.0f32; VOCAB as usize];
        lift[id_x as usize] = 12.0;
        let bias = MxArray::from_float32(&lift, &[i64::from(VOCAB)])?.astype(DType::BFloat16)?;
        match inner.lm_head.as_mut() {
            Some(LinearProj::Standard(head)) => head.set_bias(Some(&bias))?,
            _ => return Err(Error::from_reason("fixture head is not standard linear")),
        }
        install_pool(&mut inner, 128, 128, passing_probe())?;
        let win = window(&inner);
        attach_tier(
            &mut inner.dflash2_states,
            &inner.config,
            inner.paged_adapter.as_ref().expect("pool"),
            tier,
            win.nbytes(),
            win.slots(),
        );
        inner.paged_adapter.as_mut().expect("pool").set_cold_tier(
            mlx_core::models::qwen3_5::dflash2_state::disk::state_context(&tier.tier),
        );
        inner.set_tokenizer(tok);
        inner.grant_scheduled_lanes(2);
        let io = FakeIo::new(
            stats(0),
            host(32 * G, mlx_core::engine::governor::host::Pressure::Normal),
        );
        let governor: &'static Governor = Box::leak(Box::new(Governor::new(io)));
        inner.memory_registration = Some(
            governor
                .register_model(model(16 * G, 0))
                .map_err(Error::from_reason)?,
        );
        Ok(inner)
    };

    let make_msg = |role: &str, content: &str| -> mlx_core::tokenizer::ChatMessage {
        serde_json::from_value(serde_json::json!({ "role": role, "content": content }))
            .expect("build ChatMessage")
    };
    let make_chat_cmd =
        |owner: &str, messages: Vec<mlx_core::tokenizer::ChatMessage>, max_new_tokens: i32| {
            let (reply, result) = tokio::sync::oneshot::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let cmd = ChatCmd::SessionStart {
                messages,
                config: ChatConfig {
                    max_new_tokens: Some(max_new_tokens),
                    temperature: Some(0.0),
                    enable_mtp: Some(true),
                    report_performance: Some(true),
                    reuse_cache: Some(true),
                    max_consecutive_tokens: Some(0),
                    max_ngram_repeats: Some(0),
                    reasoning_effort: Some("none".to_string()),
                    cache_owner_id: Some(owner.to_string()),
                    cache_salt: Some("cold-restart-bpe-tenant".to_string()),
                    ..Default::default()
                },
                reply,
                cancelled: Arc::clone(&cancelled),
            };
            (cmd, result, cancelled)
        };

    let tier = persistent_test_tier(TAG, 1 << 30);
    let user1 = "abcdefgh ".repeat(10);
    let user2 = "defgh abcdefgh ".to_string();
    let turn1_text: String;
    let prompt1_len: usize;
    let history1: Vec<u32>;
    let expected_depth: usize;
    let salt_u64 = mlx_core::engine::params::cache_salt(Some("cold-restart-bpe-tenant"));
    {
        let inner = build_bpe_inner(&tier, tok1)?;
        let mut state = scheduler_on(inner)?;
        let cmd1 = make_chat_cmd("bpe-owner-1", vec![make_msg("user", &user1)], 40);
        let (mut results1, saw_lane1) = drive_commands(&mut state, vec![cmd1], |_, _| {})?;
        let turn1 = results1.remove(0)?;
        assert!(saw_lane1, "Turn 1 must run on scheduled DFlash2 lane");
        assert_clean_turn_end(&state.inner, "BPE cold-restart Turn 1");
        turn1_text = turn1.text.clone();
        assert_eq!(
            turn1_text,
            "x".repeat(40),
            "Turn 1 must generate 40 split 'x' tokens"
        );

        let seq1 = state.owner_sequences["bpe-owner-1"];
        history1 = state
            .inner
            .paged_adapter
            .as_ref()
            .expect("pool")
            .request_tokens_for(seq1)
            .expect("Turn 1 live tokens")
            .to_vec();
        let rendered_prompt1 = state
            .inner
            .tokenizer
            .as_ref()
            .unwrap()
            .apply_chat_template_with_config(
                &[make_msg("user", &user1)],
                true,
                &ChatConfig {
                    cache_salt: Some("cold-restart-bpe-tenant".to_string()),
                    ..Default::default()
                },
                false,
            )?;
        prompt1_len = rendered_prompt1.len();
        assert!(
            prompt1_len >= 64,
            "prompt1_len={prompt1_len} must exceed 64"
        );
        assert!(
            history1.starts_with(&rendered_prompt1) && history1.len() > prompt1_len + 30,
            "Turn 1 KV history must extend prompt1 ({prompt1_len}) with generated reply (got {})",
            history1.len()
        );
        assert!(
            history1[prompt1_len..].iter().all(|&t| t == id_x),
            "Turn 1 KV history must hold split id_x tokens (not merged id_xx)"
        );
        expected_depth = (history1.len() / 16) * 16;
        assert!(
            expected_depth > prompt1_len + 16,
            "turn-end depth {expected_depth} must extend well into the generated reply past {prompt1_len}"
        );
        let end_id = state
            .inner
            .dflash2_states
            .store
            .locate(Lineage::text(&history1[..expected_depth], salt_u64))
            .1
            .expect("turn-end Ordinary state must exist before close_cache");
        assert!(
            !state
                .inner
                .dflash2_states
                .store
                .get(end_id)
                .unwrap()
                .checkpoint()
        );
        assert!(
            close_cache(&mut state.inner, Instant::now() + Duration::from_secs(30)),
            "close_cache must flush BPE turn-end anchor to SSD"
        );
    }

    // Prove that WITHOUT adopted history seeding, a brand-new tokenizer rendering
    // Turn 2's structured ChatMessages merges "xx" into `id_xx` and diverges
    // immediately at `prompt1_len` (missing the turn-end SSD anchor).
    let turn2_msgs = vec![
        make_msg("user", &user1),
        make_msg("assistant", &turn1_text),
        make_msg("user", &user2),
    ];
    {
        let (unseeded_tok, _, _) = build_real_bpe_tokenizer();
        let cold_rendered = unseeded_tok.apply_chat_template_with_config(
            &turn2_msgs,
            true,
            &ChatConfig {
                cache_salt: Some("cold-restart-bpe-tenant".to_string()),
                ..Default::default()
            },
            true,
        )?;
        assert!(
            !cold_rendered.starts_with(&history1[..expected_depth]),
            "without adopted history seeding, standard BPE merges 'xx' and breaks exact lineage match"
        );
        assert!(cold_rendered.contains(&id_xx));
    }

    // Cold restart: brand-new model + brand-new tokenizer (empty TurnTokenHistory)
    // against the SAME persistent SSD tier; `adopt_all` must seed TurnTokenHistory!
    let tier = tier.reopen(TAG, 1 << 30);
    let (tok2, _, _) = build_real_bpe_tokenizer();
    let mut inner2 = build_bpe_inner(&tier, Arc::clone(&tok2))?;
    let adopted = adopt_all(&mut inner2);
    assert!(
        adopted >= 1,
        "cold restart must adopt the persisted BPE turn-end anchor (got {adopted})"
    );
    assert!(
        tok2.seeded_jinja_len_for_test() >= 1,
        "adopt_all must lazily seed adopted non-checkpoint anchor into fresh tokenizer"
    );
    assert_eq!(
        tok2.jinja_entries_len_for_test(),
        0,
        "adopt_all must not eagerly decode full prompts at startup"
    );

    AWAIT_READERS.with(|a| a.set(true));
    let mut state2 = scheduler_on(inner2)?;
    let cmd2 = make_chat_cmd("bpe-owner-2-fresh", turn2_msgs, 8);
    let (mut results2, saw_lane2) = drive_commands(&mut state2, vec![cmd2], |_, _| {})?;
    let turn2 = results2.remove(0)?;
    assert!(
        saw_lane2,
        "SSD-resumed Turn 2 must run on scheduled DFlash2 lane"
    );
    assert_eq!(
        turn2.cached_tokens as usize, expected_depth,
        "cold-restart Turn 2 from structured ChatMessages MUST hit full prompt+reply SSD turn-end anchor ({expected_depth}), not fall back to shallower prefix ({prompt1_len})"
    );
    assert_clean_turn_end(&state2.inner, "BPE cold-restart Turn 2");
    Ok(())
}
