use std::sync::Arc;

use mlx_core::array::MxArray;
use mlx_core::engine::backend::{
    ChatBackend, DsparkBackend, DsparkStepper, TurnOutput, WholeTurnArgs,
};
use mlx_core::engine::plan::{
    DecoderPlan, MediaCapabilities, MediaInputs, SpeculativeKind, TurnPlan,
};
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::gemma4::assistant::AssistantDraftModel;
use mlx_core::models::gemma4::assistant_decode::{AssistantTurnState, PREFILL_CANCELLED_REASON};
use mlx_core::models::gemma4::dspark::DsparkContextCache;
use mlx_core::models::gemma4::dspark_decode::tests::{
    CancelAfterSink, run_tiny_flat_draft_turn, tiny_assistant_config,
    tiny_inner_with_assistant_draft, tiny_inner_with_draft, tiny_qwen_tokenizer,
    tiny_target_config, tiny_target_config_with_window, tiny_turn_config,
};
use mlx_core::models::gemma4::dspark_decode::{
    DsparkTurnState, Gemma4DraftStepper, Gemma4DraftTurnState,
};
use mlx_core::models::gemma4::model::{
    AssistantKvSources, Gemma4Draft, Gemma4Inner, dspark_shared_slot_mask,
};
use mlx_core::stream::Stream;

fn to_vec_f32(a: &MxArray) -> Vec<f32> {
    a.eval();
    a.to_float32().expect("array must convert to f32").to_vec()
}

fn greedy_config(mtp_depth: Option<i32>) -> ChatConfig {
    ChatConfig {
        cache_salt: None,
        cache_owner_id: None,
        cache_root_owner_id: None,
        mtp_depth,
        temperature: Some(0.0),
        ..ChatConfig::default()
    }
}

/// Prefill the 4-token tiny prompt, stash the turn state, and return the
/// assistant stepper's enum wrapper (via the REAL `begin_dspark_decode`
/// dispatch).
fn prefilled_assistant_stepper<'a>(
    inner: &'a mut Gemma4Inner,
    block_size: usize,
) -> Gemma4DraftStepper<'a> {
    let tokens: Vec<u32> = vec![0, 1, 2, 3];
    let stream = Stream::generation();
    let (_logits, state) = inner
        .assistant_prefill_with_hidden(&tokens, 0, stream)
        .expect("tiny assistant prefill must succeed");
    assert_eq!(state.next_pos, 4, "prefill must report the prompt length");
    inner.draft_turn_state = Some(Gemma4DraftTurnState::Assistant(state));
    inner
        .begin_dspark_decode(block_size)
        .expect("begin with an assistant stash must succeed")
}

// ── begin_dspark_decode dispatch ───────────────────────────────────

/// The assistant arm of `begin_dspark_decode`: KV sources computed from
/// the target config, shared slots from the mask, cursor from the
/// stash; the stash is consumed; no-stash and BOTH variant-mismatch
/// directions are hard errors.
#[test]
fn begin_dspark_decode_dispatches_assistant() {
    let mut inner = tiny_inner_with_assistant_draft();

    // No stash → hard error naming the missing prefill.
    let err = inner
        .begin_dspark_decode(3)
        .err()
        .expect("begin without a stash must fail");
    assert!(
        err.reason.contains("prepared draft context"),
        "got: {}",
        err.reason
    );

    // Assistant stash → assistant stepper with config-derived routing.
    inner.draft_turn_state = Some(Gemma4DraftTurnState::Assistant(AssistantTurnState {
        h_prev: MxArray::zeros(&[1, 1, 8], None).expect("zeros"),
        next_pos: 7,
    }));
    {
        let stepper = match inner
            .begin_dspark_decode(3)
            .expect("begin with an assistant stash must succeed")
        {
            Gemma4DraftStepper::Assistant(stepper) => stepper,
            Gemma4DraftStepper::Dspark(_) => {
                panic!("an assistant draft must yield the assistant stepper")
            }
        };
        assert_eq!(
            stepper.kv_sources,
            AssistantKvSources {
                sliding: 2,
                full: 1
            },
            "KV sources must be the last non-shared layer of each type"
        );
        assert_eq!(
            stepper.shared_slots,
            vec![false, false, false, true],
            "mask must come from dspark_shared_slot_mask(config)"
        );
        assert_eq!(stepper.next_pos, 7);
        assert!(stepper.rollback.is_none() && stepper.verify_hidden.is_none());
    }
    assert!(
        inner.draft_turn_state.is_none(),
        "the per-turn stash must be consumed by begin_dspark_decode"
    );

    // Mismatch 1: DSpark stash on an assistant draft.
    inner.draft_turn_state = Some(Gemma4DraftTurnState::Dspark(DsparkTurnState {
        ctx: DsparkContextCache::new(2),
        next_pos: 3,
    }));
    let err = inner
        .begin_dspark_decode(3)
        .err()
        .expect("a DSpark stash on an assistant draft must fail");
    assert!(
        err.reason.contains("DSpark turn state") && err.reason.contains("not the DSpark variant"),
        "got: {}",
        err.reason
    );

    // Mismatch 2: assistant stash on a DSpark draft.
    let mut dspark_inner = tiny_inner_with_draft();
    dspark_inner.draft_turn_state = Some(Gemma4DraftTurnState::Assistant(AssistantTurnState {
        h_prev: MxArray::zeros(&[1, 1, 8], None).expect("zeros"),
        next_pos: 7,
    }));
    let err = dspark_inner
        .begin_dspark_decode(3)
        .err()
        .expect("an assistant stash on a DSpark draft must fail");
    assert!(
        err.reason.contains("assistant turn state")
            && err.reason.contains("not the assistant variant"),
        "got: {}",
        err.reason
    );
}

// ── propose: committed KV, held position, no target mutation ──────

/// After a real tiny prefill, a depth-3 propose returns 3 ids with
/// EMPTY dists at greedy temperature, is deterministic on repeat, and
/// mutates NO target state (cursor and every cache offset unchanged).
#[test]
fn propose_reads_committed_kv_and_holds_position() {
    // Pin MLX's global PRNG so the placeholder weights — and the drafted
    // ids — are identical on every run (the repo's `mlx_seed` pattern).
    unsafe { mlx_sys::mlx_seed(0xA551_0001) };
    let mut inner = tiny_inner_with_assistant_draft();
    let p = ChatBackend::resolve_params(&inner, &greedy_config(Some(3)));

    let offsets_before: Vec<i32>;
    let (prop1_ids, prop2_ids);
    {
        let mut stepper = match prefilled_assistant_stepper(&mut inner, 3) {
            Gemma4DraftStepper::Assistant(stepper) => stepper,
            Gemma4DraftStepper::Dspark(_) => panic!("expected the assistant stepper"),
        };
        offsets_before = stepper
            .inner
            .caches
            .as_ref()
            .expect("caches live after prefill")
            .iter()
            .map(|c| c.get_offset())
            .collect();

        let mut rng = rand::rng();
        let prop1 = stepper
            .propose(3, 3, &p, &mut rng)
            .expect("first propose must succeed");
        assert_eq!(prop1.draft_ids.len(), 3, "depth-3 propose returns 3 ids");
        assert!(
            prop1.draft_dists.is_empty(),
            "greedy-temperature propose must ship empty dists"
        );
        for &id in &prop1.draft_ids {
            assert!((0..16).contains(&id), "drafted id {id} out of tiny vocab");
        }

        let prop2 = stepper
            .propose(3, 3, &p, &mut rng)
            .expect("second propose must succeed");
        assert_eq!(
            prop1.draft_ids, prop2.draft_ids,
            "propose must be deterministic on repeat (it mutates no state)"
        );
        assert_eq!(stepper.next_pos, 4, "propose must not advance the cursor");
        prop1_ids = prop1.draft_ids;
        prop2_ids = prop2.draft_ids;
    }
    assert_eq!(prop1_ids, prop2_ids);

    let offsets_after: Vec<i32> = inner
        .caches
        .as_ref()
        .expect("caches live")
        .iter()
        .map(|c| c.get_offset())
        .collect();
    assert_eq!(
        offsets_before, offsets_after,
        "propose must not touch the target caches"
    );
}

// ── verify + commit: h_prev chaining and cursor advance ───────────

/// Verify anchor+2 then commit keep=2: the cursor advances by 2, h_prev
/// becomes the verify hidden's row keep-1 bitwise, active caches roll
/// back to the kept prefix — and both commit-without-verify and
/// verify-before-commit are hard errors.
#[test]
fn commit_updates_h_prev_and_cursor() {
    unsafe { mlx_sys::mlx_seed(0xA551_0002) };
    let mut inner = tiny_inner_with_assistant_draft();
    {
        let mut stepper = match prefilled_assistant_stepper(&mut inner, 2) {
            Gemma4DraftStepper::Assistant(stepper) => stepper,
            Gemma4DraftStepper::Dspark(_) => panic!("expected the assistant stepper"),
        };

        // Commit without a verify → hard error.
        let err = stepper
            .commit(1, 1)
            .expect_err("commit without a pending verify must fail");
        assert!(
            err.reason.contains("no pending verify rollback"),
            "got: {}",
            err.reason
        );

        // Verify [anchor, d0, d1].
        let out = stepper
            .verify(&[3, 1, 2])
            .expect("3-token verify must succeed");
        assert_eq!(
            out.logits.shape().expect("logits shape").to_vec(),
            vec![1, 3, 16]
        );

        // A second verify before commit → hard error.
        let err = match stepper.verify(&[3, 1, 2]) {
            Ok(_) => panic!("verify before the previous commit must fail"),
            Err(err) => err,
        };
        assert!(
            err.reason.contains("never committed"),
            "got: {}",
            err.reason
        );

        let hidden = stepper
            .verify_hidden
            .as_ref()
            .expect("verify must stash the hidden")
            .clone();
        assert_eq!(
            hidden.shape().expect("hidden shape").to_vec(),
            vec![1, 3, 8]
        );

        stepper.commit(2, 3).expect("commit keep=2 must succeed");
        assert_eq!(
            stepper.next_pos, 6,
            "commit must advance the cursor by keep"
        );
        let expected = hidden.slice_axis(1, 1, 2).expect("slice row keep-1");
        assert_eq!(
            to_vec_f32(&stepper.h_prev),
            to_vec_f32(&expected),
            "h_prev must be the verify hidden at the LAST KEPT slot"
        );
        assert!(
            stepper.rollback.is_none() && stepper.verify_hidden.is_none(),
            "commit must consume the verify stash"
        );
    }

    // Physical rollback: active caches at prompt(4) + keep(2); the
    // KV-shared slot untouched.
    let mask = dspark_shared_slot_mask(&inner.config);
    let caches = inner.caches.as_ref().expect("caches live");
    for (i, cache) in caches.iter().enumerate() {
        let expected = if mask[i] { 0 } else { 6 };
        assert_eq!(
            cache.get_offset(),
            expected,
            "cache {i} offset after commit keep=2"
        );
    }
}

// ── fail-closed error path (whole-turn core) ───────────────────────

/// FAIL-CLOSED regression on the ASSISTANT variant (the port of the
/// DSpark `dspark_paged_turn_error_fails_closed_then_cold_turn_recovers`
/// test): a REAL (unmocked) stepper error AFTER prefill has advanced
/// the target caches must drop the entire warm session, and the very
/// next turn must succeed via the cold path.
///
/// Error injection: sliding_window 2 with the default assistant depth
/// (3) makes the first cycle's 4-row verify block violate
/// `snapshot_before_verify`'s window >= block invariant — the error
/// fires at the verify seam of cycle 1, after
/// `assistant_prefill_with_hidden` appended the whole prompt to every
/// active cache.
#[test]
fn assistant_turn_error_fails_closed_then_cold_turn_recovers() {
    let mut inner = Gemma4Inner::new(tiny_target_config_with_window(2))
        .expect("tiny window-2 Gemma4Inner must construct");
    inner.draft = Some(Gemma4Draft::Assistant(
        AssistantDraftModel::new(tiny_assistant_config()).expect("tiny assistant draft"),
    ));
    let tokenizer = tiny_qwen_tokenizer();
    let tokens: Vec<u32> = vec![0, 1, 2, 3];

    // Turn 1: unset depth resolves to ASSISTANT_DEFAULT_DEPTH (3) →
    // 1+3 verify rows over a 2-token window → hard error mid-turn.
    let err = run_tiny_flat_draft_turn(&mut inner, &tokenizer, &tokens, &tiny_turn_config(None, 8))
        .expect_err("a depth-3 verify block must violate the window-2 rollback invariant");
    assert!(
        err.reason.contains("sliding window") && err.reason.contains("verify block"),
        "expected the snapshot_before_verify window guard, got: {}",
        err.reason
    );
    // Fail CLOSED: nothing warm-reusable may survive the error.
    assert!(inner.caches.is_none(), "caches must be dropped");
    assert!(
        inner.cached_token_history.is_empty(),
        "cached_token_history must be cleared (it never covered the prefilled K/V)"
    );
    assert!(
        inner.draft_turn_state.is_none(),
        "the per-turn draft stash must be cleared"
    );
    assert!(
        !ChatBackend::has_live_session(&inner),
        "the session must not be warm-reusable after a failed turn"
    );
    assert_eq!(
        ChatBackend::verify_cache_prefix(&inner, &tokens, true),
        0,
        "no prefix hit may match against the dropped session"
    );

    // Turn 2: depth 1 → verify blocks of <= 2 rows fit the window; the
    // turn must run cold end-to-end and land fully consistent.
    let res = run_tiny_flat_draft_turn(
        &mut inner,
        &tokenizer,
        &tokens,
        &tiny_turn_config(Some(1), 3),
    )
    .expect("the next turn after fail-closed must succeed via the cold path");
    assert_eq!(res.finish_reason, "length");
    assert_eq!(
        res.cached_tokens, 0,
        "nothing may be warm-reused after fail-closed"
    );
    assert_eq!(res.num_tokens, 3, "budget-3 length exit");

    // Length-exit AR parity (keep-all + materialize): the saved history
    // holds prompt + ALL generated tokens and every ACTIVE cache offset
    // equals the history length.
    let history = inner.cached_token_history.clone();
    assert_eq!(history.len(), tokens.len() + res.num_tokens as usize);
    assert_eq!(&history[..tokens.len()], &tokens[..]);
    let mask = dspark_shared_slot_mask(&inner.config);
    let caches = inner
        .caches
        .as_ref()
        .expect("live caches after a successful turn");
    for (i, cache) in caches.iter().enumerate() {
        let expected = if mask[i] { 0 } else { history.len() as i32 };
        assert_eq!(
            cache.get_offset(),
            expected,
            "cache {i} offset must equal the saved history length \
             (length-exit materialize; shared slots stay unwritten)"
        );
    }
}

// ── streaming cancellation (whole-turn) ────────────────────────────

/// WHOLE-TURN streaming cancellation through `flat_draft_chat_turn` on the
/// ASSISTANT variant (mechanical port of the DSpark
/// `dspark_streaming_cancel_whole_turn_state_consistent` test): a
/// cancel raised from the chunk sink must terminate the stream promptly
/// ("cancelled", bounded block-granular overrun — never running on to
/// the budget) and leave the cached session state consistent (AR-parity
/// drop-last: the final emitted token is persisted in NEITHER the
/// history NOR the caches; offsets equal the history), with the next
/// turn running normally.
#[test]
fn assistant_streaming_cancel_whole_turn_state_consistent() {
    // Placeholder weights come from MLX's global PRNG; pin it so the
    // token stream — and with it the chunk/flip timing the `n` bound
    // below asserts on — is identical on every run.
    unsafe { mlx_sys::mlx_seed(0xA551_0003) };
    let mut inner =
        Gemma4Inner::new(tiny_target_config()).expect("tiny Gemma4Inner must construct");
    inner.draft = Some(Gemma4Draft::Assistant(
        AssistantDraftModel::new(tiny_assistant_config()).expect("tiny assistant draft"),
    ));
    let tokenizer = tiny_qwen_tokenizer();
    let tokens: Vec<u32> = vec![0, 1, 2, 3];
    // Budget 12 with a flip after 2 chunks: a broken cancel would run to
    // the length exit and emit ~12 chunks.
    let mut config = tiny_turn_config(Some(1), 12);
    config.include_reasoning = Some(true);
    config.reasoning_effort = Some("high".to_string());

    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sink = CancelAfterSink {
        chunks: std::sync::Mutex::new(Vec::new()),
        cancelled: Arc::clone(&cancelled),
        flip_after: 2,
    };
    let p = ChatBackend::resolve_params(&inner, &config);
    let thinking = ChatBackend::thinking_setup(&inner, &config);
    let mut args = WholeTurnArgs {
        tokens: &tokens,
        tokenizer: &tokenizer,
        eos_id: 999,
        config: &config,
        params: &p,
        thinking,
        plan: TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: false,
            decoder: DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        },
        sink: Some(&sink),
        cancelled: Some(&cancelled),
        media: MediaInputs {
            images: &[],
            audio: &[],
        },
    };
    let out = inner
        .flat_draft_chat_turn(&mut args)
        .expect("streaming cancelled turn must complete cleanly");
    assert!(
        matches!(out, TurnOutput::Streamed),
        "streaming turn must return TurnOutput::Streamed"
    );

    let chunks = sink.chunks.into_inner().expect("sink poisoned");
    let terminal = chunks
        .iter()
        .find(|c| c.done)
        .expect("stream must end with a terminal done-chunk");
    assert_eq!(
        terminal.finish_reason.as_deref(),
        Some("cancelled"),
        "sink-raised cancel must finish the turn as cancelled"
    );
    assert_eq!(
        terminal.thinking_enabled,
        Some(true),
        "assistant terminal chunk must report effective template thinking provenance"
    );
    let n = terminal.num_tokens.expect("terminal must carry num_tokens") as usize;
    assert!(
        (1..=5).contains(&n),
        "cancel must stop within one depth-1 cycle of the flip \
         (seed + <= 2 cycles of <= 2 tokens), got {n} generated tokens"
    );

    // AR-parity cancelled save: the final emitted token is dropped from
    // the history AND was never committed to the caches.
    let history = inner.cached_token_history.clone();
    assert_eq!(
        history.len(),
        tokens.len() + n - 1,
        "cancelled turn must persist prompt + generated minus the final token"
    );
    assert_eq!(&history[..tokens.len()], &tokens[..]);
    let mask = dspark_shared_slot_mask(&inner.config);
    let caches = inner.caches.as_ref().expect("live caches after the turn");
    for (i, cache) in caches.iter().enumerate() {
        let expected = if mask[i] { 0 } else { history.len() as i32 };
        assert_eq!(
            cache.get_offset(),
            expected,
            "cache {i} offset must equal the saved history length after a cancel"
        );
    }
    assert!(
        ChatBackend::has_live_session(&inner),
        "a cleanly cancelled turn leaves a warm-reusable session (AR parity)"
    );

    // The next turn runs normally (fresh prompt: the longer saved
    // history is a prefix-miss, so it takes the cold path).
    let res = run_tiny_flat_draft_turn(
        &mut inner,
        &tokenizer,
        &tokens,
        &tiny_turn_config(Some(1), 3),
    )
    .expect("the turn after a cancelled stream must succeed");
    assert_eq!(res.finish_reason, "length");
    assert_eq!(res.num_tokens, 3);
}

/// A cancel raised before the prefill keeps the live session: no reset
/// and no prefill chunk.
#[test]
fn cancel_before_prefill_keeps_the_session_and_runs_no_chunk() {
    let mut inner = tiny_inner_with_assistant_draft();
    ChatBackend::set_turn_cancel_flag(
        &mut inner,
        Some(Arc::new(std::sync::atomic::AtomicBool::new(true))),
    );
    let tokens: Vec<u32> = vec![0, 1, 2, 3];

    let err = inner
        .assistant_prefill_with_hidden(&tokens, 0, Stream::generation())
        .err()
        .expect("a cancelled prefill must not run its first chunk");
    assert_eq!(err.reason, PREFILL_CANCELLED_REASON);
    let caches = inner.caches.as_ref().expect("prefill initializes caches");
    assert!(caches.iter().all(|cache| cache.get_offset() == 0));

    inner.cached_token_history = vec![9, 9, 9];
    let err = run_tiny_flat_draft_turn(
        &mut inner,
        &tiny_qwen_tokenizer(),
        &tokens,
        &tiny_turn_config(Some(1), 1),
    )
    .expect_err("a turn cancelled before its prefill must not complete");
    assert_eq!(err.reason, PREFILL_CANCELLED_REASON);
    assert_eq!(inner.cached_token_history, [9, 9, 9], "no reset");
    let caches = inner.caches.as_ref().expect("caches survive");
    assert!(caches.iter().all(|cache| cache.get_offset() == 0));
}
