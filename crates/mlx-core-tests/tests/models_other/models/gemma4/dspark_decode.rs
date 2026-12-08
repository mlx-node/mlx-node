use std::sync::Arc;

use mlx_core::engine::backend::{
    ChatBackend, DsparkBackend, DsparkStepper, PagedBackend, PagedPrefix, TurnOutput,
};
use mlx_core::engine::dspark_turn::PagedDsparkBackend;
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::gemma4::dspark::{DsparkContextCache, DsparkDraftModel};
use mlx_core::models::gemma4::dspark_decode::tests::{
    CancelAfterSink, chat_config, committed_paged_tokens, paged_free_blocks,
    run_tiny_paged_ar_turn, run_tiny_paged_draft_turn, run_tiny_paged_turn,
    seeded_tiny_paged_inner_with_draft, tiny_assistant_config, tiny_draft_config,
    tiny_draft_config_value, tiny_inner_with_assistant_draft, tiny_inner_with_draft,
    tiny_paged_inner_with_draft, tiny_qwen_tokenizer, tiny_target_config, tiny_turn_config,
};
use mlx_core::models::gemma4::dspark_decode::{
    DsparkTurnState, Gemma4DraftStepper, Gemma4DraftTurnState, dspark_confidence_threshold_from_env,
};
use mlx_core::models::gemma4::model::{Gemma4Draft, Gemma4Inner, dspark_shared_slot_mask};
use mlx_core::stream::Stream;

// ── resolve_params depth override ──────────────────────────────────

/// With a draft loaded, an UNSET `mtpDepth` resolves to the draft's
/// block_size (full blocks), bypassing the engine's default of 1.
#[test]
fn resolve_params_unset_depth_defaults_to_block_size() {
    let inner = tiny_inner_with_draft();
    let p = ChatBackend::resolve_params(&inner, &chat_config(None));
    assert_eq!(p.mtp_depth, 3, "unset depth must resolve to block_size");
    assert!(
        p.mtp_adaptive_depth,
        "an entirely unset DSpark config must enable measured AR fallback"
    );
}

/// An explicit depth is clamped to `[1, block_size]` from the RAW
/// config value — the engine's central [1, 5] clamp must not cap a
/// block_size wider than 5 (the real checkpoint's block_size is 7),
/// and nonpositive values clamp up to 1 without wrapping.
#[test]
fn resolve_params_explicit_depth_clamps_to_block_size() {
    let inner = tiny_inner_with_draft();
    for (requested, expected) in [(1, 1), (2, 2), (3, 3), (99, 3), (0, 1), (-7, 1)] {
        let p = ChatBackend::resolve_params(&inner, &chat_config(Some(requested)));
        assert_eq!(
            p.mtp_depth, expected,
            "mtpDepth={requested} must resolve to {expected}"
        );
        assert!(
            !p.mtp_adaptive_depth,
            "an explicit mtpDepth pins DSpark unless adaptive mode is also explicit"
        );
    }
}

#[test]
fn resolve_params_dspark_explicit_adaptive_override_wins() {
    let inner = tiny_inner_with_draft();

    let mut disabled = chat_config(None);
    disabled.mtp_adaptive_depth = Some(false);
    let p = ChatBackend::resolve_params(&inner, &disabled);
    assert!(!p.mtp_adaptive_depth);
    assert_eq!(p.mtp_depth, 3);

    let mut enabled_with_cap = chat_config(Some(2));
    enabled_with_cap.mtp_adaptive_depth = Some(true);
    let p = ChatBackend::resolve_params(&inner, &enabled_with_cap);
    assert!(p.mtp_adaptive_depth);
    assert_eq!(p.mtp_depth, 2);
}

/// Without a draft model the family override is inert: the engine's
/// central [1, 5] clamp is untouched.
#[test]
fn resolve_params_without_draft_keeps_engine_clamp() {
    let inner = Gemma4Inner::new(tiny_target_config()).expect("tiny inner");
    let p = ChatBackend::resolve_params(&inner, &chat_config(None));
    assert_eq!(p.mtp_depth, 1);
    let p = ChatBackend::resolve_params(&inner, &chat_config(Some(99)));
    assert_eq!(p.mtp_depth, 5, "engine clamp caps at 5 without a draft");
}

/// The tiny assistant fixture must be a VALID pair with the tiny target
/// — the assistant decode tests build on that geometry match.
#[test]
fn tiny_assistant_fixture_validates_against_tiny_target() {
    tiny_assistant_config()
        .validate(&tiny_target_config())
        .expect("tiny assistant draft must validate against the tiny target");
}

/// With an ASSISTANT draft loaded, an unset `mtpDepth` resolves to
/// `ASSISTANT_DEFAULT_DEPTH` (no checkpoint-pinned block size).
#[test]
fn resolve_params_assistant_unset_depth_defaults() {
    let inner = tiny_inner_with_assistant_draft();
    let p = ChatBackend::resolve_params(&inner, &chat_config(None));
    assert_eq!(
        p.mtp_depth,
        mlx_core::models::gemma4::assistant::ASSISTANT_DEFAULT_DEPTH,
        "unset depth must resolve to the assistant default (3)"
    );
    assert_eq!(p.mtp_depth, 3);
}

/// An explicit assistant depth is clamped to `[1, ASSISTANT_MAX_DEPTH]`
/// from the RAW config value — wider than the engine's central [1, 5]
/// clamp, and nonpositive values clamp up to 1 without wrapping.
#[test]
fn resolve_params_assistant_explicit_depth_clamps() {
    let inner = tiny_inner_with_assistant_draft();
    for (requested, expected) in [(1, 1), (8, 8), (99, 8), (0, 1), (-7, 1)] {
        let p = ChatBackend::resolve_params(&inner, &chat_config(Some(requested)));
        assert_eq!(
            p.mtp_depth, expected,
            "mtpDepth={requested} must resolve to {expected}"
        );
    }
}

// ── begin_dspark_decode plumbing ───────────────────────────────────

/// The stepper derives its paged routing from the target config and its
/// layer ids from the draft's `target_layer_ids`, adopts the model's
/// active paged sequence, and starts with no open cycle; the per-turn
/// context stash is TAKEN (single use), and calling begin without a
/// stash is a hard error.
#[test]
fn begin_dspark_decode_takes_stash_and_derives_paged_state() {
    let Some(mut inner) = tiny_paged_inner_with_draft() else {
        eprintln!("skipping: this build cannot back the paged KV pools");
        return;
    };
    let num_draft_layers = inner
        .dspark_draft()
        .map(|d| d.num_layers())
        .expect("draft loaded");
    let num_target_layers = inner.config.num_hidden_layers as usize;
    inner.set_active_paged_owner(5);
    assert!(
        inner.begin_dspark_decode(3).is_err(),
        "begin without a prepared draft context must be a hard error"
    );

    inner.draft_turn_state = Some(Gemma4DraftTurnState::Dspark(DsparkTurnState {
        ctx: DsparkContextCache::new(num_draft_layers),
        next_pos: 7,
    }));
    {
        let stepper = match inner
            .begin_dspark_decode(3)
            .expect("begin with a stash must succeed")
        {
            Gemma4DraftStepper::Dspark(stepper) => stepper,
            Gemma4DraftStepper::Assistant(_) => {
                panic!("a DSpark draft must yield the DSpark stepper")
            }
        };
        assert_eq!(stepper.state.layer_ids, vec![0, 2]);
        assert_eq!(
            stepper.state.layer_kinds.len(),
            num_target_layers,
            "the stepper resolves paged routing for every decoder layer once per turn"
        );
        assert_eq!(
            stepper.state.seq_id, 5,
            "the stepper must address the model's active paged sequence"
        );
        assert_eq!(stepper.state.next_pos, 7);
        assert!(!stepper.state.ar_fallback);
        assert!(
            stepper.state.open_cycle.is_none()
                && stepper.state.tapped.is_none()
                && !stepper.state.ar_probe_pending
        );
    }
    assert!(
        inner.draft_turn_state.is_none(),
        "the per-turn stash must be consumed by begin_dspark_decode"
    );
}

/// The paged lane stashes the drafter's whole-prompt context inside
/// `paged_prefill_with_draft_state`, i.e. BEFORE the anchor sample the
/// turn driver runs next — so `abort_paged_turn`, the only error exit
/// from that window, must drop it. `begin_dspark_decode` is its one
/// consumer and is unreachable without a fresh write, so what survives
/// is unreachable residency: one `KVCache` per draft layer over the
/// whole prefilled suffix, freed only by the next paged DSpark turn's
/// own prefill or by unload (`reset_caches_sync` routes to
/// `clear_reuse_state`, which does not cover the field).
///
/// Driven through the REAL production write, not a hand-set field. The
/// `is_some` control is load-bearing: the fail-closed regression below
/// asserts the same `is_none` and passes today only because its
/// injected error fires inside `run_paged_prefill_chunk`, upstream of
/// the stash.
#[test]
fn abort_paged_turn_drops_the_draft_stash() {
    let Some(mut inner) = seeded_tiny_paged_inner_with_draft(0xD1_FA11_0002) else {
        eprintln!("skipping: this build cannot back the paged KV pools");
        return;
    };
    let tokens: Vec<u32> = vec![0, 1, 2, 3];
    let prefix = PagedBackend::prime_prefix_state(&mut inner, &tokens, false, 0, &[], 0)
        .expect("paged prime must succeed on the tiny fixture");
    let suffix = &tokens[prefix.effective_cached_prefix_len()..];
    let _ = PagedDsparkBackend::paged_prefill_with_draft_state(
        &mut inner,
        suffix,
        &prefix,
        Stream::generation(),
    )
    .expect("tapped paged prefill must succeed");
    assert!(
        inner.draft_turn_state.is_some(),
        "ANTI-VACUITY: the paged prefill must have stashed, or the assert below is free"
    );

    PagedBackend::abort_paged_turn(&mut inner);

    assert!(
        inner.draft_turn_state.is_none(),
        "abort_paged_turn is the paged speculative turn's only error exit; a stash it \
         leaves behind is unreachable and unfreeable until the next turn's own prefill"
    );
}

// ── paged speculative gates ────────────────────────────────────────

/// PRIMARY ORACLE: at T=0 the paged DSpark turn must produce exactly the
/// AR turn's tokens, and leave exactly the AR turn's paged rows.
///
/// Both lanes run on identically seeded fixtures, so the only difference
/// is the decoder. The second leg starts with a prompt LONGER than the
/// sliding window, so every verify block lands on already-pruned sliding
/// groups and the committed-basis prune runs between cycles.
///
/// Mutation this catches: committing the whole verify block instead of
/// the accepted prefix (`commit_cycle(.., ticket.rows())`), or settling
/// at the write cursor instead of the committed frontier.
#[test]
fn paged_dspark_matches_paged_ar_at_greedy_temperature() {
    const SEED: u64 = 0x0D1_9A7E_0001;
    let Some(_probe) = seeded_tiny_paged_inner_with_draft(SEED) else {
        eprintln!("skipping: this build cannot back the paged KV pools");
        return;
    };
    let tokenizer = tiny_qwen_tokenizer();
    let window = 8usize;
    let epilogues_abandoned_before = mlx_core::engine::spec_paged::abandoned_spec_turn_epilogues();

    for (label, prompt_len, budget) in [("sub_window", 4usize, 9i32), ("wrapped", 12, 24)] {
        let tokens: Vec<u32> = (0..prompt_len as u32).map(|i| i % 16).collect();
        let config = tiny_turn_config(None, budget);

        let mut ar_inner = seeded_tiny_paged_inner_with_draft(SEED).expect("seeded AR fixture");
        let ar_seq = ar_inner.active_paged_seq;
        let ar = run_tiny_paged_ar_turn(&mut ar_inner, &tokenizer, &tokens, &config)
            .expect("paged AR turn");
        let ar_rows = committed_paged_tokens(&ar_inner, ar_seq);

        let mut spec_inner =
            seeded_tiny_paged_inner_with_draft(SEED).expect("seeded speculative fixture");
        let spec_seq = spec_inner.active_paged_seq;
        let spec = run_tiny_paged_draft_turn(&mut spec_inner, &tokenizer, &tokens, &config)
            .expect("paged DSpark turn");
        let spec_rows = committed_paged_tokens(&spec_inner, spec_seq);

        assert_eq!(spec.raw_text, ar.raw_text, "[{label}] raw_text");
        assert_eq!(spec.num_tokens, ar.num_tokens, "[{label}] token count");
        assert_eq!(
            spec.finish_reason, ar.finish_reason,
            "[{label}] finish_reason"
        );
        assert_eq!(
            spec_inner.cached_token_history, ar_inner.cached_token_history,
            "[{label}] saved history"
        );
        assert_eq!(spec_rows, ar_rows, "[{label}] committed paged rows");
        assert_eq!(
            paged_free_blocks(&spec_inner),
            paged_free_blocks(&ar_inner),
            "[{label}] the post-commit settle must reclaim exactly the blocks the AR \
             lane's per-step settle does"
        );
        assert_eq!(
            spec_rows.as_deref(),
            Some(spec_inner.cached_token_history.as_slice()),
            "[{label}] no drafted row may outlive its cycle"
        );

        let cycles = spec
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0);
        assert!(
            cycles > 0,
            "[{label}] the speculative lane must actually run cycles (silent AR fallback?)"
        );
        assert_eq!(
            mlx_core::engine::spec_paged::abandoned_spec_turn_epilogues(),
            epilogues_abandoned_before,
            "[{label}] a completed speculative turn must discharge its epilogue \
             through SpecTurnEpilogue::finish (L-EPILOGUE)"
        );
        if label == "wrapped" {
            assert!(
                prompt_len > window,
                "the wrapped leg must start past the {window}-token sliding window"
            );
        }
    }
}

/// A LENGTH exit materializes one final row AFTER the last cycle's
/// commit, and that row can be the one whose committed cutoff
/// (`committed - window`) crosses a block boundary. The turn tail must
/// settle it: the per-cycle settles inside `run_dspark_turn` stop at the
/// last COMMIT, so a tail without `end_decode` leaves the retired
/// sliding block held for the rest of the session and skips the
/// cold-rung walk at the turn's real frontier.
///
/// The fixture's discriminating property is asserted, not assumed: the
/// same autoregressive turn one token shorter leaves a DIFFERENT sliding
/// free-block count, which is what makes the final token the one that
/// retires the block.
///
/// Mutation this catches: dropping `end_decode` from
/// `run_paged_dspark_turn`'s tail — the speculative lane then holds one
/// sliding block the autoregressive lane returned.
#[test]
fn paged_dspark_length_exit_settles_the_materialized_final_row() {
    const SEED: u64 = 0x0D1_9A7E_0001;
    const PROMPT_LEN: usize = 4;
    // `PROMPT_LEN + BUDGET == 16 == 2 * paged_block_size`, and the tiny
    // config's sliding window is one block wide, so the final row is
    // exactly the token that moves the committed cutoff onto block 1.
    const BUDGET: i32 = 12;

    let Some(_probe) = seeded_tiny_paged_inner_with_draft(SEED) else {
        eprintln!("skipping: this build cannot back the paged KV pools");
        return;
    };
    let tokenizer = tiny_qwen_tokenizer();
    let tokens: Vec<u32> = (0..PROMPT_LEN as u32).map(|i| i % 16).collect();

    let ar_blocks_at = |budget: i32| {
        let mut inner = seeded_tiny_paged_inner_with_draft(SEED).expect("seeded AR fixture");
        let result = run_tiny_paged_ar_turn(
            &mut inner,
            &tokenizer,
            &tokens,
            &tiny_turn_config(None, budget),
        )
        .expect("paged AR turn");
        (result, paged_free_blocks(&inner))
    };
    let (_, ar_short_blocks) = ar_blocks_at(BUDGET - 1);
    let (ar, ar_blocks) = ar_blocks_at(BUDGET);
    assert_eq!(
        ar.finish_reason, "length",
        "the fixture must exit on length"
    );
    assert_ne!(
        ar_short_blocks, ar_blocks,
        "the fixture is only discriminating if the LAST token is the one that \
         retires a sliding block — one token shorter must leave a different \
         free-block count"
    );

    let mut spec_inner =
        seeded_tiny_paged_inner_with_draft(SEED).expect("seeded speculative fixture");
    let spec_seq = spec_inner.active_paged_seq;
    let spec = run_tiny_paged_draft_turn(
        &mut spec_inner,
        &tokenizer,
        &tokens,
        &tiny_turn_config(None, BUDGET),
    )
    .expect("paged DSpark turn");

    assert_eq!(spec.raw_text, ar.raw_text, "raw_text");
    assert_eq!(spec.finish_reason, ar.finish_reason, "finish_reason");
    assert_eq!(spec.num_tokens, ar.num_tokens, "token count");
    assert_eq!(
        committed_paged_tokens(&spec_inner, spec_seq).map(|rows| rows.len()),
        Some(PROMPT_LEN + spec.num_tokens as usize),
        "a length exit keeps every token, so the final row must be materialized"
    );
    assert!(
        spec.performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "the speculative lane must actually run cycles (silent AR fallback?)"
    );
    assert_eq!(
        paged_free_blocks(&spec_inner),
        ar_blocks,
        "the turn tail must settle the materialized final row: the speculative \
         lane is holding a sliding block the autoregressive lane returned"
    );
}

/// A stop INSIDE a speculative block registers only the tokens the turn
/// emitted: the saved history drops the stop token (AR parity) and the
/// paged rows equal that history exactly — the drafted rows past the cut
/// were retracted by the cycle's commit.
///
/// Mutation this catches: keeping the whole verify block on a stop cut
/// (`keep = 1 + accepted_drafts_k` instead of the clamped count), which
/// leaves rows past the saved history.
#[test]
fn paged_dspark_mid_cycle_stop_registers_only_emitted_tokens() {
    let Some(mut inner) = seeded_tiny_paged_inner_with_draft(0x5709_C107) else {
        eprintln!("skipping: this build cannot back the paged KV pools");
        return;
    };
    let tokenizer = tiny_qwen_tokenizer();
    let tokens: Vec<u32> = vec![0, 1, 2, 3];
    let seq_id = inner.active_paged_seq;

    // Every id in the tiny vocab is a stop token, so the FIRST emitted
    // token ends the turn — the earliest possible mid-block cut.
    let mut config = tiny_turn_config(None, 12);
    config.max_new_tokens = Some(12);
    let out = run_tiny_paged_turn(
        &mut inner, &tokenizer, &tokens, &config, true, 0, None, None,
    )
    .expect("stop-shaped speculative turn");
    let res = match out {
        TurnOutput::Complete(res) => *res,
        TurnOutput::Streamed => panic!("sync turn returned Streamed"),
    };
    assert_eq!(res.finish_reason, "stop", "the fixture must stop early");

    let history = inner.cached_token_history.clone();
    assert_eq!(
        history.len(),
        tokens.len() + res.num_tokens as usize - 1,
        "a stop exit drops the stop token from the saved history (AR parity)"
    );
    assert_eq!(
        committed_paged_tokens(&inner, seq_id).as_deref(),
        Some(history.as_slice()),
        "the committed paged rows must be exactly the saved history — no drafted \
         row past the stop may survive"
    );
}

/// REJECT-ALL: a cycle whose drafted rows are all rejected must leave
/// the paged cache exactly as a cycle that drafted nothing does — same
/// committed rows, same blocks — so no drafted row can reach the
/// settle's cold-rung walk or the sliding prune.
///
/// Both legs reserve the same lookahead, so the only difference is the
/// three rows leg A writes and rolls back.
///
/// Mutation this catches: committing `total_written` instead of `keep`
/// (the rejected rows stay committed), or settling before the rollback
/// (the checkpoint walk sees the write cursor).
#[test]
fn paged_dspark_reject_all_leaves_no_drafted_row_behind() {
    const SEED: u64 = 0x0D19_E7EC;
    const RESERVE_ROWS: usize = 3;

    fn cycle(verify_ids: &[u32]) -> Option<(Vec<u32>, Option<Vec<u32>>)> {
        let mut inner = seeded_tiny_paged_inner_with_draft(SEED)?;
        let tokenizer = tiny_qwen_tokenizer();
        let tokens: Vec<u32> = vec![0, 1, 2, 3];
        run_tiny_paged_draft_turn(&mut inner, &tokenizer, &tokens, &tiny_turn_config(None, 4))
            .expect("warm the sequence with a real speculative turn");
        let seq_id = inner.active_paged_seq;
        let warm = committed_paged_tokens(&inner, seq_id).expect("warm rows");
        let num_draft_layers = inner
            .dspark_draft()
            .map(DsparkDraftModel::num_layers)
            .expect("draft loaded");
        inner.draft_turn_state = Some(Gemma4DraftTurnState::Dspark(DsparkTurnState {
            ctx: DsparkContextCache::new(num_draft_layers),
            next_pos: i32::try_from(warm.len()).expect("warm rows fit i32"),
        }));
        {
            let Gemma4DraftStepper::Dspark(mut stepper) = inner
                .begin_dspark_decode(2)
                .expect("begin a synthetic cycle")
            else {
                panic!("a DSpark draft must yield the DSpark stepper")
            };
            assert!(
                stepper
                    .reserve_cycle_lookahead(RESERVE_ROWS)
                    .expect("reserve lookahead"),
                "the tiny pool must admit {RESERVE_ROWS} lookahead rows"
            );
            stepper.verify(verify_ids).expect("verify block");
            // keep = 1: the anchor's own row only — every drafted row rejected.
            stepper.commit(1, verify_ids.len()).expect("commit");
        }
        let mut expected = warm;
        expected.push(verify_ids[0]);
        let rows = committed_paged_tokens(&inner, seq_id).expect("rows after the cycle");
        assert_eq!(
            rows, expected,
            "only the anchor's row may survive a cycle committed with keep = 1"
        );
        Some((rows, paged_free_blocks(&inner)))
    }

    const ANCHOR: u32 = 5;
    let Some((no_draft_rows, no_draft_blocks)) = cycle(&[ANCHOR]) else {
        eprintln!("skipping: this build cannot back the paged KV pools");
        return;
    };
    let (reject_all_rows, reject_all_blocks) = cycle(&[ANCHOR, 6, 7]).expect("reject-all leg");

    assert_eq!(
        reject_all_rows, no_draft_rows,
        "a reject-all cycle must commit exactly the rows a no-draft cycle commits"
    );
    assert_eq!(
        reject_all_blocks, no_draft_blocks,
        "a reject-all cycle must leave the same blocks a no-draft cycle does"
    );
}

// ── confidence threshold env ───────────────────────────────────────

/// Threshold parsing: unset/invalid → 0.0 (keep-all). NOTE: reads the
/// process env — no parallel test mutates this variable.
#[test]
fn confidence_threshold_env_parsing() {
    // SAFETY: test-local env mutation; no other test in this binary
    // touches MLX_DSPARK_CONFIDENCE_THRESHOLD.
    unsafe { std::env::remove_var("MLX_DSPARK_CONFIDENCE_THRESHOLD") };
    assert_eq!(dspark_confidence_threshold_from_env(), 0.0);
    unsafe { std::env::set_var("MLX_DSPARK_CONFIDENCE_THRESHOLD", "0.25") };
    assert_eq!(dspark_confidence_threshold_from_env(), 0.25);
    unsafe { std::env::set_var("MLX_DSPARK_CONFIDENCE_THRESHOLD", "not-a-number") };
    assert_eq!(dspark_confidence_threshold_from_env(), 0.0);
    unsafe { std::env::remove_var("MLX_DSPARK_CONFIDENCE_THRESHOLD") };
}

// ── fail-closed error path (whole-turn core) ───────────────────────

/// FAIL-CLOSED regression: a REAL (unmocked) error AFTER the prefill has
/// advanced the paged cursor must release the request and drop the whole
/// warm session — history, media keys, per-turn stash — so no later turn
/// can prefix-match into rows the history knows nothing about; and the
/// very next turn must succeed via the cold path.
///
/// Error injection: `target_layer_ids` in DESCENDING order. The tap
/// validator (`validate_paged_tap_layer_ids`) requires strictly
/// ascending decoder indices and rejects the very first tapped chunk —
/// after `record_tokens_all` advanced every group's cursor for it.
#[test]
fn dspark_paged_turn_error_fails_closed_then_cold_turn_recovers() {
    let Some(mut inner) = seeded_tiny_paged_inner_with_draft(0xD1_FA11_0001) else {
        eprintln!("skipping: this build cannot back the paged KV pools");
        return;
    };
    let mut broken = tiny_draft_config_value();
    broken["target_layer_ids"] = serde_json::json!([2, 0]);
    inner.draft = Some(Gemma4Draft::Dspark(
        DsparkDraftModel::new(serde_json::from_value(broken).expect("descending-tap draft config"))
            .expect("tiny draft model"),
    ));
    let tokenizer = tiny_qwen_tokenizer();
    let tokens: Vec<u32> = vec![0, 1, 2, 3];
    let seq_id = inner.active_paged_seq;
    let epilogues_abandoned_before = mlx_core::engine::spec_paged::abandoned_spec_turn_epilogues();

    let err =
        run_tiny_paged_draft_turn(&mut inner, &tokenizer, &tokens, &tiny_turn_config(None, 8))
            .expect_err("descending tap layer ids must be rejected by the paged layer loop");
    assert!(
        err.reason.contains("layer_ids"),
        "expected the paged tap layer-id guard, got: {}",
        err.reason
    );

    assert_eq!(
        mlx_core::engine::spec_paged::abandoned_spec_turn_epilogues(),
        epilogues_abandoned_before,
        "a failed speculative turn must discharge its epilogue through \
         SpecTurnEpilogue::abort, not abandon it (L-EPILOGUE)"
    );

    // Fail CLOSED: nothing warm-reusable may survive the error.
    assert!(
        inner.cached_token_history.is_empty(),
        "cached_token_history must be cleared (it never covered the prefilled rows)"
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
        "no prefix hit may match against the released request"
    );

    // Turn 2 on a sound draft: the turn must run cold end-to-end and land
    // fully consistent.
    inner.draft = Some(Gemma4Draft::Dspark(
        DsparkDraftModel::new(tiny_draft_config()).expect("tiny draft model"),
    ));
    let mut recovery_config = tiny_turn_config(Some(1), 3);
    recovery_config.reasoning_effort = Some("high".to_string());
    let res = run_tiny_paged_draft_turn(&mut inner, &tokenizer, &tokens, &recovery_config)
        .expect("the next turn after fail-closed must succeed via the cold path");
    assert_eq!(res.finish_reason, "length");
    assert!(
        res.thinking_enabled,
        "sync DSpark result must report effective template thinking provenance"
    );
    assert_eq!(
        res.cached_tokens, 0,
        "nothing may be warm-reused after fail-closed"
    );
    assert_eq!(res.num_tokens, 3, "budget-3 length exit");

    // Length-exit AR parity (keep-all + materialize): the saved history
    // holds prompt + ALL generated tokens, and the paged rows ARE that
    // history — no speculative row outlived its cycle.
    let history = inner.cached_token_history.clone();
    assert_eq!(history.len(), tokens.len() + res.num_tokens as usize);
    assert_eq!(&history[..tokens.len()], &tokens[..]);
    assert_eq!(
        committed_paged_tokens(&inner, seq_id).as_deref(),
        Some(history.as_slice()),
        "the committed paged rows must be exactly the saved history"
    );
}

// ── streaming cancellation (whole-turn) ────────────────────────────

/// WHOLE-TURN streaming cancellation through `run_paged_dspark_turn`: a
/// cancel raised from the chunk sink must terminate the stream promptly
/// ("cancelled", bounded block-granular overrun — never running on to
/// the budget) and leave the paged session consistent (AR-parity
/// drop-last: the final emitted token is persisted in NEITHER the
/// history NOR the pool), with the next turn running normally.
/// Chunk-vs-residual byte accounting for the cancel suffix is pinned at
/// the engine seam
/// (`dspark_turn_streaming_cancel_in_clamp_commits_exactly_once`), where
/// the mid-clamp cancel point is injectable; a sink-driven flip lands at
/// the next loop-top by construction.
#[test]
fn dspark_streaming_cancel_whole_turn_state_consistent() {
    let Some(mut inner) = seeded_tiny_paged_inner_with_draft(0xD5_9A4B_0001) else {
        eprintln!("skipping: this build cannot back the paged KV pools");
        return;
    };
    let tokenizer = tiny_qwen_tokenizer();
    let tokens: Vec<u32> = vec![0, 1, 2, 3];
    let seq_id = inner.active_paged_seq;
    // Budget 12 with a flip after 2 chunks: a broken cancel would run to
    // the length exit and emit ~12 chunks.
    let mut config = tiny_turn_config(Some(1), 12);
    config.include_reasoning = Some(true);

    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sink = CancelAfterSink {
        chunks: std::sync::Mutex::new(Vec::new()),
        cancelled: Arc::clone(&cancelled),
        flip_after: 2,
    };
    let out = run_tiny_paged_turn(
        &mut inner,
        &tokenizer,
        &tokens,
        &config,
        true,
        999,
        Some(&sink),
        Some(&cancelled),
    )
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
    let n = terminal.num_tokens.expect("terminal must carry num_tokens") as usize;
    assert!(
        (1..=5).contains(&n),
        "cancel must stop within one depth-1 cycle of the flip \
         (seed + <= 2 cycles of <= 2 tokens), got {n} generated tokens"
    );

    // AR-parity cancelled save: the final emitted token is dropped from
    // the history AND never survives in the pool.
    let history = inner.cached_token_history.clone();
    assert_eq!(
        history.len(),
        tokens.len() + n - 1,
        "cancelled turn must persist prompt + generated minus the final token"
    );
    assert_eq!(&history[..tokens.len()], &tokens[..]);
    assert_eq!(
        committed_paged_tokens(&inner, seq_id).as_deref(),
        Some(history.as_slice()),
        "the committed paged rows must be exactly the saved history"
    );
    // Warm-reusability after a cancel is a PAGED-LANE property, not a
    // speculative one, so it is asserted against the plain paged AR lane
    // on an identically seeded fixture rather than against a constant —
    // a control that moves with the lane instead of rotting beside it.
    let ar_live = {
        let mut ar_inner =
            seeded_tiny_paged_inner_with_draft(0xD5_9A4B_0001).expect("seeded AR fixture");
        let ar_cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ar_sink = CancelAfterSink {
            chunks: std::sync::Mutex::new(Vec::new()),
            cancelled: Arc::clone(&ar_cancelled),
            flip_after: 2,
        };
        run_tiny_paged_turn(
            &mut ar_inner,
            &tokenizer,
            &tokens,
            &config,
            false,
            999,
            Some(&ar_sink),
            Some(&ar_cancelled),
        )
        .expect("paged AR cancelled turn must complete cleanly");
        ChatBackend::has_live_session(&ar_inner)
    };
    assert_eq!(
        ChatBackend::has_live_session(&inner),
        ar_live,
        "a cancelled speculative turn must leave the session exactly as warm \
         (or as cold) as a cancelled AR turn does"
    );

    // The next turn runs normally (fresh prompt: the longer saved
    // history is a prefix-miss, so it takes the cold path).
    let res = run_tiny_paged_draft_turn(
        &mut inner,
        &tokenizer,
        &tokens,
        &tiny_turn_config(Some(1), 3),
    )
    .expect("the turn after a cancelled stream must succeed");
    assert_eq!(res.finish_reason, "length");
    assert_eq!(res.num_tokens, 3);
}

// ── EOS-accepted-as-draft AR state parity (real model, env-gated) ──

/// EOS-ACCEPTED-AS-DRAFT regression: full post-turn STATE parity vs the
/// AR flow — `cached_token_history` byte-equal AND physical cache
/// offsets equal to the history length — across a 2-turn warm-continue,
/// with the stop SHAPE (EOS cut INSIDE the accepted drafts, not at a
/// cycle boundary) pinned via the mtp acceptance stats: on a boundary
/// stop or clean cycles, generated == seed + Σk + cycles; a cut inside
/// accepted drafts loses the cut cycle's boundary token (and any drafts
/// past the EOS), so generated < seed + Σk + cycles.
///
/// Run (single-threaded; both env vars required):
///
/// ```shell
/// PATH=/usr/bin:$PATH SDKROOT=$(xcrun --show-sdk-path) \
/// MLX_TEST_GEMMA4_MODEL_PATH=... MLX_TEST_GEMMA4_DSPARK_PATH=... \
///     cargo test -p mlx-core-tests --test models_other --release -- --ignored \
///     --test-threads=1 dspark_eos_accepted_draft_state_matches_ar_e2e
/// ```
#[test]
#[ignore = "needs MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH (real 12B + draft)"]
fn dspark_eos_accepted_draft_state_matches_ar_e2e() {
    let (Ok(model_path), Ok(draft_path)) = (
        std::env::var("MLX_TEST_GEMMA4_MODEL_PATH"),
        std::env::var("MLX_TEST_GEMMA4_DSPARK_PATH"),
    ) else {
        eprintln!("skipping: set MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH");
        return;
    };

    // Tie-screened fixture (see tests/gemma4_dspark.rs module doc);
    // measured shape on this checkpoint: the EOS is cut inside accepted
    // drafts on turn 1 (deficit >= 1 below).
    const PROMPT: &str = "What is the capital of France? Answer with just the city name.";
    const FOLLOW_UP: &str = "And of Italy? Same format.";

    fn cfg(enable_mtp: bool) -> ChatConfig {
        ChatConfig {
            cache_salt: None,
            cache_owner_id: None,
            cache_root_owner_id: None,
            max_new_tokens: Some(64),
            temperature: Some(0.0),
            include_reasoning: Some(false),
            report_performance: Some(true),
            reuse_cache: Some(true),
            enable_mtp: Some(enable_mtp),
            mtp_adaptive_depth: Some(false),
            ..ChatConfig::default()
        }
    }
    fn user(content: &str) -> mlx_core::tokenizer::ChatMessage {
        mlx_core::tokenizer::ChatMessage {
            role: "user".to_string(),
            content: content.to_string(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: None,
            thinking_enabled: None,
            images: None,
            audio: None,
        }
    }
    fn assistant(result: &mlx_core::engine::types::ChatResult) -> mlx_core::tokenizer::ChatMessage {
        mlx_core::tokenizer::ChatMessage {
            role: "assistant".to_string(),
            content: result.text.clone(),
            tool_calls: None,
            tool_call_id: None,
            is_error: None,
            reasoning_content: result.thinking.clone(),
            thinking_enabled: Some(result.thinking_enabled),
            images: None,
            audio: None,
        }
    }
    fn assert_offsets_match_history(inner: &Gemma4Inner, label: &str) {
        let h = inner.cached_token_history.len() as i32;
        let mask = dspark_shared_slot_mask(&inner.config);
        let caches = inner.caches.as_ref().expect("live caches");
        assert!(h > 0, "[{label}] saved history must be non-empty");
        for (i, cache) in caches.iter().enumerate() {
            let expected = if mask[i] { 0 } else { h };
            assert_eq!(
                cache.get_offset(),
                expected,
                "[{label}] cache {i} physical offset diverged from the {h}-token history"
            );
        }
    }

    // ONE instance for both passes (the draft never touches the flat AR
    // path, and a fresh session start resets the prior session).
    let (mut inner, _weight_bytes) = Gemma4Inner::load_from_dir(&model_path, Some(&draft_path))
        .expect("12B + draft load failed");

    // Never-flipped whole-turn cancel flag — the sync session cores
    // now take one (H2); these turns are never cancelled.
    let no_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));

    // --- AR baseline: 2 turns, capturing history + offsets ---
    let ar1 = mlx_core::engine::session::session_start(
        &mut inner,
        vec![user(PROMPT)],
        cfg(false),
        &no_cancel,
    )
    .expect("AR turn 1 failed");
    assert_eq!(ar1.finish_reason, "stop", "fixture must stop early on EOS");
    let ar_h1 = inner.cached_token_history.clone();
    assert_offsets_match_history(&inner, "ar_turn1");
    let ar2 = mlx_core::engine::session::session_continue(
        &mut inner,
        vec![user(PROMPT), assistant(&ar1), user(FOLLOW_UP)],
        cfg(false),
        &no_cancel,
    )
    .expect("AR turn 2 failed");
    let ar_h2 = inner.cached_token_history.clone();
    assert_offsets_match_history(&inner, "ar_turn2");

    // --- DSpark pass: same 2 turns ---
    let sp1 = mlx_core::engine::session::session_start(
        &mut inner,
        vec![user(PROMPT)],
        cfg(true),
        &no_cancel,
    )
    .expect("DSpark turn 1 failed");
    assert_eq!(sp1.finish_reason, "stop");
    // SHAPE fingerprint: the EOS must have been accepted as a DRAFT.
    let perf = sp1.performance.as_ref().expect("DSpark perf missing");
    let cycles = perf.mtp_cycles.expect("mtp_cycles missing") as i64;
    let mean_k = perf
        .mtp_mean_accepted_tokens
        .expect("mtp_mean_accepted_tokens missing");
    let total_k = (mean_k * cycles as f64).round() as i64;
    let full_emission = 1 + total_k + cycles;
    assert!(cycles > 0, "DSpark cycles must have run");
    assert!(
        (sp1.num_tokens as i64) < full_emission,
        "fixture no longer stops INSIDE accepted drafts (generated {} == seed + \u{03a3}k + \
         cycles = {full_emission}; the EOS landed on a cycle boundary) — re-screen the \
         prompt so the accepted-draft-EOS shape is actually exercised",
        sp1.num_tokens,
    );
    let sp_h1 = inner.cached_token_history.clone();
    assert_offsets_match_history(&inner, "dspark_turn1");

    let sp2 = mlx_core::engine::session::session_continue(
        &mut inner,
        vec![user(PROMPT), assistant(&sp1), user(FOLLOW_UP)],
        cfg(true),
        &no_cancel,
    )
    .expect("DSpark turn 2 failed");
    assert!(
        sp2.cached_tokens > 0,
        "turn 2 must warm-continue on the saved session, got cached_tokens=0"
    );
    assert!(
        sp2.performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "the warm-continue turn must also run DSpark cycles"
    );
    let sp_h2 = inner.cached_token_history.clone();
    assert_offsets_match_history(&inner, "dspark_turn2");

    // --- Parity: transcript AND full logical/physical session state ---
    assert_eq!(sp1.text, ar1.text, "turn 1 text diverged from AR");
    assert_eq!(sp1.raw_text, ar1.raw_text, "turn 1 raw_text diverged");
    assert_eq!(sp1.num_tokens, ar1.num_tokens);
    assert_eq!(sp2.text, ar2.text, "turn 2 text diverged from AR");
    assert_eq!(sp2.raw_text, ar2.raw_text, "turn 2 raw_text diverged");
    assert_eq!(sp2.finish_reason, ar2.finish_reason);
    assert_eq!(sp2.num_tokens, ar2.num_tokens);
    assert_eq!(
        sp_h1, ar_h1,
        "post-turn-1 cached_token_history diverged from AR \
         (the accepted-draft EOS must be dropped from the persisted state)"
    );
    assert_eq!(
        sp_h2, ar_h2,
        "post-turn-2 cached_token_history diverged from AR"
    );
    println!(
        "[eos_accepted_draft_state] turn1: tokens={} cycles={cycles} \u{03a3}k={total_k} \
         deficit={} | turn2: tokens={} cached={} | history lens: {} / {}",
        sp1.num_tokens,
        full_emission - sp1.num_tokens as i64,
        sp2.num_tokens,
        sp2.cached_tokens,
        sp_h1.len(),
        sp_h2.len(),
    );
}
