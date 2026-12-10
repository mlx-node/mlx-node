//! Which scheduled turns run the draft's cycle: only a turn that starts
//! alone on a whole store with a draft attached. A turn that starts beside
//! another, or on a partial store, takes the plain path; a drafted turn that
//! gets a peer verifies its anchor alone from its next cycle. Every path
//! gives the target's own greedy tokens.
use super::draft_cycle::moe_draft;
use super::lanes::direct_inner;
use super::prefix_reuse::{prompt, reuse_over};
use super::promote::{bank_bytes, host_gate_model, host_with, own};
use super::*;
use mlx_core::engine::backend::ChatBackend;
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, HybridSchedulerState};
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::engine::types::{ChatConfig, ChatResult};
use mlx_core::model_thread::LoopControl;
use mlx_core::models::qwen3_5::dflash2::{DFlash2ContextCache, DFlash2Model};
use mlx_core::models::qwen4_exp::live::Residency;
use std::cell::RefCell;
use std::rc::Rc;

pub(super) const ROWS: usize = 4;

/// A tokenizer whose chat template writes each message's content and a
/// space, and whose words `t0`..`t{vocab-1}` are the ids.
fn word_tokenizer(vocab: usize) -> Arc<Qwen3Tokenizer> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<usize, Arc<Qwen3Tokenizer>>>,
    > = std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(tok) = cache.lock().unwrap().get(&vocab) {
        return Arc::clone(tok);
    }
    let dir = Temp::new();
    std::fs::write(
        dir.0.join("tokenizer_config.json"),
        r#"{"chat_template":"{% for m in messages %}{{ m.content }} {% endfor %}"}"#,
    )
    .unwrap();
    let words: serde_json::Map<String, serde_json::Value> = (0..vocab)
        .map(|id| (format!("t{id}"), serde_json::json!(id)))
        .collect();
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": words, "unk_token": "t2"}
    });
    let path = dir.0.join("tokenizer.json");
    std::fs::write(&path, tokenizer.to_string()).unwrap();
    let tok = Arc::new(Qwen3Tokenizer::load_from_file_sync(path.to_str().unwrap()).unwrap());
    let mut map = cache.lock().unwrap();
    Arc::clone(map.entry(vocab).or_insert(tok))
}

fn words(ids: &[u32]) -> String {
    ids.iter()
        .map(|id| format!("t{id}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `inner` serving chat with [`word_tokenizer`].
pub(super) fn chat_model(mut inner: Inner) -> Inner {
    inner.tokenizer = word_tokenizer(inner.decoder.config.vocab_size);
    inner
}

pub(super) type Reply = tokio::sync::oneshot::Receiver<Result<ChatResult>>;

/// A greedy start of `prompt` for `owner`: `max_new` tokens, the draft's
/// cycle asked for with `speculate` at 4 rows.
pub(super) fn start(
    owner: &str,
    prompt: &[u32],
    max_new: i32,
    speculate: bool,
) -> (ModelCommand, Reply) {
    let config = ChatConfig {
        max_new_tokens: Some(max_new),
        temperature: Some(0.0),
        enable_mtp: Some(speculate),
        mtp_depth: Some(ROWS as i32 - 1),
        mtp_adaptive_depth: Some(false),
        ..Default::default()
    };
    start_with(owner, prompt, config)
}

/// A start of `prompt` for `owner` under `config`.
pub(super) fn start_with(owner: &str, prompt: &[u32], config: ChatConfig) -> (ModelCommand, Reply) {
    let message: mlx_core::tokenizer::ChatMessage =
        serde_json::from_value(serde_json::json!({"role": "user", "content": words(prompt)}))
            .unwrap();
    let config = ChatConfig {
        cache_owner_id: Some(owner.to_string()),
        ..config
    };
    let (reply, rx) = tokio::sync::oneshot::channel();
    let command = ChatCmd::SessionStart {
        messages: vec![message],
        config,
        reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    (ModelCommand::from_chat(command), rx)
}

/// What a turn gave: its text, its finish and the owner's tokens.
#[derive(Debug, PartialEq)]
pub(super) struct Turn {
    pub(super) text: String,
    pub(super) finish: String,
    pub(super) tokens: Vec<u32>,
}

pub(super) fn turn_of(
    state: &HybridSchedulerState<Inner>,
    owner: &str,
    result: ChatResult,
) -> Turn {
    Turn {
        text: result.text,
        finish: result.finish_reason,
        tokens: state.owner_states.get(owner).cloned().unwrap_or_default(),
    }
}

/// Drives `state` until every reply in `replies` arrived; the results in
/// order.
pub(super) fn drive_all(
    state: &mut HybridSchedulerState<Inner>,
    receiver: &mut tokio::sync::mpsc::UnboundedReceiver<ModelCommand>,
    replies: &mut [Reply],
) -> Vec<Result<ChatResult>> {
    let mut done: Vec<Option<Result<ChatResult>>> = replies.iter().map(|_| None).collect();
    for _ in 0..4096 {
        for (slot, rx) in done.iter_mut().zip(replies.iter_mut()) {
            if slot.is_none()
                && let Ok(result) = rx.try_recv()
            {
                *slot = Some(result);
            }
        }
        if done.iter().all(Option::is_some) {
            return done.into_iter().map(Option::unwrap).collect();
        }
        assert!(matches!(state.drive(receiver), LoopControl::Continue));
    }
    panic!("the turns did not finish");
}

/// One turn of `owner` alone on `inner`; the scheduler after it.
fn alone(
    inner: Inner,
    owner: &str,
    prompt: &[u32],
    max_new: i32,
    speculate: bool,
) -> (HybridSchedulerState<Inner>, Turn) {
    let mut state = HybridSchedulerState::new(inner).unwrap();
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (command, rx) = start(owner, prompt, max_new, speculate);
    assert!(sender.send(command).is_ok());
    let result = drive_all(&mut state, &mut receiver, &mut [rx])
        .remove(0)
        .unwrap();
    let turn = turn_of(&state, owner, result);
    (state, turn)
}

/// A prompt of `len` words whose plain greedy turn on `model()` runs all
/// `max_new` tokens; the prompt and that turn.
pub(super) fn full_length(
    model: impl Fn() -> Inner,
    len: usize,
    max_new: i32,
    seed: u32,
) -> (Vec<u32>, Turn) {
    let mut state = HybridSchedulerState::new(model()).unwrap();
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    for k in 0..16 {
        let tokens = prompt(len, seed + 17 * k);
        let (command, rx) = start("plain", &tokens, max_new, false);
        assert!(sender.send(command).is_ok());
        let result = drive_all(&mut state, &mut receiver, &mut [rx])
            .remove(0)
            .unwrap();
        let turn = turn_of(&state, "plain", result);
        if turn.finish == "length" {
            return (tokens, turn);
        }
        let (reply, mut rx) = tokio::sync::oneshot::channel();
        assert!(
            sender
                .send(ModelCommand::from_chat(ChatCmd::ReleaseCacheOwner {
                    owner_id: "plain".to_string(),
                    reply,
                }))
                .is_ok()
        );
        for _ in 0..64 {
            if rx.try_recv().is_ok() {
                break;
            }
            assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        }
        state
            .inner
            .reset_caches(mlx_core::engine::backend::ResetScope::Command)
            .unwrap();
        state.inner.prefix_states.reset(true);
    }
    panic!("no prompt ran {max_new} tokens");
}

/// Proposals of the plain turn's tokens `full`: the cycle at anchor row
/// `p` proposes `full[p + 1..]` right for its first `k` rows and wrong
/// after, `k` turning through 0..ROWS-1. The `k` of each cycle is pushed to
/// `ks`.
pub(super) fn forced(
    full: Vec<u32>,
    vocab: u32,
    ks: Rc<RefCell<Vec<usize>>>,
) -> Box<dyn FnMut(usize, &[u32]) -> Vec<u32>> {
    Box::new(move |position, ids| {
        let k = ks.borrow().len() % ROWS;
        ks.borrow_mut().push(k);
        (0..ids.len())
            .map(|i| match full.get(position + 1 + i) {
                Some(&t) if i < k => t,
                Some(&t) => (t + 1) % vocab,
                None => 0,
            })
            .collect()
    })
}

fn drafted(mut inner: Inner, draft: DFlash2Model) -> Inner {
    inner.set_draft(Some(Arc::new(draft))).unwrap();
    inner
}

fn slot(state: &mut HybridSchedulerState<Inner>) -> &mut decoder::DraftSlot {
    state.inner.draft_slot().expect("a draft is attached")
}

/// Each drafted cycle of `seq` that a later proposal of `seq` follows kept
/// the forced length `ks[c]` of its proposals, capped by the proposals it
/// handed the engine: the anchor rows of the two proposals are that many
/// tokens and the anchor apart. The number of cycles checked.
pub(super) fn assert_forced_accepts(
    slot: &decoder::DraftSlot,
    seq: u32,
    ks: &[usize],
    what: &str,
) -> usize {
    let rows: Vec<usize> = slot
        .proposals
        .iter()
        .filter(|(owner, ..)| *owner == seq)
        .map(|&(_, row, _)| row)
        .collect();
    let offered: Vec<(usize, usize)> = slot
        .offered
        .iter()
        .filter(|(owner, ..)| *owner == seq)
        .map(|&(_, row, count)| (row, count))
        .collect();
    assert_eq!(
        offered.len(),
        ks.len(),
        "{what}: one forced length per drafted cycle"
    );
    let mut checked = 0;
    for (c, (&(row, count), &k)) in offered.iter().zip(ks).enumerate() {
        let Some(next) = rows.iter().find(|&&later| later > row) else {
            continue;
        };
        assert_eq!(
            next - row - 1,
            k.min(count),
            "{what}: cycle {c} at row {row}: accepted proposals"
        );
        checked += 1;
    }
    checked
}

/// Both contexts hold the same rows: length, tokens and the bits of each
/// layer's live K/V rows.
pub(super) fn assert_same_rows(got: &DFlash2ContextCache, want: &DFlash2ContextCache, what: &str) {
    assert_eq!(got.logical_len(), want.logical_len(), "{what}: length");
    assert_eq!(got.token_history(), want.token_history(), "{what}: tokens");
    let bits = |a: &MxArray| -> Vec<u32> { f32s(a).iter().map(|v| v.to_bits()).collect() };
    let (got, want) = (got.window_views(), want.window_views());
    assert_eq!(got.len(), want.len(), "{what}: layers");
    for (layer, (got, want)) in got.iter().zip(&want).enumerate() {
        let same = match (got, want) {
            (Some((gk, gv)), Some((wk, wv))) => {
                gk.shape().unwrap().as_ref() == wk.shape().unwrap().as_ref()
                    && bits(gk) == bits(wk)
                    && bits(gv) == bits(wv)
            }
            (None, None) => true,
            _ => false,
        };
        assert!(same, "{what}: layer {layer}: the K/V rows");
    }
}

/// The switch's rule and each of its branches on the model: no draft offers
/// no speculation; a draft offers it and starts the cycle for a turn alone
/// on a whole store, with the draft's taps; a second turn open at the start
/// or a partial store keep the plain path and no tap; a peer that opens
/// beside a drafted turn ends its cycle (no proposal, no tap); the turn's
/// end turns the taps off.
/// MUTATION: the rule ignores the store → red (a partial store).
/// MUTATION: the rule ignores the open turns → red (beside another turn).
/// MUTATION: speculation is offered with no draft → red (no draft).
/// MUTATION: a peer leaves the drafted turn's cycle on → red (a peer).
/// MUTATION: the turn's end leaves the taps on → red (the turn's end).
/// MUTATION: the open turns leave out an exclusive turn → red (beside an
/// exclusive turn).
#[test]
fn the_switch_drafts_only_a_lone_turn_on_a_whole_store() {
    let _host = memory::scoped_fixture_host();
    for (attached, direct, filled, open, on) in [
        (true, true, true, 1, true),
        (true, true, true, 0, true),
        (true, true, true, 2, true),
        (true, true, true, 4, true),
        (true, true, true, 6, true),
        (true, true, true, 8, true),
        (true, true, true, 9, false),
        (false, true, true, 1, false),
        (true, false, true, 1, false),
        (true, true, false, 1, false),
        (true, true, false, 0, false),
        (false, false, false, 2, false),
    ] {
        assert_eq!(
            decoder::draft_turn(attached, direct, filled, open),
            on,
            "attached {attached}, direct {direct}, filled {filled}, {open} open"
        );
    }
    assert!(decoder::draft_turn_within(true, true, true, 4, 4));
    assert!(!decoder::draft_turn_within(true, true, true, 5, 4));
    assert!(decoder::draft_turn_within(true, true, true, 8, 8));
    assert!(!decoder::draft_turn_within(true, true, true, 9, 8));
    let c = super::route_step::moe_shape_config();
    let draft = || moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers);
    let layers = draft().config.target_layers.clone();

    let mut inner = direct_inner();
    assert!(
        !inner.supports_scheduled_speculation() && inner.execution_plan().speculative.is_none(),
        "no draft: no speculation offered"
    );
    inner.scheduled_turn_opened(1);
    assert!(!inner.begin_draft_turn(1).unwrap(), "no draft: plain");
    inner.scheduled_turn_closed(1);

    let mut inner = drafted(inner, draft());
    assert!(inner.supports_scheduled_speculation());
    assert_eq!(
        inner.execution_plan().speculative.map(|plan| plan.kind),
        Some(mlx_core::engine::plan::SpeculativeKind::DraftModel)
    );
    assert!(
        inner
            .resolve_params(&ChatConfig {
                temperature: Some(0.0),
                enable_mtp: Some(true),
                mtp_adaptive_depth: Some(true),
                ..Default::default()
            })
            .mtp_adaptive_depth
            && inner.supports_adaptive_scheduled_speculation()
            && inner.scheduled_verification_budget().is_none(),
        "an adaptive request: the draft's own rows, no measured budget, no exclusive lane"
    );
    // Explicit `mtp_depth = Some(7)` must be preserved past `extract_chat_params`'s
    // native-MTP `[1, 5]` clamp so DFlash2 solo verify-tree gating (`>= 7`) passes.
    for (requested, expected) in [
        (None, decoder::DRAFT_VERIFY_ROWS - 1),
        (Some(7), 7),
        (Some(99), decoder::DRAFT_VERIFY_ROWS - 1),
        (Some(4), 4),
        (Some(0), 1),
        (Some(-3), 1),
    ] {
        let resolved = inner.resolve_params(&ChatConfig {
            temperature: Some(0.0),
            enable_mtp: Some(true),
            mtp_depth: requested,
            ..Default::default()
        });
        assert_eq!(
            resolved.mtp_depth, expected,
            "drafted Qwen4Exp resolve_params mtp_depth={requested:?} must resolve to {expected}"
        );
    }
    inner.scheduled_turn_opened(1);
    assert!(
        inner.begin_scheduled_speculation(1, 0).unwrap(),
        "a lone turn on a whole store drafts"
    );
    assert_eq!(inner.decoder.hidden_tap_layers(), Some(layers.as_slice()));
    inner.scheduled_turn_closed(1);
    assert_eq!(
        inner.decoder.hidden_tap_layers(),
        None,
        "the turn's end turns the taps off"
    );

    // Concurrent turns within LANES (4) both admit per-SeqId DFlash2 drafting.
    inner.scheduled_turn_opened(2);
    inner.scheduled_turn_opened(3);
    assert!(
        inner.begin_scheduled_speculation(2, 0).unwrap(),
        "a turn beside a peer within LANES drafts"
    );
    assert!(
        inner.begin_scheduled_speculation(3, 0).unwrap(),
        "peer turn within LANES also drafts"
    );
    assert_eq!(inner.decoder.hidden_tap_layers(), Some(layers.as_slice()));
    inner.scheduled_turn_closed(2);
    assert_eq!(
        inner.decoder.hidden_tap_layers(),
        Some(layers.as_slice()),
        "taps stay on while turn 3 is still drafting"
    );
    inner.scheduled_turn_closed(3);
    assert_eq!(
        inner.decoder.hidden_tap_layers(),
        None,
        "taps turn off once all drafted turns end"
    );

    inner.exclusive_turn = true;
    inner.scheduled_turn_opened(6);
    assert!(
        !inner.begin_scheduled_speculation(6, 0).unwrap(),
        "a turn beside an exclusive turn stays plain"
    );
    assert_eq!(inner.decoder.hidden_tap_layers(), None);
    inner.scheduled_turn_closed(6);
    inner.exclusive_turn = false;

    inner.scheduled_turn_opened(4);
    assert!(inner.begin_scheduled_speculation(4, 0).unwrap());
    inner.scheduled_turn_opened(5);
    assert_eq!(
        inner.decoder.hidden_tap_layers(),
        Some(layers.as_slice()),
        "a peer keeps taps on for concurrent drafting"
    );
    assert!(inner.begin_scheduled_speculation(5, 0).unwrap());
    inner.scheduled_turn_closed(4);
    inner.scheduled_turn_closed(5);
    assert_eq!(inner.decoder.hidden_tap_layers(), None);
    let starts = &inner.draft_slot().unwrap().starts;
    assert_eq!(
        starts.as_slice(),
        [
            (1, true),
            (2, true),
            (3, true),
            (6, false),
            (4, true),
            (5, true)
        ]
    );

    let mut partial = drafted(super::route_step::moe_shape_inner(12), draft());
    assert!(!partial.decoder.weights.plan.direct);
    partial.scheduled_turn_opened(1);
    assert!(
        !partial.begin_scheduled_speculation(1, 0).unwrap(),
        "a partial store keeps the plain path"
    );
    assert_eq!(partial.decoder.hidden_tap_layers(), None);
}

/// Owner a starts alone on a whole store and runs the draft's cycle;
/// owner b opens beside it mid-turn. Both a and b draft concurrently with
/// per-SeqId DFlash2 contexts and batched verification, and each owner's
/// text and tokens equal its plain turn alone.
#[test]
fn a_peer_ends_the_drafted_cycles_at_a_cycle_boundary() {
    let _host = memory::scoped_fixture_host();
    const MAX_NEW: i32 = 24;
    let model = || chat_model(reuse_over(direct_inner()));
    let c = super::route_step::moe_shape_config();
    let draft = || moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers);
    let (a, plain_a) = full_length(model, 40, MAX_NEW, 1);
    let (b, plain_b) = full_length(model, 33, MAX_NEW, 5);

    let (_, lone) = alone(drafted(model(), draft()), "plain", &a, MAX_NEW, true);
    assert_eq!(lone, plain_a, "a drafted alone");

    let mut state = HybridSchedulerState::new(drafted(model(), draft())).unwrap();
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (command, rx_a) = start("plain", &a, MAX_NEW, true);
    assert!(sender.send(command).is_ok());
    let mut rx_a = rx_a;
    let mut steps = 0;
    while slot(&mut state).proposals.len() < ROWS + 1 {
        assert!(rx_a.try_recv().is_err(), "a ended before b opened");
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        steps += 1;
        assert!(steps < 4096);
    }
    let before = slot(&mut state).proposals.len();
    let (command, rx_b) = start("b", &b, MAX_NEW, true);
    assert!(sender.send(command).is_ok());
    let results = drive_all(&mut state, &mut receiver, &mut [rx_a, rx_b]);
    let seq_a = state.owner_sequences["plain"];
    let seq_b = state.owner_sequences["b"];
    let records = slot(&mut state);
    let proposals = records.proposals.clone();
    let starts = records.starts.clone();
    let after_a: Vec<_> = proposals[before..]
        .iter()
        .filter(|(seq, ..)| *seq == seq_a)
        .collect();
    let after_b: Vec<_> = proposals[before..]
        .iter()
        .filter(|(seq, ..)| *seq == seq_b)
        .collect();
    assert!(
        proposals[..before]
            .iter()
            .all(|&(seq, _, drafted)| seq == seq_a && drafted),
        "a drafted alone: {proposals:?}"
    );
    assert!(!after_a.is_empty(), "a ran cycles beside b");
    assert!(!after_b.is_empty(), "b also ran drafted cycles beside a");
    assert!(
        after_a.iter().all(|(_, _, drafted)| *drafted),
        "a keeps drafting beside peer b: {after_a:?}"
    );
    assert!(
        after_b.iter().all(|(_, _, drafted)| *drafted),
        "b drafts concurrently beside a: {after_b:?}"
    );
    assert_eq!(starts, [(seq_a, true), (seq_b, true)]);
    assert_eq!(state.inner.decoder.hidden_tap_layers(), None);

    assert_eq!(plain_a.tokens[..a.len()], a, "the prompt is the words' ids");
    let got = state
        .inner
        .draft_lane_context(seq_a)
        .expect("seq_a kept its per-SeqId draft context");
    assert_eq!(
        got.token_history(),
        &plain_a.tokens[..got.token_history().len()],
        "the context follows a's rows"
    );
    let mut results = results.into_iter();
    let got_a = results.next().unwrap().unwrap();
    let got_b = results.next().unwrap().unwrap();
    assert_eq!(turn_of(&state, "plain", got_a), plain_a, "a beside b");
    assert_eq!(turn_of(&state, "b", got_b), plain_b, "b beside a");
}

/// A host-gate store with the draft attached: turn 1 starts on the partial
/// store and takes the plain path (no tap; the submit log of the same turn
/// with no draft); its close moves the store up to whole and its banks start
/// to fill, held until a pass waits for a layer; turn 2 starts while they
/// fill and takes the plain path; turn 3 starts on the filled banks and runs
/// the draft's cycle. Every turn's text and tokens equal the same turns
/// with no draft.
/// MUTATION: the rule ignores the store → red (turn 1 drafted).
/// MUTATION: the fill gate is ignored → red (turn 2 drafted).
#[test]
fn a_store_that_moves_up_drafts_the_turn_after_its_fill() {
    const MAX_NEW: i32 = 9;
    let bank = bank_bytes();
    let model = || chat_model(host_gate_model(bank));
    let c = super::route_step::deep_moe_shape_config();
    let draft = || moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers);
    let quiet = 3u64 << 30;
    let first = prompt(16, 2);
    let second = prompt(14, 4);
    let (third, _) = full_length(
        || chat_model(super::promote::model_direct()),
        15,
        MAX_NEW,
        6,
    );
    let run = |inner: Inner, ks: Option<Rc<RefCell<Vec<usize>>>>, full: Vec<u32>| {
        let _host = memory::scoped_test_host(host_with(quiet + own(&inner)));
        let mut state = HybridSchedulerState::new(inner).unwrap();
        state.inner.decoder.weights.live.fill_hold.hold();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        state.inner.decoder.submit_log.borrow_mut().clear();
        let mut turn = |state: &mut HybridSchedulerState<Inner>, owner: &str, tokens: &[u32]| {
            let (command, rx) = start(owner, tokens, MAX_NEW, true);
            assert!(sender.send(command).is_ok());
            let result = drive_all(state, &mut receiver, &mut [rx])
                .remove(0)
                .unwrap();
            turn_of(state, owner, result)
        };
        let one = turn(&mut state, "one", &first);
        let log = state.inner.decoder.submit_log.borrow().clone();
        let moved = state.inner.decoder.weights.live.residency();
        let two = turn(&mut state, "two", &second);
        let filling = state.inner.decoder.weights.direct_fill_pass();
        if let Some(ks) = ks {
            slot(&mut state).forced = Some(forced(full, c.vocab_size as u32, ks));
        }
        let three = turn(&mut state, "three", &third);
        (state, [one, two, three], log, moved, filling)
    };
    let (_, plain, plain_log, plain_moved, plain_filling) = run(model(), None, Vec::new());
    assert_eq!(
        plain_moved,
        Residency::Direct,
        "turn 1's close moved the store"
    );
    assert!(plain_filling, "turn 2 started while the banks filled");
    let mut full = plain[2].tokens.clone();
    full.push(0);
    let ks: Rc<RefCell<Vec<usize>>> = Rc::default();
    let (mut state, turns, log, moved, filling) =
        run(drafted(model(), draft()), Some(Rc::clone(&ks)), full);
    assert_eq!(moved, Residency::Direct);
    assert!(filling, "turn 2 started while the banks filled");
    let seqs = ["one", "two", "three"].map(|owner| state.owner_sequences[owner]);
    let records = slot(&mut state);
    assert_eq!(
        records.starts,
        [(seqs[0], false), (seqs[1], false), (seqs[2], true)],
        "turn 1 plain on the partial store, turn 2 plain while the banks fill, turn 3 drafted"
    );
    assert!(
        records
            .proposals
            .iter()
            .all(|&(seq, _, drafted)| seq == seqs[2] && drafted)
    );
    assert!(!ks.borrow().is_empty(), "turn 3 ran the draft's cycle");
    let checked = assert_forced_accepts(records, seqs[2], &ks.borrow(), "after the fill");
    assert!(
        checked + 1 >= ks.borrow().len() && checked >= ROWS - 1,
        "after the fill: {checked} drafted cycles checked"
    );
    eprintln!(
        "fill gate: starts {:?}; turn 3 drafted cycles {}; forced lengths {:?}; submit log {} events",
        records.starts,
        records.proposals.len(),
        ks.borrow(),
        log.len()
    );
    assert!(
        log == plain_log,
        "turn 1: the submit log of the turn with no draft"
    );
    for (k, (got, want)) in turns.iter().zip(&plain).enumerate() {
        assert_eq!(got, want, "turn {}", k + 1);
    }
    assert_eq!(state.inner.decoder.hidden_tap_layers(), None);
}

/// Build a 4-layer direct `Inner` whose background `DirectFill` worker is
/// paused on `fill_hold` so layers start unpublished (`direct_fill_pending() == true`).
fn filling_direct_inner() -> Inner {
    let _host = memory::scoped_fixture_host();
    let (mut decoder, _) =
        super::route_step::moe_shape_decoder(super::route_step::moe_shape_fixture());
    decoder.weights.live.fill_hold.hold();
    go_live(&mut decoder, 0);
    assert!(
        decoder.weights.plan.direct,
        "fixture host must admit direct banks"
    );
    assert!(
        decoder.weights.direct_fill_pending(),
        "direct fill held on fill_hold must report direct_fill_pending == true"
    );
    let c = (*decoder.config).clone();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &decoder.weights, &c).unwrap();
    decoder.paged = Some(paged::create_fixture(&c).unwrap());
    decoder.register_cache_limit();
    decoder.weights.publish_live();
    decoder.residency_changed();
    inner_over(decoder, vision, false)
}

/// Complete every unpublished direct layer via `device_expert_slots` (simulating
/// Turn A finishing its prefill while remaining in `open_turns`).
fn complete_direct_fill_via_slots(inner: &mut Inner) {
    let probe = MxArray::from_uint32(&[0], &[1]).unwrap();
    for layer in 0..inner.decoder.config.num_hidden_layers {
        inner
            .decoder
            .weights
            .device_expert_slots(layer, &probe)
            .unwrap()
            .expect("direct layer bank must publish");
    }
}

/// Regression suite for the sticky `direct_fill_pass` lifecycle bug:
/// - (a) overlapping Turn B opens after Turn A finished direct fill while
///   Turn A is still in `open_turns` -> Turn B gets `begin_draft_turn == true`,
///   `direct_fill_pass == false`, and Turn A's decode gets fast L0+L3
///   `decode_should_submit`;
/// - (a') both Turn A and Turn B open during fill, Turn A completes fill ->
///   Turn B's `begin_draft_turn` returns `true`;
/// - (b2) background fill finishes after `open_turn` before `begin_draft_turn`
///   -> `begin_draft_turn` polls messages and returns `true`;
/// - (d) `direct_error.is_some()` fails closed (`direct_fill_pending == true`,
///   `begin_draft_turn == false`), and `begin_turn` still latches
///   `direct_fill_pass = true` even when `start_direct_fill` returns `Err`.
#[test]
fn overlapping_turns_and_live_direct_fill_readiness_never_stick_direct_fill_pass() {
    use mlx_core::models::qwen4_exp::decoder::device_routes::DeviceRouteMode;

    let _host = memory::scoped_fixture_host();
    let c = super::route_step::moe_shape_config();
    let draft = || moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers);

    // (a) Turn A opens during fill, completes fill while still in `open_turns`,
    //     gets fast L0+L3 decode schedule immediately, and overlapping Turn B
    //     clears `direct_fill_pass` and drafts.
    {
        let mut inner = drafted(filling_direct_inner(), draft());
        inner.scheduled_turn_opened(1);
        assert!(inner.decoder.weights.direct_fill_pass());
        assert!(inner.decoder.weights.direct_fill_pending());
        assert!(
            !inner.begin_draft_turn(1).unwrap(),
            "(a) Turn A opening while fill is held stays plain"
        );

        complete_direct_fill_via_slots(&mut inner);
        assert!(
            !inner.decoder.weights.direct_fill_pending(),
            "(a) live direct_fill_pending clears as soon as every layer publishes"
        );
        assert!(
            inner.decoder.weights.direct_fill.is_none(),
            "(a) completed DirectFill worker handle drops after last layer publishes"
        );
        assert!(
            inner.decoder.weights.direct_fill_pass(),
            "(a) accept_direct_message preserves direct_fill_pass for the in-flight turn"
        );
        // Turn A's decode gets fast L0+L3 `decode_should_submit` right away.
        inner.decoder.device_routes = DeviceRouteMode::DirectIdentity;
        let submitted: Vec<usize> = (1..=48)
            .filter(|&completed| inner.decoder.decode_should_submit(completed))
            .collect();
        assert_eq!(
            submitted,
            vec![1, 4],
            "(a) Turn A decode must use fast L0+L3 schedule once fill completes"
        );
        inner.decoder.device_routes = DeviceRouteMode::Off;

        // Turn B opens while Turn A is still in `open_turns`.
        assert!(inner.open_turns.contains(&1));
        inner.scheduled_turn_opened(2);
        assert!(
            !inner.decoder.weights.direct_fill_pass(),
            "(a) overlapping Turn B must refresh direct_fill_pass to false"
        );
        assert!(
            inner.begin_draft_turn(2).unwrap(),
            "(a) overlapping Turn B must admit DFlash2 drafting"
        );
        inner.scheduled_turn_closed(2);
        inner.scheduled_turn_closed(1);
    }

    // (a') Both Turn A and Turn B open during fill; Turn A completes fill ->
    //      Turn B's `begin_draft_turn` returns `true`.
    {
        let mut inner = drafted(filling_direct_inner(), draft());
        inner.scheduled_turn_opened(1);
        inner.scheduled_turn_opened(2);
        assert!(inner.decoder.weights.direct_fill_pass());
        assert!(inner.decoder.weights.direct_fill_pending());
        assert!(!inner.begin_draft_turn(1).unwrap());

        complete_direct_fill_via_slots(&mut inner);
        assert!(
            inner.begin_draft_turn(2).unwrap(),
            "(a') Turn B opened during fill must admit drafting once Turn A finishes fill"
        );
        assert!(
            !inner.decoder.weights.direct_fill_pass(),
            "(a') refresh_direct_fill_ready clears stale direct_fill_pass"
        );
        inner.scheduled_turn_closed(2);
        inner.scheduled_turn_closed(1);
    }

    // (b2) Background worker finishes after `open_turn` before `begin_draft_turn`
    //      -> `begin_draft_turn` polls completed messages and returns `true`.
    {
        let mut inner = drafted(filling_direct_inner(), draft());
        inner.scheduled_turn_opened(1);
        assert!(inner.decoder.weights.direct_fill_pass());
        assert!(inner.decoder.weights.direct_fill_pending());

        inner.decoder.weights.live.fill_hold.release();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while inner
            .decoder
            .weights
            .live
            .direct_fill_in_progress
            .load(Ordering::Acquire)
        {
            assert!(
                std::time::Instant::now() < deadline,
                "(b2) background direct fill worker did not complete"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(
            inner.begin_draft_turn(1).unwrap(),
            "(b2) begin_draft_turn must poll background fill and admit drafting"
        );
        assert!(!inner.decoder.weights.direct_fill_pass());
        assert!(!inner.decoder.weights.direct_fill_pending());
        assert!(inner.decoder.weights.direct_fill.is_none());
        inner.scheduled_turn_closed(1);
    }

    // (d) `direct_error.is_some()` fails closed, and `begin_turn` still latches
    //     `direct_fill_pass = true` when `start_direct_fill` returns `Err`.
    {
        let mut ready = drafted(direct_inner(), draft());
        assert!(!ready.decoder.weights.direct_fill_pending());
        ready
            .decoder
            .weights
            .set_direct_error_for_test(Some("synthetic last-layer fill failure".into()));
        assert!(
            ready.decoder.weights.direct_fill_pending(),
            "(d) latched direct_error must keep direct_fill_pending == true"
        );
        ready.open_turns.insert(1);
        assert!(
            !ready.begin_draft_turn(1).unwrap(),
            "(d) latched direct_error must block begin_draft_turn"
        );
        ready.scheduled_turn_closed(1);

        let mut broken = drafted(filling_direct_inner(), draft());
        broken.decoder.weights.direct_fill = None;
        broken.decoder.weights.gguf_source = None;
        broken.decoder.weights.set_direct_fill_pass_for_test(false);
        let err = broken
            .decoder
            .weights
            .begin_turn()
            .expect_err("(d) missing gguf_source must fail start_direct_fill");
        assert!(
            err.reason.contains("no main source"),
            "unexpected begin_turn error: {}",
            err.reason
        );
        assert!(
            broken.decoder.weights.direct_fill_pass(),
            "(d) begin_turn must latch direct_fill_pass = true even when start_direct_fill errs"
        );
        assert!(broken.decoder.weights.direct_fill_pending());
    }
}

/// 8 concurrent drafted turns (`max_lanes = MAX_LANES = 8`, 4 verify rows per
/// lane -> up to 32 rows/wave) run concurrently through `HybridSchedulerState`,
/// batched DFlash2 proposals, and batched `verify_lanes` (including 2x4
/// chunked `Qwen4GdnVerifyBatchDeferredLanes` on Metal), and every lane gives
/// the exact text and tokens of its solo plain turn.
#[test]
fn eight_concurrent_drafted_turns_match_plain_alone() {
    use mlx_core::models::qwen4_exp::MAX_LANES;

    let _host = memory::scoped_fixture_host();
    const MAX_NEW: i32 = 12;
    let model = || chat_model(reuse_over(direct_inner()));
    let c = super::route_step::moe_shape_config();
    let draft = || moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers);

    let lanes: Vec<(String, Vec<u32>, Turn)> = (0..MAX_LANES)
        .map(|j| {
            let owner = format!("lane-{j}");
            let (tokens, plain) = full_length(model, 28 + j * 2, MAX_NEW, 3 + j as u32 * 11);
            (owner, tokens, plain)
        })
        .collect();

    let mut inner = drafted(model(), draft());
    inner.max_lanes = MAX_LANES;
    assert_eq!(inner.scheduler_capacity(), MAX_LANES);

    let mut state = HybridSchedulerState::new(inner).unwrap();
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut replies = Vec::with_capacity(MAX_LANES);
    for (owner, tokens, _) in &lanes {
        let (command, rx) = start(owner, tokens, MAX_NEW, true);
        assert!(sender.send(command).is_ok());
        replies.push(rx);
    }
    let results = drive_all(&mut state, &mut receiver, &mut replies);
    let expected_cap = mlx_core::engine::hybrid_scheduler::scheduler_max_num_seqs_for(MAX_LANES);
    assert_eq!(
        state.max_batch_occupancy_for_test(),
        expected_cap,
        "all {expected_cap} concurrent drafted lanes should run together without queuing"
    );
    assert!(
        state.inner.decoder.verify_lane_waves > 0,
        "concurrent drafted lanes must exercise batched verify_lanes"
    );
    let starts = slot(&mut state).starts.clone();
    assert_eq!(starts.len(), MAX_LANES);
    assert!(
        starts.iter().all(|&(_, started)| started),
        "all {MAX_LANES} concurrent turns must start DFlash2 drafting: {starts:?}"
    );
    assert_eq!(state.inner.decoder.hidden_tap_layers(), None);

    for ((owner, _, plain), result) in lanes.iter().zip(results) {
        let got = turn_of(&state, owner, result.unwrap());
        assert_eq!(got, *plain, "{owner} alongside 7 drafted peers");
    }
}
