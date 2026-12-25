//! The draft's context across scheduled turns, restores and the state
//! store. The next turn on a sequence drafts on the context the drafted
//! turn's end left. A turn restored from a drafted stored state (in memory, or
//! from disk after a restart when the `Q4DW` trailer is present) rehydrates
//! the persisted 4-bit `DraftContextWindow` at `RESTORED` before appending the
//! rows its own prefill tapped; restoring from a plain trailer-less store
//! rebuilds from its prefill's taps alone. A regenerate and an edit of the
//! last message do the same. Every drafted turn gives the plain turn's text
//! and tokens, and on a decode-prefix-eligible load drafted turns leave the
//! plain target state payload and KV blocks byte-for-byte identical on disk
//! (with only the optional `Q4DW` trailer appended in the state record's tail).
use super::draft_cycle::{drafted_turn, moe_draft, nothing, tapped};
use super::draft_switch::{
    ROWS, Reply, Turn, assert_forced_accepts, assert_same_rows, chat_model, drive_all, forced,
    start, start_with, turn_of,
};
use super::lanes::direct_inner;
use super::prefix_disk_tests::{Root, disk, on_disk, settle};
use super::prefix_reuse::{finish, prompt, reuse_over, turn};
use super::*;
use mlx_core::engine::hybrid_scheduler::HybridSchedulerState;
use mlx_core::engine::types::ChatConfig;
use mlx_core::model_thread::LoopControl;
use mlx_core::models::qwen3_5::dflash2::{DFlash2ContextCache, DFlash2Model};
use std::cell::RefCell;
use std::rc::Rc;

/// The row of the state a turn of these prompts restores: the replay point
/// of the 66-token first prompt.
const RESTORED: usize = 64;

/// A scheduler over one model and the channel its commands come in on.
struct Driver {
    state: HybridSchedulerState<Inner>,
    sender: tokio::sync::mpsc::UnboundedSender<ModelCommand>,
    receiver: tokio::sync::mpsc::UnboundedReceiver<ModelCommand>,
    /// A turn that asks for the cycle leaves its rows to the model (the
    /// server's request: no depth), not 4 rows.
    rule: bool,
}

/// What a turn gave and the rows it took from a cache.
struct Said {
    turn: Turn,
    cached: u32,
}

impl Driver {
    fn new(inner: Inner) -> Self {
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        Self {
            state: HybridSchedulerState::new(inner).unwrap(),
            sender,
            receiver,
            rule: false,
        }
    }

    fn slot(&mut self) -> &mut decoder::DraftSlot {
        self.state.inner.draft_slot().expect("a draft is attached")
    }

    /// The draft proposes the tokens of the plain turn `plain` (the owner's
    /// tokens after it), forced through accept lengths 0..ROWS-1; the
    /// forced length of each cycle.
    fn force(&mut self, plain: &[u32]) -> Rc<RefCell<Vec<usize>>> {
        let vocab = self.state.inner.decoder.config.vocab_size as u32;
        let mut full = plain.to_vec();
        full.push(0);
        let ks: Rc<RefCell<Vec<usize>>> = Rc::default();
        self.slot().forced = Some(forced(full, vocab, Rc::clone(&ks)));
        ks
    }

    /// Starts a greedy turn of `owner` over `tokens`; a drafted model's
    /// proposal records start again.
    fn send(&mut self, owner: &str, tokens: &[u32], max_new: i32, speculate: bool) -> Reply {
        if let Some(slot) = self.state.inner.draft_slot() {
            slot.proposals.clear();
            slot.offered.clear();
            slot.chosen.clear();
        }
        let (command, rx) = if self.rule && speculate {
            let config = ChatConfig {
                max_new_tokens: Some(max_new),
                temperature: Some(0.0),
                enable_mtp: Some(true),
                ..Default::default()
            };
            start_with(owner, tokens, config)
        } else {
            start(owner, tokens, max_new, speculate)
        };
        assert!(self.sender.send(command).is_ok());
        rx
    }

    fn finish(&mut self, owner: &str, rx: Reply) -> Said {
        let result = drive_all(&mut self.state, &mut self.receiver, &mut [rx])
            .remove(0)
            .unwrap();
        let cached = result.cached_tokens;
        Said {
            turn: turn_of(&self.state, owner, result),
            cached,
        }
    }

    fn turn(&mut self, owner: &str, tokens: &[u32], max_new: i32, speculate: bool) -> Said {
        let rx = self.send(owner, tokens, max_new, speculate);
        self.finish(owner, rx)
    }

    /// A turn that asks for the draft's cycle; `at_first` gets the model
    /// right after the turn's first proposal.
    fn drafted(
        &mut self,
        owner: &str,
        tokens: &[u32],
        max_new: i32,
        at_first: impl FnOnce(&mut Inner),
    ) -> Said {
        let mut rx = self.send(owner, tokens, max_new, true);
        let mut steps = 0;
        while self.slot().offered.is_empty() {
            assert!(
                rx.try_recv().is_err(),
                "{owner}: the turn ended before it proposed"
            );
            assert!(matches!(
                self.state.drive(&mut self.receiver),
                LoopControl::Continue
            ));
            steps += 1;
            assert!(steps < 4096, "{owner}: no proposal");
        }
        at_first(&mut self.state.inner);
        self.finish(owner, rx)
    }

    fn seq(&self, owner: &str) -> u32 {
        self.state.owner_sequences[owner]
    }
}

fn with_draft(mut inner: Inner, draft: &Arc<DFlash2Model>) -> Inner {
    inner.set_draft(Some(Arc::clone(draft))).unwrap();
    inner
}

fn context(inner: &Inner) -> &DFlash2ContextCache {
    inner.draft_parts().expect("a draft is attached").1
}

/// The context a turn of `tokens` restored at row `restored` holds at its
/// first proposal when no persisted 4-bit `DraftContextWindow` accompanied the
/// restored state: the rows below `restored` counted only, then the rows of
/// the ring from its prefill's taps. The taps come from a cold prefill of
/// `tokens` on `model`, whose passes end where the restored turn's do and
/// carry the same bits from `restored` on.
fn rebuilt(
    model: Inner,
    draft: &Arc<DFlash2Model>,
    tokens: &[u32],
    restored: usize,
) -> DFlash2ContextCache {
    let mut cold = tapped(model, draft);
    let (cached, _) = turn(&mut cold, 1, tokens);
    assert_eq!(cached, 0, "the reference prefills cold");
    let passes = cold.decoder.take_hidden_taps();
    let mut context = DFlash2ContextCache::new(&draft.config);
    context.record_only(&tokens[..restored]).unwrap();
    decoder::follow_history(draft, &mut context, &passes, tokens).unwrap();
    context
}

/// The context a turn of `tokens` restored at row `restored` holds at its
/// first proposal when a persisted 4-bit `DraftContextWindow` accompanied the
/// restored state (e.g. RAM restore after a drafted turn): rows `0..restored`
/// are rehydrated from the 4-bit quantized window captured at `restored`, then
/// the post-restore prefill taps `restored..tokens.len()` are appended.
fn rebuilt_with_draft_window(
    make_model: impl Fn() -> Inner,
    draft: &Arc<DFlash2Model>,
    tokens: &[u32],
    restored: usize,
) -> DFlash2ContextCache {
    use mlx_core::models::qwen3_5::dflash2::DRAFT_RING_GUARD_SLOTS;
    use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
    use mlx_core::models::qwen4_exp::prefix_state::{
        PackedDraftWindow, restore_dflash2_context_from_packed,
    };

    let mut prefix_cold = tapped(make_model(), draft);
    let (cached_prefix, _) = turn(&mut prefix_cold, 1, &tokens[..restored]);
    assert_eq!(cached_prefix, 0, "the prefix reference prefills cold");
    let prefix_passes = prefix_cold.decoder.take_hidden_taps();
    let width = draft.config.context_width();
    let slots = draft.config.sliding_window as u32;
    let mut win = DraftContextWindow::new(width, slots).unwrap();
    for pass in &prefix_passes {
        let rows = pass.rows().unwrap();
        let pass_end = pass.first + rows;
        if pass.first >= restored || rows == 0 {
            continue;
        }
        let lo = pass.first;
        let hi = restored.min(pass_end);
        let sliced: Vec<MxArray> = pass
            .hidden
            .iter()
            .map(|layer| {
                layer
                    .slice_axis(1, (lo - pass.first) as i64, (hi - pass.first) as i64)
                    .unwrap()
            })
            .collect();
        let fused = draft.fuse_context(&sliced).unwrap();
        if win.end() != lo as u32 {
            win.restart(lo as u32);
        }
        win.store_rows(&fused, lo as u32).unwrap();
    }
    assert_eq!(
        win.end() as usize,
        restored,
        "prefix reference taps cover up to {restored}"
    );
    let fp = draft.context_fusion_fingerprint_32().unwrap();
    let packed = PackedDraftWindow::from_window(&win, fp)
        .unwrap()
        .expect("non-empty reference draft context window");

    let mut cold = tapped(make_model(), draft);
    let (cached, _) = turn(&mut cold, 1, tokens);
    assert_eq!(cached, 0, "the reference prefills cold");
    let passes = cold.decoder.take_hidden_taps();
    let fresh = DFlash2ContextCache::new_with_guard_slots(&draft.config, DRAFT_RING_GUARD_SLOTS);
    let mut context =
        restore_dflash2_context_from_packed(fresh, draft, &packed, &tokens[..restored]).unwrap();
    decoder::follow_history(draft, &mut context, &passes, tokens).unwrap();
    context
}

/// Every object file of the one namespace under `root`: name and bytes,
/// by name.
fn objects(root: &Root) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = std::fs::read_dir(root.namespace())
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".safetensors"))
        .map(|name| {
            let bytes = std::fs::read(root.namespace().join(&name)).unwrap();
            (name, bytes)
        })
        .collect();
    out.sort();
    out
}

/// Every `.coldseg` segment file of the one namespace under `root`: name and
/// bytes, by name.
fn segments(root: &Root) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<(String, Vec<u8>)> = std::fs::read_dir(root.namespace())
        .unwrap()
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".coldseg"))
        .map(|name| {
            let bytes = std::fs::read(root.namespace().join(&name)).unwrap();
            (name, bytes)
        })
        .collect();
    out.sort();
    out
}

/// An object file's header (its JSON; a block's metadata map has no fixed
/// key order) and the bytes after it.
fn object_parts(bytes: &[u8]) -> (serde_json::Value, &[u8]) {
    let mut len = [0u8; 8];
    len.copy_from_slice(&bytes[..8]);
    let end = 8 + u64::from_le_bytes(len) as usize;
    (
        serde_json::from_slice(&bytes[8..end]).unwrap(),
        &bytes[end..],
    )
}

/// The parts of a state record that the turns alone decide: its header less
/// `last_used` and the checksum over it, and its payload. `last_used` is the
/// store's stamp when the write goes out (`label_of` in `Disk::write`):
/// before the turn's end restamps its replay state (`end_use`) when the turn
/// outlasts `DELAY`, after it otherwise.
fn record_parts(bytes: &[u8]) -> (serde_json::Value, &[u8]) {
    let (mut header, payload) = object_parts(bytes);
    let meta = header["__metadata__"]
        .as_object_mut()
        .expect("a state record's header has its metadata");
    assert!(meta.remove("last_used").is_some(), "a recency stamp");
    assert!(meta.remove("checksum").is_some(), "a checksum");
    (header, payload)
}

fn concat(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

/// Finds a prompt of `len` words whose plain greedy turn runs all `max_new`
/// tokens and returns that prompt together with the `Driver` and `Said` so
/// callers never re-run the first turn.
fn full_length_driver(
    make: impl Fn() -> Inner,
    len: usize,
    max_new: i32,
    seed: u32,
) -> (Vec<u32>, Driver, Said) {
    for k in 0..16 {
        let tokens = prompt(len, seed + 17 * k);
        let mut driver = Driver::new(make());
        let said = driver.turn("a", &tokens, max_new, false);
        if said.turn.finish == "length" {
            return (tokens, driver, said);
        }
    }
    panic!("no prompt ran {max_new} tokens");
}

struct LayerRowsSnapshot {
    shape: Vec<i64>,
    keys: Vec<u32>,
    values: Vec<u32>,
}

struct RowsSnapshot {
    logical_len: i32,
    token_history: Vec<u32>,
    layers: Vec<Option<LayerRowsSnapshot>>,
}

fn snapshot_rows(cache: &DFlash2ContextCache) -> RowsSnapshot {
    let bits = |a: &MxArray| -> Vec<u32> { f32s(a).iter().map(|v| v.to_bits()).collect() };
    let layers = cache
        .window_views()
        .into_iter()
        .map(|opt| {
            opt.map(|(k, v)| LayerRowsSnapshot {
                shape: k.shape().unwrap().to_vec(),
                keys: bits(&k),
                values: bits(&v),
            })
        })
        .collect();
    RowsSnapshot {
        logical_len: cache.logical_len(),
        token_history: cache.token_history().to_vec(),
        layers,
    }
}

fn assert_rows_match_snapshot(got: &DFlash2ContextCache, want: &RowsSnapshot, what: &str) {
    assert_eq!(got.logical_len(), want.logical_len, "{what}: length");
    assert_eq!(
        got.token_history(),
        want.token_history.as_slice(),
        "{what}: tokens"
    );
    let bits = |a: &MxArray| -> Vec<u32> { f32s(a).iter().map(|v| v.to_bits()).collect() };
    let got_views = got.window_views();
    assert_eq!(got_views.len(), want.layers.len(), "{what}: layers");
    for (layer, (got, want)) in got_views.iter().zip(&want.layers).enumerate() {
        let same = match (got, want) {
            (Some((gk, gv)), Some(want_layer)) => {
                gk.shape().unwrap().as_ref() == want_layer.shape.as_slice()
                    && bits(gk) == want_layer.keys
                    && bits(gv) == want_layer.values
            }
            (None, None) => true,
            _ => false,
        };
        assert!(same, "{what}: layer {layer}: the K/V rows");
    }
}

struct PersistentCacheBaseline {
    draft: Arc<DFlash2Model>,
    first: Vec<u32>,
    a1: Turn,
    of_b: Vec<u32>,
    b: Turn,
    second: Vec<u32>,
    a2: Turn,
    third: Vec<u32>,
    plain3: Turn,
    namespace: String,
    plain_files: Vec<(String, Vec<u8>)>,
    plain_segments: Vec<(String, Vec<u8>)>,
    kv_fingerprint: mlx_paged_attn::ColdCacheFingerprint,
    kv_layout: mlx_paged_attn::ColdCacheLayout,
    want_b: RowsSnapshot,
    want3: RowsSnapshot,
    want3_with_draft_window: RowsSnapshot,
}

fn persistent_cache_baseline() -> &'static PersistentCacheBaseline {
    static BASELINE: std::sync::OnceLock<PersistentCacheBaseline> = std::sync::OnceLock::new();
    BASELINE.get_or_init(|| {
        let _host = memory::scoped_fixture_host();
        let model = || chat_model(reuse_over(direct_inner()));
        let c = super::route_step::moe_shape_config();
        let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));
        // The plain reference turns attach the draft but never speculate, so
        // the baseline store uses the same decode-prefix pass-invariant key
        // policy as the drafted run.
        let (first, plain_root, mut plain, a1) = {
            let mut found = None;
            for k in 0..16 {
                let tokens = prompt(66, 3 + 17 * k);
                let root = Root::new();
                let mut driver = Driver::new(with_draft(on_disk(model(), &root), &draft));
                let said = driver.turn("a", &tokens, 4, false);
                if said.turn.finish == "length" {
                    found = Some((tokens, root, driver, said));
                    break;
                }
            }
            found.expect("no prompt ran 4 tokens")
        };
        settle(&mut plain.state.inner);
        let h1 = a1.turn.tokens.clone();
        let of_b = concat(&[&h1, &prompt(1, 21)]);
        let b = plain.turn("b", &of_b, 4, false);
        settle(&mut plain.state.inner);
        let second = concat(&[&h1, &prompt(30, 23)]);
        let a2 = plain.turn("a", &second, 6, false);
        settle(&mut plain.state.inner);
        assert_eq!(b.cached as usize, RESTORED, "plain: b restores a1's state");
        assert_eq!(a2.cached as usize, h1.len(), "plain: a2 resumes its row");
        let kv_fingerprint = disk(&plain.state.inner).tier().kv_fingerprint;
        let pool = plain
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .layer_kv_pool();
        let (key_bytes, value_bytes) = pool.block_blob_bytes().unwrap();
        let kv_layout = mlx_paged_attn::ColdCacheLayout {
            block_size: pool.block_size(),
            num_layers: pool.num_layers() as u32,
            num_kv_heads: pool.config().num_kv_heads,
            head_size: pool.config().head_size,
            cache_dtype: format!("{:?}", pool.cache_dtype()),
            key_bytes_per_layer: usize::try_from(key_bytes).unwrap(),
            value_bytes_per_layer: usize::try_from(value_bytes).unwrap(),
        };
        drop(plain);

        let namespace = plain_root
            .namespace()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let plain_files = objects(&plain_root);
        let plain_segments = segments(&plain_root);

        let third = concat(&[&h1, &prompt(5, 29)]);
        let mut reference = Driver::new(with_draft(on_disk(model(), &plain_root), &draft));
        let plain3 = reference.turn("a", &third, 6, false);
        let restored = reference
            .state
            .inner
            .telemetry
            .disk_restored
            .load(Ordering::Relaxed);
        assert_eq!(
            (plain3.cached as usize, restored),
            (RESTORED, 1),
            "plain store, reference model: restored from disk"
        );
        drop(reference);

        let want_b = snapshot_rows(&rebuilt_with_draft_window(model, &draft, &of_b, RESTORED));
        let want3 = snapshot_rows(&rebuilt(model(), &draft, &third, RESTORED));
        let want3_with_draft_window =
            snapshot_rows(&rebuilt_with_draft_window(model, &draft, &third, RESTORED));
        PersistentCacheBaseline {
            draft,
            first,
            a1: a1.turn,
            of_b,
            b: b.turn,
            second,
            a2: a2.turn,
            third,
            plain3: plain3.turn,
            namespace,
            plain_files,
            plain_segments,
            kv_fingerprint,
            kv_layout,
            want_b,
            want3,
            want3_with_draft_window,
        }
    })
}

/// The server's request (no depth: the model's rule sets each verify's
/// rows) on a drafted turn whose first proposals are refused and later ones
/// right, then a plain turn on the same live row. The rule picks more than
/// one row count; the drafted turn gives the plain
/// turn's text and tokens and leaves its history and pages; after the plain
/// turn every state array, page, scale and index block equals the plain
/// model's.
#[test]
fn rows_from_the_rule_leave_the_plain_state() {
    let _host = memory::scoped_fixture_host();
    const FIRST: i32 = 24;
    const SECOND: i32 = 8;
    // The first cycles' proposals are all refused, so the rule's rows fall;
    // every later one is right.
    const REFUSED: usize = 8;
    let model = || chat_model(reuse_over(direct_inner()));
    let c = super::route_step::moe_shape_config();
    let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));
    let (first, mut plain, plain1) = full_length_driver(model, 40, FIRST, 5);
    let mut run = Driver::new(with_draft(model(), &draft));
    run.rule = true;
    let vocab = c.vocab_size as u32;
    let mut full = plain1.turn.tokens.clone();
    full.push(0);
    let ks: Rc<RefCell<Vec<usize>>> = Rc::default();
    let record = Rc::clone(&ks);
    run.slot().forced = Some(Box::new(move |position, ids: &[u32]| {
        let k = if record.borrow().len() < REFUSED {
            0
        } else {
            ROWS - 1
        };
        record.borrow_mut().push(k);
        (0..ids.len())
            .map(|i| match full.get(position + 1 + i) {
                Some(&t) if i < k => t,
                Some(&t) => (t + 1) % vocab,
                None => 0,
            })
            .collect()
    }));
    let got1 = run.turn("a", &first, FIRST, true);
    let seq = run.seq("a");
    let rows: std::collections::BTreeSet<usize> =
        run.slot().chosen.iter().map(|chosen| chosen.4).collect();
    eprintln!(
        "rule rows {rows:?}; forced {:?}; offered {:?}",
        ks.borrow(),
        run.slot()
            .offered
            .iter()
            .map(|&(_, _, n)| n)
            .collect::<Vec<_>>()
    );
    assert!(
        rows.len() >= 2,
        "the rule picks more than one row count: {rows:?}"
    );
    let checked = assert_forced_accepts(run.slot(), seq, &ks.borrow(), "turn 1");
    assert!(
        checked >= ROWS - 1,
        "turn 1: {checked} drafted cycles checked"
    );
    assert_eq!(got1.turn, plain1.turn, "turn 1");
    assert_eq!(
        run.state.inner.decoder.history, plain.state.inner.decoder.history,
        "turn 1: history"
    );
    assert_eq!(
        run.state
            .inner
            .decoder
            .paged
            .as_ref()
            .map(|p| p.request_tokens()),
        plain
            .state
            .inner
            .decoder
            .paged
            .as_ref()
            .map(|p| p.request_tokens()),
        "turn 1: pages"
    );

    let second = concat(&[&plain1.turn.tokens, &prompt(3, 11)]);
    let plain2 = plain.turn("a", &second, SECOND, false);
    let got2 = run.turn("a", &second, SECOND, false);
    assert_eq!(got2.turn, plain2.turn, "turn 2");
    assert_eq!(
        (got2.cached, plain2.cached),
        (
            plain1.turn.tokens.len() as u32,
            plain1.turn.tokens.len() as u32
        ),
        "turn 2 resumes the live row"
    );
    super::route_step::assert_same_decoder_state(
        &mut run.state.inner.decoder,
        &mut plain.state.inner.decoder,
        "after the plain turn",
    );
}

/// Drafted turns on a model whose state store has its persistent tier: a
/// first turn of owner a, a turn of owner b on a new sequence restored from
/// the state turn a1 published (in memory), and owner a's next turn on its
/// live row. Each drafted turn's row reads the persistent tier, b's context
/// at its first proposal is the one rebuilt from its own prefill's taps,
/// and the store after the turns holds the files of the same turns run
/// without speculation on a load with the same decode-prefix key policy:
/// the state records' headers but their recency stamp and its
/// checksum, and their payloads byte for byte; every block object's header
/// and data (a block header's keys come in no fixed order, run to run). After a
/// restart (a new model over the same
/// directory) a turn of the conversation restores from disk: a drafted
/// model over either store rebuilds its context from its prefill's taps,
/// drafts and gives the plain text. A model with no draft is not eligible for
/// the decode-prefix key policy: it keeps pass-specific text keys and
/// cold-prefills the plain text instead of restoring the drafted store.
/// MUTATION: a new sequence keeps the context of the older turn → red (b's
/// context at its first proposal).
/// MUTATION: a drafted model's turn does not resume its live row (it
/// restores and publishes one more state) → red (the drafted turns' state
/// records: names).
#[test]
fn drafted_turns_keep_the_persistent_cache() {
    keeps_the_persistent_cache(false, false);
}

/// [`drafted_turns_keep_the_persistent_cache`] with a1's state written before
/// a1's end, as a turn that outlasts the write delay writes it: its record
/// has an older recency stamp than the plain one and is otherwise the same.
#[test]
fn drafted_turns_written_before_their_end_keep_the_persistent_cache() {
    keeps_the_persistent_cache(false, true);
}

/// [`drafted_turns_keep_the_persistent_cache`] with the server's request:
/// no depth, so the model's rule sets each verify's rows.
#[test]
fn drafted_turns_on_the_rows_rule_keep_the_persistent_cache() {
    keeps_the_persistent_cache(true, false);
}

/// The persistent cache proof, every drafted turn at 4 rows or on the
/// rows rule (`rule`); `early` writes a1's state before a1's end.
fn keeps_the_persistent_cache(rule: bool, early: bool) {
    let _host = memory::scoped_fixture_host();
    let model = || chat_model(reuse_over(direct_inner()));
    let base = persistent_cache_baseline();
    let draft = Arc::clone(&base.draft);
    let h1 = &base.a1.tokens;

    let drafted_root = Root::new();
    let mut run = Driver::new(with_draft(on_disk(model(), &drafted_root), &draft));
    run.rule = rule;
    let handle = disk(&run.state.inner).tier_handle();
    run.force(&base.a1.tokens);
    let got_a1 = if early {
        run.state.inner.disk.as_mut().unwrap().delay = std::time::Duration::ZERO;
        run.drafted("a", &base.first, 4, |inner| inner.step_disk_now())
    } else {
        run.turn("a", &base.first, 4, true)
    };
    let mode_a1 = run.state.inner.telemetry.mode(&handle);
    let offered_a1 = run.slot().offered.len();
    let mut ruled = vec![run.slot().chosen.len()];
    settle(&mut run.state.inner);
    run.force(&base.b.tokens);
    let got_b = run.drafted("b", &base.of_b, 4, |inner| {
        assert_rows_match_snapshot(
            context(inner),
            &base.want_b,
            "b, restored in memory: the context at its first proposal",
        );
    });
    let mode_b = run.state.inner.telemetry.mode(&handle);
    let offered_b = run.slot().offered.len();
    ruled.push(run.slot().chosen.len());
    settle(&mut run.state.inner);
    run.force(&base.a2.tokens);
    let got_a2 = run.turn("a", &base.second, 6, true);
    let mode_a2 = run.state.inner.telemetry.mode(&handle);
    let offered_a2 = run.slot().offered.len();
    ruled.push(run.slot().chosen.len());
    settle(&mut run.state.inner);
    let (seq_a, seq_b) = (run.seq("a"), run.seq("b"));
    let starts = run.slot().starts.clone();
    let taps = run.state.inner.decoder.hidden_tap_layers().is_none();
    drop(run);
    assert!(
        ruled.iter().all(|&calls| (calls > 0) == rule),
        "rule {rule}: the rows rule's calls per drafted turn: {ruled:?}"
    );

    let plain_files = &base.plain_files;
    let drafted_files = objects(&drafted_root);
    const RECORD: &str = ".dflash2_state.safetensors";
    let names = |files: &[(String, Vec<u8>)], records: bool| -> Vec<String> {
        files
            .iter()
            .filter(|(name, _)| !records || name.ends_with(RECORD))
            .map(|(name, _)| name.clone())
            .collect()
    };
    if early {
        let stamps = |files: &[(String, Vec<u8>)]| -> Vec<serde_json::Value> {
            files
                .iter()
                .filter(|(name, _)| name.ends_with(RECORD))
                .map(|(_, bytes)| object_parts(bytes).0["__metadata__"]["last_used"].clone())
                .collect()
        };
        assert_ne!(
            stamps(&drafted_files),
            stamps(plain_files),
            "a1's record written before a1's end: an older stamp"
        );
    }
    let states = names(plain_files, true).len();
    assert!(states >= 1, "the plain turns wrote a state");
    assert_eq!(
        names(&drafted_files, true),
        names(plain_files, true),
        "the drafted turns' state records: names"
    );
    assert_eq!(
        names(&drafted_files, false),
        names(plain_files, false),
        "the drafted turns' files: names"
    );
    for ((name, got), (_, want)) in drafted_files.iter().zip(plain_files) {
        let parts: fn(&[u8]) -> (serde_json::Value, &[u8]) = if name.ends_with(RECORD) {
            record_parts
        } else {
            object_parts
        };
        let ((got_header, got_data), (want_header, want_data)) = (parts(got), parts(want));
        assert_eq!(got_header, want_header, "{name}: the drafted turns' header");
        if name.ends_with(RECORD) {
            assert_eq!(
                got_data.len(),
                want_data.len(),
                "{name}: fixed state record span"
            );
            let trailer_at = got_data
                .windows(4)
                .position(|w| w == b"Q4DW")
                .expect("drafted state record carries Q4DW draft-window trailer");
            assert_eq!(
                &got_data[..trailer_at],
                &want_data[..trailer_at],
                "{name}: target cell payload bytes before Q4DW trailer match plain byte-for-byte"
            );
            assert!(
                want_data[trailer_at..].iter().all(|&b| b == 0),
                "{name}: plain state record has only zero padding after target cell payload"
            );
        } else {
            assert!(
                got_data == want_data,
                "{name}: the drafted turns' data: first differing byte {:?}, {} and {} bytes",
                got_data.iter().zip(want_data).position(|(a, b)| a != b),
                got_data.len(),
                want_data.len()
            );
        }
    }
    eprintln!(
        "store: {} files ({states} states, {} bytes) on both stores",
        plain_files.len(),
        plain_files
            .iter()
            .map(|(_, bytes)| bytes.len())
            .sum::<usize>()
    );

    assert_eq!(got_a1.turn, base.a1, "a1");
    assert_eq!(got_b.turn, base.b, "b");
    assert_eq!(got_a2.turn, base.a2, "a2");
    assert_eq!(got_b.cached as usize, RESTORED, "b restores a1's state");
    assert_eq!(got_a2.cached as usize, h1.len(), "a2 resumes its row");
    assert_eq!(
        [mode_a1, mode_b, mode_a2],
        [1, 1, 1],
        "every row: persistent"
    );
    assert!(
        offered_a1 > 0 && offered_b > 0 && offered_a2 > 0,
        "every turn drafted: {offered_a1}, {offered_b}, {offered_a2}"
    );
    assert_eq!(starts, [(seq_a, true), (seq_b, true), (seq_a, true)]);
    assert!(taps, "no layer is tapped after the turns");

    let plain_copy = Root::new();
    plain_copy.seed_namespace(&base.namespace, plain_files);
    plain_copy.seed_namespace(&base.namespace, &base.plain_segments);
    let drafted_reader = mlx_paged_attn::ColdSourceReader::open(&drafted_root.namespace()).unwrap();
    let plain_reader = mlx_paged_attn::ColdSourceReader::open(&plain_copy.namespace()).unwrap();
    let kv_keys = |reader: &mlx_paged_attn::ColdSourceReader| -> Vec<mlx_paged_attn::ColdCacheKey> {
        reader
            .entries()
            .unwrap()
            .into_iter()
            .filter(|entry| entry.group == mlx_paged_attn::ColdGroup::Kv)
            .map(|entry| entry.key)
            .collect()
    };
    let drafted_kv_keys = kv_keys(&drafted_reader);
    let plain_kv_keys = kv_keys(&plain_reader);
    assert!(!plain_kv_keys.is_empty(), "the plain turns wrote KV blocks");
    assert_eq!(
        drafted_kv_keys, plain_kv_keys,
        "the drafted turns' KV blocks: keys"
    );
    for key in plain_kv_keys {
        let got = drafted_reader
            .read_block(key, base.kv_fingerprint, &base.kv_layout)
            .unwrap_or_else(|| panic!("drafted store missing KV block {}", key.to_hex()));
        let want = plain_reader
            .read_block(key, base.kv_fingerprint, &base.kv_layout)
            .unwrap_or_else(|| panic!("plain store missing KV block {}", key.to_hex()));
        assert_eq!(
            got,
            want,
            "KV block {}: drafted store must match plain store",
            key.to_hex()
        );
    }
    // `early` changes only the drafted store, so the plain store's run is the
    // one `drafted_turns_keep_the_persistent_cache` already makes.
    for (name, root, attach, has_q4dw_trailer) in [
        ("drafted store, drafted model", &drafted_root, true, true),
        ("plain store, drafted model", &plain_copy, true, false),
        ("drafted store, plain model", &drafted_root, false, false),
    ]
    .into_iter()
    .filter(|(name, ..)| !(early && *name == "plain store, drafted model"))
    {
        let inner = on_disk(model(), root);
        let inner = if attach {
            with_draft(inner, &draft)
        } else {
            inner
        };
        let mut run = Driver::new(inner);
        run.rule = rule;
        let handle = disk(&run.state.inner).tier_handle();
        let got = if attach {
            let expected_ctx = if has_q4dw_trailer {
                &base.want3_with_draft_window
            } else {
                &base.want3
            };
            run.force(&base.plain3.tokens);
            run.drafted("a", &base.third, 6, |inner| {
                assert_rows_match_snapshot(
                    context(inner),
                    expected_ctx,
                    &format!("{name}: the context at the first proposal"),
                );
            })
        } else {
            run.turn("a", &base.third, 6, false)
        };
        assert_eq!(got.turn, base.plain3, "{name}: the plain text");
        let restored = run
            .state
            .inner
            .telemetry
            .disk_restored
            .load(Ordering::Relaxed);
        let feature_ineligible_no_draft = !attach
            && mlx_core::accelerator::host_has_metal()
            && run.state.inner.decoder.config.kv_format == mlx_core::transformer::KvFormat::Int8
            && !run.state.inner.single_pass_prefix_enabled();
        if feature_ineligible_no_draft {
            assert_eq!(
                (got.cached as usize, restored),
                (0, 0),
                "{name}: a no-draft load is not eligible for the decode-prefix key policy and keeps its own pass-specific store"
            );
        } else {
            assert_eq!(
                (got.cached as usize, restored),
                (RESTORED, 1),
                "{name}: restored from disk"
            );
        }
        assert_eq!(
            run.state.inner.telemetry.mode(&handle),
            1,
            "{name}: persistent"
        );
        if attach {
            let seq = run.seq("a");
            let records = run.slot();
            assert_eq!(records.starts, [(seq, true)], "{name}: drafted");
            assert!(!records.offered.is_empty(), "{name}: proposed");
            assert_eq!(
                !records.chosen.is_empty(),
                rule,
                "{name}: the rows rule ran"
            );
            assert_eq!(run.state.inner.decoder.hidden_tap_layers(), None);
        }
    }
}

/// A drafted turn, then a second turn on the same sequence. At the first
/// turn's end the context holds the turn's rows with the K/V a stepper's
/// own cycles over the same forced proposals give, and no layer is tapped.
/// The second turn resumes the live row, drafts, and at its first proposal
/// holds that context followed by its prompt's rows, as the stepper's
/// does. Then the app's regenerate (the same conversation again: the
/// history goes back to a stored state) and edit (the last message changed:
/// the history leaves the row inside its last turn). Each restores the
/// state turn 1 published, rebuilds the context from its own prefill's
/// taps, drafts, and gives the plain model's text and tokens for the same
/// turns.
/// MUTATION: the turn's end leaves the taps on → red (turn 1's end turns
/// the taps off).
#[test]
fn a_regenerate_and_an_edit_draft_on_a_rebuilt_context() {
    let _host = memory::scoped_fixture_host();
    const MAX_NEW: i32 = 12;
    let model = || chat_model(reuse_over(direct_inner()));
    let c = super::route_step::moe_shape_config();
    let draft = Arc::new(moe_draft(c.hidden_size, c.vocab_size, c.num_hidden_layers));
    let (first, mut plain, a1) = full_length_driver(model, 66, MAX_NEW, 9);
    let h1 = a1.turn.tokens.clone();
    let second = concat(&[&h1, &prompt(5, 31)]);
    let a2 = plain.turn("a", &second, MAX_NEW, false);
    let again = plain.turn("a", &second, MAX_NEW, false);
    let edited = concat(&[&h1, &prompt(5, 37)]);
    let edit = plain.turn("a", &edited, MAX_NEW, false);
    assert_eq!(
        [
            a2.cached as usize,
            again.cached as usize,
            edit.cached as usize
        ],
        [h1.len(), RESTORED, RESTORED],
        "plain: a2 resumes, the regenerate and the edit restore"
    );
    drop(plain);

    let mut run = Driver::new(with_draft(model(), &draft));
    let ks1 = run.force(&a1.turn.tokens);
    let got_a1 = run.turn("a", &first, MAX_NEW, true);
    assert_eq!(got_a1.turn, a1.turn, "a1");
    assert_eq!(
        run.state.inner.decoder.hidden_tap_layers(),
        None,
        "a1's end turns the taps off"
    );
    let seq = run.seq("a");
    let checked = assert_forced_accepts(run.slot(), seq, &ks1.borrow(), "a1");
    assert!(checked >= ROWS - 1, "a1: {checked} drafted cycles checked");

    let mut reference = tapped(model(), &draft);
    drafted_turn(
        &mut reference,
        seq,
        &first,
        ROWS,
        MAX_NEW as usize,
        Some(&h1[first.len()..]),
        true,
        nothing,
    );
    assert_eq!(
        context(&run.state.inner).token_history(),
        h1.as_slice(),
        "a1's end: the context holds the turn's rows"
    );
    assert_same_rows(
        context(&run.state.inner),
        context(&reference),
        "a1's end: the context",
    );
    finish(&mut reference);
    let (cached, _) = turn(&mut reference, seq, &second);
    assert_eq!(cached, h1.len(), "the reference resumes the live row");
    assert!(
        reference.draft_stepper(ROWS).unwrap().is_some(),
        "the reference follows its history"
    );

    let ks2 = run.force(&a2.turn.tokens);
    let got_a2 = run.drafted("a", &second, MAX_NEW, |inner| {
        assert_same_rows(
            context(inner),
            context(&reference),
            "a2's first proposal: the context",
        );
    });
    drop(reference);
    assert_eq!(got_a2.turn, a2.turn, "a2");
    assert_eq!(got_a2.cached as usize, h1.len(), "a2 resumes the live row");
    let checked = assert_forced_accepts(run.slot(), seq, &ks2.borrow(), "a2");
    assert!(checked >= 1, "a2: {checked} drafted cycles checked");
    assert_eq!(run.state.inner.decoder.hidden_tap_layers(), None);
    for (name, tokens, plain_turn) in [
        ("the regenerate", &second, &again),
        ("the edit", &edited, &edit),
    ] {
        let want = rebuilt(model(), &draft, tokens, RESTORED);
        let ks = run.force(&plain_turn.turn.tokens);
        let got = run.drafted("a", tokens, MAX_NEW, |inner| {
            assert_same_rows(
                context(inner),
                &want,
                &format!("{name}: the context at its first proposal"),
            );
        });
        assert_eq!(got.turn, plain_turn.turn, "{name}");
        assert_eq!(got.cached as usize, RESTORED, "{name}: restored");
        assert_eq!(run.seq("a"), seq, "{name}: the same sequence");
        let checked = assert_forced_accepts(run.slot(), seq, &ks.borrow(), name);
        assert!(checked >= 1, "{name}: {checked} drafted cycles checked");
        assert_eq!(
            context(&run.state.inner).token_history(),
            got.turn.tokens.as_slice(),
            "{name}: the context ends on the turn's rows"
        );
        assert_eq!(run.state.inner.decoder.hidden_tap_layers(), None);
    }
    assert_eq!(run.slot().starts, [(seq, true); 4]);
}

/// Per-request `perfMetrics` makes a Qwen4 scheduled turn carry the
/// scheduler's TTFT parts and decode-gap counters: its Legacy judge policy no
/// longer suppresses the TurnClock accounting.
#[test]
fn scheduled_turn_reports_perf_metrics_ttft_parts_and_gap_causes() {
    let _host = memory::scoped_fixture_host();
    let mut state = HybridSchedulerState::new(chat_model(reuse_over(direct_inner()))).unwrap();
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let config = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        perf_metrics: Some(true),
        ..Default::default()
    };
    let (command, rx) = start_with("perf", &prompt(24, 1), config);
    assert!(sender.send(command).is_ok());
    let result = drive_all(&mut state, &mut receiver, &mut [rx])
        .remove(0)
        .unwrap();
    let performance = result.performance.expect("performance metrics");
    let parts = performance.ttft_parts_ms.expect("ttftPartsMs");
    assert!(
        parts.own_prefill > 0.0,
        "the legacy turn's own prefill was accounted: {parts:?}"
    );
    let causes = performance.decode_gap_causes.expect("decodeGapCauses");
    assert_eq!(causes.claim_wait, 0, "no ledger claim wait: {causes:?}");
    assert_eq!(
        causes.pool_release, 0,
        "no ledger pool releases: {causes:?}"
    );
    assert_eq!(causes.replan, 0, "no ledger replans: {causes:?}");
    let grow = performance.pool_grow.expect("poolGrow");
    assert_eq!(
        grow.count, 0,
        "the fixed fixture pool does not grow: {grow:?}"
    );
}

/// The turn's admission baseline is taken before its prefix/page allocation,
/// so a Qwen4 turn that grows the paged pool carries the grow timings in
/// `PerformanceMetrics::poolGrow`; a turn on a fixed pool reports present
/// zero counters rather than omitting the field.
#[test]
fn scheduled_turn_reports_perf_metrics_pool_grow_delta() {
    let _host = memory::scoped_fixture_host();
    let mut inner = chat_model(reuse_over(direct_inner()));
    let c = inner.decoder.config.clone();
    let mut pool = paged::create_with_blocks(&c, 1, 8).unwrap();
    pool.set_extent_growth(1);
    pool.set_grow_headroom_probe_override(Some(Arc::new(Ok)));
    inner.decoder.paged = Some(pool);
    let mut state = HybridSchedulerState::new(inner).unwrap();
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let config = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        perf_metrics: Some(true),
        ..Default::default()
    };
    let (command, rx) = start_with("pool-grow", &prompt(40, 1), config);
    assert!(sender.send(command).is_ok());
    let result = drive_all(&mut state, &mut receiver, &mut [rx])
        .remove(0)
        .unwrap();
    let performance = result.performance.expect("performance metrics");
    let grow = performance.pool_grow.expect("poolGrow");
    assert!(
        grow.count > 0,
        "the 1-block pool must grow for a 40-token turn: {grow:?}"
    );
    assert!(
        grow.total_ms >= grow.drain_ms && grow.total_ms >= grow.grow_ms,
        "total must cover drain and grow: {grow:?}"
    );
    assert!(
        state
            .inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .pool_grow_totals()
            .count
            >= grow.count,
        "the adapter's cumulative count covers the turn's delta"
    );
}

/// Cheap telemetry (`itl_ms`, `ttft_parts_ms`, `decode_gap_causes`, `pool_grow`,
/// `prefix_match_source`) is populated whenever `reportPerformance: true` even
/// with `perfMetrics: false`, while expensive phase profiling (`profile_phases`)
/// and counted Jinja shadow renders (`prompt_parts`) stay off.
#[test]
fn scheduled_turn_report_performance_populates_cheap_telemetry_without_phase_profiling() {
    let _host = memory::scoped_fixture_host();
    let mut state = HybridSchedulerState::new(chat_model(reuse_over(direct_inner()))).unwrap();
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let config = ChatConfig {
        max_new_tokens: Some(8),
        temperature: Some(0.0),
        report_performance: Some(true),
        perf_metrics: Some(false),
        ..Default::default()
    };
    let p1 = prompt(24, 3);
    let (command, rx) = start_with("cheap-telemetry", &p1, config.clone());
    assert!(sender.send(command).is_ok());
    let result = drive_all(&mut state, &mut receiver, &mut [rx])
        .remove(0)
        .unwrap();
    assert!(
        result.prompt_parts.is_none(),
        "prompt_parts must stay off when perf_metrics=false"
    );
    let performance = result.performance.expect("performance metrics");
    assert!(
        performance.profile_phases.is_none(),
        "profile_phases must stay off when perf_metrics=false"
    );
    let itl = performance
        .itl_ms
        .expect("itlMs populated on reportPerformance");
    assert!(itl.samples > 0, "expected ITL samples, got {itl:?}");
    let parts = performance
        .ttft_parts_ms
        .expect("ttftPartsMs populated on reportPerformance");
    assert!(parts.own_prefill > 0.0, "own_prefill accounted: {parts:?}");
    let _causes = performance
        .decode_gap_causes
        .expect("decodeGapCauses populated on reportPerformance");
    let grow = performance
        .pool_grow
        .expect("poolGrow populated on reportPerformance");
    assert_eq!(grow.count, 0, "fixed pool does not grow: {grow:?}");
    assert_eq!(
        performance.prefix_match_source.as_deref(),
        Some("none"),
        "fresh turn must report prefix_match_source=none"
    );
}
