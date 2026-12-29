//! What a streaming turn's progress reads before its prefill in the
//! scheduled lane: the wait freezes at pickup, `prepare` covers the prefix
//! preparation, `slot` only a real lane or memory wait, and the phase never
//! moves back from `prefill`.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::governor::governor::harness::{G, model};
use mlx_core::engine::hybrid_scheduler::*;
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::engine::napi_glue::chat_stream_plumbing;
use mlx_core::engine::progress::TurnProgress;
use mlx_core::engine::types::ChatConfig;
use mlx_core::engine::types::{ChatStreamChunk, ChatStreamProgress};
use mlx_core::model_thread::LoopControl;
use mlx_core::models::qwen3_5::model::Qwen35Inner;
use mlx_core::models::qwen3_5_moe::model::Qwen35MoeInner;
use mlx_core::tokenizer::ChatMessage;
use mlx_core::tokenizer::Qwen3Tokenizer;

type Receiver<C> = tokio::sync::mpsc::UnboundedReceiver<ModelCommand<C>>;
type Sender<C> = tokio::sync::mpsc::UnboundedSender<ModelCommand<C>>;

/// Word-level tokens `t0`..`t15`; the template prints each message's text.
fn content_tokenizer() -> Arc<Qwen3Tokenizer> {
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
        Qwen3Tokenizer::from_tokenizer(
            tokenizer,
            Some("{% for m in messages %}{{ m['content'] }} {% endfor %}".to_string()),
        )
        .expect("tokenizer"),
    )
}

fn registration() -> mlx_core::engine::governor::governor::ModelGuard<'static> {
    super::tests::roomy_governor()
        .1
        .register_model(model(16 * G, 0))
        .expect("register")
}

fn dense() -> HybridSchedulerState<Qwen35Inner> {
    let mut inner = mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_inner(0x5730_0101);
    inner.tokenizer = Some(content_tokenizer());
    inner.memory_registration = Some(registration());
    inner.grant_scheduled_lanes(4);
    let mut state = HybridSchedulerState::new(inner).expect("scheduler");
    state.enabled = true;
    state
}

fn moe() -> HybridSchedulerState<Qwen35MoeInner> {
    let mut inner = mlx_core::models::qwen3_5::model::scheduled_mtp::seeded_moe_inner(0x5730_0102);
    inner.tokenizer = Some(content_tokenizer());
    inner.memory_registration = Some(registration());
    inner.grant_scheduled_lanes(4);
    let mut state = HybridSchedulerState::new(inner).expect("scheduler");
    state.enabled = true;
    state
}

/// `len` words starting at `t{first}`.
fn prompt(len: usize, first: usize) -> Vec<ChatMessage> {
    let text = (0..len)
        .map(|i| format!("t{}", (first + i) % 15 + 1))
        .collect::<Vec<_>>()
        .join(" ");
    vec![
        serde_json::from_value(serde_json::json!({"role": "user", "content": text}))
            .expect("message"),
    ]
}

fn config(owner: &str, max_new_tokens: i32) -> ChatConfig {
    ChatConfig {
        max_new_tokens: Some(max_new_tokens),
        temperature: Some(0.0),
        enable_mtp: Some(false),
        max_consecutive_tokens: Some(0),
        max_ngram_repeats: Some(0),
        reasoning_effort: Some("none".to_string()),
        cache_owner_id: Some(owner.to_string()),
        ..ChatConfig::default()
    }
}

struct Stream {
    command: Option<ChatCmd>,
    progress: Arc<TurnProgress>,
    rx: mlx_core::model_thread::StreamRx<ChatStreamChunk>,
    done: Option<ChatStreamChunk>,
    created: Instant,
}

impl Stream {
    fn new(owner: &str, messages: Vec<ChatMessage>, max_new_tokens: i32) -> Self {
        let (plumbing, rx) = chat_stream_plumbing();
        let command = ChatCmd::StreamSessionStart {
            messages,
            config: config(owner, max_new_tokens),
            stream_tx: plumbing.stream_tx,
            cancelled: plumbing.cancelled,
        };
        Self {
            command: Some(command),
            progress: Arc::clone(&plumbing.handle.progress),
            rx,
            done: None,
            created: Instant::now(),
        }
    }

    fn send<C>(&mut self, sender: &Sender<C>) {
        let command = self.command.take().expect("sent once");
        assert!(sender.send(ModelCommand::from_chat(command)).is_ok());
    }

    fn snapshot(&self) -> ChatStreamProgress {
        self.progress.snapshot()
    }

    /// Reads the chunks so far; whether the turn ended.
    fn poll(&mut self) -> bool {
        while let Ok(chunk) = self.rx.try_recv() {
            let chunk = chunk.unwrap_or_else(|error| panic!("turn failed: {}", error.reason));
            if chunk.done {
                self.done = Some(chunk);
            }
        }
        self.done.is_some()
    }
}

/// One finished sync turn of `owner` over `messages`: its blocks are in the
/// prefix cache afterwards.
fn finish_sync<B: HybridSchedulerBackend>(
    state: &mut HybridSchedulerState<B>,
    owner: &str,
    messages: Vec<ChatMessage>,
) {
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (reply, mut result) = tokio::sync::oneshot::channel();
    let command = ChatCmd::SessionStart {
        messages,
        config: config(owner, 2),
        reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    assert!(sender.send(ModelCommand::from_chat(command)).is_ok());
    drop(sender);
    for _ in 0..64 {
        if let Ok(reply) = result.try_recv() {
            reply.unwrap_or_else(|error| panic!("seed turn failed: {}", error.reason));
            return;
        }
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    }
    panic!("the seed turn did not finish");
}

/// Drives with the channel closed until every stream ended.
fn drive_to_end<B: HybridSchedulerBackend>(
    state: &mut HybridSchedulerState<B>,
    receiver: &mut Receiver<B::FamilyCommand>,
    streams: &mut [&mut Stream],
    mut each_pass: impl FnMut(&[&mut Stream]),
) {
    for _ in 0..256 {
        if streams.iter_mut().all(|stream| stream.poll()) {
            return;
        }
        if matches!(state.drive(receiver), LoopControl::Break) {
            break;
        }
        each_pass(streams);
    }
    assert!(
        streams.iter_mut().all(|stream| stream.poll()),
        "every stream ends"
    );
}

fn skip(test: &str) -> bool {
    mlx_core::test_support::paged_prefill_unsupported(test)
        || !mlx_core::models::qwen3_5::dflash2_decode::tests::metal_is_default_device()
}

/// P-T2: B arrives while A's step runs. Its wait counts from its creation to
/// the pass that takes it off the channel, and stays frozen while B
/// prepares. Mutation P2 (pickup marked at `begin_prefill` only) -> red.
#[test]
fn a_command_sent_during_a_step_waits_until_the_next_pass() {
    if skip("a_command_sent_during_a_step_waits_until_the_next_pass") {
        return;
    }
    let mut state = dense();
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut a = Stream::new("a", prompt(20, 0), 8);
    a.send(&sender);
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    assert!(!a.poll(), "A still runs");

    let mut b = Stream::new("b", prompt(20, 3), 2);
    let mut command = b.command.take();
    let in_step = sender.clone();
    assert!(state.step_after_snapshot(|| {
        if let Some(command) = command.take() {
            assert!(in_step.send(ModelCommand::from_chat(command)).is_ok());
            std::thread::sleep(Duration::from_millis(30));
        }
    }));
    let unpicked = b.snapshot();
    assert_eq!(unpicked.phase, "queued");
    assert_eq!((unpicked.slot_ms, unpicked.prepare_ms), (None, None));

    let reads = Arc::new(Mutex::new(Vec::new()));
    let hook_reads = Arc::clone(&reads);
    let b_progress = Arc::clone(&b.progress);
    state.after_prefix_prepare = Some(Box::new(move || {
        let first = b_progress.snapshot();
        if first.phase != "prepare" {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
        let second = b_progress.snapshot();
        hook_reads
            .lock()
            .unwrap()
            .push((first.wait_ms, second.wait_ms));
    }));
    drop(sender);
    drive_to_end(&mut state, &mut receiver, &mut [&mut a, &mut b], |_| {});

    let reads = reads.lock().unwrap().clone();
    assert_eq!(reads.len(), 1, "B prepared once: {reads:?}");
    let (first, second) = reads[0];
    assert!(first >= 30.0, "B waited out A's step: {first} ms");
    assert_eq!(first, second, "the wait is frozen at pickup");
    let done = b.snapshot();
    assert_eq!(done.wait_ms, first);
    assert!(done.prepare_ms.is_some_and(|ms| ms >= 20.0), "{done:?}");
}

/// P-T3: A (on a registered prefix) and B arrive in one pass. While A's
/// prefix prepare runs, B waits on the busy thread: `queued`, not `slot`.
/// Mutation P3 (`receive` enters `slot`) -> red.
#[test]
fn a_busy_model_thread_is_not_a_slot_wait() {
    if skip("a_busy_model_thread_is_not_a_slot_wait") {
        return;
    }
    let mut state = moe();
    finish_sync(&mut state, "seed", prompt(40, 0));
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut a = Stream::new("a", prompt(44, 0), 2);
    let mut b = Stream::new("b", prompt(20, 5), 2);
    a.send(&sender);
    b.send(&sender);
    drop(sender);

    let seen = Arc::new(Mutex::new(Vec::new()));
    let hook_seen = Arc::clone(&seen);
    let (a_progress, b_progress) = (Arc::clone(&a.progress), Arc::clone(&b.progress));
    state.after_prefix_prepare = Some(Box::new(move || {
        let a = a_progress.snapshot();
        if a.phase == "prepare" {
            hook_seen.lock().unwrap().push((a, b_progress.snapshot()));
        }
    }));
    drive_to_end(&mut state, &mut receiver, &mut [&mut a, &mut b], |_| {});

    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1, "A prepared once");
    let (a_seen, b_seen) = &seen[0];
    assert!(
        a_seen.cached_tokens.is_some_and(|n| n > 0),
        "A restores the seed's prefix: {a_seen:?}"
    );
    assert_eq!(b_seen.phase, "queued", "B waits on the busy thread");
    assert_eq!(b_seen.slot_ms, Some(0.0), "B was picked up: {b_seen:?}");
    assert_eq!(b.snapshot().slot_ms, Some(0.0), "B never waited for a slot");
}

/// P-T4: one lane. B waits for it in `slot` while A runs and counts that
/// time. Mutation P4 (no mark at the lane break) -> red.
#[test]
fn a_turn_behind_full_lanes_waits_for_a_slot() {
    if skip("a_turn_behind_full_lanes_waits_for_a_slot") {
        return;
    }
    let mut state = dense();
    state.set_max_num_seqs_for_test(1);
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut a = Stream::new("a", prompt(20, 0), 6);
    let mut b = Stream::new("b", prompt(20, 4), 2);
    a.send(&sender);
    b.send(&sender);
    drop(sender);
    let mut b_snaps = Vec::new();
    drive_to_end(
        &mut state,
        &mut receiver,
        &mut [&mut a, &mut b],
        |streams| {
            if streams[0].done.is_none() {
                b_snaps.push(streams[1].snapshot());
            }
        },
    );
    assert!(!b_snaps.is_empty());
    assert!(
        b_snaps
            .iter()
            .all(|snap| snap.phase == "slot" && snap.slot_reason.as_deref() == Some("lane")),
        "B waits for a full lane with slot_reason == Some(\"lane\") while A runs: {b_snaps:?}"
    );
    let done = b.snapshot();
    assert!(done.slot_ms.is_some_and(|ms| ms > 0.0), "{done:?}");
    assert_eq!(done.slot_reason, None);
    assert_eq!(a.snapshot().slot_ms, Some(0.0));
}

/// Exclusive-barrier drain vs full-lane slot wait:
/// - With 1 of 4 lanes running, an exclusive barrier turn (image barrier or
///   legacy ownerless drain) reports `phase == "slot"`,
///   `slot_reason == Some("exclusive")`, `slot_ms > 0` while draining, then
///   clears `slot_reason` once it starts/finishes.
/// - With 4 of 4 lanes running, a 5th regular turn reports `phase == "slot"`,
///   `slot_reason == None`, `slot_ms > 0`.
#[test]
fn exclusive_barrier_drain_reports_slot_reason_exclusive_while_full_lanes_report_none() {
    if skip("exclusive_barrier_drain_reports_slot_reason_exclusive_while_full_lanes_report_none") {
        return;
    }

    // 1. Exclusive barrier turn (cold image) draining 1 of 4 running lanes.
    {
        let mut state = dense();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut a = Stream::new("a", prompt(20, 0), 8);
        a.send(&sender);
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        assert!(!a.poll(), "A is running in 1 of 4 lanes");

        let mut img_msgs = prompt(12, 3);
        img_msgs[0].images = Some(vec![vec![0x89, b'P', b'N', b'G'].into()]);
        let mut b = Stream::new("b-img", img_msgs, 2);
        b.send(&sender);
        drop(sender);

        let mut drain_snaps = Vec::new();
        for _ in 0..256 {
            let a_done = a.poll();
            // Drain B's channel (B may error on text-only dense backend after draining).
            let mut b_done = b.done.is_some();
            while let Ok(chunk) = b.rx.try_recv() {
                match chunk {
                    Ok(chunk) if chunk.done => {
                        b.done = Some(chunk);
                        b_done = true;
                    }
                    Ok(_) => {}
                    Err(_) => {
                        b_done = true;
                    }
                }
            }
            if a_done && b_done {
                break;
            }
            if matches!(state.drive(&mut receiver), LoopControl::Break) {
                break;
            }
            if !a.poll() {
                drain_snaps.push(b.snapshot());
            }
        }
        assert!(
            !drain_snaps.is_empty(),
            "exclusive barrier B must observe drain passes while A finishes"
        );
        assert!(
            drain_snaps
                .iter()
                .all(|s| s.phase == "slot" && s.slot_reason.as_deref() == Some("exclusive")),
            "exclusive barrier draining 1/4 active lane must report slot_reason=exclusive: {drain_snaps:?}"
        );
        let done = b.snapshot();
        assert!(done.slot_ms.is_some_and(|ms| ms > 0.0), "{done:?}");
        assert_eq!(done.slot_reason, None);
    }

    // 2. Ownerless (legacy-drain) turn draining 1 of 4 running lanes.
    {
        let mut state = dense();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut a = Stream::new("a", prompt(20, 0), 8);
        a.send(&sender);
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        assert!(!a.poll(), "A is running in 1 of 4 lanes");

        let (plumbing, rx) = chat_stream_plumbing();
        let mut ownerless_cfg = config("unused", 2);
        ownerless_cfg.cache_owner_id = None;
        let mut b = Stream {
            command: Some(ChatCmd::StreamSessionStart {
                messages: prompt(12, 5),
                config: ownerless_cfg,
                stream_tx: plumbing.stream_tx,
                cancelled: plumbing.cancelled,
            }),
            progress: Arc::clone(&plumbing.handle.progress),
            rx,
            done: None,
            created: Instant::now(),
        };
        b.send(&sender);
        drop(sender);

        let mut drain_snaps = Vec::new();
        drive_to_end(
            &mut state,
            &mut receiver,
            &mut [&mut a, &mut b],
            |streams| {
                if streams[0].done.is_none() {
                    drain_snaps.push(streams[1].snapshot());
                }
            },
        );
        assert!(!drain_snaps.is_empty());
        assert!(
            drain_snaps
                .iter()
                .all(|s| s.phase == "slot" && s.slot_reason.as_deref() == Some("exclusive")),
            "ownerless drain behind 1/4 active lane must report slot_reason=exclusive: {drain_snaps:?}"
        );
        let done = b.snapshot();
        assert!(done.slot_ms.is_some_and(|ms| ms > 0.0), "{done:?}");
        assert_eq!(done.slot_reason, None);
    }

    // 3. Regular 5th turn behind 4/4 full lanes reports `phase == "slot"`, `slot_reason == Some("lane")`.
    {
        let mut state = dense();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut s1 = Stream::new("s1", prompt(16, 0), 6);
        let mut s2 = Stream::new("s2", prompt(16, 2), 6);
        let mut s3 = Stream::new("s3", prompt(16, 4), 6);
        let mut s4 = Stream::new("s4", prompt(16, 6), 6);
        let mut s5 = Stream::new("s5", prompt(16, 8), 2);
        for s in [&mut s1, &mut s2, &mut s3, &mut s4] {
            s.send(&sender);
        }
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        s5.send(&sender);
        drop(sender);

        let mut full_snaps = Vec::new();
        drive_to_end(
            &mut state,
            &mut receiver,
            &mut [&mut s1, &mut s2, &mut s3, &mut s4, &mut s5],
            |streams| {
                if streams[..4].iter().all(|s| s.done.is_none()) {
                    full_snaps.push(streams[4].snapshot());
                }
            },
        );
        assert!(
            !full_snaps.is_empty(),
            "5th turn must wait while 4/4 lanes run"
        );
        assert!(
            full_snaps
                .iter()
                .all(|s| s.phase == "slot" && s.slot_reason.as_deref() == Some("lane")),
            "5th turn behind 4/4 full lanes must report slot_reason=lane: {full_snaps:?}"
        );
        let done = s5.snapshot();
        assert!(done.slot_ms.is_some_and(|ms| ms > 0.0), "{done:?}");
        assert_eq!(done.slot_reason, None);
    }
}

/// Codex F4 regression:
/// - With 4 of 4 lanes occupied, an explicit-owner exclusive barrier turn
///   (cold image) MUST still enter `enqueue_exclusive` with `Waiting::Drain`
///   immediately and report `phase == "slot"`,
///   `slot_reason == Some("exclusive")`, `slot_ms > 0` — never masked as a
///   plain full-lane `slot_reason == None` wait.
/// - Separately, with 4 of 4 lanes occupied, a regular 5th scheduled text turn
///   continues reporting `phase == "slot"`, `slot_reason == None`, `slot_ms > 0`.
#[test]
fn exclusive_barrier_behind_four_full_lanes_reports_slot_reason_exclusive_while_regular_turn_reports_none()
 {
    if skip(
        "exclusive_barrier_behind_four_full_lanes_reports_slot_reason_exclusive_while_regular_turn_reports_none",
    ) {
        return;
    }

    // (a) 4/4 full lanes + explicit-owner cold image barrier -> `slot_reason == Some("exclusive")`.
    {
        let mut state = dense();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut s1 = Stream::new("s1", prompt(16, 0), 8);
        let mut s2 = Stream::new("s2", prompt(16, 2), 8);
        let mut s3 = Stream::new("s3", prompt(16, 4), 8);
        let mut s4 = Stream::new("s4", prompt(16, 6), 8);
        for s in [&mut s1, &mut s2, &mut s3, &mut s4] {
            s.send(&sender);
        }
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        assert_eq!(state.scheduler.running_len(), 4, "all 4/4 lanes occupied");

        let mut img_msgs = prompt(12, 3);
        img_msgs[0].images = Some(vec![vec![0x89, b'P', b'N', b'G'].into()]);
        let mut barrier = Stream::new("img-behind-full", img_msgs, 2);
        barrier.send(&sender);
        drop(sender);

        let mut full_lane_snaps = Vec::new();
        for _ in 0..256 {
            let all_four_still_running = [&mut s1, &mut s2, &mut s3, &mut s4]
                .iter_mut()
                .all(|s| !s.poll());
            let mut b_done = barrier.done.is_some();
            while let Ok(chunk) = barrier.rx.try_recv() {
                match chunk {
                    Ok(chunk) if chunk.done => {
                        barrier.done = Some(chunk);
                        b_done = true;
                    }
                    Ok(_) => {}
                    Err(_) => {
                        b_done = true;
                    }
                }
            }
            let all_four_done = [&mut s1, &mut s2, &mut s3, &mut s4]
                .iter_mut()
                .all(|s| s.poll());
            if all_four_done && b_done {
                break;
            }
            if matches!(state.drive(&mut receiver), LoopControl::Break) {
                break;
            }
            if all_four_still_running && state.scheduler.running_len() == 4 {
                full_lane_snaps.push(barrier.snapshot());
            }
        }
        assert!(
            !full_lane_snaps.is_empty(),
            "exclusive barrier must observe passes while all 4/4 lanes are still active"
        );
        assert!(
            full_lane_snaps
                .iter()
                .all(|s| s.phase == "slot" && s.slot_reason.as_deref() == Some("exclusive")),
            "exclusive barrier behind 4/4 full lanes must report slot_reason=exclusive (not None): {full_lane_snaps:?}"
        );
        let done = barrier.snapshot();
        assert!(done.slot_ms.is_some_and(|ms| ms > 0.0), "{done:?}");
        assert_eq!(done.slot_reason, None);
    }

    // (b) 4/4 full lanes + regular 5th scheduled text turn -> `slot_reason == Some("lane")`.
    {
        let mut state = dense();
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        let mut s1 = Stream::new("t1", prompt(16, 0), 8);
        let mut s2 = Stream::new("t2", prompt(16, 2), 8);
        let mut s3 = Stream::new("t3", prompt(16, 4), 8);
        let mut s4 = Stream::new("t4", prompt(16, 6), 8);
        let mut s5 = Stream::new("t5", prompt(16, 8), 2);
        for s in [&mut s1, &mut s2, &mut s3, &mut s4] {
            s.send(&sender);
        }
        assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        assert_eq!(state.scheduler.running_len(), 4, "all 4/4 lanes occupied");
        s5.send(&sender);
        drop(sender);

        let mut full_lane_snaps = Vec::new();
        drive_to_end(
            &mut state,
            &mut receiver,
            &mut [&mut s1, &mut s2, &mut s3, &mut s4, &mut s5],
            |streams| {
                if streams[..4].iter().all(|s| s.done.is_none()) {
                    full_lane_snaps.push(streams[4].snapshot());
                }
            },
        );
        assert!(
            !full_lane_snaps.is_empty(),
            "5th regular turn must observe passes while all 4/4 lanes run"
        );
        assert!(
            full_lane_snaps
                .iter()
                .all(|s| s.phase == "slot" && s.slot_reason.as_deref() == Some("lane")),
            "regular 5th text turn behind 4/4 full lanes must report slot_reason=lane: {full_lane_snaps:?}"
        );
        let done = s5.snapshot();
        assert!(done.slot_ms.is_some_and(|ms| ms > 0.0), "{done:?}");
        assert_eq!(done.slot_reason, None);
    }
}

/// P-T5: a new owner's turn on a registered prefix restores it while
/// `prepare`, with its cached tokens known, and its timers fit inside its
/// life. Mutation P5 (`install_prepare_progress` starts the turn) -> red.
fn restoring_reads_prepare<B: HybridSchedulerBackend>(mut state: HybridSchedulerState<B>) {
    finish_sync(&mut state, "seed", prompt(40, 0));
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut b = Stream::new("b", prompt(44, 0), 2);
    b.send(&sender);
    drop(sender);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let hook_seen = Arc::clone(&seen);
    let b_progress = Arc::clone(&b.progress);
    state.after_prefix_prepare = Some(Box::new(move || {
        hook_seen.lock().unwrap().push(b_progress.snapshot());
    }));
    drive_to_end(&mut state, &mut receiver, &mut [&mut b], |_| {});
    let elapsed_ms = b.created.elapsed().as_secs_f64() * 1000.0;

    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1, "{}: one prefix prepare", B::SCHEDULER_NAME);
    let during = &seen[0];
    assert_eq!(during.phase, "prepare", "{}", B::SCHEDULER_NAME);
    let cached = b
        .done
        .as_ref()
        .and_then(|done| done.cached_tokens)
        .expect("the done chunk reports the cached prefix");
    assert!(cached > 0, "{}: the seed's prefix hits", B::SCHEDULER_NAME);
    assert_eq!(during.cached_tokens, Some(cached), "{}", B::SCHEDULER_NAME);

    let done = b.snapshot();
    let prepare = done.prepare_ms.expect("picked up");
    let slot = done.slot_ms.expect("picked up");
    let prefill = done.prefill_elapsed_ms.expect("prefilled");
    assert!(prepare > 0.0, "{}: {done:?}", B::SCHEDULER_NAME);
    assert!(
        done.wait_ms + slot + prepare + prefill <= elapsed_ms,
        "{}: {done:?} within {elapsed_ms} ms",
        B::SCHEDULER_NAME
    );
}

#[test]
fn a_dense_prefix_restore_reads_prepare() {
    if skip("a_dense_prefix_restore_reads_prepare") {
        return;
    }
    restoring_reads_prepare(dense());
}

#[test]
fn a_moe_prefix_restore_reads_prepare() {
    if skip("a_moe_prefix_restore_reads_prepare") {
        return;
    }
    restoring_reads_prepare(moe());
}

/// P-T6: A is preempted after its first prefill slice and replays. Its
/// phase never leaves `prefill`/`decode`, and its prefill clock counts from
/// the first slice. Mutation P6 (`begin_prefill` always restarts the clock)
/// -> red.
#[test]
fn a_preemption_replay_keeps_the_first_prefill_start() {
    if skip("a_preemption_replay_keeps_the_first_prefill_start") {
        return;
    }
    let mut state = dense();
    state.set_fixed_prefill_budget_for_test(16);
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut a = Stream::new("a", prompt(40, 0), 2);
    a.send(&sender);
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    let first = a.snapshot();
    assert_eq!(first.phase, "prefill", "{first:?}");
    assert!(
        first.decode_elapsed_ms.is_none(),
        "one slice ran, not the prompt: {first:?}"
    );
    std::thread::sleep(Duration::from_millis(300));
    let seq = state.owner_sequences["a"];
    assert!(state.preempt_running(seq));
    assert_eq!(a.snapshot().phase, "prefill");

    drop(sender);
    let mut phases = Vec::new();
    drive_to_end(&mut state, &mut receiver, &mut [&mut a], |streams| {
        phases.push(streams[0].snapshot().phase);
    });
    assert!(
        phases
            .iter()
            .all(|phase| matches!(phase.as_str(), "prefill" | "decode" | "done")),
        "never back from prefill: {phases:?}"
    );
    let done = a.snapshot();
    assert!(
        done.prefill_elapsed_ms.is_some_and(|ms| ms >= 300.0),
        "the prefill clock runs from the first slice: {done:?}"
    );
}

#[test]
fn scheduled_prefill_records_own_ms_excluding_interleaved_pauses() {
    if skip("scheduled_prefill_records_own_ms_excluding_interleaved_pauses") {
        return;
    }
    let mut state = dense();
    state.set_fixed_prefill_budget_for_test(16);
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut a = Stream::new("a", prompt(40, 0), 4);
    a.send(&sender);
    drop(sender);

    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    let s1 = a.snapshot();
    assert_eq!(s1.phase, "prefill", "{s1:?}");
    assert_eq!(s1.prefill_done, Some(16), "{s1:?}");
    let own1 = s1.prefill_own_ms.expect("first slice records own prefill");
    assert!(own1 > 0.0, "{s1:?}");

    // Simulate an interleaved peer pause between slices.
    std::thread::sleep(Duration::from_millis(120));

    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    let s2 = a.snapshot();
    assert_eq!(s2.phase, "prefill", "{s2:?}");
    assert_eq!(s2.prefill_done, Some(32), "{s2:?}");
    let own2 = s2.prefill_own_ms.expect("second slice records own prefill");
    assert!(own2 > own1, "{s1:?} -> {s2:?}");

    let mut decode_own = None;
    drive_to_end(&mut state, &mut receiver, &mut [&mut a], |streams| {
        let snap = streams[0].snapshot();
        if snap.phase == "decode" && decode_own.is_none() {
            decode_own = snap.prefill_own_ms;
        }
    });

    let done = a.snapshot();
    let own_final = done
        .prefill_own_ms
        .expect("final slice records own prefill");
    let wall = done.prefill_elapsed_ms.expect("wall prefill elapsed");
    assert!(own_final > own2, "{s2:?} -> {done:?}");
    assert!(wall >= 120.0, "{done:?}");
    assert!(
        own_final + 60.0 < wall,
        "own_prefill_ms ({own_final}) must exclude the 120ms interleaved pause in wall ({wall}): {done:?}"
    );
    if let Some(decode_own) = decode_own {
        assert_eq!(
            own_final, decode_own,
            "own_prefill_ms freezes at first_token"
        );
    }
}

#[test]
fn scheduled_prefill_excludes_host_io_wait_from_own_ms_and_preserves_step_io_wait() {
    use std::convert::Infallible;

    use mlx_core::array::MxArray;
    use mlx_core::engine::backend::{
        ChatBackend, DecodeStep, PagedBackend, PagedPrefix, ResetScope, SaveStateArgs, TurnOutput,
        TurnSetup, WholeTurnArgs,
    };
    use mlx_core::engine::plan::{ExecutionPlan, PagedAttentionPlan};
    use mlx_core::engine::scheduler::{
        BlockTelemetry, StepExecutor, StepPlan, StepResult, TurnState,
    };
    use mlx_core::stream::Stream as MlxStream;
    use mlx_core::transformer::paged_kv_cache_adapter::{PagedKVCacheAdapter, SeqId};
    use napi::bindgen_prelude::Result;

    const MOCK_VOCAB: usize = 17;
    const MOCK_EOS_ID: u32 = 16;

    struct DummyDecode;
    impl DecodeStep for DummyDecode {
        fn forward(&mut self, _input_ids: &MxArray) -> Result<(MxArray, bool)> {
            unreachable!("scheduled path uses batched decode")
        }
    }

    #[derive(Clone, Debug, Default)]
    struct MockPrefix {
        cached: usize,
        suffix: usize,
    }
    impl PagedPrefix for MockPrefix {
        fn effective_cached_prefix_len(&self) -> usize {
            self.cached
        }
        fn suffix_len(&self) -> usize {
            self.suffix
        }
    }

    struct HostIoWaitBackend {
        tokenizer: Arc<Qwen3Tokenizer>,
        cached_history: Vec<u32>,
        paused_once: bool,
        paused_rows_done: Option<u32>,
        pending_io_wait_us: u64,
        io_wait_drain_calls: usize,
        reported_io_waits_us: Vec<u64>,
        recorded_step_io_waits_us: Vec<u64>,
    }

    impl HostIoWaitBackend {
        fn new() -> Self {
            Self {
                tokenizer: content_tokenizer(),
                cached_history: Vec::new(),
                paused_once: false,
                paused_rows_done: None,
                pending_io_wait_us: 0,
                io_wait_drain_calls: 0,
                reported_io_waits_us: Vec::new(),
                recorded_step_io_waits_us: Vec::new(),
            }
        }

        fn simulate_gpu_and_host_io(&mut self) {
            // 6 ms simulated GPU work + 60 ms measured host I/O wait.
            std::thread::sleep(Duration::from_millis(6));
            let io_start = Instant::now();
            std::thread::sleep(Duration::from_millis(60));
            let io_us = io_start.elapsed().as_micros() as u64;
            self.pending_io_wait_us = io_us;
            self.reported_io_waits_us.push(io_us);
        }

        fn one_hot_logits(rows: usize, token_id: u32) -> Result<MxArray> {
            let mut data = vec![0.0f32; rows * MOCK_VOCAB];
            for r in 0..rows {
                data[r * MOCK_VOCAB + token_id as usize] = 10.0;
            }
            MxArray::from_float32(&data, &[rows as i64, MOCK_VOCAB as i64])
        }
    }

    struct RecordingExecutor<'a>(&'a mut HostIoWaitBackend);
    impl StepExecutor<ScheduledTurn<MockPrefix>> for RecordingExecutor<'_> {
        type Error = napi::Error;

        fn execute(
            &mut self,
            plan: &StepPlan,
            running: &mut [TurnState<ScheduledTurn<MockPrefix>>],
        ) -> std::result::Result<StepResult, Self::Error> {
            let result = HybridStepExecutor::new(&mut *self.0).execute(plan, running)?;
            if result.prefill_io_wait_micros > 0 {
                self.0
                    .recorded_step_io_waits_us
                    .push(result.prefill_io_wait_micros);
            }
            Ok(result)
        }
    }

    impl ChatBackend for HostIoWaitBackend {
        type Decode<'a> = DummyDecode;

        fn tokenizer(&self) -> Result<Arc<Qwen3Tokenizer>> {
            Ok(Arc::clone(&self.tokenizer))
        }
        fn family_name(&self) -> &'static str {
            "host_io_wait_mock"
        }
        fn has_live_session(&self) -> bool {
            false
        }
        fn session_eos_id(&self, _tok: &Qwen3Tokenizer) -> Result<u32> {
            Ok(MOCK_EOS_ID)
        }
        fn render_prompt(
            &self,
            tok: &Qwen3Tokenizer,
            messages: &[ChatMessage],
            _config: &ChatConfig,
            _preserve_thinking: bool,
        ) -> Result<Vec<u32>> {
            let text = messages.first().map_or("", |m| m.content.as_str());
            tok.encode_sync(text, Some(false))
        }
        fn cached_token_history(&self) -> &[u32] {
            &self.cached_history
        }
        fn reset_caches(&mut self, _scope: ResetScope) -> Result<()> {
            self.cached_history.clear();
            Ok(())
        }
        fn verify_cache_prefix(&self, _tokens: &[u32], _reuse_cache: bool) -> usize {
            0
        }
        fn save_cache_state(&mut self, _args: SaveStateArgs<'_>) {}
        fn eval_caches(&self) -> Result<()> {
            Ok(())
        }
        fn prefill(&mut self, _prompt_tokens: &[u32], _stream: MlxStream) -> Result<MxArray> {
            unreachable!("scheduled path only")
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
            unreachable!("scheduled path only")
        }
    }

    impl PagedBackend for HostIoWaitBackend {
        type PagedDecode<'a> = DummyDecode;
        type PrefixState = MockPrefix;

        fn prime_prefix_state(
            &mut self,
            plan: &[u32],
            _reuse_cache: bool,
            _block_size: usize,
            _extra_keys: &[u64],
            _cache_salt: u64,
        ) -> Result<Self::PrefixState> {
            Ok(MockPrefix {
                cached: 0,
                suffix: plan.len(),
            })
        }
        fn paged_prefill(
            &mut self,
            _suffix_tokens: &[u32],
            _prefix: &Self::PrefixState,
            _stream: MlxStream,
        ) -> Result<MxArray> {
            unreachable!("scheduled path uses run_scheduled_prefill_pass")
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

    impl HybridSchedulerBackend for HostIoWaitBackend {
        type FamilyCommand = Infallible;
        type RestoreTicket = NoRestoreTicket;
        type OwnerState = Vec<u32>;
        type StepExecutor<'a> = RecordingExecutor<'a>;

        const SCHEDULER_NAME: &'static str = "HostIoWaitMock";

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
            Ok(16)
        }
        fn scheduler_cache_snapshot(&self) -> Result<Option<SchedulerCacheSnapshot>> {
            Ok(Some(SchedulerCacheSnapshot {
                blocks: BlockTelemetry {
                    total_blocks: 64,
                    free_blocks: 64,
                    reclaimable_blocks: 0,
                    allocated_blocks: 0,
                },
                max_total_blocks: 64,
                bytes_per_block: 1024,
            }))
        }
        fn max_position_embeddings(&self) -> i32 {
            1024
        }
        fn activate_paged_seq(&mut self, _seq_id: SeqId) -> Result<()> {
            Ok(())
        }
        fn prefill_runs_in_passes(&self, _seq_id: SeqId) -> bool {
            true
        }
        fn prefill_rows_done(&self, _seq_id: SeqId) -> Option<u32> {
            self.paused_rows_done
        }
        fn prefill_slice_already_synchronized(&self) -> bool {
            true
        }
        fn run_scheduled_prefill_pass(
            &mut self,
            _seq_id: SeqId,
            source: &[u32],
            _base: &Self::PrefixState,
            start: usize,
            end: usize,
            _generation_stream: MlxStream,
            _first_chunk: bool,
            _budget_ms: Option<f64>,
        ) -> Result<ScheduledPrefillPass> {
            self.simulate_gpu_and_host_io();
            if start == 0 && !self.paused_once {
                self.paused_once = true;
                self.paused_rows_done = Some(8);
                return Ok(ScheduledPrefillPass::Paused);
            }
            self.paused_rows_done = None;
            if end < source.len() {
                Ok(ScheduledPrefillPass::Done(None))
            } else {
                // Sample a non-EOS token (1) so decode runs cleanly on the next step.
                Ok(ScheduledPrefillPass::Done(Some(Self::one_hot_logits(
                    1, 1,
                )?)))
            }
        }
        fn take_last_prefill_host_io_wait_micros(&mut self) -> u64 {
            self.io_wait_drain_calls += 1;
            std::mem::take(&mut self.pending_io_wait_us)
        }
        fn run_paged_decode_step_batched(&mut self, rows: &[(SeqId, u32)]) -> Result<MxArray> {
            let mut data = vec![0.0f32; rows.len() * MOCK_VOCAB];
            for r in 0..rows.len() {
                data[r * MOCK_VOCAB + MOCK_EOS_ID as usize] = 10.0;
            }
            MxArray::from_float32(&data, &[rows.len() as i64, 1, MOCK_VOCAB as i64])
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
            MockPrefix {
                cached: effective_cached_prefix_len,
                suffix: suffix_len,
            }
        }
        fn step_executor(&mut self) -> Self::StepExecutor<'_> {
            RecordingExecutor(self)
        }
    }

    let mut state = HybridSchedulerState::new(HostIoWaitBackend::new()).expect("scheduler");
    state.enabled = true;
    state.set_fixed_prefill_budget_for_test(16);

    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let mut turn = Stream::new("io", prompt(32, 0), 2);
    turn.send(&sender);
    drop(sender);

    // Pass 1: Paused mid-slice (`start=0..16`, `prefill_rows_done=8`, 6ms GPU + 60ms host I/O).
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    let s1 = turn.snapshot();
    assert_eq!(s1.phase, "prefill", "{s1:?}");
    assert_eq!(s1.prefill_done, Some(8), "{s1:?}");
    let own1 = s1
        .prefill_own_ms
        .expect("paused pass records non-IO GPU prefill_own_ms");
    assert!(
        (4.0..40.0).contains(&own1),
        "paused prefill_own_ms ({own1} ms) must exclude 60ms host I/O wait: {s1:?}"
    );

    // Pass 2: Intermediate Done (`start=0..16`, 6ms GPU + 60ms host I/O).
    assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
    let s2 = turn.snapshot();
    assert_eq!(s2.phase, "prefill", "{s2:?}");
    assert_eq!(s2.prefill_done, Some(16), "{s2:?}");
    let own2 = s2
        .prefill_own_ms
        .expect("intermediate slice records prefill_own_ms");
    assert!(
        own2 > own1 && own2 < 80.0,
        "intermediate prefill_own_ms ({own2} ms) must exclude 120ms cumulative host I/O wait: {s2:?}"
    );

    // Pass 3 + decode: Final Done (`start=16..32`, 6ms GPU + 60ms host I/O -> first_token -> EOS).
    drive_to_end(&mut state, &mut receiver, &mut [&mut turn], |_| {});

    let done = turn.snapshot();
    assert_eq!(done.phase, "done", "{done:?}");
    assert_eq!(done.prefill_done, Some(32), "{done:?}");
    let own_final = done
        .prefill_own_ms
        .expect("final prefill slice records prefill_own_ms");
    let wall = done.prefill_elapsed_ms.expect("wall prefill elapsed");
    assert!(
        wall >= 180.0,
        "wall prefill_elapsed_ms ({wall} ms) must include 3x60ms host I/O wait: {done:?}"
    );
    assert!(
        own_final > own2 && own_final + 120.0 < wall,
        "prefill_own_ms ({own_final} ms) must exclude 3x60ms host I/O wait from wall ({wall} ms): {done:?}"
    );

    // Verify `take_last_prefill_host_io_wait_micros()` was drained ONCE per prefill pass
    // (3 passes total) and `StepResult.prefill_io_wait_micros` received the exact same values!
    assert_eq!(state.inner.reported_io_waits_us.len(), 3);
    assert_eq!(state.inner.io_wait_drain_calls, 3);
    assert_eq!(
        state.inner.recorded_step_io_waits_us, state.inner.reported_io_waits_us,
        "StepResult.prefill_io_wait_micros must match every pass's host I/O wait without double-consuming"
    );
}
