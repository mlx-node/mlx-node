use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use mlx_core::model_thread::{
    LoopControl, ModelThread, ResponseTx, send_and_await, stream_channel,
};

struct DropState(Arc<AtomicBool>);

impl Drop for DropState {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[test]
fn stream_mailbox_backpressures_at_its_fixed_capacity() {
    let (tx, mut rx) = stream_channel::<u32>(1);
    tx.send(Ok(1)).expect("first mailbox slot");

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let producer = std::thread::spawn(move || {
        entered_tx.send(()).expect("announce blocked send");
        tx.send(Ok(2)).expect("second mailbox slot after drain");
        done_tx.send(()).expect("announce completed send");
    });

    entered_rx.recv().expect("producer did not start");
    assert!(
        matches!(
            done_rx.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ),
        "the producer advanced past a full one-item mailbox"
    );
    assert_eq!(
        rx.blocking_recv()
            .expect("first item missing")
            .expect("first item failed"),
        1
    );
    done_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("producer did not resume after the consumer drained a slot");
    assert_eq!(
        rx.blocking_recv()
            .expect("second item missing")
            .expect("second item failed"),
        2
    );
    producer.join().expect("producer panicked");
}

#[test]
fn dropping_a_full_mailbox_receiver_wakes_the_blocked_producer() {
    let (tx, rx) = stream_channel::<u32>(1);
    tx.send(Ok(1)).expect("fill mailbox");

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (result_tx, result_rx) = std::sync::mpsc::channel();
    let producer = std::thread::spawn(move || {
        entered_tx.send(()).expect("announce blocked send");
        result_tx
            .send(tx.send(Ok(2)))
            .expect("report blocked-send result");
    });

    entered_rx.recv().expect("producer did not start");
    assert!(
        matches!(
            result_rx.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ),
        "the producer advanced past a full mailbox"
    );
    drop(rx);
    let error = result_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("receiver drop did not wake the blocked producer")
        .expect_err("closed mailbox send unexpectedly succeeded");
    assert_eq!(error.0.expect("unsent item changed"), 2);
    producer.join().expect("producer panicked");
}

#[test]
fn explicit_shutdown_requires_exclusive_sender_and_joins_state_drop() {
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_for_thread = dropped.clone();
    let (model_thread, init_rx) = ModelThread::<()>::spawn_with_init(
        move || Ok((DropState(dropped_for_thread), ())),
        |_, _| {},
    );
    init_rx
        .blocking_recv()
        .expect("model init channel closed")
        .expect("model init failed");

    let extra_sender = model_thread.cmd_sender().expect("model sender missing");
    let err = model_thread
        .shutdown_and_join()
        .expect_err("an outstanding sender must prevent a blocking join");
    assert!(err.contains("2 command senders"), "unexpected error: {err}");
    assert!(!dropped.load(Ordering::SeqCst));

    drop(extra_sender);
    model_thread
        .shutdown_and_join()
        .expect("exclusive shutdown should join the worker");
    assert!(dropped.load(Ordering::SeqCst));
}

/// `dispose` takes the thread through `&self`: the channel closes, the
/// thread drops its state, and a later send fails.
///
/// Mutation M10: `take_for_join` keeps the sender, so the thread never
/// exits.
#[test]
fn take_for_join_drops_the_state() {
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_for_thread = dropped.clone();
    let (model_thread, init_rx) = ModelThread::<()>::spawn_with_init(
        move || Ok((DropState(dropped_for_thread), ())),
        |_, _| {},
    );
    init_rx
        .blocking_recv()
        .expect("model init channel closed")
        .expect("model init failed");
    let handle = model_thread
        .take_for_join()
        .expect("exclusive sender")
        .expect("thread handle");
    let (joined_tx, joined_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = joined_tx.send(handle.join().is_ok());
    });
    assert_eq!(
        joined_rx.recv_timeout(std::time::Duration::from_secs(1)),
        Ok(true),
        "the model thread did not exit"
    );
    assert!(dropped.load(Ordering::SeqCst));
    let error = model_thread.send(()).expect_err("send after dispose");
    assert_eq!(error.reason, "Model thread is not running");
    assert!(model_thread.take_for_join().expect("second take").is_none());
}

#[test]
fn scheduler_spawn_hands_receiver_ownership_to_the_loop() {
    enum Cmd {
        Add(i32, ResponseTx<i32>),
        Stop,
    }
    let (model_thread, init_rx) = ModelThread::<Cmd>::spawn_with_scheduler(
        || Ok((40, ())),
        |state, receiver| match receiver.blocking_recv() {
            Some(Cmd::Add(value, reply)) => {
                *state += value;
                let _ = reply.send(Ok(*state));
                LoopControl::Continue
            }
            Some(Cmd::Stop) | None => LoopControl::Break,
        },
    );
    init_rx
        .blocking_recv()
        .expect("model init channel closed")
        .expect("model init failed");
    let (reply, result) = tokio::sync::oneshot::channel();
    model_thread
        .send(Cmd::Add(2, reply))
        .expect("send scheduler command");
    assert_eq!(
        result
            .blocking_recv()
            .expect("reply channel closed")
            .expect("command failed"),
        42
    );
    model_thread.send(Cmd::Stop).expect("send stop");
    model_thread
        .shutdown_and_join()
        .expect("scheduler loop should join");
}

/// H1a shape pin: a reset-style command queued behind an in-flight
/// turn must park a *future*, never the calling thread. This is the
/// dispatch shape `chat_napi_thread_reset!` uses via
/// [`send_and_await`] — a blocking `blocking_recv()` dispatch would freeze
/// the caller (the Node event loop in production) on the first
/// `poll`-equivalent instead of returning `Pending`.
///
/// Deterministic (no timers): the first command occupies the model
/// thread until explicitly released, so the queued reset is
/// provably pending while the caller keeps doing other work.
#[test]
fn queued_reset_parks_a_future_not_the_calling_thread() {
    enum Cmd {
        /// Simulated in-flight turn: holds the model thread until
        /// the test releases it.
        Occupy {
            release: std::sync::mpsc::Receiver<()>,
            reply: ResponseTx<()>,
        },
        /// Simulated `ResetCaches`: replies immediately once the
        /// model thread reaches it.
        Reset { reply: ResponseTx<()> },
    }

    let (model_thread, init_rx) = ModelThread::<Cmd>::spawn_with_init(
        || Ok(((), ())),
        |_, cmd| match cmd {
            Cmd::Occupy { release, reply } => {
                release.recv().expect("test dropped the release sender");
                let _ = reply.send(Ok(()));
            }
            Cmd::Reset { reply } => {
                let _ = reply.send(Ok(()));
            }
        },
    );
    init_rx
        .blocking_recv()
        .expect("model init channel closed")
        .expect("model init failed");

    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let (turn_tx, turn_rx) = tokio::sync::oneshot::channel();
    model_thread
        .send(Cmd::Occupy {
            release: release_rx,
            reply: turn_tx,
        })
        .expect("failed to enqueue the occupying turn");

    // A current-thread runtime models the Node event loop: anything
    // that blocks this thread blocks *everything* scheduled on it.
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("failed to build current-thread runtime");
    rt.block_on(async {
        let reset = send_and_await(&model_thread, |reply| Cmd::Reset { reply });
        futures::pin_mut!(reset);

        // Queued behind the occupied turn: polling returns Pending
        // instead of blocking the calling thread (a `blocking_recv()`
        // dispatch would never return here).
        assert!(
            futures::poll!(reset.as_mut()).is_pending(),
            "reset resolved while the in-flight turn still held the model thread"
        );

        // The "event loop" stays free to run unrelated work while
        // the reset is parked.
        let other_work = async { 21 * 2 }.await;
        assert_eq!(other_work, 42);
        assert!(
            futures::poll!(reset.as_mut()).is_pending(),
            "reset must stay parked until the in-flight turn drains"
        );

        // Drain the turn; FIFO ordering then completes the reset.
        release_tx
            .send(())
            .expect("model thread dropped the occupy command");
        turn_rx
            .await
            .expect("turn reply channel closed")
            .expect("occupying turn failed");
        reset
            .await
            .expect("reset should resolve once the turn drains");
    });
}

#[test]
fn nonblocking_push_sets_backpressure_with_hysteresis_and_byte_watermarks() {
    use mlx_core::engine::progress::TurnProgress;
    use mlx_core::model_thread::{StreamItemBytes, stream_channel_with_limits};

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Payload(String);
    impl StreamItemBytes for Payload {
        fn stream_item_bytes(&self) -> usize {
            self.0.len()
        }
    }

    let progress = Arc::new(TurnProgress::new());
    // Item watermark: soft=4, low=2; byte watermark: soft=100, low=50.
    let (tx, mut rx) = stream_channel_with_limits::<Payload>(4, 2, 100, 50, progress);
    tx.mark_scheduled_lane();
    assert!(tx.is_scheduled_lane());
    assert!(!tx.is_backpressured());

    // Pushing 3 small items stays below soft=4.
    for i in 0..3 {
        tx.push_nonblocking(Ok(Payload(format!("x{i}"))), false)
            .expect("push within watermark");
        assert!(!tx.is_backpressured());
    }
    // 4th item trips soft item watermark; 5th & 6th still never block (burst headroom).
    for i in 3..6 {
        tx.push_nonblocking(Ok(Payload(format!("x{i}"))), false)
            .expect("nonblocking push must never block");
        assert!(tx.is_backpressured());
    }
    assert_eq!(tx.queued_len(), 6);

    // Drain to 3 (> low_water=2): hysteresis keeps backpressure asserted.
    for _ in 0..3 {
        let _ = rx.try_recv().expect("queued item");
    }
    assert_eq!(tx.queued_len(), 3);
    assert!(tx.is_backpressured());

    // Drain 1 more -> len=2 (<= low_water=2): backpressure clears.
    let _ = rx.try_recv().expect("queued item");
    assert_eq!(tx.queued_len(), 2);
    assert!(!tx.is_backpressured());

    // Drain remaining items, then test byte watermark independently.
    while rx.try_recv().is_ok() {}
    assert_eq!(tx.queued_bytes(), 0);
    tx.push_nonblocking(Ok(Payload("a".repeat(60))), false)
        .expect("60 bytes");
    assert!(!tx.is_backpressured());
    tx.push_nonblocking(Ok(Payload("b".repeat(50))), false)
        .expect("110 bytes");
    assert!(tx.is_backpressured());
    assert_eq!(tx.queued_bytes(), 110);

    // Popping first item leaves 50 bytes (<= low_byte_water=50) -> clears.
    let _ = rx.try_recv().expect("60-byte item");
    assert_eq!(tx.queued_bytes(), 50);
    assert!(!tx.is_backpressured());
}

#[test]
fn catch_unwind_marks_scheduler_thread_poisoned_and_fails_pending_and_future_sends() {
    enum Cmd {
        Boom(ResponseTx<i32>),
        Ping(ResponseTx<i32>),
    }
    let (thread, init_rx) = ModelThread::<Cmd>::spawn_with_scheduler(
        || Ok(((), ())),
        |_, rx| match rx.blocking_recv() {
            Some(Cmd::Boom(_reply)) => panic!("simulated GPU panic"),
            Some(Cmd::Ping(reply)) => {
                let _ = reply.send(Ok(1));
                LoopControl::Continue
            }
            None => LoopControl::Break,
        },
    );
    init_rx.blocking_recv().unwrap().unwrap();
    assert!(thread.is_healthy());
    assert!(!thread.is_panicked());

    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let err = rt
        .block_on(send_and_await(&thread, Cmd::Boom))
        .expect_err("panicking command must fail caller");
    assert!(
        err.reason.contains("simulated GPU panic"),
        "unexpected panic error: {}",
        err.reason
    );

    // Thread health immediately reports unhealthy and poisoned.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while thread.is_healthy() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!thread.is_healthy());
    assert!(thread.is_panicked());
    assert!(
        thread
            .panic_reason()
            .as_deref()
            .is_some_and(|r| r.contains("simulated GPU panic"))
    );

    // Subsequent sends fail fast with the recorded panic reason.
    let (tx, _rx) = tokio::sync::oneshot::channel();
    let send_err = thread
        .send(Cmd::Ping(tx))
        .expect_err("send after panic must fail fast");
    assert!(send_err.reason.contains("simulated GPU panic"));

    // Explicit shutdown surfaces the caught panic cleanly without double-panicking.
    let join_err = thread
        .shutdown_and_join()
        .expect_err("shutdown of panicked thread reports panic");
    assert!(join_err.contains("simulated GPU panic"));
}

#[test]
fn catch_unwind_covers_init_panic_and_handler_panic_and_unexpected_exit() {
    // 1. Panic inside init_fn unblocks init_rx with an error and marks thread unhealthy.
    let (init_panic_thread, init_rx) =
        ModelThread::<()>::spawn_with_init::<(), _, (), _>(|| panic!("boom in init"), |_, _| {});
    let init_err = init_rx
        .blocking_recv()
        .expect("init channel stays open until panic error is delivered")
        .expect_err("init panic must return Err");
    assert!(init_err.reason.contains("boom in init"));
    assert!(!init_panic_thread.is_healthy());
    assert!(init_panic_thread.is_panicked());

    // 2. Panic inside spawn_with_init handler marks unhealthy and closes channel.
    let (handler_thread, init_rx) = ModelThread::<ResponseTx<()>>::spawn_with_init(
        || Ok(((), ())),
        |_, _reply| panic!("boom in handler"),
    );
    init_rx.blocking_recv().unwrap().unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let err = rt
        .block_on(send_and_await(&handler_thread, |reply| reply))
        .expect_err("handler panic must reject send_and_await");
    assert!(err.reason.contains("boom in handler"));
    assert!(!handler_thread.is_healthy());
    assert!(handler_thread.is_panicked());

    // 3. Unexpected LoopControl::Break marks healthy=false without setting panicked=true.
    let (break_thread, init_rx) = ModelThread::<()>::spawn_with_scheduler(
        || Ok(((), ())),
        |_, rx| match rx.blocking_recv() {
            Some(()) => LoopControl::Break,
            None => LoopControl::Break,
        },
    );
    init_rx.blocking_recv().unwrap().unwrap();
    assert!(break_thread.is_healthy());
    break_thread.send(()).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while break_thread.is_healthy() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!break_thread.is_healthy());
    assert!(!break_thread.is_panicked());
    assert!(break_thread.panic_reason().is_some());
}
