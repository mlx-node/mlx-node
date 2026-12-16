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

#[test]
fn scheduler_handler_panic_closes_channel_before_send_and_await_returns() {
    enum Cmd {
        Boom(ResponseTx<i32>),
        Ping(ResponseTx<i32>),
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("failed to build current-thread runtime");

    for iteration in 0..50 {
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
        let cmd_sender = thread.cmd_sender().expect("model sender missing");

        let err = rt
            .block_on(send_and_await(&thread, Cmd::Boom))
            .expect_err("panicking command must fail caller");
        assert!(
            err.reason.contains("simulated GPU panic"),
            "iteration {iteration}: unexpected panic error: {}",
            err.reason
        );

        assert!(
            !thread.is_healthy(),
            "iteration {iteration}: thread must already be unhealthy"
        );
        assert!(
            thread.is_panicked(),
            "iteration {iteration}: thread must already be marked panicked"
        );

        let (tx1, _rx1) = tokio::sync::oneshot::channel();
        let send_err = thread
            .send(Cmd::Ping(tx1))
            .expect_err("thread.send immediately after panic must fail fast");
        assert!(
            send_err.reason.contains("simulated GPU panic"),
            "iteration {iteration}: unexpected send error: {}",
            send_err.reason
        );

        let (tx2, _rx2) = tokio::sync::oneshot::channel();
        assert!(
            cmd_sender.send(Cmd::Ping(tx2)).is_err(),
            "iteration {iteration}: raw cmd_sender must observe closed channel immediately"
        );

        drop(cmd_sender);
        let join_err = thread
            .shutdown_and_join()
            .expect_err("shutdown of panicked thread must report panic");
        assert!(
            join_err.contains("simulated GPU panic"),
            "iteration {iteration}: unexpected join error: {join_err}"
        );
    }
}

#[test]
fn spawn_with_init_panic_and_init_failures_close_channel_before_resolving() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("failed to build current-thread runtime");

    for iteration in 0..30 {
        // 1. spawn_with_init handler panic closes channel before send_and_await resolves.
        let (thread, init_rx) = ModelThread::<ResponseTx<()>>::spawn_with_init(
            || Ok(((), ())),
            |_, _reply| panic!("boom in init-loop handler"),
        );
        init_rx.blocking_recv().unwrap().unwrap();
        let cmd_sender = thread.cmd_sender().expect("model sender missing");

        let err = rt
            .block_on(send_and_await(&thread, |reply| reply))
            .expect_err("handler panic must reject send_and_await");
        assert!(
            err.reason.contains("boom in init-loop handler"),
            "iteration {iteration}: unexpected handler panic error: {}",
            err.reason
        );
        assert!(!thread.is_healthy());
        assert!(thread.is_panicked());

        let (tx1, _rx1) = tokio::sync::oneshot::channel();
        let send_err = thread
            .send(tx1)
            .expect_err("thread.send immediately after handler panic must fail fast");
        assert!(send_err.reason.contains("boom in init-loop handler"));

        let (tx2, _rx2) = tokio::sync::oneshot::channel();
        assert!(
            cmd_sender.send(tx2).is_err(),
            "iteration {iteration}: raw cmd_sender must observe closed channel immediately"
        );
        drop(cmd_sender);
        let join_err = thread
            .shutdown_and_join()
            .expect_err("shutdown must report handler panic");
        assert!(join_err.contains("boom in init-loop handler"));

        // 2. spawn_with_init init panic closes channel before init_rx resolves.
        let (thread, init_rx) = ModelThread::<()>::spawn_with_init::<(), _, (), _>(
            || panic!("boom during spawn_with_init"),
            |_, _| {},
        );
        let cmd_sender = thread.cmd_sender().expect("model sender missing");
        let init_err = init_rx
            .blocking_recv()
            .expect("init channel stayed open")
            .expect_err("init panic must return Err");
        assert!(init_err.reason.contains("boom during spawn_with_init"));
        assert!(!thread.is_healthy());
        assert!(thread.is_panicked());

        let send_err = thread
            .send(())
            .expect_err("thread.send immediately after init panic must fail fast");
        assert!(send_err.reason.contains("boom during spawn_with_init"));
        assert!(
            cmd_sender.send(()).is_err(),
            "iteration {iteration}: raw cmd_sender must observe closed channel after init panic"
        );
        drop(cmd_sender);
        let join_err = thread
            .shutdown_and_join()
            .expect_err("shutdown must report init panic");
        assert!(join_err.contains("boom during spawn_with_init"));

        // 3. spawn_with_init init error closes channel before init_rx resolves.
        let (thread, init_rx) = ModelThread::<()>::spawn_with_init::<(), _, (), _>(
            || Err(napi::Error::from_reason("init failed cleanly")),
            |_, _| {},
        );
        let cmd_sender = thread.cmd_sender().expect("model sender missing");
        let init_err = init_rx
            .blocking_recv()
            .expect("init channel stayed open")
            .expect_err("init error must return Err");
        assert_eq!(init_err.reason, "init failed cleanly");
        assert!(!thread.is_healthy());
        assert!(!thread.is_panicked());

        let send_err = thread
            .send(())
            .expect_err("thread.send immediately after init error must fail fast");
        assert_eq!(send_err.reason, "init failed cleanly");
        assert!(
            cmd_sender.send(()).is_err(),
            "iteration {iteration}: raw cmd_sender must observe closed channel after init error"
        );
        drop(cmd_sender);
        thread
            .shutdown_and_join()
            .expect("shutdown after non-panic init error should succeed");

        // 4. spawn_with_scheduler init panic & init error close channel before init_rx resolves.
        let (thread, init_rx) = ModelThread::<()>::spawn_with_scheduler::<(), _, (), _>(
            || panic!("boom during scheduler init"),
            |_, _| LoopControl::Break,
        );
        let cmd_sender = thread.cmd_sender().expect("model sender missing");
        let init_err = init_rx
            .blocking_recv()
            .expect("init channel stayed open")
            .expect_err("scheduler init panic must return Err");
        assert!(init_err.reason.contains("boom during scheduler init"));
        assert!(!thread.is_healthy());
        assert!(thread.is_panicked());
        assert!(
            thread
                .send(())
                .expect_err("thread.send after scheduler init panic must fail fast")
                .reason
                .contains("boom during scheduler init")
        );
        assert!(
            cmd_sender.send(()).is_err(),
            "iteration {iteration}: raw cmd_sender must observe closed channel after scheduler init panic"
        );
        drop(cmd_sender);
        let join_err = thread
            .shutdown_and_join()
            .expect_err("shutdown must report scheduler init panic");
        assert!(join_err.contains("boom during scheduler init"));

        let (thread, init_rx) = ModelThread::<()>::spawn_with_scheduler::<(), _, (), _>(
            || Err(napi::Error::from_reason("scheduler init failed")),
            |_, _| LoopControl::Break,
        );
        let cmd_sender = thread.cmd_sender().expect("model sender missing");
        let init_err = init_rx
            .blocking_recv()
            .expect("init channel stayed open")
            .expect_err("scheduler init error must return Err");
        assert_eq!(init_err.reason, "scheduler init failed");
        assert!(!thread.is_healthy());
        assert!(!thread.is_panicked());
        assert_eq!(
            thread
                .send(())
                .expect_err("thread.send after scheduler init error must fail fast")
                .reason,
            "scheduler init failed"
        );
        assert!(
            cmd_sender.send(()).is_err(),
            "iteration {iteration}: raw cmd_sender must observe closed channel after scheduler init error"
        );
        drop(cmd_sender);
        thread
            .shutdown_and_join()
            .expect("shutdown after non-panic scheduler init error should succeed");
    }
}

#[test]
fn unexpected_loop_break_followed_by_state_drop_panic_surfaces_shutdown_panic() {
    struct GatedPanicOnDrop(std::sync::mpsc::Receiver<()>);
    impl Drop for GatedPanicOnDrop {
        fn drop(&mut self) {
            let _ = self.0.recv();
            panic!("state teardown exploded");
        }
    }

    let (allow_drop_tx, allow_drop_rx) = std::sync::mpsc::channel();
    let (thread, init_rx) = ModelThread::<ResponseTx<()>>::spawn_with_scheduler(
        move || Ok((GatedPanicOnDrop(allow_drop_rx), ())),
        |_, rx| {
            let _cmd = rx.blocking_recv();
            LoopControl::Break
        },
    );
    init_rx.blocking_recv().unwrap().unwrap();
    let cmd_sender = thread.cmd_sender().expect("model sender missing");

    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("failed to build current-thread runtime");
    // Channel closes and handler settles BEFORE slow drop(state) completes.
    let err = rt
        .block_on(send_and_await(&thread, |reply| reply))
        .expect_err("unexpected LoopControl::Break must fail caller");
    assert_eq!(err.reason, "Model thread exited unexpectedly");
    assert!(!thread.is_healthy());
    assert!(!thread.is_panicked());
    assert_eq!(
        thread.panic_reason().as_deref(),
        Some("Model thread exited unexpectedly")
    );

    let (tx1, _rx1) = tokio::sync::oneshot::channel();
    let send_err = thread
        .send(tx1)
        .expect_err("thread.send after unexpected break must fail fast");
    assert_eq!(send_err.reason, "Model thread exited unexpectedly");

    let (tx2, _rx2) = tokio::sync::oneshot::channel();
    assert!(
        cmd_sender.send(tx2).is_err(),
        "raw cmd_sender must observe closed channel before drop(state) finishes"
    );
    drop(cmd_sender);

    // Release drop(state), which panics and upgrades the non-panic exit reason.
    allow_drop_tx
        .send(())
        .expect("model thread dropped gate before receiving release");
    let join_err = thread
        .shutdown_and_join()
        .expect_err("shutdown_and_join must surface drop(state) panic");
    assert!(
        join_err.contains("Model thread panicked during shutdown"),
        "unexpected join error: {join_err}"
    );
    assert!(
        join_err.contains("state teardown exploded"),
        "unexpected join error: {join_err}"
    );
    assert!(!thread.is_healthy());
    assert!(thread.is_panicked());
    assert_eq!(thread.panic_reason().as_deref(), Some(join_err.as_str()));

    let (tx3, _rx3) = tokio::sync::oneshot::channel();
    let post_panic_send_err = thread
        .send(tx3)
        .expect_err("thread.send after shutdown panic must fail fast");
    assert_eq!(post_panic_send_err.reason, join_err);
}

struct GatedDrop {
    entered: Option<std::sync::mpsc::Sender<()>>,
    release: std::sync::mpsc::Receiver<()>,
    completed: Arc<AtomicBool>,
}

impl GatedDrop {
    fn new() -> (
        Self,
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Sender<()>,
        Arc<AtomicBool>,
    ) {
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let completed = Arc::new(AtomicBool::new(false));
        (
            Self {
                entered: Some(entered_tx),
                release: release_rx,
                completed: Arc::clone(&completed),
            },
            entered_rx,
            release_tx,
            completed,
        )
    }
}

impl Drop for GatedDrop {
    fn drop(&mut self) {
        if let Some(entered) = self.entered.take() {
            let _ = entered.send(());
        }
        let _ = self.release.recv();
        self.completed.store(true, Ordering::SeqCst);
    }
}

enum InitGateCmd {
    Gated { _guard: GatedDrop },
    Ping,
}

/// Only a deadlock takes this long. A panic prints its backtrace first, which takes seconds on a busy CI machine.
const DEADLOCK_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

fn assert_init_failure_does_not_block_on_queued_drop(
    thread: ModelThread<InitGateCmd>,
    init_rx: tokio::sync::oneshot::Receiver<napi::Result<()>>,
    init_entered_rx: std::sync::mpsc::Receiver<()>,
    allow_init_fail_tx: std::sync::mpsc::Sender<()>,
    expect_panic: bool,
    expected_reason: &str,
) {
    init_entered_rx
        .recv_timeout(DEADLOCK_WAIT)
        .expect("init_fn did not start");
    let cmd_sender = thread.cmd_sender().expect("model sender missing");

    let (gated, drop_entered_rx, allow_drop_tx, drop_completed) = GatedDrop::new();
    thread
        .send(InitGateCmd::Gated { _guard: gated })
        .expect("enqueue gated command before init fails");

    allow_init_fail_tx
        .send(())
        .expect("model thread dropped init gate prematurely");

    // `init_rx` must resolve BEFORE the queued command's `Drop` is released
    // (no circular deadlock if a command's `Drop` waits on caller cleanup).
    let (init_done_tx, init_done_rx) = std::sync::mpsc::channel();
    let init_waiter = std::thread::spawn(move || {
        let _ = init_done_tx.send(init_rx.blocking_recv());
    });
    let init_err = init_done_rx
        .recv_timeout(DEADLOCK_WAIT)
        .expect("init_rx deadlocked waiting for queued command Drop")
        .expect("init channel stayed open")
        .expect_err("init failure must return Err");
    init_waiter.join().expect("init waiter panicked");

    assert!(
        init_err.reason.contains(expected_reason),
        "unexpected init error: {}",
        init_err.reason
    );
    assert!(!thread.is_healthy());
    assert_eq!(thread.is_panicked(), expect_panic);
    assert!(
        !drop_completed.load(Ordering::SeqCst),
        "queued command Drop must still be gated when init_rx resolves"
    );

    // Both `thread.send()` and raw `cmd_sender.send()` must fail immediately
    // BEFORE the queued command's `Drop` is released.
    let send_err = thread
        .send(InitGateCmd::Ping)
        .expect_err("thread.send after init failure must fail fast");
    assert!(
        send_err.reason.contains(expected_reason),
        "unexpected send error: {}",
        send_err.reason
    );
    assert!(
        cmd_sender.send(InitGateCmd::Ping).is_err(),
        "raw cmd_sender must observe closed channel before queued Drop finishes"
    );

    // Confirm the worker thread actually entered and is blocked inside Drop.
    drop_entered_rx
        .recv_timeout(DEADLOCK_WAIT)
        .expect("queued command Drop did not start");
    assert!(
        !drop_completed.load(Ordering::SeqCst),
        "queued command Drop completed before gate release"
    );

    drop(cmd_sender);
    allow_drop_tx
        .send(())
        .expect("model thread dropped gate before receiving release");
    if expect_panic {
        let join_err = thread
            .shutdown_and_join()
            .expect_err("shutdown after init panic must report panic");
        assert!(
            join_err.contains(expected_reason),
            "unexpected join error: {join_err}"
        );
    } else {
        thread
            .shutdown_and_join()
            .expect("shutdown after non-panic init error should succeed");
    }
    assert!(
        drop_completed.load(Ordering::SeqCst),
        "queued command Drop must complete before thread exits"
    );
}

#[test]
fn init_failure_resolves_and_closes_channel_before_queued_command_drop_completes() {
    // 1. spawn_with_init returning Err
    {
        let (init_entered_tx, init_entered_rx) = std::sync::mpsc::channel();
        let (allow_fail_tx, allow_fail_rx) = std::sync::mpsc::channel();
        let (thread, init_rx) = ModelThread::<InitGateCmd>::spawn_with_init::<(), _, (), _>(
            move || {
                let _ = init_entered_tx.send(());
                let _ = allow_fail_rx.recv();
                Err(napi::Error::from_reason("gated init error"))
            },
            |_, _| {},
        );
        assert_init_failure_does_not_block_on_queued_drop(
            thread,
            init_rx,
            init_entered_rx,
            allow_fail_tx,
            false,
            "gated init error",
        );
    }

    // 2. spawn_with_init panicking
    {
        let (init_entered_tx, init_entered_rx) = std::sync::mpsc::channel();
        let (allow_fail_tx, allow_fail_rx) = std::sync::mpsc::channel();
        let (thread, init_rx) = ModelThread::<InitGateCmd>::spawn_with_init::<(), _, (), _>(
            move || {
                let _ = init_entered_tx.send(());
                let _ = allow_fail_rx.recv();
                panic!("gated init panic");
            },
            |_, _| {},
        );
        assert_init_failure_does_not_block_on_queued_drop(
            thread,
            init_rx,
            init_entered_rx,
            allow_fail_tx,
            true,
            "gated init panic",
        );
    }

    // 3. spawn_with_scheduler returning Err
    {
        let (init_entered_tx, init_entered_rx) = std::sync::mpsc::channel();
        let (allow_fail_tx, allow_fail_rx) = std::sync::mpsc::channel();
        let (thread, init_rx) = ModelThread::<InitGateCmd>::spawn_with_scheduler::<(), _, (), _>(
            move || {
                let _ = init_entered_tx.send(());
                let _ = allow_fail_rx.recv();
                Err(napi::Error::from_reason("gated scheduler init error"))
            },
            |_, _| LoopControl::Break,
        );
        assert_init_failure_does_not_block_on_queued_drop(
            thread,
            init_rx,
            init_entered_rx,
            allow_fail_tx,
            false,
            "gated scheduler init error",
        );
    }

    // 4. spawn_with_scheduler panicking
    {
        let (init_entered_tx, init_entered_rx) = std::sync::mpsc::channel();
        let (allow_fail_tx, allow_fail_rx) = std::sync::mpsc::channel();
        let (thread, init_rx) = ModelThread::<InitGateCmd>::spawn_with_scheduler::<(), _, (), _>(
            move || {
                let _ = init_entered_tx.send(());
                let _ = allow_fail_rx.recv();
                panic!("gated scheduler init panic");
            },
            |_, _| LoopControl::Break,
        );
        assert_init_failure_does_not_block_on_queued_drop(
            thread,
            init_rx,
            init_entered_rx,
            allow_fail_tx,
            true,
            "gated scheduler init panic",
        );
    }
}

enum HandlerGateCmd {
    BlockThenPanic {
        entered: std::sync::mpsc::Sender<()>,
        release: std::sync::mpsc::Receiver<()>,
        _reply: ResponseTx<()>,
    },
    Gated {
        _guard: GatedDrop,
    },
    Ping(ResponseTx<()>),
}

fn assert_handler_panic_does_not_block_on_queued_drop(
    thread: ModelThread<HandlerGateCmd>,
    init_rx: tokio::sync::oneshot::Receiver<napi::Result<()>>,
    expected_panic: &str,
) {
    init_rx.blocking_recv().unwrap().unwrap();
    let cmd_sender = thread.cmd_sender().expect("model sender missing");

    let (handler_entered_tx, handler_entered_rx) = std::sync::mpsc::channel();
    let (release_panic_tx, release_panic_rx) = std::sync::mpsc::channel();
    let (gated, drop_entered_rx, allow_drop_tx, drop_completed) = GatedDrop::new();

    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("failed to build current-thread runtime");

    rt.block_on(async {
        let boom_fut = send_and_await(&thread, |reply| HandlerGateCmd::BlockThenPanic {
            entered: handler_entered_tx,
            release: release_panic_rx,
            _reply: reply,
        });
        futures::pin_mut!(boom_fut);
        assert!(
            futures::poll!(boom_fut.as_mut()).is_pending(),
            "panicking command resolved before handler ran"
        );

        handler_entered_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("handler did not start");

        // Queue a command whose Drop is gated while the handler is still running.
        thread
            .send(HandlerGateCmd::Gated { _guard: gated })
            .expect("enqueue gated command behind active handler");

        // Trigger the handler panic, then wait until the worker thread is
        // actively blocked inside the queued command's Drop.
        release_panic_tx
            .send(())
            .expect("handler dropped release gate prematurely");
        drop_entered_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("queued command Drop did not start after handler panic");
        assert!(
            !drop_completed.load(Ordering::SeqCst),
            "queued command Drop completed before gate release"
        );

        // `send_and_await` must resolve immediately without waiting in
        // `wait_handler_settled()` behind the gated Drop.
        let started = std::time::Instant::now();
        let err = match futures::poll!(boom_fut.as_mut()) {
            std::task::Poll::Ready(Err(err)) => err,
            std::task::Poll::Ready(Ok(())) => {
                panic!("panicking command unexpectedly succeeded")
            }
            std::task::Poll::Pending => {
                panic!("send_and_await stayed pending after handler panic")
            }
        };
        assert!(
            started.elapsed() < std::time::Duration::from_millis(150),
            "send_and_await blocked behind queued command Drop ({:?})",
            started.elapsed()
        );
        assert!(
            err.reason.contains(expected_panic),
            "unexpected panic error: {}",
            err.reason
        );
        assert!(!thread.is_healthy());
        assert!(thread.is_panicked());

        // Both `thread.send()` and raw `cmd_sender.send()` must fail
        // immediately BEFORE the gated Drop is released.
        let (tx1, _rx1) = tokio::sync::oneshot::channel();
        let send_err = thread
            .send(HandlerGateCmd::Ping(tx1))
            .expect_err("thread.send after handler panic must fail fast");
        assert!(
            send_err.reason.contains(expected_panic),
            "unexpected send error: {}",
            send_err.reason
        );

        let (tx2, _rx2) = tokio::sync::oneshot::channel();
        assert!(
            cmd_sender.send(HandlerGateCmd::Ping(tx2)).is_err(),
            "raw cmd_sender must observe closed channel before queued Drop finishes"
        );
        assert!(
            !drop_completed.load(Ordering::SeqCst),
            "queued command Drop must still be gated"
        );
    });

    drop(cmd_sender);
    allow_drop_tx
        .send(())
        .expect("model thread dropped gate before receiving release");
    let join_err = thread
        .shutdown_and_join()
        .expect_err("shutdown after handler panic must report panic");
    assert!(
        join_err.contains(expected_panic),
        "unexpected join error: {join_err}"
    );
    assert!(
        drop_completed.load(Ordering::SeqCst),
        "queued command Drop must run once gate is released"
    );
}

#[test]
fn handler_panic_settles_and_closes_channel_before_queued_command_drop_completes() {
    // 1. spawn_with_init handler panic
    let (init_thread, init_rx) = ModelThread::<HandlerGateCmd>::spawn_with_init(
        || Ok(((), ())),
        |_, cmd| match cmd {
            HandlerGateCmd::BlockThenPanic {
                entered,
                release,
                _reply,
            } => {
                let _ = entered.send(());
                let _ = release.recv();
                panic!("boom in init handler with gated queue");
            }
            HandlerGateCmd::Gated { .. } => {}
            HandlerGateCmd::Ping(reply) => {
                let _ = reply.send(Ok(()));
            }
        },
    );
    assert_handler_panic_does_not_block_on_queued_drop(
        init_thread,
        init_rx,
        "boom in init handler with gated queue",
    );

    // 2. spawn_with_scheduler handler panic
    let (sched_thread, init_rx) = ModelThread::<HandlerGateCmd>::spawn_with_scheduler(
        || Ok(((), ())),
        |_, rx| match rx.blocking_recv() {
            Some(HandlerGateCmd::BlockThenPanic {
                entered,
                release,
                _reply,
            }) => {
                let _ = entered.send(());
                let _ = release.recv();
                panic!("boom in scheduler handler with gated queue");
            }
            Some(HandlerGateCmd::Gated { .. }) => LoopControl::Continue,
            Some(HandlerGateCmd::Ping(reply)) => {
                let _ = reply.send(Ok(()));
                LoopControl::Continue
            }
            None => LoopControl::Break,
        },
    );
    assert_handler_panic_does_not_block_on_queued_drop(
        sched_thread,
        init_rx,
        "boom in scheduler handler with gated queue",
    );
}

/// Regression test: a panicking `Sender::closed()` waker invoked synchronously
/// by `cmd_rx.close()` must not bypass unhealthy publication, handler
/// settlement, or init-error delivery, nor overwrite the original handler panic.
#[test]
fn panicking_closed_waker_still_publishes_health_and_init_error() {
    use std::future::Future;
    use std::task::{Context, Poll, RawWaker, RawWakerVTable, Waker};

    fn panicking_waker() -> Waker {
        unsafe fn clone(_: *const ()) -> RawWaker {
            RawWaker::new(std::ptr::null(), &VTABLE)
        }
        unsafe fn wake(_: *const ()) {
            panic!("closed() waker exploded");
        }
        unsafe fn wake_by_ref(_: *const ()) {
            panic!("closed() waker exploded");
        }
        unsafe fn drop(_: *const ()) {}
        static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, wake, wake_by_ref, drop);
        // SAFETY: VTABLE functions never dereference the null data pointer.
        unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
    }

    // 1. Init error with a registered panicking `closed()` waker.
    let (init_started_tx, init_started_rx) = std::sync::mpsc::channel();
    let (init_release_tx, init_release_rx) = std::sync::mpsc::channel();
    let (init_thread, init_rx) = ModelThread::<()>::spawn_with_init::<(), _, (), _>(
        move || {
            let _ = init_started_tx.send(());
            let _ = init_release_rx.recv();
            Err(napi::Error::from_reason("simulated init failure"))
        },
        |_, _| {},
    );
    init_started_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("init thread started");
    {
        let raw_tx = init_thread.cmd_sender().expect("raw sender");
        let closed_fut = raw_tx.closed();
        tokio::pin!(closed_fut);
        let waker = panicking_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(
            matches!(closed_fut.as_mut().poll(&mut cx), Poll::Pending),
            "closed() must register the panicking waker before init fails"
        );
        let _ = init_release_tx.send(());

        let init_err = init_rx
            .blocking_recv()
            .expect("init_rx must still deliver the error even when closed() waker panics")
            .expect_err("init failure must return Err");
        assert_eq!(init_err.reason, "simulated init failure");
        assert!(!init_thread.is_healthy());
        assert!(init_thread.is_panicked());
        assert!(init_thread.send(()).is_err());
        assert!(raw_tx.send(()).is_err());
    }
    let join_err = init_thread
        .shutdown_and_join()
        .expect_err("shutdown reports waker panic");
    assert!(join_err.contains("closed() waker exploded"));

    // 2. Handler panic with a registered panicking `closed()` waker.
    let (handler_thread, init_rx) = ModelThread::<ResponseTx<()>>::spawn_with_scheduler(
        || Ok(((), ())),
        |_, rx| match rx.blocking_recv() {
            Some(_reply) => panic!("original handler panic"),
            None => LoopControl::Break,
        },
    );
    init_rx.blocking_recv().unwrap().unwrap();
    {
        let raw_tx = handler_thread.cmd_sender().expect("raw sender");
        let closed_fut = raw_tx.closed();
        tokio::pin!(closed_fut);
        let waker = panicking_waker();
        let mut cx = Context::from_waker(&waker);
        assert!(matches!(closed_fut.as_mut().poll(&mut cx), Poll::Pending));

        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let err = rt
            .block_on(send_and_await(&handler_thread, |reply| reply))
            .expect_err("handler panic must still settle send_and_await");
        assert!(
            err.reason.contains("original handler panic"),
            "original handler panic must be preserved: {}",
            err.reason
        );
        assert!(!handler_thread.is_healthy());
        assert!(handler_thread.is_panicked());
        let (tx, _rx) = tokio::sync::oneshot::channel();
        assert!(
            handler_thread
                .send(tx)
                .expect_err("send after panic must fail")
                .reason
                .contains("original handler panic")
        );
        let (tx, _rx) = tokio::sync::oneshot::channel();
        assert!(raw_tx.send(tx).is_err());
    }
    let join_err = handler_thread
        .shutdown_and_join()
        .expect_err("shutdown reports original panic");
    assert!(join_err.contains("original handler panic"));
}
