//! Shared NAPI streaming glue: the `StreamTx → ThreadsafeFunction`
//! forwarding pump every streaming chat entry point spawns.
//!
//! Each streaming entry point dispatches via [`start_chat_stream`] + one
//! `thread.send(ChatCmd::Stream…)` call, which sets up:
//!
//! ```text
//! let tool_schemas = ToolArgSchemas::from_config(&config);
//! let cancelled = Arc::new(AtomicBool::new(false));
//! let (stream_tx, stream_rx) = stream_channel(CHAT_STREAM_NATIVE_QUEUE_LIMIT);
//! self.thread.send(Cmd::Stream… { …, stream_tx, cancelled: cancelled.clone() })?;
//! let callback = Arc::new(callback);
//! tokio::spawn(async move {
//!     // recv + coerce the terminal chunk's tool-call args against the schemas
//!     while let Some(result) = recv_coerced(&mut stream_rx, tool_schemas.as_deref()).await {
//!         callback.call(result, ThreadsafeFunctionCallMode::NonBlocking);
//!     }
//! });
//! Ok(ChatStreamHandle { cancelled, stop, progress })
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use napi::Status;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};

use crate::engine::progress::TurnProgress;
use crate::engine::types::{ChatResult, ChatStreamChunk, ChatStreamHandle};
use crate::model_thread::{
    ModelThread, ResponseTx, StreamRx, StreamTx, send_and_await, stream_channel_with_limits,
};
use crate::tools::{ToolArgSchemas, coerce_chunk, coerce_tool_calls};

/// Bound the N-API callback queue (`64` credit window + `8` terminal headroom
/// so `done: true` / `Err` chunks never hit `Status::QueueFull` when flow
/// control is enabled).
pub(crate) const CHAT_STREAM_CALLBACK_QUEUE_LIMIT: usize = 72;
/// Per-lane soft item watermark on the model-thread-to-Tokio mailbox.
pub(crate) const CHAT_STREAM_NATIVE_QUEUE_LIMIT: usize = 64;
/// Hysteresis low-water mark before a paused lane resumes decoding.
pub(crate) const CHAT_STREAM_NATIVE_LOW_WATER: usize = 32;
/// Per-lane soft byte watermark (2 MiB) so giant chunks still apply backpressure.
pub(crate) const CHAT_STREAM_NATIVE_BYTE_LIMIT: usize = 2 * 1024 * 1024;
/// Hysteresis low-water byte mark (1 MiB).
pub(crate) const CHAT_STREAM_NATIVE_BYTE_LOW_WATER: usize = 1024 * 1024;

/// Pull-based credit coordinator between JS `_runChatStream` and the Tokio
/// stream pump. Starts with `window = usize::MAX` so legacy direct NAPI
/// callers that never invoke `enable_flow_control` / `ack_events` stay
/// 100% compatible.
#[derive(Debug)]
pub(crate) struct StreamFlowControl {
    in_flight: AtomicUsize,
    window: AtomicUsize,
    credit_notify: Arc<tokio::sync::Notify>,
}

impl StreamFlowControl {
    pub(crate) fn new() -> Self {
        Self {
            in_flight: AtomicUsize::new(0),
            window: AtomicUsize::new(usize::MAX),
            credit_notify: Arc::new(tokio::sync::Notify::new()),
        }
    }

    pub(crate) fn wake_notify(&self) -> Arc<tokio::sync::Notify> {
        Arc::clone(&self.credit_notify)
    }

    pub(crate) fn wake_all(&self) {
        self.credit_notify.notify_waiters();
    }

    pub(crate) fn enable(&self, window: usize) {
        self.window.store(window.max(1), Ordering::Release);
        self.credit_notify.notify_waiters();
    }

    pub(crate) fn ack(&self, count: usize) {
        if count == 0 {
            return;
        }
        let mut cur = self.in_flight.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_sub(count);
            match self.in_flight.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
        self.credit_notify.notify_waiters();
    }

    /// Reserve one in-flight credit BEFORE handing a non-terminal item to the
    /// N-API callback queue so a fast callback running on the Node event loop
    /// cannot call `ack(1)` while `in_flight == 0` and lose its credit.
    pub(crate) fn reserve_credit(&self) {
        self.in_flight.fetch_add(1, Ordering::AcqRel);
    }

    /// Park the Tokio stream pump while JS already holds `>= window`
    /// unacknowledged delta events. Returns `false` if hard-cancelled or if
    /// the scheduler timed out the stalled lane.
    pub(crate) async fn wait_for_credit(
        &self,
        cancelled: &AtomicBool,
        stop_requested: &AtomicBool,
        stream_rx: &StreamRx<ChatStreamChunk>,
    ) -> bool {
        loop {
            let notified = self.credit_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            if stream_rx.is_stalled_aborted() {
                return false;
            }
            if cancelled.load(Ordering::Acquire) && !stop_requested.load(Ordering::Acquire) {
                return false;
            }
            let window = self.window.load(Ordering::Acquire);
            if self.in_flight.load(Ordering::Acquire) < window {
                return true;
            }
            notified.await;
        }
    }
}
pub(crate) type ChatStreamCallback = ThreadsafeFunction<
    ChatStreamChunk,
    (),
    ChatStreamChunk,
    Status,
    true,
    false,
    CHAT_STREAM_CALLBACK_QUEUE_LIMIT,
>;

/// Everything a streaming NAPI entry point needs to dispatch one
/// streaming chat command: the cancel flag to embed in the command,
/// the `stream_tx` the model thread writes into, and the
/// [`ChatStreamHandle`] to return to JS.
pub struct ChatStreamPlumbing {
    /// Cooperative-cancel flag; clone goes into the command, the
    /// original lives inside `handle`.
    pub cancelled: Arc<AtomicBool>,
    /// Producer end for the model thread (moves into the command).
    pub stream_tx: StreamTx<ChatStreamChunk>,
    /// Handle returned to the JS caller (`.cancel()` support).
    pub handle: ChatStreamHandle,
}

/// Build the cancel flag + mpsc channel and spawn the forwarding pump.
///
/// Must be called from a Tokio runtime context (every `#[napi]` async
/// method qualifies). If the subsequent `thread.send(..)` fails, dropping
/// the returned plumbing closes the channel and the pump task exits on
/// its own.
///
/// `tool_schemas` (from [`ToolArgSchemas::from_config`]) coerces the terminal
/// chunk's tool-call arguments before JS sees them.
pub(crate) fn start_chat_stream(
    callback: ChatStreamCallback,
    tool_schemas: Option<Arc<ToolArgSchemas>>,
) -> ChatStreamPlumbing {
    let (plumbing, stream_rx) = chat_stream_plumbing();
    spawn_stream_pump(
        stream_rx,
        callback,
        Arc::clone(&plumbing.cancelled),
        Arc::clone(&plumbing.handle.stop),
        Arc::clone(&plumbing.handle.flow_control),
        tool_schemas,
    );
    plumbing
}

/// The plumbing for one streaming request plus the receiver the model
/// thread's chunks arrive on. The handle and `stream_tx` share the cancel
/// flag and the request's [`TurnProgress`].
pub fn chat_stream_plumbing() -> (ChatStreamPlumbing, StreamRx<ChatStreamChunk>) {
    let cancelled = Arc::new(AtomicBool::new(false));
    let stop = Arc::new(AtomicBool::new(false));
    let progress = Arc::new(TurnProgress::new());
    let flow_control = Arc::new(StreamFlowControl::new());
    let (mut stream_tx, stream_rx) = stream_channel_with_limits(
        CHAT_STREAM_NATIVE_QUEUE_LIMIT,
        CHAT_STREAM_NATIVE_LOW_WATER,
        CHAT_STREAM_NATIVE_BYTE_LIMIT,
        CHAT_STREAM_NATIVE_BYTE_LOW_WATER,
        Arc::clone(&progress),
    );
    stream_tx.watch_stop(Arc::clone(&cancelled), Arc::clone(&stop));
    stream_tx.attach_flow_wake(flow_control.wake_notify());
    (
        ChatStreamPlumbing {
            cancelled: cancelled.clone(),
            stream_tx,
            handle: ChatStreamHandle {
                cancelled,
                stop,
                progress,
                flow_control,
            },
        },
        stream_rx,
    )
}

/// Core forwarding pump loop shared by [`spawn_stream_pump`] and pure-CPU unit
/// tests. Returns `true` iff `dispatch` reported `Status::QueueFull`.
async fn run_stream_pump<F>(
    mut stream_rx: StreamRx<ChatStreamChunk>,
    mut dispatch: F,
    cancelled: Arc<AtomicBool>,
    stop_requested: Arc<AtomicBool>,
    flow_control: Arc<StreamFlowControl>,
    tool_schemas: Option<Arc<ToolArgSchemas>>,
) -> bool
where
    F: FnMut(napi::Result<ChatStreamChunk>) -> Status,
{
    while let Some(result) = recv_coerced(&mut stream_rx, tool_schemas.as_deref()).await {
        let is_terminal = matches!(&result, Err(_) | Ok(ChatStreamChunk { done: true, .. }));
        if !is_terminal {
            if !flow_control
                .wait_for_credit(&cancelled, &stop_requested, &stream_rx)
                .await
            {
                // Hard cancel or backpressure stall timeout: discard this
                // pending delta and any further queued deltas, then forward
                // the single terminal outcome (`done: true` or `Err`) so
                // callers waiting on the native terminal callback never hang.
                while let Some(next) = recv_coerced(&mut stream_rx, tool_schemas.as_deref()).await {
                    if matches!(&next, Err(_) | Ok(ChatStreamChunk { done: true, .. })) {
                        let status = dispatch(next);
                        if status == Status::QueueFull {
                            cancelled.store(true, Ordering::Release);
                            flow_control.wake_all();
                            return true;
                        }
                        break;
                    }
                }
                break;
            }
            flow_control.reserve_credit();
        }
        match dispatch(result) {
            Status::Ok => {}
            Status::QueueFull => {
                if !is_terminal {
                    flow_control.ack(1);
                }
                cancelled.store(true, Ordering::Release);
                flow_control.wake_all();
                return true;
            }
            _ => {
                // The JS callback is closing or otherwise unavailable.
                // Release the reserved credit and stop the native turn.
                if !is_terminal {
                    flow_control.ack(1);
                }
                cancelled.store(true, Ordering::Release);
                flow_control.wake_all();
                break;
            }
        }
        if is_terminal {
            break;
        }
    }
    false
}

/// The forwarding pump: drain the model thread's stream mailbox into
/// the JS callback until the producer drops (turn finished or the
/// model thread exited). When JS flow control is active, non-terminal chunks
/// wait for consumer acks before entering the N-API callback queue so slow
/// readers naturally fill their own per-lane mailbox and pause only their own
/// scheduler lane. Terminal chunks (`done: true` or `Err`) bypass credit waits
/// so completion and timeout errors always reach JS.
pub(crate) fn spawn_stream_pump(
    stream_rx: StreamRx<ChatStreamChunk>,
    callback: ChatStreamCallback,
    cancelled: Arc<AtomicBool>,
    stop_requested: Arc<AtomicBool>,
    flow_control: Arc<StreamFlowControl>,
    tool_schemas: Option<Arc<ToolArgSchemas>>,
) {
    let callback = Arc::new(callback);
    tokio::spawn(async move {
        let queue_full = run_stream_pump(
            stream_rx,
            |result| callback.call(result, ThreadsafeFunctionCallMode::NonBlocking),
            cancelled,
            stop_requested,
            flow_control,
            tool_schemas,
        )
        .await;
        if queue_full {
            let callback = Arc::clone(&callback);
            tokio::task::spawn_blocking(move || {
                let _ = callback.call(
                    Err(napi::Error::from_reason(format!(
                        "Native chat stream callback backlog exceeded {} buffered events",
                        CHAT_STREAM_CALLBACK_QUEUE_LIMIT
                    ))),
                    ThreadsafeFunctionCallMode::Blocking,
                );
            });
        }
    });
}

/// The pump's receive step: the next chunk, its tool calls coerced against
/// `tool_schemas`.
async fn recv_coerced(
    stream_rx: &mut StreamRx<ChatStreamChunk>,
    tool_schemas: Option<&ToolArgSchemas>,
) -> Option<napi::Result<ChatStreamChunk>> {
    let mut result = stream_rx.recv().await?;
    coerce_chunk(tool_schemas, &mut result);
    Some(result)
}

/// [`send_and_await`] for a non-streaming chat turn: the reply's tool calls
/// are coerced against `tool_schemas` before JS sees them.
pub(crate) async fn send_chat_and_await<Cmd, F, C>(
    thread: &ModelThread<Cmd>,
    tool_schemas: Option<Arc<ToolArgSchemas>>,
    make_cmd: F,
) -> napi::Result<ChatResult>
where
    Cmd: Send + 'static,
    F: FnOnce(ResponseTx<ChatResult>) -> C,
    C: Into<Cmd>,
{
    let mut result = send_and_await(thread, make_cmd).await?;
    coerce_tool_calls(tool_schemas.as_deref(), &mut result.tool_calls);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::engine::types::ChatConfig;
    use crate::tokenizer::{FunctionDefinition, FunctionParameters, ToolDefinition};
    use crate::tools::ToolCallResult;

    fn schemas() -> Arc<ToolArgSchemas> {
        ToolArgSchemas::from_config(&ChatConfig {
            tools: Some(vec![ToolDefinition {
                r#type: "function".to_string(),
                function: FunctionDefinition {
                    name: "t".to_string(),
                    description: None,
                    parameters: Some(FunctionParameters {
                        r#type: "object".to_string(),
                        properties: Some(r#"{"n": {"type": "integer"}}"#.to_string()),
                        required: None,
                    }),
                },
            }]),
            ..Default::default()
        })
        .unwrap()
    }

    fn uncoerced_call() -> ToolCallResult {
        ToolCallResult::ok("t".to_string(), json!({"n": "4"}), String::new())
            .with_raw_argument_text([("n".to_string(), "4".to_string())].into())
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
    }

    #[test]
    fn pump_step_coerces_the_terminal_chunk() {
        let (tx, mut rx) = crate::model_thread::stream_channel(1);
        tx.send(Ok(ChatStreamChunk {
            text: String::new(),
            done: true,
            finish_reason: Some("tool_calls".to_string()),
            tool_calls: Some(vec![uncoerced_call()]),
            thinking: None,
            thinking_enabled: None,
            num_tokens: None,
            prompt_tokens: None,
            reasoning_tokens: None,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            raw_text: None,
            public_raw_text: None,
            text_authoritative: None,
            cached_tokens: None,
            performance: None,
            is_reasoning: None,
            prompt_parts: None,
        }))
        .unwrap();
        drop(tx);
        let s = schemas();
        let rt = runtime();
        let chunk = rt
            .block_on(recv_coerced(&mut rx, Some(&s)))
            .unwrap()
            .unwrap();
        assert_eq!(chunk.tool_calls.unwrap()[0].arguments, json!({"n": 4}));
        assert!(rt.block_on(recv_coerced(&mut rx, Some(&s))).is_none());
    }

    #[test]
    fn send_chat_and_await_coerces_the_reply() {
        struct Turn(ResponseTx<ChatResult>);
        let (thread, init_rx) = ModelThread::<Turn>::spawn_with_init(
            || Ok(((), ())),
            |_, Turn(reply)| {
                let _ = reply.send(Ok(ChatResult {
                    text: String::new(),
                    tool_calls: vec![uncoerced_call()],
                    thinking: None,
                    thinking_enabled: false,
                    num_tokens: 0,
                    prompt_tokens: 0,
                    reasoning_tokens: 0,
                    reasoning_close: None,
                    reasoning_cut_at: None,
                    reasoning_cycle_period: None,
                    reasoning_stray_closes: None,
                    finish_reason: "tool_calls".to_string(),
                    raw_text: String::new(),
                    public_raw_text: None,
                    cached_tokens: 0,
                    performance: None,
                    prompt_parts: None,
                }));
            },
        );
        init_rx.blocking_recv().unwrap().unwrap();
        let result = runtime()
            .block_on(send_chat_and_await(&thread, Some(schemas()), Turn))
            .unwrap();
        assert_eq!(result.tool_calls[0].arguments, json!({"n": 4}));
    }

    fn done_chunk(finish_reason: &str, num_tokens: u32) -> ChatStreamChunk {
        ChatStreamChunk {
            text: String::new(),
            done: true,
            finish_reason: Some(finish_reason.to_string()),
            tool_calls: None,
            thinking: None,
            thinking_enabled: Some(false),
            num_tokens: Some(num_tokens),
            prompt_tokens: None,
            reasoning_tokens: None,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            raw_text: None,
            public_raw_text: None,
            text_authoritative: None,
            cached_tokens: None,
            performance: None,
            is_reasoning: None,
            prompt_parts: None,
        }
    }

    /// Splash `Engine::stop`: a stopped turn with tokens finishes "stop"; one
    /// with none, or one a cancel ended, stays "cancelled"; a finish the turn
    /// reached on its own is kept.
    ///
    /// Mutation: the sink skips the rename; (a) reads "cancelled".
    #[test]
    fn a_stopped_stream_finishes_stop() {
        use crate::engine::backend::ChunkSink;
        let finish = |end: &dyn Fn(&ChatStreamHandle), reason: &str, tokens: u32| {
            let (plumbing, mut rx) = chat_stream_plumbing();
            end(&plumbing.handle);
            ChunkSink::send(&plumbing.stream_tx, Ok(done_chunk(reason, tokens)));
            rx.try_recv().unwrap().unwrap().finish_reason.unwrap()
        };
        let stop = |handle: &ChatStreamHandle| handle.stop();
        let cancel = |handle: &ChatStreamHandle| handle.cancel();
        assert_eq!(finish(&stop, "cancelled", 20), "stop");
        assert_eq!(finish(&stop, "cancelled", 0), "cancelled");
        assert_eq!(finish(&cancel, "cancelled", 20), "cancelled");
        assert_eq!(finish(&stop, "tool_calls", 20), "tool_calls");
    }

    fn delta_chunk(text: &str) -> ChatStreamChunk {
        ChatStreamChunk {
            text: text.to_string(),
            done: false,
            finish_reason: None,
            tool_calls: None,
            thinking: None,
            thinking_enabled: None,
            num_tokens: None,
            prompt_tokens: None,
            reasoning_tokens: None,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            raw_text: None,
            public_raw_text: None,
            text_authoritative: None,
            cached_tokens: None,
            performance: None,
            is_reasoning: None,
            prompt_parts: None,
        }
    }

    /// Regression test: with `window = 1`, if the JS callback runs and calls
    /// `ack_events(1)` synchronously BEFORE `tsfn.call` returns, reserving
    /// credit ahead of dispatch prevents the ack from being dropped at
    /// `in_flight == 0` (which would otherwise leave a phantom credit and
    /// deadlock the second delta).
    #[test]
    fn fast_synchronous_ack_with_window_one_never_loses_credit() {
        let (plumbing, rx) = chat_stream_plumbing();
        plumbing.handle.enable_flow_control(1);
        plumbing.stream_tx.mark_scheduled_lane();
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("a")), false)
            .expect("delta a");
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("b")), false)
            .expect("delta b");
        plumbing
            .stream_tx
            .push_nonblocking(Ok(done_chunk("stop", 2)), true)
            .expect("done");
        drop(plumbing.stream_tx);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");
        let delivered = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(String, bool)>::new()));
        let delivered_for_cb = Arc::clone(&delivered);
        let flow = Arc::clone(&plumbing.handle.flow_control);
        let flow_for_cb = Arc::clone(&flow);

        let queue_full = rt.block_on(async move {
            tokio::time::timeout(
                std::time::Duration::from_secs(1),
                run_stream_pump(
                    rx,
                    move |item| {
                        let chunk = item.expect("chunk ok");
                        delivered_for_cb
                            .lock()
                            .unwrap()
                            .push((chunk.text.clone(), chunk.done));
                        // Simulate a fast callback invoking `ack_events(1)`
                        // before `tsfn.call(...)` returns to the pump.
                        if !chunk.done {
                            flow_for_cb.ack(1);
                        }
                        Status::Ok
                    },
                    Arc::clone(&plumbing.cancelled),
                    Arc::clone(&plumbing.handle.stop),
                    flow,
                    None,
                ),
            )
            .await
            .expect("pump deadlocked after fast synchronous ack with window=1")
        });

        assert!(!queue_full);
        assert_eq!(
            *delivered.lock().unwrap(),
            vec![
                ("a".to_string(), false),
                ("b".to_string(), false),
                (String::new(), true),
            ]
        );
        assert_eq!(
            plumbing
                .handle
                .flow_control
                .in_flight
                .load(Ordering::Acquire),
            0
        );
    }

    #[test]
    fn failed_dispatch_releases_reserved_credit() {
        let (plumbing, rx) = chat_stream_plumbing();
        plumbing.handle.enable_flow_control(1);
        plumbing.stream_tx.mark_scheduled_lane();
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("a")), false)
            .expect("delta a");
        drop(plumbing.stream_tx);

        let rt = runtime();
        let flow = Arc::clone(&plumbing.handle.flow_control);
        let queue_full = rt.block_on(run_stream_pump(
            rx,
            |_| Status::Closing,
            Arc::clone(&plumbing.cancelled),
            Arc::clone(&plumbing.handle.stop),
            flow,
            None,
        ));
        assert!(!queue_full);
        assert!(plumbing.cancelled.load(Ordering::Acquire));
        assert_eq!(
            plumbing
                .handle
                .flow_control
                .in_flight
                .load(Ordering::Acquire),
            0
        );
    }

    /// Regression test: in legacy mode (direct N-API callback without
    /// `enable_flow_control`), calling `handle.cancel()` while non-terminal
    /// deltas are buffered must discard those deltas while still forwarding
    /// the single terminal outcome (`done: true` or `Err`) so callers waiting
    /// on the terminal callback do not hang.
    #[test]
    fn cancel_with_buffered_delta_forwards_terminal_outcome_in_legacy_mode() {
        // Case A: buffered deltas followed by terminal `done: true` ("cancelled").
        {
            let (plumbing, rx) = chat_stream_plumbing();
            plumbing.stream_tx.mark_scheduled_lane();
            plumbing
                .stream_tx
                .push_nonblocking(Ok(delta_chunk("d1")), false)
                .expect("delta 1");
            plumbing
                .stream_tx
                .push_nonblocking(Ok(delta_chunk("d2")), false)
                .expect("delta 2");
            plumbing
                .stream_tx
                .push_nonblocking(Ok(done_chunk("cancelled", 2)), true)
                .expect("terminal done");
            drop(plumbing.stream_tx);

            // Hard cancel before pump consumes the buffered deltas.
            plumbing.handle.cancel();

            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("runtime");
            let delivered = Arc::new(std::sync::Mutex::new(Vec::<(bool, Option<String>)>::new()));
            let delivered_for_cb = Arc::clone(&delivered);
            let flow = Arc::clone(&plumbing.handle.flow_control);

            let queue_full = rt.block_on(async move {
                tokio::time::timeout(
                    std::time::Duration::from_secs(1),
                    run_stream_pump(
                        rx,
                        move |item| {
                            let chunk = item.expect("terminal done chunk");
                            delivered_for_cb
                                .lock()
                                .unwrap()
                                .push((chunk.done, chunk.finish_reason));
                            Status::Ok
                        },
                        Arc::clone(&plumbing.cancelled),
                        Arc::clone(&plumbing.handle.stop),
                        flow,
                        None,
                    ),
                )
                .await
                .expect("legacy cancel pump must not hang")
            });

            assert!(!queue_full);
            assert_eq!(
                *delivered.lock().unwrap(),
                vec![(true, Some("cancelled".to_string()))],
                "pending deltas must be discarded while forwarding the single terminal chunk"
            );
        }

        // Case B: buffered delta followed by terminal `Err`.
        {
            let (plumbing, rx) = chat_stream_plumbing();
            plumbing.stream_tx.mark_scheduled_lane();
            plumbing
                .stream_tx
                .push_nonblocking(Ok(delta_chunk("d1")), false)
                .expect("delta 1");
            plumbing
                .stream_tx
                .push_nonblocking(
                    Err(napi::Error::from_reason("cancelled before finish")),
                    true,
                )
                .expect("terminal err");
            drop(plumbing.stream_tx);

            plumbing.handle.cancel();

            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("runtime");
            let errors = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
            let errors_for_cb = Arc::clone(&errors);
            let flow = Arc::clone(&plumbing.handle.flow_control);

            let queue_full = rt.block_on(async move {
                tokio::time::timeout(
                    std::time::Duration::from_secs(1),
                    run_stream_pump(
                        rx,
                        move |item| {
                            match item {
                                Err(err) => errors_for_cb.lock().unwrap().push(err.reason),
                                Ok(chunk) => panic!(
                                    "unexpected non-error chunk after cancel: done={}, text={}",
                                    chunk.done, chunk.text
                                ),
                            }
                            Status::Ok
                        },
                        Arc::clone(&plumbing.cancelled),
                        Arc::clone(&plumbing.handle.stop),
                        flow,
                        None,
                    ),
                )
                .await
                .expect("legacy cancel error pump must not hang")
            });

            assert!(!queue_full);
            assert_eq!(
                *errors.lock().unwrap(),
                vec!["cancelled before finish".to_string()]
            );
        }
    }

    /// Regression test: in credit-controlled mode (`window = 1`), cancelling
    /// while the pump is parked waiting for credit on a buffered delta must
    /// wake the pump, discard buffered deltas, and forward the single terminal
    /// chunk once the producer emits it.
    #[test]
    fn cancel_with_buffered_delta_in_credit_mode_forwards_terminal_outcome() {
        let (plumbing, rx) = chat_stream_plumbing();
        plumbing.handle.enable_flow_control(1);
        plumbing.stream_tx.mark_scheduled_lane();
        // Delta 1 consumes the sole credit; delta 2 parks in `wait_for_credit`;
        // delta 3 remains buffered behind it in the mailbox.
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("d1")), false)
            .expect("delta 1");
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("d2")), false)
            .expect("delta 2");
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("d3")), false)
            .expect("delta 3");

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");

        let delivered = Arc::new(std::sync::Mutex::new(Vec::<(String, bool)>::new()));
        let delivered_for_cb = Arc::clone(&delivered);
        let first_sent = Arc::new(tokio::sync::Notify::new());
        let first_sent_for_cb = Arc::clone(&first_sent);
        let flow = Arc::clone(&plumbing.handle.flow_control);
        let cancelled = Arc::clone(&plumbing.cancelled);
        let stop = Arc::clone(&plumbing.handle.stop);

        let queue_full = rt.block_on(async move {
            let pump = tokio::spawn(run_stream_pump(
                rx,
                move |item| {
                    let chunk = item.expect("chunk ok");
                    delivered_for_cb
                        .lock()
                        .unwrap()
                        .push((chunk.text.clone(), chunk.done));
                    if !chunk.done {
                        first_sent_for_cb.notify_one();
                    }
                    Status::Ok
                },
                cancelled,
                stop,
                flow,
                None,
            ));

            // Wait for delta 1 to be dispatched (without acking), then yield so
            // the pump pops delta 2 and parks inside `wait_for_credit`.
            first_sent.notified().await;
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;

            // Hard cancel while parked on credit, then emit the producer's
            // terminal cancelled chunk.
            plumbing.handle.cancel();
            plumbing
                .stream_tx
                .push_nonblocking(Ok(done_chunk("cancelled", 1)), true)
                .expect("terminal done");
            drop(plumbing.stream_tx);

            tokio::time::timeout(std::time::Duration::from_secs(1), pump)
                .await
                .expect("credit-controlled cancel pump must not hang")
                .expect("pump task panicked")
        });

        assert!(!queue_full);
        assert_eq!(
            *delivered.lock().unwrap(),
            vec![("d1".to_string(), false), (String::new(), true)],
            "d2 and d3 must be discarded while d1 and the single terminal chunk are delivered"
        );
    }
}
