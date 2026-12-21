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
#[cfg(not(feature = "test-hooks"))]
pub(crate) const CHAT_STREAM_NATIVE_QUEUE_LIMIT: usize = 64;
/// Hysteresis low-water mark before a paused lane resumes decoding.
pub(crate) const CHAT_STREAM_NATIVE_LOW_WATER: usize = 32;
/// Per-lane soft byte watermark (2 MiB) so giant chunks still apply backpressure.
pub(crate) const CHAT_STREAM_NATIVE_BYTE_LIMIT: usize = 2 * 1024 * 1024;
/// Hysteresis low-water byte mark (1 MiB).
pub(crate) const CHAT_STREAM_NATIVE_BYTE_LOW_WATER: usize = 1024 * 1024;

mod flow_control_vis {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    /// Pull-based credit coordinator between JS `_runChatStream` and the Tokio
    /// stream pump. Starts with `window = usize::MAX` so legacy direct NAPI
    /// callers that never invoke `enable_flow_control` / `ack_events` stay
    /// 100% compatible.
    #[derive(Debug)]
    pub struct StreamFlowControl {
        pub(super) in_flight: AtomicUsize,
        pub(super) window: AtomicUsize,
        pub(super) credit_notify: Arc<tokio::sync::Notify>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use flow_control_vis::StreamFlowControl;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use flow_control_vis::StreamFlowControl;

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

#[cfg(feature = "test-hooks")]
impl StreamFlowControl {
    #[doc(hidden)]
    pub fn ack_for_test(&self, count: usize) {
        self.ack(count);
    }

    #[doc(hidden)]
    pub fn in_flight_for_test(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub const CHAT_STREAM_NATIVE_QUEUE_LIMIT: usize = 64;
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
    let mut terminal_dispatched = false;
    let mut dispatch_closed = false;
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
                        match dispatch(next) {
                            Status::Ok => terminal_dispatched = true,
                            Status::QueueFull => {
                                cancelled.store(true, Ordering::Release);
                                flow_control.wake_all();
                                return true;
                            }
                            _ => {
                                dispatch_closed = true;
                                cancelled.store(true, Ordering::Release);
                                flow_control.wake_all();
                            }
                        }
                        break;
                    }
                }
                break;
            }
            flow_control.reserve_credit();
        }
        match dispatch(result) {
            Status::Ok => {
                if is_terminal {
                    terminal_dispatched = true;
                    break;
                }
            }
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
                dispatch_closed = true;
                cancelled.store(true, Ordering::Release);
                flow_control.wake_all();
                break;
            }
        }
    }
    let hard_cancelled =
        cancelled.load(Ordering::Acquire) && !stop_requested.load(Ordering::Acquire);
    if !terminal_dispatched
        && !dispatch_closed
        && !hard_cancelled
        && dispatch(Err(napi::Error::from_reason(
            "Model stream closed unexpectedly before completing",
        ))) == Status::QueueFull
    {
        cancelled.store(true, Ordering::Release);
        flow_control.wake_all();
        return true;
    }
    false
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub async fn run_stream_pump_for_test<F>(
    stream_rx: StreamRx<ChatStreamChunk>,
    dispatch: F,
    cancelled: Arc<AtomicBool>,
    stop_requested: Arc<AtomicBool>,
    flow_control: Arc<StreamFlowControl>,
    tool_schemas: Option<Arc<ToolArgSchemas>>,
) -> bool
where
    F: FnMut(napi::Result<ChatStreamChunk>) -> Status,
{
    run_stream_pump(
        stream_rx,
        dispatch,
        cancelled,
        stop_requested,
        flow_control,
        tool_schemas,
    )
    .await
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn handle_flow_control_for_test(handle: &ChatStreamHandle) -> Arc<StreamFlowControl> {
    Arc::clone(&handle.flow_control)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn handle_stop_for_test(handle: &ChatStreamHandle) -> Arc<AtomicBool> {
    Arc::clone(&handle.stop)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn stream_tx_mark_scheduled_lane_for_test(tx: &StreamTx<ChatStreamChunk>) {
    tx.mark_scheduled_lane();
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::result_large_err)]
pub fn stream_tx_push_nonblocking_for_test(
    tx: &StreamTx<ChatStreamChunk>,
    item: napi::Result<ChatStreamChunk>,
    terminal: bool,
) -> Result<(), napi::Result<ChatStreamChunk>> {
    tx.push_nonblocking(item, terminal)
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
#[cfg(not(feature = "test-hooks"))]
async fn recv_coerced(
    stream_rx: &mut StreamRx<ChatStreamChunk>,
    tool_schemas: Option<&ToolArgSchemas>,
) -> Option<napi::Result<ChatStreamChunk>> {
    recv_coerced_inner(stream_rx, tool_schemas).await
}

/// The pump's receive step: the next chunk, its tool calls coerced against
/// `tool_schemas`.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub async fn recv_coerced(
    stream_rx: &mut StreamRx<ChatStreamChunk>,
    tool_schemas: Option<&ToolArgSchemas>,
) -> Option<napi::Result<ChatStreamChunk>> {
    recv_coerced_inner(stream_rx, tool_schemas).await
}

async fn recv_coerced_inner(
    stream_rx: &mut StreamRx<ChatStreamChunk>,
    tool_schemas: Option<&ToolArgSchemas>,
) -> Option<napi::Result<ChatStreamChunk>> {
    let mut result = stream_rx.recv().await?;
    coerce_chunk(tool_schemas, &mut result);
    Some(result)
}

/// [`send_and_await`] for a non-streaming chat turn: the reply's tool calls
/// are coerced against `tool_schemas` before JS sees them.
#[cfg(not(feature = "test-hooks"))]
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
    send_chat_and_await_inner(thread, tool_schemas, make_cmd).await
}

/// [`send_and_await`] for a non-streaming chat turn: the reply's tool calls
/// are coerced against `tool_schemas` before JS sees them.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub async fn send_chat_and_await<Cmd, F, C>(
    thread: &ModelThread<Cmd>,
    tool_schemas: Option<Arc<ToolArgSchemas>>,
    make_cmd: F,
) -> napi::Result<ChatResult>
where
    Cmd: Send + 'static,
    F: FnOnce(ResponseTx<ChatResult>) -> C,
    C: Into<Cmd>,
{
    send_chat_and_await_inner(thread, tool_schemas, make_cmd).await
}

async fn send_chat_and_await_inner<Cmd, F, C>(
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
    use super::*;

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("tokio runtime")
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

    fn done_chunk(finish_reason: &str) -> ChatStreamChunk {
        ChatStreamChunk {
            text: String::new(),
            done: true,
            finish_reason: Some(finish_reason.to_string()),
            tool_calls: None,
            thinking: None,
            thinking_enabled: Some(false),
            num_tokens: Some(1),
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

    #[test]
    fn premature_close_before_any_chunk_dispatches_error() {
        let (plumbing, rx) = chat_stream_plumbing();
        drop(plumbing.stream_tx);

        let mut received = Vec::new();
        let queue_full = runtime().block_on(run_stream_pump(
            rx,
            |item| {
                received.push(item);
                Status::Ok
            },
            Arc::clone(&plumbing.cancelled),
            Arc::clone(&plumbing.handle.stop),
            Arc::clone(&plumbing.handle.flow_control),
            None,
        ));
        assert!(!queue_full);
        assert_eq!(received.len(), 1);
        let Err(err) = &received[0] else {
            panic!("expected premature-close Err");
        };
        assert_eq!(
            err.reason,
            "Model stream closed unexpectedly before completing"
        );
    }

    #[test]
    fn premature_close_after_deltas_dispatches_error() {
        let (plumbing, rx) = chat_stream_plumbing();
        plumbing.stream_tx.mark_scheduled_lane();
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("hello ")), false)
            .expect("delta 1");
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("world")), false)
            .expect("delta 2");
        drop(plumbing.stream_tx);

        let mut received = Vec::new();
        let queue_full = runtime().block_on(run_stream_pump(
            rx,
            |item| {
                received.push(item);
                Status::Ok
            },
            Arc::clone(&plumbing.cancelled),
            Arc::clone(&plumbing.handle.stop),
            Arc::clone(&plumbing.handle.flow_control),
            None,
        ));
        assert!(!queue_full);
        assert_eq!(received.len(), 3);
        assert_eq!(received[0].as_ref().expect("delta 1").text, "hello ");
        assert_eq!(received[1].as_ref().expect("delta 2").text, "world");
        let Err(err) = &received[2] else {
            panic!("expected premature-close Err after deltas");
        };
        assert_eq!(
            err.reason,
            "Model stream closed unexpectedly before completing"
        );
    }

    #[test]
    fn premature_close_after_stop_dispatches_error() {
        let (plumbing, rx) = chat_stream_plumbing();
        plumbing.stream_tx.mark_scheduled_lane();
        plumbing.handle.stop();
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("partial")), false)
            .expect("delta");
        drop(plumbing.stream_tx);

        let mut received = Vec::new();
        let queue_full = runtime().block_on(run_stream_pump(
            rx,
            |item| {
                received.push(item);
                Status::Ok
            },
            Arc::clone(&plumbing.cancelled),
            Arc::clone(&plumbing.handle.stop),
            Arc::clone(&plumbing.handle.flow_control),
            None,
        ));
        assert!(!queue_full);
        assert_eq!(received.len(), 2);
        assert_eq!(received[0].as_ref().expect("delta").text, "partial");
        let Err(err) = &received[1] else {
            panic!("expected premature-close Err after stop without terminal chunk");
        };
        assert_eq!(
            err.reason,
            "Model stream closed unexpectedly before completing"
        );
    }

    #[test]
    fn premature_close_after_hard_cancel_does_not_dispatch_spurious_error() {
        // Case 1: cancelled before any chunks were pushed.
        {
            let (plumbing, rx) = chat_stream_plumbing();
            plumbing.handle.cancel();
            drop(plumbing.stream_tx);

            let mut received = Vec::new();
            let queue_full = runtime().block_on(run_stream_pump(
                rx,
                |item| {
                    received.push(item);
                    Status::Ok
                },
                Arc::clone(&plumbing.cancelled),
                Arc::clone(&plumbing.handle.stop),
                Arc::clone(&plumbing.handle.flow_control),
                None,
            ));
            assert!(!queue_full);
            assert!(
                received.is_empty(),
                "hard-cancelled stream must not emit a spurious premature-close error"
            );
        }

        // Case 2: cancelled with buffered deltas and producer dropped without terminal chunk.
        {
            let (plumbing, rx) = chat_stream_plumbing();
            plumbing.stream_tx.mark_scheduled_lane();
            plumbing
                .stream_tx
                .push_nonblocking(Ok(delta_chunk("ignored")), false)
                .expect("delta");
            plumbing.handle.cancel();
            drop(plumbing.stream_tx);

            let mut received = Vec::new();
            let queue_full = runtime().block_on(run_stream_pump(
                rx,
                |item| {
                    received.push(item);
                    Status::Ok
                },
                Arc::clone(&plumbing.cancelled),
                Arc::clone(&plumbing.handle.stop),
                Arc::clone(&plumbing.handle.flow_control),
                None,
            ));
            assert!(!queue_full);
            assert!(
                received.is_empty(),
                "hard-cancelled stream with dropped producer must not emit spurious error"
            );
        }
    }

    #[test]
    fn normal_terminal_chunk_or_error_does_not_dispatch_extra_premature_close_error() {
        // Done chunk
        {
            let (plumbing, rx) = chat_stream_plumbing();
            plumbing.stream_tx.mark_scheduled_lane();
            plumbing
                .stream_tx
                .push_nonblocking(Ok(done_chunk("stop")), true)
                .expect("done");
            drop(plumbing.stream_tx);

            let mut received = Vec::new();
            let queue_full = runtime().block_on(run_stream_pump(
                rx,
                |item| {
                    received.push(item);
                    Status::Ok
                },
                Arc::clone(&plumbing.cancelled),
                Arc::clone(&plumbing.handle.stop),
                Arc::clone(&plumbing.handle.flow_control),
                None,
            ));
            assert!(!queue_full);
            assert_eq!(received.len(), 1);
            assert!(received[0].as_ref().expect("done chunk").done);
        }

        // Explicit terminal error
        {
            let (plumbing, rx) = chat_stream_plumbing();
            plumbing.stream_tx.mark_scheduled_lane();
            plumbing
                .stream_tx
                .push_nonblocking(Err(napi::Error::from_reason("real failure")), true)
                .expect("err");
            drop(plumbing.stream_tx);

            let mut received = Vec::new();
            let queue_full = runtime().block_on(run_stream_pump(
                rx,
                |item| {
                    received.push(item);
                    Status::Ok
                },
                Arc::clone(&plumbing.cancelled),
                Arc::clone(&plumbing.handle.stop),
                Arc::clone(&plumbing.handle.flow_control),
                None,
            ));
            assert!(!queue_full);
            assert_eq!(received.len(), 1);
            let Err(err) = &received[0] else {
                panic!("expected real failure Err");
            };
            assert_eq!(err.reason, "real failure");
        }
    }

    #[test]
    fn closed_dispatch_does_not_dispatch_extra_error_on_premature_close() {
        let (plumbing, rx) = chat_stream_plumbing();
        plumbing.stream_tx.mark_scheduled_lane();
        plumbing
            .stream_tx
            .push_nonblocking(Ok(delta_chunk("d1")), false)
            .expect("delta");
        drop(plumbing.stream_tx);

        let mut calls = 0usize;
        let queue_full = runtime().block_on(run_stream_pump(
            rx,
            |_| {
                calls += 1;
                Status::Closing
            },
            Arc::clone(&plumbing.cancelled),
            Arc::clone(&plumbing.handle.stop),
            Arc::clone(&plumbing.handle.flow_control),
            None,
        ));
        assert!(!queue_full);
        assert_eq!(calls, 1);
    }
}
