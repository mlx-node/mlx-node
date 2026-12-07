//! Generic dedicated-thread infrastructure for model state ownership.
//!
//! Each model instance gets its own OS thread that owns all model state
//! (weights, KV caches, tokenizer). Commands are sent via an unbounded
//! MPSC channel and responses flow back through oneshot or bounded streaming
//! mailboxes. This keeps model state off the NAPI/Tokio threads, avoids
//! `Send + Sync` requirements on MLX arrays, and prevents a slow consumer
//! from freezing sibling lanes or turning token output into an unbounded
//! native allocation.

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Oneshot sender for request–response commands.
pub type ResponseTx<T> = tokio::sync::oneshot::Sender<napi::Result<T>>;

/// Deliver the one-shot model-thread initialization result from whichever
/// side wins the spawn lifecycle: the new thread after `Builder::spawn`
/// succeeds, or the caller when OS thread creation itself fails.
fn send_init_result<T>(
    slot: &Mutex<Option<tokio::sync::oneshot::Sender<napi::Result<T>>>>,
    result: napi::Result<T>,
) {
    let mut sender = match slot.lock() {
        Ok(sender) => sender,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Some(sender) = sender.take() {
        let _ = sender.send(result);
    }
}

/// Optional byte-size estimator for items carried in a streaming mailbox.
pub trait StreamItemBytes {
    fn stream_item_bytes(&self) -> usize {
        0
    }
}

/// Outcome of a cancellable, timeout-bounded send on a non-scheduled
/// (exclusive whole-turn) streaming mailbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StreamSendOutcome {
    Sent,
    Closed,
    Cancelled,
    TimedOut,
}

struct MailboxState<T> {
    queue: VecDeque<(napi::Result<T>, usize)>,
    queued_bytes: usize,
    tx_count: usize,
    rx_closed: bool,
}

struct StreamMailbox<T> {
    state: Mutex<MailboxState<T>>,
    len: AtomicUsize,
    queued_bytes: AtomicUsize,
    rx_closed: AtomicBool,
    backpressured: AtomicBool,
    scheduled_lane: AtomicBool,
    stalled_abort: AtomicBool,
    soft_capacity: usize,
    low_water: usize,
    soft_byte_capacity: usize,
    low_byte_water: usize,
    byte_size_fn: fn(&T) -> usize,
    rx_notify: tokio::sync::Notify,
    rx_condvar: Condvar,
    tx_condvar: Condvar,
    flow_control_wake: OnceLock<Arc<tokio::sync::Notify>>,
}

impl<T> std::fmt::Debug for StreamMailbox<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamMailbox")
            .field("len", &self.len.load(Ordering::Relaxed))
            .field("queued_bytes", &self.queued_bytes.load(Ordering::Relaxed))
            .field("rx_closed", &self.rx_closed.load(Ordering::Relaxed))
            .field("backpressured", &self.backpressured.load(Ordering::Relaxed))
            .field(
                "scheduled_lane",
                &self.scheduled_lane.load(Ordering::Relaxed),
            )
            .field("soft_capacity", &self.soft_capacity)
            .field("low_water", &self.low_water)
            .field("soft_byte_capacity", &self.soft_byte_capacity)
            .finish()
    }
}

impl<T> StreamMailbox<T> {
    fn new(
        soft_capacity: usize,
        low_water: usize,
        soft_byte_capacity: usize,
        low_byte_water: usize,
        byte_size_fn: fn(&T) -> usize,
    ) -> Self {
        assert!(
            soft_capacity > 0,
            "stream mailbox capacity must be non-zero"
        );
        Self {
            state: Mutex::new(MailboxState {
                queue: VecDeque::with_capacity(soft_capacity.min(128)),
                queued_bytes: 0,
                tx_count: 1,
                rx_closed: false,
            }),
            len: AtomicUsize::new(0),
            queued_bytes: AtomicUsize::new(0),
            rx_closed: AtomicBool::new(false),
            backpressured: AtomicBool::new(false),
            scheduled_lane: AtomicBool::new(false),
            stalled_abort: AtomicBool::new(false),
            soft_capacity,
            low_water: low_water.min(soft_capacity.saturating_sub(1)),
            soft_byte_capacity,
            low_byte_water: low_byte_water.min(soft_byte_capacity),
            byte_size_fn,
            rx_notify: tokio::sync::Notify::new(),
            rx_condvar: Condvar::new(),
            tx_condvar: Condvar::new(),
            flow_control_wake: OnceLock::new(),
        }
    }

    fn item_bytes(&self, item: &napi::Result<T>) -> usize {
        match item {
            Ok(value) => (self.byte_size_fn)(value),
            Err(err) => err.reason.len(),
        }
    }

    fn update_watermarks_locked(&self, state: &MailboxState<T>) {
        let len = state.queue.len();
        let bytes = state.queued_bytes;
        self.len.store(len, Ordering::Release);
        self.queued_bytes.store(bytes, Ordering::Release);
        let currently = self.backpressured.load(Ordering::Acquire);
        let next = if currently {
            len > self.low_water || bytes > self.low_byte_water
        } else {
            len >= self.soft_capacity || bytes >= self.soft_byte_capacity
        };
        self.backpressured.store(next, Ordering::Release);
    }

    fn push_locked(&self, state: &mut MailboxState<T>, item: napi::Result<T>) {
        let bytes = self.item_bytes(&item);
        state.queued_bytes = state.queued_bytes.saturating_add(bytes);
        state.queue.push_back((item, bytes));
        self.update_watermarks_locked(state);
    }

    fn pop_locked(&self, state: &mut MailboxState<T>) -> Option<napi::Result<T>> {
        let (item, bytes) = state.queue.pop_front()?;
        state.queued_bytes = state.queued_bytes.saturating_sub(bytes);
        self.update_watermarks_locked(state);
        Some(item)
    }

    fn is_over_soft_limit_locked(&self, state: &MailboxState<T>) -> bool {
        state.queue.len() >= self.soft_capacity || state.queued_bytes >= self.soft_byte_capacity
    }
}

/// Producer side of one request's bounded streaming mailbox.
///
/// Scheduled multi-lane turns call [`Self::push_nonblocking`] so `"mlx-model"`
/// never stalls sibling lanes while one slow reader catches up. Exclusive
/// whole-turn callers use [`Self::send_blocking_cancellable`] (bounded by
/// cancel + stall timeout), and legacy single-consumer callers (such as TTS)
/// keep blocking backpressure via [`Self::send`].
#[derive(Debug)]
pub struct StreamTx<T> {
    mailbox: Arc<StreamMailbox<T>>,
    progress: Option<Arc<crate::engine::progress::TurnProgress>>,
    stop: Option<StopWatch>,
}

/// Consumer side of one request's bounded streaming mailbox.
#[derive(Debug)]
pub struct StreamRx<T> {
    mailbox: Arc<StreamMailbox<T>>,
}

/// The request's cancel flag and the stop bit `ChatStreamHandle::stop` sets
/// before it.
#[derive(Debug, Clone)]
struct StopWatch {
    cancelled: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
}

impl<T> Clone for StreamTx<T> {
    fn clone(&self) -> Self {
        let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        state.tx_count = state.tx_count.saturating_add(1);
        drop(state);
        Self {
            mailbox: Arc::clone(&self.mailbox),
            progress: self.progress.clone(),
            stop: self.stop.clone(),
        }
    }
}

impl<T> Drop for StreamTx<T> {
    fn drop(&mut self) {
        let closed = {
            let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
            state.tx_count = state.tx_count.saturating_sub(1);
            state.tx_count == 0
        };
        if closed {
            self.mailbox.rx_notify.notify_waiters();
            self.mailbox.rx_condvar.notify_all();
        }
    }
}

impl<T> Drop for StreamRx<T> {
    fn drop(&mut self) {
        self.close();
    }
}

impl<T> StreamTx<T> {
    pub(crate) fn progress(&self) -> Option<&Arc<crate::engine::progress::TurnProgress>> {
        self.progress.as_ref()
    }

    pub(crate) fn watch_stop(&mut self, cancelled: Arc<AtomicBool>, stop: Arc<AtomicBool>) {
        self.stop = Some(StopWatch { cancelled, stop });
    }

    pub(crate) fn cancel_flag(&self) -> Option<&Arc<AtomicBool>> {
        self.stop.as_ref().map(|watch| &watch.cancelled)
    }

    pub(crate) fn attach_flow_wake(&self, notify: Arc<tokio::sync::Notify>) {
        let _ = self.mailbox.flow_control_wake.set(notify);
    }

    /// The turn was ended by `ChatStreamHandle::stop`, not by a cancel.
    pub(crate) fn stop_requested(&self) -> bool {
        self.stop.as_ref().is_some_and(|watch| {
            watch.cancelled.load(Ordering::Acquire) && watch.stop.load(Ordering::Relaxed)
        })
    }

    /// Mark this stream as driven by `HybridSchedulerState` so chunk emission
    /// never blocks the `"mlx-model"` thread.
    pub(crate) fn mark_scheduled_lane(&self) {
        self.mailbox.scheduled_lane.store(true, Ordering::Release);
    }

    pub(crate) fn is_scheduled_lane(&self) -> bool {
        self.mailbox.scheduled_lane.load(Ordering::Acquire)
    }

    /// True while queued items or bytes exceed the mailbox soft watermark
    /// (with low-water hysteresis to prevent pause/resume thrash).
    pub(crate) fn is_backpressured(&self) -> bool {
        self.mailbox.backpressured.load(Ordering::Acquire)
    }

    /// True once the receiver has closed or been dropped.
    pub(crate) fn is_closed(&self) -> bool {
        self.mailbox.rx_closed.load(Ordering::Acquire)
    }

    /// Signal the forwarding pump that this lane timed out while stalled so a
    /// parked credit wait wakes up and delivers/drains the terminal error.
    pub(crate) fn abort_stalled(&self) {
        self.mailbox.stalled_abort.store(true, Ordering::Release);
        self.mailbox.rx_notify.notify_waiters();
        self.mailbox.rx_condvar.notify_all();
        if let Some(wake) = self.mailbox.flow_control_wake.get() {
            wake.notify_waiters();
        }
    }

    #[cfg(test)]
    pub(crate) fn queued_len(&self) -> usize {
        self.mailbox.len.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn queued_bytes(&self) -> usize {
        self.mailbox.queued_bytes.load(Ordering::Acquire)
    }

    /// Non-blocking enqueue used by scheduled multi-lane turns and terminal
    /// chunk/error delivery. Never blocks `"mlx-model"`.
    pub(crate) fn push_nonblocking(
        &self,
        item: napi::Result<T>,
        _terminal: bool,
    ) -> Result<(), napi::Result<T>> {
        let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.rx_closed {
            return Err(item);
        }
        self.mailbox.push_locked(&mut state, item);
        drop(state);
        self.mailbox.rx_notify.notify_one();
        self.mailbox.rx_condvar.notify_one();
        Ok(())
    }

    /// Bounded blocking enqueue for exclusive whole-turns: waits in short
    /// slices so cooperative cancellation, receiver drop, or stall timeout
    /// break out promptly without wedging the thread forever.
    pub(crate) fn send_blocking_cancellable(
        &self,
        item: napi::Result<T>,
        terminal: bool,
        cancelled: Option<&AtomicBool>,
        timeout: Duration,
    ) -> StreamSendOutcome {
        if terminal {
            return match self.push_nonblocking(item, true) {
                Ok(()) => StreamSendOutcome::Sent,
                Err(_) => StreamSendOutcome::Closed,
            };
        }
        let started = Instant::now();
        let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.rx_closed {
                return StreamSendOutcome::Closed;
            }
            if !self.mailbox.is_over_soft_limit_locked(&state) {
                self.mailbox.push_locked(&mut state, item);
                drop(state);
                self.mailbox.rx_notify.notify_one();
                self.mailbox.rx_condvar.notify_one();
                return StreamSendOutcome::Sent;
            }
            if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return StreamSendOutcome::Cancelled;
            }
            let elapsed = started.elapsed();
            if elapsed >= timeout {
                return StreamSendOutcome::TimedOut;
            }
            let slice = Duration::from_millis(10).min(timeout.saturating_sub(elapsed));
            let (guard, _) = self
                .mailbox
                .tx_condvar
                .wait_timeout(state, slice)
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
        }
    }

    /// Blocking send preserving fixed-capacity backpressure for single-consumer
    /// callers (e.g., TTS streaming and mailbox unit tests).
    pub fn send(
        &self,
        item: napi::Result<T>,
    ) -> Result<(), tokio::sync::mpsc::error::SendError<napi::Result<T>>> {
        let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        while self.mailbox.is_over_soft_limit_locked(&state) && !state.rx_closed {
            state = self
                .mailbox
                .tx_condvar
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        if state.rx_closed {
            return Err(tokio::sync::mpsc::error::SendError(item));
        }
        self.mailbox.push_locked(&mut state, item);
        drop(state);
        self.mailbox.rx_notify.notify_one();
        self.mailbox.rx_condvar.notify_one();
        Ok(())
    }
}

impl<T> StreamRx<T> {
    /// Close the receiver side without dropping unread items already queued,
    /// waking any blocked producer immediately.
    pub fn close(&mut self) {
        let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        state.rx_closed = true;
        self.mailbox.rx_closed.store(true, Ordering::Release);
        drop(state);
        self.mailbox.tx_condvar.notify_all();
    }

    pub(crate) fn is_stalled_aborted(&self) -> bool {
        self.mailbox.stalled_abort.load(Ordering::Acquire)
    }

    pub fn try_recv(&mut self) -> Result<napi::Result<T>, tokio::sync::mpsc::error::TryRecvError> {
        let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(item) = self.mailbox.pop_locked(&mut state) {
            drop(state);
            self.mailbox.tx_condvar.notify_one();
            return Ok(item);
        }
        if state.tx_count == 0 {
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected)
        } else {
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        }
    }

    pub fn blocking_recv(&mut self) -> Option<napi::Result<T>> {
        let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = self.mailbox.pop_locked(&mut state) {
                drop(state);
                self.mailbox.tx_condvar.notify_one();
                return Some(item);
            }
            if state.tx_count == 0 {
                return None;
            }
            state = self
                .mailbox
                .rx_condvar
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    pub async fn recv(&mut self) -> Option<napi::Result<T>> {
        loop {
            let notified = self.mailbox.rx_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let outcome = {
                let mut state = self.mailbox.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(item) = self.mailbox.pop_locked(&mut state) {
                    Some(Some(item))
                } else if state.tx_count == 0 {
                    Some(None)
                } else {
                    None
                }
            };
            match outcome {
                Some(Some(item)) => {
                    self.mailbox.tx_condvar.notify_one();
                    return Some(item);
                }
                Some(None) => return None,
                None => notified.await,
            }
        }
    }
}

fn zero_item_bytes<T>(_: &T) -> usize {
    0
}

/// Create one bounded request-output mailbox.
pub fn stream_channel<T>(capacity: usize) -> (StreamTx<T>, StreamRx<T>) {
    let mailbox = Arc::new(StreamMailbox::new(
        capacity,
        capacity / 2,
        usize::MAX,
        usize::MAX,
        zero_item_bytes::<T>,
    ));
    (
        StreamTx {
            mailbox: Arc::clone(&mailbox),
            progress: None,
            stop: None,
        },
        StreamRx { mailbox },
    )
}

/// [`stream_channel`] whose producer carries the request's progress.
pub fn stream_channel_with_progress<T>(
    capacity: usize,
    progress: Arc<crate::engine::progress::TurnProgress>,
) -> (StreamTx<T>, StreamRx<T>) {
    let (mut tx, rx) = stream_channel(capacity);
    tx.progress = Some(progress);
    (tx, rx)
}

/// Create a bounded streaming mailbox with explicit item and byte watermarks
/// (with hysteresis) and a progress handle.
pub(crate) fn stream_channel_with_limits<T: StreamItemBytes>(
    soft_capacity: usize,
    low_water: usize,
    soft_byte_capacity: usize,
    low_byte_water: usize,
    progress: Arc<crate::engine::progress::TurnProgress>,
) -> (StreamTx<T>, StreamRx<T>) {
    let mailbox = Arc::new(StreamMailbox::new(
        soft_capacity,
        low_water,
        soft_byte_capacity,
        low_byte_water,
        <T as StreamItemBytes>::stream_item_bytes,
    ));
    (
        StreamTx {
            mailbox: Arc::clone(&mailbox),
            progress: Some(progress),
            stop: None,
        },
        StreamRx { mailbox },
    )
}

/// Shared lock-free health state for one [`ModelThread`].
///
/// Reading `healthy` is a single `AtomicBool::load(Ordering::Acquire)` with no
/// locks, no channel hops, and no MLX allocator interaction — safe for
/// `/readyz` and `/health` probes even while the model thread is wedged or dead.
struct ThreadHealth {
    healthy: AtomicBool,
    panicked: AtomicBool,
    in_handler: AtomicBool,
    shutdown_requested: AtomicBool,
    settled_waiters: std::sync::atomic::AtomicUsize,
    failure_reason: Mutex<Option<String>>,
    handler_settled_mu: Mutex<()>,
    handler_settled_cv: std::sync::Condvar,
}

impl ThreadHealth {
    fn new() -> Self {
        Self {
            healthy: AtomicBool::new(true),
            panicked: AtomicBool::new(false),
            in_handler: AtomicBool::new(false),
            shutdown_requested: AtomicBool::new(false),
            settled_waiters: std::sync::atomic::AtomicUsize::new(0),
            failure_reason: Mutex::new(None),
            handler_settled_mu: Mutex::new(()),
            handler_settled_cv: std::sync::Condvar::new(),
        }
    }

    fn enter_handler(&self) {
        self.in_handler.store(true, Ordering::SeqCst);
    }

    fn leave_handler(&self) {
        self.in_handler.store(false, Ordering::SeqCst);
        if self.settled_waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .handler_settled_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.handler_settled_cv.notify_all();
        }
    }

    fn mark_panicked(&self, reason: String) {
        {
            let mut slot = self
                .failure_reason
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(reason);
            }
        }
        self.panicked.store(true, Ordering::Release);
        self.healthy.store(false, Ordering::Release);
        self.in_handler.store(false, Ordering::SeqCst);
        let _guard = self
            .handler_settled_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.handler_settled_cv.notify_all();
    }

    fn mark_exited(&self, reason: Option<String>) {
        if let Some(reason) = reason {
            let mut slot = self
                .failure_reason
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(reason);
            }
        }
        self.healthy.store(false, Ordering::Release);
        self.in_handler.store(false, Ordering::SeqCst);
        let _guard = self
            .handler_settled_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.handler_settled_cv.notify_all();
    }

    fn reason(&self) -> Option<String> {
        self.failure_reason
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn wait_handler_settled(&self) {
        if !self.in_handler.load(Ordering::SeqCst) {
            return;
        }
        struct WaiterGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.settled_waiters.fetch_add(1, Ordering::SeqCst);
        let _waiter = WaiterGuard(&self.settled_waiters);
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(200);
        let mut guard = self
            .handler_settled_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while self.in_handler.load(Ordering::SeqCst) {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            let (next_guard, timeout) = self
                .handler_settled_cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if timeout.timed_out() {
                break;
            }
        }
    }
}

fn panic_payload_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

/// A dedicated OS thread that owns model state and processes commands.
///
/// Generic over the command payload. Chat models use the shared
/// `engine::model_command::ModelCommand` envelope with typed family extensions;
/// non-chat services may use their own command enums.
pub struct ModelThread<Cmd: Send + 'static> {
    /// `send` and `take_for_join` both run through `&self` (napi futures
    /// keep sending while `dispose` takes the thread).
    parts: Mutex<ThreadParts<Cmd>>,
    health: Arc<ThreadHealth>,
    prerenderer: Arc<OnceLock<crate::engine::prerender::PromptPrerenderer>>,
}

struct ThreadParts<Cmd> {
    cmd_tx: Option<tokio::sync::mpsc::UnboundedSender<Cmd>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

/// Result of one scheduler-owned model-thread loop iteration.
pub enum LoopControl {
    Continue,
    Break,
}

fn clear_streams_before_thread_exit() {
    // CUDA calls fail from Windows thread-local destructors. MLX requires an
    // explicit clear_streams() on the worker before its thread exit begins.
    #[cfg(windows)]
    unsafe {
        mlx_sys::mlx_clear_streams();
    }
}

fn clear_streams_safely() {
    let _ = catch_unwind(AssertUnwindSafe(clear_streams_before_thread_exit));
}

thread_local! {
    static PRERENDERER_INSTALL_SLOT: std::cell::RefCell<
        Option<Arc<OnceLock<crate::engine::prerender::PromptPrerenderer>>>,
    > = const { std::cell::RefCell::new(None) };
}

struct PrerenderSlotGuard {
    prev: Option<Arc<OnceLock<crate::engine::prerender::PromptPrerenderer>>>,
}

impl PrerenderSlotGuard {
    fn enter(slot: Arc<OnceLock<crate::engine::prerender::PromptPrerenderer>>) -> Self {
        let prev = PRERENDERER_INSTALL_SLOT.with(|cell| cell.borrow_mut().replace(slot));
        Self { prev }
    }
}

impl Drop for PrerenderSlotGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        PRERENDERER_INSTALL_SLOT.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Register the off-GPU-thread prompt prerenderer on the currently initializing
/// `ModelThread`. Called once during `init_fn` (from `HybridSchedulerState::build`
/// or a direct `spawn_with_scheduler` loader such as `deepseek_v41`).
pub(crate) fn register_current_thread_prerenderer(
    prerenderer: Option<crate::engine::prerender::PromptPrerenderer>,
) {
    register_current_thread_prerenderer_with(|| prerenderer);
}

/// Lazily build and register the off-GPU-thread prompt prerenderer only when
/// the current thread is inside a `ModelThread::spawn_with_*` `init_fn`.
///
/// Outside `ModelThread` (e.g. direct unit tests driving `HybridSchedulerState`
/// with mock backends whose `tokenizer()` is unimplemented), `make` is skipped.
pub(crate) fn register_current_thread_prerenderer_with(
    make: impl FnOnce() -> Option<crate::engine::prerender::PromptPrerenderer>,
) {
    let slot = PRERENDERER_INSTALL_SLOT.with(|cell| cell.borrow().clone());
    let Some(slot) = slot else {
        return;
    };
    if let Some(prerenderer) = make() {
        let _ = slot.set(prerenderer);
    }
}

impl<Cmd: Send + 'static> ModelThread<Cmd> {
    fn from_parts(
        cmd_tx: tokio::sync::mpsc::UnboundedSender<Cmd>,
        handle: Option<std::thread::JoinHandle<()>>,
        health: Arc<ThreadHealth>,
        prerenderer: Arc<OnceLock<crate::engine::prerender::PromptPrerenderer>>,
    ) -> Self {
        Self {
            parts: Mutex::new(ThreadParts {
                cmd_tx: Some(cmd_tx),
                handle,
            }),
            health,
            prerenderer,
        }
    }

    fn parts(&self) -> std::sync::MutexGuard<'_, ThreadParts<Cmd>> {
        self.parts.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lock-free health check for `/readyz` and `/health` probes.
    /// Returns `false` immediately after a caught panic, unexpected loop break,
    /// init failure, or shutdown.
    pub fn is_healthy(&self) -> bool {
        self.health.healthy.load(Ordering::Acquire)
    }

    /// True if the model thread caught a panic.
    pub fn is_panicked(&self) -> bool {
        self.health.panicked.load(Ordering::Acquire)
    }

    /// Diagnostic reason recorded when the thread panicked or exited
    /// unexpectedly, if any.
    pub fn panic_reason(&self) -> Option<String> {
        self.health.reason()
    }

    /// Fast-fail guard before doing off-thread work for a dead model thread.
    pub(crate) fn ensure_healthy(&self) -> napi::Result<()> {
        if self.is_healthy() {
            return Ok(());
        }
        if let Some(reason) = self.panic_reason() {
            return Err(napi::Error::from_reason(reason));
        }
        if self.parts().cmd_tx.is_none() {
            return Err(napi::Error::from_reason("Model thread is not running"));
        }
        Err(napi::Error::from_reason("Model thread has exited"))
    }

    /// Retrieve the immutable off-GPU-thread prompt prerenderer registered
    /// during `init_fn`, if any.
    pub(crate) fn prerenderer(&self) -> Option<&crate::engine::prerender::PromptPrerenderer> {
        self.prerenderer.get()
    }

    /// Spawn a model thread whose loop owns the command receiver.
    ///
    /// Unlike [`Self::spawn_with_init`], this variant does not consume one
    /// command and hand it to a whole-turn handler. The loop body may
    /// `blocking_recv` while idle and `try_recv` between active scheduler
    /// steps, which is the required shape for continuous batching without a
    /// polling thread or a busy wait.
    pub(crate) fn spawn_with_scheduler<State, Init, InitResult, LoopBody>(
        init_fn: Init,
        mut loop_body: LoopBody,
    ) -> (
        Self,
        tokio::sync::oneshot::Receiver<napi::Result<InitResult>>,
    )
    where
        Init: FnOnce() -> napi::Result<(State, InitResult)> + Send + 'static,
        InitResult: Send + 'static,
        LoopBody: FnMut(&mut State, &mut tokio::sync::mpsc::UnboundedReceiver<Cmd>) -> LoopControl
            + Send
            + 'static,
    {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel::<Cmd>();
        let (init_tx, init_rx) = tokio::sync::oneshot::channel();
        let init_tx = Arc::new(Mutex::new(Some(init_tx)));
        let thread_init_tx = Arc::clone(&init_tx);
        let health = Arc::new(ThreadHealth::new());
        let thread_health = Arc::clone(&health);
        let prerenderer = Arc::new(OnceLock::new());
        let thread_prerenderer = Arc::clone(&prerenderer);
        let handle = match std::thread::Builder::new()
            .name("mlx-model".into())
            .spawn(move || {
                let init = catch_unwind(AssertUnwindSafe(|| {
                    let _loading = crate::engine::pipeline_counter::loading_scope();
                    let _prerender_slot = PrerenderSlotGuard::enter(thread_prerenderer);
                    init_fn()
                }));
                let mut state = match init {
                    Ok(Ok((state, init_result))) => {
                        send_init_result(&thread_init_tx, Ok(init_result));
                        state
                    }
                    Ok(Err(error)) => {
                        thread_health.mark_exited(Some(error.reason.clone()));
                        send_init_result(&thread_init_tx, Err(error));
                        drop(cmd_rx);
                        clear_streams_safely();
                        return;
                    }
                    Err(payload) => {
                        let reason = format!(
                            "Model thread panicked during init: {}",
                            panic_payload_message(payload)
                        );
                        tracing::error!("{reason}");
                        thread_health.mark_panicked(reason.clone());
                        send_init_result(&thread_init_tx, Err(napi::Error::from_reason(reason)));
                        drop(cmd_rx);
                        clear_streams_safely();
                        return;
                    }
                };

                let mut panicked = false;
                loop {
                    thread_health.enter_handler();
                    match catch_unwind(AssertUnwindSafe(|| loop_body(&mut state, &mut cmd_rx))) {
                        Ok(LoopControl::Continue) => {
                            thread_health.leave_handler();
                        }
                        Ok(LoopControl::Break) => {
                            thread_health.leave_handler();
                            break;
                        }
                        Err(payload) => {
                            let reason = format!(
                                "Model thread panicked: {}",
                                panic_payload_message(payload)
                            );
                            tracing::error!("{reason}");
                            thread_health.mark_panicked(reason);
                            panicked = true;
                            break;
                        }
                    }
                }
                // Close the command channel BEFORE dropping GPU/model state so
                // queued and subsequent callers wake up immediately instead of
                // blocking behind multi-gigabyte teardown.
                drop(cmd_rx);
                if let Err(payload) = catch_unwind(AssertUnwindSafe(move || drop(state))) {
                    let reason = format!(
                        "Model thread panicked during shutdown: {}",
                        panic_payload_message(payload)
                    );
                    tracing::error!("{reason}");
                    thread_health.mark_panicked(reason);
                    panicked = true;
                }
                if !panicked {
                    let reason = (!thread_health.shutdown_requested.load(Ordering::Acquire))
                        .then(|| "Model thread exited unexpectedly".to_string());
                    thread_health.mark_exited(reason);
                }
                clear_streams_safely();
            }) {
            Ok(handle) => Some(handle),
            Err(error) => {
                let reason = format!("failed to spawn mlx-model thread: {error}");
                health.mark_exited(Some(reason.clone()));
                send_init_result(&init_tx, Err(napi::Error::from_reason(reason)));
                None
            }
        };

        (
            Self::from_parts(cmd_tx, handle, health, prerenderer),
            init_rx,
        )
    }

    /// Spawn a dedicated model thread with an initialization phase.
    ///
    /// 1. The thread runs `init_fn` which returns `(State, InitResult)`.
    /// 2. `InitResult` is sent back to the caller via the returned oneshot receiver.
    /// 3. The thread then enters a command loop calling `handler` for each `Cmd`.
    ///
    /// If `init_fn` fails the error is sent via the oneshot and the thread exits.
    pub fn spawn_with_init<State, Init, InitResult, Handler>(
        init_fn: Init,
        mut handler: Handler,
    ) -> (
        Self,
        tokio::sync::oneshot::Receiver<napi::Result<InitResult>>,
    )
    where
        State: Send + 'static,
        Init: FnOnce() -> napi::Result<(State, InitResult)> + Send + 'static,
        InitResult: Send + 'static,
        Handler: FnMut(&mut State, Cmd) + Send + 'static,
    {
        let (cmd_tx, mut cmd_rx) = tokio::sync::mpsc::unbounded_channel::<Cmd>();
        let (init_tx, init_rx) = tokio::sync::oneshot::channel();
        let init_tx = Arc::new(Mutex::new(Some(init_tx)));
        let thread_init_tx = Arc::clone(&init_tx);
        let health = Arc::new(ThreadHealth::new());
        let thread_health = Arc::clone(&health);
        let prerenderer = Arc::new(OnceLock::new());
        let thread_prerenderer = Arc::clone(&prerenderer);

        let handle = match std::thread::Builder::new()
            .name("mlx-model".into())
            .spawn(move || {
                let init = catch_unwind(AssertUnwindSafe(|| {
                    let _loading = crate::engine::pipeline_counter::loading_scope();
                    let _prerender_slot = PrerenderSlotGuard::enter(thread_prerenderer);
                    init_fn()
                }));
                let mut state = match init {
                    Ok(Ok((state, init_result))) => {
                        send_init_result(&thread_init_tx, Ok(init_result));
                        state
                    }
                    Ok(Err(e)) => {
                        thread_health.mark_exited(Some(e.reason.clone()));
                        send_init_result(&thread_init_tx, Err(e));
                        drop(cmd_rx);
                        clear_streams_safely();
                        return;
                    }
                    Err(payload) => {
                        let reason = format!(
                            "Model thread panicked during init: {}",
                            panic_payload_message(payload)
                        );
                        tracing::error!("{reason}");
                        thread_health.mark_panicked(reason.clone());
                        send_init_result(&thread_init_tx, Err(napi::Error::from_reason(reason)));
                        drop(cmd_rx);
                        clear_streams_safely();
                        return;
                    }
                };

                let mut panicked = false;
                while let Some(cmd) = cmd_rx.blocking_recv() {
                    thread_health.enter_handler();
                    if let Err(payload) =
                        catch_unwind(AssertUnwindSafe(|| handler(&mut state, cmd)))
                    {
                        let reason =
                            format!("Model thread panicked: {}", panic_payload_message(payload));
                        tracing::error!("{reason}");
                        thread_health.mark_panicked(reason);
                        panicked = true;
                        break;
                    }
                    thread_health.leave_handler();
                }
                drop(cmd_rx);
                if let Err(payload) = catch_unwind(AssertUnwindSafe(move || drop(state))) {
                    let reason = format!(
                        "Model thread panicked during shutdown: {}",
                        panic_payload_message(payload)
                    );
                    tracing::error!("{reason}");
                    thread_health.mark_panicked(reason);
                    panicked = true;
                }
                if !panicked {
                    let reason = (!thread_health.shutdown_requested.load(Ordering::Acquire))
                        .then(|| "Model thread exited unexpectedly".to_string());
                    thread_health.mark_exited(reason);
                }
                clear_streams_safely();
            }) {
            Ok(handle) => Some(handle),
            Err(error) => {
                let reason = format!("failed to spawn mlx-model thread: {error}");
                health.mark_exited(Some(reason.clone()));
                send_init_result(&init_tx, Err(napi::Error::from_reason(reason)));
                None
            }
        };

        (
            Self::from_parts(cmd_tx, handle, health, prerenderer),
            init_rx,
        )
    }

    /// A clone of the command sender. Training engines use this to send
    /// training commands directly.
    pub fn cmd_sender(&self) -> Option<tokio::sync::mpsc::UnboundedSender<Cmd>> {
        self.parts().cmd_tx.clone()
    }

    /// Send a command to the model thread.
    ///
    /// Returns an error if the channel is closed (thread has exited or panicked).
    pub fn send(&self, cmd: impl Into<Cmd>) -> napi::Result<()> {
        let send_result = {
            let parts = self.parts();
            let Some(cmd_tx) = parts.cmd_tx.as_ref() else {
                return Err(napi::Error::from_reason("Model thread is not running"));
            };
            cmd_tx.send(cmd.into())
        };
        send_result.map_err(|_| {
            napi::Error::from_reason(
                self.panic_reason()
                    .unwrap_or_else(|| "Model thread has exited".to_string()),
            )
        })
    }

    /// Closes the command channel and hands back the thread to join; the
    /// thread drops its state once its current command ends. Later sends
    /// fail. Requires exclusive command-sender ownership: a live clone would
    /// keep the thread waiting for commands.
    pub(crate) fn take_for_join(&self) -> Result<Option<std::thread::JoinHandle<()>>, String> {
        let mut parts = self.parts();
        if let Some(cmd_tx) = parts.cmd_tx.as_ref() {
            let sender_count = cmd_tx.strong_count();
            if sender_count != 1 {
                return Err(format!(
                    "cannot join model thread while {sender_count} command senders are alive"
                ));
            }
        }
        self.health
            .shutdown_requested
            .store(true, Ordering::Release);
        parts.cmd_tx.take();
        Ok(parts.handle.take())
    }

    /// [`Self::take_for_join`], then wait for the thread to drop its state.
    /// Normal NAPI teardown detaches in [`Drop`] so JavaScript GC never
    /// blocks on multi-gigabyte Metal cleanup.
    pub fn shutdown_and_join(&self) -> Result<(), String> {
        match self.take_for_join()? {
            Some(handle) => {
                handle
                    .join()
                    .map_err(|_| "model thread panicked during shutdown".to_string())?;
                if self.is_panicked() {
                    return Err(self
                        .panic_reason()
                        .unwrap_or_else(|| "model thread panicked during shutdown".to_string()));
                }
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// [`Self::shutdown_and_join`] off the JS thread; a second call resolves
    /// at once.
    pub(crate) async fn dispose(&self) -> napi::Result<()> {
        let handle = self.take_for_join().map_err(napi::Error::from_reason)?;
        if let Some(handle) = handle {
            tokio::task::spawn_blocking(move || handle.join())
                .await
                .map_err(|error| napi::Error::from_reason(error.to_string()))?
                .map_err(|_| napi::Error::from_reason("model thread panicked during shutdown"))?;
            if self.is_panicked() {
                return Err(napi::Error::from_reason(
                    self.panic_reason()
                        .unwrap_or_else(|| "model thread panicked during shutdown".to_string()),
                ));
            }
        }
        Ok(())
    }
}

impl<Cmd: Send + 'static> Drop for ModelThread<Cmd> {
    fn drop(&mut self) {
        // Close the command channel so the thread's recv loop exits.
        // We intentionally do NOT join the thread here — dropping the
        // JoinHandle detaches it.  The thread will finish processing any
        // in-flight command, drop its state (freeing Metal resources),
        // and exit on its own.  Joining can block for seconds while MLX
        // tears down GPU allocations, which causes vitest fork workers
        // to time out and get killed.
        self.health
            .shutdown_requested
            .store(true, Ordering::Release);
        self.parts().cmd_tx.take();
    }
}

/// Send a command and await the response asynchronously.
///
/// Use this from `#[napi]` async methods. Creates a oneshot channel,
/// builds the command via `make_cmd`, sends it, and awaits the reply.
pub async fn send_and_await<Cmd, T, F, C>(thread: &ModelThread<Cmd>, make_cmd: F) -> napi::Result<T>
where
    Cmd: Send + 'static,
    T: Send + 'static,
    F: FnOnce(ResponseTx<T>) -> C,
    C: Into<Cmd>,
{
    let (tx, rx) = tokio::sync::oneshot::channel();
    thread.send(make_cmd(tx))?;
    match rx.await {
        Ok(res) => res,
        Err(_) => {
            thread.health.wait_handler_settled();
            Err(napi::Error::from_reason(
                thread
                    .panic_reason()
                    .unwrap_or_else(|| "Model thread exited unexpectedly".to_string()),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{LoopControl, ModelThread, ResponseTx, send_and_await, stream_channel};
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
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
        use crate::engine::progress::TurnProgress;
        use crate::model_thread::{StreamItemBytes, stream_channel_with_limits};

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
        let (init_panic_thread, init_rx) = ModelThread::<()>::spawn_with_init::<(), _, (), _>(
            || panic!("boom in init"),
            |_, _| {},
        );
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
}
