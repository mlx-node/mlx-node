//! Dedicated worker thread and N-API bindings for `fishaudio/realtime1-mini-atd`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use napi::bindgen_prelude::*;
use napi_derive::napi;

use crate::cache_limit::CacheLimitGuard;
use crate::model_thread::{ModelThread, ResponseTx, send_and_await};

use super::model::{FishAtdChunkOutput, FishAtdInner, FishAtdSessionConfig, FishAtdSessionState};

/// Optional per-session overrides passed to [`FishAtdModel::create_session`].
#[napi(object)]
#[derive(Debug, Clone, Default)]
pub struct FishAtdSessionOptions {
    pub preroll_chunks: Option<u32>,
    pub auto_reset: Option<bool>,
    pub initial_state: Option<String>,
    pub soft_reset_chunks: Option<u32>,
    pub hard_reset_chunks: Option<u32>,
    pub reset_quiet_chunks: Option<u32>,
}

/// Output of one 320 ms streaming ATD chunk returned by [`FishAtdSession::step`].
#[napi(object)]
#[derive(Debug, Clone)]
pub struct FishAtdChunkResult {
    pub chunk: u32,
    pub engine_chunk: u32,
    pub ctx_chunk: u32,
    pub t_end_s: f64,
    pub state: String,
    pub raw_token: String,
    pub aggregated_token: String,
    pub decoded_token: String,
    pub aggregator_rule: Option<String>,
    pub state_machine_rule: Option<String>,
    pub reset_reason: Option<String>,
    pub reset_prefix: Option<String>,
    pub logits: Vec<f64>,
    pub probs: Vec<f64>,
    pub turn_names: Vec<String>,
    pub step_ms: f64,
}

impl FishAtdChunkResult {
    fn from_output(out: FishAtdChunkOutput) -> Result<Self> {
        let chunk = u32::try_from(out.chunk)
            .map_err(|_| Error::from_reason("FishAtdChunkResult: chunk index overflows u32"))?;
        let engine_chunk = u32::try_from(out.engine_chunk).map_err(|_| {
            Error::from_reason("FishAtdChunkResult: engine_chunk index overflows u32")
        })?;
        let ctx_chunk = u32::try_from(out.ctx_chunk)
            .map_err(|_| Error::from_reason("FishAtdChunkResult: ctx_chunk index overflows u32"))?;
        let (reset_reason, reset_prefix) = match out.reset_due {
            Some(due) => (Some(due.reason), Some(due.prefix)),
            None => (None, None),
        };
        Ok(Self {
            chunk,
            engine_chunk,
            ctx_chunk,
            t_end_s: out.t_end_s,
            state: out.state,
            raw_token: out.raw_token,
            aggregated_token: out.aggregated_token,
            decoded_token: out.decoded_token,
            aggregator_rule: out.aggregator_rule,
            state_machine_rule: out.state_machine_rule,
            reset_reason,
            reset_prefix,
            logits: out.logits.into_iter().map(f64::from).collect(),
            probs: out.probs,
            turn_names: out.turn_names,
            step_ms: out.step_ms,
        })
    }
}

struct WorkerState {
    model: Option<FishAtdInner>,
    cache_limit_guard: Option<CacheLimitGuard>,
    sessions: HashMap<u64, FishAtdSessionState>,
}

enum Command {
    CreateSession {
        id: u64,
        options: FishAtdSessionOptions,
        samples_needed: Arc<AtomicU32>,
        reply: ResponseTx<()>,
    },
    Step {
        id: u64,
        pcm: Vec<f32>,
        playing: bool,
        samples_needed: Arc<AtomicU32>,
        reply: ResponseTx<FishAtdChunkResult>,
    },
    Reset {
        id: u64,
        samples_needed: Arc<AtomicU32>,
        reply: ResponseTx<()>,
    },
    ResetContext {
        id: u64,
        prefix: String,
        samples_needed: Arc<AtomicU32>,
        reply: ResponseTx<()>,
    },
    DisposeSession {
        id: u64,
        reply: ResponseTx<()>,
    },
    DropSession {
        id: u64,
    },
    DisposeModel {
        reply: ResponseTx<()>,
    },
}

fn store_samples_needed(slot: &AtomicU32, needed: usize) {
    let clamped = u32::try_from(needed).unwrap_or(u32::MAX);
    slot.store(clamped, Ordering::Release);
}

fn handle_command(state: &mut WorkerState, cmd: Command) {
    match cmd {
        Command::CreateSession {
            id,
            options,
            samples_needed,
            reply,
        } => {
            let result = match state.model.as_ref() {
                None => Err(Error::from_reason("FishAtdModel disposed")),
                Some(model) => FishAtdSessionConfig::from_overrides(
                    &model.config,
                    options.preroll_chunks.map(|v| v as usize),
                    options.auto_reset,
                    options.initial_state,
                    options.soft_reset_chunks.map(|v| v as usize),
                    options.hard_reset_chunks.map(|v| v as usize),
                    options.reset_quiet_chunks.map(|v| v as usize),
                )
                .and_then(|cfg| FishAtdSessionState::new_with_config(&model.config, cfg))
                .map(|session| {
                    store_samples_needed(&samples_needed, session.samples_needed());
                    state.sessions.insert(id, session);
                }),
            };
            let _ = reply.send(result);
        }
        Command::Step {
            id,
            pcm,
            playing,
            samples_needed,
            reply,
        } => {
            let result = match state.model.as_mut() {
                None => Err(Error::from_reason("FishAtdModel disposed")),
                Some(model) => match state.sessions.get_mut(&id) {
                    None => Err(Error::from_reason("FishAtdSession disposed")),
                    Some(session) => {
                        let out = session.step(model, &pcm, playing);
                        store_samples_needed(&samples_needed, session.samples_needed());
                        out.and_then(FishAtdChunkResult::from_output)
                    }
                },
            };
            let _ = reply.send(result);
        }
        Command::Reset {
            id,
            samples_needed,
            reply,
        } => {
            let result = match state.model.as_ref() {
                None => Err(Error::from_reason("FishAtdModel disposed")),
                Some(model) => match state.sessions.get_mut(&id) {
                    None => Err(Error::from_reason("FishAtdSession disposed")),
                    Some(session) => {
                        let res = session.reset(&model.config);
                        store_samples_needed(&samples_needed, session.samples_needed());
                        res
                    }
                },
            };
            let _ = reply.send(result);
        }
        Command::ResetContext {
            id,
            prefix,
            samples_needed,
            reply,
        } => {
            let result = match state.model.as_ref() {
                None => Err(Error::from_reason("FishAtdModel disposed")),
                Some(model) => match state.sessions.get_mut(&id) {
                    None => Err(Error::from_reason("FishAtdSession disposed")),
                    Some(session) => {
                        let res = session.reset_context(&model.config, &prefix);
                        store_samples_needed(&samples_needed, session.samples_needed());
                        res
                    }
                },
            };
            let _ = reply.send(result);
        }
        Command::DisposeSession { id, reply } => {
            state.sessions.remove(&id);
            let _ = reply.send(Ok(()));
        }
        Command::DropSession { id } => {
            state.sessions.remove(&id);
        }
        Command::DisposeModel { reply } => {
            state.sessions.clear();
            state.model.take();
            state.cache_limit_guard.take();
            let _ = reply.send(Ok(()));
        }
    }
}

/// Loaded `fishaudio/realtime1-mini-atd` streaming turn-detection model.
///
/// Owns a dedicated MLX worker thread and can host multiple independent
/// [`FishAtdSession`] instances sharing the loaded weights.
#[napi]
pub struct FishAtdModel {
    thread: Arc<ModelThread<Command>>,
    metadata: String,
    disposed: Arc<AtomicBool>,
    next_session_id: AtomicU64,
}

#[napi]
impl FishAtdModel {
    /// Load a `fish_atd` checkpoint directory asynchronously on a dedicated MLX worker thread.
    #[napi]
    pub fn load<'env>(env: &'env Env, path: String) -> Result<PromiseRaw<'env, FishAtdModel>> {
        env.spawn_future(async move {
            let (thread, rx) = ModelThread::spawn_with_init(
                move || {
                    // Disable TF32 on Apple NAX GPUs for exact IEEE F32 mel/encoder precision.
                    crate::array::set_thread_tf32(Some(false));
                    let (model, weight_bytes) = FishAtdInner::load(Path::new(&path))?;
                    let metadata = model.metadata_json();
                    let guard = crate::cache_limit::coordinator().register(weight_bytes);
                    Ok((
                        WorkerState {
                            model: Some(model),
                            cache_limit_guard: Some(guard),
                            sessions: HashMap::new(),
                        },
                        metadata,
                    ))
                },
                handle_command,
            );
            let metadata = rx.await.map_err(|_| {
                Error::from_reason("FishAtdModel worker exited during initialization")
            })??;
            Ok(Self {
                thread: Arc::new(thread),
                metadata,
                disposed: Arc::new(AtomicBool::new(false)),
                next_session_id: AtomicU64::new(0),
            })
        })
    }

    /// JSON metadata string describing chunk geometry, reset defaults, and turn tokens.
    #[napi(getter)]
    pub fn metadata(&self) -> String {
        self.metadata.clone()
    }

    /// Create a new independent streaming session bound to this model.
    #[napi]
    pub fn create_session<'env>(
        &self,
        env: &'env Env,
        options: Option<FishAtdSessionOptions>,
    ) -> Result<PromiseRaw<'env, FishAtdSession>> {
        if self.disposed.load(Ordering::Acquire) {
            return Err(Error::from_reason("FishAtdModel disposed"));
        }
        let id = self.next_session_id.fetch_add(1, Ordering::Relaxed) + 1;
        let thread = Arc::clone(&self.thread);
        let model_disposed = Arc::clone(&self.disposed);
        let samples_needed = Arc::new(AtomicU32::new(0));
        let worker_samples_needed = Arc::clone(&samples_needed);
        let opts = options.unwrap_or_default();

        env.spawn_future(async move {
            send_and_await(&thread, |reply| Command::CreateSession {
                id,
                options: opts,
                samples_needed: worker_samples_needed,
                reply,
            })
            .await?;
            Ok(FishAtdSession {
                id,
                thread,
                model_disposed,
                disposed: AtomicBool::new(false),
                samples_needed,
            })
        })
    }

    /// Returns `true` if the dedicated MLX worker thread is alive and has not panicked.
    #[napi]
    pub fn is_model_thread_healthy(&self) -> bool {
        self.thread.is_healthy()
    }

    /// Returns the panic message if the dedicated MLX worker thread panicked.
    #[napi]
    pub fn model_thread_panic_reason(&self) -> Option<String> {
        self.thread.panic_reason()
    }

    /// Release all sessions, model weights, and cache-limit registration on the worker thread.
    #[napi]
    pub fn dispose<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        self.disposed.store(true, Ordering::Release);
        let thread = Arc::clone(&self.thread);
        env.spawn_future(async move {
            if !thread.is_healthy() {
                return Ok(());
            }
            send_and_await(&thread, |reply| Command::DisposeModel { reply }).await
        })
    }
}

/// Independent streaming turn-detection session backed by a [`FishAtdModel`].
#[napi]
pub struct FishAtdSession {
    id: u64,
    thread: Arc<ModelThread<Command>>,
    model_disposed: Arc<AtomicBool>,
    disposed: AtomicBool,
    samples_needed: Arc<AtomicU32>,
}

#[napi]
impl FishAtdSession {
    /// Number of 16 kHz mono float32 PCM samples expected by the next `step()` call.
    #[napi(getter)]
    pub fn samples_needed(&self) -> u32 {
        self.samples_needed.load(Ordering::Acquire)
    }

    /// Advance this session by one 320 ms chunk.
    #[napi]
    pub fn step<'env>(
        &self,
        env: &'env Env,
        pcm: Float32Array,
        playing: Option<bool>,
    ) -> Result<PromiseRaw<'env, FishAtdChunkResult>> {
        if self.disposed.load(Ordering::Acquire) {
            return Err(Error::from_reason("FishAtdSession disposed"));
        }
        if self.model_disposed.load(Ordering::Acquire) {
            return Err(Error::from_reason("FishAtdModel disposed"));
        }
        let id = self.id;
        let pcm_vec = pcm.to_vec();
        let playing = playing.unwrap_or(false);
        let thread = Arc::clone(&self.thread);
        let samples_needed = Arc::clone(&self.samples_needed);

        env.spawn_future(async move {
            send_and_await(&thread, |reply| Command::Step {
                id,
                pcm: pcm_vec,
                playing,
                samples_needed,
                reply,
            })
            .await
        })
    }

    /// Reset this session back to chunk 0 (clears audio buffer, caches, and decode chain).
    #[napi]
    pub fn reset<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        if self.disposed.load(Ordering::Acquire) {
            return Err(Error::from_reason("FishAtdSession disposed"));
        }
        if self.model_disposed.load(Ordering::Acquire) {
            return Err(Error::from_reason("FishAtdModel disposed"));
        }
        let id = self.id;
        let thread = Arc::clone(&self.thread);
        let samples_needed = Arc::clone(&self.samples_needed);

        env.spawn_future(async move {
            send_and_await(&thread, |reply| Command::Reset {
                id,
                samples_needed,
                reply,
            })
            .await
        })
    }

    /// Reset KV/GDN caches while preserving the continuous 16 kHz audio clock.
    #[napi]
    pub fn reset_context<'env>(
        &self,
        env: &'env Env,
        prefix: String,
    ) -> Result<PromiseRaw<'env, ()>> {
        if self.disposed.load(Ordering::Acquire) {
            return Err(Error::from_reason("FishAtdSession disposed"));
        }
        if self.model_disposed.load(Ordering::Acquire) {
            return Err(Error::from_reason("FishAtdModel disposed"));
        }
        let id = self.id;
        let thread = Arc::clone(&self.thread);
        let samples_needed = Arc::clone(&self.samples_needed);

        env.spawn_future(async move {
            send_and_await(&thread, |reply| Command::ResetContext {
                id,
                prefix,
                samples_needed,
                reply,
            })
            .await
        })
    }

    /// Release this session's KV/GDN caches and streaming mel buffer on the worker thread.
    #[napi]
    pub fn dispose<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        self.samples_needed.store(0, Ordering::Release);
        if self.disposed.swap(true, Ordering::AcqRel) {
            return env.spawn_future(async { Ok(()) });
        }
        let id = self.id;
        let thread = Arc::clone(&self.thread);
        env.spawn_future(async move {
            if !thread.is_healthy() {
                return Ok(());
            }
            let _ = send_and_await(&thread, |reply| Command::DisposeSession { id, reply }).await;
            Ok(())
        })
    }
}

impl Drop for FishAtdSession {
    fn drop(&mut self) {
        if !self.disposed.swap(true, Ordering::AcqRel) {
            self.samples_needed.store(0, Ordering::Release);
            let _ = self.thread.send(Command::DropSession { id: self.id });
        }
    }
}
