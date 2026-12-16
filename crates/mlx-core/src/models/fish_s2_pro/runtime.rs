//! Pull-based N-API runtime for `fishaudio/s2-pro`.
//!
//! All MLX work runs exclusively on a dedicated `ModelThread`; only owned PCM
//! buffers (`Vec<f32>` -> `Float32Array`) cross the thread boundary.

use std::{
    collections::HashSet,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use napi::bindgen_prelude::*;
use napi_derive::napi;
use tokio::sync::{Mutex as AsyncMutex, Notify};

use crate::model_thread::{ModelThread, ResponseTx, StreamRx, StreamTx, stream_channel};

use super::model::{FishS2ProModel, FishS2ProOptions};

const CACHE_LIMIT_ENV: &str = "TTS_MLX_CACHE_LIMIT";

fn parse_cache_limit(raw: &str) -> Result<Option<usize>> {
    let invalid = || {
        Error::from_reason(format!(
            "{CACHE_LIMIT_ENV} must be a finite non-negative GiB amount (0 = automatic policy); got {raw:?}"
        ))
    };
    let gib = raw.trim().parse::<f64>().map_err(|_| invalid())?;
    if !gib.is_finite() || gib < 0.0 {
        return Err(invalid());
    }
    if gib == 0.0 {
        return Ok(None);
    }
    let bytes = (gib * (1u64 << 30) as f64).round();
    if bytes < 1.0 || bytes >= usize::MAX as f64 {
        return Err(invalid());
    }
    Ok(Some(bytes as usize))
}

fn cache_limit_from_env() -> Result<Option<usize>> {
    match std::env::var(CACHE_LIMIT_ENV) {
        Ok(raw) => parse_cache_limit(&raw),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(Error::from_reason(format!(
            "{CACHE_LIMIT_ENV} must be valid UTF-8"
        ))),
    }
}

#[napi(object)]
pub struct FishS2ProTtsChunk {
    pub samples: Float32Array,
    pub finished: bool,
    pub finish_reason: Option<String>,
    pub synthesis_ms: Option<f64>,
    pub first_pcm_ms: Option<f64>,
}

struct Packet {
    samples: Vec<f32>,
    reason: Option<String>,
    synthesis_ms: Option<f64>,
    first_pcm_ms: Option<f64>,
}

struct Control {
    cancelled: AtomicBool,
    notify: Notify,
    receiver: AsyncMutex<StreamRx<Packet>>,
    pulling: AtomicBool,
    finished: AtomicBool,
    ended: Notify,
}

impl Control {
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        if let Ok(mut receiver) = self.receiver.try_lock() {
            receiver.close();
        }
        self.notify.notify_waiters();
    }
}

enum ActiveOperation {
    Generate(Arc<Control>),
    Prepare(Arc<AtomicBool>),
}

impl ActiveOperation {
    fn cancel(&self) {
        match self {
            Self::Generate(control) => control.cancel(),
            Self::Prepare(cancelled) => cancelled.store(true, Ordering::Release),
        }
    }
}

struct RunGuard {
    busy: Arc<AtomicBool>,
    control: Option<Arc<Control>>,
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        self.busy.store(false, Ordering::Release);
        if let Some(control) = &self.control {
            control.finished.store(true, Ordering::Release);
            control.ended.notify_waiters();
        }
    }
}

pub type VoiceSnapshot = Arc<Mutex<HashSet<String>>>;

struct VoiceSnapshotOwner(VoiceSnapshot);

impl VoiceSnapshotOwner {
    fn publish(&self, model: Option<&FishS2ProModel>) {
        let ids = model.map(|m| m.voice_ids().collect()).unwrap_or_default();
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = ids;
    }
}

impl Drop for VoiceSnapshotOwner {
    fn drop(&mut self) {
        self.publish(None);
    }
}

enum Command {
    Generate {
        text: String,
        options: Box<FishS2ProOptions>,
        control: Arc<Control>,
        tx: StreamTx<Packet>,
        busy: Arc<AtomicBool>,
    },
    Prepare {
        audio: Vec<f32>,
        sample_rate: u32,
        transcript: String,
        cancelled: Arc<AtomicBool>,
        reply: ResponseTx<String>,
        busy: Arc<AtomicBool>,
    },
    Release {
        id: String,
        reply: ResponseTx<()>,
    },
    Dispose(ResponseTx<()>),
}

#[napi]
pub struct FishS2ProTtsModel {
    thread: ModelThread<Command>,
    metadata: String,
    busy: Arc<AtomicBool>,
    disposed: AtomicBool,
    active: Mutex<Option<ActiveOperation>>,
    voices: VoiceSnapshot,
}

#[napi]
impl FishS2ProTtsModel {
    #[napi]
    pub fn load<'env>(
        env: &'env Env,
        path: String,
        options_json: Option<String>,
    ) -> Result<PromiseRaw<'env, FishS2ProTtsModel>> {
        env.spawn_future(async move {
            let cache_limit = cache_limit_from_env()?;
            if let Some(raw) = options_json.as_deref() {
                let parsed: serde_json::Value = serde_json::from_str(raw).map_err(|e| {
                    Error::from_reason(format!("Invalid Fish S2-Pro load options: {e}"))
                })?;
                if !parsed.is_object() {
                    return Err(Error::from_reason(
                        "Invalid Fish S2-Pro load options: expected JSON object",
                    ));
                }
            }
            let voices = VoiceSnapshot::default();
            let worker_voices = VoiceSnapshotOwner(voices.clone());
            let (thread, rx) = ModelThread::spawn_with_init(
                move || {
                    let (model, bytes) = FishS2ProModel::load(Path::new(&path))?;
                    let metadata = model.metadata();
                    let guard = crate::cache_limit::coordinator()
                        .register_with_cache_limit(bytes, cache_limit);
                    Ok(((Some(model), Some(guard), worker_voices), metadata))
                },
                |state, command| match command {
                    Command::Generate {
                        text,
                        options,
                        control,
                        tx,
                        busy,
                    } => {
                        let _guard = RunGuard {
                            busy,
                            control: Some(control.clone()),
                        };
                        let result = state
                            .0
                            .as_ref()
                            .ok_or_else(|| Error::from_reason("Fish S2-Pro model disposed"))
                            .and_then(|model| {
                                model.generate(&text, *options, &control.cancelled, |samples| {
                                    if control.cancelled.load(Ordering::Acquire) {
                                        return Err(Error::from_reason("TTS cancelled"));
                                    }
                                    tx.send(Ok(Packet {
                                        samples,
                                        reason: None,
                                        synthesis_ms: None,
                                        first_pcm_ms: None,
                                    }))
                                    .map_err(|_| Error::from_reason("TTS consumer closed"))
                                })
                            });
                        if !control.cancelled.load(Ordering::Acquire) {
                            let terminal = result.map(|stats| Packet {
                                samples: Vec::new(),
                                reason: Some(stats.reason.into()),
                                synthesis_ms: Some(stats.synthesis_ms),
                                first_pcm_ms: stats.first_pcm_ms,
                            });
                            let _ = tx.send(terminal);
                        }
                    }
                    Command::Prepare {
                        audio,
                        sample_rate,
                        transcript,
                        cancelled,
                        reply,
                        busy,
                    } => {
                        let _guard = RunGuard {
                            busy,
                            control: None,
                        };
                        let result = state
                            .0
                            .as_mut()
                            .ok_or_else(|| Error::from_reason("Fish S2-Pro model disposed"))
                            .and_then(|m| {
                                m.prepare_voice(audio, sample_rate, transcript, &cancelled)
                            });
                        state.2.publish(state.0.as_ref());
                        drop(_guard);
                        let _ = reply.send(result);
                    }
                    Command::Release { id, reply } => {
                        if let Some(model) = state.0.as_mut() {
                            model.release_voice(&id);
                        }
                        state.2.publish(state.0.as_ref());
                        let _ = reply.send(Ok(()));
                    }
                    Command::Dispose(reply) => {
                        state.0.take();
                        state.1.take();
                        state.2.publish(None);
                        let _ = reply.send(Ok(()));
                    }
                },
            );
            let metadata = rx.await.map_err(|_| {
                Error::from_reason("Fish S2-Pro worker exited during initialization")
            })??;
            Ok(Self {
                thread,
                metadata,
                busy: Arc::new(AtomicBool::new(false)),
                disposed: AtomicBool::new(false),
                active: Mutex::new(None),
                voices,
            })
        })
    }

    #[napi(getter)]
    pub fn metadata(&self) -> String {
        self.metadata.clone()
    }

    #[napi]
    pub fn start(&self, text: String, options_json: String) -> Result<FishS2ProTtsStream> {
        if self.disposed.load(Ordering::Acquire) {
            return Err(Error::from_reason("Fish S2-Pro model disposed"));
        }
        let options: FishS2ProOptions = serde_json::from_str(&options_json)
            .map_err(|e| Error::from_reason(format!("Invalid Fish S2-Pro options: {e}")))?;
        let capacity = options.buffer_chunks.unwrap_or(6);
        if capacity == 0 || capacity > 4096 {
            return Err(Error::from_reason("Invalid Fish S2-Pro buffer capacity"));
        }
        if self.busy.swap(true, Ordering::AcqRel) {
            return Err(Error::from_reason("Fish S2-Pro model busy"));
        }
        let (tx, receiver) = stream_channel(capacity);
        let control = Arc::new(Control {
            cancelled: AtomicBool::new(false),
            notify: Notify::new(),
            receiver: AsyncMutex::new(receiver),
            pulling: AtomicBool::new(false),
            finished: AtomicBool::new(false),
            ended: Notify::new(),
        });
        match self.active.lock() {
            Ok(mut active) => {
                *active = Some(ActiveOperation::Generate(control.clone()));
            }
            Err(_) => {
                self.busy.store(false, Ordering::Release);
                return Err(Error::from_reason("Fish S2-Pro lifecycle lock poisoned"));
            }
        }
        let result = self.thread.send(Command::Generate {
            text,
            options: Box::new(options),
            control: control.clone(),
            tx,
            busy: self.busy.clone(),
        });
        if let Err(error) = result {
            if let Ok(mut active) = self.active.lock() {
                *active = None;
            }
            self.busy.store(false, Ordering::Release);
            return Err(error);
        }
        Ok(FishS2ProTtsStream { control })
    }

    #[napi]
    pub fn prepare_voice<'env>(
        &self,
        env: &'env Env,
        audio: Float32Array,
        sample_rate: u32,
        transcript: String,
    ) -> Result<PromiseRaw<'env, String>> {
        if self.disposed.load(Ordering::Acquire) {
            return Err(Error::from_reason("Fish S2-Pro model disposed"));
        }
        if self.busy.swap(true, Ordering::AcqRel) {
            return Err(Error::from_reason("Fish S2-Pro model busy"));
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        match self.active.lock() {
            Ok(mut active) => *active = Some(ActiveOperation::Prepare(cancelled.clone())),
            Err(_) => {
                self.busy.store(false, Ordering::Release);
                return Err(Error::from_reason("Fish S2-Pro lifecycle lock poisoned"));
            }
        }
        let (reply, rx) = tokio::sync::oneshot::channel();
        if let Err(error) = self.thread.send(Command::Prepare {
            audio: audio.to_vec(),
            sample_rate,
            transcript,
            cancelled,
            reply,
            busy: self.busy.clone(),
        }) {
            if let Ok(mut active) = self.active.lock() {
                *active = None;
            }
            self.busy.store(false, Ordering::Release);
            return Err(error);
        }
        env.spawn_future(async move {
            rx.await.map_err(|_| {
                Error::from_reason("Fish S2-Pro worker exited during voice preparation")
            })?
        })
    }

    #[napi]
    pub fn has_voice<'env>(&self, env: &'env Env, id: String) -> Result<PromiseRaw<'env, bool>> {
        let present = !self.disposed.load(Ordering::Acquire)
            && self
                .voices
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&id);
        env.spawn_future(async move { Ok(present) })
    }

    #[napi]
    pub fn cancel_voice_preparation(&self) {
        if let Ok(active) = self.active.lock()
            && let Some(ActiveOperation::Prepare(cancelled)) = active.as_ref()
        {
            cancelled.store(true, Ordering::Release);
        }
    }

    #[napi]
    pub fn release_voice<'env>(&self, env: &'env Env, id: String) -> Result<PromiseRaw<'env, ()>> {
        if self.disposed.load(Ordering::Acquire) {
            return env.spawn_future(async { Ok(()) });
        }
        let (reply, rx) = tokio::sync::oneshot::channel();
        self.thread.send(Command::Release { id, reply })?;
        env.spawn_future(async move {
            rx.await
                .map_err(|_| Error::from_reason("Fish S2-Pro worker exited during voice release"))?
        })
    }

    #[napi]
    pub fn is_model_thread_healthy(&self) -> bool {
        self.thread.is_healthy()
    }

    #[napi]
    pub fn model_thread_panic_reason(&self) -> Option<String> {
        self.thread.panic_reason()
    }

    #[napi]
    pub fn dispose<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        self.disposed.store(true, Ordering::Release);
        if let Some(control) = self.active.lock().unwrap_or_else(|e| e.into_inner()).take() {
            control.cancel();
        }
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.thread.send(Command::Dispose(tx))?;
        env.spawn_future(async move {
            rx.await
                .map_err(|_| Error::from_reason("Fish S2-Pro worker exited"))?
        })
    }
}

impl Drop for FishS2ProTtsModel {
    fn drop(&mut self) {
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(control) = active.as_ref() {
            control.cancel();
        }
    }
}

#[napi]
pub struct FishS2ProTtsStream {
    control: Arc<Control>,
}

#[napi]
impl FishS2ProTtsStream {
    #[napi]
    pub fn next<'env>(
        &self,
        env: &'env Env,
    ) -> Result<PromiseRaw<'env, Option<FishS2ProTtsChunk>>> {
        if self.control.pulling.swap(true, Ordering::AcqRel) {
            return Err(Error::from_reason(
                "Concurrent Fish S2-Pro next() calls are not supported",
            ));
        }
        let control = self.control.clone();
        match env.spawn_future(async move {
            let mut receiver = control.receiver.lock().await;
            let notified = control.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let result = if control.cancelled.load(Ordering::Acquire) {
                receiver.close();
                None
            } else {
                tokio::select! {
                    value = receiver.recv() => value,
                    _ = notified => {
                        receiver.close();
                        None
                    }
                }
            };
            control.pulling.store(false, Ordering::Release);
            result.transpose().map(|packet| {
                packet.map(|p| FishS2ProTtsChunk {
                    samples: p.samples.into(),
                    finished: p.reason.is_some(),
                    finish_reason: p.reason,
                    synthesis_ms: p.synthesis_ms,
                    first_pcm_ms: p.first_pcm_ms,
                })
            })
        }) {
            Ok(promise) => Ok(promise),
            Err(error) => {
                self.control.pulling.store(false, Ordering::Release);
                Err(error)
            }
        }
    }

    #[napi]
    pub fn wait_finished<'env>(&self, env: &'env Env) -> Result<PromiseRaw<'env, ()>> {
        let control = self.control.clone();
        env.spawn_future(async move {
            let notified = control.ended.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if !control.finished.load(Ordering::Acquire) {
                notified.await;
            }
            Ok(())
        })
    }

    #[napi]
    pub fn cancel(&self) {
        self.control.cancel();
    }
}

impl Drop for FishS2ProTtsStream {
    fn drop(&mut self) {
        self.control.cancel();
    }
}
