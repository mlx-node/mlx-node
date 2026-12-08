//! N-API capture adapter and Qwen3-ASR stream feeder worker.
//!
//! Native OS audio discovery, ring buffering, and stream capture live in `mlx-audio`.

use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

use mlx_audio::capture::{
    AudioDevice, AudioRingControl, CaptureOptions, CaptureSource, CaptureStream, InputDevice,
    PreparedCapture, capture_timing,
};
use napi::bindgen_prelude::*;
use napi::threadsafe_function::{ThreadsafeFunction, ThreadsafeFunctionCallMode};
use napi_derive::napi;
use tokio::sync::mpsc;

use super::config::{Qwen3AsrCaptureOptions, Qwen3AsrCaptureSource, Qwen3AsrResult};
use super::model::{Qwen3AsrCmd, StreamFeedSource};

#[napi(object)]
pub struct Qwen3AsrInputDevice {
    pub id: String,
    pub name: String,
    pub is_default: bool,
    pub sample_rate: u32,
    pub channels: u32,
    pub sample_format: String,
}

#[napi(object)]
pub struct Qwen3AsrAudioDevice {
    pub id: String,
    pub name: String,
    pub source: Qwen3AsrCaptureSource,
    pub is_default: bool,
    pub sample_rate: u32,
    pub channels: u32,
}

#[napi(object)]
pub struct Qwen3AsrCaptureStats {
    pub captured_frames: i64,
    pub dropped_frames: i64,
}

impl From<Qwen3AsrCaptureSource> for CaptureSource {
    fn from(source: Qwen3AsrCaptureSource) -> Self {
        match source {
            Qwen3AsrCaptureSource::Microphone => Self::Microphone,
            Qwen3AsrCaptureSource::SystemAudio => Self::SystemAudio,
        }
    }
}

impl From<CaptureSource> for Qwen3AsrCaptureSource {
    fn from(source: CaptureSource) -> Self {
        match source {
            CaptureSource::Microphone => Self::Microphone,
            CaptureSource::SystemAudio => Self::SystemAudio,
        }
    }
}

impl From<&Qwen3AsrCaptureOptions> for CaptureOptions {
    fn from(options: &Qwen3AsrCaptureOptions) -> Self {
        Self {
            source: options.source.map(Into::into),
            device_id: options.device_id.clone(),
            device_name: options.device_name.clone(),
            application_bundle_ids: options.application_bundle_ids.clone(),
            ring_seconds: options.ring_seconds,
            feed_milliseconds: options.feed_milliseconds,
        }
    }
}

impl From<InputDevice> for Qwen3AsrInputDevice {
    fn from(device: InputDevice) -> Self {
        Self {
            id: device.id,
            name: device.name,
            is_default: device.is_default,
            sample_rate: device.sample_rate,
            channels: device.channels,
            sample_format: device.sample_format,
        }
    }
}

impl From<AudioDevice> for Qwen3AsrAudioDevice {
    fn from(device: AudioDevice) -> Self {
        Self {
            id: device.id,
            name: device.name,
            source: device.source.into(),
            is_default: device.is_default,
            sample_rate: device.sample_rate,
            channels: device.channels,
        }
    }
}

#[napi]
pub struct Qwen3AsrCapture {
    stream: Option<Box<dyn CaptureStream>>,
    ring: AudioRingControl,
    worker: Option<JoinHandle<()>>,
    source: Qwen3AsrCaptureSource,
    device_name: String,
    sample_rate: u32,
    channels: u32,
}

#[napi]
impl Qwen3AsrCapture {
    #[napi(getter)]
    pub fn source(&self) -> Qwen3AsrCaptureSource {
        self.source
    }

    #[napi(getter)]
    pub fn device_name(&self) -> String {
        self.device_name.clone()
    }

    #[napi(getter)]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[napi(getter)]
    pub fn channels(&self) -> u32 {
        self.channels
    }

    #[napi]
    pub fn pause(&mut self) -> Result<()> {
        self.stream
            .as_mut()
            .ok_or_else(|| Error::from_reason("Capture is stopped"))?
            .stop()
            .map_err(|error| Error::from_reason(error.to_string()))
    }

    #[napi]
    pub fn resume(&mut self) -> Result<()> {
        self.stream
            .as_mut()
            .ok_or_else(|| Error::from_reason("Capture is stopped"))?
            .start()
            .map_err(|error| Error::from_reason(error.to_string()))
    }

    #[napi]
    pub fn stop<'env>(&mut self, env: &'env Env) -> Result<PromiseRaw<'env, Qwen3AsrCaptureStats>> {
        env.spawn_future(stop_capture(self))
    }
}

impl Drop for Qwen3AsrCapture {
    fn drop(&mut self) {
        self.ring.stop();
        self.stream.take();
        // Joining can block behind a rolling decode. Detach on GC; callers
        // that need deterministic teardown use `await capture.stop()`.
        self.worker.take();
    }
}

fn start_prepared_capture(
    sender: mpsc::UnboundedSender<Qwen3AsrCmd>,
    stream_id: String,
    options: Qwen3AsrCaptureOptions,
    callback: ThreadsafeFunction<Qwen3AsrResult, ()>,
    prepared: Result<PreparedCapture>,
) -> Result<Qwen3AsrCapture> {
    let callback = Arc::new(callback);
    start_prepared_capture_with_callback(sender, stream_id, options, prepared, move |result| {
        callback.call(result, ThreadsafeFunctionCallMode::NonBlocking);
    })
}

pub fn start_prepared_capture_with_callback(
    sender: mpsc::UnboundedSender<Qwen3AsrCmd>,
    stream_id: String,
    options: Qwen3AsrCaptureOptions,
    prepared: Result<PreparedCapture>,
    callback: impl Fn(Result<Qwen3AsrResult>) + Send + Sync + 'static,
) -> Result<Qwen3AsrCapture> {
    let PreparedCapture {
        mut stream,
        ring,
        source,
        device_name,
        sample_rate,
        channels,
    } = prepared?;
    let audio_options = CaptureOptions::from(&options);
    let (_, feed_ms) =
        capture_timing(&audio_options).map_err(|error| Error::from_reason(error.to_string()))?;
    let callback = Arc::new(callback);
    let control = ring.control();
    let mut worker_ring = ring;
    let worker_callback = callback.clone();
    let worker_ready = Arc::new(AtomicBool::new(false));
    let capture_ready = worker_ready.clone();
    let worker_sender = sender.clone();
    let worker_stream_id = stream_id.clone();
    let feed_frames = ((sample_rate as u64 * feed_ms as u64) / 1_000).max(1) as usize;
    let worker = std::thread::Builder::new()
        .name(format!("mlx-asr-{}-capture", source.as_str()))
        .spawn(move || {
            // Native setup, worker creation, and model preparation are all
            // fallible. Keep the worker parked until every step succeeds.
            while !worker_ready.load(Ordering::Acquire) {
                if worker_ring.is_stopped() {
                    return;
                }
                worker_ring.wait_timeout_while(Duration::from_millis(20), || {
                    !worker_ready.load(Ordering::Acquire)
                });
            }
            loop {
                let available = worker_ring.available();
                if available < feed_frames && !worker_ring.is_stopped() {
                    worker_ring.wait_timeout(Duration::from_millis(20));
                    continue;
                }
                if available == 0 && worker_ring.is_stopped() {
                    break;
                }
                let samples = worker_ring.drain(if worker_ring.is_stopped() {
                    available
                } else {
                    feed_frames
                });
                if samples.is_empty() {
                    continue;
                }
                let (reply, rx) = tokio::sync::oneshot::channel();
                if worker_sender
                    .send(Qwen3AsrCmd::FeedStream {
                        id: worker_stream_id.clone(),
                        samples,
                        source: StreamFeedSource::Capture,
                        reply,
                    })
                    .is_err()
                {
                    worker_callback(Err(Error::from_reason("Qwen3-ASR model thread exited")));
                    break;
                }
                match rx.blocking_recv() {
                    Ok(Ok(Some(result))) => {
                        worker_callback(Ok(result));
                    }
                    Ok(Ok(None)) => {}
                    Ok(Err(error)) => {
                        worker_callback(Err(error));
                    }
                    Err(_) => {
                        worker_callback(Err(Error::from_reason("Qwen3-ASR model thread exited")));
                        break;
                    }
                }
            }
            let _ = worker_sender.send(Qwen3AsrCmd::ReleaseCapture {
                id: worker_stream_id,
            });
        })
        .map_err(|error| Error::from_reason(format!("Failed to start capture worker: {error}")))?;

    if let Err(error) = stream.start() {
        control.stop();
        drop(stream);
        let _ = worker.join();
        return Err(Error::from_reason(error.to_string()));
    }

    let prepare_result = (|| {
        let (prepare_reply, prepare_rx) = tokio::sync::oneshot::channel();
        sender
            .send(Qwen3AsrCmd::PrepareCapture {
                id: stream_id,
                sample_rate,
                reply: prepare_reply,
            })
            .map_err(|_| Error::from_reason("Qwen3-ASR model thread has exited"))?;
        prepare_rx.blocking_recv().map_err(|_| {
            Error::from_reason("Qwen3-ASR model thread exited during capture setup")
        })??;
        Ok(())
    })();
    if let Err(error) = prepare_result {
        control.stop();
        drop(stream);
        let _ = worker.join();
        return Err(error);
    }
    capture_ready.store(true, Ordering::Release);
    control.wake();

    Ok(Qwen3AsrCapture {
        stream: Some(stream),
        ring: control,
        worker: Some(worker),
        source: source.into(),
        device_name,
        sample_rate,
        channels,
    })
}

pub fn stop_capture(
    capture: &mut Qwen3AsrCapture,
) -> impl Future<Output = Result<Qwen3AsrCaptureStats>> + Send + 'static {
    if let Some(mut stream) = capture.stream.take() {
        let _ = stream.stop();
        drop(stream);
    }
    capture.ring.stop();
    let worker = capture.worker.take();
    let ring = capture.ring.clone();
    async move {
        if let Some(worker) = worker {
            napi::bindgen_prelude::spawn_blocking(move || worker.join())
                .await
                .map_err(|error| Error::from_reason(format!("Capture join failed: {error}")))?
                .map_err(|_| Error::from_reason("Capture worker panicked"))?;
        }
        Ok(Qwen3AsrCaptureStats {
            captured_frames: ring.captured_frames() as i64,
            dropped_frames: ring.dropped_frames() as i64,
        })
    }
}

pub(super) fn start_capture(
    sender: mpsc::UnboundedSender<Qwen3AsrCmd>,
    stream_id: String,
    options: Qwen3AsrCaptureOptions,
    callback: ThreadsafeFunction<Qwen3AsrResult, ()>,
) -> Result<Qwen3AsrCapture> {
    let audio_options = CaptureOptions::from(&options);
    let prepared = mlx_audio::capture::prepare_capture(&audio_options)
        .map_err(|error| Error::from_reason(error.to_string()));
    start_prepared_capture(sender, stream_id, options, callback, prepared)
}

#[napi]
pub fn qwen3_asr_input_devices() -> Result<Vec<Qwen3AsrInputDevice>> {
    mlx_audio::capture::input_devices()
        .map(|devices| devices.into_iter().map(Into::into).collect())
        .map_err(|error| Error::from_reason(error.to_string()))
}

#[napi]
pub fn qwen3_asr_audio_devices() -> Result<Vec<Qwen3AsrAudioDevice>> {
    mlx_audio::capture::audio_devices()
        .map(|devices| devices.into_iter().map(Into::into).collect())
        .map_err(|error| Error::from_reason(error.to_string()))
}
