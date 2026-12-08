use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use mlx_audio::capture::{CaptureSource, CaptureStream, PreparedCapture};
use mlx_core::models::qwen3_asr::capture::{start_prepared_capture_with_callback, stop_capture};
use mlx_core::models::qwen3_asr::config::{Qwen3AsrCaptureOptions, Qwen3AsrResult};
use mlx_core::models::qwen3_asr::model::{Qwen3AsrCmd, StreamFeedSource};
use napi::bindgen_prelude::*;
use tokio::sync::mpsc;

mod tests {
    use std::sync::mpsc as std_mpsc;
    use std::time::Instant;

    use mlx_audio::capture::{AudioRingConsumer, audio_ring};

    use super::*;

    #[derive(Default)]
    struct TestStreamState {
        started: AtomicBool,
        stopped: AtomicBool,
        dropped: AtomicBool,
    }

    struct TestStream {
        state: Arc<TestStreamState>,
        fail_start: bool,
    }

    impl CaptureStream for TestStream {
        fn start(&mut self) -> std::result::Result<(), mlx_audio::AudioError> {
            self.state.started.store(true, Ordering::Release);
            if self.fail_start {
                Err(mlx_audio::AudioError::Capture(
                    "test stream start failed".into(),
                ))
            } else {
                Ok(())
            }
        }

        fn stop(&mut self) -> std::result::Result<(), mlx_audio::AudioError> {
            self.state.stopped.store(true, Ordering::Release);
            Ok(())
        }
    }

    impl Drop for TestStream {
        fn drop(&mut self) {
            self.state.dropped.store(true, Ordering::Release);
        }
    }

    fn test_options() -> Qwen3AsrCaptureOptions {
        Qwen3AsrCaptureOptions {
            ring_seconds: Some(1.0),
            feed_milliseconds: Some(100),
            ..Default::default()
        }
    }

    fn test_prepared(
        ring: AudioRingConsumer,
        state: Arc<TestStreamState>,
        fail_start: bool,
    ) -> PreparedCapture {
        PreparedCapture {
            stream: Box::new(TestStream { state, fail_start }),
            ring,
            source: CaptureSource::Microphone,
            device_name: "test input".into(),
            sample_rate: 10,
            channels: 1,
        }
    }

    fn test_result(text: &str) -> Qwen3AsrResult {
        Qwen3AsrResult {
            text: text.into(),
            stable_text: text.into(),
            provisional_text: String::new(),
            language: None,
            token_ids: Vec::new(),
            reached_max_tokens: false,
            audio_seconds: 0.1,
            segment_audio_seconds: 0.1,
            feature_ms: 0.0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            total_ms: 0.0,
            tokens_per_second: 0.0,
            real_time_factor: 0.0,
            revision: 0,
            is_final: false,
        }
    }

    fn callback_events() -> (
        impl Fn(Result<Qwen3AsrResult>) + Send + Sync + 'static,
        std_mpsc::Receiver<String>,
    ) {
        let (sender, receiver) = std_mpsc::channel();
        (
            move |result| {
                let event = match result {
                    Ok(result) => format!("ok:{}", result.text),
                    Err(error) => format!("error:{error}"),
                };
                let _ = sender.send(event);
            },
            receiver,
        )
    }

    fn recv_command(commands: &mut mpsc::UnboundedReceiver<Qwen3AsrCmd>) -> Qwen3AsrCmd {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match commands.try_recv() {
                Ok(command) => return command,
                Err(mpsc::error::TryRecvError::Empty) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(mpsc::error::TryRecvError::Empty) => {
                    panic!("timed out waiting for a capture command");
                }
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    panic!("capture command sender disconnected");
                }
            }
        }
    }

    fn assert_no_command(commands: &mut mpsc::UnboundedReceiver<Qwen3AsrCmd>) {
        if let Ok(Qwen3AsrCmd::ReleaseCapture { .. }) = commands.try_recv() {
            // The worker releases its capture on exit; that notification is expected.
        }
        assert!(matches!(
            commands.try_recv(),
            Err(mpsc::error::TryRecvError::Empty) | Err(mpsc::error::TryRecvError::Disconnected)
        ));
    }

    #[test]
    fn native_start_failure_stops_worker_without_preparing_model() {
        let (sender, mut commands) = mpsc::unbounded_channel();
        let (_producer, ring) = audio_ring(10);
        let state = Arc::new(TestStreamState::default());
        let (callback, _events) = callback_events();
        let result = start_prepared_capture_with_callback(
            sender,
            "stream".into(),
            test_options(),
            Ok(test_prepared(ring, state.clone(), true)),
            callback,
        );
        let error = result.err().expect("native start should fail");
        assert!(error.to_string().contains("test stream start failed"));
        assert!(state.started.load(Ordering::Acquire));
        assert!(state.dropped.load(Ordering::Acquire));
        assert_no_command(&mut commands);
    }

    #[test]
    fn prepare_failure_propagates_and_tears_down_native_stream() {
        let (sender, mut commands) = mpsc::unbounded_channel();
        let (mut producer, ring) = audio_ring(10);
        let state = Arc::new(TestStreamState::default());
        let (callback, _events) = callback_events();
        let startup = {
            let state = state.clone();
            std::thread::spawn(move || {
                start_prepared_capture_with_callback(
                    sender,
                    "stream".into(),
                    test_options(),
                    Ok(test_prepared(ring, state, false)),
                    callback,
                )
            })
        };
        let prepare_reply = match recv_command(&mut commands) {
            Qwen3AsrCmd::PrepareCapture { reply, .. } => reply,
            _ => panic!("expected PrepareCapture"),
        };
        producer.push_mono(&[1.0]);
        std::thread::sleep(Duration::from_millis(40));
        assert_no_command(&mut commands);
        prepare_reply
            .send(Err(Error::from_reason("prepare rejected")))
            .unwrap();
        let error = startup.join().unwrap().err().expect("prepare should fail");
        assert!(error.to_string().contains("prepare rejected"));
        assert!(state.started.load(Ordering::Acquire));
        assert!(state.dropped.load(Ordering::Acquire));
        assert_no_command(&mut commands);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn feeder_gates_on_prepare_serializes_replies_and_delivers_results() {
        let (sender, mut commands) = mpsc::unbounded_channel();
        let (mut producer, ring) = audio_ring(10);
        let state = Arc::new(TestStreamState::default());
        let (callback, events) = callback_events();
        let startup = {
            let state = state.clone();
            std::thread::spawn(move || {
                start_prepared_capture_with_callback(
                    sender,
                    "stream".into(),
                    test_options(),
                    Ok(test_prepared(ring, state, false)),
                    callback,
                )
            })
        };
        let prepare_reply = match recv_command(&mut commands) {
            Qwen3AsrCmd::PrepareCapture {
                id,
                sample_rate,
                reply,
            } => {
                assert_eq!(id, "stream");
                assert_eq!(sample_rate, 10);
                reply
            }
            _ => panic!("expected PrepareCapture"),
        };
        producer.push_mono(&[1.0]);
        std::thread::sleep(Duration::from_millis(40));
        assert_no_command(&mut commands);
        prepare_reply.send(Ok(())).unwrap();
        let mut capture = startup.join().unwrap().unwrap();
        assert!(state.started.load(Ordering::Acquire));

        let first_reply = match recv_command(&mut commands) {
            Qwen3AsrCmd::FeedStream {
                id,
                samples,
                source: StreamFeedSource::Capture,
                reply,
            } => {
                assert_eq!(id, "stream");
                assert_eq!(samples, vec![1.0]);
                reply
            }
            _ => panic!("expected captured FeedStream"),
        };
        producer.push_mono(&[2.0]);
        std::thread::sleep(Duration::from_millis(40));
        assert_no_command(&mut commands);
        first_reply.send(Ok(Some(test_result("first")))).unwrap();
        assert_eq!(
            events.recv_timeout(Duration::from_secs(2)).unwrap(),
            "ok:first"
        );

        let second_reply = match recv_command(&mut commands) {
            Qwen3AsrCmd::FeedStream { samples, reply, .. } => {
                assert_eq!(samples, vec![2.0]);
                reply
            }
            _ => panic!("expected second FeedStream"),
        };
        second_reply.send(Ok(None)).unwrap();
        let stats = stop_capture(&mut capture).await.unwrap();
        assert_eq!(stats.captured_frames, 2);
        assert_eq!(stats.dropped_frames, 0);
        assert!(state.stopped.load(Ordering::Acquire));
        assert!(state.dropped.load(Ordering::Acquire));
        assert!(matches!(
            recv_command(&mut commands),
            Qwen3AsrCmd::ReleaseCapture { id } if id == "stream"
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn model_exit_is_delivered_and_stop_still_joins_worker() {
        let (sender, mut commands) = mpsc::unbounded_channel();
        let (mut producer, ring) = audio_ring(10);
        producer.push_mono(&[1.0]);
        let state = Arc::new(TestStreamState::default());
        let (callback, events) = callback_events();
        let startup = {
            let state = state.clone();
            std::thread::spawn(move || {
                start_prepared_capture_with_callback(
                    sender,
                    "stream".into(),
                    test_options(),
                    Ok(test_prepared(ring, state, false)),
                    callback,
                )
            })
        };
        let prepare_reply = match recv_command(&mut commands) {
            Qwen3AsrCmd::PrepareCapture { reply, .. } => reply,
            _ => panic!("expected PrepareCapture"),
        };
        prepare_reply.send(Ok(())).unwrap();
        let mut capture = startup.join().unwrap().unwrap();
        drop(commands);
        let event = events.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(event.contains("Qwen3-ASR model thread exited"));
        let stats = stop_capture(&mut capture).await.unwrap();
        assert_eq!(stats.captured_frames, 1);
        assert_eq!(stats.dropped_frames, 0);
        assert!(state.stopped.load(Ordering::Acquire));
        assert!(state.dropped.load(Ordering::Acquire));
    }
}
