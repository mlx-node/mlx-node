mod tests {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use mlx_core::engine::backend::ChunkSink;
    use mlx_core::engine::napi_glue::{
        chat_stream_plumbing, handle_flow_control_for_test, handle_stop_for_test, recv_coerced,
        run_stream_pump_for_test, send_chat_and_await, stream_tx_mark_scheduled_lane_for_test,
        stream_tx_push_nonblocking_for_test,
    };
    use mlx_core::engine::types::{ChatConfig, ChatResult, ChatStreamChunk, ChatStreamHandle};
    use mlx_core::model_thread::{ModelThread, ResponseTx};
    use mlx_core::tokenizer::{FunctionDefinition, FunctionParameters, ToolDefinition};
    use mlx_core::tools::{ToolArgSchemas, ToolCallResult};
    use napi::Status;
    use serde_json::json;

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
        let (tx, mut rx) = mlx_core::model_thread::stream_channel(1);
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
        stream_tx_mark_scheduled_lane_for_test(&plumbing.stream_tx);
        stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(delta_chunk("a")), false)
            .expect("delta a");
        stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(delta_chunk("b")), false)
            .expect("delta b");
        stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(done_chunk("stop", 2)), true)
            .expect("done");
        drop(plumbing.stream_tx);

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");
        let delivered = std::sync::Arc::new(std::sync::Mutex::new(Vec::<(String, bool)>::new()));
        let delivered_for_cb = Arc::clone(&delivered);
        let flow = handle_flow_control_for_test(&plumbing.handle);
        let flow_for_cb = Arc::clone(&flow);
        let flow_check = Arc::clone(&flow);
        let cancelled = Arc::clone(&plumbing.cancelled);
        let stop = handle_stop_for_test(&plumbing.handle);

        let queue_full = rt.block_on(async move {
            tokio::time::timeout(
                std::time::Duration::from_secs(1),
                run_stream_pump_for_test(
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
                            flow_for_cb.ack_for_test(1);
                        }
                        Status::Ok
                    },
                    cancelled,
                    stop,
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
        assert_eq!(flow_check.in_flight_for_test(), 0);
    }

    #[test]
    fn failed_dispatch_releases_reserved_credit() {
        let (plumbing, rx) = chat_stream_plumbing();
        plumbing.handle.enable_flow_control(1);
        stream_tx_mark_scheduled_lane_for_test(&plumbing.stream_tx);
        stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(delta_chunk("a")), false)
            .expect("delta a");
        drop(plumbing.stream_tx);

        let rt = runtime();
        let flow = handle_flow_control_for_test(&plumbing.handle);
        let flow_check = Arc::clone(&flow);
        let queue_full = rt.block_on(run_stream_pump_for_test(
            rx,
            |_| Status::Closing,
            Arc::clone(&plumbing.cancelled),
            handle_stop_for_test(&plumbing.handle),
            flow,
            None,
        ));
        assert!(!queue_full);
        assert!(plumbing.cancelled.load(Ordering::Acquire));
        assert_eq!(flow_check.in_flight_for_test(), 0);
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
            stream_tx_mark_scheduled_lane_for_test(&plumbing.stream_tx);
            stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(delta_chunk("d1")), false)
                .expect("delta 1");
            stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(delta_chunk("d2")), false)
                .expect("delta 2");
            stream_tx_push_nonblocking_for_test(
                &plumbing.stream_tx,
                Ok(done_chunk("cancelled", 2)),
                true,
            )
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
            let flow = handle_flow_control_for_test(&plumbing.handle);
            let cancelled = Arc::clone(&plumbing.cancelled);
            let stop = handle_stop_for_test(&plumbing.handle);

            let queue_full = rt.block_on(async move {
                tokio::time::timeout(
                    std::time::Duration::from_secs(1),
                    run_stream_pump_for_test(
                        rx,
                        move |item| {
                            let chunk = item.expect("terminal done chunk");
                            delivered_for_cb
                                .lock()
                                .unwrap()
                                .push((chunk.done, chunk.finish_reason));
                            Status::Ok
                        },
                        cancelled,
                        stop,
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
            stream_tx_mark_scheduled_lane_for_test(&plumbing.stream_tx);
            stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(delta_chunk("d1")), false)
                .expect("delta 1");
            stream_tx_push_nonblocking_for_test(
                &plumbing.stream_tx,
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
            let flow = handle_flow_control_for_test(&plumbing.handle);
            let cancelled = Arc::clone(&plumbing.cancelled);
            let stop = handle_stop_for_test(&plumbing.handle);

            let queue_full = rt.block_on(async move {
                tokio::time::timeout(
                    std::time::Duration::from_secs(1),
                    run_stream_pump_for_test(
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
                        cancelled,
                        stop,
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
        stream_tx_mark_scheduled_lane_for_test(&plumbing.stream_tx);
        // Delta 1 consumes the sole credit; delta 2 parks in `wait_for_credit`;
        // delta 3 remains buffered behind it in the mailbox.
        stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(delta_chunk("d1")), false)
            .expect("delta 1");
        stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(delta_chunk("d2")), false)
            .expect("delta 2");
        stream_tx_push_nonblocking_for_test(&plumbing.stream_tx, Ok(delta_chunk("d3")), false)
            .expect("delta 3");

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");

        let delivered = Arc::new(std::sync::Mutex::new(Vec::<(String, bool)>::new()));
        let delivered_for_cb = Arc::clone(&delivered);
        let first_sent = Arc::new(tokio::sync::Notify::new());
        let first_sent_for_cb = Arc::clone(&first_sent);
        let flow = handle_flow_control_for_test(&plumbing.handle);
        let cancelled = Arc::clone(&plumbing.cancelled);
        let stop = handle_stop_for_test(&plumbing.handle);

        let queue_full = rt.block_on(async move {
            let pump = tokio::spawn(run_stream_pump_for_test(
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
            stream_tx_push_nonblocking_for_test(
                &plumbing.stream_tx,
                Ok(done_chunk("cancelled", 1)),
                true,
            )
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
