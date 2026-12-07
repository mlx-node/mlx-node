mod tests {
    use std::sync::Arc;

    use mlx_core::engine::backend::ChunkSink;
    use mlx_core::engine::napi_glue::{chat_stream_plumbing, recv_coerced, send_chat_and_await};
    use mlx_core::engine::types::{ChatConfig, ChatResult, ChatStreamChunk, ChatStreamHandle};
    use mlx_core::model_thread::{ModelThread, ResponseTx};
    use mlx_core::tokenizer::{FunctionDefinition, FunctionParameters, ToolDefinition};
    use mlx_core::tools::{ToolArgSchemas, ToolCallResult};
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
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        tx.try_send(Ok(ChatStreamChunk {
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
}
