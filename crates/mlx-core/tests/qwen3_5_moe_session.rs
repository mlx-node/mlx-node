//! Gated integration test for the Qwen3.5 MoE session-based chat delta path.
//!
//! Mirrors `qwen3_5_delta_chat.rs` but exercises the MoE surface. The MoE
//! implementation reuses the shared `crate::engine` helpers (ChatML delta
//! construction, cache prefix verification, decode loop) and threads the
//! MoE-specific forward path through the decode loop, so the session API
//! must stay byte-for-byte consistent across turns.
//!
//! The test is gated because it needs a real Qwen3.5 MoE checkpoint on
//! disk. Run it manually with:
//!
//! ```shell
//! MLX_TEST_MOE_MODEL_PATH=./.cache/models/qwen3.5-moe-mlx-bf16 \
//!     cargo test -p mlx-core --features e2e-tests --test qwen3_5_moe_session -- --ignored --nocapture
//! ```
//!
//! Without `MLX_TEST_MOE_MODEL_PATH` the test early-returns and passes
//! trivially so it still compiles as part of `cargo test`.

use std::path::Path;
use std::time::Instant;

use mlx_core::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
use mlx_core::models::qwen3_5_moe::model::Qwen3_5MoeModel;
use mlx_core::tokenizer::{ChatMessage, ToolCall};

fn chat_config_default(max_new_tokens: i32) -> ChatConfig {
    ChatConfig {
        cache_salt: None,
        cache_owner_id: None,
        cache_root_owner_id: None,
        max_new_tokens: Some(max_new_tokens),
        max_new_tokens_is_default: None,
        temperature: Some(0.0),
        top_k: None,
        top_p: None,
        min_p: None,
        repetition_penalty: None,
        repetition_context_size: None,
        presence_penalty: None,
        presence_context_size: None,
        frequency_penalty: None,
        frequency_context_size: None,
        max_consecutive_tokens: None,
        max_ngram_repeats: None,
        ngram_size: None,
        tools: None,
        reasoning_effort: None,
        thinking_token_budget: Some(32), // keep it quick
        thinking_cycle_guard: None,
        thinking_end_text: None,
        include_reasoning: Some(true),
        report_performance: Some(true),
        perf_metrics: None,
        reuse_cache: Some(true),
        enable_mtp: None,
        mtp_depth: None,
        mtp_adaptive_depth: None,
        prefix_breakpoint_hints: None,
        multimodal_content_order: None,
        image_max_pixels: None,
    }
}

fn user_message(content: &str) -> ChatMessage {
    ChatMessage {
        role: "user".to_string(),
        content: content.to_string(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    }
}

#[derive(Clone)]
struct AssistantTurn {
    text: String,
    tool_calls: Option<Vec<ToolCall>>,
    thinking: Option<String>,
    thinking_enabled: bool,
}

fn replay_tool_calls(tool_calls: &[mlx_core::tools::ToolCallResult]) -> Option<Vec<ToolCall>> {
    (!tool_calls.is_empty()).then(|| {
        tool_calls
            .iter()
            .map(|call| ToolCall {
                id: Some(call.id.clone()),
                name: call.name.clone(),
                arguments: call.arguments.to_string(),
            })
            .collect()
    })
}

fn assistant_turn_from_result(result: &ChatResult) -> AssistantTurn {
    AssistantTurn {
        text: result.text.clone(),
        tool_calls: replay_tool_calls(&result.tool_calls),
        thinking: result.thinking.clone(),
        thinking_enabled: result.thinking_enabled,
    }
}

fn assistant_turn_from_chunk(chunk: &ChatStreamChunk) -> AssistantTurn {
    assert!(chunk.done, "assistant replay requires a terminal chunk");
    AssistantTurn {
        text: chunk.text.clone(),
        tool_calls: replay_tool_calls(chunk.tool_calls.as_deref().unwrap_or_default()),
        thinking: chunk.thinking.clone(),
        thinking_enabled: chunk
            .thinking_enabled
            .expect("terminal stream chunk missing thinking_enabled provenance"),
    }
}

fn assistant_message(turn: &AssistantTurn) -> ChatMessage {
    ChatMessage {
        role: "assistant".to_string(),
        content: turn.text.clone(),
        tool_calls: turn.tool_calls.clone(),
        tool_call_id: None,
        is_error: None,
        reasoning_content: turn.thinking.clone(),
        thinking_enabled: Some(turn.thinking_enabled),
        images: None,
        audio: None,
    }
}

fn transcript_with_next_user(
    user_turns: &[String],
    assistant_turns: &[AssistantTurn],
    next_user: &str,
) -> Vec<ChatMessage> {
    assert_eq!(
        user_turns.len(),
        assistant_turns.len(),
        "every historical user turn must have an assistant reply",
    );
    let mut messages = Vec::with_capacity(user_turns.len() * 2 + 1);
    for (user, assistant) in user_turns.iter().zip(assistant_turns) {
        messages.push(user_message(user));
        messages.push(assistant_message(assistant));
    }
    messages.push(user_message(next_user));
    messages
}

fn tool_message(tool_call_id: &str, content: &str, is_error: Option<bool>) -> ChatMessage {
    ChatMessage {
        role: "tool".to_string(),
        content: content.to_string(),
        tool_calls: None,
        tool_call_id: Some(tool_call_id.to_string()),
        is_error,
        reasoning_content: None,
        thinking_enabled: None,
        images: None,
        audio: None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_session_path_keeps_ttft_flat_across_turns() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!(
            "skipping: MLX_TEST_MOE_MODEL_PATH unset (point it at e.g. \
             ./.cache/models/qwen3.5-moe-mlx-bf16)"
        );
        return;
    };

    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    /// Compact per-turn snapshot used for structural assertions below.
    #[derive(Debug, Clone)]
    struct TurnSnapshot {
        ttft_ms: f64,
        prompt_tokens: u32,
    }

    // --- Turn 1: chat_session_start establishes a clean session ---
    let turn1_cfg = chat_config_default(64);
    let turn1_messages = vec![user_message("Say hi in one short word.")];
    let r1 = model
        .chat_session_start(turn1_messages, Some(turn1_cfg))
        .await
        .expect("turn 1 chat_session_start failed");
    let turn1 = TurnSnapshot {
        ttft_ms: r1
            .performance
            .as_ref()
            .expect("turn 1 performance missing")
            .ttft_ms,
        prompt_tokens: r1.prompt_tokens,
    };
    println!(
        "turn 1 ttft={:.1}ms prompt_tokens={} num_tokens={}",
        turn1.ttft_ms, turn1.prompt_tokens, r1.num_tokens
    );

    // --- Turns 2..=4: chat_session_continue (delta path) ---
    let user_followups = [
        "And in another word?",
        "Any synonym?",
        "One more, different?",
    ];
    let mut snapshots: Vec<TurnSnapshot> = vec![turn1.clone()];
    let mut user_turns = vec!["Say hi in one short word.".to_string()];
    let mut assistant_turns = vec![assistant_turn_from_result(&r1)];

    for (idx, next_user) in user_followups.iter().enumerate() {
        let turn_idx = idx + 2;
        let cfg = chat_config_default(64);
        let result = model
            .chat_session_continue(
                transcript_with_next_user(&user_turns, &assistant_turns, next_user),
                Some(cfg),
            )
            .await
            .expect("delta chat failed");
        let ttft = result
            .performance
            .as_ref()
            .expect("delta performance missing")
            .ttft_ms;
        println!(
            "turn {turn_idx} ttft={:.1}ms prompt_tokens={} num_tokens={}",
            ttft, result.prompt_tokens, result.num_tokens,
        );

        snapshots.push(TurnSnapshot {
            ttft_ms: ttft,
            prompt_tokens: result.prompt_tokens,
        });

        assert!(
            result.finish_reason == "stop" || result.finish_reason == "length",
            "unexpected finish_reason: {}",
            result.finish_reason
        );
        user_turns.push((*next_user).to_string());
        assistant_turns.push(assistant_turn_from_result(&result));
    }

    // --- Structural assertions ---------------------------------------
    assert_eq!(snapshots.len(), 4, "expected 4 turn snapshots");
    let turn1 = &snapshots[0];
    let turn2 = &snapshots[1];
    let turn3 = &snapshots[2];
    let turn4 = &snapshots[3];

    // 1. prompt_tokens must GROW across delta turns.
    assert!(
        turn2.prompt_tokens > turn1.prompt_tokens,
        "delta turn 2 didn't grow prompt_tokens ({} -> {})",
        turn1.prompt_tokens,
        turn2.prompt_tokens
    );
    assert!(
        turn3.prompt_tokens > turn2.prompt_tokens,
        "delta turn 3 didn't grow prompt_tokens ({} -> {})",
        turn2.prompt_tokens,
        turn3.prompt_tokens
    );
    assert!(
        turn4.prompt_tokens > turn3.prompt_tokens,
        "delta turn 4 didn't grow prompt_tokens ({} -> {})",
        turn3.prompt_tokens,
        turn4.prompt_tokens
    );

    // 2. TTFT stays flat (<=1.5x of turn 1)
    let bound_vs_turn1 = turn1.ttft_ms * 1.5;
    assert!(
        turn4.ttft_ms < bound_vs_turn1,
        "delta-path TTFT regression vs turn 1: turn1={:.1}ms turn4={:.1}ms bound={:.1}ms. \
         snapshots: {:?}",
        turn1.ttft_ms,
        turn4.ttft_ms,
        bound_vs_turn1,
        snapshots
    );

    // 3. Turn 4 should be in the same flat-TTFT regime as turn 2.
    let bound_vs_turn2 = turn2.ttft_ms * 2.0;
    assert!(
        turn4.ttft_ms < bound_vs_turn2,
        "turn 4 TTFT much slower than turn 2: turn2={:.1}ms turn4={:.1}ms bound={:.1}ms. \
         snapshots: {:?}",
        turn2.ttft_ms,
        turn4.ttft_ms,
        bound_vs_turn2,
        snapshots
    );
}

// ---------------------------------------------------------------------
// Streaming session path tests
// ---------------------------------------------------------------------

/// Drain the streaming receiver for one turn into a (chunks, ttft_ms)
/// snapshot. TTFT is measured from call time to the first chunk (delta
/// or final). The final `done: true` chunk must be observed or the
/// helper panics.
async fn drain_stream_turn(
    mut rx: mlx_core::model_thread::StreamRx<ChatStreamChunk>,
) -> (Vec<ChatStreamChunk>, f64, bool) {
    let start = Instant::now();
    let mut chunks = Vec::new();
    let mut ttft_ms: Option<f64> = None;
    let mut saw_done = false;
    while let Some(result) = rx.recv().await {
        let chunk = result.expect("stream chunk error");
        if ttft_ms.is_none() {
            ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
        }
        if chunk.done {
            saw_done = true;
            chunks.push(chunk);
            break;
        }
        chunks.push(chunk);
    }
    (chunks, ttft_ms.unwrap_or(0.0), saw_done)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_stream_session_path_keeps_ttft_flat_across_turns() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!(
            "skipping: MLX_TEST_MOE_MODEL_PATH unset (point it at e.g. \
             ./.cache/models/qwen3.5-moe-mlx-bf16)"
        );
        return;
    };

    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    #[derive(Debug, Clone)]
    struct TurnSnapshot {
        ttft_ms: f64,
        prompt_tokens: u32,
    }

    // --- Turn 1: chat_stream_session_start ---
    let turn1_cfg = chat_config_default(64);
    let turn1_messages = vec![user_message("Say hi in one short word.")];
    let (_handle1, rx1) = model
        .chat_stream_session_start_for_test(turn1_messages, Some(turn1_cfg))
        .expect("turn 1 chat_stream_session_start dispatch failed");
    let (chunks1, ttft1, done1) = drain_stream_turn(rx1).await;
    assert!(done1, "turn 1 stream didn't reach done=true");
    let final1 = chunks1.last().expect("turn 1 had no chunks");
    let turn1 = TurnSnapshot {
        ttft_ms: ttft1,
        prompt_tokens: final1.prompt_tokens.unwrap_or(0),
    };
    println!(
        "stream turn 1 ttft={:.1}ms prompt_tokens={} chunks={}",
        turn1.ttft_ms,
        turn1.prompt_tokens,
        chunks1.len()
    );

    // --- Turns 2..=4: chat_stream_session_continue ---
    let user_followups = [
        "And in another word?",
        "Any synonym?",
        "One more, different?",
    ];
    let mut snapshots: Vec<TurnSnapshot> = vec![turn1.clone()];
    let mut user_turns = vec!["Say hi in one short word.".to_string()];
    let mut assistant_turns = vec![assistant_turn_from_chunk(final1)];

    for (idx, next_user) in user_followups.iter().enumerate() {
        let turn_idx = idx + 2;
        let cfg = chat_config_default(64);
        let (_handle, rx) = model
            .chat_stream_session_continue_for_test(
                transcript_with_next_user(&user_turns, &assistant_turns, next_user),
                Some(cfg),
            )
            .expect("delta stream dispatch failed");
        let (chunks, ttft, done) = drain_stream_turn(rx).await;
        assert!(done, "turn {turn_idx} stream didn't reach done=true");
        let last = chunks.last().expect("turn had no chunks");
        let finish_reason = last
            .finish_reason
            .as_deref()
            .unwrap_or("<missing>")
            .to_string();
        println!(
            "stream turn {turn_idx} ttft={:.1}ms prompt_tokens={} num_tokens={} finish={}",
            ttft,
            last.prompt_tokens.unwrap_or(0),
            last.num_tokens.unwrap_or(0),
            finish_reason,
        );
        assert!(
            finish_reason == "stop" || finish_reason == "length",
            "unexpected finish_reason: {}",
            finish_reason
        );
        snapshots.push(TurnSnapshot {
            ttft_ms: ttft,
            prompt_tokens: last.prompt_tokens.unwrap_or(0),
        });
        user_turns.push((*next_user).to_string());
        assistant_turns.push(assistant_turn_from_chunk(last));
    }

    // --- Structural assertions ---
    assert_eq!(snapshots.len(), 4, "expected 4 stream turn snapshots");
    let turn1 = &snapshots[0];
    let turn2 = &snapshots[1];
    let turn4 = &snapshots[3];

    assert!(
        turn2.prompt_tokens > turn1.prompt_tokens,
        "stream delta turn 2 didn't grow prompt_tokens ({} -> {})",
        turn1.prompt_tokens,
        turn2.prompt_tokens
    );
    assert!(
        turn4.prompt_tokens > turn1.prompt_tokens,
        "stream delta turn 4 didn't grow prompt_tokens vs turn 1 ({} -> {})",
        turn1.prompt_tokens,
        turn4.prompt_tokens
    );

    let bound_vs_turn1 = turn1.ttft_ms * 1.5;
    assert!(
        turn4.ttft_ms < bound_vs_turn1,
        "stream delta-path TTFT regression vs turn 1: \
         turn1={:.1}ms turn4={:.1}ms bound={:.1}ms. snapshots: {:?}",
        turn1.ttft_ms,
        turn4.ttft_ms,
        bound_vs_turn1,
        snapshots
    );

    let bound_vs_turn2 = turn2.ttft_ms * 2.0;
    assert!(
        turn4.ttft_ms < bound_vs_turn2,
        "stream turn 4 TTFT much slower than turn 2: \
         turn2={:.1}ms turn4={:.1}ms bound={:.1}ms. snapshots: {:?}",
        turn2.ttft_ms,
        turn4.ttft_ms,
        bound_vs_turn2,
        snapshots
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_stream_session_cancellation_preserves_cache_for_next_turn() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!("skipping: MLX_TEST_MOE_MODEL_PATH unset");
        return;
    };

    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    // Turn 1: run a normal session-start stream to prime the cache.
    let turn1_cfg = ChatConfig {
        cache_salt: None,
        cache_owner_id: None,
        cache_root_owner_id: None,
        max_new_tokens: Some(128),
        ..chat_config_default(128)
    };
    let turn1_messages = vec![user_message("Count slowly to twenty.")];
    let (handle1, mut rx1) = model
        .chat_stream_session_start_for_test(turn1_messages, Some(turn1_cfg))
        .expect("turn 1 chat_stream_session_start dispatch failed");

    // Collect a few chunks, then cancel.
    let mut collected = 0;
    let mut saw_done = false;
    let mut finish_reason: Option<String> = None;
    let mut cancelled_at_chunk: Option<usize> = None;
    let mut terminal1: Option<ChatStreamChunk> = None;
    while let Some(result) = rx1.recv().await {
        let chunk = result.expect("stream error during cancel test");
        if chunk.done {
            saw_done = true;
            finish_reason = chunk.finish_reason.clone();
            terminal1 = Some(chunk);
            break;
        }
        collected += 1;
        if collected == 3 && cancelled_at_chunk.is_none() {
            handle1.cancel();
            cancelled_at_chunk = Some(collected);
        }
    }
    assert!(
        saw_done,
        "cancellation didn't produce a final done chunk (collected={collected})",
    );
    assert!(
        matches!(
            finish_reason.as_deref(),
            Some("cancelled") | Some("stop") | Some("length")
        ),
        "expected a terminal finish_reason after handle.cancel(), got {finish_reason:?}",
    );
    println!(
        "cancelled after {} chunks, final finish_reason={:?}",
        cancelled_at_chunk.unwrap_or(0),
        finish_reason
    );

    // Turn 2: attempt a follow-up continue. The cache was saved with
    // the partial generated tokens so this MUST succeed.
    let turn2_cfg = chat_config_default(32);
    let terminal1 = terminal1.expect("cancelled turn missing terminal chunk");
    let (_handle2, rx2) = model
        .chat_stream_session_continue_for_test(
            transcript_with_next_user(
                &["Count slowly to twenty.".to_string()],
                &[assistant_turn_from_chunk(&terminal1)],
                "What number were you on?",
            ),
            Some(turn2_cfg),
        )
        .expect("follow-up continue after cancel failed to dispatch");
    let (chunks2, _ttft2, done2) = drain_stream_turn(rx2).await;
    assert!(
        done2,
        "follow-up continue after cancellation didn't reach done=true"
    );
    let final2 = chunks2.last().expect("follow-up turn had no chunks");
    assert!(
        matches!(
            final2.finish_reason.as_deref(),
            Some("stop") | Some("length")
        ),
        "unexpected follow-up finish_reason: {:?}",
        final2.finish_reason
    );
}

// ---------------------------------------------------------------------
// image-in-continue rejection + tool-result round-trip
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_session_continue_rejects_images_with_restart_prefix() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!("skipping: MLX_TEST_MOE_MODEL_PATH unset");
        return;
    };
    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    // Prime the session with a plain text-only start so the delta path
    // has a live cache to reject against.
    let turn1_cfg = chat_config_default(32);
    let turn1_messages = vec![user_message("Say hi in one short word.")];
    let _ = model
        .chat_session_start(turn1_messages, Some(turn1_cfg))
        .await
        .expect("turn 1 chat_session_start failed");

    // Dummy image bytes — the rejection fires before any image
    // processing, so they don't need to be a valid image payload.
    let dummy_image: napi::bindgen_prelude::Uint8Array =
        napi::bindgen_prelude::Uint8Array::new(vec![0u8; 16]);
    let mut invalid_media_message = user_message("What now?");
    invalid_media_message.images = Some(vec![dummy_image]);

    let cfg = chat_config_default(32);
    let err = model
        .chat_session_continue(vec![invalid_media_message], Some(cfg))
        .await
        .expect_err("chat_session_continue with images should error");
    let msg = err.reason.clone();
    assert!(
        msg.starts_with("IMAGE_CHANGE_REQUIRES_SESSION_RESTART:"),
        "expected IMAGE_CHANGE_REQUIRES_SESSION_RESTART prefix, got: {msg}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_session_continue_tool_round_trips() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!("skipping: MLX_TEST_MOE_MODEL_PATH unset");
        return;
    };
    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    // Start a session so the tool-result delta has a live cache to
    // prefill on top of.
    let turn1_cfg = chat_config_default(32);
    let turn1_messages = vec![user_message("Say hi in one short word.")];
    let first = model
        .chat_session_start(turn1_messages, Some(turn1_cfg))
        .await
        .expect("turn 1 chat_session_start failed");

    let tool_cfg = chat_config_default(32);
    let result = model
        .chat_session_continue_tool(
            vec![
                user_message("Say hi in one short word."),
                assistant_message(&assistant_turn_from_result(&first)),
                tool_message("dummy_id", "result content", None),
            ],
            Some(tool_cfg),
        )
        .await
        .expect("chat_session_continue_tool failed");

    assert!(
        !result.text.is_empty() || result.num_tokens > 0,
        "tool-result continue returned an empty reply: {:?}",
        result
    );
    assert!(
        result.finish_reason == "stop" || result.finish_reason == "length",
        "unexpected finish_reason: {}",
        result.finish_reason
    );
}

// ---------------------------------------------------------------------
// Guard rails: continue-before-start + reuse_cache=false rejection
// ---------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_session_continue_errors_before_start() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!("skipping: MLX_TEST_MOE_MODEL_PATH unset");
        return;
    };
    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    // Without a prior chat_session_start, continue must error out.
    let cfg = chat_config_default(16);
    let err = model
        .chat_session_continue(vec![user_message("hi")], Some(cfg))
        .await
        .expect_err("chat_session_continue without a session should error");
    let msg = err.reason.clone();
    assert!(
        msg.contains("initialized session") || msg.contains("session"),
        "expected a session-missing error, got: {msg}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_session_start_rejects_reuse_cache_false() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!("skipping: MLX_TEST_MOE_MODEL_PATH unset");
        return;
    };
    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    let mut cfg = chat_config_default(16);
    cfg.reuse_cache = Some(false);
    let turn1_messages = vec![user_message("Say hi.")];
    let err = model
        .chat_session_start(turn1_messages, Some(cfg))
        .await
        .expect_err("chat_session_start with reuse_cache=false should error");
    let msg = err.reason.clone();
    assert!(
        msg.contains("reuse_cache"),
        "expected a reuse_cache error, got: {msg}"
    );
}

// ---------------------------------------------------------------------
// Determinism / parity tests (reset, stream-vs-non-stream, image reject)
// ---------------------------------------------------------------------

/// Spec assertion (c): after `reset_caches`, re-running the same turn-0
/// prompt at temperature=0 reproduces the previous `text` and
/// `num_tokens` byte-for-byte. This proves the session-start path starts
/// from a clean slate on reset and nothing from the previous turn leaks
/// into the new one.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_session_reset_reproduces_turn_output_deterministically() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!("skipping: MLX_TEST_MOE_MODEL_PATH unset");
        return;
    };
    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    // First run: a clean session-start at temperature=0 with a small
    // max_new_tokens budget for CI-friendly runtime. `ChatMessage` is
    // not `Clone`, so we reconstruct the identical prompt for the
    // second call.
    let prompt_text = "Say hi in one short word.";
    let cfg1 = chat_config_default(32);
    let r1 = model
        .chat_session_start(vec![user_message(prompt_text)], Some(cfg1))
        .await
        .expect("first chat_session_start failed");

    // Reset the entire session/cache state, then run the SAME prompt
    // again with the SAME config. Await the async reset before dispatching
    // the rerun.
    model.reset_caches().await.expect("reset_caches failed");

    let cfg2 = chat_config_default(32);
    let r2 = model
        .chat_session_start(vec![user_message(prompt_text)], Some(cfg2))
        .await
        .expect("second chat_session_start after reset_caches failed");

    assert_eq!(
        r1.text, r2.text,
        "reset_caches did not reproduce turn-0 text byte-for-byte: \
         before={:?} after={:?}",
        r1.text, r2.text
    );
    assert_eq!(
        r1.num_tokens, r2.num_tokens,
        "reset_caches did not reproduce turn-0 num_tokens: before={} after={}",
        r1.num_tokens, r2.num_tokens
    );
}

/// Spec assertion (d): at temperature=0, the concatenated text emitted
/// by `chat_stream_session_start_for_test` matches the
/// `ChatResult.raw_text` from `chat_session_start` byte-for-byte (the
/// deltas are the verbatim stream under include_reasoning=true), and the
/// terminal chunk's parsed `text` matches the non-stream `text`. A prime
/// turn + `reset_caches` before each run pins both to an identical
/// post-reset session state.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_session_stream_matches_non_stream_byte_for_byte() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!("skipping: MLX_TEST_MOE_MODEL_PATH unset");
        return;
    };
    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    let prompt_text = "Say hi in one short word.";

    // Prime the paged prefix pool with one throwaway turn, then reset.
    // Content-addressed prefix blocks can SURVIVE `reset_caches` (only
    // the live request is released), and a prefix-HIT prefill rounds
    // bf16 differently than a cold full-prompt prefill — enough to flip
    // a greedy near-tie (observed on the lfm2 sibling test). Priming
    // pins BOTH compared runs to the same cache state so byte-for-byte
    // parity is well-defined.
    // Await the async reset before the parity pair.
    let _prime = model
        .chat_session_start(
            vec![user_message(prompt_text)],
            Some(chat_config_default(32)),
        )
        .await
        .expect("prime chat_session_start failed");
    model.reset_caches().await.expect("reset_caches failed");

    // Non-streaming: capture the full reply text. `ChatMessage` is not
    // `Clone`, so we reconstruct the identical prompt for both calls.
    let cfg_ns = chat_config_default(32);
    let non_stream_result = model
        .chat_session_start(vec![user_message(prompt_text)], Some(cfg_ns))
        .await
        .expect("non-streaming chat_session_start failed");

    // Reset so the streaming run starts from the same (post-reset,
    // prefix-warm) state as the non-streaming run above.
    model.reset_caches().await.expect("reset_caches failed");

    // Streaming: drain every non-done chunk and concatenate `chunk.text`.
    let cfg_s = chat_config_default(32);
    let (_handle, mut rx) = model
        .chat_stream_session_start_for_test(vec![user_message(prompt_text)], Some(cfg_s))
        .expect("chat_stream_session_start_for_test dispatch failed");

    let mut streamed = String::new();
    let mut saw_done = false;
    let mut terminal_text: Option<String> = None;
    while let Some(result) = rx.recv().await {
        let chunk = result.expect("stream chunk error");
        if chunk.done {
            saw_done = true;
            terminal_text = Some(chunk.text.clone());
            break;
        }
        streamed.push_str(&chunk.text);
    }
    assert!(saw_done, "stream never reached done=true");

    // With include_reasoning=true the delta chunks carry the VERBATIM byte
    // stream (reasoning included), so the correct non-stream counterpart is
    // `raw_text`, NOT the reasoning-stripped `text`. The original
    // `streamed == text` assert could never pass on a thinking trajectory
    // (the 32-token budget is spent inside `<think>`, leaving `text`
    // empty) — a defect previously masked by the old synchronous reset path.
    assert_eq!(
        streamed, non_stream_result.raw_text,
        "streamed deltas do not match non-stream raw_text byte-for-byte: \
         streamed={:?} non_stream_raw={:?}",
        streamed, non_stream_result.raw_text
    );
    // Parsed-text parity: the terminal done-chunk carries the streaming
    // run's finalized `text`; it must match the non-streaming `text`.
    assert_eq!(
        terminal_text.as_deref(),
        Some(non_stream_result.text.as_str()),
        "terminal chunk text does not match non-stream text byte-for-byte"
    );
}

/// Spec assertion (h): the streaming continue helper must reject a
/// non-empty `images` argument with a typed error prefixed by
/// `IMAGE_CHANGE_REQUIRES_SESSION_RESTART:`. This mirrors the
/// non-streaming `moe_session_continue_rejects_images_with_restart_prefix`
/// test but drains the mpsc receiver returned by the `_for_test` helper.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_MOE_MODEL_PATH pointing to a real Qwen3.5 MoE checkpoint"]
async fn moe_stream_session_continue_rejects_images_with_restart_prefix() {
    let Ok(model_path) = std::env::var("MLX_TEST_MOE_MODEL_PATH") else {
        eprintln!("skipping: MLX_TEST_MOE_MODEL_PATH unset");
        return;
    };
    let model_dir = Path::new(&model_path);
    assert!(
        model_dir.exists(),
        "MLX_TEST_MOE_MODEL_PATH does not exist: {}",
        model_path
    );

    let model = Qwen3_5MoeModel::load(model_path.clone(), None)
        .await
        .expect("failed to load Qwen3.5 MoE model");

    // Prime the session with a plain text-only start so the streaming
    // delta path has a live cache to reject against.
    let turn1_cfg = chat_config_default(32);
    let turn1_messages = vec![user_message("Say hi in one short word.")];
    let _ = model
        .chat_session_start(turn1_messages, Some(turn1_cfg))
        .await
        .expect("turn 1 chat_session_start failed");

    // Dummy image bytes — the rejection fires before any image
    // processing, so they don't need to be a valid image payload.
    let dummy_image: napi::bindgen_prelude::Uint8Array =
        napi::bindgen_prelude::Uint8Array::new(vec![0u8; 16]);
    let mut invalid_media_message = user_message("what about this");
    invalid_media_message.images = Some(vec![dummy_image]);

    let cfg = chat_config_default(32);
    let (_handle, mut rx) = model
        .chat_stream_session_continue_for_test(vec![invalid_media_message], Some(cfg))
        .expect("chat_stream_session_continue_for_test dispatch failed");

    // The first message on the stream MUST be the typed rejection error.
    let first = rx
        .recv()
        .await
        .expect("stream receiver closed without emitting any message");
    let err = first.expect_err(
        "expected an Err with IMAGE_CHANGE_REQUIRES_SESSION_RESTART prefix, got Ok chunk",
    );
    let msg = err.reason.clone();
    assert!(
        msg.starts_with("IMAGE_CHANGE_REQUIRES_SESSION_RESTART:"),
        "expected IMAGE_CHANGE_REQUIRES_SESSION_RESTART prefix, got: {msg}"
    );
}
