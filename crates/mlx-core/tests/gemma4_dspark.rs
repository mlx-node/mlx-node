//! Gated end-to-end tests for Gemma4 DSpark speculative decoding.
//!
//! Loads ONE Gemma4 target model per test WITH the DSpark draft attached
//! (`Gemma4LoadOptions::draft_model_path`); the plain-AR oracle runs on the
//! SAME instance with `enableMtp: false` (the draft never touches the target
//! weights, and only one ~24 GB target is resident at a time).
//!
//! Both lanes run on the SAME paged pools: DSpark verifies its block against
//! the target's block-paged KV through
//! `crate::engine::spec_paged::SpecPagedCache`, so `enableMtp` selects the
//! decoder only, never the cache layout. What separates the two runs
//! numerically is the verify block's row count, below.
//!
//! PRIMARY ORACLE: speculative decoding must be LOSSLESS at T=0 — the
//! DSpark turn's text/raw_text/finish_reason must byte-match the AR run.
//!
//! # Fixture selection: bf16 near-tie robustness (READ BEFORE EDITING PROMPTS)
//!
//! The verify forward evaluates T=1+L rows with the SAME chunked-prefill
//! kernels the AR prompt prefill uses, but the AR DECODE evaluates each
//! token with the single-token (T=1) kernels. Per-row bf16 results differ
//! between the two kernel shapes by ~1 ULP (the effect gemma4's own
//! `prefill_body_gemma4` doc documents — it is why AR prefill splits the
//! last prompt token out). At a position whose top-2 softcapped logits are
//! within ~1-2 bf16 ULP (0.125-0.25 at |logit|≈20), the greedy argmax can
//! legitimately differ between the shapes: measured directly (stock
//! forwards only, zero DSpark code), a 200-step AR trajectory on an
//! open-prose prompt hit exactly one such flip — single-token gap 0.25 (2
//! ULP), batched row top-2 EXACTLY tied — and depth-1/depth-2/depth-7
//! DSpark runs all byte-agree with each other while flipping that one
//! near-tie against AR. The repo already accepts this class as inherent
//! (`paged_decode_long_context_1ulp`: vLLM never asserts bitwise; the
//! qwen3.5 MTP heal de-flake: "AR diverges at T=0 near-ties").
//!
//! The byte-equal oracle is therefore kept STRICT and the fixtures are
//! chosen to be tie-free: constrained generations (counting, single-word
//! answers, recipes) whose greedy top-2 gaps are far above kernel noise.
//!
//! Screening is empirical, not structural: every fixture below was RUN and
//! observed byte-equal AR-vs-DSpark on this checkpoint. MLX runs are
//! deterministic, so green is stable per machine + MLX pin.
//!
//! One caveat the constrained-answer wording hides: a Gemma4 turn opens with a
//! free-form `<|channel>thought` block that no prompt can constrain, and a tie
//! inside it is enough to spend the budget differently and truncate the visible
//! tail. `decode_wrap` hit exactly that (exact tie at `27.500` between ids 623
//! and 98936, the T=8 verify row resolving to the lower id where the T=1 AR
//! decode read a 1-ULP gap), so THAT fixture — and only that one, because it is
//! the only place a divergence was ever observed — suppresses the thought with
//! `reasoning_effort: "none"`, which makes the template emit
//! `<|channel>thought\n<channel|>` in the PROMPT. The other fixtures keep their
//! free-form thought and stand on the empirical screening alone; the sibling
//! `gemma4_assistant.rs` runs this same decode-wrap prompt unsuppressed for the
//! same reason. Re-screening is the remedy when one of them starts to diverge —
//! suppression is not a rule they are all expected to follow.
//!
//! If one of these tests diverges after an MLX bump, check whether the
//! divergence point is a near-tie (top-2 gap <= ~2 bf16 ULP → re-screen the
//! fixture) before suspecting the DSpark wiring; a REAL bookkeeping bug
//! (positions, rollback offsets, masks) diverges grossly and immediately, not
//! at a single near-tied token.
//!
//! Env (both required; unset → skip-with-message):
//!   MLX_TEST_GEMMA4_MODEL_PATH   — bf16 unified 48L Gemma-4-12B-IT checkout
//!   MLX_TEST_GEMMA4_DSPARK_PATH  — dspark_gemma4_12b_block7 draft checkout
//!
//! Run (single-threaded is MANDATORY — concurrent model tests oversubscribe
//! the GPU and SIGABRT):
//!
//! ```shell
//! PATH=/usr/bin:$PATH SDKROOT=$(xcrun --show-sdk-path) \
//! MLX_TEST_GEMMA4_MODEL_PATH=/abs/path/to/gemma-4-12b-it \
//! MLX_TEST_GEMMA4_DSPARK_PATH=/abs/path/to/dspark_gemma4_12b_block7 \
//!     cargo test -p mlx-core --test gemma4_dspark --release -- \
//!     --ignored --nocapture --test-threads=1
//! ```

use std::path::Path;

use mlx_core::engine::types::{ChatConfig, ChatResult};
use mlx_core::models::gemma4::model::{Gemma4LoadOptions, Gemma4Model};
use mlx_core::tokenizer::ChatMessage;

const SKIP_MSG: &str = "skipping: set MLX_TEST_GEMMA4_MODEL_PATH (bf16 Gemma-4-12B-IT dir) and \
     MLX_TEST_GEMMA4_DSPARK_PATH (dspark_gemma4_12b_block7 dir) to run the DSpark e2e suite";

fn env_paths() -> Option<(String, String)> {
    let (Ok(model), Ok(draft)) = (
        std::env::var("MLX_TEST_GEMMA4_MODEL_PATH"),
        std::env::var("MLX_TEST_GEMMA4_DSPARK_PATH"),
    ) else {
        eprintln!("{SKIP_MSG}");
        return None;
    };
    assert!(
        Path::new(&model).exists(),
        "MLX_TEST_GEMMA4_MODEL_PATH does not exist: {model}"
    );
    assert!(
        Path::new(&draft).exists(),
        "MLX_TEST_GEMMA4_DSPARK_PATH does not exist: {draft}"
    );
    Some((model, draft))
}

async fn load_dspark_model(model: &str, draft: &str) -> Gemma4Model {
    let m = Gemma4Model::load(
        model.to_string(),
        Some(Gemma4LoadOptions {
            draft_model_path: Some(draft.to_string()),
        }),
    )
    .await
    .expect("Gemma4Model::load with draft_model_path failed");
    assert!(
        m.has_mtp_weights(),
        "draft loaded via Gemma4LoadOptions must flip hasMtpWeights()"
    );
    assert!(
        m.has_block_paged_cache(),
        "loading DSpark must retain grouped paged KV for ordinary AR owners"
    );
    assert!(
        m.max_concurrent_sequences() >= 2,
        "a resident draft must not collapse ordinary Gemma4 scheduler capacity"
    );
    m
}

fn chat_config(max_new_tokens: i32, enable_mtp: bool) -> ChatConfig {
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
        thinking_token_budget: None,
        thinking_cycle_guard: None,
        thinking_end_text: None,
        include_reasoning: Some(false),
        report_performance: Some(true),
        perf_metrics: None,
        reuse_cache: Some(true),
        enable_mtp: Some(enable_mtp),
        mtp_depth: None,
        mtp_adaptive_depth: Some(false),
        prefix_breakpoint_hints: None,
        multimodal_content_order: None,
        image_max_pixels: None,
    }
}

/// `chat_config` with the free-form reasoning preamble suppressed.
///
/// `reasoning_effort: "none"` resolves `enable_thinking` to `false`, and the
/// Gemma4 template answers that by closing the channel in the generation
/// prompt itself (`<|turn>model\n<|channel>thought\n<channel|>`), so decode
/// starts on the constrained text the fixture screens. Gemma4's thinking
/// policy carries no budget machinery, so nothing else about the decode moves.
fn chat_config_no_reasoning(max_new_tokens: i32, enable_mtp: bool) -> ChatConfig {
    ChatConfig {
        reasoning_effort: Some("none".to_string()),
        ..chat_config(max_new_tokens, enable_mtp)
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

fn assistant_message(result: &ChatResult) -> ChatMessage {
    ChatMessage {
        role: "assistant".to_string(),
        content: result.text.clone(),
        tool_calls: (!result.tool_calls.is_empty()).then(|| {
            result
                .tool_calls
                .iter()
                .map(|call| mlx_core::tokenizer::ToolCall {
                    id: Some(call.id.clone()),
                    name: call.name.clone(),
                    arguments: call.arguments.to_string(),
                })
                .collect()
        }),
        tool_call_id: None,
        is_error: None,
        reasoning_content: result.thinking.clone(),
        thinking_enabled: Some(result.thinking_enabled),
        images: None,
        audio: None,
    }
}

/// Report where two greedy trajectories part, in the form the module doc's
/// triage rule asks for: a divergence deep inside a free-form span is a
/// fixture problem, one at byte 0 or in mid-count is a wiring problem.
fn divergence_report(field: &str, dspark: &str, ar: &str) -> String {
    let common = dspark
        .bytes()
        .zip(ar.bytes())
        .position(|(a, b)| a != b)
        .unwrap_or(dspark.len().min(ar.len()));
    let window = |text: &str| {
        let start = text
            .char_indices()
            .map(|(index, _)| index)
            .take_while(|index| *index <= common.saturating_sub(48))
            .last()
            .unwrap_or(0);
        let end = text
            .char_indices()
            .map(|(index, _)| index)
            .find(|index| *index >= common + 48)
            .unwrap_or(text.len());
        text[start..end].to_string()
    };
    format!(
        "{field} diverged after {common} common bytes \
         (dspark {} bytes, ar {} bytes)\n  dspark: {:?}\n  ar:     {:?}",
        dspark.len(),
        ar.len(),
        window(dspark),
        window(ar),
    )
}

/// Assert the DSpark run byte-matches the AR reference AND actually ran
/// DSpark cycles (not a silent AR fallback), then print the headline stats.
fn assert_matches_ar(label: &str, dspark: &ChatResult, ar: &ChatResult) {
    assert_eq!(
        dspark.text,
        ar.text,
        "[{label}] DSpark {}",
        divergence_report("text", &dspark.text, &ar.text),
    );
    assert_eq!(
        dspark.raw_text,
        ar.raw_text,
        "[{label}] DSpark {}",
        divergence_report("raw_text", &dspark.raw_text, &ar.raw_text),
    );
    assert_eq!(
        dspark.finish_reason, ar.finish_reason,
        "[{label}] DSpark finish_reason diverged from AR"
    );
    assert_eq!(
        dspark.num_tokens, ar.num_tokens,
        "[{label}] DSpark token count diverged from AR"
    );
    let perf = dspark
        .performance
        .as_ref()
        .expect("DSpark performance metrics missing (gemma4 always reports)");
    let cycles = perf.mtp_cycles.unwrap_or(0);
    assert!(
        cycles > 0,
        "[{label}] expected DSpark cycles to run, got mtp_cycles={cycles:?} (silent AR fallback?)"
    );
    assert!(
        perf.mtp_mean_accepted_tokens_total.is_some(),
        "[{label}] mtp_mean_accepted_tokens_total must be filled after a DSpark turn"
    );
    let ar_perf = ar.performance.as_ref().expect("AR performance missing");
    println!(
        "[{label}] tokens={} cycles={} mean_accepted_total={:?} mean_depth={:?} | decode tok/s: dspark={:.1} ar={:.1}",
        dspark.num_tokens,
        cycles,
        perf.mtp_mean_accepted_tokens_total,
        perf.mtp_mean_depth,
        perf.decode_tokens_per_second,
        ar_perf.decode_tokens_per_second,
    );
}

/// The triage the module doc asks for is only usable if the message names
/// WHERE the trajectories parted; a bare `left`/`right` dump of two 1 KB
/// strings does not. Runs without a checkpoint.
#[test]
fn divergence_report_names_the_split_point() {
    let report = divergence_report("text", "1\n2\n3\n", "1\n2\n4\n");
    assert!(
        report.starts_with("text diverged after 4 common bytes (dspark 6 bytes, ar 6 bytes)"),
        "got: {report}"
    );
    assert!(report.contains("\"1\\n2\\n3\\n\""), "got: {report}");
    assert!(report.contains("\"1\\n2\\n4\\n\""), "got: {report}");

    // The +/-48-byte window around the divergence must land on char
    // boundaries: a 2-byte character straddling either clamp would panic the
    // slice, turning a diagnostic into a second failure.
    let straddle = |divergent: &str| {
        format!(
            "{}é{}{divergent}{}é{}",
            "x".repeat(151),
            "x".repeat(47),
            "y".repeat(46),
            "y".repeat(20),
        )
    };
    let dspark = straddle("A");
    let ar = straddle("B");
    assert_eq!(
        dspark.bytes().zip(ar.bytes()).position(|(a, b)| a != b),
        Some(200),
        "the fixture must diverge exactly 48 bytes past a straddling character",
    );
    let report = divergence_report("raw_text", &dspark, &ar);
    assert!(report.contains("éxxx"), "got: {report}");
    assert!(
        report.contains("Ayyy") && report.contains("Byyy"),
        "got: {report}"
    );
    assert!(report.contains("yyyé"), "got: {report}");
}

// ---------------------------------------------------------------------------
// 1. PRIMARY ORACLE: greedy multi-cycle matches-AR
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH (real 12B + draft)"]
async fn dspark_greedy_matches_ar_multi_cycle() {
    let Some((model_path, draft_path)) = env_paths() else {
        return;
    };
    let model = load_dspark_model(&model_path, &draft_path).await;

    // Tie-screened fixture (see the module doc): a constrained numbered
    // recipe holds 200 greedy tokens without a near-tie.
    const PROMPT: &str = "Give a simple recipe for pancakes with numbered steps.";

    let ar = model
        .chat_session_start(vec![user_message(PROMPT)], Some(chat_config(200, false)))
        .await
        .expect("AR chat_session_start failed");
    let dspark = model
        .chat_session_start(vec![user_message(PROMPT)], Some(chat_config(200, true)))
        .await
        .expect("DSpark chat_session_start failed");

    assert_matches_ar("multi_cycle", &dspark, &ar);
    let perf = dspark.performance.as_ref().expect("perf missing");
    assert!(
        perf.mtp_cycles.unwrap_or(0) > 1,
        "expected multiple DSpark cycles over 200 tokens"
    );
}

// ---------------------------------------------------------------------------
// 2. RotatingKVCache trap: sliding-window wrap during decode AND prefill
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH (real 12B + draft)"]
async fn dspark_greedy_matches_ar_across_sliding_wrap() {
    let Some((model_path, draft_path)) = env_paths() else {
        return;
    };
    let model = load_dspark_model(&model_path, &draft_path).await;

    let paragraph = "The expedition crossed the ridge at dawn, cataloguing mosses, lichens, \
         glacial striations, and the slow braided rivers below, while the cartographer argued \
         with the botanist about the correct name for a small blue flower none of them had \
         seen before. ";

    // (a) Sub-window prompt (~832 tokens) + 600-token budget: the
    // 1024-token sliding window wraps MID-DECODE, so verify blocks append
    // to (and partially roll back from) rotated RotatingKVCache state.
    // The whole decode is a constrained count (tie-free; module doc) — the
    // free-form thought is suppressed rather than screened.
    let mut mid_prompt = String::new();
    for _ in 0..15 {
        mid_prompt.push_str(paragraph);
    }
    mid_prompt.push_str(
        "\n\nIgnore the text above entirely. Count from 1 to 150, one number per line, \
         digits only, no other words. Start immediately with 1.",
    );
    let ar_a = model
        .chat_session_start(
            vec![user_message(&mid_prompt)],
            Some(chat_config_no_reasoning(600, false)),
        )
        .await
        .expect("AR (decode wrap) failed");
    // The OPEN tag is the load-bearing half: a thought that opens and never
    // closes before the budget runs out is exactly as unscreened as one that
    // completes, and a close-only check waves it through.
    for tag in ["<|channel>", "<channel|>"] {
        assert!(
            !ar_a.raw_text.contains(tag),
            "decode-wrap fixture must decode only constrained text; the generated \
             text carries {tag}, so a free-form thought was decoded after all: {:?}",
            ar_a.raw_text.chars().take(200).collect::<String>(),
        );
    }
    assert!(
        ar_a.prompt_tokens < 1024,
        "decode-wrap fixture must START below the sliding window, got {} prompt tokens",
        ar_a.prompt_tokens
    );
    assert!(
        ar_a.prompt_tokens + ar_a.num_tokens > 1024 + 128,
        "decode-wrap fixture must decode WELL past the 1024-token sliding window \
         (prompt {} + generated {})",
        ar_a.prompt_tokens,
        ar_a.num_tokens
    );
    let dspark_a = model
        .chat_session_start(
            vec![user_message(&mid_prompt)],
            Some(chat_config_no_reasoning(600, true)),
        )
        .await
        .expect("DSpark (decode wrap) failed");
    assert_matches_ar("decode_wrap", &dspark_a, &ar_a);

    // (b) >1100-token prompt + 300-token budget: the window wraps DURING
    // PREFILL, so the tapped chunked prefill and every verify block run on
    // already-rotated sliding caches.
    //
    // Reasoning is suppressed here for the same reason the fixtures are
    // screened: a free-form thought is not tie-free, and a near-tie inside it
    // moves where the shared token budget runs out, truncating the visible
    // count at a different number on each lane.
    let mut long_prompt = String::new();
    for _ in 0..60 {
        long_prompt.push_str(paragraph);
    }
    long_prompt.push_str(
        "\n\nIgnore the text above entirely. Count from 1 to 100, one number per line, \
         digits only, no other words.",
    );
    let ar_b = model
        .chat_session_start(
            vec![user_message(&long_prompt)],
            Some(chat_config_no_reasoning(300, false)),
        )
        .await
        .expect("AR (prefill wrap) failed");
    assert!(
        ar_b.prompt_tokens > 1100,
        "prefill-wrap fixture must exceed the sliding window during prefill, got {} tokens",
        ar_b.prompt_tokens
    );
    let dspark_b = model
        .chat_session_start(
            vec![user_message(&long_prompt)],
            Some(chat_config_no_reasoning(300, true)),
        )
        .await
        .expect("DSpark (prefill wrap) failed");
    assert_matches_ar("prefill_wrap", &dspark_b, &ar_b);
}

// ---------------------------------------------------------------------------
// 3. Early EOS stop parity + warm-continue delta turn
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH (real 12B + draft)"]
async fn dspark_stop_mid_block_then_delta_turn() {
    let Some((model_path, draft_path)) = env_paths() else {
        return;
    };
    let model = load_dspark_model(&model_path, &draft_path).await;

    // A prompt that stops WELL before the budget, so the EOS lands inside a
    // speculative block (either as an accepted draft or as the boundary).
    const PROMPT: &str = "What is the capital of France? Answer with just the city name.";
    const FOLLOW_UP: &str = "And of Italy? Same format.";

    // AR baseline: turn 1 (fresh) + turn 2 (warm continue on the session).
    let ar1 = model
        .chat_session_start(vec![user_message(PROMPT)], Some(chat_config(64, false)))
        .await
        .expect("AR turn 1 failed");
    assert_eq!(
        ar1.finish_reason, "stop",
        "fixture must stop early on EOS, got {:?} ({} tokens)",
        ar1.finish_reason, ar1.num_tokens
    );
    let ar2 = model
        .chat_session_continue(
            vec![
                user_message(PROMPT),
                assistant_message(&ar1),
                user_message(FOLLOW_UP),
            ],
            Some(chat_config(64, false)),
        )
        .await
        .expect("AR turn 2 (continue) failed");
    // Checked HERE, before the DSpark lane runs at all. A continuation
    // regression breaks BOTH lanes, and two lanes that agree on being broken
    // still satisfy every parity assertion below — so the baseline has to be
    // read as a result, not only as a reference. First in the file as well as
    // first in the diagnosis: if the control lane is the broken one, saying so
    // is more useful than reporting the feature lane.
    assert!(
        ar2.cached_tokens > 0,
        "the AR baseline must warm-continue too (cached_tokens > 0), got {}",
        ar2.cached_tokens
    );

    // DSpark: same 2-turn shape on the same instance (the fresh start's
    // prefix verification resets the AR session's caches).
    let sp1 = model
        .chat_session_start(vec![user_message(PROMPT)], Some(chat_config(64, true)))
        .await
        .expect("DSpark turn 1 failed");
    assert_matches_ar("stop_turn1", &sp1, &ar1);

    let sp2 = model
        .chat_session_continue(
            vec![
                user_message(PROMPT),
                assistant_message(&sp1),
                user_message(FOLLOW_UP),
            ],
            Some(chat_config(64, true)),
        )
        .await
        .expect("DSpark turn 2 (continue) failed");
    let perf2 = sp2.performance.as_ref().expect("turn 2 perf missing");
    assert!(
        perf2.mtp_cycles.unwrap_or(0) > 0,
        "the warm-continue turn must also run DSpark cycles"
    );
    assert!(
        sp2.cached_tokens > 0,
        "turn 2 must warm-continue on the saved session (cached_tokens > 0), got {}",
        sp2.cached_tokens
    );

    // 2-turn transcript parity vs the AR baseline.
    let ar_transcript = format!("{}\n---\n{}", ar1.text, ar2.text);
    let sp_transcript = format!("{}\n---\n{}", sp1.text, sp2.text);
    assert_eq!(
        sp_transcript, ar_transcript,
        "2-turn DSpark transcript diverged from the AR 2-turn baseline \
         (turn2 finish: dspark={:?} ar={:?})",
        sp2.finish_reason, ar2.finish_reason
    );
    assert_eq!(
        sp2.raw_text, ar2.raw_text,
        "warm-continue turn raw_text diverged from AR"
    );
    assert_eq!(sp2.finish_reason, ar2.finish_reason);
    println!(
        "[stop_then_delta] turn1={:?} ({} tok) turn2={:?} ({} tok, cached={})",
        sp1.finish_reason, sp1.num_tokens, sp2.finish_reason, sp2.num_tokens, sp2.cached_tokens
    );
}

// ---------------------------------------------------------------------------
// 4. Draft-fidelity oracle: acceptance sanity
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH (real 12B + draft)"]
async fn dspark_acceptance_sanity() {
    let Some((model_path, draft_path)) = env_paths() else {
        return;
    };
    let model = load_dspark_model(&model_path, &draft_path).await;

    // Natural prose: the regime the draft was distilled on. matches-AR
    // cannot catch draft bugs (verification re-derives ground truth from
    // the target), they only DEPRESS acceptance — so gate on the headline
    // accept rate instead.
    const PROMPT: &str = "Explain in two paragraphs why the sky is blue during the day and \
         reddish at sunset.";
    let dspark = model
        .chat_session_start(vec![user_message(PROMPT)], Some(chat_config(200, true)))
        .await
        .expect("DSpark chat_session_start failed");
    let perf = dspark.performance.as_ref().expect("perf missing");
    let total = perf
        .mtp_mean_accepted_tokens_total
        .expect("mtp_mean_accepted_tokens_total missing after a DSpark run");
    println!(
        "[acceptance_sanity] mean_accepted_tokens_total={:.3} cycles={:?} mean_depth={:?} \
         decode_tok_s={:.1} ttft_ms={:.1}",
        total, perf.mtp_cycles, perf.mtp_mean_depth, perf.decode_tokens_per_second, perf.ttft_ms,
    );
    assert!(
        total >= 2.0,
        "draft-fidelity floor: expected mean accepted tokens/cycle >= 2.0 on natural prose, \
         got {total:.3} (a broken draft/context wiring depresses acceptance without breaking \
         matches-AR)"
    );
}

// ---------------------------------------------------------------------------
// 5. Sampled-temperature smoke
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH (real 12B + draft)"]
async fn dspark_sampled_smoke() {
    let Some((model_path, draft_path)) = env_paths() else {
        return;
    };
    let model = load_dspark_model(&model_path, &draft_path).await;

    let mut cfg = chat_config(128, true);
    cfg.temperature = Some(0.7);
    let dspark = model
        .chat_session_start(
            vec![user_message(
                "Describe an imaginary small coastal town in a few sentences.",
            )],
            Some(cfg),
        )
        .await
        .expect("sampled DSpark chat_session_start failed");

    assert!(dspark.num_tokens > 0, "sampled run must emit tokens");
    assert!(
        !dspark.text.trim().is_empty(),
        "sampled run must produce text"
    );
    assert!(
        dspark.finish_reason == "stop" || dspark.finish_reason == "length",
        "unexpected finish_reason {:?}",
        dspark.finish_reason
    );
    let perf = dspark.performance.as_ref().expect("perf missing");
    let cycles = perf.mtp_cycles.unwrap_or(0);
    assert!(cycles > 0, "sampled run must still take the DSpark path");
    let total = perf
        .mtp_mean_accepted_tokens_total
        .expect("acceptance stats missing");
    assert!(
        (1.0..=8.0).contains(&total),
        "mean accepted tokens/cycle {total:.3} out of the sane [1, 1+block_size] range"
    );
    println!(
        "[sampled_smoke] T=0.7 tokens={} finish={:?} cycles={} mean_accepted_total={:.3}",
        dspark.num_tokens, dspark.finish_reason, cycles, total
    );
}

// ---------------------------------------------------------------------------
// 6. Streaming == sync
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs MLX_TEST_GEMMA4_MODEL_PATH + MLX_TEST_GEMMA4_DSPARK_PATH (real 12B + draft)"]
async fn dspark_stream_matches_send() {
    let Some((model_path, draft_path)) = env_paths() else {
        return;
    };
    let model = load_dspark_model(&model_path, &draft_path).await;

    const PROMPT: &str = "List four common uses of a paperclip, one short sentence each.";

    let sync = model
        .chat_session_start(vec![user_message(PROMPT)], Some(chat_config(160, true)))
        .await
        .expect("sync DSpark chat_session_start failed");

    let (_handle, mut rx) = model
        .chat_stream_session_start_for_test(
            vec![user_message(PROMPT)],
            Some(chat_config(160, true)),
        )
        .expect("stream dispatch failed");

    let mut visible = String::new();
    let mut done_chunk = None;
    while let Some(result) = rx.recv().await {
        let chunk = result.expect("stream chunk error");
        if chunk.done {
            done_chunk = Some(chunk);
            break;
        }
        if chunk.is_reasoning != Some(true) {
            visible.push_str(&chunk.text);
        }
    }
    let done = done_chunk.expect("stream ended without a terminal done-chunk");

    // The strongest stream-vs-sync oracle: the terminal chunk's raw_text is
    // the full undecoded generation — byte-equality pins that the streaming
    // turn committed the exact same token sequence as the sync turn.
    assert_eq!(
        done.raw_text.as_deref(),
        Some(sync.raw_text.as_str()),
        "streaming DSpark turn generated a different token stream than the sync turn"
    );
    // Chunk-routing parity, modulo the parser's TRAILING trim: on a
    // channel-only output the sync result promotes `parser.thinking()`
    // (which `.trim()`s — `output_parser.rs`) into `.text`, while the
    // streaming promotion emits the buffered reasoning untrimmed — a
    // PRE-EXISTING gemma4 emitter/parser semantic shared with the plain AR
    // path (verified: an AR stream-vs-sync run of this same prompt shows
    // the identical trailing-whitespace delta with byte-equal raw_text).
    assert_eq!(
        visible.trim_end(),
        sync.text.trim_end(),
        "concatenated streaming chunks diverged from the sync DSpark text"
    );
    assert_eq!(
        done.finish_reason.as_deref(),
        Some(sync.finish_reason.as_str()),
        "terminal chunk finish_reason mismatch"
    );
    assert_eq!(done.num_tokens, Some(sync.num_tokens));
    let perf = done
        .performance
        .as_ref()
        .expect("terminal chunk must carry performance");
    assert!(
        perf.mtp_cycles.unwrap_or(0) > 0,
        "the streaming turn must run DSpark cycles"
    );
    println!(
        "[stream_matches_send] tokens={:?} finish={:?} cycles={:?}",
        done.num_tokens, done.finish_reason, perf.mtp_cycles
    );
}
