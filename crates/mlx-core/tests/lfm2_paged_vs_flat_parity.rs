#![cfg(target_os = "macos")]

//! Real-weights paged-vs-flat numerical-equivalence gate for LFM2.
//!
//! LFM2 is the second of the two models with full forward dispatch wired
//! through `forward_paged_adapter`; Qwen3 is the other (see
//! `qwen3_paged_vs_flat_parity.rs`). LFM2's hybrid architecture — 10 conv
//! layers + 6 full_attention layers — means only the attention layers
//! route through the adapter; conv layers stay on `Lfm2LayerCache::Conv`.
//! Greedy parity over real weights is the gate that proves the per-layer
//! routing logic agrees with the flat path on the attention layers
//! without disturbing conv state on the others.
//!
//! The test mirrors `qwen3_paged_vs_flat_parity.rs` test cases (a) and
//! (c). The standalone logit-max-abs-diff variant (test b in the spec) is
//! intentionally skipped for LFM2 — its hybrid arch makes per-layer logit
//! comparison harder, and greedy parity already catches the same class of
//! regressions. The Qwen3 file's docstring covers the spec deviation.
//!
//! Gated on `MLX_TEST_MODEL_PATH` so a plain `cargo test --ignored`
//! without the env var still passes (the early-return short-circuits the
//! body before any model load).
//!
//! Run locally with:
//!
//! ```shell
//! MLX_TEST_MODEL_PATH=./.cache/models/lfm2.5-1.2b-thinking-mlx \
//!     cargo test -p mlx-core --test lfm2_paged_vs_flat_parity \
//!     -- --ignored --nocapture
//! ```

use std::fs;
use std::path::{Path, PathBuf};

use mlx_core::engine::types::{ChatConfig, ChatResult};
use mlx_core::models::lfm2::model::Lfm2Model;
use mlx_core::tokenizer::ChatMessage;

// ---------------------------------------------------------------------------
// Test fixture helpers (mirrors qwen3_paged_vs_flat_parity.rs)
// ---------------------------------------------------------------------------

/// Copy the source LFM2 checkpoint directory into a fresh tempdir under
/// the workspace `target/` and optionally patch `config.json` to enable
/// the block-paged adapter.
fn clone_model_dir(src: &Path, suffix: &str, use_block_paged: bool) -> Result<PathBuf, String> {
    let pid = std::process::id();
    let workspace_target = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let manifest = std::env::var("CARGO_MANIFEST_DIR")
                .expect("CARGO_MANIFEST_DIR must be set when running cargo test");
            let mut p = PathBuf::from(manifest);
            p.pop();
            p.pop();
            p.join("target")
        });

    let dst = workspace_target.join(format!("paged-parity-{pid}-{suffix}"));
    if dst.exists() {
        let _ = fs::remove_dir_all(&dst);
    }
    fs::create_dir_all(&dst).map_err(|e| format!("create_dir_all({}): {e}", dst.display()))?;

    // Symlink large weight files instead of copying them; only config.json
    // is mutated per-clone. Avoids OOM on disk for multi-GB checkpoints.
    let read_dir = fs::read_dir(src).map_err(|e| format!("read_dir({}): {e}", src.display()))?;
    for entry in read_dir {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_file() {
            let name = entry.file_name();
            if name == "config.json" {
                fs::copy(&from, &to)
                    .map_err(|e| format!("copy({} -> {}): {e}", from.display(), to.display()))?;
            } else {
                std::os::unix::fs::symlink(&from, &to)
                    .map_err(|e| format!("symlink({} -> {}): {e}", from.display(), to.display()))?;
            }
        }
    }

    // Always write `use_block_paged_cache` explicitly (in BOTH branches).
    // Without this the flat clone
    // (`use_block_paged == false`) would leave the bf16 source config — which
    // OMITS the key — untouched, and `Lfm2Inner::new`'s `unwrap_or(true)`
    // would silently load the PAGED path. That made the parity tests compare
    // paged-vs-paged and miss flat-path regressions. Pinning the flag forces
    // the flat clone onto the genuine flat path (`Some(false)`).
    let cfg_path = dst.join("config.json");
    let raw = fs::read_to_string(&cfg_path)
        .map_err(|e| format!("read config.json: {e} (path={})", cfg_path.display()))?;
    let mut cfg: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("parse config.json: {e} (path={})", cfg_path.display()))?;
    cfg["use_block_paged_cache"] = serde_json::Value::Bool(use_block_paged);
    if use_block_paged {
        // 256 MB pool + 16-token blocks: enough to hold the test's tiny
        // prompts × all attention layers in LFM2-1.2B (head_dim=128,
        // kv_heads varies by layer kind). The adapter only allocates
        // capacity for `full_attention` layers, so the budget is tighter
        // than Qwen3's at the same MB.
        cfg["paged_cache_memory_mb"] = serde_json::Value::from(256u32);
        cfg["paged_block_size"] = serde_json::Value::from(16u32);
    }
    let pretty =
        serde_json::to_string_pretty(&cfg).map_err(|e| format!("serialize config.json: {e}"))?;
    fs::write(&cfg_path, pretty)
        .map_err(|e| format!("write config.json: {e} (path={})", cfg_path.display()))?;

    Ok(dst)
}

fn parity_chat_config(max_new_tokens: i32) -> ChatConfig {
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
        repetition_penalty: Some(1.0),
        repetition_context_size: None,
        presence_penalty: Some(0.0),
        presence_context_size: None,
        frequency_penalty: Some(0.0),
        frequency_context_size: None,
        max_consecutive_tokens: None,
        max_ngram_repeats: None,
        ngram_size: None,
        tools: None,
        reasoning_effort: None,
        thinking_token_budget: Some(32),
        thinking_cycle_guard: None,
        thinking_end_text: None,
        include_reasoning: Some(true),
        report_performance: Some(false),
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

fn assistant_message(result: &ChatResult) -> ChatMessage {
    ChatMessage {
        role: "assistant".to_string(),
        // LFM2's checkpoint template reads the complete historical
        // `<think>...</think>` block from `content` and ignores the
        // structured `reasoning_content` field used by Qwen/Gemma. Preserve
        // the exact generated bytes so the next full-history render strictly
        // extends the live cache.
        content: result.raw_text.clone(),
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: Some(result.thinking_enabled),
        images: None,
        audio: None,
    }
}

/// Budget-FORCE config used to leave a LIVE partial-block prefix `prompt+[g_0]`
/// for the warm-continue parity test: `thinking_token_budget = Some(0)` arms the
/// `ReasoningTracker` to force `</think>` on the first decode step, and
/// `max_new_tokens = 2` makes that forced token the FINAL token (a 2-token
/// LENGTH exit). `reuse_cache = Some(true)` makes the turn finalize KEEP-LIVE so
/// the partial block survives into turn 2; `include_reasoning = Some(true)`
/// keeps `raw_text` the verbatim decode so echoing it back round-trips
/// token-exact (turn-2's prompt strict-extends the persisted history).
fn budget_force_chat_config(max_new_tokens: i32) -> ChatConfig {
    ChatConfig {
        cache_salt: None,
        cache_owner_id: None,
        cache_root_owner_id: None,
        thinking_token_budget: Some(0),
        include_reasoning: Some(true),
        reuse_cache: Some(true),
        ..parity_chat_config(max_new_tokens)
    }
}

fn parity_prompts() -> [&'static str; 4] {
    [
        "Say hi in one short word.",
        "What is 2 + 3? Answer with just the number.",
        "Name a primary color.",
        "Complete: the sky is",
    ]
}

fn resolve_source_model() -> Option<PathBuf> {
    let Ok(model_path) = std::env::var("MLX_TEST_MODEL_PATH") else {
        eprintln!(
            "skipping: MLX_TEST_MODEL_PATH unset (point it at e.g. \
             ./.cache/models/lfm2.5-1.2b-thinking-mlx)"
        );
        return None;
    };
    let p = PathBuf::from(&model_path);
    if !p.exists() {
        eprintln!(
            "skipping: MLX_TEST_MODEL_PATH does not exist: {}",
            p.display()
        );
        return None;
    }
    Some(p)
}

/// Element-wise budget for comparing two BF16 logit vectors computed by
/// different kernel stacks (flat fused SDPA vs paged pool attention) from the
/// same inputs. Mirrors `crates/mlx-core/src/test_support.rs::bf16_scaled_tolerance`:
/// `ulps / 128.0` is `ulps` BF16 grid steps (`2^-7`) anchored to the reference
/// vector's `max_abs` scale, with `floor` guarding near-zero vectors.
fn bf16_scaled_tolerance(scale: f32, ulps: f32, floor: f32) -> f32 {
    floor.max(scale.abs() * ulps / 128.0)
}

/// Return `(top1_idx, top1_val, top2_idx, top2_val)` for a slice of at least 2
/// finite logits.
fn top_two(values: &[f32]) -> (usize, f32, usize, f32) {
    assert!(
        values.len() >= 2,
        "top_two requires at least 2 elements (got {})",
        values.len()
    );
    let mut top1_idx = 0usize;
    let mut top1_val = f32::NEG_INFINITY;
    let mut top2_idx = 0usize;
    let mut top2_val = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > top1_val {
            top2_idx = top1_idx;
            top2_val = top1_val;
            top1_idx = i;
            top1_val = v;
        } else if v > top2_val {
            top2_idx = i;
            top2_val = v;
        }
    }
    (top1_idx, top1_val, top2_idx, top2_val)
}

/// Compare every logit in `candidate` against `reference` within 3 BF16 grid
/// steps of the reference scale (`bf16_scaled_tolerance(scale, 3.0, 5e-3)`).
///
/// Mirrors `crates/mlx-core/src/models/qwen3/model.rs::assert_logits_parity`:
/// every single element must be finite and within `tol`, catching any carried
/// conv-state or KV drift across all 65,536 vocab entries regardless of whether
/// the top-1 token flips. Enforces `cand_top1 == ref_top1` whenever the
/// reference top-2 margin exceeds `2 * tol`, and logs benign near-tie flips
/// that sit inside the `2 * tol` BF16 rounding band.
fn assert_logits_parity(label: &str, reference: &[f32], candidate: &[f32]) -> f32 {
    assert!(
        reference.len() >= 2,
        "{label}: logit vector must have at least 2 elements (got {})",
        reference.len()
    );
    assert_eq!(
        reference.len(),
        candidate.len(),
        "{label}: logit vector length mismatch (ref={} cand={})",
        reference.len(),
        candidate.len()
    );
    for (i, &a) in reference.iter().enumerate() {
        assert!(
            a.is_finite(),
            "{label}: reference logits[{i}] not finite: {a}"
        );
    }
    let scale = reference.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let tol = bf16_scaled_tolerance(scale, 3.0, 5e-3);
    let mut max_abs_diff = 0.0f32;
    let mut max_diff_idx = 0usize;
    for (i, (&a, &b)) in reference.iter().zip(candidate.iter()).enumerate() {
        assert!(
            b.is_finite(),
            "{label}: candidate logits[{i}] not finite: {b}"
        );
        let abs_diff = (a - b).abs();
        if abs_diff > max_abs_diff {
            max_abs_diff = abs_diff;
            max_diff_idx = i;
        }
    }
    assert!(
        max_abs_diff <= tol,
        "{label}: logits diverge at index {max_diff_idx}: reference={}, candidate={}, \
         max_abs_diff={max_abs_diff} > tol={tol} (3 bf16 grid steps of reference scale={scale})",
        reference[max_diff_idx],
        candidate[max_diff_idx],
    );

    let steps = |v: f32| if scale > 0.0 { v * 128.0 / scale } else { 0.0 };
    let (ref_top1, ref_top1_val, _ref_top2, ref_top2_val) = top_two(reference);
    let (cand_top1, _cand_top1_val, _, _) = top_two(candidate);
    let ref_gap = ref_top1_val - ref_top2_val;
    eprintln!(
        "{label}: max_abs_diff={max_abs_diff:.6} (at idx={max_diff_idx}, {:.3} bf16 grid steps of \
         scale={scale:.4}), tol={tol:.6} over {} elements; ref_top1={ref_top1} cand_top1={cand_top1} \
         ref_gap={ref_gap:.6} ({:.3} grid steps)",
        steps(max_abs_diff),
        reference.len(),
        steps(ref_gap),
    );

    if ref_gap > 2.0 * tol {
        assert_eq!(
            cand_top1, ref_top1,
            "{label}: argmax mismatch outside near-tie band (ref_top1={ref_top1}, \
             cand_top1={cand_top1}, ref_gap={ref_gap:.6}, tol={tol:.6})",
        );
    } else if cand_top1 != ref_top1 {
        eprintln!(
            "{label}: argmax flip ({ref_top1} -> {cand_top1}) sits inside the 2 * tol ({:.6}) \
             BF16 near-tie band (ref_gap={ref_gap:.6}), while all {} logits are within \
             tol={tol:.6}",
            2.0 * tol,
            reference.len(),
        );
    }
    tol
}

/// Verify that each arm actually committed a greedy maximum of its own decode
/// logits and that any cross-arm difference sits strictly inside the reference
/// `2 * tol` BF16 near-tie band. Catches post-forward sampling/eval corruption
/// (such as emitting `<|pad|>` token 0) even when pre-sample logits match.
fn assert_committed_greedy_token_parity(
    label: &str,
    reference: &[f32],
    candidate: &[f32],
    ref_committed: u32,
    cand_committed: u32,
    tol: f32,
) {
    let ref_idx = ref_committed as usize;
    let cand_idx = cand_committed as usize;
    assert!(
        ref_idx < reference.len(),
        "{label}: reference committed token {ref_committed} out of vocab bounds ({})",
        reference.len(),
    );
    assert!(
        cand_idx < candidate.len(),
        "{label}: candidate committed token {cand_committed} out of vocab bounds ({})",
        candidate.len(),
    );
    let (_, ref_top1_val, _, _) = top_two(reference);
    let (_, cand_top1_val, _, _) = top_two(candidate);
    assert!(
        reference[ref_idx] == ref_top1_val,
        "{label}: reference committed token {ref_committed} (logit={}) is not a greedy maximum \
         of reference logits (max={ref_top1_val})",
        reference[ref_idx],
    );
    assert!(
        candidate[cand_idx] == cand_top1_val,
        "{label}: candidate committed token {cand_committed} (logit={}) is not a greedy maximum \
         of candidate logits (max={cand_top1_val})",
        candidate[cand_idx],
    );
    let ref_drop = ref_top1_val - reference[cand_idx];
    assert!(
        ref_drop <= 2.0 * tol,
        "{label}: candidate committed token {cand_committed} sits outside reference 2 * tol \
         ({:.6}) near-tie band (ref_top1_val={ref_top1_val}, ref[cand]={:.6}, drop={ref_drop:.6})",
        2.0 * tol,
        reference[cand_idx],
    );
}

#[test]
fn bf16_scaled_tolerance_respects_floor_and_grid_steps() {
    assert!((bf16_scaled_tolerance(0.0, 3.0, 5e-3) - 5e-3).abs() < 1e-7);
    assert!((bf16_scaled_tolerance(0.1, 3.0, 5e-3) - 5e-3).abs() < 1e-7);
    // scale = 16.0 => 3 * 16 / 128 = 0.375
    assert!((bf16_scaled_tolerance(16.0, 3.0, 5e-3) - 0.375).abs() < 1e-7);
    assert!((bf16_scaled_tolerance(-16.0, 3.0, 5e-3) - 0.375).abs() < 1e-7);
}

#[test]
fn assert_logits_parity_accepts_in_budget_diffs_and_near_tie_flips() {
    // scale = 16.0 => tol = 0.375, 2 * tol = 0.750.
    let reference = [16.0f32, 12.0, -4.0, 1.0];
    let candidate = [15.75f32, 12.25, -4.3, 1.1];
    assert_logits_parity("wide-margin", &reference, &candidate);

    // Near-tie gap = 0.250 <= 2 * tol (0.750): identical vectors AND a benign
    // near-tie flip both pass while every logit stays within tol=0.375.
    let tied_ref = [16.0f32, 15.75, 2.0, -1.0];
    assert_logits_parity("identical-narrow-gap", &tied_ref, &tied_ref);
    let tied_cand = [15.8f32, 16.05, 2.1, -1.2];
    assert_logits_parity("near-tie", &tied_ref, &tied_cand);
}

#[test]
#[should_panic(expected = "logits diverge at index 1")]
fn assert_logits_parity_panics_on_out_of_tolerance_drift() {
    // scale = 16.0 => tol = 0.375; diff of 0.5 at index 1 must panic.
    let reference = [16.0f32, 10.0, 1.0];
    let candidate = [16.0f32, 10.5, 1.0];
    assert_logits_parity("drift", &reference, &candidate);
}

#[test]
#[should_panic(expected = "not finite")]
fn assert_logits_parity_panics_on_non_finite_candidate() {
    let reference = [16.0f32, 10.0, 1.0];
    let candidate = [16.0f32, f32::NAN, 1.0];
    assert_logits_parity("nan", &reference, &candidate);
}

#[test]
fn assert_committed_greedy_token_parity_accepts_match_and_in_band_near_tie() {
    // scale = 16.0 => tol = 0.375, 2 * tol = 0.750.
    let reference = [16.0f32, 15.75, -2.0];
    let candidate = [15.8f32, 16.05, -2.1];
    let tol = assert_logits_parity("near-tie-committed", &reference, &candidate);
    assert_committed_greedy_token_parity("near-tie-committed", &reference, &candidate, 0, 1, tol);
}

#[test]
#[should_panic(expected = "is not a greedy maximum of candidate logits")]
fn assert_committed_greedy_token_parity_rejects_wrong_emitted_token() {
    // Logits match perfectly, but candidate erroneously commits `<|pad|>` (0).
    let reference = [-10.0f32, 16.0, 15.75];
    let candidate = [-10.0f32, 16.0, 15.75];
    let tol = assert_logits_parity("pad-emit", &reference, &candidate);
    assert_committed_greedy_token_parity("pad-emit", &reference, &candidate, 1, 0, tol);
}

// ---------------------------------------------------------------------------
// Test (a): greedy-decode token parity over 4 prompts
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs MLX_TEST_MODEL_PATH pointing to a real LFM2 checkpoint"]
async fn lfm2_paged_vs_flat_greedy_token_parity() {
    let Some(src) = resolve_source_model() else {
        return;
    };

    let flat_dir = match clone_model_dir(&src, "lfm2-flat", false) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for flat path: {e}"),
    };
    let paged_dir = match clone_model_dir(&src, "lfm2-paged", true) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for paged path: {e}"),
    };

    let prompts = parity_prompts();

    // Run flat first, then dispose before loading paged so only one 2.6 GB
    // model residency is live at a time (keeps peak CI VM RAM ~half).
    let flat_model = Lfm2Model::load_from_dir(&flat_dir.to_string_lossy())
        .await
        .expect("failed to load flat-path LFM2 model");
    let mut flat_results = Vec::with_capacity(prompts.len());
    for (idx, prompt) in prompts.iter().enumerate() {
        // Each prompt is fresh; no explicit `reset_caches()` here —
        // see the Qwen3 parity test for the rationale (sync NAPI calls
        // panic inside a tokio runtime, and `chat_session_start`'s
        // verify_cache_prefix handles the implicit reset on a miss).
        let r_flat = flat_model
            .chat_session_start(vec![user_message(prompt)], Some(parity_chat_config(32)))
            .await
            .unwrap_or_else(|e| panic!("flat chat_session_start failed (prompt #{idx}): {e:?}"));
        flat_results.push(r_flat);
    }
    flat_model
        .dispose_for_test()
        .await
        .expect("failed to dispose flat-path LFM2 model");

    let paged_model = Lfm2Model::load_from_dir(&paged_dir.to_string_lossy())
        .await
        .expect("failed to load paged-path LFM2 model");
    let mut paged_results = Vec::with_capacity(prompts.len());
    for (idx, prompt) in prompts.iter().enumerate() {
        let r_paged = paged_model
            .chat_session_start(vec![user_message(prompt)], Some(parity_chat_config(32)))
            .await
            .unwrap_or_else(|e| panic!("paged chat_session_start failed (prompt #{idx}): {e:?}"));
        paged_results.push(r_paged);
    }
    paged_model
        .dispose_for_test()
        .await
        .expect("failed to dispose paged-path LFM2 model");

    for (idx, ((prompt, r_flat), r_paged)) in prompts
        .iter()
        .zip(flat_results.iter())
        .zip(paged_results.iter())
        .enumerate()
    {
        eprintln!(
            "prompt #{idx} ({prompt:?}): flat num_tokens={} paged num_tokens={} | \
             flat finish={} paged finish={}",
            r_flat.num_tokens, r_paged.num_tokens, r_flat.finish_reason, r_paged.finish_reason
        );

        if r_flat.text != r_paged.text {
            let first_diff = r_flat
                .text
                .as_bytes()
                .iter()
                .zip(r_paged.text.as_bytes().iter())
                .position(|(a, b)| a != b);
            panic!(
                "TEXT MISMATCH on prompt #{idx} ({prompt:?}). \
                 first_diff_byte={first_diff:?}\n\
                 FLAT  ({} tokens) text={:?}\n\
                 PAGED ({} tokens) text={:?}\n\
                 FLAT  reasoning_tokens={} prompt_tokens={} cached={} thinking={:?} raw_text={:?}\n\
                 PAGED reasoning_tokens={} prompt_tokens={} cached={} thinking={:?} raw_text={:?}",
                r_flat.num_tokens,
                r_flat.text,
                r_paged.num_tokens,
                r_paged.text,
                r_flat.reasoning_tokens,
                r_flat.prompt_tokens,
                r_flat.cached_tokens,
                r_flat.thinking,
                r_flat.raw_text,
                r_paged.reasoning_tokens,
                r_paged.prompt_tokens,
                r_paged.cached_tokens,
                r_paged.thinking,
                r_paged.raw_text,
            );
        }
        assert_eq!(
            r_flat.num_tokens, r_paged.num_tokens,
            "num_tokens mismatch on prompt #{idx} ({prompt:?}): flat={} paged={}",
            r_flat.num_tokens, r_paged.num_tokens,
        );
        assert_eq!(
            r_flat.finish_reason, r_paged.finish_reason,
            "finish_reason mismatch on prompt #{idx}: flat={} paged={}",
            r_flat.finish_reason, r_paged.finish_reason,
        );
    }

    eprintln!("LFM2 greedy parity: all {} prompts matched", prompts.len());
}

// ---------------------------------------------------------------------------
// Test (a2 / G1): forced-LENGTH-exit parity.
//
// Tests (a) and (c) above NEVER drive a LENGTH exit through the paged path —
// (a) prompts all early-stop under max_new=32, and (c)'s turn-2 delta
// early-stops the same way. That leaves the
// migrated lfm2 paged `save_paged_history` DROP-ON-LENGTH branch (Case A of
// the token-accounting proof) UNTESTED. A FRESH turn-1 with a small `max_new`
// on a verbose prompt GUARANTEES a length exit with NO EOS — lfm2 always emits
// a `<think>` block (AlwaysOnBudgetFromEffort), so an 8-token budget cuts off
// mid-reasoning, well before any `</think>` or `<|im_end|>`. Assert the paged
// generated tokens == flat generated tokens (text + count + finish_reason).
// Without this, a regression in the drop-on-length rule ships green.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs MLX_TEST_MODEL_PATH pointing to a real LFM2 checkpoint"]
async fn lfm2_paged_vs_flat_length_exit_parity() {
    let Some(src) = resolve_source_model() else {
        return;
    };

    let flat_dir = match clone_model_dir(&src, "lfm2-flat-len", false) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for flat path: {e}"),
    };
    let paged_dir = match clone_model_dir(&src, "lfm2-paged-len", true) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for paged path: {e}"),
    };

    // Verbose prompt + tiny budget → the model is still generating (reasoning)
    // at the budget, so the turn exits by LENGTH with no EOS / no `</think>`.
    const MAX_NEW: i32 = 8;
    let prompt = "Count slowly from one to one hundred, one number per line.";

    // Run flat then dispose before loading paged so only one model is resident.
    let flat_model = Lfm2Model::load_from_dir(&flat_dir.to_string_lossy())
        .await
        .expect("failed to load flat-path LFM2 model");
    let r_flat = flat_model
        .chat_session_start(
            vec![user_message(prompt)],
            Some(parity_chat_config(MAX_NEW)),
        )
        .await
        .expect("flat chat_session_start (length-exit) failed");
    flat_model
        .dispose_for_test()
        .await
        .expect("failed to dispose flat-path LFM2 model");

    let paged_model = Lfm2Model::load_from_dir(&paged_dir.to_string_lossy())
        .await
        .expect("failed to load paged-path LFM2 model");
    let r_paged = paged_model
        .chat_session_start(
            vec![user_message(prompt)],
            Some(parity_chat_config(MAX_NEW)),
        )
        .await
        .expect("paged chat_session_start (length-exit) failed");
    paged_model
        .dispose_for_test()
        .await
        .expect("failed to dispose paged-path LFM2 model");

    eprintln!(
        "length-exit parity: flat num_tokens={} finish={} | paged num_tokens={} finish={}",
        r_flat.num_tokens, r_flat.finish_reason, r_paged.num_tokens, r_paged.finish_reason,
    );

    // The whole point: the turn must have hit the LENGTH budget (NOT stopped
    // early on EOS) so the drop-on-length save branch is actually exercised.
    assert_eq!(
        r_flat.finish_reason, "length",
        "test precondition: flat turn must exit by LENGTH (got {}); raise the prompt verbosity \
         or lower MAX_NEW",
        r_flat.finish_reason,
    );
    assert_eq!(
        r_paged.finish_reason, "length",
        "test precondition: paged turn must exit by LENGTH (got {}); the migrated paged path \
         diverged from flat on the stop condition",
        r_paged.finish_reason,
    );
    assert_eq!(
        r_flat.num_tokens, MAX_NEW as u32,
        "a length exit must commit exactly MAX_NEW tokens (flat got {})",
        r_flat.num_tokens,
    );

    // PARITY: paged generated tokens == flat generated tokens on a LENGTH exit.
    if r_flat.text != r_paged.text {
        let first_diff = r_flat
            .text
            .as_bytes()
            .iter()
            .zip(r_paged.text.as_bytes().iter())
            .position(|(a, b)| a != b);
        panic!(
            "LENGTH-EXIT TEXT MISMATCH. first_diff_byte={first_diff:?}\n\
             FLAT  ({} tokens) text={:?}\n\
             PAGED ({} tokens) text={:?}",
            r_flat.num_tokens, r_flat.text, r_paged.num_tokens, r_paged.text,
        );
    }
    assert_eq!(
        r_flat.num_tokens, r_paged.num_tokens,
        "length-exit num_tokens mismatch: flat={} paged={}",
        r_flat.num_tokens, r_paged.num_tokens,
    );

    eprintln!("LFM2 length-exit parity: paged == flat at MAX_NEW={MAX_NEW}");
}

// ---------------------------------------------------------------------------
// Test (b2): paged WARM-CONTINUE conv-state parity after a budget-forced
// LENGTH exit. Proves paged-continue == flat (and == cold paged full-prefill)
// across a turn boundary whose turn-1 ended by LENGTH with a live partial block.
//
// THE BUG (logical; reproduces BYTE-IDENTICAL under eager AND compiled — it is
// NOT a lazy-eval/compiled-K/V issue):
//   lfm2 PAGED reprefills conv state from token 0 every turn. On a warm
//   continue (cached_prefix_len>0) `run_paged_prefill_chunk` calls
//   `run_conv_only_prefill` over the cached prefix to rebuild conv state. That
//   pass USED TO SKIP attention layers with a shape-preserving identity
//   passthrough (self-documented "approximate ... Known issue for follow-up").
//   So every conv layer DOWNSTREAM of an attention layer saw a residual stream
//   MISSING the attention out_proj+residual+FFN contribution → its conv state
//   DRIFTED vs the exact path → a turn-2 argmax flips ~14 tokens in.
//   The cold full-prefill (cached_prefix_len==0) SKIPS that pass entirely and
//   runs full conv+attention in one shot → correct. FLAT carries conv exactly
//   across turns → correct. So warm-continue was the lone wrong path.
//   (PRE-EXISTING since the original paged PR; main has it too. The earlier
//   codex "budget-forced lazy-K/V hole" diagnosis + the logits.eval() fix were
//   REFUTED — see eval_step.) FIX: run_conv_only_prefill now runs attention as
//   a flat causal self-prefill so the residual stream is exact.
//
// REPRO SHAPE: a budget-forced 2-token length exit (thinking_budget=0,
// max_new=2) is the deterministic minimal way to leave a LIVE partial-block
// prefix `prompt+[g_0]` (save drops the forced </think>; the kept g_0 was
// forwarded so its K/V is genuinely in the pool — NOT the bug). Turn 2 is a
// FRESH `chat_session_start` echoing turn-1's `raw_text`, so its prompt
// strict-extends `prompt+[g_0]` → the adapter takes `ContinuedLivePrefix` and
// rebuilds conv over the 23-token prefix via run_conv_only_prefill (the fixed
// path).
//
// Turn 2 is ALSO budget-forced, putting the same forced `</think>` at the head
// of both arms, and parity is gated directly on the captured Turn-2 logits
// (prefill boundary + decode step 0) via `assert_logits_parity` rather than on
// free-running `raw_text` byte equality.
//
// WHY LOGIT PARITY REPLACES `raw_text` BYTE EQUALITY:
//   Even after budget-forcing turn 2 (commit `1f5a77503`), the very first
//   post-`</think>` token on this checkpoint is a ~0.250-logit near-tie
//   (`" Ok"` vs `"\n\n"`), which sits well inside the accepted BF16 rounding
//   band (`2 * tol`) between the flat fused-SDPA stack and the paged pool-read
//   stack. Free-running `raw_text` byte equality therefore kept flaking on CI
//   runners (PR #148, #149, #150, and commit `1f5a77503`) whenever a 1-ULP
//   kernel-order difference flipped that single near-tied argmax. Comparing
//   all 65,536 logits directly via `assert_logits_parity` (3 BF16 grid steps of
//   reference scale, with a hard wide-margin argmax gate on the Turn-2 prefill
//   boundary and full-vocab tolerance on decode step 0) is strictly stronger
//   against carried-conv-state drift while remaining immune to benign BF16
//   near-tie flips.
//
// AUTHORITATIVE ORACLE:
//   * FLAT two-turn — carries the incremental conv state across turns.
//
// A cold paged Pass-1 reconstruction is deliberately NOT an oracle: batched
// reconstruction and incremental T=1 state differ by roughly 40 ULP on bf16,
// enough to flip a near-tied greedy token. Carried state is now the sole model
// behavior; the old reconstruction-compatibility switch has been removed.
// Reachability gate: `cached_tokens>0` proves turn 2 took the live-continue
// path (a full re-prefill would recompute the prefix and mask the bug).
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs MLX_TEST_MODEL_PATH pointing to a real LFM2 checkpoint"]
async fn lfm2_paged_budget_forced_warm_continue_parity() {
    let Some(src) = resolve_source_model() else {
        return;
    };

    // Same model object across both turns so the live partial prefix survives
    // into turn 2 (finalize_turn_keep_live + ContinuedLivePrefix).
    let warm_dir = match clone_model_dir(&src, "lfm2-paged-warmcont-warm", true) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone paged warm dir: {e}"),
    };
    let warm_model = Lfm2Model::load_from_dir(&warm_dir.to_string_lossy())
        .await
        .expect("failed to load paged warm LFM2 model");

    let user1 = "Count slowly from one to one hundred, one number per line.";
    let user2 = "Now keep going from where you left off.";
    const MAX_NEW_TURN1: i32 = 2;
    // Stop turn 2 right after the two measured forwards: token 0 is the forced
    // `</think>` sampled from the ContinuedLivePrefix prefill (logits[0]), and
    // token 1 is sampled from the first post-</think> decode forward
    // (logits[1]). Stopping at 2 tokens keeps both arms' committed count
    // deterministic even when token 1 flips across its 0.250-logit near-tie
    // (`" Ok"` vs `"\n\n"`), preventing a free-running continuation from hitting
    // EOS or a repetition cutoff at different lengths.
    const MAX_NEW_TURN2: i32 = 2;

    // ---- Turn 1: budget-forced length exit on the PAGED path ----
    let r1 = warm_model
        .chat_session_start(
            vec![user_message(user1)],
            Some(budget_force_chat_config(MAX_NEW_TURN1)),
        )
        .await
        .expect("turn 1 (budget-forced) paged chat_session_start failed");

    eprintln!(
        "[warm-cont] turn1: num_tokens={} finish={} raw_text={:?}",
        r1.num_tokens, r1.finish_reason, r1.raw_text,
    );

    // The bug (conv Pass-1 attention-skip in run_conv_only_prefill) is LOGICAL
    // and reproduces byte-identically on the eager paged path, so the assertion
    // below holds regardless of any backend detail.

    // Preconditions that pin the EXACT shape the bug needs: a LENGTH exit (the
    // forced </think> is the FINAL committed token, no next forward) committing
    // exactly MAX_NEW_TURN1 tokens (so request_tokens() ends at prompt+[g_0]).
    assert_eq!(
        r1.finish_reason, "length",
        "turn-1 must exit by LENGTH so the budget-forced token is final (got {}); \
         the model stopped early (EOS) — raise prompt verbosity or check budget wiring",
        r1.finish_reason,
    );
    assert_eq!(
        r1.num_tokens, MAX_NEW_TURN1 as u32,
        "turn-1 must commit exactly MAX_NEW_TURN1={MAX_NEW_TURN1} tokens (got {}); the \
         partial g_0 block accounting (prompt+[g_0]) assumes a 2-token forced length exit",
        r1.num_tokens,
    );

    // ---- Turn 2 (WARM): fresh start that strict-extends prompt+[g_0] ----
    // Echo r1.raw_text VERBATIM (not r1.text) so the re-rendered prompt is a
    // token-exact strict extension of the persisted history → ContinuedLivePrefix
    // fires and turn-2's suffix prefill RE-READS g_0's live partial-block slot.
    // Arm 2-step logits capture right before turn 2 to inspect both the
    // ContinuedLivePrefix prefill boundary (step 0) and the first post-</think>
    // decode forward (step 1).
    warm_model
        .arm_logits_capture_for_test(2)
        .await
        .expect("failed to arm warm turn-2 logits capture");
    let r2_warm = warm_model
        .chat_session_start(
            vec![
                user_message(user1),
                assistant_message(&r1),
                user_message(user2),
            ],
            Some(budget_force_chat_config(MAX_NEW_TURN2)),
        )
        .await
        .expect("turn 2 (warm live-continue) paged chat_session_start failed");
    let (warm_logits, warm_tokens) = warm_model
        .take_captured_logits_for_test()
        .await
        .expect("failed to take warm turn-2 captured logits");

    eprintln!(
        "[warm-cont] turn2 WARM: num_tokens={} cached_tokens={} finish={} raw_text={:?}",
        r2_warm.num_tokens, r2_warm.cached_tokens, r2_warm.finish_reason, r2_warm.raw_text,
    );

    // DECISIVE reachability gate: turn-2 MUST have reused the live prefix
    // (cached_tokens>0 ⇒ ContinuedLivePrefix reused the live prefix incl. g_0's
    // partial slot). A full re-prefill (cached_tokens==0) would recompute g_0
    // fresh and MASK the bug — so a masked run fails loudly, never passes.
    assert!(
        r2_warm.cached_tokens > 0,
        "turn-2 did NOT reuse the live prefix (cached_tokens=0 ⇒ full re-prefill, which \
         recomputes the prefix and MASKS the bug). ContinuedLivePrefix was not exercised; \
         the test cannot bite. Check finalize_turn_keep_live / raw_text echo round-trip.",
    );
    assert!(
        !r2_warm.raw_text.trim().is_empty(),
        "turn-2 warm produced empty output — the live-continue round-trip is broken",
    );

    warm_model
        .dispose_for_test()
        .await
        .expect("failed to dispose warm LFM2 model");

    // ---- AUTHORITATIVE ORACLE: FLAT carried-state two-turn ----
    let flat_dir = match clone_model_dir(&src, "lfm2-flat-warmcont", false) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone flat-oracle dir: {e}"),
    };
    let flat_model = Lfm2Model::load_from_dir(&flat_dir.to_string_lossy())
        .await
        .expect("failed to load flat-oracle LFM2 model");
    let f1 = flat_model
        .chat_session_start(
            vec![user_message(user1)],
            Some(budget_force_chat_config(MAX_NEW_TURN1)),
        )
        .await
        .expect("flat turn 1 failed");
    eprintln!(
        "[warm-cont] FLAT turn1: num_tokens={} finish={} raw_text={:?}",
        f1.num_tokens, f1.finish_reason, f1.raw_text,
    );
    flat_model
        .arm_logits_capture_for_test(2)
        .await
        .expect("failed to arm flat turn-2 logits capture");
    let r2_flat = flat_model
        .chat_session_start(
            vec![
                user_message(user1),
                assistant_message(&f1),
                user_message(user2),
            ],
            Some(budget_force_chat_config(MAX_NEW_TURN2)),
        )
        .await
        .expect("flat turn 2 failed");
    let (flat_logits, flat_tokens) = flat_model
        .take_captured_logits_for_test()
        .await
        .expect("failed to take flat turn-2 captured logits");
    eprintln!(
        "[warm-cont] turn2 FLAT oracle: num_tokens={} cached_tokens={} finish={} raw_text={:?}",
        r2_flat.num_tokens, r2_flat.cached_tokens, r2_flat.finish_reason, r2_flat.raw_text,
    );
    flat_model
        .dispose_for_test()
        .await
        .expect("failed to dispose flat-oracle LFM2 model");

    // Host-independent carried-state invariants. These hold on any runner, so
    // they are asserted rather than diagnosed: a mismatch means the two arms are
    // not even comparable (a turn-1 disagreement, a different reuse length, a
    // different committed length), which must fail loudly here instead of
    // surfacing below as a mysterious divergence.
    assert_eq!(
        r1.raw_text, f1.raw_text,
        "the arms' turn 1 diverged BEFORE the boundary (warm={:?} flat={:?}). Turn 1 is cold, so \
         no carried state is involved: this is a turn-1 sampling difference, not the warm-path bug \
         this test exists to catch. Re-pin the fixture — do not debug the continue path.",
        r1.raw_text, f1.raw_text,
    );
    assert_eq!(
        r2_warm.cached_tokens, r2_flat.cached_tokens,
        "the arms reused different prefix lengths (warm={} flat={}), so they are not comparing the \
         same boundary",
        r2_warm.cached_tokens, r2_flat.cached_tokens,
    );
    assert_eq!(
        r2_warm.num_tokens, r2_flat.num_tokens,
        "the arms committed different token counts (warm={} flat={})",
        r2_warm.num_tokens, r2_flat.num_tokens,
    );

    assert_eq!(
        warm_logits.len(),
        2,
        "expected 2 captured logit vectors from warm turn-2 (prefill + decode step 0), got {}",
        warm_logits.len(),
    );
    assert_eq!(
        flat_logits.len(),
        2,
        "expected 2 captured logit vectors from flat turn-2 (prefill + decode step 0), got {}",
        flat_logits.len(),
    );

    assert_eq!(
        warm_tokens.len(),
        MAX_NEW_TURN2 as usize,
        "expected {MAX_NEW_TURN2} committed tokens from warm turn-2, got {:?}",
        warm_tokens,
    );
    assert_eq!(
        flat_tokens.len(),
        MAX_NEW_TURN2 as usize,
        "expected {MAX_NEW_TURN2} committed tokens from flat turn-2, got {:?}",
        flat_tokens,
    );
    assert_eq!(
        warm_tokens[0], flat_tokens[0],
        "turn-2 token 0 must be the same forced close token on both arms (warm={} flat={})",
        warm_tokens[0], flat_tokens[0],
    );
    assert!(
        r2_warm.raw_text.starts_with("</think>") && r2_flat.raw_text.starts_with("</think>"),
        "turn-2 must open with the forced `</think>` close on both arms (warm={:?} flat={:?})",
        r2_warm.raw_text,
        r2_flat.raw_text,
    );

    // Logit-level parity replaces the brittle free-running `raw_text`
    // byte-equality check that flaked on PR #148/#149/#150 and commit
    // `1f5a77503` when the 0.250-logit post-</think> near-tie (`" Ok"` vs
    // `"\n\n"`) flipped across runners. Step 0 checks the ContinuedLivePrefix
    // prefill boundary across all 65,536 logits (enforcing argmax parity when
    // the reference margin exceeds `2 * tol`); step 1 checks all 65,536
    // post-</think> decode logits within 3 BF16 grid steps AND verifies each
    // arm actually committed a greedy maximum of its own step-0 logits inside
    // the reference `2 * tol` near-tie band.
    assert_logits_parity(
        "turn-2 prefill (ContinuedLivePrefix boundary)",
        &flat_logits[0],
        &warm_logits[0],
    );
    let step0_tol = assert_logits_parity(
        "turn-2 decode step 0 (post-</think>)",
        &flat_logits[1],
        &warm_logits[1],
    );
    assert_committed_greedy_token_parity(
        "turn-2 decode step 0 (post-</think>)",
        &flat_logits[1],
        &warm_logits[1],
        flat_tokens[1],
        warm_tokens[1],
        step0_tol,
    );

    eprintln!(
        "[PASS] paged carried-state continue == flat carried-state oracle on the budget-forced \
         boundary (warm cached={}, tokens={}, warm_ids={:?}, flat_ids={:?})",
        r2_warm.cached_tokens, r2_warm.num_tokens, warm_tokens, flat_tokens,
    );
}

// ---------------------------------------------------------------------------
// Test (c): two-turn dialog parity (exercises prefix-reuse on attention
// layers + correct conv-state preservation across both paths)
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs MLX_TEST_MODEL_PATH pointing to a real LFM2 checkpoint"]
async fn lfm2_paged_vs_flat_prefix_reuse_parity() {
    let Some(src) = resolve_source_model() else {
        return;
    };

    let flat_dir = match clone_model_dir(&src, "lfm2-flat-2t", false) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for flat path: {e}"),
    };
    let paged_dir = match clone_model_dir(&src, "lfm2-paged-2t", true) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for paged path: {e}"),
    };

    let prompt1 = "Say hi in one short word.";
    let user2 = "And in another word?";

    // Run flat turns 1+2, dispose, then run paged turns 1+2 so only one model
    // is resident at a time.
    let flat_model = Lfm2Model::load_from_dir(&flat_dir.to_string_lossy())
        .await
        .expect("failed to load flat-path LFM2 model");
    let r1_flat = flat_model
        .chat_session_start(vec![user_message(prompt1)], Some(parity_chat_config(32)))
        .await
        .expect("turn 1 flat chat_session_start failed");
    let r2_flat = flat_model
        .chat_session_continue(
            vec![
                user_message(prompt1),
                assistant_message(&r1_flat),
                user_message(user2),
            ],
            Some(parity_chat_config(32)),
        )
        .await
        .expect("turn 2 flat chat_session_continue failed");
    flat_model
        .dispose_for_test()
        .await
        .expect("failed to dispose flat-path LFM2 model");

    let paged_model = Lfm2Model::load_from_dir(&paged_dir.to_string_lossy())
        .await
        .expect("failed to load paged-path LFM2 model");
    let r1_paged = paged_model
        .chat_session_start(vec![user_message(prompt1)], Some(parity_chat_config(32)))
        .await
        .expect("turn 1 paged chat_session_start failed");
    let r2_paged = paged_model
        .chat_session_continue(
            vec![
                user_message(prompt1),
                assistant_message(&r1_paged),
                user_message(user2),
            ],
            Some(parity_chat_config(32)),
        )
        .await
        .expect("turn 2 paged chat_session_continue failed");
    paged_model
        .dispose_for_test()
        .await
        .expect("failed to dispose paged-path LFM2 model");

    assert_eq!(
        r1_flat.text, r1_paged.text,
        "turn 1 text mismatch: flat={:?} paged={:?}",
        r1_flat.text, r1_paged.text
    );
    assert_eq!(
        r1_flat.num_tokens, r1_paged.num_tokens,
        "turn 1 num_tokens mismatch: flat={} paged={}",
        r1_flat.num_tokens, r1_paged.num_tokens
    );

    eprintln!(
        "two-turn parity: turn2 flat num_tokens={} cached={} | paged num_tokens={} cached={}",
        r2_flat.num_tokens, r2_flat.cached_tokens, r2_paged.num_tokens, r2_paged.cached_tokens,
    );

    if r2_flat.text != r2_paged.text {
        panic!(
            "TURN-2 TEXT MISMATCH (prefix-reuse divergence between paths)\n\
             FLAT  ({} tokens, cached={}) text={:?}\n\
             PAGED ({} tokens, cached={}) text={:?}",
            r2_flat.num_tokens,
            r2_flat.cached_tokens,
            r2_flat.text,
            r2_paged.num_tokens,
            r2_paged.cached_tokens,
            r2_paged.text,
        );
    }
    assert_eq!(
        r2_flat.num_tokens, r2_paged.num_tokens,
        "turn 2 num_tokens mismatch (prefix-reuse divergence): flat={} paged={}",
        r2_flat.num_tokens, r2_paged.num_tokens,
    );
}

// ---------------------------------------------------------------------------
// Test (d): PAGED-DELTA memory-probe parity + content correctness.
//
// THE BUG THIS PINS (pre-existing; the planner refactor briefly ratified it):
// with the paged adapter live, a FRESH turn writes attention K/V ONLY into the
// paged pool — the flat `Lfm2LayerCache::Attention` slots stay EMPTY — while
// conv state lands in the flat slots and `save_paged_history` persists only
// `cached_token_history`. When `supports_delta` was `false`, a
// `chat_session_continue` delta planned FLAT (`TurnPath::Generic`) and
// tail-prefilled ONLY the delta onto those empty attention caches: attention
// attended over nothing at offset 0 while conv state sat at position ~N.
// Output degenerated into input-INDEPENDENT garbage (e.g. 30 repeated
// `<think>` tokens). The old test (c) above could not catch this: its
// context-insensitive follow-up ("And in another word?") under a 32-token
// budget cut mid-`<think>`, so garbage matched garbage.
//
// THE ORACLE: a memory-probe conversation whose turn-2/turn-3 answers are
// derivable ONLY from turn-1/turn-2 context. Turn 1 plants named values
// (amber=7, cobalt=11); turn 2 (delta) asks for their sum (18); turn 3
// (delta) adds jade=13 and asks the new total (31). BOTH the paged session
// (the repro path) and the forced-flat control (whose delta path carries
// live flat conv+attention caches — the hole-free reference) must produce
// the correct sums: CONTENT assertions, so a regression that corrupts both
// paths identically still fails loudly, and the two paths must agree on the
// ANSWERS.
//
// Deliberately NOT asserted: byte-equality of the answer texts. Producing an
// actual arithmetic answer on this checkpoint needs hundreds of greedy
// tokens (think + answer), and at that length the accepted ~1-ULP
// paged-vs-flat numerical class flips a near-tie argmax mid-`<think>`
// (observed at token ~93 of turn 1 — a FRESH turn, before any delta ran), so
// the two transcripts legitimately drift while both remain correct. See the
// bridge-probe comment above for the same accepted class. Byte-level
// paged-vs-flat parity — including a short delta turn — is pinned by tests
// (a)/(a2)/(b2)/(c) at lengths where greedy stays tie-free.
//
// Reachability: `cached_tokens` must be >0 and strictly growing on the paged
// session's delta turns — proof the deltas took the paged warm-continue
// (`ContinuedLivePrefix`) and did not silently re-prefill from scratch.
// ---------------------------------------------------------------------------

/// The surface a memory-probe answer is asserted against.
///
/// MUST NOT be `ChatResult.text`. lfm2 is `ThinkingPolicy::AlwaysOnBudgetFromEffort`,
/// so `thinking_enabled` is ALWAYS true and
/// `engine::finalize::parse_thinking_and_tools` routes every turn through the
/// reasoning scrubber. That scrubber has two branches which return
/// `text == ""` for a turn whose generation is perfectly correct:
///
///  (A) `finalize.rs:103-119` — no `</think>` TOKEN (id 64401) among the
///      generated ids ⇒ `(String::new(), vec![], thinking)`, i.e. the ENTIRE
///      output is reclassified as reasoning. Reached whenever the turn ends
///      before the think-budget force arms (a short direct answer, or EOS on
///      the same step that would have consumed the force — the force is gated
///      behind `!is_terminal` at `engine/decode.rs:317`).
///  (B) `tools/mod.rs:993-1012` — `</think>` present but `after_tag` trims to
///      empty, i.e. the turn stopped immediately after the injected close.
///
/// Both are REACHABLE on this checkpoint with real weights (verified: (A)
/// `num_tokens=512 reasoning_tokens=512 text=""` with a 2079-byte `raw_text`;
/// (B) `num_tokens=130 reasoning_tokens=129 text=""` with a 493-byte
/// `raw_text`). Neither says anything about cache correctness — which is all
/// this test exists to check — so asserting on `text` makes the probe fail for
/// a reason unrelated to what it guards.
///
/// It must ALSO not be the whole `raw_text`. That is the verbatim decode here
/// (`include_reasoning: Some(true)` makes `raw_text_with_reasoning_suppressed`
/// at `finalize.rs:166-169` return the generation unmodified), so it carries
/// the chain of thought — and the chain of thought is where the model does its
/// arithmetic out loud. A `.contains("18")` over the whole decode therefore
/// passes on a turn that *computes* 18 mid-`<think>` and then concludes with
/// something else, and it passes on an incidental "18" anywhere in a 500-1800
/// byte ramble. Measured spans on this checkpoint: `raw_text` 501-1817 B
/// against a 77-125 B answer, i.e. up to 23x more text to match by accident.
///
/// So: assert against the span after `</think>`, which is the answer the model
/// actually commits to, and fall back to the whole decode only when that span
/// is empty — which is exactly branches (A) and (B) above, where there is no
/// committed answer to read and the verbatim decode is all the evidence that
/// exists. `raw_text` is empty ONLY when `num_tokens == 0`, which IS a real
/// failure and stays fatal.
///
/// FIRST occurrence, matching the engine rather than inventing a second rule.
/// `finalize.rs:171` ("keep everything after the FIRST occurrence verbatim")
/// and `tools/mod.rs:990-992` both use `find` and both say why: `</think>` is
/// a special token, so the first text match is the real boundary, and content
/// after it may mention `</think>` literally — on which `rfind` splits at the
/// later occurrence and throws the answer away. A test helper that split at
/// the last one would assert against a boundary the product never uses, and
/// would fail on a correct answer that quotes the tag.
///
/// Measured on real weights (all five probe call sites, one run): every turn
/// emitted a literal `</think>` with a 77-125 B answer after it, and every
/// answer stated the number — `\boxed{7}`, `\boxed{18}`, `\boxed{31}`. The
/// tightened surface is what the assertions actually read; the fallback did
/// not fire. See [`answer_surface_prefers_the_committed_answer`] for the
/// masking case this closes.
fn answer_surface(r: &mlx_core::engine::types::ChatResult) -> &str {
    match r.raw_text.split_once("</think>") {
        Some((_, after)) if !after.trim().is_empty() => after,
        _ => &r.raw_text,
    }
}

/// Whether `haystack` states `number` as a number, rather than merely
/// containing its digits inside a longer run.
///
/// `str::contains("18")` is satisfied by `318`, `1.18`, and `2018`. Over the
/// fallback surface — the whole 500-1800 B decode, which is what the two
/// no-committed-answer branches degrade to — that is a weak enough oracle to
/// pass on reasoning that never reached the right total. Requiring a
/// non-digit on both sides costs nothing and removes the whole class.
///
/// Deliberately only NUMERIC boundaries, not `\b`: the measured answers write
/// `\boxed{18}`, `= 18**.` and `is 18.`, all of which must keep matching, and
/// a full word boundary buys nothing extra here.
///
/// A decimal point counts as part of the number on either side, so `1.18` and
/// `18.5` are rejected while a sentence-final `is 18.` is not. That case is
/// not hypothetical — it is what the unit test caught in the first version of
/// this function, which only looked at digits.
fn states_number(haystack: &str, number: &str) -> bool {
    haystack.match_indices(number).any(|(at, _)| {
        let mut before = haystack[..at].chars().rev();
        // `.` and `-` are part of the literal when DIRECTLY attached: `1.18` is
        // a decimal and `-18` is a negative, and neither states 18. A bare
        // `.18` is rejected for the same reason; a sentence boundary is not.
        //
        // Attachment is what makes this safe to tighten. `31 - 18 = 13` and a
        // markdown `- 18` both keep a space before the digits, so they still
        // count — only a sign glued to the number is treated as part of it.
        // `+18` is deliberately absent: it is still positive 18.
        let joined_left =
            matches!(before.next(), Some(c) if c.is_ascii_digit() || c == '.' || c == '-');

        let mut after = haystack[at + number.len()..].chars();
        let joined_right = match after.next() {
            Some(c) if c.is_ascii_digit() => true,
            // `18.5` continues; `is 18.` ends.
            Some('.') => after.next().is_some_and(|c| c.is_ascii_digit()),
            _ => false,
        };

        !joined_left && !joined_right
    })
}

/// Pins [`answer_surface`] against the way it can go blind, and against the
/// way tightening it could go wrong.
///
/// Deliberately NOT `#[ignore]`d: it is pure string handling, needs no
/// checkpoint and no Metal, and so runs on the ordinary `cargo test` leg. The
/// e2e leg is opt-in on PRs, which would make the e2e run the only guard —
/// and this repo's recurring defect is a gate that is green because it never
/// executed.
///
/// The `raw_text` bodies are abbreviated from a real measured run; the shapes
/// (a `<think>` that does the arithmetic out loud, then a `\boxed{}` answer)
/// are verbatim.
#[test]
fn answer_surface_prefers_the_committed_answer() {
    fn with_raw(raw: &str) -> mlx_core::engine::types::ChatResult {
        mlx_core::engine::types::ChatResult {
            text: String::new(),
            tool_calls: Vec::new(),
            thinking: None,
            thinking_enabled: true,
            num_tokens: 1,
            prompt_tokens: 0,
            reasoning_tokens: 0,
            reasoning_close: None,
            reasoning_cut_at: None,
            reasoning_cycle_period: None,
            reasoning_stray_closes: None,
            finish_reason: "stop".to_string(),
            raw_text: raw.to_string(),
            public_raw_text: None,
            cached_tokens: 0,
            performance: None,
            prompt_parts: None,
        }
    }

    // THE MUTATION THIS EXISTS FOR. Reasoning reaches 18, the committed answer
    // says 19. Against the whole decode `.contains("18")` passes and the probe
    // reports a correct answer that was never given; against the committed
    // span it fails, which is the point.
    let masked = with_raw("<think> 7 + 11 = 18, so the sum is 18.</think>\n\n**Answer:** 19");
    assert!(
        masked.raw_text.contains("18"),
        "fixture is wrong: the whole decode must contain the masked number, or this test \
         proves nothing about the surface"
    );
    assert!(
        !answer_surface(&masked).contains("18"),
        "answer_surface let a number that appears only in the reasoning satisfy the probe: {:?}",
        answer_surface(&masked),
    );
    assert!(answer_surface(&masked).contains("19"));

    // The measured happy shape: the answer span carries the number.
    let good = with_raw(
        "<think> amber is 7, cobalt is 11, so 7 + 11 = 18. But let</think>\n\nThe sum of amber \
         (7) and cobalt (11) is **7 + 11 = 18**. \n\n**Answer:** \\boxed{18}",
    );
    assert!(answer_surface(&good).contains("18"));

    // Branch (A): the turn never emitted `</think>` (a length exit mid-think —
    // observed in CI as `num_tokens=512 finish=length`). There is no committed
    // answer, so the verbatim decode is all the evidence there is.
    let no_close = with_raw("<think> amber is 7 and cobalt is 11, so the sum is 18");
    assert_eq!(answer_surface(&no_close), no_close.raw_text);

    // Branch (B): `</think>` present but the turn stopped right after it.
    let empty_tail = with_raw("<think> the sum is 18</think>\n  \n");
    assert_eq!(answer_surface(&empty_tail), empty_tail.raw_text);

    // The FIRST close is the boundary, matching `finalize.rs:171` and
    // `tools/mod.rs:990-992`. The engine's own stated reason is that committed
    // content may mention `</think>` literally; splitting at the last one then
    // discards the answer and fails a correct turn — the exact flake class this
    // file exists to remove. `split_once` is what makes this hold.
    let quotes_the_tag = with_raw(
        "<think> 7 + 11</think>\n\nThe sum is 18. Everything before the </think> marker was \
         scratch work.",
    );
    assert!(
        answer_surface(&quotes_the_tag).contains("18"),
        "answer_surface split at a `</think>` the model QUOTED inside its answer and threw the \
         answer away: {:?}",
        answer_surface(&quotes_the_tag),
    );

    // `num_tokens == 0` stays fatal by being empty rather than by panicking
    // here: an empty surface fails every assertion at the call site.
    assert!(answer_surface(&with_raw("")).is_empty());
}

/// Pins [`states_number`], which is what the probe reads the surface WITH.
///
/// Matters most on the fallback surface: when no answer was committed, the
/// oracle is the whole 500-1800 B decode, and a bare substring test over that
/// much text is where an accidental match lives.
#[test]
fn states_number_rejects_digits_inside_a_longer_number() {
    // The measured answer shapes. All five must keep matching, or the
    // tightening has broken a correct run instead of a wrong one.
    for good in [
        "The sum of amber (7) and cobalt (11) is **7 + 11 = 18**. \n\n**Answer:** \\boxed{18}",
        "The sum of amber (7) and cobalt (11) is 7 + 11 = 18. \n\n**Answer:** \\boxed{18}",
        "the answer is 18",
        "18",
        "(18)",
    ] {
        assert!(states_number(good, "18"), "rejected a stated 18: {good:?}");
    }

    // THE MUTATION THIS EXISTS FOR: digits of 18 inside a longer number.
    for bad in [
        "318",
        "1.18",
        ".18",
        "2018",
        "180",
        "18.5 is not it",
        "x=118",
        // NEGATIVES. A corrupted turn that concludes `-18` is mathematically
        // wrong — 7 + 11 is not -18 — and a sign glued to the digits used to
        // read as a clean boundary, so the oracle accepted it.
        "-18",
        "the sum is -18",
        "**Answer:** \\boxed{-18}",
        "17-18",
    ] {
        assert!(!states_number(bad, "18"), "accepted a non-answer: {bad:?}");
    }
    assert!(!states_number("\\boxed{-31}", "31"));
    assert!(!states_number("amber is -7", "7"));

    // Over-correction guard on the minus rule: only a sign ATTACHED to the
    // digits disqualifies. A subtraction and a markdown bullet both keep a
    // space, and both still state the number.
    assert!(states_number("31 - 18 = 13", "18"));
    assert!(states_number("- 18", "18"));
    // `+18` is still positive 18.
    assert!(states_number("+18", "18"));

    // A wrong total that merely contains the right digits is now rejected,
    // which is the whole point over the fallback surface.
    assert!(!states_number("the total is 3118", "18"));
    // …but a wrong total sitting NEXT to a correct statement still passes, and
    // that is fine: the probe asks whether the number was stated, not whether
    // the model also said other things.
    assert!(states_number("first I get 318, correcting to 18", "18"));

    // Multi-occurrence: one standalone hit anywhere is enough.
    assert!(states_number("318 ... 18", "18"));
    // Single digits get the same treatment — turn 1 asserts on "7".
    assert!(states_number("amber is 7.", "7"));
    assert!(!states_number("amber is 77.", "7"));
}

/// Memory-probe config: budget 128 force-closes a looping `<think>`;
/// max_new 512 leaves the post-`</think>` span free to state the actual number.
///
/// NOTE: neither knob makes the ANSWER land in `ChatResult.text` — see
/// [`answer_surface`]. The budget bounds reasoning length, nothing more.
fn memory_probe_chat_config() -> ChatConfig {
    ChatConfig {
        cache_salt: None,
        cache_owner_id: None,
        cache_root_owner_id: None,
        thinking_token_budget: Some(128),
        ..parity_chat_config(512)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs MLX_TEST_MODEL_PATH pointing to a real LFM2 checkpoint"]
async fn lfm2_paged_delta_memory_probe_parity() {
    let Some(src) = resolve_source_model() else {
        return;
    };

    let flat_dir = match clone_model_dir(&src, "lfm2-flat-memprobe", false) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for flat path: {e}"),
    };
    let paged_dir = match clone_model_dir(&src, "lfm2-paged-memprobe", true) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for paged path: {e}"),
    };

    let prompt1 = "Here are values to remember: amber = 7 and cobalt = 11. What is amber?";
    let user2 = "Add amber and cobalt together. What is the sum?";
    let user3 = "One more value: jade = 13. What is amber + cobalt + jade in total?";

    // Run PAGED first (turns 1, 2, 3), dispose it, then run the FLAT control
    // over the paged transcript (turns 2, 3) so only one model is resident at
    // a time (cuts peak CI VM RAM from ~5.1 GB to ~2.6 GB).
    let paged_model = Lfm2Model::load_from_dir(&paged_dir.to_string_lossy())
        .await
        .expect("failed to load paged-path LFM2 model");

    // ---- Turn 1: plant the values (fresh start on paged) ----
    // A trivial recall question rather than a "reply OK" instruction: this
    // checkpoint over-thinks meta-instructions and drags them into later
    // turns, poisoning the arithmetic probes.
    // No flat turn 1. Once the control is rebuilt from the paged transcript
    // below, a flat turn 1 is a 2.9s decode (of a 12s test) whose output and
    // session state are both discarded — A/B'd: the turn-2 and turn-3 controls
    // come out byte-identical with and without it, at `cached_tokens=0` either
    // way, because a fresh `chat_session_start` prompt does not prefix-match
    // the abandoned turn-1 history. It only adds a surface on which an
    // unrelated inference error can fail the gate.
    let r1_paged = paged_model
        .chat_session_start(
            vec![user_message(prompt1)],
            Some(memory_probe_chat_config()),
        )
        .await
        .expect("turn 1 paged chat_session_start failed");
    eprintln!(
        "[mem-probe] turn1: paged cached={} finish={} text={:?}",
        r1_paged.cached_tokens, r1_paged.finish_reason, r1_paged.text,
    );
    assert!(
        states_number(answer_surface(&r1_paged), "7"),
        "paged turn 1 could not even recall the just-planted value: {:?}",
        r1_paged.raw_text,
    );

    // ---- Turn 2 (DELTA): sum of the planted values ----
    let r2_paged = paged_model
        .chat_session_continue(
            vec![
                user_message(prompt1),
                assistant_message(&r1_paged),
                user_message(user2),
            ],
            Some(memory_probe_chat_config()),
        )
        .await
        .expect("turn 2 paged chat_session_continue failed");

    // ---- Turn 3 (DELTA): extend the context and re-derive ----
    let r3_paged = paged_model
        .chat_session_continue(
            vec![
                user_message(prompt1),
                assistant_message(&r1_paged),
                user_message(user2),
                assistant_message(&r2_paged),
                user_message(user3),
            ],
            Some(memory_probe_chat_config()),
        )
        .await
        .expect("turn 3 paged chat_session_continue failed");

    paged_model
        .dispose_for_test()
        .await
        .expect("failed to dispose paged-path LFM2 model");

    // ---- FLAT CONTROL over the paged transcript (turns 2 and 3) ----
    // The flat CONTROL is driven over the PAGED arm's transcript, not over its
    // own. Both arms are independent greedy decodes, and greedy trajectories on
    // this checkpoint are hardware-dependent (a 1-ULP kernel difference flips a
    // near-tie argmax — the file header documents one at token ~93 of turn 1).
    // Letting each arm generate its own turn-1/turn-2 replies gave the control a
    // DIFFERENT conversation by turn 3, so "flat says 31" was a second
    // independent lottery rather than a control: on the CI failure that
    // motivated this shape the arms' turn-3 prompts differed by 102 tokens.
    //
    // It is an EQUIVALENT-INFORMATION control, NOT a same-context one, and the
    // difference is measurable. Two known, DETERMINISTIC gaps — neither of which
    // reintroduces the compounding lottery above, since both are fixed given the
    // paged transcript:
    //
    //  - +1 token on this turn: `save_paged_history` drops the last generated
    //    token (it is never forwarded through the paged decode step, so keeping
    //    it would desync the KV), while the jinja template re-emits the
    //    `<|im_end|>` the paged delta builder never re-renders.
    //  - -423 tokens on turn 3: `chat_template.jinja` defaults
    //    `keep_past_thinking` to false and strips `content.split("</think>")[-1]`
    //    from every assistant that is not the LAST one. So a rebuilt turn-3
    //    prompt loses this turn's reasoning entirely (1817 B -> 125 B measured),
    //    where the paged arm keeps it in KV. The control still carries every
    //    FACT the probe asks about — the values live in the user turns and in
    //    the post-`</think>` answer — which is what "answer agreement" needs.
    //
    // Byte-level paged-vs-flat parity — including a short DELTA turn — stays
    // pinned by tests (a)/(a2)/(b2)/(c); this test's control exists for ANSWER
    // agreement only (see the header). Same idiom as
    // `lfm2_paged_prefill_bridge_cache_hit_ab_probe` below.
    //
    // On a `length` exit the +1 above is a real word piece rather than
    // `<|im_end|>`, because `save_paged_history` drops the last generated token
    // (never forwarded through the paged decode step) while `raw_text` keeps it.
    // NOT asserted against: whether this turn ends on `stop` or `length` is a
    // property of the RUNNER — this machine stops at 463 tokens, CI rambles past
    // the 512 cap on the same weights — so a `finish_reason` gate here fails the
    // suite on hardware rather than on behaviour. It is also incoherent to police
    // one token while accepting the 423-token strip above by design. Both are
    // bounded and deterministic given the transcript, and neither removes a FACT
    // the probe asks about, which is all an equivalent-information control owes.
    // `finish_reason` is logged instead, so a cap exit is visible when reading a
    // failure rather than silent.
    let flat_model = Lfm2Model::load_from_dir(&flat_dir.to_string_lossy())
        .await
        .expect("failed to load flat-path LFM2 model");
    let r2_flat = flat_model
        .chat_session_start(
            vec![
                user_message(prompt1),
                assistant_message(&r1_paged),
                user_message(user2),
            ],
            Some(memory_probe_chat_config()),
        )
        .await
        .expect("turn 2 flat control chat_session_start failed");
    let r3_flat = flat_model
        .chat_session_start(
            vec![
                user_message(prompt1),
                assistant_message(&r1_paged),
                user_message(user2),
                assistant_message(&r2_paged),
                user_message(user3),
            ],
            Some(memory_probe_chat_config()),
        )
        .await
        .expect("turn 3 flat control chat_session_start failed");
    flat_model
        .dispose_for_test()
        .await
        .expect("failed to dispose flat-path LFM2 model");

    eprintln!(
        "[mem-probe] turn2: flat cached={} text={:?} | paged cached={} text={:?}",
        r2_flat.cached_tokens, r2_flat.text, r2_paged.cached_tokens, r2_paged.text,
    );

    // Reachability: the paged delta must have warm-continued the live paged
    // request (a 0 here would mean a silent from-scratch re-prefill that
    // could mask the corruption this test exists to catch).
    assert!(
        r2_paged.cached_tokens > 0,
        "paged delta turn 2 reused nothing (cached_tokens=0) — the delta did not take the \
         paged warm-continue path",
    );
    // Content: the answer is derivable ONLY from turn-1 context. The
    // pre-fix corrupted continuation (empty flat attention KV) cannot
    // produce it.
    assert!(
        states_number(answer_surface(&r2_paged), "18"),
        "paged delta turn 2 lost the turn-1 context: expected the sum 18 in {:?}",
        r2_paged.raw_text,
    );
    // Answer-level parity with the forced-flat control (byte parity is
    // pinned at short lengths by tests (a)/(c) — see the header).
    assert!(
        states_number(answer_surface(&r2_flat), "18"),
        "flat control turn 2 disagrees with the paged answer (expected 18) on the SAME \
         context: finish={} num_tokens={} raw_text={:?}",
        r2_flat.finish_reason,
        r2_flat.num_tokens,
        r2_flat.raw_text,
    );

    eprintln!(
        "[mem-probe] turn3: flat cached={} text={:?} | paged cached={} text={:?}",
        r3_flat.cached_tokens, r3_flat.text, r3_paged.cached_tokens, r3_paged.text,
    );

    assert!(
        r3_paged.cached_tokens > r2_paged.cached_tokens,
        "paged delta turn 3 did not grow its reused prefix ({} -> {})",
        r2_paged.cached_tokens,
        r3_paged.cached_tokens,
    );
    assert!(
        states_number(answer_surface(&r3_paged), "31"),
        "paged delta turn 3 lost accumulated context: expected the sum 31 in {:?}",
        r3_paged.raw_text,
    );
    assert!(
        states_number(answer_surface(&r3_flat), "31"),
        "flat control turn 3 disagrees with the paged answer (expected 31) on the SAME \
         context: finish={} num_tokens={} raw_text={:?}",
        r3_flat.finish_reason,
        r3_flat.num_tokens,
        r3_flat.raw_text,
    );

    eprintln!(
        "[PASS] lfm2 paged-delta memory probe: paged answers correct (18, 31), flat control \
         agrees; paged cached {} -> {}",
        r2_paged.cached_tokens, r3_paged.cached_tokens,
    );
}

// ---------------------------------------------------------------------------
// Test (d2): the same memory probe driven entirely on the FLAT path, through
// `chat_session_continue`.
//
// THE COVERAGE HOLE THIS FILLS. Test (d) above rebuilds its flat control with
// `chat_session_start` — deliberately, because two independent greedy decodes
// diverge on this checkpoint and made the comparison a second lottery rather
// than a control. The side effect is that (d) no longer drives the flat
// warm-continue path with a CONTENT-sensitive prompt. What remains is test (c),
// which does exercise flat `chat_session_continue` but asserts flat == paged on
// "Say hi in one short word." — a prompt whose answer does not depend on turn-1
// context, so a regression that corrupted flat continuation in the same way on
// both arms would satisfy it.
//
// This closes that with a SINGLE-ARM content assertion: the flat path alone
// must still derive 18 and 31 from context it can only have through its live
// conv + attention caches. No cross-arm comparison, so no greedy lottery; no
// finish_reason, num_tokens, or byte-equality assertion, so nothing here varies
// with the runner. Same oracle as (d) — see [`answer_surface`].
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs MLX_TEST_MODEL_PATH pointing to a real LFM2 checkpoint"]
async fn lfm2_flat_delta_memory_probe_content() {
    let Some(src) = resolve_source_model() else {
        return;
    };

    let flat_dir = match clone_model_dir(&src, "lfm2-flat-memprobe-cont", false) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for flat path: {e}"),
    };
    let flat_model = Lfm2Model::load_from_dir(&flat_dir.to_string_lossy())
        .await
        .expect("failed to load flat-path LFM2 model");

    let user1 = "Here are values to remember: amber = 7 and cobalt = 11. What is amber?";
    let user2 = "Add amber and cobalt together. What is the sum?";
    let user3 = "One more value: jade = 13. What is amber + cobalt + jade in total?";
    let r1 = flat_model
        .chat_session_start(vec![user_message(user1)], Some(memory_probe_chat_config()))
        .await
        .expect("flat turn 1 chat_session_start failed");
    eprintln!(
        "[flat-mem-probe] turn1: finish={} text={:?}",
        r1.finish_reason, r1.text,
    );

    let r2 = flat_model
        .chat_session_continue(
            vec![
                user_message(user1),
                assistant_message(&r1),
                user_message(user2),
            ],
            Some(memory_probe_chat_config()),
        )
        .await
        .expect("flat turn 2 chat_session_continue failed");
    eprintln!(
        "[flat-mem-probe] turn2: cached={} text={:?}",
        r2.cached_tokens, r2.text,
    );
    assert!(
        states_number(answer_surface(&r2), "18"),
        "flat warm-continue turn 2 lost the turn-1 context: expected the sum 18 in {:?}",
        r2.raw_text,
    );

    let r3 = flat_model
        .chat_session_continue(
            vec![
                user_message(user1),
                assistant_message(&r1),
                user_message(user2),
                assistant_message(&r2),
                user_message(user3),
            ],
            Some(memory_probe_chat_config()),
        )
        .await
        .expect("flat turn 3 chat_session_continue failed");
    eprintln!(
        "[flat-mem-probe] turn3: cached={} text={:?}",
        r3.cached_tokens, r3.text,
    );
    assert!(
        states_number(answer_surface(&r3), "31"),
        "flat warm-continue turn 3 lost accumulated context: expected the sum 31 in {:?}",
        r3.raw_text,
    );

    // Reachability: a 0 here would mean the "continue" turns silently
    // re-prefilled from scratch, in which case the answers above prove nothing
    // about the flat caches this test exists to exercise.
    assert!(
        r2.cached_tokens > 0 && r3.cached_tokens > r2.cached_tokens,
        "flat deltas did not warm-continue (cached {} -> {}); the content assertions above did \
         not exercise the live flat conv + attention caches",
        r2.cached_tokens,
        r3.cached_tokens,
    );

    eprintln!(
        "[PASS] lfm2 FLAT warm-continue memory probe: answers correct (18, 31); cached {} -> {}",
        r2.cached_tokens, r3.cached_tokens,
    );
    flat_model
        .dispose_for_test()
        .await
        .expect("failed to dispose flat-path LFM2 model");
}

// ---------------------------------------------------------------------------
// Telemetry regression: LFM2 paged prefillTokensPerSecond must be full-prompt
// scale, not attention-suffix scale, on a warm cross-request prefix-cache hit.
//
// An identical resend cannot reuse carried state because the exact-match
// prefix lookup is capped at len-1; it therefore reprocesses the FULL prompt
// through Pass 1, so ttft measures full-prompt work.
// The pre-fix code divided that ttft into the attention SUFFIX
// (tokens.len()-cached_prefix_len), under-reporting prefill tok/s by the
// cache-hit ratio (~37 vs ~thousands). This guards the fix that uses the
// full-prompt count (tokens.len()) as the numerator.
// ---------------------------------------------------------------------------

/// Like `parity_chat_config` but with `report_performance: true` so the
/// returned `ChatResult.performance` is populated.
fn perf_chat_config(max_new_tokens: i32) -> ChatConfig {
    let mut cfg = parity_chat_config(max_new_tokens);
    cfg.report_performance = Some(true);
    cfg
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs MLX_TEST_MODEL_PATH pointing to a real LFM2 checkpoint"]
async fn lfm2_paged_prefill_tps_is_full_prompt_scale_on_warm_reuse() {
    let Some(src) = resolve_source_model() else {
        return;
    };

    // Paged adapter ON (the path with the telemetry bug).
    let paged_dir = match clone_model_dir(&src, "lfm2-paged-perf", true) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir for paged path: {e}"),
    };
    let paged_model = Lfm2Model::load_from_dir(&paged_dir.to_string_lossy())
        .await
        .expect("failed to load paged-path LFM2 model");

    // A reasonably long turn-1 prompt so the turn-2 cached prefix dwarfs the
    // new suffix — that is the regime where suffix-vs-full-prompt diverge.
    let prompt1 = "Write a short paragraph about the history of the printing press, \
                   covering Gutenberg, movable type, and the spread of literacy across \
                   Europe in the fifteenth and sixteenth centuries.";
    let _r1 = paged_model
        .chat_session_start(vec![user_message(prompt1)], Some(perf_chat_config(32)))
        .await
        .expect("turn 1 paged chat_session_start failed");

    // Turn 2: a FRESH paged session re-submitting the IDENTICAL prompt. On a
    // paged model the BlockAllocator reuses the content-addressed prefix, so
    // `cached_tokens` covers ~the whole prompt while the new attention suffix is
    // tiny. The len-1 exact-resend cap prevents the carried-state proof, so
    // paged prefill reprocesses the FULL prompt through Pass 1 and ttft stays
    // full-prompt scale.
    // This exercises the fresh-turn paged START path (`run_paged_turn` →
    // `paged_prefill`) that the telemetry fix touches. (The
    // `chat_session_continue` delta path now ALSO runs paged — see the
    // memory-probe test below — and shares the same telemetry hook.)
    let r2 = paged_model
        .chat_session_start(vec![user_message(prompt1)], Some(perf_chat_config(32)))
        .await
        .expect("turn 2 paged chat_session_start failed");

    let perf = r2
        .performance
        .expect("performance must be present when report_performance:true");

    eprintln!(
        "paged perf regression: prompt_tokens={} cached_tokens={} ttft_ms={:.2} \
         prefill_tps={:.2}",
        r2.prompt_tokens, r2.cached_tokens, perf.ttft_ms, perf.prefill_tokens_per_second,
    );

    // (b) The cache-hit context is still reported (warm reuse actually happened).
    assert!(
        r2.cached_tokens > 0,
        "expected a warm prefix-cache hit on turn 2 (cached_tokens>0), got {}",
        r2.cached_tokens,
    );

    // (a) prefill tok/s must be full-prompt scale. Reconstruct the full-prompt
    // and suffix expectations from the SAME ttft the engine measured, then
    // assert the reported value tracks the full prompt, not the suffix.
    //
    // ttft_ms can be ~0 only on a degenerate empty prefill; guard so the test
    // fails loudly rather than dividing by zero.
    assert!(
        perf.ttft_ms > 0.0,
        "ttft_ms must be positive for the throughput check, got {}",
        perf.ttft_ms,
    );
    let ttft_s = perf.ttft_ms / 1000.0;
    let full_prompt_tps = r2.prompt_tokens as f64 / ttft_s;
    let suffix_len = (r2.prompt_tokens as i64 - r2.cached_tokens as i64).max(0) as f64;
    let suffix_tps = suffix_len / ttft_s;

    // The reported value must be at least half the full-prompt rate. A
    // suffix-scale numerator (which is >5x smaller here, since cached_tokens
    // dominates) would fall far below this bar and fail.
    assert!(
        perf.prefill_tokens_per_second >= 0.5 * full_prompt_tps,
        "prefill_tokens_per_second ({:.2}) must be full-prompt scale (>= 0.5 * {:.2}); \
         a suffix-scale numerator would report ~{:.2}",
        perf.prefill_tokens_per_second,
        full_prompt_tps,
        suffix_tps,
    );
    paged_model
        .dispose_for_test()
        .await
        .expect("failed to dispose paged-path LFM2 model");
}

// ---------------------------------------------------------------------------
// A/B probe: cache-hit prefill actually reaches `forward_paged`'s
// `cached_prefix_len > 0` branch (the graph-native paged-attention bridge this
// change adds). Paired-process: run TWICE with
// MLX_LFM2_PAGED_PREFILL_PAGED_ATTENTION=1 (bridge on; default is OFF) and =0 and
// diff the printed raw_text (a single process cannot toggle the OnceLock-cached
// env var mid-run). Text is intentionally NOT asserted byte-identical — see below.
// ---------------------------------------------------------------------------
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs MLX_TEST_MODEL_PATH pointing to a real LFM2 checkpoint; run TWICE with \
            MLX_LFM2_PAGED_PREFILL_PAGED_ATTENTION=1 and =0 and diff the printed raw_text \
            (a single process cannot toggle the OnceLock-cached env var mid-run)"]
async fn lfm2_paged_prefill_bridge_cache_hit_ab_probe() {
    let Some(src) = resolve_source_model() else {
        return;
    };
    let dir = match clone_model_dir(&src, "lfm2-bridge-ab-probe", true) {
        Ok(p) => p,
        Err(e) => panic!("failed to clone model dir: {e}"),
    };
    let model = Lfm2Model::load_from_dir(&dir.to_string_lossy())
        .await
        .expect("failed to load LFM2 model");

    let user1 = "Name the five largest planets in our solar system, in order.";
    let r1 = model
        .chat_session_start(vec![user_message(user1)], Some(parity_chat_config(32)))
        .await
        .expect("turn 1 chat_session_start failed");
    eprintln!(
        "[bridge-ab] turn1: num_tokens={} finish={} raw_text={:?}",
        r1.num_tokens, r1.finish_reason, r1.raw_text
    );

    // Turn 2: a FRESH chat_session_start re-submitting the growing history
    // (a delta would also run paged now, but the fresh restart keeps this
    // probe's shape stable). The content-addressed prefix cache hits
    // (cached_tokens>0), driving run_paged_prefill_chunk's Pass 2 through
    // forward_paged with cached_prefix_len>0 -- the EXACT branch this fix
    // changes.
    let user2 = "Which of those is the closest to the sun?";
    let r2 = model
        .chat_session_start(
            vec![
                user_message(user1),
                assistant_message(&r1),
                user_message(user2),
            ],
            Some(parity_chat_config(32)),
        )
        .await
        .expect("turn 2 chat_session_start failed");
    eprintln!(
        "[bridge-ab] turn2: num_tokens={} cached_tokens={} finish={} raw_text={:?}",
        r2.num_tokens, r2.cached_tokens, r2.finish_reason, r2.raw_text
    );

    // Reachability gate only -- text is intentionally NOT asserted
    // byte-identical here. On the one checkpoint available
    // (lfm2.5-1.2b-thinking-mlx), greedy decode falls into degenerate repeat
    // loops that make text-level comparison unreliable; the bridge ON vs OFF
    // agree on the first handful of generated tokens then diverge (a small
    // kernel-level numerical difference cascading under greedy decode on a
    // near-tied logit distribution -- the accepted ~1-ULP paged-vs-flat class,
    // NOT a bug). `cached_tokens > 0` proves turn 2 reused a content-addressed
    // prefix and thus drove forward_paged's cached_prefix_len>0 branch.
    assert!(
        r2.cached_tokens > 0,
        "probe precondition: turn 2 must reuse a content-addressed prefix (cached_tokens=0)"
    );
    model
        .dispose_for_test()
        .await
        .expect("failed to dispose LFM2 model");
}

// ---------------------------------------------------------------------------
// Regression: a quantized LFM2 checkpoint loaded with NO config override must
// default to the block-paged decode path.
//
// The default is resolved in `Lfm2Inner::load_from_dir` after authoritative
// tensor-based storage classification (NOT config metadata), the same point
// that can force structurally incompatible sym8 checkpoints flat. This proves
// the compatible-quantized wiring end-to-end on real weights and
// guards against the default drifting back to the former flat-only policy.
// Because detection keys on tensors, a
// checkpoint whose `quantization` block lacks top-level `bits`/`mode` (per-layer
// only) is handled identically — the metadata shape is never consulted.
//
// Gated on its OWN env var so it only runs when the operator explicitly points
// at a QUANTIZED checkpoint; bf16 and quantized checkpoints now share the same
// default.
// ---------------------------------------------------------------------------
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs MLX_TEST_QUANTIZED_MODEL_PATH pointing to a real QUANTIZED LFM2 checkpoint"]
async fn lfm2_quantized_default_load_takes_paged_path() {
    let Ok(model_path) = std::env::var("MLX_TEST_QUANTIZED_MODEL_PATH") else {
        eprintln!(
            "skipping: MLX_TEST_QUANTIZED_MODEL_PATH unset (point it at a quantized LFM2 \
             checkpoint, e.g. an mxfp8/affine-4bit convert output)"
        );
        return;
    };
    if !Path::new(&model_path).exists() {
        eprintln!("skipping: MLX_TEST_QUANTIZED_MODEL_PATH does not exist: {model_path}");
        return;
    }

    // DEFAULT load — no config override, no clone. The on-disk config.json has
    // `use_block_paged_cache` unset; the loader must select paged even though
    // the weights carry `.scales` (sym8 remains the one forced-flat format).
    let model = Lfm2Model::load_from_dir(&model_path)
        .await
        .expect("failed to load quantized LFM2 model");

    assert!(
        model.has_block_paged_cache(),
        "a compatible quantized LFM2 checkpoint with use_block_paged_cache unset must default \
         to paged (has_block_paged_cache()==true)"
    );
    model
        .dispose_for_test()
        .await
        .expect("failed to dispose quantized LFM2 model");
}
