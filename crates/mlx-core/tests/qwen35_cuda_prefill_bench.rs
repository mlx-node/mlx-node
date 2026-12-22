//! End-to-end CUDA prefill benchmark for Qwen3.5/3.6 35B-A3B MoE and Qwen3.8-27B dense.
//!
//! Run on an NVIDIA GPU (e.g. DGX Spark / RTX Spark N1X `sm_121`) against local checkpoints:
//!
//! ```powershell
//! cargo test -p mlx-core --test qwen35_cuda_prefill_bench bench_qwen35_moe_real_prefill -- --ignored --exact --nocapture
//! cargo test -p mlx-core --test qwen35_cuda_prefill_bench bench_qwen38_dense_real_prefill -- --ignored --exact --nocapture
//! ```

use std::path::PathBuf;
use std::time::Instant;

use mlx_core::engine::types::ChatConfig;
use mlx_core::models::inkling2::{Inkling2LoadOptions, Inkling2Model};
use mlx_core::models::qwen3_5::model::{Qwen3_5Model, Qwen35LoadOptions};
use mlx_core::models::qwen3_5_moe::model::Qwen3_5MoeModel;
use mlx_core::tokenizer::ChatMessage;
use sha2::{Digest, Sha256};

fn default_model_path(env_key: &str, folder: &str) -> PathBuf {
    if let Ok(p) = std::env::var(env_key) {
        return PathBuf::from(p);
    }
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home)
        .join(".mlx-node")
        .join("models")
        .join(folder)
}

fn make_prompt(target_approx_tokens: usize, salt: usize) -> String {
    // Deterministic diverse prose+code paragraphs (~240 tokens each) so repeated
    // tokens don't collapse BPE and each run can be salted for cold prefill.
    let mut s = format!(
        "Document {salt}: analyze the following technical engineering specification and summarize the key design invariants in two sentences.\n\n"
    );
    let block = "In high-throughput transformer prefill on Blackwell GPUs, memory bandwidth, tensor core utilization, shared-memory bank-conflict elimination, warp-level asynchronous copies, grouped Mixture-of-Experts routing, and paged key-value cache layouts jointly determine time-to-first-token across 2K, 8K, and 32K contexts. ";
    // ~46 tokens per block; repeat until we reach target_approx_tokens.
    let reps = (target_approx_tokens / 46).max(1);
    for i in 0..reps {
        s.push_str(&format!("[sec-{salt}-{i}] {block}"));
    }
    s.push_str("\n\nSummarize the core bottlenecks concisely.");
    s
}

fn chat_cfg(max_new_tokens: i32, salt: &str) -> ChatConfig {
    ChatConfig {
        cache_salt: Some(salt.to_string()),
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
        reasoning_effort: Some("none".to_string()),
        thinking_token_budget: None,
        thinking_cycle_guard: None,
        thinking_end_text: None,
        include_reasoning: Some(false),
        report_performance: Some(true),
        perf_metrics: None,
        reuse_cache: Some(true),
        enable_mtp: Some(false),
        mtp_depth: None,
        mtp_adaptive_depth: None,
        prefix_breakpoint_hints: None,
        multimodal_content_order: None,
        image_max_pixels: None,
    }
}

fn user_msg(content: String) -> Vec<ChatMessage> {
    vec![ChatMessage {
        role: "user".to_string(),
        content,
        tool_calls: None,
        tool_call_id: None,
        is_error: None,
        reasoning_content: None,
        thinking_enabled: Some(false),
        images: None,
        audio: None,
    }]
}

fn sha_short(text: &str) -> String {
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    let d = h.finalize();
    format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        d[0], d[1], d[2], d[3], d[4], d[5]
    )
}

fn load_options() -> Qwen35LoadOptions {
    let kv_format = std::env::var("MLX_BENCH_KV_FORMAT").ok();
    let max_ctx = std::env::var("MLX_BENCH_MAX_CTX")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .or(Some(32768));
    Qwen35LoadOptions {
        kv_format,
        max_context_tokens: max_ctx,
        ..Default::default()
    }
}

fn inkling2_load_options() -> Inkling2LoadOptions {
    let kv_format = std::env::var("MLX_BENCH_KV_FORMAT").ok();
    let max_ctx = std::env::var("MLX_BENCH_MAX_CTX")
        .ok()
        .and_then(|s| s.parse::<i64>().ok())
        .or(Some(32768));
    Inkling2LoadOptions {
        draft_model_path: Some("none".to_string()),
        auto_load_draft: Some(false),
        kv_format,
        max_context_tokens: max_ctx,
        ..Default::default()
    }
}

async fn run_inkling2_bench(tag: &str, path: PathBuf) {
    assert!(path.exists(), "checkpoint not found: {}", path.display());
    let t_load = Instant::now();
    let model = Inkling2Model::load(
        path.to_string_lossy().into_owned(),
        Some(inkling2_load_options()),
    )
    .await
    .expect("failed to load Inkling2 model");
    eprintln!(
        "[{tag}] loaded {} in {:.2}s",
        path.display(),
        t_load.elapsed().as_secs_f64()
    );

    let _ = model
        .chat_session_start(user_msg(make_prompt(64, 0)), Some(chat_cfg(4, "warm0")))
        .await
        .expect("warmup0 failed");
    let _ = model
        .chat_session_start(user_msg(make_prompt(2048, 1)), Some(chat_cfg(4, "warm1")))
        .await
        .expect("warmup1 failed");

    let lengths: Vec<usize> = std::env::var("MLX_BENCH_LENGTHS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![2048, 8192]);

    for (idx, &target_len) in lengths.iter().enumerate() {
        let salt = format!("cold-{target_len}-{idx}");
        let t0 = Instant::now();
        let res = model
            .chat_session_start(
                user_msg(make_prompt(target_len, 300 + idx)),
                Some(chat_cfg(16, &salt)),
            )
            .await
            .expect("inkling2 prefill run failed");
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let perf = res.performance.expect("missing performance metrics");
        eprintln!(
            "[{tag}] target={target_len} prompt_tok={} gen_tok={} ttft={:.1}ms prefill={:.1} tok/s decode={:.2} tok/s wall={:.1}ms sha={} text={:?}",
            res.prompt_tokens,
            res.num_tokens,
            perf.ttft_ms,
            perf.prefill_tokens_per_second,
            perf.decode_tokens_per_second,
            wall_ms,
            sha_short(&res.text),
            res.text.chars().take(60).collect::<String>(),
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires local Inkling-2-Mini original checkpoint and CUDA GPU"]
async fn bench_inkling2_original_real_prefill() {
    let path = default_model_path("MLX_BENCH_INKLING2_ORIG_PATH", "inkling-2-mini-original");
    run_inkling2_bench("ink2-orig", path).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires local Inkling-2-Mini GGUF checkpoint and CUDA GPU"]
async fn bench_inkling2_gguf_real_prefill() {
    let path = if let Ok(p) = std::env::var("MLX_BENCH_INKLING2_GGUF_PATH") {
        PathBuf::from(p)
    } else {
        default_model_path("MLX_BENCH_INKLING2_GGUF_DIR", "inkling-2-mini-gguf")
            .join("Inkling-2-Mini-UD-Q4_K_XL.gguf")
    };
    run_inkling2_bench("ink2-gguf-xl", path).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires local Qwen3.5-35B-A3B checkpoint and CUDA GPU"]
async fn bench_qwen35_moe_real_prefill() {
    let path = default_model_path("MLX_BENCH_MOE_PATH", "qwen-agentworld-35b-a3b-gguf");
    assert!(path.exists(), "checkpoint not found: {}", path.display());
    let t_load = Instant::now();
    let model = Qwen3_5MoeModel::load(path.to_string_lossy().into_owned(), Some(load_options()))
        .await
        .expect("failed to load Qwen3.5 MoE model");
    eprintln!(
        "[moe-bench] loaded {} in {:.2}s",
        path.display(),
        t_load.elapsed().as_secs_f64()
    );

    // Warmup to compile NVRTC kernels and prime caches (short + one 2K chunk)
    let _ = model
        .chat_session_start(user_msg(make_prompt(64, 0)), Some(chat_cfg(4, "warm0")))
        .await
        .expect("warmup0 failed");
    let _ = model
        .chat_session_start(user_msg(make_prompt(2048, 1)), Some(chat_cfg(4, "warm1")))
        .await
        .expect("warmup1 failed");

    let lengths: Vec<usize> = std::env::var("MLX_BENCH_LENGTHS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![2048, 8192]);

    for (idx, &target_len) in lengths.iter().enumerate() {
        let salt = format!("cold-{target_len}-{idx}");
        let t0 = Instant::now();
        let res = model
            .chat_session_start(
                user_msg(make_prompt(target_len, 100 + idx)),
                Some(chat_cfg(16, &salt)),
            )
            .await
            .expect("prefill run failed");
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let perf = res.performance.expect("missing performance metrics");
        eprintln!(
            "[moe-bench] target={target_len} prompt_tok={} gen_tok={} ttft={:.1}ms prefill={:.1} tok/s decode={:.2} tok/s wall={:.1}ms sha={} text={:?}",
            res.prompt_tokens,
            res.num_tokens,
            perf.ttft_ms,
            perf.prefill_tokens_per_second,
            perf.decode_tokens_per_second,
            wall_ms,
            sha_short(&res.text),
            res.text.chars().take(60).collect::<String>(),
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires local Qwen3.8-27B checkpoint and CUDA GPU"]
async fn bench_qwen38_dense_real_prefill() {
    let path = default_model_path("MLX_BENCH_DENSE_PATH", "qwen3.8-27b-gguf");
    assert!(path.exists(), "checkpoint not found: {}", path.display());
    let t_load = Instant::now();
    let model = Qwen3_5Model::load(path.to_string_lossy().into_owned(), Some(load_options()))
        .await
        .expect("failed to load Qwen3.8-27B model");
    eprintln!(
        "[dense-bench] loaded {} in {:.2}s",
        path.display(),
        t_load.elapsed().as_secs_f64()
    );

    let _ = model
        .chat_session_start(user_msg(make_prompt(64, 0)), Some(chat_cfg(4, "warm0")))
        .await
        .expect("warmup0 failed");
    let _ = model
        .chat_session_start(user_msg(make_prompt(2048, 1)), Some(chat_cfg(4, "warm1")))
        .await
        .expect("warmup1 failed");

    let lengths: Vec<usize> = std::env::var("MLX_BENCH_LENGTHS")
        .ok()
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<usize>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![2048, 8192]);

    for (idx, &target_len) in lengths.iter().enumerate() {
        let salt = format!("cold-{target_len}-{idx}");
        let t0 = Instant::now();
        let res = model
            .chat_session_start(
                user_msg(make_prompt(target_len, 200 + idx)),
                Some(chat_cfg(16, &salt)),
            )
            .await
            .expect("prefill run failed");
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let perf = res.performance.expect("missing performance metrics");
        eprintln!(
            "[dense-bench] target={target_len} prompt_tok={} gen_tok={} ttft={:.1}ms prefill={:.1} tok/s decode={:.2} tok/s wall={:.1}ms sha={} text={:?}",
            res.prompt_tokens,
            res.num_tokens,
            perf.ttft_ms,
            perf.prefill_tokens_per_second,
            perf.decode_tokens_per_second,
            wall_ms,
            sha_short(&res.text),
            res.text.chars().take(60).collect::<String>(),
        );
    }
}
