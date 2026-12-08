//! Comprehensive unit and integration tests for `qwen3_moe`:
//! - HF per-expert BF16 checkpoint -> flat vs paged greedy parity, batched
//!   decode parity, and full `Qwen3MoeModel` chat session lifecycle
//! - Transformers v5 fused 3-D `experts.gate_up_proj` + `experts.down_proj`
//!   parity with HF per-expert layout
//! - MLX 4-bit quantized checkpoint with 8-bit `mlp.gate` per-layer override
//! - Mixed dense (`mlp_only_layers: [0]`) + MoE + `tie_word_embeddings: true`
//!   + `attention_bias: true` (both dense and quantized projections)
//! - Direct `qwen3moe` GGUF end-to-end (K-quants Q4_K/Q5_K/Q6_K, embedded
//!   GPT-2 tokenizer, omitted `expert_weights_norm` -> `norm_topk_prob: true`,
//!   `head_dim: 128`, file & dir resolution, stop tokens, flat vs paged parity)
//! - `Qwen3MoeRecipe` converter round-trips (BF16, 4-bit + 8-bit router gate,
//!   and `sym8`)
//! - Fail-loud validation guards (partial quant trios, missing norms/biases,
//!   unread GGUF tensors)

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use mlx_core::array::{DType, MxArray};
use mlx_core::convert::{ConversionOptions, convert_model};
use mlx_core::engine::checkpoint_source::CheckpointSource;
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::quantized_linear::LinearProj;
use mlx_core::tokenizer::ChatMessage;
use mlx_core::utils::gguf::{
    GgufMetaValue, GgufTensorType, NativeGgufFamily, check_gguf_headers, extract_config, parse_gguf,
};
use mlx_core::utils::gguf_plan::{ImportOptions, OutputRole, plan_gguf_import};
use mlx_core::utils::gguf_test_fixtures::{build_minimal_gguf, fixture_payload};
use mlx_core::utils::safetensors::{load_safetensors_lazy, save_safetensors};

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.to_string(),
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

use mlx_core::models::qwen3_moe::config::Qwen3MoeConfig;
use mlx_core::models::qwen3_moe::layer::Qwen3MoeMlp;
use mlx_core::models::qwen3_moe::model::{Qwen3MoeInner, Qwen3MoeModel};
use mlx_core::models::qwen3_moe::persistence::load_inner;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen3-moe-{tag}-{}-{}",
            std::process::id(),
            TEMP_SEQ.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Deterministic small seeded BF16 tensor generator so tests are reproducible and
// logits stay well-conditioned (zero NaN/Inf, clear argmax separation).
fn seeded_bf16(shape: &[i64], seed: u64, scale: f32) -> MxArray {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let vals: Vec<f32> = (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect();
    MxArray::from_float32(&vals, shape)
        .expect("from_float32")
        .astype(DType::BFloat16)
        .expect("cast bf16")
}

fn ones_bf16(shape: &[i64]) -> MxArray {
    MxArray::ones(shape, Some(DType::BFloat16)).expect("ones bf16")
}

fn affine_quantize(w: &MxArray, group_size: i32, bits: i32) -> (MxArray, MxArray, MxArray) {
    let mode = std::ffi::CString::new("affine").expect("cstring");
    let mut out_w: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_s: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let mut out_b: *mut mlx_sys::mlx_array = std::ptr::null_mut();
    let ok = unsafe {
        mlx_sys::mlx_quantize(
            w.as_raw_ptr(),
            group_size,
            bits,
            mode.as_ptr(),
            &mut out_w,
            &mut out_s,
            &mut out_b,
        )
    };
    assert!(ok, "mlx_quantize failed for bits={bits} gs={group_size}");
    let qw = MxArray::from_handle(out_w, "test_qw").expect("qw");
    let qs = MxArray::from_handle(out_s, "test_qs").expect("qs");
    let qb = MxArray::from_handle(out_b, "test_qb").expect("qb");
    MxArray::eval_arrays(&[&qw, &qs, &qb]).expect("eval quant");
    (qw, qs, qb)
}

/// Write a tiny ChatML WordLevel tokenizer + `tokenizer_config.json` with
/// `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, and enough tokens for chat
/// session tests.
fn write_chatml_tokenizer(dir: &Path, vocab_size: usize) {
    assert!(vocab_size >= 64);
    let mut vocab = serde_json::Map::new();
    for i in 0..vocab_size {
        let tok = match i {
            0 => "<unk>".to_string(),
            1 => "hello".to_string(),
            2 => "world".to_string(),
            3 => "user".to_string(),
            4 => "assistant".to_string(),
            5 => "system".to_string(),
            6 => "hi".to_string(),
            7 => "there".to_string(),
            60 => "<|endoftext|>".to_string(),
            61 => "<|im_start|>".to_string(),
            62 => "<|im_end|>".to_string(),
            63 => "\n".to_string(),
            other => format!("tok{other}"),
        };
        vocab.insert(tok, serde_json::json!(i));
    }
    let added = serde_json::json!([
        {"id": 60, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 61, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 62, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    ]);
    let tok_json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": "<unk>"
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_string_pretty(&tok_json).unwrap(),
    )
    .expect("write tokenizer.json");

    let tok_cfg = serde_json::json!({
        "eos_token": "<|im_end|>",
        "bos_token": "<|endoftext|>",
        "chat_template": "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    });
    fs::write(
        dir.join("tokenizer_config.json"),
        serde_json::to_string_pretty(&tok_cfg).unwrap(),
    )
    .expect("write tokenizer_config.json");
}

#[derive(Clone, Copy)]
struct SyntheticSpec {
    vocab_size: i32,
    hidden_size: i32,
    num_layers: i32,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    intermediate_size: i32,
    moe_intermediate_size: i32,
    num_experts: i32,
    num_experts_per_tok: i32,
    norm_topk_prob: bool,
    tie_word_embeddings: bool,
    attention_bias: bool,
    mlp_only_layer0: bool,
}

impl Default for SyntheticSpec {
    fn default() -> Self {
        Self {
            vocab_size: 128,
            hidden_size: 256,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_size: 256,
            moe_intermediate_size: 256,
            num_experts: 4,
            num_experts_per_tok: 2,
            norm_topk_prob: true,
            tie_word_embeddings: false,
            attention_bias: false,
            mlp_only_layer0: false,
        }
    }
}

fn build_config_json(spec: SyntheticSpec, use_paged: Option<bool>) -> serde_json::Value {
    let mlp_only: Vec<i32> = if spec.mlp_only_layer0 {
        vec![0]
    } else {
        vec![]
    };
    let mut cfg = serde_json::json!({
        "model_type": "qwen3_moe",
        "vocab_size": spec.vocab_size,
        "hidden_size": spec.hidden_size,
        "num_hidden_layers": spec.num_layers,
        "num_attention_heads": spec.num_heads,
        "num_key_value_heads": spec.num_kv_heads,
        "head_dim": spec.head_dim,
        "intermediate_size": spec.intermediate_size,
        "moe_intermediate_size": spec.moe_intermediate_size,
        "num_experts": spec.num_experts,
        "num_experts_per_tok": spec.num_experts_per_tok,
        "decoder_sparse_step": 1,
        "mlp_only_layers": mlp_only,
        "norm_topk_prob": spec.norm_topk_prob,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": spec.tie_word_embeddings,
        "attention_bias": spec.attention_bias,
        "eos_token_id": [62, 60],
        "bos_token_id": 60,
        "paged_cache_blocks": 64,
        "paged_cache_block_size": 16
    });
    if let Some(p) = use_paged {
        cfg["use_block_paged_cache"] = serde_json::json!(p);
    }
    cfg
}

fn build_hf_per_expert_tensors(spec: SyntheticSpec, seed_base: u64) -> HashMap<String, MxArray> {
    let mut w = HashMap::new();
    let h = spec.hidden_size as i64;
    let v = spec.vocab_size as i64;
    let q_dim = (spec.num_heads * spec.head_dim) as i64;
    let kv_dim = (spec.num_kv_heads * spec.head_dim) as i64;
    let hd = spec.head_dim as i64;
    let moe_ff = spec.moe_intermediate_size as i64;
    let dense_ff = spec.intermediate_size as i64;
    let e_cnt = spec.num_experts as usize;

    let mut s = seed_base;
    let mut next_seed = || {
        s += 1;
        s
    };

    w.insert(
        "model.embed_tokens.weight".into(),
        seeded_bf16(&[v, h], next_seed(), 0.08),
    );
    w.insert("model.norm.weight".into(), ones_bf16(&[h]));
    if !spec.tie_word_embeddings {
        w.insert(
            "lm_head.weight".into(),
            seeded_bf16(&[v, h], next_seed(), 0.08),
        );
    }

    for l in 0..spec.num_layers as usize {
        let p = format!("model.layers.{l}");
        w.insert(format!("{p}.input_layernorm.weight"), ones_bf16(&[h]));
        w.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones_bf16(&[h]),
        );
        w.insert(
            format!("{p}.self_attn.q_proj.weight"),
            seeded_bf16(&[q_dim, h], next_seed(), 0.05),
        );
        w.insert(
            format!("{p}.self_attn.k_proj.weight"),
            seeded_bf16(&[kv_dim, h], next_seed(), 0.05),
        );
        w.insert(
            format!("{p}.self_attn.v_proj.weight"),
            seeded_bf16(&[kv_dim, h], next_seed(), 0.05),
        );
        w.insert(
            format!("{p}.self_attn.o_proj.weight"),
            seeded_bf16(&[h, q_dim], next_seed(), 0.05),
        );
        w.insert(format!("{p}.self_attn.q_norm.weight"), ones_bf16(&[hd]));
        w.insert(format!("{p}.self_attn.k_norm.weight"), ones_bf16(&[hd]));

        if spec.attention_bias {
            w.insert(
                format!("{p}.self_attn.q_proj.bias"),
                seeded_bf16(&[q_dim], next_seed(), 0.02),
            );
            w.insert(
                format!("{p}.self_attn.k_proj.bias"),
                seeded_bf16(&[kv_dim], next_seed(), 0.02),
            );
            w.insert(
                format!("{p}.self_attn.v_proj.bias"),
                seeded_bf16(&[kv_dim], next_seed(), 0.02),
            );
            w.insert(
                format!("{p}.self_attn.o_proj.bias"),
                seeded_bf16(&[h], next_seed(), 0.02),
            );
        }

        let is_dense = spec.mlp_only_layer0 && l == 0;
        if is_dense {
            w.insert(
                format!("{p}.mlp.gate_proj.weight"),
                seeded_bf16(&[dense_ff, h], next_seed(), 0.05),
            );
            w.insert(
                format!("{p}.mlp.up_proj.weight"),
                seeded_bf16(&[dense_ff, h], next_seed(), 0.05),
            );
            w.insert(
                format!("{p}.mlp.down_proj.weight"),
                seeded_bf16(&[h, dense_ff], next_seed(), 0.05),
            );
        } else {
            w.insert(
                format!("{p}.mlp.gate.weight"),
                seeded_bf16(&[e_cnt as i64, h], next_seed(), 0.12),
            );
            for e in 0..e_cnt {
                w.insert(
                    format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                    seeded_bf16(&[moe_ff, h], next_seed(), 0.05),
                );
                w.insert(
                    format!("{p}.mlp.experts.{e}.up_proj.weight"),
                    seeded_bf16(&[moe_ff, h], next_seed(), 0.05),
                );
                w.insert(
                    format!("{p}.mlp.experts.{e}.down_proj.weight"),
                    seeded_bf16(&[h, moe_ff], next_seed(), 0.05),
                );
            }
        }
    }
    w
}

/// Run greedy prefill + `decode_steps` tokens on both flat and paged
/// `Qwen3MoeInner` instances and assert exact greedy token parity and
/// BF16-scale-accurate logit agreement (`abs_tol + rel_tol * max_abs`).
fn assert_flat_vs_paged_parity(
    flat: &mut Qwen3MoeInner,
    paged: &mut Qwen3MoeInner,
    prompt: &[u32],
    decode_steps: usize,
    abs_tol: f32,
    rel_tol: f32,
) {
    assert!(
        flat.paged_adapter.is_none(),
        "flat must have no paged adapter"
    );
    assert!(
        paged.paged_adapter.is_some(),
        "paged must have paged adapter"
    );

    // 1. Flat prefill
    let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let prompt_arr = MxArray::from_int32(&prompt_i32, &[1, prompt.len() as i64]).unwrap();
    let flat_prefill_logits = flat.forward(&prompt_arr).unwrap();
    let last_idx = (prompt.len() - 1) as i64;
    let flat_last = flat_prefill_logits
        .slice_axis(1, last_idx, last_idx + 1)
        .unwrap()
        .squeeze(Some(&[0, 1]))
        .unwrap();

    // 2. Paged prefill
    {
        let adapter = paged.paged_adapter.as_mut().unwrap();
        adapter.begin_request(0).expect("begin_request");
    }
    let paged_last = paged.run_paged_prefill_chunk(prompt, 0).unwrap();

    let flat_vals = flat_last
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let paged_vals = paged_last
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    assert_eq!(flat_vals.len(), paged_vals.len());
    assert!(
        flat_vals.iter().all(|v| v.is_finite()),
        "flat prefill NaN/Inf"
    );
    assert!(
        paged_vals.iter().all(|v| v.is_finite()),
        "paged prefill NaN/Inf"
    );

    let max_abs_flat = flat_vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let prefill_diff = flat_vals
        .iter()
        .zip(paged_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let prefill_bound = abs_tol + rel_tol * max_abs_flat;
    assert!(
        prefill_diff <= prefill_bound,
        "prefill max logit diff {prefill_diff} (max_abs={max_abs_flat}, rel={:.4}) exceeded bound {prefill_bound}",
        prefill_diff / max_abs_flat.max(1e-6)
    );

    let flat_tok = argmax(&flat_vals);
    let paged_tok = argmax(&paged_vals);
    assert_eq!(flat_tok, paged_tok, "prefill greedy token mismatch");

    // 3. Greedy decode steps
    let mut tok = flat_tok;
    for step in 0..decode_steps {
        let tok_arr = MxArray::from_int32(&[tok as i32], &[1, 1]).unwrap();
        let flat_step = flat
            .forward(&tok_arr)
            .unwrap()
            .squeeze(Some(&[0, 1]))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let paged_step = paged
            .run_paged_decode_step(tok)
            .unwrap()
            .squeeze(Some(&[0, 1]))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();

        assert!(
            flat_step.iter().all(|v| v.is_finite()),
            "flat step {step} NaN/Inf"
        );
        assert!(
            paged_step.iter().all(|v| v.is_finite()),
            "paged step {step} NaN/Inf"
        );

        let step_max_abs = flat_step.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let step_diff = flat_step
            .iter()
            .zip(paged_step.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let step_bound = abs_tol + rel_tol * step_max_abs;
        assert!(
            step_diff <= step_bound,
            "decode step {step} max logit diff {step_diff} (max_abs={step_max_abs}, rel={:.4}, flat_tok={}, paged_tok={}) exceeded bound {step_bound}",
            step_diff / step_max_abs.max(1e-6),
            argmax(&flat_step),
            argmax(&paged_step),
        );
        let f_next = argmax(&flat_step);
        let p_next = argmax(&paged_step);
        assert_eq!(f_next, p_next, "decode step {step} greedy token mismatch");
        tok = f_next;
    }

    let _ = paged.paged_adapter.as_mut().unwrap().release_all_requests();
}

fn argmax(vals: &[f32]) -> u32 {
    vals.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn prime_paged_seq(inner: &mut Qwen3MoeInner, seq_id: u32, prompt: &[u32]) -> Result<(), String> {
    let adapter = inner
        .paged_adapter
        .as_mut()
        .ok_or_else(|| "no paged adapter".to_string())?;
    adapter.begin_request(seq_id)?;
    adapter.activate_request(seq_id)?;
    let _ = inner
        .run_paged_prefill_chunk(prompt, 0)
        .map_err(|e| e.to_string())?;
    Ok(())
}

// ============================================================================
// 1. HF per-expert BF16: flat vs paged + batched parity + full chat session
// ============================================================================

#[tokio::test]
async fn hf_per_expert_bf16_flat_vs_paged_batched_and_chat_session() {
    let dir_flat = TempDir::new("hf-bf16-flat");
    let dir_paged = TempDir::new("hf-bf16-paged");
    let spec = SyntheticSpec::default();
    let tensors = build_hf_per_expert_tensors(spec, 100);

    for (d, paged_flag) in [(dir_flat.path(), false), (dir_paged.path(), true)] {
        fs::write(
            d.join("config.json"),
            serde_json::to_string_pretty(&build_config_json(spec, Some(paged_flag))).unwrap(),
        )
        .unwrap();
        write_chatml_tokenizer(d, spec.vocab_size as usize);
        let mut copy = tensors.clone();
        save_safetensors(d.join("model.safetensors"), &mut copy, None).unwrap();
    }

    let (mut flat_inner, _, _, _) = load_inner(dir_flat.path(), None).expect("load flat inner");
    if mlx_core::engine::persistence::paged_kv_backend_available() {
        let (mut paged_inner, _, _, _) =
            load_inner(dir_paged.path(), None).expect("load paged inner");
        assert_flat_vs_paged_parity(
            &mut flat_inner,
            &mut paged_inner,
            &[1, 2, 3, 4, 5, 6],
            4,
            0.05,
            0.02,
        );

        // Batched paged decode parity against serial single-row decode.
        let (mut batched, _, _, _) = load_inner(dir_paged.path(), None).expect("load batched");
        let (mut serial, _, _, _) = load_inner(dir_paged.path(), None).expect("load serial");
        let reqs = [
            (11u32, vec![1u32, 2, 3, 4]),
            (22u32, vec![6u32, 7, 1, 2, 3, 4, 5]),
        ];
        for (seq_id, prompt) in &reqs {
            prime_paged_seq(&mut batched, *seq_id, prompt).expect("prime batched");
            prime_paged_seq(&mut serial, *seq_id, prompt).expect("prime serial");
        }

        // Duplicate seq_id must fail and roll back without advancing counts.
        let before = (
            batched
                .paged_adapter
                .as_ref()
                .unwrap()
                .current_token_count_for(11),
            batched
                .paged_adapter
                .as_ref()
                .unwrap()
                .current_token_count_for(22),
        );
        assert!(
            batched
                .run_paged_decode_step_batched(&[(11, 5), (11, 6)])
                .is_err(),
            "duplicate seq_id must be rejected"
        );
        assert_eq!(
            (
                batched
                    .paged_adapter
                    .as_ref()
                    .unwrap()
                    .current_token_count_for(11),
                batched
                    .paged_adapter
                    .as_ref()
                    .unwrap()
                    .current_token_count_for(22),
            ),
            before
        );

        let batch_logits = batched
            .run_paged_decode_step_batched(&[(11, 5), (22, 7)])
            .expect("batched decode");
        assert_eq!(
            batch_logits.shape().unwrap().as_ref(),
            &[2, 1, spec.vocab_size as i64]
        );

        let mut serial_rows = Vec::new();
        for (seq_id, tok) in [(11u32, 5u32), (22u32, 7u32)] {
            serial
                .paged_adapter
                .as_mut()
                .unwrap()
                .activate_request(seq_id)
                .unwrap();
            serial_rows.push(serial.run_paged_decode_step(tok).unwrap());
        }
        let serial_logits =
            MxArray::concatenate_many(serial_rows.iter().collect(), Some(0)).unwrap();

        let batch_f32 = batch_logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let serial_f32 = serial_logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let max_diff = batch_f32
            .iter()
            .zip(serial_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= 0.05, "batched vs serial max diff {max_diff}");
        let v = spec.vocab_size as usize;
        assert_eq!(argmax(&batch_f32[..v]), argmax(&serial_f32[..v]));
        assert_eq!(argmax(&batch_f32[v..]), argmax(&serial_f32[v..]));
    }

    // End-to-end async `Qwen3MoeModel::load` + probes + chat session start/continue + dispose.
    let model = Qwen3MoeModel::load(dir_paged.path().to_string_lossy().into_owned())
        .await
        .expect("Qwen3MoeModel::load");
    assert_eq!(model.get_config().head_dim(), 128);
    assert_eq!(model.get_config().num_experts, 4);
    assert!(model.num_parameters() > 0);
    assert_eq!(
        model.model_assets_path(),
        dir_paged.path().to_string_lossy()
    );
    let limits = model.context_limits();
    assert_eq!(limits.trained_window_tokens, 4096);
    if model.has_block_paged_cache() {
        assert_eq!(limits.paged_block_capacity, 64);
        assert_eq!(limits.paged_block_size, 16);
        assert!(limits.effective_window_tokens > 0);
        assert!(model.max_concurrent_sequences() >= 1);
    }

    let chat_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        ..Default::default()
    };
    let turn1 = model
        .chat_session_start(vec![msg("user", "hello world")], Some(chat_cfg.clone()))
        .await
        .expect("chat_session_start");
    assert!(turn1.num_tokens > 0 && turn1.num_tokens <= 4);

    let msgs2 = vec![
        msg("user", "hello world"),
        msg("assistant", &turn1.text),
        msg("user", "hi there"),
    ];
    let turn2 = model
        .chat_session_continue(msgs2, Some(chat_cfg))
        .await
        .expect("chat_session_continue");
    assert!(turn2.num_tokens > 0 && turn2.num_tokens <= 4);

    model.dispose().await.expect("dispose");
}

// ============================================================================
// 2. Transformers v5 fused 3-D experts parity with HF per-expert BF16
// ============================================================================

#[test]
fn transformers_v5_fused_3d_experts_matches_per_expert() {
    let dir_per_expert = TempDir::new("per-expert");
    let dir_fused = TempDir::new("fused-3d");
    let spec = SyntheticSpec::default();
    let mut per_expert = build_hf_per_expert_tensors(spec, 200);

    // Build equivalent Transformers v5 fused 3-D map from the exact same tensors.
    let mut fused = HashMap::new();
    for (k, v) in &per_expert {
        if !k.contains(".mlp.experts.") {
            fused.insert(k.clone(), v.clone());
        }
    }
    for l in 0..spec.num_layers as usize {
        let p = format!("model.layers.{l}.mlp");
        let mut gate_up_per_e = Vec::new();
        let mut down_per_e = Vec::new();
        for e in 0..spec.num_experts as usize {
            let g = &per_expert[&format!("{p}.experts.{e}.gate_proj.weight")];
            let u = &per_expert[&format!("{p}.experts.{e}.up_proj.weight")];
            let d = &per_expert[&format!("{p}.experts.{e}.down_proj.weight")];
            gate_up_per_e.push(MxArray::concatenate(g, u, 0).unwrap());
            down_per_e.push(d.clone());
        }
        let gu_refs: Vec<&MxArray> = gate_up_per_e.iter().collect();
        let d_refs: Vec<&MxArray> = down_per_e.iter().collect();
        fused.insert(
            format!("{p}.experts.gate_up_proj.weight"),
            MxArray::stack(gu_refs, Some(0)).unwrap(),
        );
        fused.insert(
            format!("{p}.experts.down_proj.weight"),
            MxArray::stack(d_refs, Some(0)).unwrap(),
        );
    }

    for (d, map) in [
        (dir_per_expert.path(), &mut per_expert),
        (dir_fused.path(), &mut fused),
    ] {
        fs::write(
            d.join("config.json"),
            serde_json::to_string_pretty(&build_config_json(spec, Some(false))).unwrap(),
        )
        .unwrap();
        save_safetensors(d.join("model.safetensors"), map, None).unwrap();
    }

    let (mut inner_a, _, _, _) = load_inner(dir_per_expert.path(), None).unwrap();
    let (mut inner_b, _, _, _) = load_inner(dir_fused.path(), None).unwrap();
    let prompt = MxArray::from_int32(&[1, 2, 3, 4], &[1, 4]).unwrap();
    let a = inner_a
        .forward(&prompt)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let b = inner_b
        .forward(&prompt)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let diff = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(diff < 1e-5, "fused 3-D vs per-expert logit diff {diff}");
}

#[tokio::test]
async fn transformers_v5_suffixless_experts_direct_load_matches_per_expert_bit_exact() {
    let dir_per_expert = TempDir::new("per-expert-suffixless-ref");
    let dir_suffixless = TempDir::new("fused-3d-suffixless");
    let spec = SyntheticSpec::default();
    let mut per_expert = build_hf_per_expert_tensors(spec, 205);

    // Build equivalent Transformers v5 suffixless fused 3-D checkpoint:
    // bare `model.layers.{l}.mlp.experts.gate_up_proj` and
    // `model.layers.{l}.mlp.experts.down_proj` (NO `.weight` suffix).
    let mut suffixless = HashMap::new();
    for (k, v) in &per_expert {
        if !k.contains(".mlp.experts.") {
            suffixless.insert(k.clone(), v.clone());
        }
    }
    for l in 0..spec.num_layers as usize {
        let p = format!("model.layers.{l}.mlp");
        let mut gate_up_per_e = Vec::new();
        let mut down_per_e = Vec::new();
        for e in 0..spec.num_experts as usize {
            let g = &per_expert[&format!("{p}.experts.{e}.gate_proj.weight")];
            let u = &per_expert[&format!("{p}.experts.{e}.up_proj.weight")];
            let d = &per_expert[&format!("{p}.experts.{e}.down_proj.weight")];
            gate_up_per_e.push(MxArray::concatenate(g, u, 0).unwrap());
            down_per_e.push(d.clone());
        }
        let gu_refs: Vec<&MxArray> = gate_up_per_e.iter().collect();
        let d_refs: Vec<&MxArray> = down_per_e.iter().collect();
        suffixless.insert(
            format!("{p}.experts.gate_up_proj"),
            MxArray::stack(gu_refs, Some(0)).unwrap(),
        );
        suffixless.insert(
            format!("{p}.experts.down_proj"),
            MxArray::stack(d_refs, Some(0)).unwrap(),
        );
    }
    assert!(
        !suffixless
            .keys()
            .any(|k| k.ends_with(".experts.gate_up_proj.weight")
                || k.ends_with(".experts.down_proj.weight")),
        "suffixless fixture must carry bare gate_up_proj / down_proj keys without .weight"
    );

    for (d, map) in [
        (dir_per_expert.path(), &mut per_expert),
        (dir_suffixless.path(), &mut suffixless),
    ] {
        fs::write(
            d.join("config.json"),
            serde_json::to_string_pretty(&build_config_json(spec, Some(false))).unwrap(),
        )
        .unwrap();
        write_chatml_tokenizer(d, spec.vocab_size as usize);
        save_safetensors(d.join("model.safetensors"), map, None).unwrap();
    }

    // 1. Verify bit-for-bit forward logit equality through `load_inner`.
    let (mut inner_ref, _, _, _) = load_inner(dir_per_expert.path(), None).unwrap();
    let (mut inner_bare, _, _, _) = load_inner(dir_suffixless.path(), None).unwrap();
    let prompt = MxArray::from_int32(&[1, 2, 3, 4], &[1, 4]).unwrap();
    let logits_ref = inner_ref.forward(&prompt).unwrap();
    let logits_bare = inner_bare.forward(&prompt).unwrap();
    logits_ref.eval();
    logits_bare.eval();
    assert_eq!(
        logits_bare.to_uint16_native().unwrap().to_vec(),
        logits_ref.to_uint16_native().unwrap().to_vec(),
        "suffixless Transformers v5 fused 3-D experts must match per-expert HF checkpoint bit-for-bit"
    );

    // 2. Verify full direct async SafeTensors loader (`Qwen3MoeModel::load`)
    //    and deterministic greedy chat output parity.
    let model_ref = Qwen3MoeModel::load(dir_per_expert.path().to_string_lossy().into_owned())
        .await
        .expect("Qwen3MoeModel::load per-expert reference");
    let model_bare = Qwen3MoeModel::load(dir_suffixless.path().to_string_lossy().into_owned())
        .await
        .expect("Qwen3MoeModel::load suffixless Transformers v5");
    assert_eq!(model_bare.num_parameters(), model_ref.num_parameters());

    let chat_cfg = ChatConfig {
        max_new_tokens: Some(4),
        temperature: Some(0.0),
        ..Default::default()
    };
    let res_ref = model_ref
        .chat_session_start(vec![msg("user", "hello world")], Some(chat_cfg.clone()))
        .await
        .expect("reference chat_session_start");
    let res_bare = model_bare
        .chat_session_start(vec![msg("user", "hello world")], Some(chat_cfg))
        .await
        .expect("suffixless chat_session_start");
    assert_eq!(res_bare.num_tokens, res_ref.num_tokens);
    assert_eq!(res_bare.raw_text, res_ref.raw_text);
    assert_eq!(res_bare.text, res_ref.text);

    model_ref.dispose().await.expect("dispose ref model");
    model_bare
        .dispose()
        .await
        .expect("dispose suffixless model");
}

// ============================================================================
// 3. MLX 4-bit quantized checkpoint with 8-bit `mlp.gate` per-layer override
// ============================================================================

#[test]
fn mlx_quantized_4bit_with_8bit_router_gate_override() {
    let dir_flat = TempDir::new("mlx-4bit-flat");
    let dir_paged = TempDir::new("mlx-4bit-paged");
    let spec = SyntheticSpec::default();
    let raw = build_hf_per_expert_tensors(spec, 300);

    // Build MLX-style quantized checkpoint:
    // - default: affine 4-bit, group_size 64
    // - per-layer override: `model.layers.{l}.mlp.gate` -> affine 8-bit, group_size 64
    // - `lm_head` kept dense BF16
    let mut quant_tensors = HashMap::new();
    let mut quant_cfg = serde_json::json!({
        "bits": 4,
        "group_size": 64,
        "mode": "affine"
    });

    // Quantize embed_tokens (4-bit)
    let (ew, es, eb) = affine_quantize(&raw["model.embed_tokens.weight"], 64, 4);
    quant_tensors.insert("model.embed_tokens.weight".into(), ew);
    quant_tensors.insert("model.embed_tokens.scales".into(), es);
    quant_tensors.insert("model.embed_tokens.biases".into(), eb);

    quant_tensors.insert("model.norm.weight".into(), raw["model.norm.weight"].clone());
    quant_tensors.insert("lm_head.weight".into(), raw["lm_head.weight"].clone());

    for l in 0..spec.num_layers as usize {
        let p = format!("model.layers.{l}");
        for norm in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        ] {
            let k = format!("{p}.{norm}");
            quant_tensors.insert(k.clone(), raw[&k].clone());
        }
        // Attention projections: 4-bit default
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            let base = format!("{p}.self_attn.{proj}");
            let (qw, qs, qb) = affine_quantize(&raw[&format!("{base}.weight")], 64, 4);
            quant_tensors.insert(format!("{base}.weight"), qw);
            quant_tensors.insert(format!("{base}.scales"), qs);
            quant_tensors.insert(format!("{base}.biases"), qb);
        }
        // Router gate: 8-bit affine override (matching mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit)
        let gate_base = format!("{p}.mlp.gate");
        let (gw, gs, gb) = affine_quantize(&raw[&format!("{gate_base}.weight")], 64, 8);
        quant_tensors.insert(format!("{gate_base}.weight"), gw);
        quant_tensors.insert(format!("{gate_base}.scales"), gs);
        quant_tensors.insert(format!("{gate_base}.biases"), gb);
        quant_cfg[&gate_base] = serde_json::json!({ "bits": 8, "group_size": 64 });

        // Stacked 3-D switch_mlp experts: 4-bit default
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let per_e: Vec<&MxArray> = (0..spec.num_experts as usize)
                .map(|e| &raw[&format!("{p}.mlp.experts.{e}.{proj}.weight")])
                .collect();
            let stacked = MxArray::stack(per_e, Some(0)).unwrap();
            let (qw, qs, qb) = affine_quantize(&stacked, 64, 4);
            let base = format!("{p}.mlp.switch_mlp.{proj}");
            quant_tensors.insert(format!("{base}.weight"), qw);
            quant_tensors.insert(format!("{base}.scales"), qs);
            quant_tensors.insert(format!("{base}.biases"), qb);
        }
    }

    for (d, paged_flag) in [(dir_flat.path(), false), (dir_paged.path(), true)] {
        let mut cfg = build_config_json(spec, Some(paged_flag));
        cfg["quantization"] = quant_cfg.clone();
        fs::write(
            d.join("config.json"),
            serde_json::to_string_pretty(&cfg).unwrap(),
        )
        .unwrap();
        let mut copy = quant_tensors.clone();
        save_safetensors(d.join("model.safetensors"), &mut copy, None).unwrap();
    }

    let (mut flat, _, _, _) = load_inner(dir_flat.path(), None).expect("load 4-bit flat");
    // Verify router gate and experts are genuinely quantized (and gate is 8-bit!)
    for layer in &flat.layers {
        match &layer.mlp {
            Qwen3MoeMlp::SparseMoe(moe) => {
                assert!(matches!(moe.gate, LinearProj::Quantized(_)));
                assert!(moe.switch_mlp().is_quantized());
            }
            Qwen3MoeMlp::Dense(_) => panic!("expected MoE layer"),
        }
    }

    if mlx_core::engine::persistence::paged_kv_backend_available() {
        let (mut paged, _, _, _) = load_inner(dir_paged.path(), None).expect("load 4-bit paged");
        assert_flat_vs_paged_parity(&mut flat, &mut paged, &[2, 4, 6, 8, 10], 4, 0.05, 0.02);
    }
}

// ============================================================================
// 4. Mixed dense + MoE + tied embeddings + attention_bias (dense & quantized)
// ============================================================================

#[test]
fn mixed_dense_and_moe_tied_embeddings_and_attention_bias() {
    let dir_flat = TempDir::new("mixed-flat");
    let dir_paged = TempDir::new("mixed-paged");
    let spec = SyntheticSpec {
        tie_word_embeddings: true,
        attention_bias: true,
        mlp_only_layer0: true,
        norm_topk_prob: false,
        ..SyntheticSpec::default()
    };
    let tensors = build_hf_per_expert_tensors(spec, 400);
    assert!(!tensors.contains_key("lm_head.weight"));

    for (d, paged_flag) in [(dir_flat.path(), false), (dir_paged.path(), true)] {
        fs::write(
            d.join("config.json"),
            serde_json::to_string_pretty(&build_config_json(spec, Some(paged_flag))).unwrap(),
        )
        .unwrap();
        let mut copy = tensors.clone();
        save_safetensors(d.join("model.safetensors"), &mut copy, None).unwrap();
    }

    let (mut flat, _, _, _) = load_inner(dir_flat.path(), None).expect("load mixed flat");
    assert!(flat.lm_head.is_none(), "tied embeddings must drop lm_head");
    assert!(!flat.layers[0].is_moe_layer(), "layer 0 must be dense MLP");
    assert!(flat.layers[1].is_moe_layer(), "layer 1 must be sparse MoE");

    if mlx_core::engine::persistence::paged_kv_backend_available() {
        let (mut paged, _, _, _) = load_inner(dir_paged.path(), None).expect("load mixed paged");
        assert_flat_vs_paged_parity(&mut flat, &mut paged, &[1, 5, 9, 13], 3, 0.05, 0.02);
    }

    // Also verify quantized attention_bias=true attaches biases onto QuantizedLinear.
    let dir_qbias = TempDir::new("mixed-quant-bias");
    let mut q_tensors = HashMap::new();
    for (k, v) in &tensors {
        if k.ends_with(".q_proj.weight")
            || k.ends_with(".k_proj.weight")
            || k.ends_with(".v_proj.weight")
            || k.ends_with(".o_proj.weight")
        {
            let base = k.strip_suffix(".weight").unwrap();
            let (qw, qs, qb) = affine_quantize(v, 64, 4);
            q_tensors.insert(format!("{base}.weight"), qw);
            q_tensors.insert(format!("{base}.scales"), qs);
            q_tensors.insert(format!("{base}.biases"), qb);
        } else {
            q_tensors.insert(k.clone(), v.clone());
        }
    }
    let mut cfg = build_config_json(spec, Some(false));
    cfg["quantization"] = serde_json::json!({ "bits": 4, "group_size": 64, "mode": "affine" });
    fs::write(
        dir_qbias.path().join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    save_safetensors(
        dir_qbias.path().join("model.safetensors"),
        &mut q_tensors,
        None,
    )
    .unwrap();

    let (mut qbias_inner, _, _, _) = load_inner(dir_qbias.path(), None).expect("load quant bias");
    assert!(matches!(
        qbias_inner.layers[0].attention.q_proj,
        LinearProj::Quantized(_)
    ));
    let ids = MxArray::from_int32(&[1, 2, 3], &[1, 3]).unwrap();
    let logits = qbias_inner.forward(&ids).unwrap();
    let vals = logits.astype(DType::Float32).unwrap().to_float32().unwrap();
    assert!(vals.iter().all(|v| v.is_finite()));
}

// ============================================================================
// 5. Synthetic `qwen3moe` GGUF end-to-end (K-quants, GPT-2 tok, Splash MoE)
// ============================================================================

fn build_synthetic_qwen3moe_gguf(
    path: &Path,
    leading_dense_blocks: u32,
    extra_unknown_tensor: bool,
) {
    build_synthetic_qwen3moe_gguf_opts(path, leading_dense_blocks, false, extra_unknown_tensor);
}

fn build_synthetic_qwen3moe_gguf_opts(
    path: &Path,
    leading_dense_blocks: u32,
    qkv_only_bias: bool,
    extra_unknown_tensor: bool,
) {
    // 2L, H=256, I_moe=256, E=4, top_k=2, 4q/2kv, head_dim=128, vocab=64.
    // All 2D/3D K-quant shapes satisfy N % 64 == 0 and K % 256 == 0 so
    // `mlx_splash_moe_routed` + Tiled64 kernels activate cleanly on Metal!
    let vocab = 64usize;
    let mut tokens: Vec<String> = (0..vocab)
        .map(|i| match i {
            0 => "a".to_string(),
            1 => "b".to_string(),
            2 => "ab".to_string(),
            3 => "hello".to_string(),
            4 => "world".to_string(),
            5 => "user".to_string(),
            6 => "assistant".to_string(),
            7 => "\n".to_string(),
            60 => "<|endoftext|>".to_string(),
            61 => "<|im_start|>".to_string(),
            62 => "<|im_end|>".to_string(),
            other => format!("t{other}"),
        })
        .collect();
    let mut token_types = vec![1i32; vocab];
    token_types[60] = 3; // control
    token_types[61] = 3;
    token_types[62] = 3;
    let _ = &mut tokens;

    let mut metadata: Vec<(&str, GgufMetaValue)> = vec![
        (
            "general.architecture",
            GgufMetaValue::String("qwen3moe".into()),
        ),
        ("qwen3moe.embedding_length", GgufMetaValue::Uint32(256)),
        ("qwen3moe.block_count", GgufMetaValue::Uint32(2)),
        ("qwen3moe.attention.head_count", GgufMetaValue::Uint32(4)),
        (
            "qwen3moe.attention.head_count_kv",
            GgufMetaValue::Uint32(2),
        ),
        ("qwen3moe.attention.key_length", GgufMetaValue::Uint32(128)),
        ("qwen3moe.context_length", GgufMetaValue::Uint32(4096)),
        ("qwen3moe.expert_count", GgufMetaValue::Uint32(4)),
        ("qwen3moe.expert_used_count", GgufMetaValue::Uint32(2)),
        (
            "qwen3moe.expert_feed_forward_length",
            GgufMetaValue::Uint32(256),
        ),
        (
            "qwen3moe.attention.layer_norm_rms_epsilon",
            GgufMetaValue::Float32(1e-6),
        ),
        (
            "qwen3moe.rope.freq_base",
            GgufMetaValue::Float32(1_000_000.0),
        ),
        // Intentionally OMIT `qwen3moe.expert_weights_norm` (must default to
        // `norm_topk_prob: true` just like real Qwen3-30B-A3B GGUFs!).
        (
            "tokenizer.ggml.model",
            GgufMetaValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre",
            GgufMetaValue::String("qwen2".into()),
        ),
        ("tokenizer.ggml.tokens", GgufMetaValue::ArrayString(tokens)),
        (
            "tokenizer.ggml.token_type",
            GgufMetaValue::ArrayI32(token_types),
        ),
        (
            "tokenizer.ggml.merges",
            GgufMetaValue::ArrayString(vec!["a b".to_string()]),
        ),
        ("tokenizer.ggml.eos_token_id", GgufMetaValue::Uint32(62)),
        ("tokenizer.ggml.bos_token_id", GgufMetaValue::Uint32(60)),
        (
            "tokenizer.chat_template",
            GgufMetaValue::String(
                "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}".into(),
            ),
        ),
    ];
    if leading_dense_blocks > 0 {
        metadata.push((
            "qwen3moe.leading_dense_block_count",
            GgufMetaValue::Uint32(leading_dense_blocks),
        ));
        metadata.push(("qwen3moe.feed_forward_length", GgufMetaValue::Uint32(256)));
    }

    // Tensor descriptors (ggml innermost-first dimensions).
    let mut specs: Vec<(String, Vec<u64>, GgufTensorType)> = vec![
        (
            "token_embd.weight".into(),
            vec![256, 64],
            GgufTensorType::Q4K,
        ),
        ("output.weight".into(), vec![256, 64], GgufTensorType::Q6K),
        ("output_norm.weight".into(), vec![256], GgufTensorType::F32),
    ];
    for l in 0..2u32 {
        specs.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![256],
            GgufTensorType::F32,
        ));
        specs.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![256],
            GgufTensorType::F32,
        ));
        specs.push((
            format!("blk.{l}.attn_q_norm.weight"),
            vec![128],
            GgufTensorType::F32,
        ));
        specs.push((
            format!("blk.{l}.attn_k_norm.weight"),
            vec![128],
            GgufTensorType::F32,
        ));
        specs.push((
            format!("blk.{l}.attn_q.weight"),
            vec![256, 512],
            GgufTensorType::Q4K,
        ));
        specs.push((
            format!("blk.{l}.attn_k.weight"),
            vec![256, 256],
            GgufTensorType::Q6K,
        ));
        specs.push((
            format!("blk.{l}.attn_v.weight"),
            vec![256, 256],
            GgufTensorType::Q6K,
        ));
        specs.push((
            format!("blk.{l}.attn_output.weight"),
            vec![512, 256],
            GgufTensorType::Q4K,
        ));
        if l < leading_dense_blocks {
            specs.push((
                format!("blk.{l}.ffn_gate.weight"),
                vec![256, 256],
                GgufTensorType::Q4K,
            ));
            specs.push((
                format!("blk.{l}.ffn_up.weight"),
                vec![256, 256],
                GgufTensorType::Q5K,
            ));
            specs.push((
                format!("blk.{l}.ffn_down.weight"),
                vec![256, 256],
                GgufTensorType::Q6K,
            ));
        } else {
            specs.push((
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![256, 4],
                GgufTensorType::F32,
            ));
            specs.push((
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![256, 256, 4],
                GgufTensorType::Q4K,
            ));
            specs.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![256, 256, 4],
                GgufTensorType::Q5K,
            ));
            specs.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![256, 256, 4],
                GgufTensorType::Q6K,
            ));
        }
    }
    if qkv_only_bias {
        // Append after weights so weight payloads stay bit-identical to the
        // unbiased GGUF; deliberately omit `attn_output.bias` (QKV-only).
        for l in 0..2u32 {
            specs.push((
                format!("blk.{l}.attn_q.bias"),
                vec![512],
                GgufTensorType::F32,
            ));
            specs.push((
                format!("blk.{l}.attn_k.bias"),
                vec![256],
                GgufTensorType::F32,
            ));
            specs.push((
                format!("blk.{l}.attn_v.bias"),
                vec![256],
                GgufTensorType::F32,
            ));
        }
    }
    if extra_unknown_tensor {
        specs.push((
            "blk.0.mystery_tensor.weight".into(),
            vec![256],
            GgufTensorType::F32,
        ));
    }

    let payloads: Vec<Vec<u8>> = specs
        .iter()
        .enumerate()
        .map(|(i, (name, dims, ty))| {
            let elements = dims.iter().product::<u64>() as usize;
            if name.ends_with("_norm.weight") {
                // Keep RMSNorm weights close to 1.0 so logits stay clean.
                vec![1.0f32; elements]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect()
            } else if name.ends_with(".attn_q.bias") {
                vec![0.25f32; elements]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect()
            } else if name.ends_with(".attn_k.bias") {
                vec![-0.125f32; elements]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect()
            } else if name.ends_with(".attn_v.bias") {
                vec![0.5f32; elements]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect()
            } else {
                fixture_payload(*ty, elements, 900 + i as u64)
            }
        })
        .collect();
    let descriptors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = specs
        .iter()
        .zip(&payloads)
        .map(|((name, dims, ty), data)| (name.as_str(), dims.as_slice(), *ty, data.as_slice()))
        .collect();
    fs::write(path, build_minimal_gguf(&metadata, &descriptors)).expect("write gguf");
}

#[tokio::test]
async fn synthetic_qwen3moe_gguf_end_to_end() {
    let work = TempDir::new("gguf-e2e");
    let gguf_dir = work.path().join("model_gguf");
    fs::create_dir_all(&gguf_dir).unwrap();
    let gguf_path = gguf_dir.join("qwen3-moe-tiny-Q4_K_M.gguf");
    build_synthetic_qwen3moe_gguf(&gguf_path, 0, false);

    // 1. Header detection + extract_config checks
    let parsed = parse_gguf(&gguf_path).expect("parse gguf");
    check_gguf_headers(gguf_dir.to_string_lossy().into_owned()).expect("check_gguf_headers");
    let extracted = extract_config(&parsed.metadata).expect("extract_config");
    assert_eq!(extracted["model_type"], "qwen3_moe");
    assert_eq!(
        extracted["head_dim"], 128,
        "must use attention.key_length=128, not 256/4=64"
    );
    assert_eq!(
        extracted["norm_topk_prob"], true,
        "omitted qwen3moe.expert_weights_norm must default to true"
    );
    assert_eq!(extracted["decoder_sparse_step"], 1);
    assert_eq!(extracted["mlp_only_layers"], serde_json::json!([]));

    // 2. Plan check: stop tokens include `<|im_end|>` (62) and `<|endoftext|>` (60),
    //    and `tie_word_embeddings` is false because `output.weight` exists.
    let plan_opts = ImportOptions {
        import_k_quants: true,
        ..Default::default()
    };
    let plan = plan_gguf_import(&parsed, &gguf_path, &plan_opts, OutputRole::Primary)
        .expect("plan_gguf_import");
    assert_eq!(plan.config.as_ref().unwrap()["tie_word_embeddings"], false);
    assert!(plan.stop_token_ids.contains(&62));
    assert!(plan.stop_token_ids.contains(&60));

    // 3. Resolve both direct `.gguf` file path AND directory containing `.gguf`
    let cache_dir = work.path().join("cache");
    let src_file =
        CheckpointSource::resolve_in(&gguf_path, NativeGgufFamily::Qwen3Moe, Some(&cache_dir))
            .await
            .expect("resolve direct .gguf file");
    assert!(matches!(src_file, CheckpointSource::Gguf(_)));
    let gen_cfg_str = fs::read_to_string(src_file.asset_dir().join("generation_config.json"))
        .expect("generation_config.json emitted");
    let gen_cfg: serde_json::Value = serde_json::from_str(&gen_cfg_str).unwrap();
    let eos = gen_cfg["eos_token_id"].as_array().expect("eos array");
    assert!(eos.iter().any(|v| v.as_u64() == Some(62)));
    assert!(eos.iter().any(|v| v.as_u64() == Some(60)));

    let src_dir =
        CheckpointSource::resolve_in(&gguf_dir, NativeGgufFamily::Qwen3Moe, Some(&cache_dir))
            .await
            .expect("resolve directory containing .gguf");
    assert!(matches!(src_dir, CheckpointSource::Gguf(_)));
    src_dir.release_lease();

    // 4. Flat vs Paged parity directly on the GGUF preload (exercises K-quant
    //    embedding dtype alignment, Splash `mlx_splash_moe_routed`, and fused
    //    `qk_norm_rope_offsets`!).
    let preload_flat = match &src_file {
        CheckpointSource::Gguf(ckpt) => ckpt.preload_input(false),
        CheckpointSource::Dir(_) => unreachable!(),
    };
    let flat_asset_dir = TempDir::new("gguf-flat-overlay");
    for entry in fs::read_dir(src_file.asset_dir()).unwrap() {
        let entry = entry.unwrap();
        let dest = flat_asset_dir.path().join(entry.file_name());
        if entry.file_name() == "config.json" {
            let mut raw: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(entry.path()).unwrap()).unwrap();
            raw["use_block_paged_cache"] = serde_json::json!(false);
            fs::write(&dest, serde_json::to_string_pretty(&raw).unwrap()).unwrap();
        } else if entry.file_type().unwrap().is_file() {
            fs::copy(entry.path(), &dest).unwrap();
        }
    }
    let (mut flat_inner, _, _, _) =
        load_inner(flat_asset_dir.path(), Some(preload_flat)).expect("load GGUF flat");

    if mlx_core::engine::persistence::paged_kv_backend_available() {
        let preload_paged = match &src_file {
            CheckpointSource::Gguf(ckpt) => ckpt.preload_input(false),
            CheckpointSource::Dir(_) => unreachable!(),
        };
        let paged_asset_dir = TempDir::new("gguf-paged-overlay");
        for entry in fs::read_dir(src_file.asset_dir()).unwrap() {
            let entry = entry.unwrap();
            let dest = paged_asset_dir.path().join(entry.file_name());
            if entry.file_name() == "config.json" {
                let mut raw: serde_json::Value =
                    serde_json::from_str(&fs::read_to_string(entry.path()).unwrap()).unwrap();
                raw["use_block_paged_cache"] = serde_json::json!(true);
                raw["paged_cache_blocks"] = serde_json::json!(64);
                fs::write(&dest, serde_json::to_string_pretty(&raw).unwrap()).unwrap();
            } else if entry.file_type().unwrap().is_file() {
                fs::copy(entry.path(), &dest).unwrap();
            }
        }
        let (mut paged_inner, _, _, _) =
            load_inner(paged_asset_dir.path(), Some(preload_paged)).expect("load GGUF paged");

        // Verify `embed_tokens_aligned` aligns Q4_K F16 embedding output to BF16!
        let ids = MxArray::from_int32(&[0, 1, 2], &[1, 3]).unwrap();
        let emb_aligned = paged_inner.embed_tokens_aligned(&ids).unwrap();
        assert_eq!(emb_aligned.dtype().unwrap(), DType::BFloat16);

        assert_flat_vs_paged_parity(
            &mut flat_inner,
            &mut paged_inner,
            &[0, 1, 2, 3, 4],
            4,
            0.1,
            0.02,
        );
    }
    src_file.release_lease();

    // 5. Full async `Qwen3MoeModel::load` directly from `.gguf` path + chat session!
    let model = Qwen3MoeModel::load(gguf_path.to_string_lossy().into_owned())
        .await
        .expect("Qwen3MoeModel::load(.gguf)");
    assert_eq!(model.get_config().head_dim(), 128);
    assert!(model.get_config().norm_topk_prob);
    assert!(
        Path::new(&model.model_assets_path())
            .join("tokenizer.json")
            .exists(),
        "GGUF asset dir must contain reconstructed tokenizer.json"
    );
    let reply = model
        .chat_session_start(
            vec![msg("user", "hello")],
            Some(ChatConfig {
                max_new_tokens: Some(3),
                temperature: Some(0.0),
                ..Default::default()
            }),
        )
        .await
        .expect("GGUF chat_session_start");
    assert!(reply.num_tokens > 0 && reply.num_tokens <= 3);
    model.dispose().await.expect("dispose GGUF model");

    // 6. Verify `leading_dense_block_count = 1` -> `mlp_only_layers: [0]`, and
    //    verify unread/unknown tensor refusal!
    let dense_gguf = work.path().join("leading-dense.gguf");
    build_synthetic_qwen3moe_gguf(&dense_gguf, 1, false);
    let dense_parsed = parse_gguf(&dense_gguf).unwrap();
    let dense_cfg = extract_config(&dense_parsed.metadata).expect("extract_config");
    assert_eq!(dense_cfg["mlp_only_layers"], serde_json::json!([0]));
    assert!(plan_gguf_import(&dense_parsed, &dense_gguf, &plan_opts, OutputRole::Primary).is_ok());

    let bad_gguf = work.path().join("unknown-tensor.gguf");
    build_synthetic_qwen3moe_gguf(&bad_gguf, 0, true);
    let bad_parsed = parse_gguf(&bad_gguf).unwrap();
    let err = plan_gguf_import(&bad_parsed, &bad_gguf, &plan_opts, OutputRole::Primary)
        .expect_err("unknown tensor must be refused");
    assert!(
        err.to_string().contains("mystery_tensor"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn qkv_only_bias_gguf_loads_and_applies_bias() {
    let work = TempDir::new("gguf-qkv-bias");
    let unbiased_dir = work.path().join("unbiased");
    let biased_dir = work.path().join("qkv_biased");
    fs::create_dir_all(&unbiased_dir).unwrap();
    fs::create_dir_all(&biased_dir).unwrap();
    let unbiased_path = unbiased_dir.join("qwen3-moe-unbiased.gguf");
    let biased_path = biased_dir.join("qwen3-moe-qkv-bias.gguf");
    build_synthetic_qwen3moe_gguf_opts(&unbiased_path, 0, false, false);
    build_synthetic_qwen3moe_gguf_opts(&biased_path, 0, true, false);

    check_gguf_headers(biased_dir.to_string_lossy().into_owned())
        .expect("check_gguf_headers must accept QKV-only bias GGUF");
    let parsed = parse_gguf(&biased_path).expect("parse QKV-only bias GGUF");
    let plan = plan_gguf_import(
        &parsed,
        &biased_path,
        &ImportOptions {
            import_k_quants: true,
            ..Default::default()
        },
        OutputRole::Primary,
    )
    .expect("plan_gguf_import must accept QKV-only bias GGUF");
    assert_eq!(plan.config.as_ref().unwrap()["attention_bias"], true);

    let cache_dir = work.path().join("cache");
    let src_unbiased =
        CheckpointSource::resolve_in(&unbiased_path, NativeGgufFamily::Qwen3Moe, Some(&cache_dir))
            .await
            .expect("resolve unbiased GGUF");
    let src_biased =
        CheckpointSource::resolve_in(&biased_path, NativeGgufFamily::Qwen3Moe, Some(&cache_dir))
            .await
            .expect("resolve QKV-only bias GGUF");

    let load_flat = |src: &CheckpointSource, tag: &str| {
        let preload = match src {
            CheckpointSource::Gguf(ckpt) => ckpt.preload_input(false),
            CheckpointSource::Dir(_) => unreachable!(),
        };
        let overlay = TempDir::new(tag);
        for entry in fs::read_dir(src.asset_dir()).unwrap() {
            let entry = entry.unwrap();
            let dest = overlay.path().join(entry.file_name());
            if entry.file_name() == "config.json" {
                let mut raw: serde_json::Value =
                    serde_json::from_str(&fs::read_to_string(entry.path()).unwrap()).unwrap();
                raw["use_block_paged_cache"] = serde_json::json!(false);
                fs::write(&dest, serde_json::to_string_pretty(&raw).unwrap()).unwrap();
            } else if entry.file_type().unwrap().is_file() {
                fs::copy(entry.path(), &dest).unwrap();
            }
        }
        load_inner(overlay.path(), Some(preload)).expect("load_inner flat")
    };

    let (mut unbiased_inner, _, _, _) = load_flat(&src_unbiased, "qkv-unbiased-flat");
    let (mut biased_inner, _, _, _) = load_flat(&src_biased, "qkv-biased-flat");
    assert!(biased_inner.config.attention_bias);

    // K and V both use Q6_K and carry biases -> finalize_qkv_proj fuses K|V
    // including their biases, while unbiased O stays bias-free.
    assert!(
        biased_inner.layers[0].attention.kv_proj.is_some(),
        "Q6_K k_proj + v_proj with matching biases must still fuse into kv_proj"
    );
    let z_h = MxArray::zeros(&[1, 256], Some(DType::BFloat16)).unwrap();
    let z_q = MxArray::zeros(&[1, 512], Some(DType::BFloat16)).unwrap();
    let q0 = biased_inner.layers[0]
        .attention
        .q_proj
        .forward(&z_h)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let k0 = biased_inner.layers[0]
        .attention
        .k_proj
        .forward(&z_h)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let v0 = biased_inner.layers[0]
        .attention
        .v_proj
        .forward(&z_h)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let o0 = biased_inner.layers[0]
        .attention
        .o_proj
        .forward(&z_q)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    assert!(
        (q0[0] - 0.25).abs() < 1e-2,
        "q_proj bias mismatch: {}",
        q0[0]
    );
    assert!(
        (k0[0] - (-0.125)).abs() < 1e-2,
        "k_proj bias mismatch: {}",
        k0[0]
    );
    assert!(
        (v0[0] - 0.5).abs() < 1e-2,
        "v_proj bias mismatch: {}",
        v0[0]
    );
    assert!(
        o0.iter().all(|&v| v == 0.0),
        "o_proj must stay unbiased when attn_output.bias is absent"
    );

    // Forward logits must be finite and measurably shifted by the QKV biases.
    let ids = MxArray::from_int32(&[0, 1, 2, 3], &[1, 4]).unwrap();
    let unbiased_logits = unbiased_inner
        .forward(&ids)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let biased_logits = biased_inner
        .forward(&ids)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    assert!(biased_logits.iter().all(|v| v.is_finite()));
    let max_diff = unbiased_logits
        .iter()
        .zip(biased_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff > 1e-3,
        "QKV-only bias must affect forward logits (max_diff={max_diff})"
    );

    src_unbiased.release_lease();
    src_biased.release_lease();

    // Full async load + chat generation directly from the QKV-only bias GGUF.
    let model = Qwen3MoeModel::load(biased_path.to_string_lossy().into_owned())
        .await
        .expect("Qwen3MoeModel::load on QKV-only bias GGUF");
    let reply = model
        .chat_session_start(
            vec![msg("user", "hello")],
            Some(ChatConfig {
                max_new_tokens: Some(3),
                temperature: Some(0.0),
                ..Default::default()
            }),
        )
        .await
        .expect("chat_session_start on QKV-only bias GGUF");
    assert!(reply.num_tokens > 0 && reply.num_tokens <= 3);
    model.dispose().await.expect("dispose QKV-only bias model");
}

// ============================================================================
// 6. `Qwen3MoeRecipe` converter tests: BF16 stacking, 4-bit + 8-bit gate, sym8
// ============================================================================

#[tokio::test]
async fn qwen3_moe_converter_recipe_bf16_4bit_and_sym8_roundtrip() {
    let src = TempDir::new("convert-src");
    let out_bf16 = TempDir::new("convert-bf16");
    let out_q4 = TempDir::new("convert-q4");
    let out_sym8 = TempDir::new("convert-sym8");

    let spec = SyntheticSpec::default();
    let mut tensors = build_hf_per_expert_tensors(spec, 500);
    fs::write(
        src.path().join("config.json"),
        serde_json::to_string_pretty(&build_config_json(spec, Some(false))).unwrap(),
    )
    .unwrap();
    write_chatml_tokenizer(src.path(), spec.vocab_size as usize);
    save_safetensors(src.path().join("model.safetensors"), &mut tensors, None).unwrap();

    let make_opts =
        |out: &Path, quantize: bool, bits: Option<i32>, mode: Option<&str>| ConversionOptions {
            input_dir: src.path().to_string_lossy().into_owned(),
            output_dir: out.to_string_lossy().into_owned(),
            dtype: Some("bfloat16".to_string()),
            verbose: Some(false),
            model_type: Some("qwen3_moe".to_string()),
            quantize: Some(quantize),
            quant_bits: bits,
            quant_group_size: None,
            quant_mode: mode.map(str::to_string),
            quant_recipe: None,
            imatrix_path: None,
            quant_mxfp: None,
            quant_mtp: None,
        };

    // (a) BF16 conversion: stacks per-expert weights into `switch_mlp.*`
    //     without shifting norms by +1.0!
    let res_bf16 = convert_model(make_opts(out_bf16.path(), false, None, None))
        .await
        .expect("convert BF16");
    assert!(
        res_bf16
            .tensor_names
            .iter()
            .any(|k| k == "model.layers.0.mlp.switch_mlp.gate_proj.weight")
    );
    assert!(
        !res_bf16
            .tensor_names
            .iter()
            .any(|k| k.contains(".mlp.experts."))
    );
    let converted_bf16 = load_safetensors_lazy(out_bf16.path().join("model.safetensors")).unwrap();
    let norm_vals = converted_bf16["model.norm.weight"]
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    assert!(
        (norm_vals[0] - 1.0).abs() < 1e-3,
        "qwen3_moe norm must NOT receive Qwen3.5 +1 shift (got {})",
        norm_vals[0]
    );
    let (mut inner_bf16, _, _, _) = load_inner(out_bf16.path(), None).expect("load BF16 converted");
    let logits_bf16 = inner_bf16
        .forward(&MxArray::from_int32(&[1, 2, 3], &[1, 3]).unwrap())
        .unwrap();
    assert!(
        logits_bf16
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // (b) 4-bit affine quantization: emits 4-bit switch_mlp + 8-bit `mlp.gate` override!
    let _res_q4 = convert_model(make_opts(out_q4.path(), true, Some(4), Some("affine")))
        .await
        .expect("convert 4-bit");
    let q4_cfg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_q4.path().join("config.json")).unwrap())
            .unwrap();
    assert_eq!(q4_cfg["quantization"]["bits"], 4);
    assert_eq!(
        q4_cfg["quantization"]["language_model.model.layers.0.mlp.gate"]["bits"], 8,
        "router gate must receive automatic 8-bit affine override"
    );
    assert_eq!(
        q4_cfg["quantization"]["language_model.model.layers.1.mlp.gate"]["bits"],
        8
    );
    let model_q4 = Qwen3MoeModel::load(out_q4.path().to_string_lossy().into_owned())
        .await
        .expect("load 4-bit converted Qwen3MoeModel");
    let reply = model_q4
        .chat_session_start(
            vec![msg("user", "hello")],
            Some(ChatConfig {
                max_new_tokens: Some(3),
                temperature: Some(0.0),
                ..Default::default()
            }),
        )
        .await
        .expect("4-bit converted chat_session_start");
    assert!(reply.num_tokens > 0);
    model_q4.dispose().await.expect("dispose q4");

    // (c) sym8 quantization: 2-D attention -> sym8, 3-D switch_mlp -> affine-8,
    //     router gate -> affine-8, embed_tokens -> dense BF16.
    let _res_sym8 = convert_model(make_opts(out_sym8.path(), true, Some(8), Some("sym8")))
        .await
        .expect("convert sym8");
    let sym8_cfg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_sym8.path().join("config.json")).unwrap())
            .unwrap();
    assert_eq!(sym8_cfg["quantization"]["mode"], "sym8");
    assert_eq!(
        sym8_cfg["quantization"]["language_model.model.layers.0.mlp.switch_mlp.gate_proj"]["mode"],
        "affine"
    );
    assert_eq!(
        sym8_cfg["quantization"]["language_model.model.layers.0.mlp.gate"]["mode"],
        "affine"
    );
    if unsafe { mlx_sys::mlx_gpu_architecture_gen() } >= 17
        || mlx_core::accelerator::cuda_sym8_available()
    {
        let (mut inner_sym8, _, _, _) =
            load_inner(out_sym8.path(), None).expect("load sym8 converted");
        let logits_sym8 = inner_sym8
            .forward(&MxArray::from_int32(&[1, 2, 3], &[1, 3]).unwrap())
            .unwrap();
        assert!(
            logits_sym8
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .all(|v| v.is_finite())
        );
    } else {
        let err = match load_inner(out_sym8.path(), None) {
            Ok(_) => panic!("sym8 load must fail on pre-M5 / non-CUDA-SM80 host"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("gen >= 17"),
            "unexpected sym8 host error: {err}"
        );
    }
}

// ============================================================================
// 7. Fail-loud validation guards
// ============================================================================

#[test]
fn validation_rejects_missing_norm_bias_and_partial_quant_trio() {
    let spec = SyntheticSpec {
        attention_bias: true,
        ..SyntheticSpec::default()
    };

    // Missing q_norm.weight
    let dir_missing = TempDir::new("missing-qnorm");
    let mut tensors = build_hf_per_expert_tensors(spec, 600);
    tensors.remove("model.layers.0.self_attn.q_norm.weight");
    fs::write(
        dir_missing.path().join("config.json"),
        serde_json::to_string_pretty(&build_config_json(spec, Some(false))).unwrap(),
    )
    .unwrap();
    save_safetensors(
        dir_missing.path().join("model.safetensors"),
        &mut tensors,
        None,
    )
    .unwrap();
    let err = load_inner(dir_missing.path(), None)
        .err()
        .expect("missing q_norm must fail");
    assert!(err.to_string().contains("q_norm.weight"), "got: {err}");

    // Partial quantized switch_mlp trio (only gate_proj has .scales)
    let dir_partial = TempDir::new("partial-trio");
    let mut tensors = build_hf_per_expert_tensors(
        SyntheticSpec {
            attention_bias: false,
            ..SyntheticSpec::default()
        },
        601,
    );
    // Replace layer 0 individual experts with stacked switch_mlp, quantizing ONLY gate_proj.
    for e in 0..4usize {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            tensors.remove(&format!("model.layers.0.mlp.experts.{e}.{proj}.weight"));
        }
    }
    let dense_3d = seeded_bf16(&[4, 256, 256], 602, 0.05);
    let (qw, qs, qb) = affine_quantize(&dense_3d, 64, 4);
    tensors.insert("model.layers.0.mlp.switch_mlp.gate_proj.weight".into(), qw);
    tensors.insert("model.layers.0.mlp.switch_mlp.gate_proj.scales".into(), qs);
    tensors.insert("model.layers.0.mlp.switch_mlp.gate_proj.biases".into(), qb);
    tensors.insert(
        "model.layers.0.mlp.switch_mlp.up_proj.weight".into(),
        dense_3d.clone(),
    );
    tensors.insert(
        "model.layers.0.mlp.switch_mlp.down_proj.weight".into(),
        dense_3d,
    );

    let mut cfg = build_config_json(
        SyntheticSpec {
            attention_bias: false,
            ..SyntheticSpec::default()
        },
        Some(false),
    );
    cfg["quantization"] = serde_json::json!({ "bits": 4, "group_size": 64, "mode": "affine" });
    fs::write(
        dir_partial.path().join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    save_safetensors(
        dir_partial.path().join("model.safetensors"),
        &mut tensors,
        None,
    )
    .unwrap();
    let err = load_inner(dir_partial.path(), None)
        .err()
        .expect("partial switch_mlp quant trio must fail");
    assert!(
        err.to_string().contains("partially quantized"),
        "got: {err}"
    );
}

#[test]
fn yarn_rope_scaling_forward_produces_finite_logits() {
    let mut cfg_json = build_config_json(SyntheticSpec::default(), Some(false));
    cfg_json["rope_scaling"] = serde_json::json!({
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 32768
    });
    let cfg = Qwen3MoeConfig::from_json_str(&cfg_json.to_string()).expect("parse yarn config");
    let mut inner = Qwen3MoeInner::new(cfg).expect("construct yarn inner");
    let ids = MxArray::from_int32(&[1, 2, 3, 4], &[1, 4]).unwrap();
    let logits = inner.forward(&ids).expect("yarn forward");
    let vals = logits.astype(DType::Float32).unwrap().to_float32().unwrap();
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "YaRN forward produced NaN/Inf"
    );
}

// ============================================================================
// 8. Optimization parity tests (QKV/KV fusion, optional QK-norm, store
//    epilogues + INT8-act NAX prefill, cross-layer residual + chunked prefill)
// ============================================================================

#[test]
fn finalize_qkv_proj_dense_and_quantized_3way_and_2way_fallback_match_unfused() {
    use mlx_core::models::quantized_linear::QuantizedLinear;
    use mlx_core::models::qwen3_moe::attention::Qwen3MoeAttention;
    use mlx_core::nn::{Linear, RMSNorm};
    use mlx_core::transformer::KVCache;

    const H: i64 = 256;
    const NH: i32 = 4;
    const NKV: i32 = 2;
    const HD: i32 = 128;
    let q_dim = i64::from(NH * HD);
    let kv_dim = i64::from(NKV * HD);

    let x = seeded_bf16(&[1, 12, H], 910, 0.25);

    // 1. Dense BF16 with and without attention_bias -> 3-way qkv_proj merge.
    for with_bias in [false, true] {
        let mk_dense = |out: i64, seed: u64| {
            let w = seeded_bf16(&[out, H], seed, 0.04);
            let b = with_bias.then(|| seeded_bf16(&[out], seed + 100, 0.02));
            LinearProj::Standard(Linear::from_weights(&w, b.as_ref()).unwrap())
        };
        let o_w = seeded_bf16(&[H, q_dim], 915, 0.04);
        let o_b = with_bias.then(|| seeded_bf16(&[H], 1015, 0.02));
        let qn = RMSNorm::from_weight(&ones_bf16(&[i64::from(HD)]), Some(1e-6)).unwrap();
        let kn = RMSNorm::from_weight(&ones_bf16(&[i64::from(HD)]), Some(1e-6)).unwrap();

        let mut attn = Qwen3MoeAttention::from_loaded(
            mk_dense(q_dim, 911),
            mk_dense(kv_dim, 912),
            mk_dense(kv_dim, 913),
            LinearProj::Standard(Linear::from_weights(&o_w, o_b.as_ref()).unwrap()),
            Some(qn),
            Some(kn),
            NH,
            NKV,
            HD,
            1_000_000.0,
            None,
        )
        .unwrap();

        let unfused = attn
            .forward(&x, None, Some(&mut KVCache::new()))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();

        attn.finalize_qkv_proj().unwrap();
        assert!(
            attn.qkv_proj.is_some() && attn.qk_proj.is_none() && attn.kv_proj.is_none(),
            "dense BF16 (bias={with_bias}) must fuse 3-way qkv_proj"
        );
        // Idempotent second call.
        attn.finalize_qkv_proj().unwrap();
        assert!(attn.qkv_proj.is_some());

        let fused = attn
            .forward(&x, None, Some(&mut KVCache::new()))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let max_diff = unfused
            .iter()
            .zip(fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 2e-2,
            "dense 3-way qkv_proj (bias={with_bias}) max_diff={max_diff}"
        );
    }

    // 2. Quantized 3-way merge (all 4-bit affine) AND 2-way KV fallback
    //    (8-bit q_proj + 4-bit k_proj/v_proj).
    let mk_affine = |out: i64, bits: i32, seed: u64| {
        let w = seeded_bf16(&[out, H], seed, 0.04);
        let (qw, qs, qb) = affine_quantize(&w, 64, bits);
        LinearProj::Quantized(QuantizedLinear::new(
            qw,
            qs,
            Some(qb),
            None,
            64,
            bits,
            "affine".to_string(),
        ))
    };
    for (q_bits, expect_qkv, expect_kv) in [(4, true, false), (8, false, true)] {
        let mut attn = Qwen3MoeAttention::from_loaded(
            mk_affine(q_dim, q_bits, 921),
            mk_affine(kv_dim, 4, 922),
            mk_affine(kv_dim, 4, 923),
            LinearProj::Standard(
                Linear::from_weights(&seeded_bf16(&[H, q_dim], 924, 0.04), None).unwrap(),
            ),
            None, // Also exercises `use_qk_norm = false` (dense qwen3 reuse!)
            None,
            NH,
            NKV,
            HD,
            1_000_000.0,
            None,
        )
        .unwrap();

        let unfused = attn
            .forward(&x, None, Some(&mut KVCache::new()))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();

        attn.finalize_qkv_proj().unwrap();
        assert_eq!(attn.qkv_proj.is_some(), expect_qkv, "q_bits={q_bits}");
        assert!(attn.qk_proj.is_none(), "q_bits={q_bits}");
        assert_eq!(attn.kv_proj.is_some(), expect_kv, "q_bits={q_bits}");

        let fused = attn
            .forward(&x, None, Some(&mut KVCache::new()))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let max_diff = unfused
            .iter()
            .zip(fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 1e-2,
            "quantized merge (q_bits={q_bits}, no qk_norm) max_diff={max_diff}"
        );
    }
}

#[test]
fn t64_kquant_store_epilogue_and_int8_prefill_parity_vs_bf16() {
    use mlx_core::models::quant_dispatch::kquant_tile_rows;
    use mlx_core::models::quantized_linear::{MLPVariant, QuantizedLinear};
    use mlx_core::models::qwen3_moe::attention::Qwen3MoeAttention;
    use mlx_core::models::qwen3_moe::layer::Qwen3MoeDecoderLayer;
    use mlx_core::nn::{Embedding, Linear, RMSNorm};
    use mlx_core::transformer::Activations;

    // 2 layers: layer 0 dense MLP (exercises _swiglu + _res store epilogues +
    // INT8-act NAX prefill), layer 1 sparse MoE (exercises cross-layer Pending
    // residual fusion + fused QKV + o_proj _res + INT8-act prefill).
    // K=256, N multiples of 64/256, M=80 >= 65 so PreparedInt8Prefill activates on M5 Max!
    const H: i64 = 256;
    const INTER: i64 = 256;
    const NH: i32 = 4;
    const NKV: i32 = 2;
    const HD: i32 = 128;
    const VOCAB: i32 = 64;
    const SEQ_LEN: usize = 80;

    let make_t64_q4k = |n: i64, k: i64, seed: u64| -> QuantizedLinear {
        let w_cols = k * 4 / 32;
        let s_cols = k / 256 * 16;
        let b_cols = k / 256 * 2;
        let w_raw: Vec<u32> = (0..(n * w_cols) as usize)
            .map(|i| {
                let v = ((i as u64).wrapping_mul(2654435761).wrapping_add(seed) & 0xFFFF) as u32;
                (v << 16) | (v ^ 0x5A3C)
            })
            .collect();
        let w = kquant_tile_rows(&MxArray::from_uint32(&w_raw, &[n, w_cols]).unwrap(), 4).unwrap();
        let s_raw: Vec<u8> = (0..(n * s_cols) as usize)
            .map(|i| ((i as u64 + seed) % 7 + 1) as u8)
            .collect();
        let s = kquant_tile_rows(&MxArray::from_uint8(&s_raw, &[n, s_cols]).unwrap(), 16).unwrap();
        let b_vals: Vec<f32> = (0..(n * b_cols) as usize)
            .map(|i| 0.001 * (((i as u64 + seed) % 5 + 1) as f32))
            .collect();
        let b = kquant_tile_rows(
            &MxArray::from_float32(&b_vals, &[n, b_cols])
                .unwrap()
                .astype(DType::Float16)
                .unwrap(),
            2,
        )
        .unwrap();
        QuantizedLinear::new(w, s, Some(b), None, 32, 4, "q4k@t64".to_string())
    };

    let build_model = |activations: Activations| -> Qwen3MoeInner {
        let mut cfg_json = build_config_json(
            SyntheticSpec {
                hidden_size: H as i32,
                num_layers: 2,
                num_heads: NH,
                num_kv_heads: NKV,
                head_dim: HD,
                intermediate_size: INTER as i32,
                moe_intermediate_size: INTER as i32,
                num_experts: 4,
                num_experts_per_tok: 2,
                vocab_size: VOCAB,
                mlp_only_layer0: true,
                ..SyntheticSpec::default()
            },
            Some(true),
        );
        cfg_json["paged_cache_blocks"] = serde_json::json!(32);
        let cfg = Qwen3MoeConfig::from_json_str(&cfg_json.to_string()).unwrap();

        let mut embed = Embedding::new(VOCAB as u32, H as u32).unwrap();
        embed
            .set_weight(&seeded_bf16(&[i64::from(VOCAB), H], 700, 0.1))
            .unwrap();
        let final_norm = RMSNorm::from_weight(&ones_bf16(&[H]), Some(1e-6)).unwrap();
        let lm_head = Some(LinearProj::Standard(
            Linear::from_weights(&seeded_bf16(&[i64::from(VOCAB), H], 701, 0.05), None).unwrap(),
        ));

        let mut layers = Vec::new();
        for l in 0..2usize {
            let base = 800 + (l as u64) * 20;
            let q_dim = i64::from(NH * HD);
            let kv_dim = i64::from(NKV * HD);
            let mut attn = Qwen3MoeAttention::from_loaded(
                LinearProj::Quantized(make_t64_q4k(q_dim, H, base + 1)),
                LinearProj::Quantized(make_t64_q4k(kv_dim, H, base + 2)),
                LinearProj::Quantized(make_t64_q4k(kv_dim, H, base + 3)),
                LinearProj::Quantized(make_t64_q4k(H, q_dim, base + 4)),
                Some(RMSNorm::from_weight(&ones_bf16(&[i64::from(HD)]), Some(1e-6)).unwrap()),
                Some(RMSNorm::from_weight(&ones_bf16(&[i64::from(HD)]), Some(1e-6)).unwrap()),
                NH,
                NKV,
                HD,
                1_000_000.0,
                None,
            )
            .unwrap();
            attn.finalize_qkv_proj().unwrap();
            assert!(
                attn.qkv_proj.is_some(),
                "Tiled64 Q4_K q/k/v with 64-aligned rows must fuse 3-way"
            );

            let mlp = if l == 0 {
                let mut mv = MLPVariant::Quantized {
                    gate_proj: make_t64_q4k(INTER, H, base + 5),
                    up_proj: make_t64_q4k(INTER, H, base + 6),
                    down_proj: make_t64_q4k(H, INTER, base + 7),
                    gate_up: None,
                };
                mv.finalize_gate_up().unwrap();
                Qwen3MoeMlp::Dense(Box::new(mv))
            } else {
                let gate = LinearProj::Standard(
                    Linear::from_weights(&seeded_bf16(&[4, H], base + 8, 0.1), None).unwrap(),
                );
                let switch = mlx_core::moe::SwitchGLU {
                    gate_proj: mlx_core::moe::SwitchProj::Standard(
                        mlx_core::moe::SwitchLinear::from_weight(seeded_bf16(
                            &[4, INTER, H],
                            base + 9,
                            0.03,
                        )),
                    ),
                    up_proj: mlx_core::moe::SwitchProj::Standard(
                        mlx_core::moe::SwitchLinear::from_weight(seeded_bf16(
                            &[4, INTER, H],
                            base + 10,
                            0.03,
                        )),
                    ),
                    down_proj: mlx_core::moe::SwitchProj::Standard(
                        mlx_core::moe::SwitchLinear::from_weight(seeded_bf16(
                            &[4, H, INTER],
                            base + 11,
                            0.03,
                        )),
                    ),
                };
                Qwen3MoeMlp::SparseMoe(Box::new(
                    mlx_core::models::qwen3_moe::sparse_moe::Qwen3MoeSparseMoeBlock::from_loaded(
                        gate, switch, 4, 2, true,
                    )
                    .unwrap(),
                ))
            };

            layers.push(Qwen3MoeDecoderLayer::from_loaded(
                attn,
                mlp,
                RMSNorm::from_weight(&ones_bf16(&[H]), Some(1e-6)).unwrap(),
                RMSNorm::from_weight(&ones_bf16(&[H]), Some(1e-6)).unwrap(),
            ));
        }

        let mut inner =
            Qwen3MoeInner::from_loaded(cfg, embed, layers, final_norm, lm_head).unwrap();
        inner.activations = activations;
        if let Some(ref mut adapter) = inner.paged_adapter {
            adapter.set_activations(activations);
        }
        inner
    };

    let prompt: Vec<u32> = (0..SEQ_LEN)
        .map(|i| ((i * 7 + 3) % VOCAB as usize) as u32)
        .collect();
    let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let prompt_arr = MxArray::from_int32(&prompt_i32, &[1, SEQ_LEN as i64]).unwrap();

    // Compare Auto (INT8-act NAX prefill on M5 Max) vs Bf16 prefill on BOTH
    // flat and paged paths.
    let mut bf16_model = build_model(Activations::Bf16);
    let mut auto_model = build_model(Activations::Auto);

    let flat_bf16 = bf16_model
        .forward(&prompt_arr)
        .unwrap()
        .slice_axis(1, (SEQ_LEN - 1) as i64, SEQ_LEN as i64)
        .unwrap()
        .squeeze(Some(&[0, 1]))
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();

    let flat_auto = auto_model
        .forward(&prompt_arr)
        .unwrap()
        .slice_axis(1, (SEQ_LEN - 1) as i64, SEQ_LEN as i64)
        .unwrap()
        .squeeze(Some(&[0, 1]))
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();

    let peak = flat_bf16.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let max_flat_diff = flat_bf16
        .iter()
        .zip(flat_auto.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        flat_auto.iter().all(|v| v.is_finite()),
        "INT8 prefill produced non-finite logits"
    );
    assert!(
        max_flat_diff <= 0.05 * peak + 1e-2,
        "INT8-act Auto vs Bf16 flat prefill diverged: max_diff={max_flat_diff} peak={peak}"
    );

    if let Some(ref mut adapter) = auto_model.paged_adapter {
        adapter
            .prepare_turn(0, &prompt, SEQ_LEN as u32, false, &[], 0, false)
            .unwrap();
        let paged_auto = auto_model
            .run_paged_prefill_chunk(&prompt, 0)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let max_paged_vs_flat = paged_auto
            .iter()
            .zip(flat_auto.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_paged_vs_flat <= 2e-2,
            "paged Auto vs flat Auto diverged: max_diff={max_paged_vs_flat}"
        );
    }
}

#[test]
fn finalize_qkv_proj_2way_qk_fallback_matches_unfused_bit_exact() {
    use mlx_core::models::quant_dispatch::kquant_tile_rows;
    use mlx_core::models::quantized_linear::QuantizedLinear;
    use mlx_core::models::qwen3_moe::attention::Qwen3MoeAttention;
    use mlx_core::nn::{Linear, RMSNorm};
    use mlx_core::transformer::KVCache;

    const H: i64 = 256;
    const NH: i32 = 4;
    const NKV: i32 = 2;
    const HD: i32 = 128;
    let q_dim = i64::from(NH * HD);
    let kv_dim = i64::from(NKV * HD);

    let read_bf16_bits = |arr: &MxArray| -> Vec<u16> {
        arr.eval();
        arr.to_uint16_native().unwrap().to_vec()
    };

    let make_t64_kquant = |n: i64, k: i64, bits: i32, seed: u64| -> QuantizedLinear {
        let w_cols = k * i64::from(bits) / 32;
        let s_cols = k / 256 * 16;
        let b_cols = k / 256 * if bits == 6 { 1 } else { 2 };
        let w_raw: Vec<u32> = (0..(n * w_cols) as usize)
            .map(|i| {
                let v = ((i as u64).wrapping_mul(2654435761).wrapping_add(seed) & 0xFFFF) as u32;
                (v << 16) | (v ^ 0x5A3C)
            })
            .collect();
        let w = kquant_tile_rows(
            &MxArray::from_uint32(&w_raw, &[n, w_cols]).unwrap(),
            i64::from(bits),
        )
        .unwrap();
        let s = if bits == 6 {
            let s_raw: Vec<i8> = (0..(n * s_cols) as usize)
                .map(|i| (((i as u64 + seed) % 7) as i8) - 3)
                .collect();
            let s_arr = MxArray::from_int8(&s_raw, &[n, s_cols]).unwrap();
            kquant_tile_rows(&s_arr, 16).unwrap()
        } else {
            let s_raw: Vec<u8> = (0..(n * s_cols) as usize)
                .map(|i| ((i as u64 + seed) % 7 + 1) as u8)
                .collect();
            kquant_tile_rows(&MxArray::from_uint8(&s_raw, &[n, s_cols]).unwrap(), 16).unwrap()
        };
        let b_vals: Vec<f32> = (0..(n * b_cols) as usize)
            .map(|i| 0.001 * (((i as u64 + seed) % 5 + 1) as f32))
            .collect();
        let b = kquant_tile_rows(
            &MxArray::from_float32(&b_vals, &[n, b_cols])
                .unwrap()
                .astype(DType::Float16)
                .unwrap(),
            if bits == 6 { 1 } else { 2 },
        )
        .unwrap();
        let (group_size, mode) = if bits == 6 {
            (16, "q6k@t64")
        } else {
            (32, "q4k@t64")
        };
        QuantizedLinear::new(w, s, Some(b), None, group_size, bits, mode.to_string())
    };

    // 1. Mixed K-quant Tiled64: Q & K are Q4_K, V is Q6_K (mirrors Qwen3-8B-UD-Q4_K_XL.gguf).
    //    3-way Q|K|V and 2-way K|V both fail; 2-way Q|K must succeed and match unfused bit-for-bit!
    {
        let q_ql = make_t64_kquant(q_dim, H, 4, 1001).with_amax_key(Some("q_key".into()));
        let k_ql = make_t64_kquant(kv_dim, H, 4, 1002).with_amax_key(Some("k_key".into()));
        let v_ql = make_t64_kquant(kv_dim, H, 6, 1003);
        let o_ql = make_t64_kquant(H, q_dim, 4, 1004);
        let qn = RMSNorm::from_weight(&ones_bf16(&[i64::from(HD)]), Some(1e-6)).unwrap();
        let kn = RMSNorm::from_weight(&ones_bf16(&[i64::from(HD)]), Some(1e-6)).unwrap();

        let mut attn = Qwen3MoeAttention::from_loaded(
            LinearProj::Quantized(q_ql),
            LinearProj::Quantized(k_ql),
            LinearProj::Quantized(v_ql),
            LinearProj::Quantized(o_ql),
            Some(qn),
            Some(kn),
            NH,
            NKV,
            HD,
            1_000_000.0,
            None,
        )
        .unwrap();

        let x_decode = seeded_bf16(&[1, 1, H], 1010, 0.25);
        let x_prefill = seeded_bf16(&[1, 12, H], 1011, 0.25);
        let x_i8 = seeded_bf16(&[1, 80, H], 1012, 0.25);

        let unfused_decode = attn
            .forward(&x_decode, None, Some(&mut KVCache::new()))
            .unwrap();
        let unfused_prefill = attn
            .forward(&x_prefill, None, Some(&mut KVCache::new()))
            .unwrap();
        let unfused_i8 = attn
            .forward_with_options(&x_i8, None, Some(&mut KVCache::new()), None, true, None)
            .unwrap();

        attn.finalize_qkv_proj().unwrap();
        assert!(
            attn.qkv_proj.is_none(),
            "Q4_K/Q4_K/Q6_K must not 3-way fuse"
        );
        assert!(attn.qk_proj.is_some(), "Q4_K/Q4_K/Q6_K must 2-way Q|K fuse");
        assert!(
            attn.kv_proj.is_none(),
            "Q4_K/Q4_K/Q6_K must not 2-way K|V fuse"
        );
        assert_eq!(attn.q_proj_amax_key(), Some("q_key"));
        assert_eq!(attn.k_proj_amax_key(), Some("k_key"));
        // Idempotent second call.
        attn.finalize_qkv_proj().unwrap();
        assert!(attn.qk_proj.is_some());

        let fused_decode = attn
            .forward(&x_decode, None, Some(&mut KVCache::new()))
            .unwrap();
        let fused_prefill = attn
            .forward(&x_prefill, None, Some(&mut KVCache::new()))
            .unwrap();
        let fused_i8 = attn
            .forward_with_options(&x_i8, None, Some(&mut KVCache::new()), None, true, None)
            .unwrap();

        assert_eq!(
            read_bf16_bits(&fused_decode),
            read_bf16_bits(&unfused_decode),
            "Q4_K/Q4_K + Q6_K 2-way Q|K decode must match unfused bit-for-bit"
        );
        assert_eq!(
            read_bf16_bits(&fused_prefill),
            read_bf16_bits(&unfused_prefill),
            "Q4_K/Q4_K + Q6_K 2-way Q|K prefill must match unfused bit-for-bit"
        );
        assert_eq!(
            read_bf16_bits(&fused_i8),
            read_bf16_bits(&unfused_i8),
            "Q4_K/Q4_K + Q6_K 2-way Q|K INT8 prefill must match unfused bit-for-bit"
        );
    }

    // 2. Mixed affine 4-bit Q & K + 8-bit V (with and without bias).
    for with_bias in [false, true] {
        let mk_affine = |out: i64, bits: i32, seed: u64| {
            let w = seeded_bf16(&[out, H], seed, 0.04);
            let b = with_bias.then(|| seeded_bf16(&[out], seed + 50, 0.02));
            let (qw, qs, qb) = affine_quantize(&w, 64, bits);
            LinearProj::Quantized(QuantizedLinear::new(
                qw,
                qs,
                Some(qb),
                b,
                64,
                bits,
                "affine".to_string(),
            ))
        };
        let mut attn = Qwen3MoeAttention::from_loaded(
            mk_affine(q_dim, 4, 1101),
            mk_affine(kv_dim, 4, 1102),
            mk_affine(kv_dim, 8, 1103),
            LinearProj::Standard(
                Linear::from_weights(&seeded_bf16(&[H, q_dim], 1104, 0.04), None).unwrap(),
            ),
            Some(RMSNorm::from_weight(&ones_bf16(&[i64::from(HD)]), Some(1e-6)).unwrap()),
            Some(RMSNorm::from_weight(&ones_bf16(&[i64::from(HD)]), Some(1e-6)).unwrap()),
            NH,
            NKV,
            HD,
            1_000_000.0,
            None,
        )
        .unwrap();

        let x_decode = seeded_bf16(&[1, 1, H], 1110, 0.25);
        let x_prefill = seeded_bf16(&[1, 8, H], 1111, 0.25);
        let unfused_dec = attn
            .forward(&x_decode, None, Some(&mut KVCache::new()))
            .unwrap();
        let unfused_pre = attn
            .forward(&x_prefill, None, Some(&mut KVCache::new()))
            .unwrap();

        attn.finalize_qkv_proj().unwrap();
        assert!(
            attn.qkv_proj.is_none() && attn.qk_proj.is_some() && attn.kv_proj.is_none(),
            "affine 4/4/8 (bias={with_bias}) must fall back to 2-way Q|K"
        );

        let fused_dec = attn
            .forward(&x_decode, None, Some(&mut KVCache::new()))
            .unwrap();
        let fused_pre = attn
            .forward(&x_prefill, None, Some(&mut KVCache::new()))
            .unwrap();
        assert_eq!(
            read_bf16_bits(&fused_dec),
            read_bf16_bits(&unfused_dec),
            "affine 4/4/8 (bias={with_bias}) Q|K decode must match unfused bit-for-bit"
        );
        assert_eq!(
            read_bf16_bits(&fused_pre),
            read_bf16_bits(&unfused_pre),
            "affine 4/4/8 (bias={with_bias}) Q|K prefill must match unfused bit-for-bit"
        );
    }
}

#[test]
fn sparse_moe_caches_and_refreshes_routed_grouped_static() {
    use mlx_core::models::quantized_linear::QuantizedSwitchLinear;
    use mlx_core::models::qwen3_moe::sparse_moe::Qwen3MoeSparseMoeBlock;
    use mlx_core::moe::SwitchGLU;
    use mlx_core::moe::splash::RoutedGroupedStatic;
    use mlx_core::nn::Linear;

    let make_qsl = |experts: i64, n: i64, k: i64, mode: &str, bits: i32, gs: i32| {
        let w_cols = k * i64::from(bits) / 32;
        let s_cols = k / 256 * 16;
        let b_cols = k / 256 * if bits == 6 { 1 } else { 2 };
        let w = MxArray::from_uint32(
            &vec![0x1111_2222u32; (experts * n * w_cols) as usize],
            &[experts, n, w_cols],
        )
        .unwrap();
        let s = if bits == 6 {
            MxArray::zeros(&[experts, n, s_cols], Some(DType::Int8)).unwrap()
        } else {
            MxArray::zeros(&[experts, n, s_cols], Some(DType::Uint8)).unwrap()
        };
        let b = MxArray::ones(&[experts, n, b_cols], Some(DType::Float16))
            .unwrap()
            .mul_scalar(0.01)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        QuantizedSwitchLinear::new(w, s, Some(b), gs, bits, mode.to_string())
    };

    // Dense MoE caches None.
    let dense_moe = Qwen3MoeSparseMoeBlock::new(256, 256, 4, 2, true).unwrap();
    assert_eq!(dense_moe.routed_grouped_static(), None);

    // K-quant H=512, I=512 -> caches exact_m1=false before tiling, refreshed to true after tiling.
    let gate = LinearProj::Standard(
        Linear::from_weights(&seeded_bf16(&[4, 512], 1201, 0.1), None).unwrap(),
    );
    let switch = SwitchGLU::new_quantized(
        make_qsl(4, 512, 512, "q4k", 4, 32),
        make_qsl(4, 512, 512, "q5k", 5, 32),
        make_qsl(4, 512, 512, "q6k", 6, 16),
    );
    let mut moe = Qwen3MoeSparseMoeBlock::from_loaded(gate, switch, 4, 2, true).unwrap();
    assert_eq!(
        moe.routed_grouped_static(),
        Some(RoutedGroupedStatic {
            expected_hidden: 512,
            exact_m1: false,
        })
    );
    let x = seeded_bf16(&[1, 2, 512], 1202, 0.2);
    let out_before = moe
        .forward(&x)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    assert!(out_before.iter().all(|v| v.is_finite()));

    if unsafe { mlx_sys::mlx_splash_moe_available() } {
        assert!(moe.tile_grouped_routed_layout().unwrap());
        assert_eq!(
            moe.routed_grouped_static(),
            Some(RoutedGroupedStatic {
                expected_hidden: 512,
                exact_m1: true,
            })
        );
        let out_after = moe
            .forward(&x)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let max_diff = out_before
            .iter()
            .zip(out_after.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-2,
            "tiled vs untiled sparse_moe forward diverged: max_diff={max_diff}"
        );
    }
}
