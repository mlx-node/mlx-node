//! Comprehensive unit and integration tests for dense `qwen3` dual-backend
//! (trainable `Dense` + optimized quantized/GGUF `Inference`), direct
//! `NativeGgufFamily::Qwen3`, and `Qwen3Recipe` conversion.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::array::{DType, MxArray};
use crate::convert::{ConversionOptions, convert_model};
use crate::engine::checkpoint_source::CheckpointSource;
use crate::engine::types::ChatConfig;
use crate::grpo::engine::GRPOEngineConfig;
use crate::models::quantized_linear::LinearProj;
use crate::models::qwen3_moe::layer::Qwen3MoeMlp;
use crate::tokenizer::ChatMessage;
use crate::training_model::ModelType;
use crate::utils::gguf::{
    GgufMetaValue, GgufTensorType, NativeGgufFamily, check_gguf_headers, extract_config,
    is_qwen3_dense_main_gguf, parse_gguf, resolve_qwen3_gguf_source,
};
use crate::utils::gguf_plan::{ImportOptions, OutputRole, plan_gguf_import};
use crate::utils::gguf_test_fixtures::{build_minimal_gguf, fixture_payload};
use crate::utils::safetensors::{load_safetensors_lazy, save_safetensors};

use super::generation::GenerationConfig;
use super::model::{Qwen3Inner, Qwen3Layers, Qwen3LmHead};
use super::persistence::{load_inner, load_with_thread};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen3-dual-{tag}-{}-{}",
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
struct DenseSpec {
    vocab_size: i32,
    hidden_size: i32,
    num_layers: i32,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    intermediate_size: i32,
    tie_word_embeddings: bool,
    use_qk_norm: bool,
    attention_bias: bool,
}

impl Default for DenseSpec {
    fn default() -> Self {
        Self {
            vocab_size: 128,
            hidden_size: 256,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_size: 256,
            tie_word_embeddings: true,
            use_qk_norm: true,
            attention_bias: false,
        }
    }
}

fn build_config_json(spec: DenseSpec, use_paged: Option<bool>) -> serde_json::Value {
    let mut cfg = serde_json::json!({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": spec.vocab_size,
        "hidden_size": spec.hidden_size,
        "num_hidden_layers": spec.num_layers,
        "num_attention_heads": spec.num_heads,
        "num_key_value_heads": spec.num_kv_heads,
        "head_dim": spec.head_dim,
        "intermediate_size": spec.intermediate_size,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "max_position_embeddings": 4096,
        "tie_word_embeddings": spec.tie_word_embeddings,
        "use_qk_norm": spec.use_qk_norm,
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

fn build_dense_qwen3_tensors(spec: DenseSpec, seed_base: u64) -> HashMap<String, MxArray> {
    let mut w = HashMap::new();
    let h = spec.hidden_size as i64;
    let v = spec.vocab_size as i64;
    let q_dim = (spec.num_heads * spec.head_dim) as i64;
    let kv_dim = (spec.num_kv_heads * spec.head_dim) as i64;
    let hd = spec.head_dim as i64;
    let ff = spec.intermediate_size as i64;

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
        if spec.use_qk_norm {
            w.insert(format!("{p}.self_attn.q_norm.weight"), ones_bf16(&[hd]));
            w.insert(format!("{p}.self_attn.k_norm.weight"), ones_bf16(&[hd]));
        }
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
        w.insert(
            format!("{p}.mlp.gate_proj.weight"),
            seeded_bf16(&[ff, h], next_seed(), 0.05),
        );
        w.insert(
            format!("{p}.mlp.up_proj.weight"),
            seeded_bf16(&[ff, h], next_seed(), 0.05),
        );
        w.insert(
            format!("{p}.mlp.down_proj.weight"),
            seeded_bf16(&[h, ff], next_seed(), 0.05),
        );
    }
    w
}

fn quantize_all_2d_linears(
    tensors: &HashMap<String, MxArray>,
    quantize_embed: bool,
    group_size: i32,
    bits: i32,
) -> HashMap<String, MxArray> {
    let mut out = HashMap::new();
    for (k, v) in tensors {
        let should_quant = k.ends_with(".q_proj.weight")
            || k.ends_with(".k_proj.weight")
            || k.ends_with(".v_proj.weight")
            || k.ends_with(".o_proj.weight")
            || k.ends_with(".gate_proj.weight")
            || k.ends_with(".up_proj.weight")
            || k.ends_with(".down_proj.weight")
            || (quantize_embed && k == "model.embed_tokens.weight");
        if should_quant {
            let base = k.strip_suffix(".weight").unwrap();
            let (qw, qs, qb) = affine_quantize(v, group_size, bits);
            out.insert(format!("{base}.weight"), qw);
            out.insert(format!("{base}.scales"), qs);
            out.insert(format!("{base}.biases"), qb);
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

fn argmax(vals: &[f32]) -> u32 {
    vals.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn assert_inference_flat_vs_paged_parity(
    flat: &mut Qwen3Inner,
    paged: &mut Qwen3Inner,
    prompt: &[u32],
    decode_steps: usize,
    abs_tol: f32,
    rel_tol: f32,
) {
    assert!(flat.layers.is_inference(), "flat must use Inference layers");
    assert!(
        paged.layers.is_inference(),
        "paged must use Inference layers"
    );
    assert!(
        flat.paged_adapter.is_none(),
        "flat must have no paged adapter"
    );
    assert!(
        paged.paged_adapter.is_some(),
        "paged must have paged adapter"
    );

    let num_layers = paged.layers.len();
    let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let prompt_arr = MxArray::from_int32(&prompt_i32, &[1, prompt.len() as i64]).unwrap();
    let flat_prefill_logits = flat.forward_inference_flat(&prompt_arr).unwrap();
    let last_idx = (prompt.len() - 1) as i64;
    let flat_last = flat_prefill_logits
        .slice_axis(1, last_idx, last_idx + 1)
        .unwrap()
        .squeeze(Some(&[0, 1]))
        .unwrap();

    {
        let adapter = paged.paged_adapter.as_mut().unwrap();
        adapter.begin_request(0).expect("begin_request");
    }
    let pos_vec: Vec<u32> = (0..prompt.len() as u32).collect();
    let positions = MxArray::from_uint32(&pos_vec, &[prompt.len() as i64]).unwrap();
    let paged_last = paged
        .run_paged_prefill_chunk(prompt, 0, num_layers, &positions)
        .unwrap();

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
        "prefill max logit diff {prefill_diff} (max_abs={max_abs_flat}) exceeded bound {prefill_bound}"
    );

    let flat_tok = argmax(&flat_vals);
    let paged_tok = argmax(&paged_vals);
    assert_eq!(flat_tok, paged_tok, "prefill greedy token mismatch");

    let mut tok = flat_tok;
    for step in 0..decode_steps {
        let tok_arr = MxArray::from_int32(&[tok as i32], &[1, 1]).unwrap();
        let flat_step = flat
            .forward_inference_flat(&tok_arr)
            .unwrap()
            .squeeze(Some(&[0, 1]))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let pos = (prompt.len() + step) as u32;
        let step_pos = MxArray::from_uint32(&[pos], &[1]).unwrap();
        let paged_step = paged
            .run_paged_decode_step(tok, num_layers, &step_pos)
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
            "decode step {step} max logit diff {step_diff} (max_abs={step_max_abs}) exceeded bound {step_bound}"
        );
        let f_next = argmax(&flat_step);
        let p_next = argmax(&paged_step);
        assert_eq!(f_next, p_next, "decode step {step} greedy token mismatch");
        tok = f_next;
    }

    let _ = paged.paged_adapter.as_mut().unwrap().release_all_requests();
}

// ============================================================================
// 1. Quantized MLX 4-bit safetensors (tied & untied), batched parity,
//    generate(), training guards, AND dense BF16 GRPO/SFT trainability parity
// ============================================================================

#[tokio::test]
async fn quantized_safetensors_tied_and_untied_flat_paged_batched_generate_and_training_guards() {
    for (label, spec) in [
        (
            "tied",
            DenseSpec {
                tie_word_embeddings: true,
                use_qk_norm: true,
                attention_bias: false,
                ..DenseSpec::default()
            },
        ),
        (
            "untied-bias-no-qknorm",
            DenseSpec {
                tie_word_embeddings: false,
                use_qk_norm: false,
                attention_bias: true,
                ..DenseSpec::default()
            },
        ),
    ] {
        let base_tensors = build_dense_qwen3_tensors(spec, 100);
        let q_tensors = quantize_all_2d_linears(&base_tensors, true, 64, 4);

        let dir_flat = TempDir::new(&format!("q4-{label}-flat"));
        let dir_paged = TempDir::new(&format!("q4-{label}-paged"));
        for (d, paged_flag) in [(dir_flat.path(), false), (dir_paged.path(), true)] {
            let mut cfg = build_config_json(spec, Some(paged_flag));
            cfg["quantization"] =
                serde_json::json!({ "bits": 4, "group_size": 64, "mode": "affine" });
            fs::write(
                d.join("config.json"),
                serde_json::to_string_pretty(&cfg).unwrap(),
            )
            .unwrap();
            write_chatml_tokenizer(d, spec.vocab_size as usize);
            let mut copy = q_tensors.clone();
            save_safetensors(d.join("model.safetensors"), &mut copy, None).unwrap();
        }

        let (mut flat, _, _, _) = load_inner(dir_flat.path(), None).expect("load q4 flat");
        assert!(flat.layers.is_inference(), "{label}: must load Inference");
        match &flat.lm_head {
            Qwen3LmHead::Inference(head) => {
                assert_eq!(
                    head.is_none(),
                    spec.tie_word_embeddings,
                    "{label}: tied must drop lm_head, untied must keep it"
                );
            }
            Qwen3LmHead::Dense(_) => {
                panic!("{label}: quantized checkpoint must use Inference head")
            }
        }
        if let Qwen3Layers::Inference(ref layers) = flat.layers {
            assert!(matches!(
                layers[0].attention.q_proj,
                LinearProj::Quantized(_)
            ));
            assert!(matches!(layers[0].mlp, Qwen3MoeMlp::Dense(_)));
        }

        // Training / saving / parameter extraction must fail cleanly on Inference checkpoints.
        let flat_cfg = flat.config.clone();
        let train_err = flat
            .init_training_sync_impl(GRPOEngineConfig::default(), ModelType::Qwen3(flat_cfg))
            .expect_err("Inference checkpoint must reject training");
        assert!(
            train_err.reason.contains("inference-only"),
            "unexpected training guard error: {}",
            train_err.reason
        );
        let params_err = flat
            .get_parameters_sync()
            .err()
            .expect("Inference checkpoint must reject get_parameters_sync");
        assert!(
            params_err.reason.contains("inference-only"),
            "unexpected params guard error: {}",
            params_err.reason
        );
        let save_dir = TempDir::new(&format!("q4-{label}-save"));
        let save_err = flat
            .save_model_sync(&save_dir.path().to_string_lossy())
            .expect_err("Inference checkpoint must reject save_model_sync");
        assert!(
            save_err.reason.contains("inference-only"),
            "unexpected save guard error: {}",
            save_err.reason
        );

        if crate::engine::persistence::paged_kv_backend_available() {
            let (mut paged, _, _, _) = load_inner(dir_paged.path(), None).expect("load q4 paged");
            assert_inference_flat_vs_paged_parity(
                &mut flat,
                &mut paged,
                &[1, 2, 3, 4, 5],
                4,
                0.08,
                0.02,
            );

            // Batched paged decode parity: 2 concurrent sequences vs serial flat!
            let p0 = [1u32, 3, 5, 7];
            let p1 = [2u32, 4, 6, 8, 9];
            let num_layers = paged.layers.len();
            let (mut flat0, _, _, _) = load_inner(dir_flat.path(), None).unwrap();
            let (mut flat1, _, _, _) = load_inner(dir_flat.path(), None).unwrap();

            let f0_p = flat0
                .forward_inference_flat(
                    &MxArray::from_int32(&[1, 3, 5, 7], &[1, p0.len() as i64]).unwrap(),
                )
                .unwrap();
            let f0_tok = argmax(
                &f0_p
                    .slice_axis(1, 3, 4)
                    .unwrap()
                    .squeeze(Some(&[0, 1]))
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap(),
            );
            let f1_p = flat1
                .forward_inference_flat(
                    &MxArray::from_int32(&[2, 4, 6, 8, 9], &[1, p1.len() as i64]).unwrap(),
                )
                .unwrap();
            let f1_tok = argmax(
                &f1_p
                    .slice_axis(1, 4, 5)
                    .unwrap()
                    .squeeze(Some(&[0, 1]))
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap(),
            );

            // Prime both sequences in paged adapter
            {
                let adapter = paged.paged_adapter.as_mut().unwrap();
                adapter.begin_request(10).unwrap();
                adapter.activate_request(10).unwrap();
            }
            let pos0 = MxArray::from_uint32(&[0, 1, 2, 3], &[4]).unwrap();
            let _ = paged
                .run_paged_prefill_chunk(&p0, 0, num_layers, &pos0)
                .unwrap();
            {
                let adapter = paged.paged_adapter.as_mut().unwrap();
                adapter.begin_request(20).unwrap();
                adapter.activate_request(20).unwrap();
            }
            let pos1 = MxArray::from_uint32(&[0, 1, 2, 3, 4], &[5]).unwrap();
            let _ = paged
                .run_paged_prefill_chunk(&p1, 0, num_layers, &pos1)
                .unwrap();

            let mut tok0 = f0_tok;
            let mut tok1 = f1_tok;
            for step in 0..3 {
                let b_logits = paged
                    .run_paged_decode_step_batched(&[(10, tok0), (20, tok1)])
                    .unwrap();
                let b0 = b_logits
                    .slice_axis(0, 0, 1)
                    .unwrap()
                    .squeeze(Some(&[0, 1]))
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let b1 = b_logits
                    .slice_axis(0, 1, 2)
                    .unwrap()
                    .squeeze(Some(&[0, 1]))
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();

                let s0 = flat0
                    .forward_inference_flat(&MxArray::from_int32(&[tok0 as i32], &[1, 1]).unwrap())
                    .unwrap()
                    .squeeze(Some(&[0, 1]))
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let s1 = flat1
                    .forward_inference_flat(&MxArray::from_int32(&[tok1 as i32], &[1, 1]).unwrap())
                    .unwrap()
                    .squeeze(Some(&[0, 1]))
                    .unwrap()
                    .astype(DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();

                for (row_idx, (bv, sv)) in [(0, (&b0, &s0)), (1, (&b1, &s1))] {
                    let max_abs = sv.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let diff = bv
                        .iter()
                        .zip(sv.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        diff <= 0.08 + 0.02 * max_abs,
                        "{label} batched step {step} row {row_idx}: diff={diff} max_abs={max_abs}"
                    );
                    assert_eq!(
                        argmax(bv),
                        argmax(sv),
                        "{label} batched step {step} row {row_idx} greedy mismatch"
                    );
                }
                tok0 = argmax(&s0);
                tok1 = argmax(&s1);
            }
            let _ = paged.paged_adapter.as_mut().unwrap().release_all_requests();
        }

        // Full async Qwen3Model load + generate() + chat_session_start() on quantized checkpoint.
        let model = load_with_thread(&dir_paged.path().to_string_lossy())
            .await
            .expect("load_with_thread q4");
        let gen_out = model
            .generate(
                vec![msg("user", "hello")],
                Some(GenerationConfig {
                    max_new_tokens: Some(4),
                    temperature: Some(0.0),
                    ..Default::default()
                }),
            )
            .await
            .expect("quantized generate()");
        assert!(gen_out.num_tokens > 0 && gen_out.num_tokens <= 4);

        let reply = model
            .chat_session_start(
                vec![msg("user", "hello")],
                Some(ChatConfig {
                    max_new_tokens: Some(4),
                    temperature: Some(0.0),
                    ..Default::default()
                }),
            )
            .await
            .expect("quantized chat_session_start");
        assert!(reply.num_tokens > 0 && reply.num_tokens <= 4);
    }

    // Verify plain unquantized BF16 safetensors STILL loads into trainable `Dense`!
    let dense_dir = TempDir::new("dense-bf16-trainable");
    let dense_spec = DenseSpec::default();
    let mut dense_tensors = build_dense_qwen3_tensors(dense_spec, 200);
    fs::write(
        dense_dir.path().join("config.json"),
        serde_json::to_string_pretty(&build_config_json(dense_spec, Some(false))).unwrap(),
    )
    .unwrap();
    write_chatml_tokenizer(dense_dir.path(), dense_spec.vocab_size as usize);
    save_safetensors(
        dense_dir.path().join("model.safetensors"),
        &mut dense_tensors,
        None,
    )
    .unwrap();
    let (mut dense_inner, _, _, _) =
        load_inner(dense_dir.path(), None).expect("load dense BF16 safetensors");
    assert!(
        !dense_inner.layers.is_inference(),
        "unquantized BF16 checkpoint must stay on trainable Dense backend"
    );
    assert!(matches!(dense_inner.lm_head, Qwen3LmHead::Dense(_)));
    let params = dense_inner
        .get_parameters_sync()
        .expect("Dense checkpoint must support get_parameters_sync");
    assert!(!params.is_empty());
    let dense_cfg = dense_inner.config.clone();
    dense_inner
        .init_training_sync_impl(GRPOEngineConfig::default(), ModelType::Qwen3(dense_cfg))
        .expect("Dense checkpoint must remain GRPO/SFT trainable");
}

// ============================================================================
// 2. Synthetic dense `qwen3` GGUF end-to-end (tied Q6_K & untied, K-quants,
//    GPT-2 tokenizer, stop tokens, unread tensor refusal, flat vs paged parity)
// ============================================================================

fn build_synthetic_qwen3_gguf(
    path: &Path,
    tied_embeddings: bool,
    extra_tensor: Option<(&str, Vec<u64>, GgufTensorType)>,
) {
    build_synthetic_qwen3_gguf_opts(path, tied_embeddings, false, extra_tensor);
}

fn build_synthetic_qwen3_gguf_opts(
    path: &Path,
    tied_embeddings: bool,
    qkv_only_bias: bool,
    extra_tensor: Option<(&str, Vec<u64>, GgufTensorType)>,
) {
    let vocab = 64usize;
    let tokens: Vec<String> = (0..vocab)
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
    token_types[60] = 3;
    token_types[61] = 3;
    token_types[62] = 3;

    let metadata: Vec<(&str, GgufMetaValue)> = vec![
        ("general.architecture", GgufMetaValue::String("qwen3".into())),
        ("qwen3.embedding_length", GgufMetaValue::Uint32(256)),
        ("qwen3.block_count", GgufMetaValue::Uint32(2)),
        ("qwen3.feed_forward_length", GgufMetaValue::Uint32(256)),
        ("qwen3.attention.head_count", GgufMetaValue::Uint32(4)),
        ("qwen3.attention.head_count_kv", GgufMetaValue::Uint32(2)),
        ("qwen3.attention.key_length", GgufMetaValue::Uint32(128)),
        ("qwen3.context_length", GgufMetaValue::Uint32(4096)),
        (
            "qwen3.attention.layer_norm_rms_epsilon",
            GgufMetaValue::Float32(1e-6),
        ),
        ("qwen3.rope.freq_base", GgufMetaValue::Float32(1_000_000.0)),
        ("tokenizer.ggml.model", GgufMetaValue::String("gpt2".into())),
        ("tokenizer.ggml.pre", GgufMetaValue::String("qwen2".into())),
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

    let mut specs: Vec<(String, Vec<u64>, GgufTensorType)> = vec![
        (
            "token_embd.weight".into(),
            vec![256, 64],
            GgufTensorType::Q6K,
        ),
        ("output_norm.weight".into(), vec![256], GgufTensorType::F32),
    ];
    if !tied_embeddings {
        specs.push(("output.weight".into(), vec![256, 64], GgufTensorType::Q6K));
    }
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
            GgufTensorType::Q8_0,
        ));
        specs.push((
            format!("blk.{l}.attn_output.weight"),
            vec![512, 256],
            GgufTensorType::Q4K,
        ));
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
    if let Some((name, dims, ty)) = extra_tensor {
        specs.push((name.to_string(), dims, ty));
    }

    let payloads: Vec<Vec<u8>> = specs
        .iter()
        .enumerate()
        .map(|(i, (name, dims, ty))| {
            let elements = dims.iter().product::<u64>() as usize;
            if name.ends_with("_norm.weight") {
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
                fixture_payload(*ty, elements, 1200 + i as u64)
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
async fn synthetic_qwen3_gguf_tied_and_untied_end_to_end() {
    let work = TempDir::new("gguf-e2e");
    let gguf_dir = work.path().join("tied_gguf");
    fs::create_dir_all(&gguf_dir).unwrap();
    let tied_path = gguf_dir.join("Qwen3-Tiny-Q4_K_M.gguf");
    build_synthetic_qwen3_gguf(&tied_path, true, None);

    // 1. Header detection, resolver (file & dir), and extract_config
    let parsed = parse_gguf(&tied_path).expect("parse tied gguf");
    assert!(is_qwen3_dense_main_gguf(&parsed));
    assert_eq!(
        resolve_qwen3_gguf_source(&tied_path).unwrap().as_deref(),
        Some(tied_path.as_path())
    );
    assert_eq!(
        resolve_qwen3_gguf_source(&gguf_dir).unwrap().as_deref(),
        Some(tied_path.as_path())
    );
    check_gguf_headers(gguf_dir.to_string_lossy().into_owned()).expect("check_gguf_headers");

    let extracted = extract_config(&parsed.metadata).expect("extract_config");
    assert_eq!(extracted["model_type"], "qwen3");
    assert_eq!(
        extracted["head_dim"], 128,
        "must use qwen3.attention.key_length=128, not 256/4=64"
    );

    // 2. Plan check: tied embeddings synthesized when output.weight is absent,
    //    use_qk_norm=true, attention_bias=false, stop tokens include 62 & 60.
    let plan_opts = ImportOptions {
        import_k_quants: true,
        ..Default::default()
    };
    let plan = plan_gguf_import(&parsed, &tied_path, &plan_opts, OutputRole::Primary)
        .expect("plan_gguf_import tied");
    let plan_cfg = plan.config.as_ref().unwrap();
    assert_eq!(plan_cfg["tie_word_embeddings"], true);
    assert_eq!(plan_cfg["use_qk_norm"], true);
    assert_eq!(plan_cfg["attention_bias"], false);
    assert!(plan.stop_token_ids.contains(&62));
    assert!(plan.stop_token_ids.contains(&60));

    // 3. Untied GGUF synthesizes tie_word_embeddings=false
    let untied_path = work.path().join("Qwen3-Tiny-Untied-Q4_K_M.gguf");
    build_synthetic_qwen3_gguf(&untied_path, false, None);
    let untied_parsed = parse_gguf(&untied_path).expect("parse untied gguf");
    let untied_plan = plan_gguf_import(
        &untied_parsed,
        &untied_path,
        &plan_opts,
        OutputRole::Primary,
    )
    .expect("plan_gguf_import untied");
    assert_eq!(
        untied_plan.config.as_ref().unwrap()["tie_word_embeddings"],
        false
    );

    // 4. Resolve via CheckpointSource::resolve_in (file + dir) & verify flat vs paged parity
    let cache_dir = work.path().join("cache");
    let src_file =
        CheckpointSource::resolve_in(&tied_path, NativeGgufFamily::Qwen3, Some(&cache_dir))
            .await
            .expect("resolve direct .gguf file");
    assert!(matches!(src_file, CheckpointSource::Gguf(_)));
    let src_dir =
        CheckpointSource::resolve_in(&gguf_dir, NativeGgufFamily::Qwen3, Some(&cache_dir))
            .await
            .expect("resolve directory containing .gguf");
    assert!(matches!(src_dir, CheckpointSource::Gguf(_)));
    src_dir.release_lease();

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
        load_inner(flat_asset_dir.path(), Some(preload_flat)).expect("load tied GGUF flat");
    assert!(flat_inner.layers.is_inference());
    assert!(flat_inner.config.tie_word_embeddings);

    // Verify `embed_tokens_aligned` keeps Q6_K embedding output aligned to BF16!
    let ids = MxArray::from_int32(&[0, 1, 2], &[1, 3]).unwrap();
    let emb_aligned = flat_inner.embed_tokens_aligned(&ids).unwrap();
    assert_eq!(emb_aligned.dtype().unwrap(), DType::BFloat16);

    if crate::engine::persistence::paged_kv_backend_available() {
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
            load_inner(paged_asset_dir.path(), Some(preload_paged)).expect("load tied GGUF paged");
        assert_inference_flat_vs_paged_parity(
            &mut flat_inner,
            &mut paged_inner,
            &[0, 1, 2, 3, 4],
            4,
            0.1,
            0.02,
        );
    }
    src_file.release_lease();

    // 5. Full async load_with_thread directly from `.gguf` (both tied and untied) + chat_session_start
    for (path, expect_tied) in [(&tied_path, true), (&untied_path, false)] {
        let model = load_with_thread(&path.to_string_lossy())
            .await
            .expect("load_with_thread(.gguf)");
        assert_eq!(model.get_config().head_dim, 128);
        assert_eq!(model.get_config().tie_word_embeddings, expect_tied);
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
    }

    // 6. Unread tensor refusal: extra unknown tensor, MoE tensor, and SSM tensor
    for (tag, extra_name, dims, ty) in [
        (
            "unknown",
            "blk.0.mystery_tensor.weight",
            vec![256],
            GgufTensorType::F32,
        ),
        (
            "moe",
            "blk.0.ffn_gate_exps.weight",
            vec![256, 256, 4],
            GgufTensorType::Q4K,
        ),
        ("ssm", "blk.0.ssm_a", vec![16], GgufTensorType::F32),
    ] {
        let bad_gguf = work.path().join(format!("bad-{tag}.gguf"));
        build_synthetic_qwen3_gguf(&bad_gguf, true, Some((extra_name, dims, ty)));
        let bad_parsed = parse_gguf(&bad_gguf).unwrap();
        if tag == "unknown" {
            let err = plan_gguf_import(&bad_parsed, &bad_gguf, &plan_opts, OutputRole::Primary)
                .expect_err("unknown dense qwen3 tensor must be refused");
            assert!(
                err.to_string().contains("mystery_tensor"),
                "unexpected error for {tag}: {err}"
            );
        } else {
            // MoE / SSM tensors must also NOT match `is_qwen3_dense_main_gguf`!
            assert!(
                !is_qwen3_dense_main_gguf(&bad_parsed),
                "{tag} tensor must disqualify file from dense Qwen3"
            );
        }
    }
}

#[tokio::test]
async fn qkv_only_bias_gguf_loads_and_applies_bias() {
    let work = TempDir::new("gguf-qkv-bias");
    let unbiased_dir = work.path().join("unbiased");
    let biased_dir = work.path().join("qkv_biased");
    fs::create_dir_all(&unbiased_dir).unwrap();
    fs::create_dir_all(&biased_dir).unwrap();
    let unbiased_path = unbiased_dir.join("Qwen3-Tiny-Unbiased.gguf");
    let biased_path = biased_dir.join("Qwen3-Tiny-QkvBias.gguf");
    build_synthetic_qwen3_gguf_opts(&unbiased_path, true, false, None);
    build_synthetic_qwen3_gguf_opts(&biased_path, true, true, None);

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
        CheckpointSource::resolve_in(&unbiased_path, NativeGgufFamily::Qwen3, Some(&cache_dir))
            .await
            .expect("resolve unbiased GGUF");
    let src_biased =
        CheckpointSource::resolve_in(&biased_path, NativeGgufFamily::Qwen3, Some(&cache_dir))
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
    assert_eq!(biased_inner.config.attention_bias, Some(true));

    // Verify per-projection biases: Q/K/V return their non-zero bias on zero
    // input, while unbiased O returns all zeros.
    if let Qwen3Layers::Inference(ref layers) = biased_inner.layers {
        let z_h = MxArray::zeros(&[1, 256], Some(DType::BFloat16)).unwrap();
        let z_q = MxArray::zeros(&[1, 512], Some(DType::BFloat16)).unwrap();
        let q0 = layers[0]
            .attention
            .q_proj
            .forward(&z_h)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let k0 = layers[0]
            .attention
            .k_proj
            .forward(&z_h)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let v0 = layers[0]
            .attention
            .v_proj
            .forward(&z_h)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let o0 = layers[0]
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
    } else {
        panic!("expected Qwen3Layers::Inference");
    }

    // Forward logits must be finite and measurably shifted by the QKV biases.
    let ids = MxArray::from_int32(&[0, 1, 2, 3], &[1, 4]).unwrap();
    let unbiased_logits = unbiased_inner
        .forward_inference_flat(&ids)
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    let biased_logits = biased_inner
        .forward_inference_flat(&ids)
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
    let model = load_with_thread(&biased_path.to_string_lossy())
        .await
        .expect("load_with_thread on QKV-only bias GGUF");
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
}

// ============================================================================
// 3. `Qwen3Recipe` converter round-trip (BF16, 4-bit, sym8) + Harrier guard
// ============================================================================

#[tokio::test]
async fn qwen3_converter_recipe_bf16_4bit_sym8_and_harrier_rejection() {
    let src = TempDir::new("convert-src");
    let out_bf16 = TempDir::new("convert-bf16");
    let out_q4 = TempDir::new("convert-q4");
    let out_sym8 = TempDir::new("convert-sym8");

    let spec = DenseSpec::default();
    let mut tensors = build_dense_qwen3_tensors(spec, 500);
    fs::write(
        src.path().join("config.json"),
        serde_json::to_string_pretty(&build_config_json(spec, Some(false))).unwrap(),
    )
    .unwrap();
    write_chatml_tokenizer(src.path(), spec.vocab_size as usize);
    save_safetensors(src.path().join("model.safetensors"), &mut tensors, None).unwrap();

    let make_opts = |input: &Path,
                     out: &Path,
                     model_type: Option<&str>,
                     quantize: bool,
                     bits: Option<i32>,
                     mode: Option<&str>| ConversionOptions {
        input_dir: input.to_string_lossy().into_owned(),
        output_dir: out.to_string_lossy().into_owned(),
        dtype: Some("bfloat16".to_string()),
        verbose: Some(false),
        model_type: model_type.map(str::to_string),
        quantize: Some(quantize),
        quant_bits: bits,
        quant_group_size: None,
        quant_mode: mode.map(str::to_string),
        quant_recipe: None,
        imatrix_path: None,
        quant_mxfp: None,
        quant_mtp: None,
    };

    // (a) BF16 conversion: NO Qwen3.5 +1 norm shift, reloads into trainable Dense!
    let _res_bf16 = convert_model(make_opts(
        src.path(),
        out_bf16.path(),
        Some("qwen3"),
        false,
        None,
        None,
    ))
    .await
    .expect("convert BF16");
    let converted_bf16 = load_safetensors_lazy(out_bf16.path().join("model.safetensors")).unwrap();
    let norm_vals = converted_bf16["model.norm.weight"]
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap();
    assert!(
        (norm_vals[0] - 1.0).abs() < 1e-3,
        "qwen3 norm must NOT receive Qwen3.5 +1 shift (got {})",
        norm_vals[0]
    );
    let (inner_bf16, _, _, _) = load_inner(out_bf16.path(), None).expect("load BF16 converted");
    assert!(
        !inner_bf16.layers.is_inference(),
        "unquantized BF16 converted qwen3 must load on trainable Dense backend"
    );

    // (b) 4-bit affine quantization: packs embeddings + linears, loads into Inference + chat works!
    let _res_q4 = convert_model(make_opts(
        src.path(),
        out_q4.path(),
        Some("qwen3"),
        true,
        Some(4),
        Some("affine"),
    ))
    .await
    .expect("convert 4-bit");
    let q4_cfg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_q4.path().join("config.json")).unwrap())
            .unwrap();
    assert_eq!(q4_cfg["quantization"]["bits"], 4);
    let q4_weights = load_safetensors_lazy(out_q4.path().join("model.safetensors")).unwrap();
    assert!(
        q4_weights.contains_key("model.embed_tokens.scales"),
        "Qwen3Recipe must quantize embed_tokens (embed_quantizable=true)"
    );
    let model_q4 = load_with_thread(&out_q4.path().to_string_lossy())
        .await
        .expect("load 4-bit converted Qwen3Model");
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
    assert!(reply.num_tokens > 0 && reply.num_tokens <= 3);

    // (c) sym8 quantization: reloads into Inference and produces finite logits!
    let _res_sym8 = convert_model(make_opts(
        src.path(),
        out_sym8.path(),
        Some("qwen3"),
        true,
        Some(8),
        Some("sym8"),
    ))
    .await
    .expect("convert sym8");
    let sym8_cfg: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(out_sym8.path().join("config.json")).unwrap())
            .unwrap();
    assert_eq!(sym8_cfg["quantization"]["mode"], "sym8");
    if unsafe { mlx_sys::mlx_gpu_architecture_gen() } >= 17
        || crate::accelerator::cuda_sym8_available()
    {
        let (mut inner_sym8, _, _, _) =
            load_inner(out_sym8.path(), None).expect("load sym8 converted");
        assert!(inner_sym8.layers.is_inference());
        let logits_sym8 = inner_sym8
            .forward_inference_flat(&MxArray::from_int32(&[1, 2, 3], &[1, 3]).unwrap())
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

    // (d) Harrier (`model_type: "qwen3"`, `architectures: ["Qwen3Model"]`) must STILL
    //     reject `--quantize` under BOTH `model_type: None` AND `model_type: Some("qwen3")`!
    let harrier_src = TempDir::new("harrier-src");
    fs::write(
        harrier_src.path().join("config.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "model_type": "qwen3",
            "architectures": ["Qwen3Model"],
            "hidden_size": 256,
            "num_hidden_layers": 2,
        }))
        .unwrap(),
    )
    .unwrap();
    for (req_mt, mode) in [
        (None, "affine"),
        (None, "mxfp4"),
        (Some("qwen3"), "affine"),
        (Some("qwen3"), "mxfp4"),
        (Some("qwen3"), "sym8"),
    ] {
        let out_harrier = TempDir::new("harrier-out");
        let rejected_out = out_harrier.path().join("should-not-exist");
        let bits = if mode == "sym8" { Some(8) } else { Some(4) };
        let err = convert_model(make_opts(
            harrier_src.path(),
            &rejected_out,
            req_mt,
            true,
            bits,
            Some(mode),
        ))
        .await
        .err()
        .expect("Harrier Qwen3Model checkpoint must reject quantization");
        assert!(
            err.reason.contains("dense-only") && err.reason.contains("Harrier"),
            "unexpected Harrier rejection for req_mt={req_mt:?} mode={mode}: {}",
            err.reason
        );
        assert!(
            !rejected_out.exists(),
            "rejected Harrier conversion must not create output directory"
        );
    }
}

// ============================================================================
// 4. Real local Qwen3 GGUF smoke tests (run explicitly with `-- --ignored`)
// ============================================================================

#[tokio::test]
#[ignore = "requires local Qwen3 GGUF weights under ~/.mlx-node/models"]
async fn real_qwen3_gguf_smoke() {
    // Optional BF16 reference comparison if local BF16 checkpoint is present.
    let bf16_path = Path::new("/Users/brooklyn/.mlx-node/models/qwen3-0.6b-mlx-bf16");
    if bf16_path.exists() {
        let bf16 = load_with_thread(&bf16_path.to_string_lossy())
            .await
            .expect("load local 0.6B BF16 reference");
        for (tag, prompt) in [
            ("math", "What is 2 + 2? Reply with just the number."),
            (
                "capital",
                "What is the capital of France? Reply with just the city name.",
            ),
        ] {
            let reply = bf16
                .chat_session_start(
                    vec![msg("user", prompt)],
                    Some(ChatConfig {
                        max_new_tokens: Some(32),
                        temperature: Some(0.0),
                        reasoning_effort: Some("none".to_string()),
                        ..Default::default()
                    }),
                )
                .await
                .expect("bf16 chat");
            eprintln!(
                "0.6B-BF16 [{tag}] ({} tokens, finish={}): {:?}",
                reply.num_tokens, reply.finish_reason, reply.text
            );
        }
    }

    let cases = [
        (
            "/Users/brooklyn/.mlx-node/models/qwen3-0.6b-gguf/Qwen3-0.6B-Q4_K_M.gguf",
            true,
            "0.6B-Q4_K_M",
        ),
        (
            "/Users/brooklyn/.mlx-node/models/qwen3-0.6b-gguf/Qwen3-0.6B-UD-Q5_K_XL.gguf",
            true,
            "0.6B-UD-Q5_K_XL",
        ),
        (
            "/Users/brooklyn/.mlx-node/models/qwen3-8b-gguf/Qwen3-8B-UD-Q4_K_XL.gguf",
            false,
            "8B-UD-Q4_K_XL",
        ),
    ];

    for (path_str, expect_tied, label) in cases {
        let path = Path::new(path_str);
        if !path.exists() {
            eprintln!("skipping {label}: {path_str} not present");
            continue;
        }
        eprintln!("=== Loading real Qwen3 GGUF {label}: {path_str} ===");
        let model = load_with_thread(path_str)
            .await
            .unwrap_or_else(|e| panic!("failed to load {label}: {e}"));
        let cfg = model.get_config();
        assert_eq!(cfg.head_dim, 128, "{label}: expected head_dim=128");
        assert_eq!(
            cfg.tie_word_embeddings, expect_tied,
            "{label}: tie_word_embeddings mismatch"
        );
        assert!(cfg.use_qk_norm, "{label}: expected use_qk_norm=true");

        let reply_cap = model
            .chat_session_start(
                vec![msg(
                    "user",
                    "What is the capital of France? Reply with just the city name.",
                )],
                Some(ChatConfig {
                    max_new_tokens: Some(32),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".to_string()),
                    ..Default::default()
                }),
            )
            .await
            .unwrap_or_else(|e| panic!("{label}: capital chat failed: {e}"));
        eprintln!(
            "{label} [capital] ({} tokens, finish={}): {:?}",
            reply_cap.num_tokens, reply_cap.finish_reason, reply_cap.text
        );
        assert!(reply_cap.num_tokens > 0, "{label}: emitted 0 tokens");
        assert!(
            reply_cap.text.to_lowercase().contains("paris"),
            "{label}: expected 'Paris' in answer, got {:?}",
            reply_cap.text
        );

        let reply_math = model
            .chat_session_start(
                vec![msg("user", "What is 2 + 2? Reply with just the number.")],
                Some(ChatConfig {
                    max_new_tokens: Some(32),
                    temperature: Some(0.0),
                    reasoning_effort: Some("none".to_string()),
                    ..Default::default()
                }),
            )
            .await
            .unwrap_or_else(|e| panic!("{label}: math chat failed: {e}"));
        eprintln!(
            "{label} [math] ({} tokens, finish={}): {:?}",
            reply_math.num_tokens, reply_math.finish_reason, reply_math.text
        );
        assert!(reply_math.num_tokens > 0, "{label}: emitted 0 tokens");
        if label.starts_with("8B") {
            assert!(
                reply_math.text.contains('4'),
                "{label}: expected '4' in 8B answer to '2 + 2', got {:?}",
                reply_math.text
            );
        }
    }
}
