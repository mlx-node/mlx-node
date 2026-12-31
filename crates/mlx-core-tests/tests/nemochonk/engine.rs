//! End-to-end engine integration tests for Mistral 5 / NemoChonk (`NemoChonkModel`):
//! 1. Single-turn & multi-turn chat (`chat_session_start` / `continue` / `continue_tool`)
//!    with Tekken v15 + `[THINK]...[/THINK]` + `[TOOL_CALLS]<name>[ARGS]<json>` + streaming chunks
//! 2. Flat (`MLX_SERVE_FORCE_SERIAL=1`) vs Paged parity (`T=0`, byte-identical output)
//! 3. Concurrent continuous batching parity (`N=3` overlapping sessions -> byte-identical vs serial,
//!    batched decode occupancy >= 2)
//! 4. MTP depth-3 speculative decoding parity (BOTH scheduled MTP AND exclusive MTP ->
//!    byte-identical to AR, accepted drafts > 0, mid-cycle stop/rollback keeps cache aligned)
//! 5. SSD Cache (`PrefixDisk`) restart parity (persist > 64 tokens -> `close_cache` -> drop ->
//!    fresh instance -> `cached_tokens > 0`, `cold_cache_stats().hits > 0`, `corruptions == 0`,
//!    byte-identical to persist-off cold baseline)
//! 6. Multimodal Pixtral vision chat end-to-end (sync + streaming)
//! 7. `#[ignore]` Real-95B end-to-end chat + MTP + concurrency + SSD restart test

#![allow(clippy::too_many_arguments)]

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use image::{Rgb, RgbImage};
use mlx_core::array::{DType, MxArray};
use mlx_core::disk_tier::prefix_disk::DecodeOutcome;
use mlx_core::disk_tier::state_disk::Tick;
use mlx_core::disk_tier::store::{DiskCopy, Lineage, StateClass};
use mlx_core::engine::backend::{ChatBackend, PagedBackend, PagedPrefix, ResetScope};
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::governor::governor::{DiskMode, Scope, whole_turn_spec};
use mlx_core::engine::governor::ledger::{
    CertainReuse, FreeOutcome, Need, Reserves, Stage, TakeRights, UnitKey, VictimQuery,
    WantedChains,
};
use mlx_core::engine::governor::status::memory_governor_status;
use mlx_core::engine::hybrid_scheduler::{
    HybridSchedulerBackend, HybridSchedulerState, ScheduledPrefillPass, ScheduledPrefixAdmission,
    ScheduledProposalRequest, ScheduledVerifyCommit, ScheduledVerifyRow, plan_prefill_breaks,
};
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::engine::params::extract_chat_params;
use mlx_core::engine::scheduler::{
    DEFAULT_DECODE_SHARE, MeasuredConfig, PREFILL_CHUNK_ROWS, PreemptionMode, RowStepResult,
    Scheduler, StepKind, StepResult, TurnState,
};
use mlx_core::engine::session::CHAT_SESSION_CANCELLED;
use mlx_core::engine::types::{ChatConfig, PrefixBreakpointHint};
use mlx_core::model_thread::LoopControl;
use mlx_core::models::nemochonk::cache::{NemoChonkDecodeAllocFaultGuard, NemoChonkRecurrentState};
use mlx_core::models::nemochonk::config::{
    BlockSpec, DsaConfig, DsaMode, FfnKind, GdpConfig, GdpDecayConfig, MixerKind, MoeConfig,
    MtpConfig, NemoChonkConfig, NemoChonkLoadOptions, ResidualConfig, VisionEncoderConfig,
    WideResidualConfig, WideResidualRetentionConfig, load_config_from_dir,
};
use mlx_core::models::nemochonk::model::{
    PREFILL_CHUNK_TOKENS, compute_prefill_pass_max_blocks,
    compute_prefill_pass_max_blocks_weighted, compute_scheduler_prefill_ends,
    default_nemochonk_kv_format, next_prefill_subchunk_end, prefill_block_weight,
    resolve_kv_format, update_prefill_rate_ema, update_prefill_rate_ema_weighted,
};
use mlx_core::models::nemochonk::persist::{
    NemoChonkPrefixState, NemoChonkStateStore, compute_prefill_publish_boundaries_for,
    ram_resident_state_bytes, trim_state_store_ram,
};
use mlx_core::models::nemochonk::weights::{NemoChonkWeightLoadOptions, NemoChonkWeights};
use mlx_core::models::nemochonk::{NemoChonkInner, NemoChonkModel};
use mlx_core::stream::{DeviceType, Stream};
use mlx_core::tokenizer::tekken::{
    TEKKEN_ARGS_ID, TEKKEN_BEGIN_THINK_ID, TEKKEN_END_INST_ID, TEKKEN_END_THINK_ID,
    TEKKEN_END_TOOL_RESULTS_ID, TEKKEN_EOS_ID, TEKKEN_TOOL_CALLS_ID,
};
use mlx_core::tokenizer::{
    ChatMessage, FunctionDefinition, FunctionParameters, ToolCall, ToolDefinition,
};
use mlx_core::transformer::KvFormat;
use mlx_core::utils::safetensors::save_safetensors;
use mlx_paged_attn::{ColdCacheFingerprint, ColdCacheKey, ColdGroup};
use napi::bindgen_prelude::Uint8Array;

static DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Global async mutex serializing tests so process-wide `MLX_SERVE_FORCE_SERIAL`
/// and Metal GPU memory pressure never race across parallel test threads.
fn test_lock() -> &'static tokio::sync::Mutex<()> {
    static LOCK: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| tokio::sync::Mutex::new(()))
}

struct ForceSerialGuard {
    prev: Option<String>,
}

impl ForceSerialGuard {
    fn set(val: Option<&str>) -> Self {
        let prev = std::env::var("MLX_SERVE_FORCE_SERIAL").ok();
        // SAFETY: serialized under `test_lock()` across all tests in this binary.
        unsafe {
            match val {
                Some(v) => std::env::set_var("MLX_SERVE_FORCE_SERIAL", v),
                None => std::env::remove_var("MLX_SERVE_FORCE_SERIAL"),
            }
        }
        Self { prev }
    }
}

impl Drop for ForceSerialGuard {
    fn drop(&mut self) {
        // SAFETY: serialized under `test_lock()` across all tests in this binary.
        unsafe {
            match self.prev.as_deref() {
                Some(v) => std::env::set_var("MLX_SERVE_FORCE_SERIAL", v),
                None => std::env::remove_var("MLX_SERVE_FORCE_SERIAL"),
            }
        }
    }
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let seq = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "nemochonk_engine_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

struct TempDirGuard(PathBuf);

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
        * 1000.0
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

fn clone_msg(m: &ChatMessage) -> ChatMessage {
    ChatMessage {
        role: m.role.clone(),
        content: m.content.clone(),
        tool_calls: m.tool_calls.clone(),
        tool_call_id: m.tool_call_id.clone(),
        is_error: m.is_error,
        reasoning_content: m.reasoning_content.clone(),
        thinking_enabled: m.thinking_enabled,
        images: m.images.as_ref().map(|imgs| {
            imgs.iter()
                .map(|b| Uint8Array::new(b.as_ref().to_vec()))
                .collect()
        }),
        audio: m.audio.as_ref().map(|a| {
            a.iter()
                .map(|b| Uint8Array::new(b.as_ref().to_vec()))
                .collect()
        }),
    }
}

fn clone_msgs(msgs: &[ChatMessage]) -> Vec<ChatMessage> {
    msgs.iter().map(clone_msg).collect()
}

fn encode_colored_png(width: u32, height: u32, r_base: u8, g_base: u8, b_base: u8) -> Vec<u8> {
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let r = r_base.wrapping_add(((x * 7 + y * 3) & 0x3F) as u8);
            let g = g_base.wrapping_add(((x * 5 + y * 11) & 0x3F) as u8);
            let b = b_base.wrapping_add(((x * 13 + y * 2) & 0x3F) as u8);
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    let mut bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
        .expect("encode synthetic PNG");
    bytes
}

// ============================================================================
// Deterministic RNG & Synthetic Checkpoint Builder
// ============================================================================

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(6364136223846793005).wrapping_add(1))
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        (lo as f64 + u * ((hi - lo) as f64)) as f32
    }
    fn vec_f32(&mut self, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(lo, hi)).collect()
    }
    fn bf16(&mut self, shape: &[i64], scale: f32) -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals = self.vec_f32(n, -scale, scale);
        MxArray::from_float32(&vals, shape)
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
    }
    fn f32(&mut self, shape: &[i64], lo: f32, hi: f32) -> MxArray {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let vals = self.vec_f32(n, lo, hi);
        MxArray::from_float32(&vals, shape).unwrap()
    }
}

/// Synthetic Tekken v15 tokenizer (`vocab_size = 366`: 100 special tokens + 256 byte tokens + 10 merges).
const SYNTHETIC_VOCAB_SIZE: usize = 366;

fn build_synthetic_tekken_json() -> Vec<u8> {
    let mut vocab = Vec::new();
    for b in 0u8..=255u8 {
        let token_bytes = base64_simd::STANDARD.encode_to_string([b]);
        let token_str = if b < 0x80 {
            serde_json::Value::String((b as char).to_string())
        } else {
            serde_json::Value::Null
        };
        vocab.push(serde_json::json!({
            "rank": b as usize,
            "token_bytes": token_bytes,
            "token_str": token_str,
        }));
    }
    let extras: &[&[u8]] = &[
        b"he", b"ll", b"lo", b"hello", b"ab", b"cd", b"abcd", b"aa", b"aaaa", b"world",
    ];
    for (offset, bytes) in extras.iter().enumerate() {
        let rank = 256 + offset;
        vocab.push(serde_json::json!({
            "rank": rank,
            "token_bytes": base64_simd::STANDARD.encode_to_string(*bytes),
            "token_str": std::str::from_utf8(bytes).ok(),
        }));
    }

    let num_special = 100usize;
    let total_vocab = num_special + vocab.len();
    assert_eq!(total_vocab, SYNTHETIC_VOCAB_SIZE);

    let special_tokens = serde_json::json!([
        {"rank": 0, "token_str": "<unk>", "is_control": true},
        {"rank": 1, "token_str": "<s>", "is_control": true},
        {"rank": 2, "token_str": "</s>", "is_control": true},
        {"rank": 3, "token_str": "[INST]", "is_control": true},
        {"rank": 4, "token_str": "[/INST]", "is_control": true},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
        {"rank": 10, "token_str": "[IMG]", "is_control": true},
        {"rank": 11, "token_str": "<pad>", "is_control": true},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": true},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
        {"rank": 32, "token_str": "[ARGS]", "is_control": true},
        {"rank": 33, "token_str": "[CALL_ID]", "is_control": true},
        {"rank": 34, "token_str": "[THINK]", "is_control": false},
        {"rank": 35, "token_str": "[/THINK]", "is_control": false},
        {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
        {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true},
    ]);

    let doc = serde_json::json!({
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            "num_vocab_tokens": total_vocab,
            "default_vocab_size": total_vocab,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
        "image": {
            "image_patch_size": 14,
            "max_image_size": 28,
            "spatial_merge_size": 2,
        },
        "model_settings_builder": {
            "reasoning_effort": {
                "type": "enum",
                "accepts_none": true,
                "default": "high",
                "values": ["low", "high", "max"],
            },
        },
    });
    serde_json::to_vec(&doc).expect("serialize synthetic tekken.json")
}

#[derive(Clone, Copy)]
enum CheckpointMode {
    /// Standard full non-zero random weights (GDP + Full/Shared DSA + MXFP4 MoE + Dense + MTP + Vision).
    Random {
        topk: usize,
        mtp_aligned: bool,
        with_vision: bool,
    },
    /// Deterministic finite-state checkpoint that emits `[THINK]hi[/THINK][TOOL_CALLS]fn[ARGS]{}</s>`
    /// after `[/INST]` and `OK</s>` after `[/TOOL_RESULTS]`.
    ScriptedChat,
}

fn make_engine_config(topk: usize, with_vision: bool) -> NemoChonkConfig {
    let pattern = "M-M*EME*E".to_string();
    let sharing = "off,off,off,full,off,off,off,shared,off".to_string();
    let vision_encoder = with_vision.then(|| VisionEncoderConfig {
        image_token_id: 10,
        image_break_token_id: 12,
        image_end_token_id: 13,
        intermediate_size: 64,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        mm_projector_id: "mlp".to_string(),
        spatial_merge_size: 2,
        hidden_size: 32,
        num_channels: 3,
        image_size: 28,
        max_image_size: 28,
        patch_size: 14,
        rope_theta: 10_000.0,
        add_pre_mm_projector_layer_norm: true,
        adapter_bias: false,
        projector_gelu_tanh_approximate: true,
    });
    let mut cfg = NemoChonkConfig {
        dim: 64,
        n_layers: pattern.len(),
        head_dim: 256,
        hidden_dim: 128,
        n_heads: 4,
        n_kv_heads: 1,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        vocab_size: SYNTHETIC_VOCAB_SIZE,
        tied_embeddings: false,
        max_position_embeddings: 4096,
        nope: Some("nope".to_string()),
        hybrid_layer_pattern: pattern,
        layer_naming_convention: "megatron".to_string(),
        ffn_type: "squared_relu".to_string(),
        squared_relu_tanh_clamp_scale: 16.0,
        unemb_logits_in_fp32: true,
        residual_in_fp32: false,
        dsa: Some(DsaConfig {
            topk,
            n_heads: 4,
            head_dim: 128,
            rope_head_dim: 0,
            match_nope: true,
            ssmax_scaling: false,
            norm_eps: 1e-6,
            sharing: Some(sharing),
            fp8_indexer: true,
            fp8_kv_cache: false,
        }),
        moe: Some(MoeConfig {
            num_experts: 16,
            num_experts_per_tok: 4,
            num_expert_groups: 1,
            num_expert_groups_per_tok: 1,
            routed_scale: 2.0,
            expert_hidden_dim: 64,
            num_shared_experts: 1,
            expert_latent_dim: 64,
            expert_latent_rms_norm: true,
            shortcut_moe_pos1: true,
            experts_fake_quant: Some("mxfp4".to_string()),
            renorm_strategy: "NORMALIZED_SIGMOID".to_string(),
            use_load_balancing_bias: true,
            router_bias_space: "score".to_string(),
        }),
        gdp: GdpConfig {
            n_qk_heads: 2,
            n_v_heads: 2,
            qk_head_dim: 128,
            v_head_dim: 64,
            conv_kernel_size: 4,
            output_gate: "mamba2".to_string(),
            decay: GdpDecayConfig {
                activation: "softplus".to_string(),
                lower_bound: None,
            },
            num_householder: 3,
        },
        residual: ResidualConfig {
            residual_discount: None,
            wide_residual: WideResidualConfig {
                num_residuals: 3,
                wide_embedding: false,
                write_init_scale: 0.01,
                retention: WideResidualRetentionConfig {
                    init: 0.999,
                    max_forget: 0.1,
                },
            },
        },
        vision_encoder,
        mtp: Some(MtpConfig {
            n_layers: 1,
            depth: 3,
            target_activation_layers: Some("-1".to_string()),
            norm_strategy: "megatron".to_string(),
            is_moe: true,
            nope: Some("nope".to_string()),
            shortcut_moe: true,
            dsa: Some(DsaConfig {
                topk,
                n_heads: 4,
                head_dim: 128,
                rope_head_dim: 0,
                match_nope: true,
                ssmax_scaling: false,
                norm_eps: 1e-6,
                sharing: None,
                fp8_indexer: true,
                fp8_kv_cache: false,
            }),
        }),
        quantization: None,
        converted: None,
        blocks: Vec::new(),
    };
    cfg.finalize_and_validate().unwrap();
    cfg
}

fn add_moe_tensors(
    tensors: &mut HashMap<String, MxArray>,
    rng: &mut Lcg,
    prefix: &str,
    d: i64,
    s: i64,
    moe_cfg: &MoeConfig,
    wide: bool,
    zero_outputs: bool,
    small_scale: f32,
) {
    let d_lat = moe_cfg.expert_latent_dim as i64;
    let i_exp = moe_cfg.expert_hidden_dim as i64;
    if wide {
        tensors.insert(
            format!("{prefix}.ffn_connection.reader.read_logit"),
            rng.bf16(&[s], 0.2),
        );
        tensors.insert(
            format!("{prefix}.ffn_connection.writer.write_logit"),
            if zero_outputs {
                MxArray::from_float32(&[-20.0f32; 3], &[s])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            } else {
                rng.bf16(&[s], 0.2)
            },
        );
        tensors.insert(
            format!("{prefix}.ffn_connection.writer.discount.retention_logit"),
            if zero_outputs {
                MxArray::from_float32(&[20.0f32; 3], &[s])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            } else {
                rng.bf16(&[s], 1.5)
            },
        );
        tensors.insert(
            format!("{prefix}.shortcut_moe_reader.read_logit"),
            rng.bf16(&[s], 0.2),
        );
    }
    tensors.insert(
        format!("{prefix}.ffn_norm.weight"),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    tensors.insert(
        format!("{prefix}.shortcut_moe_pre_norm.weight"),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    tensors.insert(
        format!("{prefix}.gate.weight"),
        rng.bf16(&[moe_cfg.num_experts as i64, d], 0.1),
    );
    tensors.insert(
        format!("{prefix}.router_biases"),
        rng.f32(&[moe_cfg.num_experts as i64], -0.1, 0.1),
    );
    tensors.insert(
        format!("{prefix}.routed_expert_down_proj.weight"),
        rng.bf16(&[d_lat, d], 0.06),
    );
    tensors.insert(
        format!("{prefix}.routed_expert_norm.weight"),
        MxArray::ones(&[d_lat], Some(DType::BFloat16)).unwrap(),
    );
    tensors.insert(
        format!("{prefix}.routed_expert_up_proj.weight"),
        if zero_outputs {
            MxArray::zeros(&[d, d_lat], Some(DType::BFloat16)).unwrap()
        } else {
            rng.bf16(&[d, d_lat], 0.06 * small_scale)
        },
    );
    for e in 0..moe_cfg.num_experts {
        let w1_bytes: Vec<u8> = (0..(i_exp * (d_lat / 2)) as usize)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let w1_sc: Vec<u8> = vec![121u8; (i_exp * (d_lat / 32)) as usize];
        let w2_bytes: Vec<u8> = (0..(d_lat * (i_exp / 2)) as usize)
            .map(|_| (rng.next_u32() & 0xFF) as u8)
            .collect();
        let w2_sc: Vec<u8> = vec![121u8; (d_lat * (i_exp / 32)) as usize];
        tensors.insert(
            format!("{prefix}.experts.{e}.w1.weight"),
            MxArray::from_uint8(&w1_bytes, &[i_exp, d_lat / 2]).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.experts.{e}.w1.weight_scale"),
            MxArray::from_uint8(&w1_sc, &[i_exp, d_lat / 32]).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.experts.{e}.w2.weight"),
            MxArray::from_uint8(&w2_bytes, &[d_lat, i_exp / 2]).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.experts.{e}.w2.weight_scale"),
            MxArray::from_uint8(&w2_sc, &[d_lat, i_exp / 32]).unwrap(),
        );
    }
    tensors.insert(
        format!("{prefix}.shared_experts.w1.weight"),
        rng.bf16(&[i_exp, d], 0.08),
    );
    tensors.insert(
        format!("{prefix}.shared_experts.w2.weight"),
        if zero_outputs {
            MxArray::zeros(&[d, i_exp], Some(DType::BFloat16)).unwrap()
        } else {
            rng.bf16(&[d, i_exp], 0.08 * small_scale)
        },
    );
}

fn add_dsa_tensors(
    tensors: &mut HashMap<String, MxArray>,
    rng: &mut Lcg,
    prefix: &str,
    d: i64,
    n_heads: i64,
    hd: i64,
    dsa_cfg: &DsaConfig,
    has_indexer: bool,
    zero_outputs: bool,
    small_scale: f32,
) {
    tensors.insert(
        format!("{prefix}.attention.wq.weight"),
        rng.bf16(&[n_heads * hd, d], 0.08),
    );
    tensors.insert(
        format!("{prefix}.attention.wk.weight"),
        rng.bf16(&[hd, d], 0.08),
    );
    tensors.insert(
        format!("{prefix}.attention.wv.weight"),
        rng.bf16(&[hd, d], 0.08),
    );
    tensors.insert(
        format!("{prefix}.attention.wo.weight"),
        if zero_outputs {
            MxArray::zeros(&[d, n_heads * hd], Some(DType::BFloat16)).unwrap()
        } else {
            rng.bf16(&[d, n_heads * hd], 0.04 * small_scale)
        },
    );
    if has_indexer {
        let id = dsa_cfg.head_dim as i64;
        let ih = dsa_cfg.n_heads as i64;
        tensors.insert(
            format!("{prefix}.attention.indexer.q_input_norm.weight"),
            MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.attention.indexer.q_input_norm.bias"),
            MxArray::zeros(&[d], Some(DType::BFloat16)).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.attention.indexer.wq_b.weight"),
            rng.bf16(&[ih * id, d], 0.08),
        );
        tensors.insert(
            format!("{prefix}.attention.indexer.wk.weight"),
            rng.bf16(&[id, d], 0.05),
        );
        tensors.insert(
            format!("{prefix}.attention.indexer.weights_proj.weight"),
            rng.bf16(&[ih, d], 0.05),
        );
        tensors.insert(
            format!("{prefix}.attention.indexer.k_norm.weight"),
            MxArray::ones(&[id], Some(DType::BFloat16)).unwrap(),
        );
        tensors.insert(
            format!("{prefix}.attention.indexer.k_norm.bias"),
            MxArray::zeros(&[id], Some(DType::BFloat16)).unwrap(),
        );
    }
}

fn write_synthetic_checkpoint(dir: &Path, seed: u64, mode: CheckpointMode) {
    let (topk, mtp_aligned, with_vision, zero_trunk) = match mode {
        CheckpointMode::Random {
            topk,
            mtp_aligned,
            with_vision,
        } => (topk, mtp_aligned, with_vision, false),
        CheckpointMode::ScriptedChat => (64, false, false, true),
    };
    let cfg = make_engine_config(topk, with_vision);
    let mut rng = Lcg::new(seed);
    let d = cfg.dim as i64;
    let v = cfg.vocab_size as i64;
    let s = cfg.num_residual_streams() as i64;
    let hd = cfg.head_dim as i64;
    let n_heads = cfg.n_heads as i64;
    let moe_cfg = cfg.moe.as_ref().unwrap();
    let dsa_cfg = cfg.dsa.as_ref().unwrap();

    let mut tensors: HashMap<String, MxArray> = HashMap::new();

    if zero_trunk {
        // Construct an orthogonal finite-state chain in `tok_embeddings` + `output.weight`
        // so the real GPU forward deterministically generates:
        //   Turn 1 (prompt ends with `[/INST]` = 4):
        //     [THINK] h i [/THINK] [TOOL_CALLS] f n [ARGS] { } </s>
        //   Tool turn (prompt ends with `[/TOOL_RESULTS]` = 8):
        //     O K </s>
        let byte_tok = |b: u8| 100usize + b as usize;
        let transitions: &[(usize, usize)] = &[
            (TEKKEN_END_INST_ID as usize, TEKKEN_BEGIN_THINK_ID as usize),
            (TEKKEN_BEGIN_THINK_ID as usize, byte_tok(b'h')),
            (byte_tok(b'h'), byte_tok(b'i')),
            (byte_tok(b'i'), TEKKEN_END_THINK_ID as usize),
            (TEKKEN_END_THINK_ID as usize, TEKKEN_TOOL_CALLS_ID as usize),
            (TEKKEN_TOOL_CALLS_ID as usize, byte_tok(b'f')),
            (byte_tok(b'f'), byte_tok(b'n')),
            (byte_tok(b'n'), TEKKEN_ARGS_ID as usize),
            (TEKKEN_ARGS_ID as usize, byte_tok(b'{')),
            (byte_tok(b'{'), byte_tok(b'}')),
            (byte_tok(b'}'), TEKKEN_EOS_ID as usize),
            (TEKKEN_END_TOOL_RESULTS_ID as usize, byte_tok(b'O')),
            (byte_tok(b'O'), byte_tok(b'K')),
            (byte_tok(b'K'), TEKKEN_EOS_ID as usize),
        ];
        assert!(transitions.len() < cfg.dim);
        let mut emb_vals = vec![0.0f32; cfg.vocab_size * cfg.dim];
        let mut lm_vals = vec![0.0f32; cfg.vocab_size * cfg.dim];
        // Give every non-chain token a fallback unit dim so RMSNorm is well-conditioned.
        let fallback_dim = cfg.dim - 1;
        for tok in 0..cfg.vocab_size {
            emb_vals[tok * cfg.dim + fallback_dim] = 1.0;
        }
        for (slot, &(src, dst)) in transitions.iter().enumerate() {
            emb_vals[src * cfg.dim + fallback_dim] = 0.0;
            emb_vals[src * cfg.dim + slot] = 1.0;
            lm_vals[dst * cfg.dim + slot] = 20.0;
        }
        // Fallback EOS for any unscripted state.
        lm_vals[(TEKKEN_EOS_ID as usize) * cfg.dim + fallback_dim] = 10.0;

        tensors.insert(
            "tok_embeddings.weight".into(),
            MxArray::from_float32(&emb_vals, &[v, d])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        );
        tensors.insert(
            "output.weight".into(),
            MxArray::from_float32(&lm_vals, &[v, d])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        );
        tensors.insert(
            "wide_residual_readout.read_logit".into(),
            MxArray::from_float32(&[10.0f32, -10.0, -10.0], &[s])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        );
    } else if mtp_aligned {
        // Full non-zero weights where the MTP head closely predicts the next
        // trunk token on a substantial fraction of decode steps (producing both
        // accepted drafts AND natural rejections across 24 tokens).
        let mut emb_vals = rng.vec_f32(cfg.vocab_size * cfg.dim, -0.25, 0.25);
        let mut lm_vals = rng.vec_f32(cfg.vocab_size * cfg.dim, -0.15, 0.15);
        // Embed a cyclic subspace on dims 0..8 over 4 readable ASCII tokens ('p'..'s')
        // (no BPE merge in synthetic tekken.json) so both trunk and MTP strongly track
        // the next token while full GDP+DSA+MoE dynamics remain active on dims 8..64.
        let cycle_toks = [
            100 + b'p' as usize,
            100 + b'q' as usize,
            100 + b'r' as usize,
            100 + b's' as usize,
        ];
        for (k, &tok) in cycle_toks.iter().enumerate() {
            let next_tok = cycle_toks[(k + 1) % cycle_toks.len()];
            emb_vals[tok * cfg.dim + k] = 1.6;
            lm_vals[next_tok * cfg.dim + k] = 4.5;
        }
        tensors.insert(
            "tok_embeddings.weight".into(),
            MxArray::from_float32(&emb_vals, &[v, d])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        );
        tensors.insert(
            "output.weight".into(),
            MxArray::from_float32(&lm_vals, &[v, d])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        );
        tensors.insert(
            "wide_residual_readout.read_logit".into(),
            MxArray::from_float32(&[4.0f32, -1.0, -1.0], &[s])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        );
    } else {
        tensors.insert("tok_embeddings.weight".into(), rng.bf16(&[v, d], 0.25));
        tensors.insert("output.weight".into(), rng.bf16(&[v, d], 0.15));
        tensors.insert(
            "wide_residual_readout.read_logit".into(),
            rng.bf16(&[s], 0.3),
        );
    }
    tensors.insert(
        "norm.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );

    let trunk_scale = if mtp_aligned { 0.08 } else { 1.0 };

    for &spec in &cfg.blocks {
        let mp = format!("layers.{}", spec.mixer_sublayer);
        tensors.insert(
            format!("{mp}.attention_connection.reader.read_logit"),
            rng.bf16(&[s], 0.2),
        );
        tensors.insert(
            format!("{mp}.attention_connection.writer.write_logit"),
            if zero_trunk {
                MxArray::from_float32(&[-20.0f32; 3], &[s])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            } else {
                rng.bf16(&[s], 0.2)
            },
        );
        tensors.insert(
            format!("{mp}.attention_connection.writer.discount.retention_logit"),
            if zero_trunk {
                MxArray::from_float32(&[20.0f32; 3], &[s])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            } else {
                rng.bf16(&[s], 1.5)
            },
        );
        tensors.insert(
            format!("{mp}.attention_norm.weight"),
            MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
        );
        match spec.mixer {
            MixerKind::Gdp => {
                let h = cfg.gdp.n_qk_heads as i64;
                let n_h = cfg.gdp.num_householder as i64;
                let dk = cfg.gdp.qk_head_dim as i64;
                let dv = cfg.gdp.v_head_dim as i64;
                tensors.insert(
                    format!("{mp}.attention.wq.weight"),
                    rng.bf16(&[h * dk, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.wk.weight"),
                    rng.bf16(&[h * n_h * dk, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.wv.weight"),
                    rng.bf16(&[h * n_h * dv, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.wo_gate.weight"),
                    rng.bf16(&[h * dv, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.w_decay.weight"),
                    rng.bf16(&[h, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.w_beta.weight"),
                    rng.bf16(&[h * n_h, d], 0.05),
                );
                tensors.insert(
                    format!("{mp}.attention.q_conv1d.weight"),
                    rng.bf16(&[h * dk, 4], 0.1),
                );
                tensors.insert(
                    format!("{mp}.attention.k_conv1d.weight"),
                    rng.bf16(&[h * n_h * dk, 4], 0.1),
                );
                tensors.insert(
                    format!("{mp}.attention.v_conv1d.weight"),
                    rng.bf16(&[h * n_h * dv, 4], 0.1),
                );
                tensors.insert(format!("{mp}.attention.decay.A_log"), rng.bf16(&[h], 0.5));
                tensors.insert(format!("{mp}.attention.decay.dt_bias"), rng.bf16(&[h], 0.3));
                tensors.insert(
                    format!("{mp}.attention.o_norm.weight"),
                    MxArray::ones(&[h * dv], Some(DType::BFloat16)).unwrap(),
                );
                tensors.insert(
                    format!("{mp}.attention.wo.weight"),
                    if zero_trunk {
                        MxArray::zeros(&[d, h * dv], Some(DType::BFloat16)).unwrap()
                    } else {
                        rng.bf16(&[d, h * dv], 0.05 * trunk_scale)
                    },
                );
            }
            MixerKind::Dsa => {
                add_dsa_tensors(
                    &mut tensors,
                    &mut rng,
                    &mp,
                    d,
                    n_heads,
                    hd,
                    dsa_cfg,
                    spec.has_indexer(),
                    zero_trunk,
                    trunk_scale,
                );
            }
        }
        match spec.ffn {
            FfnKind::None => {}
            FfnKind::Dense => {
                let fp = format!("layers.{}", spec.ffn_sublayer.unwrap());
                tensors.insert(
                    format!("{fp}.ffn_connection.reader.read_logit"),
                    rng.bf16(&[s], 0.2),
                );
                tensors.insert(
                    format!("{fp}.ffn_connection.writer.write_logit"),
                    if zero_trunk {
                        MxArray::from_float32(&[-20.0f32; 3], &[s])
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap()
                    } else {
                        rng.bf16(&[s], 0.2)
                    },
                );
                tensors.insert(
                    format!("{fp}.ffn_connection.writer.discount.retention_logit"),
                    if zero_trunk {
                        MxArray::from_float32(&[20.0f32; 3], &[s])
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap()
                    } else {
                        rng.bf16(&[s], 1.5)
                    },
                );
                tensors.insert(
                    format!("{fp}.ffn_norm.weight"),
                    MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
                );
                tensors.insert(
                    format!("{fp}.ffn.ffn.w1.weight"),
                    rng.bf16(&[cfg.hidden_dim as i64, d], 0.08),
                );
                tensors.insert(
                    format!("{fp}.ffn.ffn.w2.weight"),
                    if zero_trunk {
                        MxArray::zeros(&[d, cfg.hidden_dim as i64], Some(DType::BFloat16)).unwrap()
                    } else {
                        rng.bf16(&[d, cfg.hidden_dim as i64], 0.08 * trunk_scale)
                    },
                );
            }
            FfnKind::Moe => {
                add_moe_tensors(
                    &mut tensors,
                    &mut rng,
                    &mp,
                    d,
                    s,
                    moe_cfg,
                    true,
                    zero_trunk,
                    trunk_scale,
                );
            }
        }
    }

    // Built-in MTP drafter weights (`mtp_layers.0`).
    tensors.insert(
        "mtp_norm_e.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    tensors.insert(
        "mtp_norm_h.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    if mtp_aligned {
        // Project `[e, h] -> e` (identity on embedding half `0..D`, small mix on `h`)
        // so `h_draft` closely tracks `tok_embeddings[t_{k+1}]` and matches the trunk's
        // next-token argmax on our cyclic tokens while staying non-trivial!
        let mut lin = vec![0.0f32; cfg.dim * 2 * cfg.dim];
        for i in 0..cfg.dim {
            lin[i * (2 * cfg.dim) + i] = 1.0;
            lin[i * (2 * cfg.dim) + cfg.dim + i] = 0.05;
        }
        tensors.insert(
            "mtp_linear.weight".into(),
            MxArray::from_float32(&lin, &[d, 2 * d])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        );
    } else {
        tensors.insert("mtp_linear.weight".into(), rng.bf16(&[d, 2 * d], 0.06));
    }
    tensors.insert(
        "mtp_norm.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    tensors.insert(
        "mtp_layers.0.attention_norm.weight".into(),
        MxArray::ones(&[d], Some(DType::BFloat16)).unwrap(),
    );
    let mtp_scale = if mtp_aligned { 0.02 } else { 1.0 };
    add_dsa_tensors(
        &mut tensors,
        &mut rng,
        "mtp_layers.0",
        d,
        n_heads,
        hd,
        dsa_cfg,
        true,
        false,
        mtp_scale,
    );
    add_moe_tensors(
        &mut tensors,
        &mut rng,
        "mtp_layers.0",
        d,
        s,
        moe_cfg,
        false,
        false,
        mtp_scale,
    );

    // Optional Pixtral vision encoder weights.
    if let Some(ref vc) = cfg.vision_encoder {
        let dv = vc.hidden_size as i64;
        let p = vc.patch_size as i64;
        let c_in = vc.num_channels as i64;
        let inter = vc.intermediate_size as i64;
        let merge2 = (vc.spatial_merge_size * vc.spatial_merge_size) as i64;

        tensors.insert(
            "vision_encoder.patch_conv.weight".into(),
            rng.bf16(&[dv, c_in, p, p], 0.15),
        );
        tensors.insert(
            "vision_encoder.ln_pre.weight".into(),
            MxArray::ones(&[dv], Some(DType::BFloat16)).unwrap(),
        );
        for li in 0..vc.num_hidden_layers {
            let lp = format!("vision_encoder.transformer.layers.{li}");
            tensors.insert(
                format!("{lp}.attention_norm.weight"),
                MxArray::ones(&[dv], Some(DType::BFloat16)).unwrap(),
            );
            tensors.insert(
                format!("{lp}.attention.wq.weight"),
                rng.bf16(&[dv, dv], 0.1),
            );
            tensors.insert(
                format!("{lp}.attention.wk.weight"),
                rng.bf16(&[dv, dv], 0.1),
            );
            tensors.insert(
                format!("{lp}.attention.wv.weight"),
                rng.bf16(&[dv, dv], 0.1),
            );
            tensors.insert(
                format!("{lp}.attention.wo.weight"),
                rng.bf16(&[dv, dv], 0.1),
            );
            tensors.insert(
                format!("{lp}.ffn_norm.weight"),
                MxArray::ones(&[dv], Some(DType::BFloat16)).unwrap(),
            );
            tensors.insert(
                format!("{lp}.feed_forward.w1.weight"),
                rng.bf16(&[inter, dv], 0.1),
            );
            tensors.insert(
                format!("{lp}.feed_forward.w3.weight"),
                rng.bf16(&[inter, dv], 0.1),
            );
            tensors.insert(
                format!("{lp}.feed_forward.w2.weight"),
                rng.bf16(&[dv, inter], 0.1),
            );
        }
        tensors.insert(
            "pre_mm_projector_norm.weight".into(),
            MxArray::ones(&[dv], Some(DType::BFloat16)).unwrap(),
        );
        tensors.insert(
            "patch_merger.merging_layer.weight".into(),
            rng.bf16(&[dv, dv * merge2], 0.15),
        );
        tensors.insert(
            "vision_language_adapter.w_in.weight".into(),
            rng.bf16(&[d, dv], 0.15),
        );
        tensors.insert(
            "vision_language_adapter.w_out.weight".into(),
            rng.bf16(&[d, d], 0.15),
        );
    }

    std::fs::write(
        dir.join("params.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .expect("write params.json");
    std::fs::write(dir.join("tekken.json"), build_synthetic_tekken_json())
        .expect("write tekken.json");
    save_safetensors(dir.join("model.safetensors"), &mut tensors, None)
        .expect("write model.safetensors");
}

fn no_disk_opts() -> NemoChonkLoadOptions {
    NemoChonkLoadOptions {
        cache_disk: Some("0".to_string()),
        persist_paged_cache: Some(false),
        ..Default::default()
    }
}

fn no_disk_bf16_opts() -> NemoChonkLoadOptions {
    NemoChonkLoadOptions {
        kv_format: Some("bf16".to_string()),
        ..no_disk_opts()
    }
}

fn greedy_cfg(max_new: i32, enable_mtp: bool, owner: Option<&str>) -> ChatConfig {
    ChatConfig {
        temperature: Some(0.0),
        max_new_tokens: Some(max_new),
        enable_mtp: Some(enable_mtp),
        mtp_depth: enable_mtp.then_some(3),
        reuse_cache: Some(true),
        cache_owner_id: owner.map(str::to_string),
        report_performance: Some(true),
        include_reasoning: Some(true),
        ..Default::default()
    }
}

// ============================================================================
// Test 1: Single-turn & Multi-turn Chat + [THINK] + [TOOL_CALLS] + Streaming
// ============================================================================

#[tokio::test]
async fn test_1_single_and_multi_turn_chat_think_tools_and_streaming() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t1_chat"));
    write_synthetic_checkpoint(&ckpt.0, 101, CheckpointMode::ScriptedChat);

    let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
        .await
        .expect("load scripted NemoChonkModel");

    assert!(model.has_block_paged_cache());
    assert!(model.has_mtp_weights());
    assert!(model.mtp_auto_enabled());
    assert!(!model.has_vision());
    assert!(!model.supports_images());
    assert!(model.max_concurrent_sequences() >= 2);
    assert_eq!(model.state_tier_mode(), "off");
    assert!(model.state_tier_namespace().is_none());

    let limits = model.context_limits().expect("context_limits");
    assert_eq!(limits.paged_block_size, 32);
    assert_eq!(limits.kv_format, default_nemochonk_kv_format().as_str());
    assert!(limits.has_mtp);
    assert!(!limits.has_vision);

    let cfg_js = model.get_config();
    assert_eq!(cfg_js.vocab_size, SYNTHETIC_VOCAB_SIZE as u32);
    assert_eq!(cfg_js.num_gdp_layers, 3);
    assert_eq!(cfg_js.num_dsa_layers, 2);

    let tools = vec![ToolDefinition {
        r#type: "function".to_string(),
        function: FunctionDefinition {
            name: "fn".to_string(),
            description: Some("Synthetic test tool".to_string()),
            parameters: Some(FunctionParameters {
                r#type: "object".to_string(),
                properties: None,
                required: None,
            }),
        },
    }];

    // Exercise native Tekken v15 `apply_chat_template`.
    let tmpl_ids = model
        .apply_chat_template(
            vec![msg("user", "hello")],
            Some(true),
            Some(tools.clone()),
            Some(true),
            Some("high".to_string()),
        )
        .await
        .expect("apply_chat_template");
    assert!(!tmpl_ids.is_empty());

    // Turn 1: single-turn start -> expects `[THINK]hi[/THINK][TOOL_CALLS]fn[ARGS]{}</s>`.
    let mut cfg1 = greedy_cfg(32, false, Some("session_1"));
    cfg1.tools = Some(tools.clone());
    let mut conv = vec![msg("user", "call fn please")];
    let turn1 = model
        .chat_session_start(clone_msgs(&conv), Some(cfg1.clone()))
        .await
        .expect("turn 1 chat_session_start");

    assert_eq!(turn1.thinking.as_deref(), Some("hi"));
    assert_eq!(turn1.finish_reason, "tool_calls");
    assert_eq!(turn1.tool_calls.len(), 1);
    assert_eq!(turn1.tool_calls[0].name, "fn");
    assert_eq!(turn1.tool_calls[0].status, "ok");
    assert!(turn1.text.is_empty());

    // Turn 2: `chat_session_continue_tool` -> expects `OK</s>` with cache reuse!
    let tool_call_id = turn1.tool_calls[0].id.clone();
    let mut asst_tool = msg("assistant", &turn1.text);
    asst_tool.reasoning_content = turn1.thinking.clone();
    asst_tool.tool_calls = Some(vec![ToolCall {
        id: Some(tool_call_id.clone()),
        name: turn1.tool_calls[0].name.clone(),
        arguments: serde_json::to_string(&turn1.tool_calls[0].arguments).unwrap(),
    }]);
    let mut tool_msg = msg("tool", "42");
    tool_msg.tool_call_id = Some(tool_call_id);
    conv.push(asst_tool);
    conv.push(tool_msg);

    let turn2 = model
        .chat_session_continue_tool(clone_msgs(&conv), Some(cfg1.clone()))
        .await
        .expect("turn 2 chat_session_continue_tool");
    assert_eq!(turn2.text, "OK");
    assert_eq!(turn2.finish_reason, "stop");
    assert!(
        turn2.cached_tokens > 0,
        "expected cached_tokens > 0 on tool continuation, got {}",
        turn2.cached_tokens
    );

    // Turn 3: `chat_session_continue` -> multi-turn continuation with cache reuse!
    conv.push(msg("assistant", &turn2.text));
    conv.push(msg("user", "another question"));
    let turn3 = model
        .chat_session_continue(clone_msgs(&conv), Some(cfg1.clone()))
        .await
        .expect("turn 3 chat_session_continue");
    assert!(
        turn3.cached_tokens > 0,
        "expected cached_tokens > 0 on multi-turn continuation, got {}",
        turn3.cached_tokens
    );
    assert_eq!(turn3.thinking.as_deref(), Some("hi"));
    assert_eq!(turn3.tool_calls.len(), 1);

    // Streaming test: `chat_stream_session_start_rust` -> real `MistralStreamEmitter` chunks!
    let mut stream_cfg = greedy_cfg(32, false, Some("stream_1"));
    stream_cfg.tools = Some(tools);
    let chunks = model
        .chat_stream_session_start_rust(vec![msg("user", "call fn please")], Some(stream_cfg))
        .await
        .expect("chat_stream_session_start_rust");
    assert!(!chunks.is_empty(), "expected streaming chunks");
    let streamed_reasoning: String = chunks
        .iter()
        .filter(|c| !c.done && c.is_reasoning == Some(true))
        .map(|c| c.text.as_str())
        .collect();
    assert_eq!(streamed_reasoning, "hi");
    let final_chunk = chunks.last().expect("final chunk");
    assert!(final_chunk.done);
    assert_eq!(final_chunk.finish_reason.as_deref(), Some("tool_calls"));
    let streamed_tools = final_chunk
        .tool_calls
        .as_ref()
        .expect("terminal chunk tool_calls");
    assert_eq!(streamed_tools.len(), 1);
    assert_eq!(streamed_tools[0].name, "fn");

    model.dispose().await.expect("dispose");
}

// ============================================================================
// Test 2: Flat (`MLX_SERVE_FORCE_SERIAL=1`) vs Paged Parity (T=0, byte-exact)
// ============================================================================

#[tokio::test]
async fn test_2_flat_vs_paged_parity() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t2_parity"));
    write_synthetic_checkpoint(
        &ckpt.0,
        202,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let messages = vec![
        msg("system", "You are a concise assistant."),
        msg("user", "hello world abcd 1234567890 repeat test prompt"),
    ];

    // 1. Flat mode (`MLX_SERVE_FORCE_SERIAL=1`, flat BF16 KV).
    let flat_res = {
        let _serial = ForceSerialGuard::set(Some("1"));
        let model_flat = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(no_disk_bf16_opts()),
        )
        .await
        .expect("load flat model");
        assert!(!model_flat.has_block_paged_cache());
        assert_eq!(model_flat.max_concurrent_sequences(), 1);
        let res = model_flat
            .chat_session_start(clone_msgs(&messages), Some(greedy_cfg(24, false, None)))
            .await
            .expect("flat chat_session_start");
        model_flat.dispose().await.expect("dispose flat");
        res
    };

    // 2. Paged scheduled mode (`MLX_SERVE_FORCE_SERIAL` unset, explicit BF16 for exact parity vs flat).
    let paged_res = {
        let _serial = ForceSerialGuard::set(None);
        let model_paged = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(no_disk_bf16_opts()),
        )
        .await
        .expect("load paged model");
        assert!(model_paged.has_block_paged_cache());
        assert_eq!(
            model_paged
                .context_limits()
                .expect("paged limits")
                .kv_format,
            "bf16"
        );
        assert!(model_paged.max_concurrent_sequences() >= 2);
        let res = model_paged
            .chat_session_start(messages, Some(greedy_cfg(24, false, Some("p0"))))
            .await
            .expect("paged chat_session_start");
        model_paged.dispose().await.expect("dispose paged");
        res
    };

    assert_eq!(paged_res.num_tokens, flat_res.num_tokens);
    assert_eq!(paged_res.raw_text, flat_res.raw_text);
    assert_eq!(paged_res.text, flat_res.text);
    assert_eq!(paged_res.finish_reason, flat_res.finish_reason);
}

// ============================================================================
// Test 3: Concurrent Continuous Batching Parity (N=3 overlapping sessions)
// ============================================================================

#[tokio::test]
async fn test_3_concurrent_continuous_batching_parity() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t3_batch"));
    write_synthetic_checkpoint(
        &ckpt.0,
        303,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
        .await
        .expect("load paged model");
    assert!(model.max_concurrent_sequences() >= 3);

    let prompts = [
        vec![msg("user", "alpha prompt one short")],
        vec![msg(
            "user",
            "beta prompt two medium length with extra words hello world abcd",
        )],
        vec![msg(
            "user",
            "gamma prompt three longer sequence to cross sparse topk boundary easily hello abcd 1234567890 xyz",
        )],
    ];

    // Serial baselines.
    let mut serial_outputs = Vec::with_capacity(3);
    for (idx, p) in prompts.iter().enumerate() {
        let res = model
            .chat_session_start(
                clone_msgs(p),
                Some(greedy_cfg(20, false, Some(&format!("ser_{idx}")))),
            )
            .await
            .expect("serial turn");
        serial_outputs.push(res);
    }

    // Reset caches and run all 3 concurrently!
    model.reset_caches().await.expect("reset_caches");
    let f0 = model.chat_session_start(
        clone_msgs(&prompts[0]),
        Some(greedy_cfg(20, false, Some("conc_0"))),
    );
    let f1 = model.chat_session_start(
        clone_msgs(&prompts[1]),
        Some(greedy_cfg(20, false, Some("conc_1"))),
    );
    let f2 = model.chat_session_start(
        clone_msgs(&prompts[2]),
        Some(greedy_cfg(20, false, Some("conc_2"))),
    );
    let (r0, r1, r2) = tokio::join!(f0, f1, f2);
    let conc_outputs = [
        r0.expect("conc 0"),
        r1.expect("conc 1"),
        r2.expect("conc 2"),
    ];

    for idx in 0..3 {
        assert_eq!(
            conc_outputs[idx].raw_text, serial_outputs[idx].raw_text,
            "concurrent session {idx} diverged from serial"
        );
        assert_eq!(conc_outputs[idx].num_tokens, serial_outputs[idx].num_tokens);
    }

    let stats = model.scheduler_stats().await.expect("scheduler_stats");
    let batched_decode_steps: f64 = stats
        .decode_batch_occupancy_hist
        .iter()
        .filter(|b| b.occupancy >= 2)
        .map(|b| b.steps)
        .sum();
    let hist_pairs: Vec<(u32, f64)> = stats
        .decode_batch_occupancy_hist
        .iter()
        .map(|b| (b.occupancy, b.steps))
        .collect();
    assert!(
        stats.max_batch_occupancy >= 2 && batched_decode_steps > 0.0,
        "expected true multi-lane batched decode steps > 0, got max_batch_occupancy={} hist={hist_pairs:?}",
        stats.max_batch_occupancy
    );

    model.dispose().await.expect("dispose");
}

// ============================================================================
// Test 4: MTP Depth-3 Parity (Scheduled MTP & Exclusive MTP + Mid-cycle Rollback)
// ============================================================================

#[tokio::test]
async fn test_4_mtp_depth3_scheduled_and_exclusive_parity_and_rollback() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t4_mtp"));
    write_synthetic_checkpoint(
        &ckpt.0,
        404,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: true,
            with_vision: false,
        },
    );

    let messages = vec![msg("user", "hello p q r s test")];

    // --- Part A: Scheduled Paged AR vs Scheduled Paged MTP depth-3 + Mid-cycle Rollback (default KV format) ---
    {
        let _serial = ForceSerialGuard::set(None);
        let model =
            NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
                .await
                .expect("load scheduled model");
        assert!(model.has_block_paged_cache());
        assert!(model.has_mtp_weights());

        let ar = model
            .chat_session_start(
                clone_msgs(&messages),
                Some(greedy_cfg(24, false, Some("ar_0"))),
            )
            .await
            .expect("scheduled AR baseline");

        let sched_mtp = model
            .chat_session_start(
                clone_msgs(&messages),
                Some(greedy_cfg(24, true, Some("mtp_0"))),
            )
            .await
            .expect("scheduled MTP depth-3");

        assert_eq!(sched_mtp.raw_text, ar.raw_text, "scheduled MTP != AR");
        assert_eq!(sched_mtp.num_tokens, ar.num_tokens);
        let perf = sched_mtp
            .performance
            .as_ref()
            .expect("scheduled MTP perf metrics");
        assert!(
            perf.mtp_cycles.unwrap_or(0) > 0,
            "expected scheduled mtp_cycles > 0, got {:?}",
            perf.mtp_cycles
        );
        assert!(
            perf.mtp_mean_accepted_tokens.unwrap_or(0.0) > 0.0,
            "expected scheduled mtp_mean_accepted_tokens > 0, got {:?}",
            perf.mtp_mean_accepted_tokens
        );

        // Mid-cycle stop at 5 tokens (not a multiple of 4) followed by continuation ->
        // verifies rollback leaves KV + GDP + MTP state aligned!
        let ar_short = model
            .chat_session_start(
                clone_msgs(&messages),
                Some(greedy_cfg(5, false, Some("ar_mid"))),
            )
            .await
            .expect("AR short");
        let mut ar_hist = clone_msgs(&messages);
        ar_hist.push(msg("assistant", &ar_short.text));
        ar_hist.push(msg("user", "more"));
        let ar_cont = model
            .chat_session_continue(ar_hist, Some(greedy_cfg(10, false, Some("ar_mid"))))
            .await
            .expect("AR cont");

        let mtp_short = model
            .chat_session_start(
                clone_msgs(&messages),
                Some(greedy_cfg(5, true, Some("mtp_mid"))),
            )
            .await
            .expect("MTP short");
        assert_eq!(mtp_short.raw_text, ar_short.raw_text);
        let mut mtp_hist = clone_msgs(&messages);
        mtp_hist.push(msg("assistant", &mtp_short.text));
        mtp_hist.push(msg("user", "more"));
        let mtp_cont = model
            .chat_session_continue(mtp_hist, Some(greedy_cfg(10, true, Some("mtp_mid"))))
            .await
            .expect("MTP cont");
        assert_eq!(
            mtp_cont.raw_text, ar_cont.raw_text,
            "scheduled MTP continuation after mid-cycle stop diverged from AR"
        );
        assert!(
            mtp_cont.cached_tokens > 0 && mtp_cont.cached_tokens == ar_cont.cached_tokens,
            "expected matching warm prefix reuse after mid-cycle stop: mtp={} ar={}",
            mtp_cont.cached_tokens,
            ar_cont.cached_tokens
        );

        // Concurrent mixed AR (`K=1`) + MTP (`K=4`) wave on the same scheduler ->
        // exercises width bucketing in `run_scheduled_verify` + byte-exact parity!
        model.reset_caches().await.expect("reset before mixed wave");
        let (mix_ar, mix_mtp) = tokio::join!(
            model.chat_session_start(
                clone_msgs(&messages),
                Some(greedy_cfg(24, false, Some("mix_ar"))),
            ),
            model.chat_session_start(
                clone_msgs(&messages),
                Some(greedy_cfg(24, true, Some("mix_mtp"))),
            ),
        );
        let mix_ar = mix_ar.expect("mixed wave AR");
        let mix_mtp = mix_mtp.expect("mixed wave MTP");
        assert_eq!(mix_ar.raw_text, ar.raw_text, "mixed wave AR != baseline");
        assert_eq!(mix_mtp.raw_text, ar.raw_text, "mixed wave MTP != baseline");

        model.dispose().await.expect("dispose scheduled");
    }

    // --- Part B: Exclusive Flat MTP depth-3 (`MLX_SERVE_FORCE_SERIAL=1`, flat BF16) + Mid-cycle Rollback ---
    {
        let _serial = ForceSerialGuard::set(Some("1"));
        let model = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(no_disk_bf16_opts()),
        )
        .await
        .expect("load exclusive serial model");
        assert!(!model.has_block_paged_cache());
        assert!(model.has_mtp_weights());

        let flat_ar = model
            .chat_session_start(clone_msgs(&messages), Some(greedy_cfg(24, false, None)))
            .await
            .expect("exclusive flat AR baseline");
        model
            .reset_caches()
            .await
            .expect("reset before exclusive MTP");

        let excl_mtp = model
            .chat_session_start(clone_msgs(&messages), Some(greedy_cfg(24, true, None)))
            .await
            .expect("exclusive MTP depth-3");

        assert_eq!(
            excl_mtp.raw_text, flat_ar.raw_text,
            "exclusive MTP != flat AR"
        );
        assert_eq!(excl_mtp.num_tokens, flat_ar.num_tokens);
        let perf = excl_mtp
            .performance
            .as_ref()
            .expect("exclusive MTP perf metrics");
        assert!(
            perf.mtp_cycles.unwrap_or(0) > 0,
            "expected exclusive mtp_cycles > 0, got {:?}",
            perf.mtp_cycles
        );
        assert!(
            perf.mtp_mean_accepted_tokens.unwrap_or(0.0) > 0.0,
            "expected exclusive mtp_mean_accepted_tokens > 0, got {:?}",
            perf.mtp_mean_accepted_tokens
        );

        // Mid-cycle stop at 5 tokens then continue on exclusive flat MTP!
        model.reset_caches().await.expect("reset");
        let excl_short = model
            .chat_session_start(clone_msgs(&messages), Some(greedy_cfg(5, true, None)))
            .await
            .expect("exclusive MTP short");
        assert_eq!(excl_short.num_tokens, 5);
        let mut excl_hist = clone_msgs(&messages);
        excl_hist.push(msg("assistant", &excl_short.text));
        excl_hist.push(msg("user", "more"));
        let excl_cont = model
            .chat_session_continue(excl_hist, Some(greedy_cfg(10, true, None)))
            .await
            .expect("exclusive MTP cont");
        assert_eq!(excl_cont.num_tokens, 10);

        model.dispose().await.expect("dispose exclusive");
    }
}

// ============================================================================
// Test 5: SSD Cache (`PrefixDisk`) Restart Parity (> 64 tokens)
// ============================================================================

#[tokio::test]
async fn test_5_ssd_prefix_disk_restart_parity() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t5_ckpt"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t5_ssd"));
    write_synthetic_checkpoint(
        &ckpt.0,
        505,
        CheckpointMode::Random {
            topk: 48, // < 64 so both dense and sparse DSA indexer paths are exercised!
            mtp_aligned: false,
            with_vision: false,
        },
    );

    // Build a prompt guaranteed to be > 64 tokens (approx 90..110 tokens -> replay boundary >= 64).
    let long_system = "You are NemoChonk. ".repeat(12);
    let prompt_turn1 = vec![
        msg("system", &long_system),
        msg(
            "user",
            "Summarize this long context block deterministically: alpha beta gamma delta epsilon zeta.",
        ),
    ];

    // 1. Fresh persist-off cold baseline (ephemeral temp tier so replay-boundary
    //    chunking matches persistent mode without reading or writing `ssd_dir`).
    let (cold_t1, cold_t2) = {
        let cold_opts = NemoChonkLoadOptions {
            cache_disk: Some((256u64 * 1024 * 1024).to_string()),
            persist_paged_cache: Some(false),
            ..Default::default()
        };
        let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(cold_opts))
            .await
            .expect("load cold baseline");
        assert_eq!(
            model
                .context_limits()
                .expect("cold baseline limits")
                .kv_format,
            default_nemochonk_kv_format().as_str()
        );
        let r1 = model
            .chat_session_start(
                clone_msgs(&prompt_turn1),
                Some(greedy_cfg(16, false, Some("b"))),
            )
            .await
            .expect("cold baseline turn 1");
        assert!(
            r1.prompt_tokens > 64,
            "prompt must be > 64 tokens for SSD persistence test, got {}",
            r1.prompt_tokens
        );
        let mut hist = clone_msgs(&prompt_turn1);
        hist.push(msg("assistant", &r1.text));
        hist.push(msg("user", "follow up question"));
        let r2 = model
            .chat_session_continue(hist, Some(greedy_cfg(12, false, Some("b"))))
            .await
            .expect("cold baseline turn 2");
        model.dispose().await.expect("dispose baseline");
        (r1, r2)
    };

    let ssd_opts = || NemoChonkLoadOptions {
        cache_disk: Some((256u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };

    // 2. Instance 1: run long prompt, flush & close SSD cache, dispose & drop.
    let ns1 = {
        let model1 = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(ssd_opts()))
            .await
            .expect("load instance 1");
        assert_eq!(model1.state_tier_mode(), "persistent");
        let ns = model1.state_tier_namespace().expect("instance 1 namespace");

        let r1 = model1
            .chat_session_start(
                clone_msgs(&prompt_turn1),
                Some(greedy_cfg(16, false, Some("s1"))),
            )
            .await
            .expect("instance 1 turn 1");
        assert_eq!(r1.raw_text, cold_t1.raw_text);

        let closed = model1
            .close_cache(now_ms() + 30_000.0)
            .await
            .expect("instance 1 close_cache");
        assert!(closed, "expected close_cache to flush all waiting states");
        model1.dispose().await.expect("dispose instance 1");
        ns
    };

    // 3. Instance 2: fresh restart pointing at the exact same checkpoint & SSD `cache_dir`.
    {
        let model2 = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(ssd_opts()))
            .await
            .expect("load instance 2");
        assert_eq!(model2.state_tier_mode(), "persistent");
        assert_eq!(model2.state_tier_namespace().as_deref(), Some(ns1.as_str()));

        let r1 = model2
            .chat_session_start(
                clone_msgs(&prompt_turn1),
                Some(greedy_cfg(16, false, Some("s2"))),
            )
            .await
            .expect("instance 2 turn 1");
        assert!(
            r1.cached_tokens >= 64,
            "expected SSD prefix restore cached_tokens >= 64, got {}",
            r1.cached_tokens
        );
        assert_eq!(
            r1.raw_text, cold_t1.raw_text,
            "SSD-restored output diverged from cold baseline"
        );
        assert_eq!(r1.num_tokens, cold_t1.num_tokens);

        let stats = model2.cold_cache_stats();
        assert!(
            stats.hits > 0.0,
            "expected cold_cache_stats().hits > 0 after SSD restore, got {:?}",
            stats
        );
        assert_eq!(
            stats.corruptions, 0.0,
            "expected 0 cold cache corruptions, got {:?}",
            stats
        );

        let mut hist2 = clone_msgs(&prompt_turn1);
        hist2.push(msg("assistant", &r1.text));
        hist2.push(msg("user", "follow up question"));
        let r2 = model2
            .chat_session_continue(hist2, Some(greedy_cfg(12, false, Some("s2"))))
            .await
            .expect("instance 2 turn 2");
        assert_eq!(
            r2.raw_text, cold_t2.raw_text,
            "continuation after SSD restore diverged from cold baseline"
        );

        let _ = model2.close_cache(now_ms() + 10_000.0).await;
        model2.dispose().await.expect("dispose instance 2");
    }
}

// ============================================================================
// Test 6: Multimodal Vision Chat End-to-End (Sync + Streaming)
// ============================================================================

#[tokio::test]
async fn test_6_multimodal_vision_chat_end_to_end() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t6_vision"));
    write_synthetic_checkpoint(
        &ckpt.0,
        606,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: true,
        },
    );

    let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
        .await
        .expect("load multimodal NemoChonkModel");
    assert!(model.has_vision());
    assert!(model.supports_images());

    let png_a = encode_colored_png(28, 28, 200, 30, 10);
    let png_b = encode_colored_png(28, 28, 10, 40, 220);

    let mut m_a = msg("user", "describe image");
    m_a.images = Some(vec![Uint8Array::new(png_a.clone())]);

    let mut m_b = msg("user", "describe image");
    m_b.images = Some(vec![Uint8Array::new(png_b)]);

    let res_a = model
        .chat_session_start(
            vec![clone_msg(&m_a)],
            Some(greedy_cfg(12, false, Some("vis_a"))),
        )
        .await
        .expect("multimodal turn A");
    assert_eq!(res_a.num_tokens, 12);
    assert!(res_a.prompt_tokens > 4);

    let res_b = model
        .chat_session_start(vec![m_b], Some(greedy_cfg(12, false, Some("vis_b"))))
        .await
        .expect("multimodal turn B");
    assert_eq!(res_b.num_tokens, 12);

    // Streaming multimodal turn produces identical final text.
    let chunks = model
        .chat_stream_session_start_rust(vec![m_a], Some(greedy_cfg(12, false, Some("vis_s"))))
        .await
        .expect("multimodal streaming turn");
    assert!(chunks.last().is_some_and(|c| c.done));
    let streamed_raw: String = chunks
        .iter()
        .filter(|c| !c.done)
        .map(|c| c.text.as_str())
        .collect();
    assert_eq!(streamed_raw, res_a.text);

    model.dispose().await.expect("dispose multimodal");
}

// ============================================================================
// Test 8: SSD Cache Invalidates on Same-Size Weight Payload Change (Fix 1)
// ============================================================================

#[tokio::test]
async fn test_8_ssd_cache_invalidates_on_same_size_weight_payload_change() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t8_ssd_mut"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t8_ssd_dir"));
    write_synthetic_checkpoint(
        &ckpt.0,
        808,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let long_system = "You are NemoChonk fingerprint verification test. ".repeat(8);
    let prompt = vec![
        msg("system", &long_system),
        msg(
            "user",
            "Verify same-size weight payload mutation invalidates SSD cache.",
        ),
    ];

    let ssd_opts = || NemoChonkLoadOptions {
        cache_disk: Some((256u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };

    let (cfg, _) = load_config_from_dir(&ckpt.0).expect("load config");
    let fp_before =
        NemoChonkWeights::load_from_dir(&ckpt.0, &cfg, &NemoChonkWeightLoadOptions::all())
            .expect("load weights before")
            .checkpoint_fingerprint;

    // 1. Persist prefix (> 64 tokens) to SSD cache with original weights.
    let ns_before = {
        let model1 = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(ssd_opts()))
            .await
            .expect("load instance 1");
        let ns = model1.state_tier_namespace().expect("ns_before");
        let r1 = model1
            .chat_session_start(clone_msgs(&prompt), Some(greedy_cfg(12, false, Some("s1"))))
            .await
            .expect("instance 1 turn");
        assert!(r1.prompt_tokens > 64);
        assert!(
            model1
                .close_cache(now_ms() + 30_000.0)
                .await
                .expect("close_cache")
        );
        model1.dispose().await.expect("dispose instance 1");
        ns
    };

    // 2. Mutate tensor payload bytes in-place inside `model.safetensors` while keeping the
    //    EXACT same file byte length and IDENTICAL SafeTensors JSON header!
    let shard_path = ckpt.0.join("model.safetensors");
    let mut raw = std::fs::read(&shard_path).expect("read model.safetensors");
    let orig_len = raw.len();
    let header_len = u64::from_le_bytes(raw[..8].try_into().expect("8-byte header len")) as usize;
    let data_start = 8 + header_len;
    assert!(data_start + 64 < orig_len);
    // Flip a few BF16 exponent/mantissa bits in the middle of the tensor payload (finite values).
    let mid = data_start + ((orig_len - data_start) / 2);
    for offset in 0..16 {
        raw[mid + offset * 2] ^= 0x01;
    }
    assert_eq!(raw.len(), orig_len);
    std::fs::write(&shard_path, &raw).expect("rewrite same-size model.safetensors");

    // 3. Fingerprint must change even though filename, file length, and header are identical.
    let fp_after =
        NemoChonkWeights::load_from_dir(&ckpt.0, &cfg, &NemoChonkWeightLoadOptions::all())
            .expect("load weights after")
            .checkpoint_fingerprint;
    assert_ne!(
        fp_before, fp_after,
        "checkpoint_fingerprint collided after same-size weight payload mutation!"
    );

    // 4. Restarting against the same `cache_dir` must produce a fresh namespace and a COLD MISS
    //    (`cached_tokens == 0`, `hits == 0`) rather than restoring stale state from old weights!
    let model2 = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(ssd_opts()))
        .await
        .expect("load instance 2");
    let ns_after = model2.state_tier_namespace().expect("ns_after");
    assert_ne!(
        ns_before, ns_after,
        "SSD namespace collided after weight mutation"
    );

    let r2 = model2
        .chat_session_start(prompt, Some(greedy_cfg(12, false, Some("s2"))))
        .await
        .expect("instance 2 turn");
    assert_eq!(
        r2.cached_tokens, 0,
        "expected cold miss (cached_tokens == 0) after weight payload mutation, got {}",
        r2.cached_tokens
    );
    assert_eq!(
        model2.cold_cache_stats().hits,
        0.0,
        "expected 0 cold cache hits after weight payload mutation"
    );
    let _ = model2.close_cache(now_ms() + 10_000.0).await;
    model2.dispose().await.expect("dispose instance 2");
}

// ============================================================================
// Test 9: maxContextTokens Enforced on Serial, Flat MTP, & Multimodal (Fix 2)
// ============================================================================

#[tokio::test]
async fn test_9_context_window_enforced_across_serial_mtp_and_multimodal() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t9_ctx_limit"));
    write_synthetic_checkpoint(
        &ckpt.0,
        909,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: true,
            with_vision: true,
        },
    );

    let window = 48u32;
    let load_opts = || NemoChonkLoadOptions {
        cache_disk: Some("0".to_string()),
        persist_paged_cache: Some(false),
        max_context_tokens: Some(i64::from(window)),
        ..Default::default()
    };

    let short_msg = vec![msg("user", "hi")];
    let oversized_msg = vec![msg("user", &"overflow token ".repeat(20))];
    let png = encode_colored_png(28, 28, 180, 40, 40);
    let mut short_img_msg = msg("user", "hi");
    short_img_msg.images = Some(vec![Uint8Array::new(png.clone())]);
    let mut oversized_img_msg = msg("user", &"overflow image ".repeat(20));
    oversized_img_msg.images = Some(vec![Uint8Array::new(png)]);

    // 1. Serial (`MLX_SERVE_FORCE_SERIAL=1`): AR, Flat MTP, and Multimodal.
    {
        let _serial = ForceSerialGuard::set(Some("1"));
        let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(load_opts()))
            .await
            .expect("load serial capped model");
        assert!(!model.has_block_paged_cache());

        // (a) Serial AR (`enable_mtp = false`)
        let err = model
            .chat_session_start(
                clone_msgs(&oversized_msg),
                Some(greedy_cfg(10, false, None)),
            )
            .await
            .expect_err("serial AR must reject prompt >= maxContextTokens");
        assert!(
            err.to_string().contains("context_length_exceeded"),
            "unexpected serial AR error: {err}"
        );
        let res_ar = model
            .chat_session_start(clone_msgs(&short_msg), Some(greedy_cfg(200, false, None)))
            .await
            .expect("serial AR clamped turn");
        assert_eq!(
            res_ar.prompt_tokens + res_ar.num_tokens,
            window,
            "serial AR must clamp output to window={window}: prompt={} gen={}",
            res_ar.prompt_tokens,
            res_ar.num_tokens
        );
        assert_eq!(res_ar.finish_reason, "length");

        // (b) Flat MTP (`enable_mtp = true`)
        model.reset_caches().await.expect("reset");
        let err_mtp = model
            .chat_session_start(clone_msgs(&oversized_msg), Some(greedy_cfg(10, true, None)))
            .await
            .expect_err("flat MTP must reject prompt >= maxContextTokens");
        assert!(
            err_mtp.to_string().contains("context_length_exceeded"),
            "unexpected flat MTP error: {err_mtp}"
        );
        let res_mtp = model
            .chat_session_start(clone_msgs(&short_msg), Some(greedy_cfg(200, true, None)))
            .await
            .expect("flat MTP clamped turn");
        assert_eq!(
            res_mtp.prompt_tokens + res_mtp.num_tokens,
            window,
            "flat MTP must clamp output to window={window}: prompt={} gen={}",
            res_mtp.prompt_tokens,
            res_mtp.num_tokens
        );
        assert_eq!(res_mtp.finish_reason, "length");

        // (c) Multimodal on serial model
        model.reset_caches().await.expect("reset");
        let err_mm = model
            .chat_session_start(
                vec![clone_msg(&oversized_img_msg)],
                Some(greedy_cfg(10, false, None)),
            )
            .await
            .expect_err("serial multimodal must reject prompt >= maxContextTokens");
        assert!(
            err_mm.to_string().contains("context_length_exceeded"),
            "unexpected serial multimodal error: {err_mm}"
        );
        let res_mm = model
            .chat_session_start(
                vec![clone_msg(&short_img_msg)],
                Some(greedy_cfg(200, false, None)),
            )
            .await
            .expect("serial multimodal clamped turn");
        assert_eq!(
            res_mm.prompt_tokens + res_mm.num_tokens,
            window,
            "serial multimodal must clamp output to window={window}: prompt={} gen={}",
            res_mm.prompt_tokens,
            res_mm.num_tokens
        );
        assert_eq!(res_mm.finish_reason, "length");

        model.dispose().await.expect("dispose serial capped model");
    }

    // 2. Paged mode multimodal (routes through `run_multimodal_turn_owned`).
    {
        let _serial = ForceSerialGuard::set(None);
        let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(load_opts()))
            .await
            .expect("load paged capped model");
        assert!(model.has_block_paged_cache());

        let err_mm = model
            .chat_session_start(
                vec![oversized_img_msg],
                Some(greedy_cfg(10, false, Some("mm_ov"))),
            )
            .await
            .expect_err("paged multimodal must reject prompt >= maxContextTokens");
        assert!(
            err_mm.to_string().contains("context_length_exceeded"),
            "unexpected paged multimodal error: {err_mm}"
        );
        let res_mm = model
            .chat_session_start(
                vec![short_img_msg],
                Some(greedy_cfg(200, false, Some("mm_ok"))),
            )
            .await
            .expect("paged multimodal clamped turn");
        assert_eq!(
            res_mm.prompt_tokens + res_mm.num_tokens,
            window,
            "paged multimodal must clamp output to window={window}: prompt={} gen={}",
            res_mm.prompt_tokens,
            res_mm.num_tokens
        );
        assert_eq!(res_mm.finish_reason, "length");

        model.dispose().await.expect("dispose paged capped model");
    }
}

// ============================================================================
// Test 10: Concurrent Multi-Lane Scheduled MTP Batch Proposal Parity (Fix 4)
// ============================================================================

#[tokio::test]
async fn test_10_concurrent_multi_lane_mtp_batch_proposal_parity() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t10_conc_mtp"));
    write_synthetic_checkpoint(
        &ckpt.0,
        1010,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: true,
            with_vision: false,
        },
    );

    let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
        .await
        .expect("load paged model for concurrent MTP");
    assert!(model.has_block_paged_cache());
    assert!(model.max_concurrent_sequences() >= 3);

    let prompts = [
        vec![msg("user", "lane zero p q r s")],
        vec![msg("user", "lane one medium prompt p q r s abcd hello")],
        vec![msg(
            "user",
            "lane two longer prompt to exercise sparse topk overlay p q r s hello world abcd 123456",
        )],
    ];

    // Serial AR ground truth for each prompt.
    let mut ar_baselines = Vec::with_capacity(3);
    for (idx, p) in prompts.iter().enumerate() {
        let res = model
            .chat_session_start(
                clone_msgs(p),
                Some(greedy_cfg(20, false, Some(&format!("ar_{idx}")))),
            )
            .await
            .expect("serial AR baseline");
        ar_baselines.push(res);
    }

    // Run all 3 lanes concurrently with MTP enabled -> exercises `propose_scheduled_batch`!
    model
        .reset_caches()
        .await
        .expect("reset before concurrent MTP");
    let (r0, r1, r2) = tokio::join!(
        model.chat_session_start(
            clone_msgs(&prompts[0]),
            Some(greedy_cfg(20, true, Some("mtp_c0"))),
        ),
        model.chat_session_start(
            clone_msgs(&prompts[1]),
            Some(greedy_cfg(20, true, Some("mtp_c1"))),
        ),
        model.chat_session_start(
            clone_msgs(&prompts[2]),
            Some(greedy_cfg(20, true, Some("mtp_c2"))),
        ),
    );
    let conc_mtp = [
        r0.expect("mtp c0"),
        r1.expect("mtp c1"),
        r2.expect("mtp c2"),
    ];

    for idx in 0..3 {
        assert_eq!(
            conc_mtp[idx].raw_text, ar_baselines[idx].raw_text,
            "concurrent MTP lane {idx} diverged from serial AR baseline"
        );
        assert_eq!(conc_mtp[idx].num_tokens, ar_baselines[idx].num_tokens);
        let perf = conc_mtp[idx]
            .performance
            .as_ref()
            .expect("concurrent MTP perf");
        assert!(
            perf.mtp_cycles.unwrap_or(0) > 0,
            "expected concurrent MTP lane {idx} mtp_cycles > 0"
        );
        assert!(
            perf.mtp_mean_accepted_tokens.unwrap_or(0.0) > 0.0,
            "expected concurrent MTP lane {idx} mtp_mean_accepted_tokens > 0"
        );
    }

    model.dispose().await.expect("dispose concurrent MTP model");
}

// ============================================================================
// Test 11: Out-of-Order Tool Results Preserve Image Embeddings (Fix 6)
// ============================================================================

#[tokio::test]
async fn test_11_out_of_order_tool_results_preserve_image_embeddings() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t11_tool_imgs"));
    write_synthetic_checkpoint(
        &ckpt.0,
        1111,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: true,
        },
    );

    let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
        .await
        .expect("load multimodal model");
    assert!(model.has_vision());

    let tools = vec![ToolDefinition {
        r#type: "function".to_string(),
        function: FunctionDefinition {
            name: "render".to_string(),
            description: Some("Render an image".to_string()),
            parameters: Some(FunctionParameters {
                r#type: "object".to_string(),
                properties: Some(r#"{"id": {"type": "string"}}"#.to_string()),
                required: Some(vec!["id".to_string()]),
            }),
        },
    }];

    let mut asst = msg("assistant", "");
    asst.tool_calls = Some(vec![
        ToolCall {
            id: Some("call_a001".to_string()),
            name: "render".to_string(),
            arguments: r#"{"id":"a"}"#.to_string(),
        },
        ToolCall {
            id: Some("call_b002".to_string()),
            name: "render".to_string(),
            arguments: r#"{"id":"b"}"#.to_string(),
        },
    ]);

    // Distinct equal-size 28x28 PNGs (strong contrast across R/G/B channels).
    let img_red = encode_colored_png(28, 28, 240, 5, 5);
    let img_blue = encode_colored_png(28, 28, 5, 10, 245);

    let make_tool = |id: &str, text: &str, png: &[u8]| {
        let mut m = msg("tool", text);
        m.tool_call_id = Some(id.to_string());
        m.images = Some(vec![Uint8Array::new(png.to_vec())]);
        m
    };

    let in_order = vec![
        msg("user", "render both"),
        clone_msg(&asst),
        make_tool("call_a001", "first", &img_red),
        make_tool("call_b002", "second", &img_blue),
    ];
    let reversed = vec![
        msg("user", "render both"),
        clone_msg(&asst),
        make_tool("call_b002", "second", &img_blue),
        make_tool("call_a001", "first", &img_red),
    ];
    let swapped_control = vec![
        msg("user", "render both"),
        asst,
        make_tool("call_a001", "first", &img_blue),
        make_tool("call_b002", "second", &img_red),
    ];

    let mut cfg = greedy_cfg(16, false, Some("img_ord"));
    cfg.tools = Some(tools);

    let res_in_order = model
        .chat_session_start(in_order, Some(cfg.clone()))
        .await
        .expect("in_order multimodal tool turn");
    let res_reversed = model
        .chat_session_start(reversed, Some(cfg.clone()))
        .await
        .expect("reversed multimodal tool turn");
    let res_swapped = model
        .chat_session_start(swapped_control, Some(cfg))
        .await
        .expect("swapped control multimodal tool turn");

    assert_eq!(
        res_reversed.raw_text, res_in_order.raw_text,
        "out-of-order tool results swapped image embeddings!"
    );
    assert_eq!(res_reversed.prompt_tokens, res_in_order.prompt_tokens);
    assert_ne!(
        res_in_order.raw_text, res_swapped.raw_text,
        "control check failed: swapping images did not affect generated output"
    );

    model.dispose().await.expect("dispose multimodal model");
}

// ============================================================================
// Test 12: Wave B — `run_scheduled_decode_greedy` & Zero-Sync Device Verify
// ============================================================================

#[tokio::test]
async fn test_12_wave_b_greedy_decode_and_device_verify_hooks_parity() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t12_wave_b"));
    write_synthetic_checkpoint(
        &ckpt.0,
        1212,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: true,
            with_vision: false,
        },
    );

    let opts = no_disk_opts();
    let mut inner_ref =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner_ref");
    let mut inner_greedy =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner_greedy");
    let mut inner_dev =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner_dev");

    assert!(inner_greedy.supports_greedy_scheduled_decode());
    assert!(inner_dev.supports_device_scheduled_verify());
    assert!(inner_dev.supports_greedy_scheduled_verify());

    let argmax_row = |logits: &MxArray, row: i64, vocab: usize| -> u32 {
        let vals = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let start = (row as usize) * vocab;
        vals[start..start + vocab]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    let p0: Vec<u32> = vec![
        1,
        3,
        100 + b'p' as u32,
        100 + b'q' as u32,
        100 + b'r' as u32,
        4,
    ];
    let p1: Vec<u32> = (0..26)
        .map(|i| 100 + b'a' as u32 + (i % 20) as u32)
        .collect();
    let vocab = SYNTHETIC_VOCAB_SIZE;
    let stream = Stream::default(DeviceType::Gpu);

    // Helper: prefill a sequence on a `NemoChonkInner` via `HybridSchedulerBackend` hooks.
    let prefill_seq =
        |inner: &mut NemoChonkInner, seq_id: u32, prompt: &[u32], spec: bool| -> u32 {
            inner.activate_paged_seq(seq_id).unwrap();
            let prefix = match inner
                .prepare_scheduled_prefix(seq_id, prompt, &[], false, 0, 32)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                _ => panic!("unexpected pending restore"),
            };
            if spec {
                assert!(inner.begin_scheduled_speculation(seq_id, 0).unwrap());
            }
            let logits = inner
                .run_scheduled_prefill_slice(seq_id, prompt, &prefix, 0, prompt.len(), stream, true)
                .unwrap()
                .expect("prefill logits");
            argmax_row(&logits, 0, vocab)
        };

    // ------------------------------------------------------------------------
    // Part 1: `run_scheduled_decode_greedy` == `argmax(run_paged_decode_step_batched)`
    //         bit-for-bit on BOTH B=1 and B=2 across multiple steps!
    // ------------------------------------------------------------------------
    let mut tok0_ref = prefill_seq(&mut inner_ref, 1, &p0, false);
    let mut tok1_ref = prefill_seq(&mut inner_ref, 2, &p1, false);
    let mut tok0_gr = prefill_seq(&mut inner_greedy, 1, &p0, false);
    let mut tok1_gr = prefill_seq(&mut inner_greedy, 2, &p1, false);
    assert_eq!(tok0_gr, tok0_ref);
    assert_eq!(tok1_gr, tok1_ref);

    // B=1 greedy vs logits argmax (2 steps on seq 1)
    let mut ar_seq0_tokens = vec![tok0_ref];
    for step in 0..2 {
        let ref_logits = inner_ref
            .run_paged_decode_step_batched(&[(1, tok0_ref)])
            .unwrap();
        let ref_next = argmax_row(&ref_logits, 0, vocab);
        let gr_ids = inner_greedy
            .run_scheduled_decode_greedy(&[(1, tok0_gr)])
            .unwrap();
        assert_eq!(gr_ids.dtype().unwrap(), DType::Int32);
        assert_eq!(gr_ids.shape().unwrap().as_ref(), &[1]);
        let gr_next = gr_ids.to_int32().unwrap().as_ref()[0] as u32;
        assert_eq!(
            gr_next, ref_next,
            "run_scheduled_decode_greedy B=1 mismatch at step {step}"
        );
        tok0_ref = ref_next;
        tok0_gr = gr_next;
        ar_seq0_tokens.push(tok0_ref);
    }

    // B=2 greedy vs logits argmax (4 steps on seqs 1 & 2)
    for step in 0..4 {
        let ref_logits = inner_ref
            .run_paged_decode_step_batched(&[(1, tok0_ref), (2, tok1_ref)])
            .unwrap();
        let ref_n0 = argmax_row(&ref_logits, 0, vocab);
        let ref_n1 = argmax_row(&ref_logits, 1, vocab);
        let gr_ids = inner_greedy
            .run_scheduled_decode_greedy(&[(1, tok0_gr), (2, tok1_gr)])
            .unwrap();
        assert_eq!(gr_ids.dtype().unwrap(), DType::Int32);
        assert_eq!(gr_ids.shape().unwrap().as_ref(), &[2]);
        let gr_vec = gr_ids.to_int32().unwrap();
        let gr_n0 = gr_vec.as_ref()[0] as u32;
        let gr_n1 = gr_vec.as_ref()[1] as u32;
        assert_eq!(
            (gr_n0, gr_n1),
            (ref_n0, ref_n1),
            "run_scheduled_decode_greedy B=2 mismatch at step {step}"
        );
        tok0_ref = ref_n0;
        tok1_ref = ref_n1;
        tok0_gr = gr_n0;
        tok1_gr = gr_n1;
        ar_seq0_tokens.push(tok0_ref);
    }

    // Extend AR ground truth on seq 1 to 16 generated tokens total.
    while ar_seq0_tokens.len() < 16 {
        let ref_logits = inner_ref
            .run_paged_decode_step_batched(&[(1, tok0_ref)])
            .unwrap();
        tok0_ref = argmax_row(&ref_logits, 0, vocab);
        ar_seq0_tokens.push(tok0_ref);
    }

    // ------------------------------------------------------------------------
    // Part 2: Zero-sync `device_draft_ids` + `run_scheduled_verify_device`
    //         + `patch_scheduled_verify_tokens` + `commit_scheduled_verify`
    //         matches AR ground truth BIT-FOR-BIT across 16 generated tokens!
    // ------------------------------------------------------------------------
    let mut cur_tok = prefill_seq(&mut inner_dev, 1, &p0, true);
    assert_eq!(cur_tok, ar_seq0_tokens[0]);
    let mut dev_tokens = vec![cur_tok];
    let mut pos = p0.len() as u32;
    let params = extract_chat_params(&greedy_cfg(24, true, None));
    let mut rng = rand::rng();
    let mut saw_device_draft = false;
    let mut total_accepted_drafts = 0usize;

    while dev_tokens.len() < 16 {
        let remaining = 16 - dev_tokens.len();
        let max_drafts = remaining.saturating_sub(1).min(3);
        let mut reqs = [ScheduledProposalRequest {
            seq_id: 1,
            anchor: cur_tok,
            max_drafts,
            params: &params,
            rng: &mut rng,
            confidence: false,
        }];
        let mut props = inner_dev.propose_scheduled_batch(&mut reqs);
        let prop = props.remove(0).expect("propose_scheduled_batch");
        if max_drafts > 0 {
            assert!(
                prop.draft_ids.is_empty(),
                "expected zero-sync greedy proposal to leave host draft_ids empty"
            );
            assert!(
                prop.device_draft_ids.is_some(),
                "expected zero-sync greedy proposal to populate device_draft_ids"
            );
            saw_device_draft = true;
        }
        let width = 1 + max_drafts;
        let mut placeholder_row_tokens = vec![0u32; width];
        placeholder_row_tokens[0] = cur_tok;
        let row = ScheduledVerifyRow {
            seq_id: 1,
            first_position: pos,
            tokens: placeholder_row_tokens,
            speculative: true,
        };
        assert!(inner_dev.reserve_scheduled_speculation(1, width).unwrap());
        let dev_ids_ref = prop.device_draft_ids.as_ref();
        let verify_ids = inner_dev
            .run_scheduled_verify_device(&[row], &[dev_ids_ref], true)
            .expect("run_scheduled_verify_device");
        assert_eq!(verify_ids.dtype().unwrap(), DType::Int32);
        assert_eq!(verify_ids.shape().unwrap().as_ref(), &[width as i64]);

        // Single GPU eval for BOTH verify_ids and device_draft_ids!
        if let Some(dev_ids) = dev_ids_ref {
            MxArray::eval_arrays(&[&verify_ids, dev_ids]).unwrap();
        } else {
            verify_ids.eval();
        }
        let target_ids: Vec<u32> = verify_ids
            .to_int32()
            .unwrap()
            .as_ref()
            .iter()
            .map(|&v| v as u32)
            .collect();
        let host_drafts: Vec<u32> = match dev_ids_ref {
            Some(dev_ids) => dev_ids
                .to_int32()
                .unwrap()
                .as_ref()
                .iter()
                .map(|&v| v as u32)
                .collect(),
            None => Vec::new(),
        };

        // Patch real `[anchor, d0, d1, ...]` tokens into paged adapter & pending_verify!
        let mut real_row_tokens = Vec::with_capacity(width);
        real_row_tokens.push(cur_tok);
        real_row_tokens.extend_from_slice(&host_drafts);
        if dev_ids_ref.is_some() {
            inner_dev
                .patch_scheduled_verify_tokens(1, &real_row_tokens)
                .expect("patch_scheduled_verify_tokens");
        }

        // Standard greedy speculative accept/reject loop.
        let mut accepted = 0usize;
        while accepted < host_drafts.len() && target_ids[accepted] == host_drafts[accepted] {
            dev_tokens.push(host_drafts[accepted]);
            accepted += 1;
            total_accepted_drafts += 1;
        }
        let bonus = target_ids[accepted];
        dev_tokens.push(bonus);
        cur_tok = bonus;

        let keep = accepted + 1;
        let commit_res = inner_dev
            .commit_scheduled_verify(&[ScheduledVerifyCommit { seq_id: 1, keep }])
            .expect("commit_scheduled_verify");
        commit_res.into_iter().next().unwrap().expect("lane commit");
        pos += keep as u32;
    }

    assert!(saw_device_draft, "never exercised device_draft_ids path");
    assert!(
        total_accepted_drafts > 0,
        "expected >0 accepted drafts on mtp_aligned checkpoint"
    );
    assert_eq!(
        &dev_tokens[..16],
        &ar_seq0_tokens[..16],
        "zero-sync device_draft_ids scheduled MTP verify diverged from AR greedy!"
    );
}

// ============================================================================
// Test 13 (2B-1): Multimodal Image Turn Followed by Text-Only Follow-Up
//                 (Sync + Streaming + Multi-Owner Isolation + Serial Mode)
// ============================================================================

#[tokio::test]
async fn test_13_multimodal_turn_preserves_session_for_text_followups() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t13_mm_followup"));
    write_synthetic_checkpoint(
        &ckpt.0,
        1111,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: true,
        },
    );

    let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
        .await
        .expect("load multimodal model");
    assert!(model.has_vision());
    assert!(model.has_block_paged_cache());

    let img_red = encode_colored_png(28, 28, 250, 0, 0);
    let img_blue = encode_colored_png(28, 28, 0, 250, 250);

    let make_img_user = |text: &str, png: &[u8]| {
        let mut m = msg("user", text);
        m.images = Some(vec![
            Uint8Array::new(png.to_vec()),
            Uint8Array::new(png.to_vec()),
        ]);
        m
    };

    // 1. Sync image turn on Owner A.
    let mut conv_red = vec![make_img_user("hi", &img_red)];
    let turn1_red = model
        .chat_session_start(
            clone_msgs(&conv_red),
            Some(greedy_cfg(16, false, Some("mm_a"))),
        )
        .await
        .expect("turn 1 sync multimodal start");
    assert!(turn1_red.num_tokens > 0);

    // Interleave unrelated turns on other owners (both text and another image owner,
    // plus releasing that other owner) to prove `execute_chat_barrier` isolates and
    // restores Owner A's session state cleanly.
    let _ = model
        .chat_session_start(
            vec![msg("user", "unrelated text turn")],
            Some(greedy_cfg(4, false, Some("text_b"))),
        )
        .await
        .expect("interleaved text turn");
    let _ = model
        .chat_session_start(
            vec![make_img_user("ephemeral", &img_blue)],
            Some(greedy_cfg(4, false, Some("ephemeral_c"))),
        )
        .await
        .expect("interleaved image turn on distinct owner");
    model
        .release_cache_owner("ephemeral_c".to_string())
        .await
        .expect("release unrelated image owner");

    // 2. Sync text-only follow-up on Owner A (full transcript with Turn 1's images).
    conv_red.push(msg("assistant", "ok"));
    conv_red.push(msg("user", "?"));
    let turn2_red = model
        .chat_session_continue(
            clone_msgs(&conv_red),
            Some(greedy_cfg(16, false, Some("mm_a"))),
        )
        .await
        .expect("turn 2 sync follow-up after image turn must succeed");
    assert!(turn2_red.num_tokens > 0);

    // Must match a fresh multimodal `chat_session_start` on the exact same 2-turn transcript
    // and differ from a text-only control without Turn 1's images.
    let fresh_turn2_red = model
        .chat_session_start(
            clone_msgs(&conv_red),
            Some(greedy_cfg(16, false, Some("mm_fresh"))),
        )
        .await
        .expect("fresh 2-turn multimodal start");
    assert_eq!(
        turn2_red.raw_text, fresh_turn2_red.raw_text,
        "continue after image turn must match full-transcript multimodal replay"
    );
    assert_eq!(turn2_red.prompt_tokens, fresh_turn2_red.prompt_tokens);

    let text_only_conv = vec![msg("user", "hi"), msg("assistant", "ok"), msg("user", "?")];
    let text_only_turn2 = model
        .chat_session_start(
            text_only_conv,
            Some(greedy_cfg(16, false, Some("txt_ctrl"))),
        )
        .await
        .expect("text-only control");
    assert!(
        turn2_red.prompt_tokens > text_only_turn2.prompt_tokens,
        "follow-up must include Turn 1's [IMG] tokens"
    );
    assert_ne!(
        turn2_red.raw_text, text_only_turn2.raw_text,
        "follow-up turn must preserve the earlier turn's image context"
    );

    // 3. Control with distinct image on Owner A2: follow-up succeeds cleanly too.
    let mut conv_blue = vec![make_img_user("hi", &img_blue)];
    let _turn1_blue = model
        .chat_session_start(
            clone_msgs(&conv_blue),
            Some(greedy_cfg(16, false, Some("mm_blue"))),
        )
        .await
        .expect("blue turn 1");
    conv_blue.push(msg("assistant", "ok"));
    conv_blue.push(msg("user", "?"));
    let turn2_blue = model
        .chat_session_continue(
            clone_msgs(&conv_blue),
            Some(greedy_cfg(16, false, Some("mm_blue"))),
        )
        .await
        .expect("blue turn 2 follow-up");
    assert!(turn2_blue.num_tokens > 0);

    // 4. Streaming image turn + streaming text-only follow-up on Owner S.
    let mut conv_stream = vec![make_img_user("hi", &img_red)];
    let s1_chunks = model
        .chat_stream_session_start_rust(
            clone_msgs(&conv_stream),
            Some(greedy_cfg(16, false, Some("mm_stream"))),
        )
        .await
        .expect("streaming turn 1 image start");
    let s1_done = s1_chunks
        .iter()
        .find(|c| c.done)
        .expect("streaming turn 1 done chunk");
    assert_eq!(
        s1_done.raw_text.as_deref(),
        Some(turn1_red.raw_text.as_str())
    );

    conv_stream.push(msg("assistant", "ok"));
    conv_stream.push(msg("user", "?"));
    let s2_chunks = model
        .chat_stream_session_continue_rust(
            clone_msgs(&conv_stream),
            Some(greedy_cfg(16, false, Some("mm_stream"))),
        )
        .await
        .expect("streaming turn 2 follow-up after image turn must succeed");
    let s2_done = s2_chunks
        .iter()
        .find(|c| c.done)
        .expect("streaming turn 2 done chunk");
    assert_eq!(
        s2_done.raw_text.as_deref(),
        Some(turn2_red.raw_text.as_str()),
        "streaming follow-up after image turn must match sync follow-up"
    );

    // 5. Uninitialized owner calling continue must still be rejected.
    let err = model
        .chat_session_continue(
            clone_msgs(&conv_red),
            Some(greedy_cfg(16, false, Some("never_started_owner"))),
        )
        .await
        .expect_err("uninitialized owner must fail chat_session_continue");
    assert!(
        err.reason.contains("requires an initialized session"),
        "unexpected error for uninitialized owner: {}",
        err.reason
    );

    model
        .dispose()
        .await
        .expect("dispose paged multimodal model");

    // 6. Flat/serial engine mode (`MLX_SERVE_FORCE_SERIAL=1`) also preserves session.
    let _serial_on = ForceSerialGuard::set(Some("1"));
    let serial_model =
        NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
            .await
            .expect("load serial multimodal model");
    let st1 = serial_model
        .chat_session_start(
            vec![make_img_user("hi", &img_red)],
            Some(greedy_cfg(16, false, Some("serial_mm"))),
        )
        .await
        .expect("serial turn 1 image start");
    assert_eq!(st1.raw_text, turn1_red.raw_text);
    let st2 = serial_model
        .chat_session_continue(
            clone_msgs(&conv_red),
            Some(greedy_cfg(16, false, Some("serial_mm"))),
        )
        .await
        .expect("serial turn 2 sync follow-up");
    assert_eq!(st2.raw_text, turn2_red.raw_text);
    let ss2 = serial_model
        .chat_stream_session_continue_rust(
            clone_msgs(&conv_red),
            Some(greedy_cfg(16, false, Some("serial_mm"))),
        )
        .await
        .expect("serial turn 2 stream follow-up");
    assert_eq!(
        ss2.iter()
            .find(|c| c.done)
            .and_then(|c| c.raw_text.as_deref()),
        Some(turn2_red.raw_text.as_str())
    );
    serial_model
        .dispose()
        .await
        .expect("dispose serial multimodal model");
}

// ============================================================================
// Test 14 (2B-2): Failed Batched Decode / Verify Allocation Rolls Back Earlier Lanes
// ============================================================================

#[tokio::test]
async fn test_14_failed_batched_decode_allocation_leaves_surviving_lane_unadvanced() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t14_alloc_rollback"));
    write_synthetic_checkpoint(
        &ckpt.0,
        1414,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = no_disk_opts();
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let mut inner_ref =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner_ref");

    let argmax_row = |logits: &MxArray, row: i64, vocab: usize| -> u32 {
        let vals = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let start = (row as usize) * vocab;
        vals[start..start + vocab]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    // Exact 32-token prompts (1 full block each) so the very next decode token on
    // EACH lane requires allocating 1 fresh block.
    let p0: Vec<u32> = (0..32)
        .map(|i| 100 + b'a' as u32 + (i % 16) as u32)
        .collect();
    let p1: Vec<u32> = (0..32)
        .map(|i| 100 + b'k' as u32 + (i % 14) as u32)
        .collect();
    let stream = Stream::default(DeviceType::Gpu);
    let vocab = SYNTHETIC_VOCAB_SIZE;

    let prefill = |eng: &mut NemoChonkInner, seq_id: u32, prompt: &[u32]| -> u32 {
        eng.activate_paged_seq(seq_id).unwrap();
        let prefix = match eng
            .prepare_scheduled_prefix(seq_id, prompt, &[], false, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("unexpected pending restore"),
        };
        let logits = eng
            .run_scheduled_prefill_slice(seq_id, prompt, &prefix, 0, prompt.len(), stream, true)
            .unwrap()
            .expect("prefill logits");
        argmax_row(&logits, 0, vocab)
    };

    let mut tok0 = prefill(&mut inner, 1, &p0);
    let tok1 = prefill(&mut inner, 2, &p1);
    let mut tok0_ref = prefill(&mut inner_ref, 1, &p0);
    assert_eq!(tok0, tok0_ref);

    // Pin the pool ceiling so `try_grow_pool` cannot grow, then exhaust all but
    // 1 free block with filler sequences. Now a 2-lane wave needing 2 blocks
    // MUST refuse lane 1 while leaving lane 0 untouched (and a 1-lane retry of
    // lane 0 fits in the 1 remaining block!).
    {
        let adapter = inner.paged_adapter_mut().expect("paged adapter");
        adapter.set_memory_ceiling(1);
        adapter.set_growth_hold(true);
        let telem = adapter.block_telemetry().expect("block telemetry");
        assert!(
            telem.free_blocks >= 1,
            "expected at least 1 free block before filling"
        );
        let filler_blocks = telem.free_blocks.saturating_sub(1);
        let dummy_block = vec![1u32; 32];
        for i in 0..filler_blocks {
            let filler_seq = 1000 + i;
            adapter.begin_request(filler_seq).expect("begin filler seq");
            adapter
                .record_tokens_for(filler_seq, &dummy_block)
                .expect("occupy filler block");
        }
        let after = adapter.block_telemetry().expect("telemetry after fill");
        assert_eq!(
            after.free_blocks, 1,
            "expected exactly 1 free block remaining before 2-lane wave"
        );
        assert_eq!(adapter.current_token_count_for(1), Some(32));
        assert_eq!(adapter.current_token_count_for(2), Some(32));
    }

    // 1. 2-lane `run_paged_decode_step_batched` must fail AND roll back lane 0.
    let batch_err = inner
        .run_paged_decode_step_batched(&[(1, tok0), (2, tok1)])
        .err()
        .expect("2-lane batched decode must refuse allocation when only 1 block is free");
    assert!(
        !batch_err.reason.is_empty(),
        "expected descriptive allocation refusal error"
    );
    {
        let adapter = inner.paged_adapter().expect("paged adapter");
        assert_eq!(
            adapter.current_token_count_for(1),
            Some(32),
            "lane 0 KV cursor must be rolled back to 32 after lane 1 allocation refusal"
        );
        assert_eq!(
            adapter.current_token_count_for(2),
            Some(32),
            "lane 1 KV cursor must remain at 32 after allocation refusal"
        );
    }

    // 2. 2-lane `run_scheduled_verify_device` must ALSO fail cleanly without advancing lane 0.
    let verify_rows = vec![
        ScheduledVerifyRow {
            seq_id: 1,
            first_position: 32,
            tokens: vec![tok0],
            speculative: false,
        },
        ScheduledVerifyRow {
            seq_id: 2,
            first_position: 32,
            tokens: vec![tok1],
            speculative: false,
        },
    ];
    let _verify_err = inner
        .run_scheduled_verify_device(&verify_rows, &[None, None], true)
        .err()
        .expect("2-lane verify wave must refuse allocation when only 1 block is free");
    {
        let adapter = inner.paged_adapter().expect("paged adapter");
        assert_eq!(adapter.current_token_count_for(1), Some(32));
        assert_eq!(adapter.current_token_count_for(2), Some(32));
    }

    // 3. Retry surviving lane 0 solo: fits in the 1 remaining block and matches
    //    serial decode BIT-FOR-BIT across 4 consecutive steps!
    for step in 0..4 {
        let logits = inner
            .run_paged_decode_step_batched(&[(1, tok0)])
            .expect("surviving lane 0 solo retry must succeed");
        let ref_logits = inner_ref
            .run_paged_decode_step_batched(&[(1, tok0_ref)])
            .expect("serial reference step");
        let got = argmax_row(&logits, 0, vocab);
        let expected = argmax_row(&ref_logits, 0, vocab);
        assert_eq!(
            got, expected,
            "surviving lane 0 diverged from serial decode at step {step}"
        );
        assert_eq!(
            inner.paged_adapter().unwrap().current_token_count_for(1),
            Some(33 + step as u32)
        );
        tok0 = got;
        tok0_ref = expected;
    }
}

// ============================================================================
// Test 15 (2B-4): Contended SSD Prefix Admission Skips Blocking Disk Reads
// ============================================================================

#[tokio::test]
async fn test_15_contended_prefix_admission_skips_blocking_ssd_restore() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t15_contended_ssd_ckpt"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t15_contended_ssd_tier"));
    write_synthetic_checkpoint(
        &ckpt.0,
        1515,
        CheckpointMode::Random {
            topk: 32,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let disk_opts = || NemoChonkLoadOptions {
        cache_disk: Some((64u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };

    // Build a >64-token prompt so the 64-token (2-block) prefix persists to SSD.
    let long_prompt_text = "alpha beta gamma delta epsilon zeta eta theta ".repeat(6);
    let msgs_long = vec![msg("user", &long_prompt_text)];

    // 1. Instance 1: populate & flush the 64-token prefix to persistent SSD.
    let model1 = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(disk_opts()))
        .await
        .expect("load instance 1 with SSD");
    let prompt_tokens: Vec<u32> = model1
        .apply_chat_template(clone_msgs(&msgs_long), Some(true), None, None, None)
        .await
        .expect("render prompt tokens")
        .to_vec();
    assert!(
        prompt_tokens.len() > 64,
        "test prompt must exceed MIN_DISK_PERSIST_ROWS (64), got {}",
        prompt_tokens.len()
    );
    let ref_long = model1
        .chat_session_start(
            clone_msgs(&msgs_long),
            Some(greedy_cfg(10, false, Some("seed"))),
        )
        .await
        .expect("instance 1 seed turn");
    assert!(
        model1
            .close_cache(now_ms() + 10_000.0)
            .await
            .expect("close_cache")
    );
    model1.dispose().await.expect("dispose instance 1");

    // 2. Fresh `NemoChonkInner` loaded against the same SSD dir has the persisted
    //    entry adopted as disk-only (`ram == None`, hot KV blocks empty).
    let opts2 = disk_opts();
    let mut inner2 = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts2)).expect("load inner 2");
    let tier2 = inner2.meta_snapshot().state_tier;
    let hits_before = tier2.cold_cache_stats().hits;

    // 2a. Contended admission MUST skip blocking SSD reads (returns 0 cached, 0 SSD hits).
    inner2.activate_paged_seq(1).unwrap();
    let contended_cold = match inner2
        .prepare_contended_prefix(1, &prompt_tokens, &[], true, 0, 32)
        .expect("contended prepare on disk-only prefix")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready from contended prepare"),
    };
    assert_eq!(
        contended_cold.effective_cached_prefix_len, 0,
        "contended admission must skip disk-only SSD prefix restore"
    );
    assert_eq!(
        tier2.cold_cache_stats().hits,
        hits_before,
        "contended admission must perform zero SSD cold reads"
    );

    // 2b. Uncontended admission DOES restore the persisted prefix from SSD.
    inner2.activate_paged_seq(2).unwrap();
    let uncontended = match inner2
        .prepare_scheduled_prefix(2, &prompt_tokens, &[], true, 0, 32)
        .expect("uncontended prepare on disk-only prefix")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready from uncontended prepare"),
    };
    assert!(
        uncontended.effective_cached_prefix_len >= 64,
        "uncontended admission must restore >= 64 tokens from SSD, got {}",
        uncontended.effective_cached_prefix_len
    );
    let hits_after_uncontended = tier2.cold_cache_stats().hits;
    assert!(
        hits_after_uncontended > hits_before,
        "uncontended admission must record SSD cold hits"
    );

    // 2c. Once the prefix state AND its KV chain are hot in RAM, contended admission
    //     STILL gets a RAM prefix hit with zero additional SSD reads!
    inner2.activate_paged_seq(3).unwrap();
    let contended_hot = match inner2
        .prepare_contended_prefix(3, &prompt_tokens, &[], true, 0, 32)
        .expect("contended prepare on hot RAM prefix")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready from hot contended prepare"),
    };
    assert_eq!(
        contended_hot.effective_cached_prefix_len, uncontended.effective_cached_prefix_len,
        "contended admission should reuse 100%-hot RAM prefix without SSD reads"
    );
    assert_eq!(
        tier2.cold_cache_stats().hits,
        hits_after_uncontended,
        "hot RAM contended hit must perform zero additional SSD reads"
    );
    drop(inner2);

    // 3. End-to-end concurrent `NemoChonkModel` check on fresh SSD-backed instance:
    //    an active decode lane + a newly arriving SSD-persisted prompt both complete
    //    with byte-exact output parity!
    let model_cold =
        NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
            .await
            .expect("load cold baseline");
    let msgs_peer = vec![msg("user", "short active peer decode prompt")];
    let ref_peer = model_cold
        .chat_session_start(
            clone_msgs(&msgs_peer),
            Some(greedy_cfg(12, false, Some("rp"))),
        )
        .await
        .expect("peer baseline");
    model_cold.dispose().await.expect("dispose cold baseline");

    let model3 = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(disk_opts()))
        .await
        .expect("load concurrent SSD instance 3");
    let (r_peer, r_long) = tokio::join!(
        model3.chat_session_start(
            clone_msgs(&msgs_peer),
            Some(greedy_cfg(12, false, Some("c_p")))
        ),
        model3.chat_session_start(
            clone_msgs(&msgs_long),
            Some(greedy_cfg(10, false, Some("c_l")))
        ),
    );
    let r_peer = r_peer.expect("concurrent active peer turn");
    let r_long = r_long.expect("concurrent SSD-backed turn");
    assert_eq!(r_peer.raw_text, ref_peer.raw_text);
    assert_eq!(r_long.raw_text, ref_long.raw_text);
    let _ = model3.close_cache(now_ms() + 10_000.0).await;
    model3
        .dispose()
        .await
        .expect("dispose concurrent SSD instance 3");
}

// ============================================================================
// Test 16 (2B-5): Flat MTP Suppresses `[THINK]` on Zero Thinking Budget
// ============================================================================

#[tokio::test]
async fn test_16_flat_mtp_suppresses_think_open_token_with_zero_budget() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t16_flat_mtp_think_suppress"));
    // `ScriptedChat` deterministically transitions `[/INST] -> [THINK] -> h -> i -> [/THINK] ...`
    // when `[THINK]` is allowed, making it an exact detector for first-token open suppression.
    write_synthetic_checkpoint(&ckpt.0, 1616, CheckpointMode::ScriptedChat);

    // Run in flat/serial mode so `enable_mtp = true` executes `run_flat_mtp_turn`
    // -> `NemoChonkInner::prefill_flat_mtp` + `run_mtp_turn`!
    let _serial = ForceSerialGuard::set(Some("1"));
    let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
        .await
        .expect("load serial ScriptedChat model");
    assert!(!model.has_block_paged_cache());
    assert!(model.has_mtp_weights());

    let prompt = vec![msg("user", "call fn please")];

    // 1. Baseline: thinking enabled -> BOTH AR and flat MTP emit `[THINK]hi[/THINK]...`.
    let cfg_on_ar = greedy_cfg(16, false, Some("t16_on_ar"));
    let on_ar = model
        .chat_session_start(clone_msgs(&prompt), Some(cfg_on_ar))
        .await
        .expect("baseline AR thinking on");
    assert_eq!(on_ar.thinking.as_deref(), Some("hi"));

    let cfg_on_mtp = greedy_cfg(16, true, Some("t16_on_mtp"));
    let on_mtp = model
        .chat_session_start(clone_msgs(&prompt), Some(cfg_on_mtp))
        .await
        .expect("baseline flat MTP thinking on");
    assert_eq!(on_mtp.thinking.as_deref(), Some("hi"));
    assert_eq!(on_mtp.raw_text, on_ar.raw_text);

    // 2. `reasoning_effort = "none"` -> BOTH AR and flat MTP MUST suppress `[THINK]` on token 0!
    let mut cfg_off_ar = greedy_cfg(16, false, Some("t16_off_ar"));
    cfg_off_ar.reasoning_effort = Some("none".to_string());
    let off_ar = model
        .chat_session_start(clone_msgs(&prompt), Some(cfg_off_ar))
        .await
        .expect("AR reasoning_effort=none");
    assert!(
        !off_ar.raw_text.contains("[THINK]"),
        "AR must suppress [THINK] when reasoning_effort=none, got: {}",
        off_ar.raw_text
    );
    assert!(off_ar.thinking.is_none());
    assert_eq!(off_ar.reasoning_tokens, 0);

    let mut cfg_off_mtp = greedy_cfg(16, true, Some("t16_off_mtp"));
    cfg_off_mtp.reasoning_effort = Some("none".to_string());
    let off_mtp = model
        .chat_session_start(clone_msgs(&prompt), Some(cfg_off_mtp))
        .await
        .expect("flat MTP reasoning_effort=none");
    assert!(
        !off_mtp.raw_text.contains("[THINK]"),
        "flat MTP must suppress [THINK] when reasoning_effort=none, got: {}",
        off_mtp.raw_text
    );
    assert!(off_mtp.thinking.is_none());
    assert_eq!(off_mtp.reasoning_tokens, 0);
    assert_eq!(
        off_mtp.raw_text, off_ar.raw_text,
        "flat MTP with reasoning_effort=none must match AR"
    );

    // 3. `thinking_token_budget = Some(0)` -> BOTH AR and flat MTP MUST suppress `[THINK]`!
    let mut cfg_zero_ar = greedy_cfg(16, false, Some("t16_zero_ar"));
    cfg_zero_ar.thinking_token_budget = Some(0);
    let zero_ar = model
        .chat_session_start(clone_msgs(&prompt), Some(cfg_zero_ar))
        .await
        .expect("AR thinking_token_budget=0");
    assert!(
        !zero_ar.raw_text.contains("[THINK]"),
        "AR must suppress [THINK] when thinking_token_budget=0, got: {}",
        zero_ar.raw_text
    );
    assert_eq!(zero_ar.reasoning_tokens, 0);

    let mut cfg_zero_mtp = greedy_cfg(16, true, Some("t16_zero_mtp"));
    cfg_zero_mtp.thinking_token_budget = Some(0);
    let zero_mtp = model
        .chat_session_start(clone_msgs(&prompt), Some(cfg_zero_mtp))
        .await
        .expect("flat MTP thinking_token_budget=0");
    assert!(
        !zero_mtp.raw_text.contains("[THINK]"),
        "flat MTP must suppress [THINK] when thinking_token_budget=0, got: {}",
        zero_mtp.raw_text
    );
    assert!(zero_mtp.thinking.is_none());
    assert_eq!(zero_mtp.reasoning_tokens, 0);
    assert_eq!(
        zero_mtp.raw_text, zero_ar.raw_text,
        "flat MTP with thinking_token_budget=0 must match AR"
    );

    model
        .dispose()
        .await
        .expect("dispose serial ScriptedChat model");
}

// ============================================================================
// Test 17 (3B-Rust-2): Cancelling Image Follow-up Preserves Prior Session
// ============================================================================

#[tokio::test]
async fn test_17_cancelled_image_followup_preserves_prior_session() {
    use mlx_core::engine::backend::{ChatBackend, WholeTurnArgs};
    use mlx_core::engine::cmd::{ChatCmd, handle_chat_cmd};
    use mlx_core::engine::hybrid_scheduler::SchedulerOwnerContext;
    use mlx_core::engine::plan::{DecoderPlan, MediaCapabilities, MediaInputs, TurnPlan};
    use mlx_core::engine::session::CHAT_SESSION_CANCELLED;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t17_cancel_image_followup"));
    write_synthetic_checkpoint(
        &ckpt.0,
        1717,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: true,
            with_vision: true,
        },
    );

    let img_red = encode_colored_png(28, 28, 200, 40, 20);
    let corrupt_img = vec![0xFFu8, 0x00, 0x13, 0x37];

    let make_img_user = |text: &str, png: &[u8]| -> ChatMessage {
        let mut m = msg("user", text);
        m.images = Some(vec![Uint8Array::new(png.to_vec())]);
        m
    };

    // Build clean reference baseline: Turn 1 text -> Turn 3 text continuation.
    let _serial_off = ForceSerialGuard::set(None);
    let ref_model =
        NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
            .await
            .expect("load reference model");
    let turn1_msgs = vec![msg("user", "hello world from turn one")];
    let ref_t1 = ref_model
        .chat_session_start(
            clone_msgs(&turn1_msgs),
            Some(greedy_cfg(8, false, Some("ref_owner"))),
        )
        .await
        .expect("reference turn 1");

    let mut turn3_msgs = clone_msgs(&turn1_msgs);
    turn3_msgs.push(msg("assistant", &ref_t1.text));
    turn3_msgs.push(msg("user", "continue with plain text"));
    let ref_t3 = ref_model
        .chat_session_continue(
            clone_msgs(&turn3_msgs),
            Some(greedy_cfg(8, false, Some("ref_owner"))),
        )
        .await
        .expect("reference turn 3 text continuation");
    assert!(
        ref_t3.cached_tokens > 0,
        "reference turn 3 should hit turn 1 warm prefix cache"
    );

    // Pre-render an image follow-up prompt so direct `run_multimodal_turn_owned`
    // gets valid `[IMG]` tokens matching the 28x28 PNG.
    let mut img_followup_msgs = clone_msgs(&turn1_msgs);
    img_followup_msgs.push(msg("assistant", &ref_t1.text));
    img_followup_msgs.push(make_img_user("describe this image", &img_red));
    let img_followup_tokens: Vec<u32> = ref_model
        .apply_chat_template(clone_msgs(&img_followup_msgs), Some(true), None, None, None)
        .await
        .expect("render image follow-up tokens")
        .to_vec();
    ref_model.dispose().await.expect("dispose reference model");

    // ------------------------------------------------------------------------
    // Part A: Paged owner mode (`NemoChonkInner` + `execute_chat_barrier` +
    // direct `run_multimodal_turn_owned` cancellation)
    // ------------------------------------------------------------------------
    {
        let opts = no_disk_opts();
        let mut inner =
            NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load paged inner");
        assert!(inner.paged_adapter().is_some());

        let mut owner_sequences = HashMap::new();
        let mut owner_states = HashMap::new();
        let mut next_seq_id = 1u32;
        let owner_id = "paged_cancel_owner";

        // 1. Turn 1 text start through `execute_chat_barrier`.
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        inner.execute_chat_barrier(
            ChatCmd::SessionStart {
                messages: clone_msgs(&turn1_msgs),
                config: greedy_cfg(8, false, Some(owner_id)),
                cancelled: Arc::new(AtomicBool::new(false)),
                reply: reply_tx,
            },
            SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        );
        let t1 = reply_rx
            .await
            .expect("turn 1 channel")
            .expect("paged turn 1 start");
        assert_eq!(t1.raw_text, ref_t1.raw_text);

        let seq_id = *owner_sequences
            .get(owner_id)
            .expect("paged owner seq must be registered");
        let saved_history_t1 = owner_states
            .get(owner_id)
            .expect("paged owner state must be saved")
            .clone();
        assert!(!saved_history_t1.is_empty());
        let kv_len_t1 = inner
            .paged_adapter()
            .expect("paged adapter")
            .current_token_count_for(seq_id)
            .expect("warm KV length after turn 1");
        assert_eq!(kv_len_t1 as usize, saved_history_t1.len());

        // 2. Direct `ChatBackend::run_multimodal_turn_owned` with `cancelled = true`:
        //    reproduces the exact pre-prefill cancel path that previously cleared
        //    `cached_token_history` and dropped `active_seq` before checking `cancelled`.
        {
            let tok = ChatBackend::tokenizer(&inner).expect("tokenizer");
            let chat_cfg = greedy_cfg(8, false, Some(owner_id));
            let params = extract_chat_params(&chat_cfg);
            let thinking = inner.thinking_setup(&chat_cfg);
            let cancel_flag = AtomicBool::new(true);
            let plan = TurnPlan {
                is_delta: false,
                input_media: MediaCapabilities::IMAGES,
                context_media: MediaCapabilities::IMAGES,
                use_paged_attention: false,
                decoder: DecoderPlan::Autoregressive,
            };
            let wt_args = WholeTurnArgs {
                tokens: &img_followup_tokens,
                tokenizer: &tok,
                eos_id: inner.eos_id(),
                config: &chat_cfg,
                params: &params,
                thinking,
                plan,
                sink: None,
                cancelled: Some(&cancel_flag),
                media: MediaInputs {
                    images: &[],
                    audio: &[],
                },
            };
            let err =
                ChatBackend::run_multimodal_turn_owned(&mut inner, wt_args, vec![img_red.clone()])
                    .err()
                    .expect("cancelled multimodal follow-up must return Err");
            assert_eq!(err.reason, "prefill cancelled");
        }
        assert_eq!(
            inner.cached_token_history(),
            saved_history_t1.as_slice(),
            "cancelled run_multimodal_turn_owned must preserve cached_token_history"
        );
        assert_eq!(
            inner
                .paged_adapter()
                .expect("paged adapter")
                .current_token_count_for(seq_id),
            Some(kv_len_t1),
            "cancelled run_multimodal_turn_owned must preserve warm paged KV"
        );

        // 3. Cancelled image `ChatCmd::SessionContinue` through `execute_chat_barrier`.
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        inner.execute_chat_barrier(
            ChatCmd::SessionContinue {
                messages: clone_msgs(&img_followup_msgs),
                config: greedy_cfg(8, false, Some(owner_id)),
                cancelled: Arc::new(AtomicBool::new(true)),
                reply: reply_tx,
            },
            SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        );
        let cancel_err = reply_rx
            .await
            .expect("cancel channel")
            .expect_err("cancelled barrier image follow-up must fail");
        assert_eq!(cancel_err.reason, CHAT_SESSION_CANCELLED);
        assert_eq!(owner_states.get(owner_id), Some(&saved_history_t1));
        assert_eq!(owner_sequences.get(owner_id), Some(&seq_id));

        // 4. Pre-commit failing image `ChatCmd::SessionContinue` (corrupt image bytes)
        //    through `execute_chat_barrier`: enters `run_multimodal_turn_owned`, fails
        //    before commit, and MUST preserve the owner slot and warm KV.
        let mut corrupt_followup_msgs = clone_msgs(&turn1_msgs);
        corrupt_followup_msgs.push(msg("assistant", &ref_t1.text));
        corrupt_followup_msgs.push(make_img_user("bad image", &corrupt_img));
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        inner.execute_chat_barrier(
            ChatCmd::SessionContinue {
                messages: corrupt_followup_msgs,
                config: greedy_cfg(8, false, Some(owner_id)),
                cancelled: Arc::new(AtomicBool::new(false)),
                reply: reply_tx,
            },
            SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        );
        let _img_err = reply_rx
            .await
            .expect("corrupt image channel")
            .expect_err("corrupt image follow-up must fail");
        assert_eq!(owner_states.get(owner_id), Some(&saved_history_t1));
        assert_eq!(owner_sequences.get(owner_id), Some(&seq_id));
        assert_eq!(
            inner
                .paged_adapter()
                .expect("paged adapter")
                .current_token_count_for(seq_id),
            Some(kv_len_t1)
        );

        // 4b. Late-arriving sync cancellation (4B-Rust-3): cancellation flips AFTER
        //     the final decode poll finishes (`finish_reason == "length"`) and right
        //     before the sync commit guard. Use `SessionStart` on the same owner so
        //     the turn enters `run_multimodal_turn_owned` and runs through decode;
        //     it must reject with `CHAT_SESSION_CANCELLED` and keep the prior owner's
        //     warm paged KV and committed history intact.
        {
            let late_cancel = Arc::new(AtomicBool::new(false));
            inner.arm_multimodal_cancel_before_commit(Arc::clone(&late_cancel));
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            inner.execute_chat_barrier(
                ChatCmd::SessionStart {
                    messages: clone_msgs(&img_followup_msgs),
                    config: greedy_cfg(2, false, Some(owner_id)),
                    cancelled: late_cancel,
                    reply: reply_tx,
                },
                SchedulerOwnerContext {
                    owner_sequences: &mut owner_sequences,
                    owner_states: &mut owner_states,
                    next_seq_id: &mut next_seq_id,
                },
            );
            let late_err = reply_rx
                .await
                .expect("late cancel channel")
                .expect_err("late-cancelled sync multimodal follow-up must fail");
            assert_eq!(late_err.reason, CHAT_SESSION_CANCELLED);
            assert_eq!(owner_states.get(owner_id), Some(&saved_history_t1));
            assert_eq!(owner_sequences.get(owner_id), Some(&seq_id));
            assert_eq!(
                inner.cached_token_history(),
                saved_history_t1.as_slice(),
                "late-cancelled sync multimodal turn must preserve cached_token_history"
            );
            assert_eq!(
                inner
                    .paged_adapter()
                    .expect("paged adapter")
                    .current_token_count_for(seq_id),
                Some(kv_len_t1),
                "late-cancelled sync multimodal turn must preserve warm paged KV"
            );
        }

        // 5. Subsequent text follow-up through `execute_chat_barrier` succeeds with
        //    bit-identical output AND warm paged prefix hit!
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        inner.execute_chat_barrier(
            ChatCmd::SessionContinue {
                messages: clone_msgs(&turn3_msgs),
                config: greedy_cfg(8, false, Some(owner_id)),
                cancelled: Arc::new(AtomicBool::new(false)),
                reply: reply_tx,
            },
            SchedulerOwnerContext {
                owner_sequences: &mut owner_sequences,
                owner_states: &mut owner_states,
                next_seq_id: &mut next_seq_id,
            },
        );
        let t3 = reply_rx
            .await
            .expect("turn 3 channel")
            .expect("text follow-up after cancelled image turn must succeed");
        assert_eq!(t3.raw_text, ref_t3.raw_text);
        assert!(
            t3.cached_tokens > 0,
            "text follow-up after cancelled image turn should still reuse turn 1 warm KV"
        );
    }

    // ------------------------------------------------------------------------
    // Part B: End-to-end paged `NemoChonkModel` preserves owner across failed
    // image follow-up
    // ------------------------------------------------------------------------
    {
        let model =
            NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
                .await
                .expect("load paged model");
        let t1 = model
            .chat_session_start(
                clone_msgs(&turn1_msgs),
                Some(greedy_cfg(8, false, Some("e2e_paged"))),
            )
            .await
            .expect("e2e paged turn 1");
        assert_eq!(t1.raw_text, ref_t1.raw_text);

        let mut bad_img_msgs = clone_msgs(&turn1_msgs);
        bad_img_msgs.push(msg("assistant", &t1.text));
        bad_img_msgs.push(make_img_user("corrupt", &corrupt_img));
        let _ = model
            .chat_session_continue(bad_img_msgs, Some(greedy_cfg(8, false, Some("e2e_paged"))))
            .await
            .expect_err("corrupt image follow-up must fail");

        let t3 = model
            .chat_session_continue(
                clone_msgs(&turn3_msgs),
                Some(greedy_cfg(8, false, Some("e2e_paged"))),
            )
            .await
            .expect("e2e paged text continuation must succeed after failed image follow-up");
        assert_eq!(t3.raw_text, ref_t3.raw_text);
        assert!(t3.cached_tokens > 0);
        model.dispose().await.expect("dispose paged model");
    }

    // ------------------------------------------------------------------------
    // Part C: Serial / flat mode (`MLX_SERVE_FORCE_SERIAL=1`, flat BF16) preserves
    // session across cancelled `run_multimodal_turn_owned` AND failed image follow-up
    // ------------------------------------------------------------------------
    {
        let _serial_on = ForceSerialGuard::set(Some("1"));
        let opts = no_disk_bf16_opts();

        // Build clean flat-BF16 reference baseline so Part C compares flat vs flat
        // while Parts A & B exercise the default paged KV format (`int8` on Metal).
        let (flat_ref_t1, flat_turn3_msgs, flat_ref_t3, flat_img_followup_tokens) = {
            let flat_ref_model = NemoChonkModel::load(
                ckpt.0.to_string_lossy().into_owned(),
                Some(no_disk_bf16_opts()),
            )
            .await
            .expect("load flat reference model");
            let r1 = flat_ref_model
                .chat_session_start(
                    clone_msgs(&turn1_msgs),
                    Some(greedy_cfg(8, false, Some("flat_ref_owner"))),
                )
                .await
                .expect("flat reference turn 1");
            let mut t3_msgs = clone_msgs(&turn1_msgs);
            t3_msgs.push(msg("assistant", &r1.text));
            t3_msgs.push(msg("user", "continue with plain text"));
            let r3 = flat_ref_model
                .chat_session_continue(
                    clone_msgs(&t3_msgs),
                    Some(greedy_cfg(8, false, Some("flat_ref_owner"))),
                )
                .await
                .expect("flat reference turn 3");
            let mut img_msgs = clone_msgs(&turn1_msgs);
            img_msgs.push(msg("assistant", &r1.text));
            img_msgs.push(make_img_user("describe this image", &img_red));
            let img_toks: Vec<u32> = flat_ref_model
                .apply_chat_template(img_msgs, Some(true), None, None, None)
                .await
                .expect("render flat image follow-up tokens")
                .to_vec();
            flat_ref_model
                .dispose()
                .await
                .expect("dispose flat reference model");
            (r1, t3_msgs, r3, img_toks)
        };

        let mut flat_inner =
            NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load serial inner");
        assert!(flat_inner.execution_plan().paged_attention.is_none());

        // 1. Start flat text session.
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        handle_chat_cmd(
            &mut flat_inner,
            ChatCmd::SessionStart {
                messages: clone_msgs(&turn1_msgs),
                config: greedy_cfg(8, false, Some("flat_owner")),
                cancelled: Arc::new(AtomicBool::new(false)),
                reply: reply_tx,
            },
        );
        let ft1 = reply_rx
            .await
            .expect("flat turn 1 channel")
            .expect("flat turn 1 start");
        assert_eq!(ft1.raw_text, flat_ref_t1.raw_text);
        let flat_hist_t1 = flat_inner.cached_token_history().to_vec();
        assert!(!flat_hist_t1.is_empty());
        assert!(flat_inner.has_live_session());

        // 2. Cancelled `run_multimodal_turn_owned` in serial/flat mode must keep
        //    `cached_token_history` and `has_live_session()` intact.
        {
            let tok = ChatBackend::tokenizer(&flat_inner).expect("flat tokenizer");
            let chat_cfg = greedy_cfg(8, false, Some("flat_owner"));
            let params = extract_chat_params(&chat_cfg);
            let thinking = flat_inner.thinking_setup(&chat_cfg);
            let cancel_flag = AtomicBool::new(true);
            let plan = TurnPlan {
                is_delta: false,
                input_media: MediaCapabilities::IMAGES,
                context_media: MediaCapabilities::IMAGES,
                use_paged_attention: false,
                decoder: DecoderPlan::Autoregressive,
            };
            let wt_args = WholeTurnArgs {
                tokens: &flat_img_followup_tokens,
                tokenizer: &tok,
                eos_id: flat_inner.eos_id(),
                config: &chat_cfg,
                params: &params,
                thinking,
                plan,
                sink: None,
                cancelled: Some(&cancel_flag),
                media: MediaInputs {
                    images: &[],
                    audio: &[],
                },
            };
            let err = ChatBackend::run_multimodal_turn_owned(
                &mut flat_inner,
                wt_args,
                vec![img_red.clone()],
            )
            .err()
            .expect("serial cancelled multimodal follow-up must return Err");
            assert_eq!(err.reason, "prefill cancelled");
        }
        assert!(
            flat_inner.has_live_session(),
            "serial/flat live session must survive cancelled image follow-up"
        );
        assert_eq!(
            flat_inner.cached_token_history(),
            flat_hist_t1.as_slice(),
            "serial/flat cached_token_history must survive cancelled image follow-up"
        );

        // 3. Subsequent text `SessionContinue` in serial/flat mode succeeds and matches flat ref.
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        handle_chat_cmd(
            &mut flat_inner,
            ChatCmd::SessionContinue {
                messages: clone_msgs(&flat_turn3_msgs),
                config: greedy_cfg(8, false, Some("flat_owner")),
                cancelled: Arc::new(AtomicBool::new(false)),
                reply: reply_tx,
            },
        );
        let ft3 = reply_rx
            .await
            .expect("flat turn 3 channel")
            .expect("serial/flat text follow-up after cancelled image turn must succeed");
        assert_eq!(ft3.raw_text, flat_ref_t3.raw_text);

        // 4. End-to-end serial `NemoChonkModel` check.
        let serial_model = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(no_disk_bf16_opts()),
        )
        .await
        .expect("load serial model");
        assert!(!serial_model.has_block_paged_cache());
        let st1 = serial_model
            .chat_session_start(
                clone_msgs(&turn1_msgs),
                Some(greedy_cfg(8, false, Some("e2e_serial"))),
            )
            .await
            .expect("e2e serial turn 1");
        assert_eq!(st1.raw_text, flat_ref_t1.raw_text);

        let mut bad_img_msgs = clone_msgs(&turn1_msgs);
        bad_img_msgs.push(msg("assistant", &st1.text));
        bad_img_msgs.push(make_img_user("corrupt", &corrupt_img));
        let _ = serial_model
            .chat_session_continue(bad_img_msgs, Some(greedy_cfg(8, false, Some("e2e_serial"))))
            .await
            .expect_err("serial corrupt image follow-up must fail");

        let st3 = serial_model
            .chat_session_continue(
                clone_msgs(&flat_turn3_msgs),
                Some(greedy_cfg(8, false, Some("e2e_serial"))),
            )
            .await
            .expect("e2e serial text continuation must succeed after failed image follow-up");
        assert_eq!(st3.raw_text, flat_ref_t3.raw_text);
        serial_model.dispose().await.expect("dispose serial model");
    }
}

// ============================================================================
// Test 18 (3B-Rust-3 & 3B-Rust-1 boundary guard): Failed Verify Commit Keeps
// KV and Recurrent State Aligned & Failed Turn Close Does Not Publish Boundary
// ============================================================================

#[tokio::test]
async fn test_18_failed_verify_commit_keeps_kv_and_recurrent_state_aligned() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t18_verify_commit_atomic"));
    write_synthetic_checkpoint(
        &ckpt.0,
        1818,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: true,
            with_vision: false,
        },
    );

    let opts = no_disk_opts();
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let mut inner_ref =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner_ref");

    let argmax_row = |logits: &MxArray, row: i64, vocab: usize| -> u32 {
        let vals = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let start = (row as usize) * vocab;
        vals[start..start + vocab]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    let p1: Vec<u32> = (0..20)
        .map(|i| 100 + b'a' as u32 + (i % 16) as u32)
        .collect();
    let p2: Vec<u32> = (0..20)
        .map(|i| 100 + b'k' as u32 + (i % 14) as u32)
        .collect();
    let stream = Stream::default(DeviceType::Gpu);
    let vocab = SYNTHETIC_VOCAB_SIZE;

    let prefill = |eng: &mut NemoChonkInner, seq_id: u32, prompt: &[u32]| -> u32 {
        eng.activate_paged_seq(seq_id).unwrap();
        let prefix = match eng
            .prepare_scheduled_prefix(seq_id, prompt, &[], false, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("unexpected pending restore"),
        };
        let logits = eng
            .run_scheduled_prefill_slice(seq_id, prompt, &prefix, 0, prompt.len(), stream, true)
            .unwrap()
            .expect("prefill logits");
        argmax_row(&logits, 0, vocab)
    };

    let mut tok1 = prefill(&mut inner, 1, &p1);
    let tok2 = prefill(&mut inner, 2, &p2);
    let mut tok1_ref = prefill(&mut inner_ref, 1, &p1);
    let tok2_ref = prefill(&mut inner_ref, 2, &p2);
    assert_eq!(tok1, tok1_ref);
    assert_eq!(tok2, tok2_ref);

    // 1. Subcase A (`keep > verify_len` on K=3 deferred tape):
    //    previously dropped `pending_verify` without rolling back the 3 recorded KV tokens!
    let verify_toks_1 = vec![tok1, 100 + b'p' as u32, 100 + b'q' as u32];
    let _ = inner
        .run_scheduled_verify_device(
            &[ScheduledVerifyRow {
                seq_id: 1,
                first_position: 20,
                tokens: verify_toks_1.clone(),
                speculative: false,
            }],
            &[None],
            true,
        )
        .expect("verify wave A");
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(1),
        Some(23)
    );
    let res_a = inner
        .commit_scheduled_verify(&[ScheduledVerifyCommit { seq_id: 1, keep: 4 }])
        .expect("commit wave A outer Ok");
    assert_eq!(res_a.len(), 1);
    assert!(res_a[0].is_err(), "keep > verify_len must fail");
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(1),
        Some(20),
        "failed commit (keep > verify_len) must roll back all 3 speculative KV tokens"
    );

    // 2. Subcase B (`needs_patch == true` with `keep > 0` on K=3 deferred tape):
    //    must roll back all 3 placeholder KV tokens cleanly.
    let dev_drafts = MxArray::from_int32(
        &[(100 + b'p' as u32) as i32, (100 + b'q' as u32) as i32],
        &[2],
    )
    .unwrap();
    let _ = inner
        .run_scheduled_verify_device(
            &[ScheduledVerifyRow {
                seq_id: 1,
                first_position: 20,
                tokens: vec![tok1, 0, 0],
                speculative: false,
            }],
            &[Some(&dev_drafts)],
            true,
        )
        .expect("verify wave B");
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(1),
        Some(23)
    );
    let res_b = inner
        .commit_scheduled_verify(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .expect("commit wave B outer Ok");
    assert!(
        res_b[0].is_err(),
        "unpatched placeholders with keep > 0 must fail"
    );
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(1),
        Some(20),
        "failed commit (unpatched placeholders) must roll back all 3 speculative KV tokens"
    );

    // 3. Subcase C (Multi-lane K=3 wave where lane 1 fails inside MTP commit with
    //    `keep = 2 < verify_len = 3` while lane 2 succeeds with `keep = 2`):
    //    previously rolled back only `discard = 1` on lane 1 (leaving KV at 22 AND
    //    advancing GDP to 22 before returning `Err`!). Now lane 1 stays atomically at 20
    //    while lane 2 commits cleanly to 22!
    assert!(inner.begin_scheduled_speculation(1, 20).unwrap());
    let verify_toks_2 = vec![tok2, 100 + b'r' as u32, 100 + b's' as u32];
    let _ = inner
        .run_scheduled_verify_device(
            &[
                ScheduledVerifyRow {
                    seq_id: 1,
                    first_position: 20,
                    tokens: verify_toks_1,
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: 2,
                    first_position: 20,
                    tokens: verify_toks_2.clone(),
                    speculative: false,
                },
            ],
            &[None, None],
            true,
        )
        .expect("verify wave C");
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(1),
        Some(23)
    );
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(2),
        Some(23)
    );
    let res_c = inner
        .commit_scheduled_verify(&[
            ScheduledVerifyCommit { seq_id: 1, keep: 2 },
            ScheduledVerifyCommit { seq_id: 2, keep: 2 },
        ])
        .expect("commit wave C outer Ok");
    assert_eq!(res_c.len(), 2);
    assert!(
        res_c[0].is_err(),
        "lane 1 with unseeded MTP lane must fail verify commit"
    );
    assert!(
        res_c[1].is_ok(),
        "healthy sibling lane 2 must commit cleanly in the same wave: {:?}",
        res_c[1]
    );
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(1),
        Some(20),
        "lane 1 KV must roll back completely to 20 on commit error (matching un-advanced GDP)"
    );
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(2),
        Some(22),
        "lane 2 KV must advance to 22 on successful commit"
    );

    // 4. Bit-for-bit proof that lane 1 KV and GDP are BOTH still at exact position 20
    //    and lane 2 KV and GDP are BOTH at exact position 22!
    for step in 0..4 {
        let logits = inner
            .run_paged_decode_step_batched(&[(1, tok1)])
            .expect("lane 1 decode after failed verify commits");
        let ref_logits = inner_ref
            .run_paged_decode_step_batched(&[(1, tok1_ref)])
            .expect("ref lane 1 decode");
        let got = argmax_row(&logits, 0, vocab);
        let expected = argmax_row(&ref_logits, 0, vocab);
        assert_eq!(
            got, expected,
            "lane 1 diverged from clean reference at step {step} (KV/GDP misaligned!)"
        );
        tok1 = got;
        tok1_ref = expected;
    }

    // Advance reference lane 2 by the exact 2 accepted tokens (`verify_toks_2[0..2]`),
    // then compare subsequent decode step against `inner` lane 2.
    let mut tok2_next_ref = tok2_ref;
    for &t in &verify_toks_2[..2] {
        let rl = inner_ref
            .run_paged_decode_step_batched(&[(2, t)])
            .expect("ref lane 2 catch-up");
        tok2_next_ref = argmax_row(&rl, 0, vocab);
    }
    let l2 = inner
        .run_paged_decode_step_batched(&[(2, tok2_next_ref)])
        .expect("lane 2 post-commit decode");
    let l2_ref = inner_ref
        .run_paged_decode_step_batched(&[(2, tok2_next_ref)])
        .expect("ref lane 2 post-commit decode");
    assert_eq!(
        argmax_row(&l2, 0, vocab),
        argmax_row(&l2_ref, 0, vocab),
        "sibling lane 2 must remain bit-exact after lane 1 failed commit"
    );

    // 5. Bonus guard (3B-Rust-1): `scheduled_turn_closed` (invoked by
    //    `finish_completed_impl` even when `turn.payload.failure.is_some()`) MUST NOT
    //    publish an unverified 32-token decode boundary candidate into the shared prefix cache.
    let p3: Vec<u32> = (0..31)
        .map(|i| 100 + b'c' as u32 + (i % 15) as u32)
        .collect();
    let tok3 = prefill(&mut inner, 3, &p3);
    // Advance from 31 -> 32 (creates a lazy `seq_boundary_candidate` at row 32).
    let _ = inner
        .run_paged_decode_step_batched(&[(3, tok3)])
        .expect("step 31 -> 32");
    // Simulate failed-turn teardown: `scheduled_turn_closed(3)` then `release_scheduled_cache(3)`
    // (WITHOUT `finalize_paged_turn`).
    inner.scheduled_turn_closed(3);
    inner
        .release_scheduled_cache(3)
        .expect("release aborted seq 3");

    let mut p4 = p3.clone();
    p4.push(tok3);
    p4.extend((0..8).map(|i| 100 + b'd' as u32 + i as u32));
    inner.activate_paged_seq(4).unwrap();
    let probe = match inner
        .prepare_scheduled_prefix(4, &p4, &[], true, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("unexpected pending restore"),
    };
    assert_eq!(
        probe.effective_cached_prefix_len, 0,
        "scheduled_turn_closed on a failed/aborted turn must not publish unverified decode boundaries"
    );

    // 6. Bonus guard (4B-Rust-2): if end-of-turn GDP evaluation fails during
    //    `flush_turn_boundary_state` (`finalize_paged_turn`), discard the boundary
    //    candidate cleanly without publishing it to `self.states` or `self.disk`.
    {
        use mlx_core::engine::backend::PagedBackend;
        let p5: Vec<u32> = (0..31)
            .map(|i| 100 + b'e' as u32 + (i % 13) as u32)
            .collect();
        let tok5 = prefill(&mut inner, 5, &p5);
        // Advance 31 -> 32 to stage a lazy 32-token `seq_boundary_candidate`.
        let _ = inner
            .run_paged_decode_step_batched(&[(5, tok5)])
            .expect("step 31 -> 32 for seq 5");
        let _fail_guard = mlx_core::array::fail_native_call_at(
            "nemochonk_publish_boundary_state",
            "injected boundary GDP eval failure",
        );
        inner.activate_paged_seq(5).unwrap();
        inner.finalize_paged_turn(false, 0);
        drop(_fail_guard);

        let mut p6 = p5.clone();
        p6.push(tok5);
        p6.extend((0..8).map(|i| 100 + b'f' as u32 + i as u32));
        inner.activate_paged_seq(6).unwrap();
        let probe_failed_eval = match inner
            .prepare_scheduled_prefix(6, &p6, &[], true, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("unexpected pending restore"),
        };
        assert_eq!(
            probe_failed_eval.effective_cached_prefix_len, 0,
            "failed boundary GDP evaluation must discard the candidate without publishing it"
        );
    }
}

// ============================================================================
// Test 19: Wave 2 — Multi-Lane Sampled MTP + `scheduled_sampled_rows` +
//                   `profile_phases` + On-Demand Booking & `live_pool_stats`
// ============================================================================

#[tokio::test]
async fn test_19_sampled_mtp_batch_profiler_phases_and_live_pool_stats() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t19_sampled_mtp"));
    write_synthetic_checkpoint(
        &ckpt.0,
        1919,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: true,
            with_vision: false,
        },
    );

    // 1. Direct `NemoChonkInner` capability & error-isolation checks.
    {
        let opts = no_disk_opts();
        let mut inner =
            NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner with MTP");
        assert!(inner.scheduler_books_on_demand());
        assert!(inner.scheduled_sampled_rows());
        assert!(inner.supports_device_scheduled_verify());

        // Without MTP weights, `scheduled_sampled_rows` must be false.
        let no_mtp_opts = NemoChonkLoadOptions {
            enable_mtp: Some(false),
            ..no_disk_opts()
        };
        let inner_no_mtp = NemoChonkInner::load_from_dir(&ckpt.0, Some(&no_mtp_opts))
            .expect("load inner without MTP");
        assert!(inner_no_mtp.scheduler_books_on_demand());
        assert!(!inner_no_mtp.scheduled_sampled_rows());

        // Verify `propose_scheduled_batch` isolates an invalid lane (missing `seq_mtp`)
        // from a healthy sibling lane and returns `DeviceSparseRows` on sampled lanes.
        let prompt: Vec<u32> = (0..18)
            .map(|i| 100 + b'a' as u32 + (i % 12) as u32)
            .collect();
        let stream = Stream::default(DeviceType::Gpu);
        inner.activate_paged_seq(1).unwrap();
        let prefix = match inner
            .prepare_scheduled_prefix(1, &prompt, &[], false, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("unexpected pending restore"),
        };
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        let _ = inner
            .run_scheduled_prefill_slice(1, &prompt, &prefix, 0, prompt.len(), stream, true)
            .unwrap()
            .expect("prefill logits");

        let sampled_chat_cfg = ChatConfig {
            temperature: Some(1.0),
            top_p: Some(1.0),
            min_p: Some(0.005),
            max_new_tokens: Some(16),
            enable_mtp: Some(true),
            mtp_depth: Some(3),
            ..Default::default()
        };
        let sampled_params = extract_chat_params(&sampled_chat_cfg);
        let mut rng_ok = rand::rng();
        let mut rng_bad = rand::rng();
        let mut reqs = [
            ScheduledProposalRequest {
                seq_id: 1,
                anchor: 100 + b'p' as u32,
                max_drafts: 3,
                params: &sampled_params,
                rng: &mut rng_ok,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 999, // missing `seq_mtp` lane
                anchor: 100 + b'q' as u32,
                max_drafts: 3,
                params: &sampled_params,
                rng: &mut rng_bad,
                confidence: false,
            },
        ];
        let out = inner.propose_scheduled_batch(&mut reqs);
        assert_eq!(out.len(), 2);
        let prop_ok = out[0]
            .as_ref()
            .expect("healthy sibling lane must succeed despite invalid peer");
        assert!(
            prop_ok.device_draft_ids.is_some(),
            "sampled lane must emit lazy device_draft_ids"
        );
        let sparse = prop_ok
            .device_draft_sparse
            .as_ref()
            .expect("sampled lane must emit DeviceSparseRows");
        assert_eq!(sparse.vocab_size, SYNTHETIC_VOCAB_SIZE);
        assert_eq!(sparse.ids.shape().unwrap().as_ref(), &[3, 16]);
        assert!(
            out[1].is_err(),
            "missing seq_mtp lane must return Err independently"
        );
    }

    // 2. End-to-end `NemoChonkModel` check: `live_pool_stats()` + B=2 concurrent sampled MTP
    //    with `perf_metrics: true` populating `profile_phases`!
    let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(no_disk_opts()))
        .await
        .expect("load paged model");
    assert!(model.has_block_paged_cache());
    assert!(model.has_mtp_weights());

    let pool_before = model
        .live_pool_stats()
        .expect("live_pool_stats must be Some on paged model");
    assert!(
        pool_before.block_capacity > 0,
        "expected block_capacity > 0, got {:?}",
        pool_before
    );
    assert!(pool_before.at > 0.0);
    assert!(pool_before.free_blocks <= pool_before.block_capacity);
    assert!(pool_before.allocated_blocks <= pool_before.block_capacity);

    let sampled_cfg = |owner: &str, perf_metrics: bool| ChatConfig {
        temperature: Some(1.0),
        top_p: Some(1.0),
        min_p: Some(0.005),
        max_new_tokens: Some(16),
        enable_mtp: Some(true),
        mtp_depth: Some(3),
        reuse_cache: Some(true),
        cache_owner_id: Some(owner.to_string()),
        report_performance: Some(true),
        perf_metrics: Some(perf_metrics),
        include_reasoning: Some(true),
        ..Default::default()
    };

    let p0 = vec![msg("user", "sampled lane zero p q r s hello")];
    let p1 = vec![msg(
        "user",
        "sampled lane one p q r s hello world abcd 1234567890",
    )];
    // Retry only on a rare 0-cycle first-token EOS draw under `T = 1.0`.
    let mut attempt = 0usize;
    let (r0, r1) = loop {
        attempt += 1;
        let (a, b) = tokio::join!(
            model.chat_session_start(
                clone_msgs(&p0),
                Some(sampled_cfg(&format!("samp_0_{attempt}"), true)),
            ),
            model.chat_session_start(
                clone_msgs(&p1),
                Some(sampled_cfg(&format!("samp_1_{attempt}"), true)),
            ),
        );
        let a = a.expect("sampled MTP lane 0");
        let b = b.expect("sampled MTP lane 1");
        let a_cycles = a
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0);
        let b_cycles = b
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0);
        if (a_cycles > 0 && b_cycles > 0) || attempt >= 4 {
            break (a, b);
        }
    };

    for (idx, res) in [&r0, &r1].iter().enumerate() {
        assert!(res.num_tokens > 0, "lane {idx} emitted 0 tokens");
        let perf = res
            .performance
            .as_ref()
            .expect("sampled MTP performance metrics");
        assert!(
            perf.mtp_cycles.unwrap_or(0) > 0,
            "lane {idx} expected mtp_cycles > 0, got {:?}",
            perf.mtp_cycles
        );
        let phases = perf
            .profile_phases
            .as_ref()
            .expect("perf_metrics=true must populate profile_phases on scheduled MTP");
        let phase_map: HashMap<&str, (u32, f64)> = phases
            .iter()
            .map(|p| (p.name.as_str(), (p.count, p.total_ms)))
            .collect();
        for required in [
            "mtp_draft",
            "mtp_verify_dispatch",
            "mtp_wave_eval",
            "mtp_accept",
            "mtp_commit",
        ] {
            let &(count, total_ms) = phase_map.get(required).unwrap_or_else(|| {
                panic!(
                    "lane {idx} missing scheduled MTP phase {required:?}; got {:?}",
                    phase_map.keys().collect::<Vec<_>>()
                )
            });
            assert!(count > 0, "lane {idx} phase {required} count == 0");
            assert!(
                total_ms.is_finite() && total_ms >= 0.0,
                "lane {idx} phase {required} invalid total_ms={total_ms}"
            );
        }
    }

    // With `perf_metrics: false` (and no global profiler active), `profile_phases` stays `None`.
    if std::env::var("MLX_PROFILE_DECODE").is_err() && !mlx_core::profiling::is_active() {
        let mut q_attempt = 0usize;
        let r_quiet = loop {
            q_attempt += 1;
            let q = model
                .chat_session_start(
                    clone_msgs(&p0),
                    Some(sampled_cfg(&format!("samp_quiet_{q_attempt}"), false)),
                )
                .await
                .expect("sampled MTP with perf_metrics=false");
            if q.performance
                .as_ref()
                .and_then(|p| p.mtp_cycles)
                .unwrap_or(0)
                > 0
                || q_attempt >= 4
            {
                break q;
            }
        };
        let perf_q = r_quiet.performance.as_ref().expect("quiet perf metrics");
        assert!(perf_q.mtp_cycles.unwrap_or(0) > 0);
        assert!(
            perf_q.profile_phases.is_none(),
            "perf_metrics=false should not attach profile_phases: {:?}",
            perf_q.profile_phases
        );
    }

    let pool_after = model
        .live_pool_stats()
        .expect("live_pool_stats after turns");
    assert_eq!(pool_after.block_capacity, pool_before.block_capacity);

    model.dispose().await.expect("dispose sampled MTP model");
}

// ============================================================================
// Test 20: Wave 2 — Layer-Pass Interleaved Prefill Parity & Preemption/Abort Rollback
// ============================================================================

#[tokio::test]
async fn test_20_layer_pass_interleaved_prefill_parity_and_rollback() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t20_layer_pass_prefill"));
    write_synthetic_checkpoint(
        &ckpt.0,
        2020,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = no_disk_opts();
    let mut inner_pass =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load pass inner");
    let mut inner_ref =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load ref inner");
    assert!(inner_pass.prefill_runs_in_passes(1));
    assert!(inner_pass.prefill_rows_done(1).is_none());

    // 1056 tokens (>= 1024) forces `max_blocks = 2 < 5` on the very first contended pass
    // so `run_scheduled_prefill_pass(..., Some(0.001))` deterministically yields `Paused`
    // and advances `prefill_rows_done` monotonically across passes.
    let prompt: Vec<u32> = (0..1056)
        .map(|i| 100 + b'a' as u32 + ((i * 7 + 3) % 26) as u32)
        .collect();
    let stream = Stream::default(DeviceType::Gpu);
    let vocab = SYNTHETIC_VOCAB_SIZE;

    let logits_f32 = |arr: &MxArray| -> Vec<f32> {
        arr.astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap()
    };
    let argmax_u32 = |vals: &[f32]| -> u32 {
        vals.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    // 1. Uncontended reference prefill (`budget_ms = None`).
    inner_ref.activate_paged_seq(1).unwrap();
    let ref_prefix = match inner_ref
        .prepare_scheduled_prefix(1, &prompt, &[], false, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("unexpected pending restore"),
    };
    let ref_logits = match inner_ref
        .run_scheduled_prefill_pass(1, &prompt, &ref_prefix, 0, prompt.len(), stream, true, None)
        .expect("uncontended prefill pass")
    {
        ScheduledPrefillPass::Done(Some(l)) => l,
        ScheduledPrefillPass::Done(None) => panic!("expected logits at prompt end"),
        ScheduledPrefillPass::Paused => panic!("uncontended prefill must not pause"),
    };
    assert!(inner_ref.prefill_rows_done(1).is_none());

    // 2. Contended layer-pass prefill (`budget_ms = Some(0.001)`).
    inner_pass.activate_paged_seq(1).unwrap();
    let pass_prefix = match inner_pass
        .prepare_scheduled_prefix(1, &prompt, &[], false, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("unexpected pending restore"),
    };
    let mut pauses = 0usize;
    let mut prev_rows_done = 0u32;
    let pass_logits = loop {
        match inner_pass
            .run_scheduled_prefill_pass(
                1,
                &prompt,
                &pass_prefix,
                0,
                prompt.len(),
                stream,
                true,
                Some(0.001),
            )
            .expect("contended prefill pass")
        {
            ScheduledPrefillPass::Paused => {
                pauses += 1;
                let done = inner_pass
                    .prefill_rows_done(1)
                    .expect("paused prefill must report prefill_rows_done");
                assert!(
                    done > prev_rows_done && done < prompt.len() as u32,
                    "prefill_rows_done must advance strictly inside (0, {}): prev={prev_rows_done} cur={done}",
                    prompt.len()
                );
                prev_rows_done = done;
                assert!(pauses <= 32, "layer-pass prefill failed to terminate");
            }
            ScheduledPrefillPass::Done(Some(l)) => break l,
            ScheduledPrefillPass::Done(None) => panic!("expected logits on Done"),
        }
    };
    assert!(
        pauses >= 1,
        "expected >= 1 ScheduledPrefillPass::Paused yield with 0.001ms budget"
    );
    assert!(inner_pass.prefill_rows_done(1).is_none());

    let ref_v = logits_f32(&ref_logits);
    let pass_v = logits_f32(&pass_logits);
    let max_diff = ref_v
        .iter()
        .zip(&pass_v)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-3,
        "layer-pass prefill logits diverged from uncontended prefill: max_diff={max_diff}"
    );
    let mut tok_ref = argmax_u32(&ref_v);
    let mut tok_pass = argmax_u32(&pass_v);
    assert_eq!(tok_pass, tok_ref);

    // 3. Preemption rollback while paused mid-layers: half-written KV blocks must NEVER
    //    be registered into the shared prefix cache!
    let prompt_preempt: Vec<u32> = (0..300)
        .map(|i| 100 + b'b' as u32 + ((i * 5 + 1) % 24) as u32)
        .collect();
    inner_pass.activate_paged_seq(2).unwrap();
    let prefix_2 = match inner_pass
        .prepare_scheduled_prefix(2, &prompt_preempt, &[], true, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("unexpected pending restore"),
    };
    let step_2 = inner_pass
        .run_scheduled_prefill_pass(
            2,
            &prompt_preempt,
            &prefix_2,
            0,
            prompt_preempt.len(),
            stream,
            true,
            Some(0.001),
        )
        .expect("seq 2 first pass");
    assert!(
        matches!(step_2, ScheduledPrefillPass::Paused),
        "300-token prompt with 0.001ms budget must pause mid-layers"
    );
    assert!(inner_pass.prefill_rows_done(2).is_some());

    inner_pass
        .preempt_scheduled_cache(2, 0, PreemptionMode::Recompute)
        .expect("preempt paused seq 2");
    assert!(inner_pass.prefill_rows_done(2).is_none());
    assert_eq!(
        inner_pass.scheduled_prefix_probe(&prompt_preempt, 0),
        0,
        "preemption of mid-layer paused prefill must not publish half-written prefix blocks"
    );

    // 4. Abort / release rollback while paused mid-layers.
    let prompt_abort: Vec<u32> = (0..300)
        .map(|i| 100 + b'c' as u32 + ((i * 11 + 2) % 22) as u32)
        .collect();
    inner_pass.activate_paged_seq(3).unwrap();
    let prefix_3 = match inner_pass
        .prepare_scheduled_prefix(3, &prompt_abort, &[], true, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("unexpected pending restore"),
    };
    let step_3 = inner_pass
        .run_scheduled_prefill_pass(
            3,
            &prompt_abort,
            &prefix_3,
            0,
            prompt_abort.len(),
            stream,
            true,
            Some(0.001),
        )
        .expect("seq 3 first pass");
    assert!(matches!(step_3, ScheduledPrefillPass::Paused));
    inner_pass.scheduled_turn_closed(3);
    inner_pass
        .release_scheduled_cache(3)
        .expect("release aborted seq 3");
    assert!(inner_pass.prefill_rows_done(3).is_none());
    assert_eq!(
        inner_pass
            .paged_adapter()
            .unwrap()
            .current_token_count_for(3),
        None
    );
    assert_eq!(inner_pass.scheduled_prefix_probe(&prompt_abort, 0), 0);

    // 5. Verify completed seq 1 still decodes bit-for-bit identically to `inner_ref`.
    for step in 0..4 {
        let l_ref = inner_ref
            .run_paged_decode_step_batched(&[(1, tok_ref)])
            .expect("ref decode");
        let l_pass = inner_pass
            .run_paged_decode_step_batched(&[(1, tok_pass)])
            .expect("pass decode");
        let v_ref = logits_f32(&l_ref);
        let v_pass = logits_f32(&l_pass);
        assert_eq!(v_ref.len(), vocab);
        tok_ref = argmax_u32(&v_ref);
        tok_pass = argmax_u32(&v_pass);
        assert_eq!(
            tok_pass, tok_ref,
            "seq 1 diverged from uncontended ref at decode step {step}"
        );
    }
}

// ============================================================================
// Test 21: Wave 2 — Cold-Prefix Coalescing & Immediate Mid-Prefill RAM Publish
// ============================================================================

#[tokio::test]
async fn test_21_cold_prefix_coalescing_and_immediate_ram_publish_visibility() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t21_prefix_coalesce"));
    write_synthetic_checkpoint(
        &ckpt.0,
        2121,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = no_disk_opts();
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let mut inner_ref =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load ref inner");

    assert_eq!(
        inner.prefix_coalesce_min_tokens(),
        Some(PREFILL_CHUNK_TOKENS as u32)
    );

    // Shared 256-token cold prefix (multiple of 32 and >= 256 so subchunk 1 pauses mid-layers)
    // plus distinct suffixes for leader (total 384) and peer (total 320).
    let shared_prefix: Vec<u32> = (0..256)
        .map(|i| 100 + b'a' as u32 + ((i * 7 + 5) % 26) as u32)
        .collect();
    let mut leader_prompt = shared_prefix.clone();
    leader_prompt.extend((0..128).map(|i| 100 + b'g' as u32 + (i % 16) as u32));
    let mut peer_prompt = shared_prefix;
    peer_prompt.extend((0..64).map(|i| 100 + b'm' as u32 + (i % 12) as u32));

    let stream = Stream::default(DeviceType::Gpu);
    let logits_f32 = |arr: &MxArray| -> Vec<f32> {
        arr.astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap()
    };
    let argmax_u32 = |vals: &[f32]| -> u32 {
        vals.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    // 1. Admit leader seq 1 with `reuse_cache = true` and register dynamic coalescing break at 256.
    inner.activate_paged_seq(1).unwrap();
    let leader_prefix = match inner
        .prepare_scheduled_prefix(1, &leader_prompt, &[], true, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("unexpected pending restore"),
    };
    assert_eq!(leader_prefix.effective_cached_prefix_len, 0);
    assert!(inner.can_lead_prefix_coalesce(1));

    // Reject unaligned and out-of-bounds breaks; accept block-aligned break 256.
    assert!(!inner.register_shared_prefill_break(1, 100));
    assert!(!inner.register_shared_prefill_break(1, leader_prompt.len() as u32));
    assert!(inner.register_shared_prefill_break(1, 256));
    assert!(
        inner
            .extra_prefill_breaks_for(1, leader_prompt.len() as u32, 0)
            .contains(&256)
    );
    // Also verify unregister cleans up an uncrossed break.
    assert!(inner.register_shared_prefill_break(1, 320));
    inner.unregister_shared_prefill_break(1, 320);
    assert!(
        !inner
            .extra_prefill_breaks_for(1, leader_prompt.len() as u32, 0)
            .contains(&320)
    );

    // 2. Drive leader's layer-pass prefill with tiny budget until subchunk 1 `[0..256)` completes.
    //    Pass 1 pauses mid-layers inside `[0..256)`, Pass 2 finishes `[0..256)` and immediately
    //    publishes row 256 into RAM via `materialize_between_subchunks` before pausing again!
    let mut leader_done_logits: Option<MxArray> = None;
    let mut paused_after_subchunk_1 = false;
    for _ in 0..16 {
        match inner
            .run_scheduled_prefill_pass(
                1,
                &leader_prompt,
                &leader_prefix,
                0,
                leader_prompt.len(),
                stream,
                true,
                Some(0.001),
            )
            .expect("leader prefill pass")
        {
            ScheduledPrefillPass::Paused => {
                if inner.scheduled_prefix_probe(&peer_prompt, 0) == 256 {
                    paused_after_subchunk_1 = true;
                    break;
                }
                // While paused inside `[0..256)`, registering a break strictly < 256 must fail.
                assert!(!inner.register_shared_prefill_break(1, 128));
            }
            ScheduledPrefillPass::Done(logits) => {
                leader_done_logits = logits;
                break;
            }
        }
    }

    // 3. Even WITHOUT waiting for leader turn completion (indeed while leader is still paused
    //    mid-prefill before `[256..384)`!), the contended peer immediately sees all 256 cached
    //    tokens in RAM!
    assert_eq!(
        inner.scheduled_prefix_probe(&peer_prompt, 0),
        256,
        "shared 256-token prefix must be immediately visible in RAM before leader finishes (paused_after_subchunk_1={paused_after_subchunk_1})"
    );
    assert!(
        paused_after_subchunk_1,
        "expected leader to publish 256-token prefix while still paused between sub-chunks"
    );

    inner.activate_paged_seq(2).unwrap();
    let peer_prefix = match inner
        .prepare_contended_prefix(2, &peer_prompt, &[], true, 0, 32)
        .expect("contended peer prefix admission")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("unexpected pending restore"),
    };
    assert_eq!(
        peer_prefix.effective_cached_prefix_len, 256,
        "contended peer must reuse leader's immediately-published 256-token RAM prefix"
    );
    assert_eq!(peer_prefix.suffix_len, peer_prompt.len() - 256);

    // Run peer's suffix `[256..320)` to completion.
    let peer_logits = inner
        .run_scheduled_prefill_slice(
            2,
            &peer_prompt,
            &peer_prefix,
            256,
            peer_prompt.len(),
            stream,
            true,
        )
        .expect("peer suffix prefill")
        .expect("peer prefill logits");

    // Resume and finish leader's remaining suffix `[256..384)` cleanly.
    let leader_logits = match leader_done_logits {
        Some(l) => l,
        None => match inner
            .run_scheduled_prefill_pass(
                1,
                &leader_prompt,
                &leader_prefix,
                0,
                leader_prompt.len(),
                stream,
                true,
                None,
            )
            .expect("finish leader prefill")
        {
            ScheduledPrefillPass::Done(Some(l)) => l,
            _ => panic!("expected leader prefill Done(Some(logits))"),
        },
    };

    // 4. Verify BOTH contended peer and leader match cold full-prefill references!
    let cold_prefill = |eng: &mut NemoChonkInner, seq_id: u32, tok_seq: &[u32]| -> MxArray {
        eng.activate_paged_seq(seq_id).unwrap();
        let p = match eng
            .prepare_scheduled_prefix(seq_id, tok_seq, &[], false, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("unexpected pending restore"),
        };
        eng.run_scheduled_prefill_slice(seq_id, tok_seq, &p, 0, tok_seq.len(), stream, true)
            .unwrap()
            .expect("cold ref logits")
    };
    let ref_leader_logits = cold_prefill(&mut inner_ref, 1, &leader_prompt);
    let ref_peer_logits = cold_prefill(&mut inner_ref, 2, &peer_prompt);

    let mut l_tok = argmax_u32(&logits_f32(&leader_logits));
    let mut l_ref_tok = argmax_u32(&logits_f32(&ref_leader_logits));
    assert_eq!(
        l_tok, l_ref_tok,
        "leader prefill argmax diverged from cold ref"
    );

    let mut p_tok = argmax_u32(&logits_f32(&peer_logits));
    let mut p_ref_tok = argmax_u32(&logits_f32(&ref_peer_logits));
    assert_eq!(
        p_tok, p_ref_tok,
        "coalesced peer prefill argmax diverged from cold ref"
    );

    for step in 0..4 {
        let got_l = inner
            .run_paged_decode_step_batched(&[(1, l_tok)])
            .expect("leader decode");
        let ref_l = inner_ref
            .run_paged_decode_step_batched(&[(1, l_ref_tok)])
            .expect("ref leader decode");
        l_tok = argmax_u32(&logits_f32(&got_l));
        l_ref_tok = argmax_u32(&logits_f32(&ref_l));
        assert_eq!(l_tok, l_ref_tok, "leader decode diverged at step {step}");

        let got_p = inner
            .run_paged_decode_step_batched(&[(2, p_tok)])
            .expect("peer decode");
        let ref_p = inner_ref
            .run_paged_decode_step_batched(&[(2, p_ref_tok)])
            .expect("ref peer decode");
        p_tok = argmax_u32(&logits_f32(&got_p));
        p_ref_tok = argmax_u32(&logits_f32(&ref_p));
        assert_eq!(p_tok, p_ref_tok, "peer decode diverged at step {step}");
    }
}

// ============================================================================
// Test 22: Aligned Rolling Checkpoints & Structural Mid-Slice Split Guard
// ============================================================================

#[test]
fn test_22_aligned_rolling_checkpoints_and_structural_split_guard() {
    // 1. Cold start (`cached_prefix == 0`): exact `4096, 8192, ...` grid preserved.
    let cold_10k = vec![100u32; 10_000];
    assert_eq!(
        compute_prefill_publish_boundaries_for(&cold_10k, 0, false),
        vec![4096, 8192],
        "cached_prefix == 0 must preserve exact 4096, 8192 rolling grid"
    );

    // 2. Misaligned `cached_prefix > 0` (`12,672` and `63,936`): rolling checkpoints
    //    start at `cached_prefix + 4096`, so every 2048-token delta slice lands cleanly
    //    with zero mid-slice chops!
    let delta_24k = vec![100u32; 24_000];
    let bps_12672 = compute_prefill_publish_boundaries_for(&delta_24k, 12_672, false);
    assert_eq!(bps_12672, vec![16_768, 20_864]);
    for &bp in &bps_12672 {
        assert_eq!(bp % 32, 0);
        assert_eq!(
            (bp - 12_672) % PREFILL_CHUNK_TOKENS,
            0,
            "rolling checkpoint {bp} must align to 2048-token delta grid from 12672"
        );
    }

    let delta_76k = vec![100u32; 76_000];
    let bps_63936 = compute_prefill_publish_boundaries_for(&delta_76k, 63_936, false);
    assert_eq!(bps_63936, vec![68_032, 72_128]);
    for &bp in &bps_63936 {
        assert_eq!(bp % 32, 0);
        assert_eq!((bp - 63_936) % PREFILL_CHUNK_TOKENS, 0);
    }

    // 3. Non-32-aligned warm continuation (`12,689 = 396*32 + 17`): rolling checkpoints
    //    stay block-aligned (`% 32 == 0`) and strictly > `cached_prefix`.
    let bps_unaligned = compute_prefill_publish_boundaries_for(&delta_24k, 12_689, false);
    assert_eq!(bps_unaligned, vec![16_768, 20_864]);
    assert!(bps_unaligned.iter().all(|&bp| bp > 12_689 && bp % 32 == 0));

    // 4. Structural boundaries (`[/INST]` = 4, `</s>` = 2) that would create `< 512`-token
    //    sub-chunk fragments are skipped, while mid-chunk (`+1024`) structural boundaries
    //    and prompt `replay_boundary` are preserved.
    let mut with_struct = vec![100u32; 16_000];
    // +128 after cached_prefix=12672 -> offset_in_chunk = 128 (< 512): MUST be skipped.
    with_struct[12_672 + 128 - 1] = TEKKEN_EOS_ID;
    // +1856 after cached_prefix=12672 -> 2048 - 1856 = 192 (< 512): MUST be skipped.
    with_struct[12_672 + 1856 - 1] = TEKKEN_END_INST_ID;
    // +1024 after cached_prefix=12672 -> healthy 1024 + 1024 split: kept!
    with_struct[12_672 + 1024 - 1] = TEKKEN_END_INST_ID;
    let replay = ((with_struct.len() - 1) / 32) * 32; // 15_968
    let bps_struct = compute_prefill_publish_boundaries_for(&with_struct, 12_672, true);
    assert!(
        !bps_struct.contains(&(12_672 + 128)),
        "tiny leading structural split must be skipped: {bps_struct:?}"
    );
    assert!(
        !bps_struct.contains(&(12_672 + 1856)),
        "tiny trailing structural split must be skipped: {bps_struct:?}"
    );
    assert!(
        bps_struct.contains(&(12_672 + 1024)),
        "balanced mid-chunk structural split should be preserved: {bps_struct:?}"
    );
    assert!(
        bps_struct.contains(&replay),
        "prompt replay boundary {replay} must always be preserved: {bps_struct:?}"
    );
}

// ============================================================================
// Test 23: Open Turns Tracking, Live-Metal Disk Tick Deferral, Sync Latch & Pool Growth
// ============================================================================

#[tokio::test]
async fn test_23_open_turns_disk_tick_deferral_and_prefill_sync_and_pool_growth() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t23_open_turns_ckpt"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t23_open_turns_ssd"));
    write_synthetic_checkpoint(
        &ckpt.0,
        2323,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let disk_opts = NemoChonkLoadOptions {
        cache_disk: Some((64u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let mut inner =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&disk_opts)).expect("load SSD inner");

    // 1. Default KV format matches `default_nemochonk_kv_format()` (`int8` on Metal,
    //    `bf16` elsewhere) and geometric extent growth is active when runway < max_blocks.
    assert_eq!(
        inner.context_limits().kv_format,
        default_nemochonk_kv_format().as_str()
    );
    let adapter = inner.paged_adapter().expect("paged adapter");
    if let Some(min_ext) = adapter.extent_growth_blocks() {
        let max_step = adapter
            .pre_evict_growth_limit_blocks()
            .expect("geometric max step");
        if cfg!(target_os = "windows") {
            assert!(
                max_step >= min_ext,
                "expected Windows geometric growth max_step ({max_step}) >= min_extent ({min_ext})"
            );
        } else {
            assert!(
                max_step >= min_ext.saturating_mul(8),
                "expected geometric growth max_step ({max_step}) >= 8 * min_extent ({min_ext})"
            );
        }
    }

    // 2. `open_turns` lifecycle tracking.
    assert_eq!(inner.open_turns_len_for_test(), 0);
    inner.scheduled_turn_opened(1);
    inner.scheduled_turn_opened(2);
    assert_eq!(inner.open_turns_len_for_test(), 2);
    assert!(inner.has_open_turn_for_test(1));
    assert!(inner.has_open_turn_for_test(2));

    // Preemption keeps a turn open (it resumes later without another `scheduled_turn_opened`).
    inner.activate_paged_seq(2).unwrap();
    let short_prompt: Vec<u32> = (0..16).map(|i| 100 + b'a' as u32 + i).collect();
    let _ = inner
        .prepare_scheduled_prefix(2, &short_prompt, &[], true, 0, 32)
        .unwrap();
    inner
        .preempt_scheduled_cache(2, 0, PreemptionMode::Recompute)
        .unwrap();
    assert!(
        inner.has_open_turn_for_test(2),
        "preempted turn must remain tracked in open_turns until closed"
    );

    inner.scheduled_turn_closed(2);
    assert!(!inner.has_open_turn_for_test(2));
    assert_eq!(inner.open_turns_len_for_test(), 1);

    // Defensive cleanup in `release_scheduled_cache` and `abort_paged_turn`.
    inner.scheduled_turn_opened(3);
    inner.release_scheduled_cache(3).unwrap();
    assert!(!inner.has_open_turn_for_test(3));

    inner.scheduled_turn_opened(4);
    inner.activate_paged_seq(4).unwrap();
    inner.abort_paged_turn();
    assert!(!inner.has_open_turn_for_test(4));

    // 3. While turn 1 is open on live Metal:
    //    - Prefill slice hitting a publish boundary sets `prefill_slice_already_synchronized()`.
    //    - `tick_state_disk_live_metal_for_test(Tick::Full)` keeps RAM prefix immediately visible
    //      while deferring synchronous SSD `PrefixDisk::step` (`states_written` stays 0).
    //    - Closing turn 1 lets idle `tick_state_disk_live_metal_for_test(Tick::Full)` flush
    //      queued disk writes cleanly.
    let prompt: Vec<u32> = (0..112)
        .map(|i| 100 + b'a' as u32 + ((i * 7 + 1) % 26) as u32)
        .collect();
    let replay_row = ((prompt.len() - 1) / 32) * 32; // 96
    let stream = Stream::default(DeviceType::Gpu);

    inner.activate_paged_seq(1).unwrap();
    let prefix = match inner
        .prepare_scheduled_prefix(1, &prompt, &[], true, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    assert!(!inner.prefill_slice_already_synchronized());

    // Slice 1 `[0..64)` has no publish boundary -> async frontier only -> latch stays `false`.
    let _ = inner
        .run_scheduled_prefill_slice(1, &prompt, &prefix, 0, 64, stream, true)
        .unwrap();
    assert!(
        !inner.prefill_slice_already_synchronized(),
        "non-publishing slice must not claim prefill_slice_already_synchronized"
    );

    // Slice 2 `[64..112)` crosses `replay_row = 96` and runs fused blocking eval + publish ->
    // `prefill_slice_already_synchronized()` MUST be `true`!
    let _logits = inner
        .run_scheduled_prefill_slice(1, &prompt, &prefix, 64, prompt.len(), stream, false)
        .unwrap()
        .expect("final slice logits");
    assert!(
        inner.prefill_slice_already_synchronized(),
        "publishing slice must report prefill_slice_already_synchronized == true"
    );

    // RAM prefix visibility is immediate even while turn 1 is open!
    assert_eq!(
        inner.scheduled_prefix_probe(&prompt, 0),
        replay_row as u32,
        "RAM prefix must remain immediately visible while turn is open"
    );

    // Live-Metal `Tick::Full` while turn 1 is open MUST defer synchronous SSD `PrefixDisk::step`.
    let meta = inner.meta_snapshot();
    let tier = meta.state_tier;
    let telemetry = meta.telemetry;
    let enqueued_before = tier.cold_cache_stats().enqueued;
    let durable_before = telemetry.durable.load(Ordering::Relaxed);
    assert!(
        telemetry.waiting.load(Ordering::Relaxed) >= 1,
        "expected queued state waiting for disk write"
    );
    let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
    assert_eq!(
        tier.cold_cache_stats().enqueued,
        enqueued_before,
        "live-Metal tick_state_disk must defer synchronous SSD step while an open turn exists"
    );
    assert_eq!(
        telemetry.durable.load(Ordering::Relaxed),
        durable_before,
        "no new state should synchronously land while turn 1 is open on Metal"
    );

    // Decode step clears the prefill sync latch.
    let _ = inner
        .run_paged_decode_step_batched(&[(1, 100 + b'z' as u32)])
        .unwrap();
    assert!(
        !inner.prefill_slice_already_synchronized(),
        "decode step must clear prefill_slice_already_synchronized"
    );

    // Close turn 1 -> idle live-Metal `Tick::Full` now drives `PrefixDisk::step` and lands on SSD!
    inner.scheduled_turn_closed(1);
    assert_eq!(inner.open_turns_len_for_test(), 0);
    let mut landed = false;
    for _ in 0..80 {
        let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
        if telemetry.durable.load(Ordering::Relaxed) > durable_before
            && tier.cold_cache_stats().enqueued > enqueued_before
        {
            landed = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        landed,
        "idle tick_state_disk after all turns close must flush queued prefix writes to SSD"
    );

    // `reset_caches(Command)` clears any lingering `open_turns`.
    inner.scheduled_turn_opened(99);
    assert_eq!(inner.open_turns_len_for_test(), 1);
    inner.reset_caches(ResetScope::Command).unwrap();
    assert_eq!(inner.open_turns_len_for_test(), 0);
}

// ============================================================================
// Test 24: Prefill Rate EMA Gating (`t_len >= 1024 && ran_blocks >= 2`) & Pass Sizing
// ============================================================================

#[tokio::test]
async fn test_24_prefill_ema_gating_and_pass_sizing() {
    // 1. Direct unit checks on `update_prefill_rate_ema`.
    assert_eq!(update_prefill_rate_ema(None, 4, 64, 20.0), None);
    assert_eq!(update_prefill_rate_ema(None, 4, 384, 25.0), None);
    assert_eq!(update_prefill_rate_ema(None, 4, 1023, 30.0), None);
    assert_eq!(update_prefill_rate_ema(None, 1, 2048, 30.0), None);

    let seeded = update_prefill_rate_ema(None, 2, 2048, 60.0)
        .expect("t_len >= 1024 && ran_blocks >= 2 must seed EMA");
    assert!((seeded - (60.0 / 4096.0)).abs() < 1e-12);

    // Short sub-chunk or single-block window MUST NOT poison existing EMA.
    assert_eq!(
        update_prefill_rate_ema(Some(seeded), 8, 64, 50.0),
        Some(seeded)
    );
    assert_eq!(
        update_prefill_rate_ema(Some(seeded), 4, 480, 40.0),
        Some(seeded)
    );
    assert_eq!(
        update_prefill_rate_ema(Some(seeded), 1, 2048, 99.0),
        Some(seeded)
    );

    // Valid full-chunk observation blends 0.7 * prev + 0.3 * obs.
    let blended = update_prefill_rate_ema(Some(seeded), 4, 2048, 80.0).unwrap();
    let expected = seeded * 0.7 + (80.0 / 8192.0) * 0.3;
    assert!((blended - expected).abs() < 1e-12);

    // 2. Direct unit checks on `compute_prefill_pass_max_blocks`.
    // Tiny tail (`t_len <= 64`) runs ALL remaining blocks in ONE window;
    // `65..=128`-tok warm continuations respect pass pacing instead of bypassing it.
    assert_eq!(
        compute_prefill_pass_max_blocks(Some(100.0), 99.0, Some(seeded), 40, 32),
        40
    );
    assert_eq!(
        compute_prefill_pass_max_blocks(Some(100.0), 0.0, Some(seeded), 40, 64),
        40
    );
    assert_eq!(
        compute_prefill_pass_max_blocks(Some(100.0), 0.0, Some(seeded), 40, 128),
        13
    );
    // Medium sub-chunk (`t_len = 384`) uses 512-tok floor (not raw 384) and is NOT capped at 12.
    let rate_fast = 0.01; // 5.12 ms/block at 512-tok floor -> 100/5.12 = 19.5 -> 20 blocks (> 12, < 40).
    let med_blocks = compute_prefill_pass_max_blocks(Some(100.0), 0.0, Some(rate_fast), 40, 384);
    assert_eq!(med_blocks, 20);
    // Full chunk (`t_len = 2048`) stays capped at 16 blocks per pass.
    let full_blocks = compute_prefill_pass_max_blocks(Some(100.0), 0.0, Some(0.001), 40, 2048);
    assert_eq!(full_blocks, 16);

    // 3. End-to-end check on `NemoChonkInner`: a short 300-token contended pass must NOT
    //    seed `prefill_ms_per_block_tok`, whereas a 1056-token (`>= 1024`) pass DOES seed it.
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t24_ema_gate"));
    write_synthetic_checkpoint(
        &ckpt.0,
        2424,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: false,
        },
    );
    let opts = no_disk_opts();
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let stream = Stream::default(DeviceType::Gpu);

    let short_300: Vec<u32> = (0..300)
        .map(|i| 100 + b'a' as u32 + ((i * 5 + 3) % 26) as u32)
        .collect();
    inner.activate_paged_seq(1).unwrap();
    let p1 = match inner
        .prepare_scheduled_prefix(1, &short_300, &[], false, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let s1 = inner
        .run_scheduled_prefill_pass(
            1,
            &short_300,
            &p1,
            0,
            short_300.len(),
            stream,
            true,
            Some(0.001),
        )
        .unwrap();
    assert!(matches!(s1, ScheduledPrefillPass::Paused));
    assert!(
        inner.prefill_ms_per_block_tok_for_test().is_none(),
        "short 300-token sub-chunk must NOT seed prefill_ms_per_block_tok EMA"
    );

    let long_1056: Vec<u32> = (0..1056)
        .map(|i| 100 + b'a' as u32 + ((i * 7 + 1) % 26) as u32)
        .collect();
    inner.activate_paged_seq(2).unwrap();
    let p2 = match inner
        .prepare_scheduled_prefix(2, &long_1056, &[], false, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let s2 = inner
        .run_scheduled_prefill_pass(
            2,
            &long_1056,
            &p2,
            0,
            long_1056.len(),
            stream,
            true,
            Some(0.001),
        )
        .unwrap();
    assert!(matches!(s2, ScheduledPrefillPass::Paused));
    assert!(
        inner.prefill_ms_per_block_tok_for_test().is_some(),
        "1056-token (>= 1024) 2-block window must seed prefill_ms_per_block_tok EMA"
    );
}

// ============================================================================
// Test 25: Warm Unaligned Prefix + Rolling Checkpoints (Zero 17-Token Splits)
// ============================================================================

#[tokio::test]
async fn test_25_warm_unaligned_prefix_rolling_checkpoints_no_tiny_splits() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t25_warm_unaligned"));
    write_synthetic_checkpoint(
        &ckpt.0,
        2525,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: false,
        },
    );
    // Raise `max_position_embeddings` to 32768 (NemoChonk is NoPE) so real warm
    // continuations can span multiple 4,096-token rolling checkpoints cleanly.
    let params_path = ckpt.0.join("params.json");
    let mut cfg_val: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&params_path).expect("read params.json"))
            .expect("parse params.json");
    cfg_val["max_position_embeddings"] = serde_json::json!(32768);
    std::fs::write(
        &params_path,
        serde_json::to_vec_pretty(&cfg_val).expect("serialize params.json"),
    )
    .expect("rewrite params.json");

    let opts = no_disk_opts();
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");

    // 1. Exact bug geometry: `cached_prefix = 12,689 = 396 * 32 + 17`, `prompt_len = 26,000`.
    //    Verify `compute_scheduler_prefill_ends`, `plan_prefill_breaks`, `Measured` `Scheduler`,
    //    and `next_prefill_subchunk_end` align slice 1 to `14,720` (length 2,031) and hit
    //    every 4,096-token rolling checkpoint (`16,768`, `20,864`, `24,960`) with ZERO tiny
    //    17-token mid-prompt splits!
    let cached_exact: u32 = 12_689;
    let prompt_exact: u32 = 26_000;
    let expected_ends = vec![14_720, 16_768, 18_816, 20_864, 22_912, 24_960, 26_000];
    assert_eq!(
        compute_scheduler_prefill_ends(prompt_exact, cached_exact),
        Some(expected_ends.clone())
    );
    // Single-chunk unaligned suffix (`<= 2048` remaining) must NOT emit a spurious tail split.
    assert_eq!(
        compute_scheduler_prefill_ends(14_730, cached_exact),
        Some(vec![14_730])
    );
    assert_eq!(
        compute_scheduler_prefill_ends(14_737, cached_exact),
        Some(vec![14_737])
    );

    // Solo turn (`open_turns.len() <= 1`) uses whole-prompt prefill (1 slice, zero
    // per-slice host syncs), while contended turns (`open_turns.len() >= 2`) use exact
    // 2048-token aligned slices.
    let solo_plan = plan_prefill_breaks(&inner, 1, cached_exact, prompt_exact, Vec::new());
    assert!(
        solo_plan.whole && solo_plan.exact,
        "solo NemoChonk turn must activate whole_prompt_prefill"
    );
    assert_eq!(solo_plan.breaks, vec![prompt_exact]);

    inner.scheduled_turn_opened(1);
    inner.scheduled_turn_opened(2);
    let break_plan = plan_prefill_breaks(&inner, 1, cached_exact, prompt_exact, Vec::new());
    assert!(
        !break_plan.whole && break_plan.exact,
        "contended NemoChonk scheduler_prefill_ends must activate exact_prefill_breaks"
    );
    assert_eq!(break_plan.breaks, expected_ends);
    inner.scheduled_turn_closed(2);
    inner.scheduled_turn_closed(1);

    let tokens_26k = vec![100u32; prompt_exact as usize];
    let rolling_26k =
        compute_prefill_publish_boundaries_for(&tokens_26k, cached_exact as usize, false);
    assert_eq!(rolling_26k, vec![16_768, 20_864, 24_960]);

    let mut sched: Scheduler<(), (), ()> = Scheduler::new(4, PREFILL_CHUNK_ROWS)
        .expect("scheduler")
        .with_measured_prefill_cut(MeasuredConfig {
            native_window: 32_768,
            decode_share: DEFAULT_DECODE_SHARE,
        })
        .with_measured_chunk_rows(inner.scheduler_prefill_slice_tokens());
    let mut turn = TurnState::new(
        1,
        tokens_26k.clone(),
        cached_exact,
        break_plan.breaks.clone(),
        None,
        (),
    )
    .expect("turn state");
    turn.exact_prefill_breaks = break_plan.exact;
    turn.prefill_passes = true;
    sched
        .try_enqueue_turn(turn)
        .map_err(|e| e.0)
        .expect("enqueue");
    sched.admit_waiting_for_test().expect("admit");

    let mut measured_slices: Vec<(usize, usize)> = Vec::new();
    let mut subchunks_from_measured: Vec<(usize, usize)> = Vec::new();
    loop {
        let plan = sched.build_plan_for_test(None);
        let prefill_row = plan
            .rows
            .iter()
            .find(|r| r.kind == StepKind::Prefill)
            .cloned();
        let Some(row) = prefill_row else {
            break;
        };
        let start = row.token_start as usize;
        let end = start + row.num_tokens as usize;
        measured_slices.push((start, end));
        let mut cursor = start;
        while cursor < end {
            let next = next_prefill_subchunk_end(cursor, end, &rolling_26k);
            subchunks_from_measured.push((cursor, next));
            cursor = next;
        }
        let finished = end >= prompt_exact as usize;
        sched
            .apply_result_for_test(
                &plan,
                StepResult {
                    rows: vec![RowStepResult {
                        seq_id: row.seq_id,
                        num_computed_tokens: row.num_tokens,
                        generated_token: None,
                        speculative: None,
                        finished,
                        allocation_blocked: false,
                        prefill_micros: 1000,
                        prefill_in_flight: false,
                    }],
                    executed_decode_batch: 0,
                    executed_greedy_epilogue_batch: 0,
                    rows_alloc_evicted: 0,
                    prefill_wall_micros: 1000,
                    prefill_io_wait_micros: 0,
                    decode_wall_micros: 0,
                },
            )
            .expect("apply prefill result");
        if finished {
            break;
        }
    }

    let expected_ranges = vec![
        (12_689, 14_720),
        (14_720, 16_768),
        (16_768, 18_816),
        (18_816, 20_864),
        (20_864, 22_912),
        (22_912, 24_960),
        (24_960, 26_000),
    ];
    assert_eq!(measured_slices, expected_ranges);
    assert_eq!(
        subchunks_from_measured, expected_ranges,
        "Measured scheduler + rolling checkpoints must produce zero mid-slice 17-token splits"
    );
    // Whole-turn `paged_prefill` range `[12_689..26_000)` produces the exact same chunks.
    let mut whole_turn_chunks = Vec::new();
    let mut cursor = cached_exact as usize;
    while cursor < prompt_exact as usize {
        let next = next_prefill_subchunk_end(cursor, prompt_exact as usize, &rolling_26k);
        whole_turn_chunks.push((cursor, next));
        cursor = next;
    }
    assert_eq!(whole_turn_chunks, expected_ranges);

    // 2. Real GPU end-to-end warm continuation from non-32-aligned `cached_prefix = 49`
    //    (`1 * 32 + 17`, identical `% 32 == 17` misalignment!) extending to `9,000` tokens
    //    across TWO 4,096-token rolling checkpoints (`4,128` and `8,224`), driven by the
    //    real `Measured` `Scheduler` on BOTH uncontended (`budget_ms = None`) and contended
    //    (`budget_ms = Some(100.0)`) paths.
    let warm_len = 49usize; // 1 * 32 + 17
    let total_len = 9_000usize;
    let prompt_9k: Vec<u32> = (0..total_len)
        .map(|i| 100 + b'a' as u32 + ((i * 7 + 3) % 26) as u32)
        .collect();
    let stream = Stream::default(DeviceType::Gpu);

    for (run_idx, budget_ms) in [(1u32, None), (2u32, Some(100.0f64))] {
        inner.reset_caches(ResetScope::Command).expect("reset");
        let seq_id = run_idx;
        inner.activate_paged_seq(seq_id).expect("activate seq");

        // Turn 1: prefill 49 tokens warmly (`cached = 0` -> live frontier `49`).
        let turn1_tokens = &prompt_9k[..warm_len];
        let p1 = match inner
            .prepare_scheduled_prefix(seq_id, turn1_tokens, &[], true, 0, 32)
            .expect("turn 1 prefix")
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        assert_eq!(p1.effective_cached_prefix_len, 0);
        let _ = inner
            .run_scheduled_prefill_slice(seq_id, turn1_tokens, &p1, 0, warm_len, stream, true)
            .expect("turn 1 prefill");
        inner.finalize_paged_turn(true, 0);
        let _ = inner.take_recorded_prefill_chunks_for_test();

        // Turn 2: warm continuation starting at exact unaligned `cached_prefix = 49`!
        let p2 = match inner
            .prepare_scheduled_prefix(seq_id, &prompt_9k, turn1_tokens, true, 0, 32)
            .expect("turn 2 warm prefix")
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        assert_eq!(
            p2.effective_cached_prefix_len, warm_len,
            "turn 2 must keep exact non-32-aligned warm cached_prefix = {warm_len}"
        );

        if budget_ms.is_some() {
            inner.scheduled_turn_opened(seq_id);
            inner.scheduled_turn_opened(999);
        } else {
            inner.scheduled_turn_opened(seq_id);
        }
        let plan2 = plan_prefill_breaks(&inner, seq_id, warm_len as u32, total_len as u32, vec![]);
        assert!(plan2.exact);
        if budget_ms.is_none() {
            assert!(
                plan2.whole,
                "solo uncontended turn must use whole_prompt_prefill"
            );
            assert_eq!(plan2.breaks, vec![9_000]);
        } else {
            assert!(
                !plan2.whole,
                "contended turn with peer must disable whole_prompt_prefill"
            );
            assert_eq!(plan2.breaks, vec![2_080, 4_128, 6_176, 8_224, 9_000]);
        }

        let mut sched2: Scheduler<(), (), ()> = Scheduler::new(4, PREFILL_CHUNK_ROWS)
            .expect("scheduler2")
            .with_measured_prefill_cut(MeasuredConfig {
                native_window: 32_768,
                decode_share: DEFAULT_DECODE_SHARE,
            })
            .with_measured_chunk_rows(inner.scheduler_prefill_slice_tokens());
        let mut t2 = TurnState::new(
            seq_id,
            prompt_9k.clone(),
            warm_len as u32,
            plan2.breaks.clone(),
            None,
            (),
        )
        .expect("turn2");
        t2.exact_prefill_breaks = plan2.exact;
        t2.whole_prompt_prefill = plan2.whole;
        t2.prefill_passes = true;
        sched2
            .try_enqueue_turn(t2)
            .map_err(|e| e.0)
            .expect("enqueue t2");
        sched2.admit_waiting_for_test().expect("admit t2");

        let mut final_logits = None;
        loop {
            let step_plan = sched2.build_plan_for_test(None);
            let Some(row) = step_plan
                .rows
                .iter()
                .find(|r| r.kind == StepKind::Prefill)
                .cloned()
            else {
                break;
            };
            let start = row.token_start as usize;
            let end = start + row.num_tokens as usize;
            let mut slice_done = false;
            for _ in 0..64 {
                match inner
                    .run_scheduled_prefill_pass(
                        seq_id, &prompt_9k, &p2, start, end, stream, false, budget_ms,
                    )
                    .expect("run_scheduled_prefill_pass")
                {
                    ScheduledPrefillPass::Paused => {}
                    ScheduledPrefillPass::Done(logits) => {
                        if logits.is_some() {
                            final_logits = logits;
                        }
                        slice_done = true;
                        break;
                    }
                }
            }
            assert!(slice_done, "slice [{start}..{end}) must complete");
            let finished = end >= total_len;
            sched2
                .apply_result_for_test(
                    &step_plan,
                    StepResult {
                        rows: vec![RowStepResult {
                            seq_id,
                            num_computed_tokens: row.num_tokens,
                            generated_token: None,
                            speculative: None,
                            finished,
                            allocation_blocked: false,
                            prefill_micros: 1000,
                            prefill_in_flight: false,
                        }],
                        executed_decode_batch: 0,
                        executed_greedy_epilogue_batch: 0,
                        rows_alloc_evicted: 0,
                        prefill_wall_micros: 1000,
                        prefill_io_wait_micros: 0,
                        decode_wall_micros: 0,
                    },
                )
                .expect("apply t2 result");
            if finished {
                break;
            }
        }
        assert!(final_logits.is_some(), "expected logits at end of prompt");

        let actual_chunks = inner.take_recorded_prefill_chunks_for_test();
        assert_eq!(
            actual_chunks,
            vec![
                (49, 2_080),
                (2_080, 4_128),
                (4_128, 6_176),
                (6_176, 8_224),
                (8_224, 9_000),
            ],
            "budget_ms={budget_ms:?}: actual executed forward chunks must have ZERO 17-token splits"
        );
        // Verify rolling checkpoints `4,128` and `8,224` were published cleanly into RAM!
        assert_eq!(
            inner.scheduled_prefix_probe(&prompt_9k[..4_140], 0),
            4_128,
            "rolling checkpoint 4,128 must be published in RAM"
        );
        assert_eq!(
            inner.scheduled_prefix_probe(&prompt_9k, 0),
            8_224,
            "rolling checkpoint 8,224 must be published in RAM"
        );
    }
}

// ============================================================================
// Test 26: Peer-Aware SSD Deferral on Turn Completion & Preemption
// ============================================================================

#[tokio::test]
async fn test_26_turn_completion_and_preemption_peer_aware_ssd_deferral() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t26_peer_ssd_ckpt"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t26_peer_ssd_dir"));
    write_synthetic_checkpoint(
        &ckpt.0,
        2626,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let disk_opts = NemoChonkLoadOptions {
        cache_disk: Some((64u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let mut inner =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&disk_opts)).expect("load SSD inner");
    let stream = Stream::default(DeviceType::Gpu);

    let make_prompt = |seed: usize, len: usize| -> Vec<u32> {
        (0..len)
            .map(|i| 100 + b'a' as u32 + ((i * 7 + seed * 5 + 1) % 26) as u32)
            .collect()
    };

    // 3 distinct >64-token prompts (replay boundaries at 96 tokens each) so each
    // lane creates its own disk state point + KV chain blocks.
    let prompt_1 = make_prompt(1, 112);
    let prompt_2 = make_prompt(2, 112);
    let prompt_3 = make_prompt(3, 112);
    assert_ne!(prompt_1, prompt_2);
    assert_ne!(prompt_2, prompt_3);
    assert_ne!(prompt_1, prompt_3);
    let replay_row = 96usize;

    let meta = inner.meta_snapshot();
    let tier = meta.state_tier;
    let telemetry = meta.telemetry;

    // Open all 3 concurrent turns (`open_turns = {1, 2, 3}`) and prefill them.
    for (seq_id, prompt) in [(1u32, &prompt_1), (2u32, &prompt_2), (3u32, &prompt_3)] {
        inner.scheduled_turn_opened(seq_id);
        inner.activate_paged_seq(seq_id).expect("activate");
        let prefix = match inner
            .prepare_scheduled_prefix(seq_id, prompt, &[], true, 0, 32)
            .expect("prepare")
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        let _ = inner
            .run_scheduled_prefill_slice(seq_id, prompt, &prefix, 0, prompt.len(), stream, true)
            .expect("prefill");
    }
    assert_eq!(inner.open_turns_len_for_test(), 3);

    // Also advance `seq 2` across a new 32-token decode boundary (112 -> 128) so
    // `flush_turn_boundary_state` exercises BOTH prefill and decode boundary capture.
    for step in 0..16u32 {
        let _ = inner
            .run_paged_decode_step_batched(&[(2, 100 + b'a' as u32 + (step % 10))])
            .expect("decode seq 2 to 128");
    }

    let step_runs_before = inner.disk_step_runs_for_test();
    let enqueued_before = tier.cold_cache_stats().enqueued;
    let durable_before = telemetry.durable.load(Ordering::Relaxed);
    assert_eq!(step_runs_before, 0);
    assert_eq!(enqueued_before, 0.0);
    assert_eq!(durable_before, 0);

    // 1. Complete `seq 2` on live Metal while peers `1` and `3` remain open in `open_turns`.
    //    RAM publication must happen immediately, while synchronous SSD `top_up` / `step_now`
    //    must be DEFERRED (zero `PoolBlocks::begin` GPU sync stalling peers `1` and `3`!).
    inner.scheduled_turn_closed(2);
    inner.activate_paged_seq(2).expect("activate seq 2");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);

    assert_eq!(inner.open_turns_len_for_test(), 2);
    assert!(
        inner.disk_flush_deferred_for_test(),
        "completing seq 2 while peers are open must mark disk_flush_deferred"
    );
    assert_eq!(
        inner.disk_step_runs_for_test(),
        step_runs_before,
        "completing seq 2 while peers are open must NOT run synchronous PrefixDisk::pass"
    );
    assert_eq!(
        tier.cold_cache_stats().enqueued,
        enqueued_before,
        "completing seq 2 while peers are open must NOT call synchronous disk.top_up"
    );
    assert_eq!(
        telemetry.durable.load(Ordering::Relaxed),
        durable_before,
        "no synchronous SSD write should land while peers are open"
    );
    assert!(
        inner.disk_owed_items_for_test() > 0,
        "closed cursor for seq 2 must retain its owed KV blocks until idle flush"
    );
    assert_eq!(
        inner.scheduled_prefix_probe(&prompt_2, 0),
        replay_row as u32,
        "seq 2 RAM prefix must remain immediately visible while SSD top-up is deferred"
    );

    // 2. Preempt `seq 3` on live Metal while peer `1` is still open in `open_turns`.
    //    Preemption runs under pool pressure right before `release_request_for(3)`
    //    exposes the victim's blocks to immediate eviction, so it MUST NOT defer
    //    SSD capture: it must eagerly stage `seq 3`'s KV blocks into host memory
    //    with zero GPU pins BEFORE releasing `seq 3`, so immediate eviction of
    //    ALL of `seq 3`'s hot KV blocks succeeds immediately AND never loses or
    //    breaks `seq 3`'s SSD checkpoint!
    let empty_keys_3: Vec<Vec<u64>> = vec![Vec::new(); replay_row / 32];
    let hashes_1 =
        mlx_paged_attn::chain_hashes_per_block(&prompt_1[..replay_row], 32, &empty_keys_3, 0);
    let hashes_2 =
        mlx_paged_attn::chain_hashes_per_block(&prompt_2[..replay_row], 32, &empty_keys_3, 0);
    let hashes_3 =
        mlx_paged_attn::chain_hashes_per_block(&prompt_3[..replay_row], 32, &empty_keys_3, 0);

    inner
        .preempt_scheduled_cache_live_metal_for_test(3, 0, PreemptionMode::Ssd)
        .expect("preempt seq 3");
    assert!(
        inner.has_open_turn_for_test(3),
        "preempted seq 3 must stay tracked in open_turns"
    );
    assert!(
        inner.disk_step_runs_for_test() > step_runs_before,
        "preempting seq 3 must eagerly stage its KV blocks BEFORE release_request_for"
    );
    assert_eq!(
        inner.disk_owed_items_for_test(),
        0,
        "preempted seq 3's cursor must have zero unstaged owed blocks after eager preemption capture"
    );

    // Immediately (zero sleep!) simulate pool-pressure eviction of ALL of `seq 3`'s
    // hot KV blocks while peer `1` is still open. First verify Splash `StateMarks`
    // protects `seq 3`'s blocks while its RAM state is still marked, then clear
    // state marks directly to verify `EagerPoolBlocks` left ZERO `PinnedPoolBlock`
    // GPU pins (`ref_count == 1`) so 100% of `seq 3`'s blocks evict immediately.
    {
        let adapter = inner.paged_adapter_mut().expect("paged adapter");
        assert!(
            hashes_3.iter().all(|&h| adapter.prefix_cached(h)),
            "seq 3's 3 full blocks must be registered in hot prefix cache prior to eviction"
        );
        let mut keep_hashes: HashSet<u64> = HashSet::new();
        keep_hashes.extend(hashes_1.iter().copied());
        keep_hashes.extend(hashes_2.iter().copied());
        assert_eq!(
            adapter.allocator_guard().evict_cached_outside(&keep_hashes),
            0,
            "Splash StateMarks must protect seq 3's KV chain while its RAM state stays marked"
        );
        adapter.set_state_marks(std::iter::empty());
        let evicted = adapter.allocator_guard().evict_cached_outside(&keep_hashes);
        assert!(
            evicted >= 3,
            "all 3 blocks of preempted seq 3 must be immediately reclaimable with zero GPU pins, evicted={evicted}"
        );
        assert!(
            hashes_3.iter().all(|&h| !adapter.prefix_cached(h)),
            "all 3 hot KV blocks of seq 3 must now be evicted from RAM"
        );
        assert!(
            hashes_1.iter().all(|&h| adapter.prefix_cached(h)),
            "live peer seq 1's hot KV blocks must remain untouched"
        );
    }
    inner.sync_state_marks();
    assert_eq!(
        inner.scheduled_prefix_probe(&prompt_3, 0),
        0,
        "hot RAM probe for seq 3 must be 0 after immediate eviction of all its hot KV blocks"
    );

    // 3. Close preempted `seq 3` and complete final peer `seq 1`: now `open_turns` is empty,
    //    so `finalize_paged_turn_live_metal_for_test` immediately runs `step_now`, capturing
    //    final `seq 1` cleanly onto SSD alongside `seq 2` and evicted `seq 3`.
    let runs_before_final = inner.disk_step_runs_for_test();
    inner.scheduled_turn_closed(3);
    inner.scheduled_turn_closed(1);
    assert_eq!(inner.open_turns_len_for_test(), 0);
    inner.activate_paged_seq(1).expect("activate seq 1");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);

    assert!(
        !inner.disk_flush_deferred_for_test(),
        "final peer close must clear disk_flush_deferred"
    );
    assert!(
        inner.disk_step_runs_for_test() > runs_before_final,
        "final peer close must immediately run PrefixDisk::step_now"
    );

    // Poll until all 3 lanes' states and KV chains land durably on SSD:
    // seq 1 @ 96, seq 2 @ 96 (head) + seq 2 @ 128 (decode boundary), seq 3 @ 96 -> >= 4 durable states.
    let mut all_landed = false;
    for _ in 0..120 {
        let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
        if telemetry.durable.load(Ordering::Relaxed) >= durable_before + 4
            && inner.disk_owed_items_for_test() == 0
            && inner.disk_cursor_count_for_test() == 0
        {
            all_landed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        all_landed,
        "all 3 lanes (including deferred closed seq 2 and immediately-evicted preempted seq 3) must land durably on SSD: durable={}, owed={}, cursors={}, refused={}, enqueued={}",
        telemetry.durable.load(Ordering::Relaxed),
        inner.disk_owed_items_for_test(),
        inner.disk_cursor_count_for_test(),
        telemetry.refused.load(Ordering::Relaxed),
        tier.cold_cache_stats().enqueued
    );
    assert_eq!(
        telemetry.refused.load(Ordering::Relaxed),
        0,
        "evicted preempted seq 3 must not suffer any broken cursor or refused state"
    );
    assert!(
        tier.cold_cache_stats().enqueued >= enqueued_before + 10.0,
        "expected >= 10 KV blocks enqueued across seq 1 (3), seq 2 (4), seq 3 (3), got {}",
        tier.cold_cache_stats().enqueued
    );

    // Verify `prompt_3` (whose hot KV blocks were evicted immediately after preemption)
    // restores all 96 tokens directly from SSD with zero corruptions!
    let hits_before_restore = tier.cold_cache_stats().hits;
    inner.activate_paged_seq(30).expect("activate seq 30");
    let restored_3 = match inner
        .prepare_scheduled_prefix(30, &prompt_3, &[], true, 0, 32)
        .expect("restore evicted preempted prompt_3 from SSD")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    assert_eq!(
        restored_3.effective_cached_prefix_len, replay_row,
        "evicted preempted seq 3 checkpoint must restore all 96 tokens from SSD"
    );
    assert!(
        tier.cold_cache_stats().hits >= hits_before_restore + 3.0,
        "expected >= 3 SSD KV block hits restoring evicted seq 3, before={hits_before_restore}, after={}",
        tier.cold_cache_stats().hits
    );
    assert_eq!(tier.cold_cache_stats().corruptions, 0.0);
    inner
        .release_scheduled_cache(30)
        .expect("release seq 30 after restore");

    // 4. Last-peer abort path (`abort_paged_turn`): `seq 4` completes while `seq 5`
    //    (short <64-token prompt so ONLY `seq 4` owns a disk state) is open (deferring
    //    flush), then `seq 5` aborts WITHOUT calling `finalize_paged_turn`.
    //    `abort_paged_turn` MUST immediately flush `seq 4` via `flush_deferred_disk_if_idle()`
    //    WITHOUT needing a manual `tick_state_disk`!
    let prompt_4 = make_prompt(4, 112);
    let prompt_5 = make_prompt(5, 40);
    assert_ne!(prompt_4, prompt_1);
    assert_ne!(prompt_4, prompt_2);
    assert_ne!(prompt_4, prompt_3);
    for (seq_id, prompt) in [(4u32, &prompt_4), (5u32, &prompt_5)] {
        inner.scheduled_turn_opened(seq_id);
        inner.activate_paged_seq(seq_id).expect("activate");
        let prefix = match inner
            .prepare_scheduled_prefix(seq_id, prompt, &[], true, 0, 32)
            .expect("prepare")
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        let _ = inner
            .run_scheduled_prefill_slice(seq_id, prompt, &prefix, 0, prompt.len(), stream, true)
            .expect("prefill");
    }
    let durable_before_4 = telemetry.durable.load(Ordering::Relaxed);
    let runs_before_4 = inner.disk_step_runs_for_test();

    // Complete `seq 4` while `seq 5` is open -> deferred.
    inner.scheduled_turn_closed(4);
    inner.activate_paged_seq(4).expect("activate 4");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);
    assert!(inner.disk_flush_deferred_for_test());
    assert_eq!(inner.disk_step_runs_for_test(), runs_before_4);

    // Abort `seq 5` (no `finalize_paged_turn`) -> `open_turns` becomes empty and
    // `abort_paged_turn` immediately flushes `seq 4`'s deferred SSD work!
    inner.scheduled_turn_closed(5);
    inner.activate_paged_seq(5).expect("activate 5");
    inner.abort_paged_turn();
    assert_eq!(inner.open_turns_len_for_test(), 0);
    assert!(
        !inner.disk_flush_deferred_for_test(),
        "abort_paged_turn of final open peer must immediately flush and clear disk_flush_deferred"
    );
    assert!(
        inner.disk_step_runs_for_test() > runs_before_4,
        "abort_paged_turn of final open peer must immediately run PrefixDisk::step_now without manual Tick::Full"
    );
    assert_eq!(
        inner.disk_owed_items_for_test(),
        0,
        "seq 4 closed cursor must already be staged into the parker queue on final peer abort"
    );

    let mut seq4_landed = false;
    for _ in 0..120 {
        let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
        if telemetry.durable.load(Ordering::Relaxed) > durable_before_4
            && inner.disk_owed_items_for_test() == 0
        {
            seq4_landed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        seq4_landed,
        "seq 4 deferred state must land durably on SSD after peer 5 aborts"
    );

    // 5. Last-peer release path (`release_scheduled_cache`): `seq 6` completes while
    //    `seq 7` is open (deferring flush), then `seq 7` exits via `release_scheduled_cache`
    //    (vacated stop path) -> immediately flushes `seq 6` without manual `tick_state_disk`.
    let prompt_6 = make_prompt(6, 112);
    let prompt_7 = make_prompt(7, 40);
    for (seq_id, prompt) in [(6u32, &prompt_6), (7u32, &prompt_7)] {
        inner.scheduled_turn_opened(seq_id);
        inner.activate_paged_seq(seq_id).expect("activate");
        let prefix = match inner
            .prepare_scheduled_prefix(seq_id, prompt, &[], true, 0, 32)
            .expect("prepare")
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        let _ = inner
            .run_scheduled_prefill_slice(seq_id, prompt, &prefix, 0, prompt.len(), stream, true)
            .expect("prefill");
    }
    let durable_before_6 = telemetry.durable.load(Ordering::Relaxed);
    let runs_before_6 = inner.disk_step_runs_for_test();

    inner.scheduled_turn_closed(6);
    inner.activate_paged_seq(6).expect("activate 6");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);
    assert!(inner.disk_flush_deferred_for_test());
    assert_eq!(inner.disk_step_runs_for_test(), runs_before_6);

    inner.scheduled_turn_closed(7);
    inner
        .release_scheduled_cache(7)
        .expect("release final peer 7");
    assert_eq!(inner.open_turns_len_for_test(), 0);
    assert!(
        !inner.disk_flush_deferred_for_test(),
        "release_scheduled_cache of final open peer must immediately flush and clear disk_flush_deferred"
    );
    assert!(
        inner.disk_step_runs_for_test() > runs_before_6,
        "release_scheduled_cache of final open peer must immediately run PrefixDisk::step_now"
    );

    let mut seq6_landed = false;
    for _ in 0..120 {
        let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
        if telemetry.durable.load(Ordering::Relaxed) > durable_before_6
            && inner.disk_owed_items_for_test() == 0
        {
            seq6_landed = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        seq6_landed,
        "seq 6 deferred state must land durably on SSD after peer 7 exits via release_scheduled_cache"
    );
}

// ============================================================================
// Test 27: Real Scheduler-Loop Deferred SSD Flush When Last Open Peer Aborts
// ============================================================================

#[tokio::test]
async fn test_27_scheduler_loop_deferred_ssd_flush_on_last_peer_abort() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t27_sched_abort_flush_ckpt"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t27_sched_abort_flush_ssd"));
    write_synthetic_checkpoint(
        &ckpt.0,
        2727,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let disk_opts = NemoChonkLoadOptions {
        cache_disk: Some((64u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<ModelCommand>();

    // Turn A: ~125 tokens (> 64-token disk minimum, 1 prefill slice + 1 decode step).
    // Turn B: ~3,950 tokens (2 exact prefill slices `[0..2048)` + `[2048..~3950)`,
    // neither slice packs with Turn A's ~125 tokens, and replay boundary ~3936 is
    // inside slice 2 so Turn B publishes ZERO disk states before aborting!).
    let prompt_a_text = "xqvy ".repeat(24);
    let prompt_b_text = "zmpr ".repeat(790);

    let (reply_a_tx, reply_a_rx) = tokio::sync::oneshot::channel();
    let (reply_b_tx, reply_b_rx) = tokio::sync::oneshot::channel();
    let cancel_a = Arc::new(AtomicBool::new(false));
    let cancel_b = Arc::new(AtomicBool::new(false));

    // Enqueue both commands BEFORE spawning the scheduler loop so Pass 1 receives
    // and admits both Turn A and Turn B concurrently (`open_turns = {A, B}`).
    tx.send(ModelCommand::from_chat(ChatCmd::SessionStart {
        messages: vec![msg("user", &prompt_a_text)],
        config: greedy_cfg(1, false, Some("t27_turn_a")),
        reply: reply_a_tx,
        cancelled: Arc::clone(&cancel_a),
    }))
    .expect("send turn A");
    tx.send(ModelCommand::from_chat(ChatCmd::SessionStart {
        messages: vec![msg("user", &prompt_b_text)],
        config: greedy_cfg(4, false, Some("t27_turn_b")),
        reply: reply_b_tx,
        cancelled: Arc::clone(&cancel_b),
    }))
    .expect("send turn B");

    let ready_to_cancel_b = Arc::new(AtomicBool::new(false));
    let saw_deferred_a = Arc::new(AtomicBool::new(false));
    let zero_enqueued_while_deferred = Arc::new(AtomicBool::new(false));
    let cancelled_b_after_tick = Arc::new(AtomicBool::new(false));
    let (meta_tx, meta_rx) = tokio::sync::oneshot::channel();

    let ckpt_path = ckpt.0.clone();
    let weak_tx = tx.downgrade();
    let ready_bg = Arc::clone(&ready_to_cancel_b);
    let cancel_b_bg = Arc::clone(&cancel_b);
    let saw_deferred_bg = Arc::clone(&saw_deferred_a);
    let zero_enqueued_bg = Arc::clone(&zero_enqueued_while_deferred);
    let cancelled_hook_bg = Arc::clone(&cancelled_b_after_tick);

    // Construct `NemoChonkInner` and `HybridSchedulerState` on the dedicated model
    // thread (matching production `NemoChonkModel::load`).
    let sched_thread = std::thread::spawn(move || {
        let mut inner = NemoChonkInner::load_from_dir(&ckpt_path, Some(&disk_opts))
            .expect("load fresh SSD inner");
        // Exercise the exact production live-Metal peer-deferral policy inside
        // `HybridSchedulerState::drive`.
        inner.set_live_metal_disk_deferral_for_test(true);

        let meta = inner.meta_snapshot();
        // Wire the exact production `closer.set_wake` -> `ModelCommand::MemoryControl`
        // wake path from `NemoChonkModel::load`.
        if let Some(closer) = meta.closer.as_ref().and_then(Weak::upgrade) {
            closer.set_wake(Arc::new(move || {
                if let Some(sender) = weak_tx.upgrade() {
                    let _ = sender.send(ModelCommand::MemoryControl);
                }
            }));
        }
        let tier_bg = meta.state_tier.clone();
        let telemetry_bg = Arc::clone(&meta.telemetry);
        let _ = meta_tx.send((meta.state_tier, meta.telemetry));

        let mut state = HybridSchedulerState::new(inner).expect("build HybridSchedulerState");

        // Flip `cancel_b` inside `after_state_tick` (strictly AFTER `Tick::Full` ran
        // while Turn B was still open, and strictly BEFORE `step()` executes Turn B's
        // second prefill slice). Turn B then exits via `execute_prefill_row` ->
        // `Self::fail(CHAT_SESSION_CANCELLED)` -> `finish_completed` -> `abort_paged_turn`,
        // and the scheduler immediately parks on `receiver.blocking_recv()` without
        // reaching `Tick::Full` again unless `abort_paged_turn` flushes & arms parker!
        {
            let ready = Arc::clone(&ready_bg);
            state.after_state_tick = Some(Box::new(move || {
                if ready.load(Ordering::Acquire) && !cancel_b_bg.swap(true, Ordering::AcqRel) {
                    cancelled_hook_bg.store(true, Ordering::Release);
                }
            }));
        }

        while !matches!(state.drive(&mut rx), LoopControl::Break) {
            if state.inner.disk_flush_deferred_for_test()
                && state.inner.open_turns_len_for_test() == 1
                && !saw_deferred_bg.swap(true, Ordering::AcqRel)
            {
                // Note: Pass 1's pre-admission `Tick::Full` runs once while
                // `open_turns` is still empty (`step_runs == 1`, zero items).
                // Once Turn A completes while peer B is open, zero items may
                // have been enqueued or landed and Turn A's closed cursor must
                // still retain its owed KV blocks.
                let still_unflushed = telemetry_bg.durable.load(Ordering::Relaxed) == 0
                    && tier_bg.cold_cache_stats().enqueued == 0.0
                    && state.inner.disk_owed_items_for_test() > 0
                    && state.inner.disk_step_runs_for_test() <= 1;
                zero_enqueued_bg.store(still_unflushed, Ordering::Release);
                ready_bg.store(true, Ordering::Release);
            }
        }
    });

    let (tier, telemetry) = meta_rx.await.expect("receive model thread metadata");

    let res_a = reply_a_rx
        .await
        .expect("turn A channel")
        .expect("turn A must complete cleanly");
    assert!(
        res_a.prompt_tokens > 96,
        "expected turn A prompt > 96 tokens so replay boundary >= 64, got {}",
        res_a.prompt_tokens
    );

    let err_b = reply_b_rx
        .await
        .expect("turn B channel")
        .expect_err("turn B must abort with cancellation during prefill");
    assert!(
        err_b.reason.contains(CHAT_SESSION_CANCELLED),
        "expected turn B to abort with CHAT_SESSION_CANCELLED, got: {}",
        err_b.reason
    );
    assert!(
        saw_deferred_a.load(Ordering::Acquire),
        "turn A completion while turn B was open must have set disk_flush_deferred == true"
    );
    assert!(
        zero_enqueued_while_deferred.load(Ordering::Acquire),
        "turn A's SSD flush must have remained completely deferred (0 step_runs, 0 enqueued, 0 durable) while peer B was open"
    );
    assert!(
        cancelled_b_after_tick.load(Ordering::Acquire),
        "turn B must have been cancelled strictly after Tick::Full while still open"
    );

    // CRITICAL: Keep `tx` open (so the scheduler stays parked on `blocking_recv`),
    // send ZERO additional commands, and call ZERO manual `tick_state_disk`!
    // Turn A's deferred state MUST still land durably on SSD automatically via
    // `abort_paged_turn` -> `flush_deferred_disk_if_idle` -> parker wake!
    let mut landed = false;
    for _ in 0..500 {
        if telemetry.durable.load(Ordering::Acquire) >= 1 && tier.cold_cache_stats().enqueued >= 2.0
        {
            landed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        landed,
        "turn A's deferred state must land durably on SSD after last open peer B aborts WITHOUT any extra command or manual tick_state_disk: durable={}, enqueued={}, refused={}",
        telemetry.durable.load(Ordering::Relaxed),
        tier.cold_cache_stats().enqueued,
        telemetry.refused.load(Ordering::Relaxed)
    );
    assert_eq!(telemetry.refused.load(Ordering::Relaxed), 0);

    // Cleanly stop the scheduler loop thread.
    drop(tx);
    sched_thread.join().expect("join scheduler thread");
}

// ============================================================================
// Test 29: `render_prompt_counted` + `prefix_match_source` + `finalize_turn_keep_live`
// ============================================================================

#[tokio::test]
async fn test_29_render_prompt_counted_and_prefix_match_source() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);

    let ckpt = TempDirGuard(unique_temp_dir("t29_counted_match_ckpt"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t29_counted_match_ssd"));
    write_synthetic_checkpoint(
        &ckpt.0,
        2929,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let ssd_opts = NemoChonkLoadOptions {
        kv_format: Some("bf16".to_string()),
        cache_disk: Some((64u64 << 20).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&ssd_opts)).expect("load inner 1");
    let tok = inner.tokenizer().expect("tokenizer");

    // 1. `render_prompt_counted` returns exact `PromptParts` + static breakpoints.
    let sys_text = "System instructions for tool usage and formatting. ".repeat(4);
    let user_text = "Please run the search tool on our workspace files now. ".repeat(3);
    let messages = vec![msg("system", &sys_text), msg("user", &user_text)];
    let tools = vec![ToolDefinition {
        r#type: "function".to_string(),
        function: FunctionDefinition {
            name: "search_files".to_string(),
            description: Some("Search workspace files by query string.".to_string()),
            parameters: Some(FunctionParameters {
                r#type: "object".to_string(),
                properties: Some(
                    r#"{"query": {"type": "string", "description": "Query pattern to search"}}"#
                        .to_string(),
                ),
                required: Some(vec!["query".to_string()]),
            }),
        },
    }];
    let cfg = ChatConfig {
        tools: Some(tools),
        prefix_breakpoint_hints: Some(vec![PrefixBreakpointHint {
            message_index: 1,
            byte_offset: (user_text.len() / 2) as u32,
            priority: Some(true),
        }]),
        ..Default::default()
    };

    let (tokens, breakpoints, pending_parts) = inner
        .render_prompt_counted(&tok, &messages, &cfg, false)
        .expect("render_prompt_counted");
    assert!(
        tokens.len() > 96,
        "expected prompt > 96 tokens, got {}",
        tokens.len()
    );
    assert!(
        !breakpoints.is_empty(),
        "expected static system/tools breakpoints from render_prompt_counted"
    );
    let settled = pending_parts
        .expect("expected PendingPromptParts from Tekken v15 counted render")
        .settle(tokens.len() as u32)
        .expect("settled PromptParts");
    assert!(settled.system > 0, "expected non-zero system prompt_parts");
    assert!(settled.tools > 0, "expected non-zero tools prompt_parts");
    assert!(settled.user > 0, "expected non-zero user prompt_parts");
    let total_parts = settled.system
        + settled.tools
        + settled.user
        + settled.thinking
        + settled.text
        + settled.tool_calls
        + settled.tool_results
        + settled.images
        + settled.opener;
    assert_eq!(total_parts, tokens.len() as u32);

    // 2. Cold miss -> `"none"`.
    let stream = Stream::default(DeviceType::Gpu);
    inner.activate_paged_seq(1).expect("activate seq 1");
    inner.set_seq_prefix_breakpoints(1, tokens.len() as u32, &breakpoints);
    let ScheduledPrefixAdmission::Ready(cold_prefix) = inner
        .prepare_scheduled_prefix(1, &tokens, &[], true, 0, 32)
        .expect("prepare cold");
    assert_eq!(cold_prefix.effective_cached_prefix_len(), 0);
    assert_eq!(cold_prefix.prefix_match_source(), Some("none"));
    let _ = inner
        .run_scheduled_prefill_slice(1, &tokens, &cold_prefix, 0, tokens.len(), stream, true)
        .expect("prefill seq 1");
    inner.finalize_paged_turn(true, 0);

    // Verify `finalize_turn_keep_live` was NOT short-circuited and stamped `turn_end_stamp`!
    assert!(
        inner
            .paged_adapter()
            .expect("adapter")
            .turn_end_stamp(1)
            .is_some(),
        "finalize_turn_keep_live must stamp turn_end_stamp on reuse_cache=true"
    );

    // 3. Warm live continuation on seq 1 -> `"warm_live"`, preserved by `build_scheduled_prefix`.
    let mut extended = tokens.clone();
    extended.extend_from_slice(&[120, 121, 122, 123, 124, 125]);
    let ScheduledPrefixAdmission::Ready(warm_prefix) = inner
        .prepare_scheduled_prefix(1, &extended, &tokens, true, 0, 32)
        .expect("prepare warm");
    assert_eq!(warm_prefix.effective_cached_prefix_len(), tokens.len());
    assert_eq!(warm_prefix.prefix_match_source(), Some("warm_live"));
    let built = inner.build_scheduled_prefix(&warm_prefix, tokens.len(), 6, extended.clone(), true);
    assert_eq!(built.prefix_match_source(), Some("warm_live"));

    // 4. Fresh seq 2 sharing prefix -> `"ram_state"`.
    inner.activate_paged_seq(2).expect("activate seq 2");
    let ScheduledPrefixAdmission::Ready(ram_prefix) = inner
        .prepare_scheduled_prefix(2, &extended, &[], true, 0, 32)
        .expect("prepare ram");
    assert!(ram_prefix.effective_cached_prefix_len() >= 64);
    assert_eq!(ram_prefix.prefix_match_source(), Some("ram_state"));

    // 5. Flush SSD tier (`tick_state_disk` + drop `dispose_cleanly`), reload fresh instance -> `"ssd_state"`.
    inner.release_scheduled_cache(2).expect("release seq 2");
    inner.release_scheduled_cache(1).expect("release seq 1");
    let _ = inner.tick_state_disk(Tick::Full { command_pages: 0 });
    drop(inner);

    let mut inner2 = NemoChonkInner::load_from_dir(&ckpt.0, Some(&ssd_opts)).expect("load inner 2");
    inner2
        .activate_paged_seq(1)
        .expect("activate seq 1 on reload");
    let ScheduledPrefixAdmission::Ready(ssd_prefix) = inner2
        .prepare_scheduled_prefix(1, &extended, &[], true, 0, 32)
        .expect("prepare ssd");
    assert!(
        ssd_prefix.effective_cached_prefix_len() >= 64,
        "expected SSD prefix hit >= 64, got {}",
        ssd_prefix.effective_cached_prefix_len()
    );
    assert_eq!(ssd_prefix.prefix_match_source(), Some("ssd_state"));
}

// ============================================================================
// Test 30: `trim_state_store_ram` Ignores Disk-Only Lineage & Enforces Eviction Priority
// ============================================================================

#[test]
fn test_30_trim_state_store_ram_ignores_disk_lineage_and_eviction_order() {
    let cfg = make_engine_config(64, false);
    let zeros = NemoChonkRecurrentState::zeros(&cfg).expect("zeros");
    let make_state = |seq_len: usize, cached_bytes: u64| {
        let mut rec = zeros.clone_detached();
        rec.seq_len = seq_len;
        NemoChonkPrefixState {
            recurrent: rec,
            cached_bytes,
        }
    };
    let fp = ColdCacheFingerprint::from_components([b"t30-trim-test".as_slice()]);
    let make_disk = |tag: u32, tokens: &[u32]| {
        let key = ColdCacheKey::chain(
            ColdGroup::DFlash2State,
            fp,
            None,
            tokens,
            &[],
            tag as u64,
            0,
        );
        DiskCopy::new(key, 1024, true, 0, false)
    };

    let mut store = NemoChonkStateStore::new(32);

    // Populate many disk-only adopted entries with huge `lineage_bytes` (~400 KB) so
    // `store.bytes().state_bytes` far exceeds our small test RAM cap.
    for i in 0..20u32 {
        let toks = vec![500 + i; 4096];
        let _ = store
            .adopt_disk(
                Lineage::text(&toks, 0),
                1000,
                StateClass::Ordinary,
                make_disk(i, &toks),
                1,
            )
            .expect("adopt disk");
    }
    assert_eq!(
        ram_resident_state_bytes(&store),
        0,
        "disk-only adopted entries must contribute 0 bytes to ram_resident_state_bytes"
    );
    assert!(
        store.bytes().state_bytes > 100_000,
        "expected substantial disk-only lineage_bytes in store.bytes()"
    );

    // Insert 4 RAM entries (1000 bytes each = 4000 bytes total RAM):
    // 1. Checkpoint (tier 0)
    let ckpt_toks = vec![10u32; 64];
    let ckpt_id = store
        .insert(
            Lineage::text(&ckpt_toks, 0),
            make_state(64, 1000),
            StateClass::Checkpoint,
        )
        .expect("insert ckpt")
        .id;

    // 2. Superseded Ordinary (tier 1): prefix [20; 64] superseded by child [20; 128]
    let sup_parent_toks = vec![20u32; 64];
    let sup_id = store
        .insert(
            Lineage::text(&sup_parent_toks, 0),
            make_state(64, 1000),
            StateClass::Ordinary,
        )
        .expect("insert superseded parent")
        .id;
    let sup_child_toks = vec![20u32; 128];
    let persisted_head_id = store
        .insert(
            Lineage::text(&sup_child_toks, 0),
            make_state(128, 1000),
            StateClass::Ordinary,
        )
        .expect("insert persisted head")
        .id;
    // Mark child as persisted on disk (tier 2).
    assert!(store.set_disk(persisted_head_id, Some(make_disk(999, &sup_child_toks))));
    assert!(
        store.superseded(sup_id),
        "parent ordinary state must be superseded by deeper child"
    );
    assert!(
        !store.superseded(persisted_head_id),
        "child head must not be superseded"
    );

    // 3. Unpersisted active Ordinary head (tier 3)
    let unpersisted_toks = vec![30u32; 64];
    let unpersisted_head_id = store
        .insert(
            Lineage::text(&unpersisted_toks, 0),
            make_state(64, 1000),
            StateClass::Ordinary,
        )
        .expect("insert unpersisted head")
        .id;

    assert_eq!(ram_resident_state_bytes(&store), 4000);

    // With cap == 4000, ZERO RAM entries may be evicted even though `store.bytes().state_bytes > 100_000`!
    trim_state_store_ram(&mut store, 4000, None);
    assert_eq!(ram_resident_state_bytes(&store), 4000);
    assert!(store.get(ckpt_id).and_then(|e| e.ram()).is_some());

    // Cap == 3000: must evict tier 0 (Checkpoint) FIRST.
    trim_state_store_ram(&mut store, 3000, None);
    assert_eq!(ram_resident_state_bytes(&store), 3000);
    assert!(
        store.get(ckpt_id).is_none(),
        "checkpoint must be evicted first"
    );
    assert!(store.get(sup_id).and_then(|e| e.ram()).is_some());

    // Cap == 2000: must evict tier 1 (Superseded Ordinary) SECOND.
    trim_state_store_ram(&mut store, 2000, None);
    assert_eq!(ram_resident_state_bytes(&store), 2000);
    assert!(
        store.get(sup_id).is_none(),
        "superseded ordinary entry must be evicted second"
    );
    assert!(store.get(persisted_head_id).and_then(|e| e.ram()).is_some());
    assert!(
        store
            .get(unpersisted_head_id)
            .and_then(|e| e.ram())
            .is_some()
    );

    // Cap == 1000: must demote tier 2 (Persisted head via `drop_ram`, keeping disk copy!)
    // BEFORE touching tier 3 (Unpersisted active head).
    trim_state_store_ram(&mut store, 1000, None);
    assert_eq!(ram_resident_state_bytes(&store), 1000);
    let persisted_entry = store
        .get(persisted_head_id)
        .expect("persisted head entry must remain for disk");
    assert!(
        persisted_entry.ram().is_none() && persisted_entry.disk().is_some(),
        "persisted head must drop RAM while retaining its disk copy"
    );
    assert!(
        store
            .get(unpersisted_head_id)
            .and_then(|e| e.ram())
            .is_some(),
        "unpersisted active head must survive as last resort"
    );

    // Protecting `unpersisted_head_id` keeps it even at cap == 0.
    trim_state_store_ram(&mut store, 0, Some(unpersisted_head_id));
    assert_eq!(ram_resident_state_bytes(&store), 1000);
    // Without protection, cap == 0 evicts the last unpersisted head.
    trim_state_store_ram(&mut store, 0, None);
    assert_eq!(ram_resident_state_bytes(&store), 0);
}

// ============================================================================
// Test 31: Partial KV Tail Eviction Steps Down to Deepest Intact Shallower RAM State
// ============================================================================

#[tokio::test]
async fn test_31_partial_kv_eviction_steps_down_to_shallower_ram_state() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);

    let ckpt = TempDirGuard(unique_temp_dir("t31_partial_kv_stepdown"));
    write_synthetic_checkpoint(
        &ckpt.0,
        3131,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: false,
        },
    );
    let opts = no_disk_opts();
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let stream = Stream::default(DeviceType::Gpu);

    let tokens: Vec<u32> = (0..160)
        .map(|i| 100 + b'a' as u32 + ((i * 7 + 11) % 26) as u32)
        .collect();

    // 1. Cold prefill with static breakpoints at 64 and 128 so both RAM states exist
    //    alongside all 4 KV blocks (0..128) in the prefix cache.
    inner.activate_paged_seq(1).expect("activate seq 1");
    inner.set_seq_prefix_breakpoints(1, tokens.len() as u32, &[64, 128]);
    let ScheduledPrefixAdmission::Ready(cold_prefix) = inner
        .prepare_scheduled_prefix(1, &tokens, &[], true, 0, 32)
        .expect("prepare cold");
    let cold_logits = inner
        .run_scheduled_prefill_slice(1, &tokens, &cold_prefix, 0, tokens.len(), stream, true)
        .expect("cold prefill")
        .expect("cold logits");
    let cold_logits_vec = cold_logits.to_float32_vec().expect("cold f32");
    inner.finalize_paged_turn(false, 0);

    // 2. Simulate partial KV tail eviction: lookup finds state at depth 128, but
    //    adapter only restores 96 tokens (< 128). `prime_prefix_state_for` MUST step
    //    down to the deepest intact shallower RAM state (depth 64) instead of 0!
    inner.activate_paged_seq(2).expect("activate seq 2");
    inner.set_force_partial_kv_cap_for_test(Some(96));
    let ScheduledPrefixAdmission::Ready(stepped_prefix) = inner
        .prepare_scheduled_prefix(2, &tokens, &[], true, 0, 32)
        .expect("prepare stepped");
    assert_eq!(
        stepped_prefix.effective_cached_prefix_len(),
        64,
        "partial KV hit (96 < 128) must step down to intact RAM state at 64, not reset to 0"
    );
    assert_eq!(stepped_prefix.prefix_match_source(), Some("ram_state"));
    assert_eq!(inner.seq_recurrent_len_for_test(2), Some(64));

    // Prefill the remaining suffix [64..160) and verify logits match cold prefill!
    let stepped_logits = inner
        .run_scheduled_prefill_slice(2, &tokens, &stepped_prefix, 64, tokens.len(), stream, true)
        .expect("stepped suffix prefill")
        .expect("stepped logits");
    let stepped_logits_vec = stepped_logits.to_float32_vec().expect("stepped f32");
    let max_diff = cold_logits_vec
        .iter()
        .zip(&stepped_logits_vec)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 5e-2,
        "stepped-down partial KV prefix logits diverged from cold prefill: max_diff={max_diff}"
    );
    inner.release_scheduled_cache(2).expect("release seq 2");

    // 3. When partial KV hit is 32 (< shallowest RAM state at 64), cleanly fall back to 0.
    inner.activate_paged_seq(3).expect("activate seq 3");
    inner.set_force_partial_kv_cap_for_test(Some(32));
    let ScheduledPrefixAdmission::Ready(miss_prefix) = inner
        .prepare_scheduled_prefix(3, &tokens, &[], true, 0, 32)
        .expect("prepare fallback 0");
    assert_eq!(miss_prefix.effective_cached_prefix_len(), 0);
    assert_eq!(miss_prefix.prefix_match_source(), Some("none"));
    assert_eq!(inner.seq_recurrent_len_for_test(3), Some(0));
    inner.release_scheduled_cache(3).expect("release seq 3");
}

// ============================================================================
// Test 32: Block-Weighted Prefill Pass Estimator & Wave 1 Scheduler Config
// ============================================================================

#[tokio::test]
async fn test_32_block_weighted_prefill_pass_estimator_and_scheduler_config() {
    let make_spec = |idx: usize, mixer: MixerKind, ffn: FfnKind| BlockSpec {
        block_idx: idx,
        mixer,
        ffn,
        mixer_sublayer: idx * 2,
        ffn_sublayer: (!matches!(ffn, FfnKind::None)).then_some(idx * 2 + 1),
        gdp_layer_idx: matches!(mixer, MixerKind::Gdp).then_some(idx),
        dsa_layer_idx: matches!(mixer, MixerKind::Dsa).then_some(idx),
        dsa_mode: if matches!(mixer, MixerKind::Dsa) {
            DsaMode::Full
        } else {
            DsaMode::Off
        },
    };

    let spec_m = make_spec(0, MixerKind::Gdp, FfnKind::None);
    let spec_m_dense = make_spec(1, MixerKind::Gdp, FfnKind::Dense);
    let spec_me = make_spec(2, MixerKind::Gdp, FfnKind::Moe);
    let spec_dsa_e = make_spec(3, MixerKind::Dsa, FfnKind::Moe);

    // 1. Exact relative weights across all 4 block types.
    assert!((prefill_block_weight(&spec_m, 16_000) - 0.4).abs() < 1e-12);
    assert!((prefill_block_weight(&spec_m_dense, 16_000) - 0.7).abs() < 1e-12);
    assert!((prefill_block_weight(&spec_me, 16_000) - 1.0).abs() < 1e-12);
    assert!((prefill_block_weight(&spec_dsa_e, 16_000) - (1.3 + 0.02 * 16.0)).abs() < 1e-12);
    assert!(
        prefill_block_weight(&spec_dsa_e, 64_000) > prefill_block_weight(&spec_dsa_e, 2_000),
        "*E block weight must grow with context length"
    );

    // 2. Weighted EMA normalizes by weighted units (not raw block count).
    let w_light = 4.0 * 0.4; // 4 M blocks = 1.6 weighted units
    let rate_light =
        update_prefill_rate_ema_weighted(None, 4, w_light, 2048, 32.0).expect("valid weighted EMA");
    assert!((rate_light - (32.0 / (w_light * 2048.0))).abs() < 1e-12);

    // 3. For the same 150 ms budget and rate, `M` windows pack significantly more blocks
    //    than `ME`, which packs more than `*E`, and `*E` shrinks at long context (64K vs 2K).
    let rate = 0.01; // 20.48 ms per 1.0-weight block at T=2048 -> ~7.32 weighted units in 150 ms
    let run_m = vec![spec_m; 20];
    let run_me = vec![spec_me; 20];
    let run_dsa_e = vec![spec_dsa_e; 20];

    let max_m =
        compute_prefill_pass_max_blocks_weighted(Some(150.0), 0.0, Some(rate), &run_m, 2_000, 2048);
    let max_me = compute_prefill_pass_max_blocks_weighted(
        Some(150.0),
        0.0,
        Some(rate),
        &run_me,
        2_000,
        2048,
    );
    let max_dsa_2k = compute_prefill_pass_max_blocks_weighted(
        Some(150.0),
        0.0,
        Some(rate),
        &run_dsa_e,
        2_000,
        2048,
    );
    let max_dsa_64k = compute_prefill_pass_max_blocks_weighted(
        Some(150.0),
        0.0,
        Some(rate),
        &run_dsa_e,
        64_000,
        2048,
    );

    assert_eq!(
        max_m, 16,
        "M (0.4x) should pack up to the 16-block cap in 150ms"
    );
    assert_eq!(max_me, 7, "ME (1.0x) should pack ~7 blocks in 150ms");
    assert!(
        max_dsa_2k < max_me,
        "*E at 2K ({max_dsa_2k}) must pack fewer blocks than ME ({max_me})"
    );
    assert!(
        max_dsa_64k < max_dsa_2k,
        "*E at 64K ({max_dsa_64k}) must pack fewer blocks than *E at 2K ({max_dsa_2k})"
    );

    // 4. Verify Round 2 scheduler config overrides on `NemoChonkInner`.
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t32_sched_cfg"));
    write_synthetic_checkpoint(
        &ckpt.0,
        3232,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: false,
        },
    );
    let opts = no_disk_opts();
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let expected_pass_ms = if mlx_core::accelerator::cuda_ops_available() {
        160
    } else {
        55
    };
    assert_eq!(inner.measured_prefill_pass_ms(), expected_pass_ms);
    let cut = inner.measured_prefill_cut().expect("measured_prefill_cut");
    assert!((cut.decode_share - 0.45).abs() < 1e-12);
    assert!((inner.measured_decode_share_per_extra_lane() - 0.20).abs() < 1e-12);
    assert!(inner.scheduler_whole_prompt_prefill(16_384, 0));
    inner.scheduled_turn_opened(1);
    assert!(inner.scheduler_whole_prompt_prefill(16_384, 0));
    inner.scheduled_turn_opened(2);
    assert!(!inner.scheduler_whole_prompt_prefill(16_384, 0));
    inner.scheduled_turn_closed(2);
    inner.scheduled_turn_closed(1);
}

#[tokio::test]
async fn rolling_decode_checkpoint_eval_failure_propagates_and_rolls_back_ar_and_mtp() {
    let _guard = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("rolling_ckpt_eval_err"));
    write_synthetic_checkpoint(
        &ckpt.0,
        2424,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = no_disk_opts();
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let mut inner_ref =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner_ref");
    // Shorten the rolling checkpoint stride to 1 block (32 tokens) so both AR and
    // MTP paths hit a rolling checkpoint at row 64 (prompt 32 + 32 generated).
    inner.set_force_rolling_checkpoint_stride_for_test(Some(32));

    let argmax_row = |logits: &MxArray, row: i64, vocab: usize| -> u32 {
        let vals = logits
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let start = (row as usize) * vocab;
        vals[start..start + vocab]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };

    let p0: Vec<u32> = (0..32)
        .map(|i| 100 + b'a' as u32 + (i % 16) as u32)
        .collect();
    let p1: Vec<u32> = (0..32)
        .map(|i| 100 + b'k' as u32 + (i % 14) as u32)
        .collect();
    let stream = Stream::default(DeviceType::Gpu);
    let vocab = SYNTHETIC_VOCAB_SIZE;

    let prefill = |eng: &mut NemoChonkInner, seq_id: u32, prompt: &[u32]| -> u32 {
        eng.activate_paged_seq(seq_id).unwrap();
        let prefix = match eng
            .prepare_scheduled_prefix(seq_id, prompt, &[], true, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("unexpected pending restore"),
        };
        let logits = eng
            .run_scheduled_prefill_slice(seq_id, prompt, &prefix, 0, prompt.len(), stream, true)
            .unwrap()
            .expect("prefill logits");
        argmax_row(&logits, 0, vocab)
    };

    // Part A: AR batched decode rolling checkpoint eval failure must propagate
    // Err, restore pending pool writes, roll back KV tokens, and avoid installing
    // partial `seq_recurrent` or `seq_boundary_candidate` state.
    let mut tok0 = prefill(&mut inner, 1, &p0);
    let mut tok0_ref = prefill(&mut inner_ref, 1, &p0);
    assert_eq!(tok0, tok0_ref);
    assert_eq!(inner.seq_published_row_for_test(1), Some(0));

    for _ in 0..31 {
        let logits = inner
            .run_paged_decode_step_batched(&[(1, tok0)])
            .expect("ar step before boundary");
        let ref_logits = inner_ref
            .run_paged_decode_step_batched(&[(1, tok0_ref)])
            .expect("ref ar step before boundary");
        tok0 = argmax_row(&logits, 0, vocab);
        tok0_ref = argmax_row(&ref_logits, 0, vocab);
        assert_eq!(tok0, tok0_ref);
    }
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(1),
        Some(63)
    );
    assert_eq!(inner.seq_recurrent_len_for_test(1), Some(63));

    // Next decode token crosses row 64 (prompt 32 + stride 32): inject GPU eval failure.
    inner.fail_next_rolling_checkpoint_eval_for_test("injected_gpu_oom_ar".to_string());
    let err = inner
        .run_paged_decode_step_batched(&[(1, tok0)])
        .err()
        .expect("AR decode step must propagate rolling checkpoint eval failure");
    assert!(
        err.reason.contains("injected_gpu_oom_ar"),
        "unexpected error: {}",
        err.reason
    );
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(1),
        Some(63),
        "AR KV cursor must be rolled back to 63 on checkpoint eval failure"
    );
    assert_eq!(
        inner.seq_recurrent_len_for_test(1),
        Some(63),
        "AR recurrent state must remain at 63 on checkpoint eval failure"
    );
    assert_ne!(
        inner.seq_boundary_candidate_row_for_test(1),
        Some(64),
        "failed boundary candidate at row 64 must not be installed"
    );
    assert_eq!(
        inner.seq_published_row_for_test(1),
        Some(0),
        "failed rolling checkpoint at row 64 must not be published"
    );

    // Retry the exact same step without failure injection -> must succeed, publish 64,
    // and match serial reference bit-for-bit!
    let retry_logits = inner
        .run_paged_decode_step_batched(&[(1, tok0)])
        .expect("AR retry at row 64 must succeed");
    let ref_logits = inner_ref
        .run_paged_decode_step_batched(&[(1, tok0_ref)])
        .expect("ref AR step at row 64");
    assert_eq!(
        argmax_row(&retry_logits, 0, vocab),
        argmax_row(&ref_logits, 0, vocab),
        "AR retry after checkpoint rollback diverged from serial reference"
    );
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(1),
        Some(64)
    );
    assert_eq!(inner.seq_recurrent_len_for_test(1), Some(64));
    assert_eq!(inner.seq_published_row_for_test(1), Some(64));

    // Part B: MTP scheduled verify commit crossing row 64 (62 -> 65 with keep=3)
    // must propagate Err, roll back all verify_len KV slots, and leave recurrent /
    // boundary / published state untouched at the pre-verify frontier (62).
    let mut tok1 = prefill(&mut inner, 2, &p1);
    for _ in 0..30 {
        let logits = inner
            .run_paged_decode_step_batched(&[(2, tok1)])
            .expect("seq 2 advance to 62");
        tok1 = argmax_row(&logits, 0, vocab);
    }
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(2),
        Some(62)
    );
    assert_eq!(inner.seq_recurrent_len_for_test(2), Some(62));
    assert_eq!(inner.seq_published_row_for_test(2), Some(0));

    let verify_rows = vec![ScheduledVerifyRow {
        seq_id: 2,
        first_position: 62,
        tokens: vec![tok1, tok1, tok1],
        speculative: false,
    }];
    let verify_logits = inner
        .run_scheduled_verify(&verify_rows)
        .expect("run_scheduled_verify");
    let _ = verify_logits.to_float32_vec().expect("eval verify logits");

    inner.fail_next_rolling_checkpoint_eval_for_test("injected_gpu_oom_mtp".to_string());
    let commit_results = inner
        .commit_scheduled_verify(&[ScheduledVerifyCommit { seq_id: 2, keep: 3 }])
        .expect("commit_scheduled_verify outer result");
    assert_eq!(commit_results.len(), 1);
    let lane_err = commit_results[0]
        .as_ref()
        .expect_err("verify commit lane must propagate rolling checkpoint eval failure");
    assert!(
        lane_err.reason.contains("injected_gpu_oom_mtp"),
        "unexpected MTP lane error: {}",
        lane_err.reason
    );
    assert_eq!(
        inner.paged_adapter().unwrap().current_token_count_for(2),
        Some(62),
        "MTP KV cursor must roll back all verify_len slots to 62 on checkpoint eval failure"
    );
    assert_eq!(
        inner.seq_recurrent_len_for_test(2),
        Some(62),
        "MTP recurrent state must remain at 62 on checkpoint eval failure"
    );
    assert_ne!(
        inner.seq_boundary_candidate_row_for_test(2),
        Some(64),
        "MTP failed boundary candidate at row 64 must not be installed"
    );
    assert_eq!(
        inner.seq_published_row_for_test(2),
        Some(0),
        "MTP failed rolling checkpoint at row 64 must not be published"
    );
}

// ============================================================================
// Test 33: Double-Buffered Multi-Window Solo Prefill Parity (>4096 tokens)
// ============================================================================

#[tokio::test]
async fn test_33_double_buffered_multi_window_solo_prefill_parity() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t33_double_buf_prefill"));
    write_synthetic_checkpoint(
        &ckpt.0,
        3333,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: false,
        },
    );
    // Raise synthetic checkpoint context window to 8192 so a 4,608-token solo
    // prompt exercises 3 full double-buffered windows: [0..2048], [2048..4096], [4096..4608].
    let params_path = ckpt.0.join("params.json");
    let raw_params = std::fs::read_to_string(&params_path).expect("read params.json");
    let patched_params = raw_params.replace(
        "\"max_position_embeddings\": 4096",
        "\"max_position_embeddings\": 8192",
    );
    assert_ne!(
        raw_params, patched_params,
        "expected max_position_embeddings patch"
    );
    std::fs::write(&params_path, patched_params).expect("write patched params.json");

    let mut opts = no_disk_bf16_opts();
    opts.max_context_tokens = Some(8192);

    // Deterministic 4,608-token prompt (> 2 * PREFILL_CHUNK_TOKENS = 4096).
    let prompt: Vec<u32> = (0..4608usize)
        .map(|i| 100 + ((i * 17 + 5) % 80) as u32)
        .collect();
    let stream = Stream::generation();

    // 1. Paged solo multi-window prefill (double-buffered depth-1 async pipeline).
    let mut inner_paged =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load paged inner");
    inner_paged.scheduled_turn_opened(1);
    inner_paged.activate_paged_seq(1).expect("activate seq 1");
    let prefix = match inner_paged
        .prepare_scheduled_prefix(1, &prompt, &[], true, 0, 32)
        .expect("prepare prefix")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let paged_logits = match inner_paged
        .run_scheduled_prefill_pass(1, &prompt, &prefix, 0, prompt.len(), stream, true, None)
        .expect("solo multi-window prefill")
    {
        ScheduledPrefillPass::Done(Some(l)) => l,
        _ => panic!("expected Done(Some(logits))"),
    };
    let chunks = inner_paged.take_recorded_prefill_chunks_for_test();
    assert!(
        chunks.len() >= 3,
        "4,608-token solo prefill must span >= 3 windows (2048 + 2048 + tail), got {chunks:?}"
    );
    assert_eq!(chunks.first().copied(), Some((0, 2048)));
    assert_eq!(chunks.last().map(|&(_, e)| e), Some(prompt.len()));

    // 2. Reference flat prefill on an identical fresh instance.
    let mut inner_flat =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load flat inner");
    let flat_logits = ChatBackend::prefill(&mut inner_flat, &prompt, stream).expect("flat prefill");

    let paged_vals = paged_logits.to_float32().expect("paged logits f32");
    let flat_vals = flat_logits.to_float32().expect("flat logits f32");
    assert_eq!(paged_vals.len(), flat_vals.len());
    let max_diff = paged_vals
        .iter()
        .zip(flat_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff <= 1e-4,
        "double-buffered multi-window solo prefill logits must match flat prefill (max_diff={max_diff})"
    );
    let paged_argmax = paged_vals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i);
    let flat_argmax = flat_vals
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i);
    assert_eq!(
        paged_argmax, flat_argmax,
        "greedy argmax after 3-window double-buffered solo prefill must match flat"
    );

    // 3. Also verify multi-window prefill with `reuse_cache = false` (no pending publishes path).
    inner_paged.scheduled_turn_closed(1);
    inner_paged
        .release_scheduled_cache(1)
        .expect("release seq 1");
    inner_paged.scheduled_turn_opened(2);
    inner_paged.activate_paged_seq(2).expect("activate seq 2");
    let prefix_nocache = match inner_paged
        .prepare_scheduled_prefix(2, &prompt, &[], false, 0, 32)
        .expect("prepare nocache prefix")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let nocache_logits = match inner_paged
        .run_scheduled_prefill_pass(
            2,
            &prompt,
            &prefix_nocache,
            0,
            prompt.len(),
            stream,
            true,
            None,
        )
        .expect("nocache multi-window prefill")
    {
        ScheduledPrefillPass::Done(Some(l)) => l,
        _ => panic!("expected Done(Some(logits))"),
    };
    let nocache_vals = nocache_logits.to_float32().expect("nocache logits f32");
    let max_diff_nc = nocache_vals
        .iter()
        .zip(paged_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        max_diff_nc, 0.0,
        "reuse_cache=false double-buffered multi-window prefill must be bit-exact vs reuse_cache=true"
    );
    inner_paged.scheduled_turn_closed(2);
    inner_paged
        .release_scheduled_cache(2)
        .expect("release seq 2");

    // 4. Verify paged `int8` double-buffered multi-window solo prefill bit-exact parity
    //    against both `reuse_cache = false` and single-pass (`budget_ms = Some(...)`) execution.
    let mut int8_opts = no_disk_opts();
    int8_opts.kv_format = Some("int8".to_string());
    int8_opts.max_context_tokens = Some(8192);
    let mut inner_int8 =
        NemoChonkInner::load_from_dir(&ckpt.0, Some(&int8_opts)).expect("load paged int8 inner");
    assert_eq!(inner_int8.context_limits().kv_format, "int8");

    inner_int8.scheduled_turn_opened(1);
    inner_int8
        .activate_paged_seq(1)
        .expect("activate int8 seq 1");
    let int8_prefix = match inner_int8
        .prepare_scheduled_prefix(1, &prompt, &[], true, 0, 32)
        .expect("prepare int8 prefix")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let int8_logits = match inner_int8
        .run_scheduled_prefill_pass(
            1,
            &prompt,
            &int8_prefix,
            0,
            prompt.len(),
            stream,
            true,
            None,
        )
        .expect("int8 solo multi-window prefill")
    {
        ScheduledPrefillPass::Done(Some(l)) => l,
        _ => panic!("expected Done(Some(logits))"),
    };
    let int8_chunks = inner_int8.take_recorded_prefill_chunks_for_test();
    assert!(
        int8_chunks.len() >= 3,
        "4,608-token int8 solo prefill must span >= 3 windows, got {int8_chunks:?}"
    );
    assert_eq!(int8_chunks.first().copied(), Some((0, 2048)));
    assert_eq!(int8_chunks.last().map(|&(_, e)| e), Some(prompt.len()));
    let int8_vals = int8_logits.to_float32().expect("int8 logits f32");
    assert!(
        !int8_vals.is_empty() && int8_vals.iter().all(|v| v.is_finite()),
        "int8 multi-window prefill produced non-finite logits"
    );
    inner_int8.scheduled_turn_closed(1);
    inner_int8
        .release_scheduled_cache(1)
        .expect("release int8 seq 1");

    // (a) `reuse_cache = false` (no pending publishes path) must be bit-exact vs `reuse_cache = true`.
    inner_int8.scheduled_turn_opened(2);
    inner_int8
        .activate_paged_seq(2)
        .expect("activate int8 seq 2");
    let int8_prefix_nc = match inner_int8
        .prepare_scheduled_prefix(2, &prompt, &[], false, 0, 32)
        .expect("prepare int8 nocache prefix")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let int8_nc_logits = match inner_int8
        .run_scheduled_prefill_pass(
            2,
            &prompt,
            &int8_prefix_nc,
            0,
            prompt.len(),
            stream,
            true,
            None,
        )
        .expect("int8 nocache multi-window prefill")
    {
        ScheduledPrefillPass::Done(Some(l)) => l,
        _ => panic!("expected Done(Some(logits))"),
    };
    let int8_nc_vals = int8_nc_logits
        .to_float32()
        .expect("int8 nocache logits f32");
    let int8_diff_nc = int8_nc_vals
        .iter()
        .zip(int8_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        int8_diff_nc, 0.0,
        "int8 reuse_cache=false double-buffered multi-window prefill must be bit-exact vs reuse_cache=true"
    );
    inner_int8.scheduled_turn_closed(2);
    inner_int8
        .release_scheduled_cache(2)
        .expect("release int8 seq 2");

    // (b) Non-double-buffered single-pass loop (`budget_ms = Some(60_000.0)`) must also be bit-exact.
    inner_int8.scheduled_turn_opened(3);
    inner_int8
        .activate_paged_seq(3)
        .expect("activate int8 seq 3");
    let int8_prefix_sp = match inner_int8
        .prepare_scheduled_prefix(3, &prompt, &[], false, 0, 32)
        .expect("prepare int8 single-pass prefix")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let int8_sp_logits = loop {
        match inner_int8
            .run_scheduled_prefill_pass(
                3,
                &prompt,
                &int8_prefix_sp,
                0,
                prompt.len(),
                stream,
                true,
                Some(60_000.0),
            )
            .expect("int8 single-pass prefill")
        {
            ScheduledPrefillPass::Done(Some(l)) => break l,
            ScheduledPrefillPass::Paused => continue,
            ScheduledPrefillPass::Done(None) => panic!("expected logits on Done"),
        }
    };
    let int8_sp_vals = int8_sp_logits
        .to_float32()
        .expect("int8 single-pass logits f32");
    let int8_diff_sp = int8_sp_vals
        .iter()
        .zip(int8_vals.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        int8_diff_sp, 0.0,
        "int8 double-buffered multi-window prefill must be bit-exact vs single-pass prefill"
    );
    inner_int8.scheduled_turn_closed(3);
    inner_int8
        .release_scheduled_cache(3)
        .expect("release int8 seq 3");
}

// ============================================================================
// Test 34: Periodic Non-Blocking SSD Flush Staleness Valve Under Multi-Agent Burst
// ============================================================================

#[tokio::test]
async fn test_34_periodic_deferred_ssd_flush_staleness_valve() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t34_ssd_stale_valve"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t34_ssd_stale_valve_disk"));
    write_synthetic_checkpoint(
        &ckpt.0,
        3434,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = NemoChonkLoadOptions {
        kv_format: Some("bf16".to_string()),
        cache_disk: Some((64u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    inner.set_live_metal_disk_deferral_for_test(true);
    // Use a fast deterministic 40 ms staleness threshold for the unit test.
    inner.set_deferred_disk_stale_interval_for_test(Some(Duration::from_millis(40)));

    let make_prompt = |seed: u32, len: usize| -> Vec<u32> {
        (0..len)
            .map(|i| 100 + ((i as u32 * 13 + seed * 29) % 70))
            .collect()
    };
    let stream = Stream::generation();

    // Open a long-lived peer (seq 1) that stays open across the entire multi-agent burst.
    let p_peer = make_prompt(1, 112);
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).expect("activate peer 1");
    let pref_1 = match inner
        .prepare_scheduled_prefix(1, &p_peer, &[], true, 0, 32)
        .expect("prepare 1")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(1, &p_peer, &pref_1, 0, p_peer.len(), stream, true)
        .expect("prefill 1");

    // 1. First turn completion (seq 2) while peer 1 is open: defers SSD flush & starts timer.
    let p2 = make_prompt(2, 112);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).expect("activate 2");
    let pref_2 = match inner
        .prepare_scheduled_prefix(2, &p2, &[], true, 0, 32)
        .expect("prepare 2")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(2, &p2, &pref_2, 0, p2.len(), stream, true)
        .expect("prefill 2");
    inner.scheduled_turn_closed(2);
    inner.activate_paged_seq(2).expect("activate 2 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);

    assert_eq!(inner.open_turns_len_for_test(), 1);
    assert!(inner.disk_flush_deferred_for_test());
    assert!(inner.first_deferred_disk_at_is_some_for_test());
    let step_runs_after_first = inner.disk_step_runs_for_test();
    assert_eq!(
        step_runs_after_first, 0,
        "initial peer completion must defer without stepping disk"
    );

    // 2. Wait past the 40 ms staleness threshold, BUT keep a contended prefill run paused
    //    on seq 5 (`!prefill_runs.is_empty()`): staleness valve must NOT fire while a
    //    contended prefill is in flight!
    std::thread::sleep(Duration::from_millis(55));
    let p_paused = make_prompt(5, 320);
    inner.scheduled_turn_opened(5);
    inner.activate_paged_seq(5).expect("activate 5");
    let pref_5 = match inner
        .prepare_scheduled_prefix(5, &p_paused, &[], true, 0, 32)
        .expect("prepare 5")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let pass_res = inner
        .run_scheduled_prefill_pass(
            5,
            &p_paused,
            &pref_5,
            0,
            p_paused.len(),
            stream,
            true,
            Some(0.001),
        )
        .expect("paused pass for seq 5");
    assert!(
        matches!(pass_res, ScheduledPrefillPass::Paused),
        "expected seq 5 to pause mid-prefill"
    );

    let p3 = make_prompt(3, 112);
    inner.scheduled_turn_opened(3);
    inner.activate_paged_seq(3).expect("activate 3");
    let pref_3 = match inner
        .prepare_scheduled_prefix(3, &p3, &[], true, 0, 32)
        .expect("prepare 3")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(3, &p3, &pref_3, 0, p3.len(), stream, true)
        .expect("prefill 3");
    inner.scheduled_turn_closed(3);
    inner.activate_paged_seq(3).expect("activate 3 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);

    assert_eq!(
        inner.disk_step_runs_for_test(),
        0,
        "staleness valve must stay deferred while another peer has a paused prefill_run in flight"
    );
    assert!(inner.disk_flush_deferred_for_test());

    // 3. Finish/close paused prefill seq 5 (`prefill_runs` now empty), keep peer 1 open,
    //    and complete seq 4: now `disk_flush_deferred` is stale AND `prefill_runs.is_empty()`,
    //    so completion must run ONE bounded `StepNow` and reset the deferral timer!
    inner.scheduled_turn_closed(5);
    inner.release_scheduled_cache(5).expect("release seq 5");
    assert_eq!(inner.open_turns_len_for_test(), 1);

    let p4 = make_prompt(4, 112);
    inner.scheduled_turn_opened(4);
    inner.activate_paged_seq(4).expect("activate 4");
    let pref_4 = match inner
        .prepare_scheduled_prefix(4, &p4, &[], true, 0, 32)
        .expect("prepare 4")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(4, &p4, &pref_4, 0, p4.len(), stream, true)
        .expect("prefill 4");
    inner.scheduled_turn_closed(4);
    inner.activate_paged_seq(4).expect("activate 4 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);

    assert_eq!(
        inner.open_turns_len_for_test(),
        1,
        "peer 1 must still remain open"
    );
    assert_eq!(
        inner.disk_step_runs_for_test(),
        1,
        "staleness valve must run ONE StepNow when deferred >= interval and prefill_runs is empty"
    );
    assert!(
        !inner.disk_flush_deferred_for_test(),
        "staleness valve StepNow must clear disk_flush_deferred"
    );
    assert!(
        !inner.first_deferred_disk_at_is_some_for_test(),
        "staleness valve StepNow must reset first_deferred_disk_at"
    );

    // 4. Subsequent turn completion immediately after (< 40 ms) defers again cleanly.
    let p6 = make_prompt(6, 112);
    inner.scheduled_turn_opened(6);
    inner.activate_paged_seq(6).expect("activate 6");
    let pref_6 = match inner
        .prepare_scheduled_prefix(6, &p6, &[], true, 0, 32)
        .expect("prepare 6")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(6, &p6, &pref_6, 0, p6.len(), stream, true)
        .expect("prefill 6");
    inner.scheduled_turn_closed(6);
    inner.activate_paged_seq(6).expect("activate 6 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);

    assert_eq!(
        inner.disk_step_runs_for_test(),
        1,
        "fresh turn completion right after staleness flush must defer again"
    );
    assert!(inner.disk_flush_deferred_for_test());
    assert!(inner.first_deferred_disk_at_is_some_for_test());

    // Cleanup final open peer.
    inner.scheduled_turn_closed(1);
    inner.activate_paged_seq(1).expect("activate 1 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);
}

// ============================================================================
// Test 35: Regular Scheduler Disk Tick Fires Staleness Valve Without Turn Close
// ============================================================================

#[tokio::test]
async fn test_35_deferred_ssd_staleness_flushes_on_regular_scheduler_disk_tick() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t35_ssd_stale_tick"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t35_ssd_stale_tick_disk"));
    write_synthetic_checkpoint(
        &ckpt.0,
        3535,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = NemoChonkLoadOptions {
        kv_format: Some("bf16".to_string()),
        cache_disk: Some((64u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let telemetry = inner.meta_snapshot().telemetry;
    inner.set_live_metal_disk_deferral_for_test(true);
    inner.set_deferred_disk_stale_interval_for_test(Some(Duration::from_millis(40)));

    let make_prompt = |seed: u32, len: usize| -> Vec<u32> {
        (0..len)
            .map(|i| 100 + ((i as u32 * 13 + seed * 29) % 70))
            .collect()
    };
    let stream = Stream::generation();

    // Open a long-lived decoder peer (seq 1) that stays open for the entire test.
    let p_decoder = make_prompt(1, 112);
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).expect("activate decoder 1");
    let pref_1 = match inner
        .prepare_scheduled_prefix(1, &p_decoder, &[], true, 0, 32)
        .expect("prepare 1")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(1, &p_decoder, &pref_1, 0, p_decoder.len(), stream, true)
        .expect("prefill 1");

    // Complete short peer (seq 2) while decoder 1 stays open -> defers SSD flush.
    let p2 = make_prompt(2, 112);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).expect("activate 2");
    let pref_2 = match inner
        .prepare_scheduled_prefix(2, &p2, &[], true, 0, 32)
        .expect("prepare 2")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(2, &p2, &pref_2, 0, p2.len(), stream, true)
        .expect("prefill 2");
    inner.scheduled_turn_closed(2);
    inner.activate_paged_seq(2).expect("activate 2 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);

    assert_eq!(inner.open_turns_len_for_test(), 1);
    assert!(inner.disk_flush_deferred_for_test());
    assert!(inner.first_deferred_disk_at_is_some_for_test());
    assert_eq!(inner.disk_step_runs_for_test(), 0);

    // 1. Before staleness interval elapses, a regular Tick::Full stays lightweight.
    let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
    assert_eq!(
        inner.disk_step_runs_for_test(),
        0,
        "regular Tick::Full before staleness deadline must stay deferred"
    );

    // 2. Past staleness deadline with a paused prefill_run in flight: must still defer.
    std::thread::sleep(Duration::from_millis(55));
    let p_paused = make_prompt(3, 320);
    inner.scheduled_turn_opened(3);
    inner.activate_paged_seq(3).expect("activate 3");
    let pref_3 = match inner
        .prepare_scheduled_prefix(3, &p_paused, &[], true, 0, 32)
        .expect("prepare 3")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let pass_res = inner
        .run_scheduled_prefill_pass(
            3,
            &p_paused,
            &pref_3,
            0,
            p_paused.len(),
            stream,
            true,
            Some(0.001),
        )
        .expect("paused pass for seq 3");
    assert!(
        matches!(pass_res, ScheduledPrefillPass::Paused),
        "expected seq 3 to pause mid-prefill"
    );

    let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
    assert_eq!(
        inner.disk_step_runs_for_test(),
        0,
        "regular Tick::Full must not fire staleness flush while a paused prefill_run exists"
    );

    // Clear the paused prefill_run (keeping long decoder seq 1 open).
    inner.scheduled_turn_closed(3);
    inner.release_scheduled_cache(3).expect("release seq 3");
    assert_eq!(inner.open_turns_len_for_test(), 1);

    // 3. Tick::Poll stays lightweight even past staleness deadline.
    let _ = inner.tick_state_disk_live_metal_for_test(Tick::Poll);
    assert_eq!(
        inner.disk_step_runs_for_test(),
        0,
        "Tick::Poll must remain landing-only even when deferred flush is stale"
    );

    // 4. Regular scheduler Tick::Full past staleness deadline with prefill_runs empty
    //    flushes ONE bounded step_now WITHOUT needing another turn completion!
    let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
    assert_eq!(
        inner.open_turns_len_for_test(),
        1,
        "long decoder peer 1 must still remain open"
    );
    assert_eq!(
        inner.disk_step_runs_for_test(),
        1,
        "regular Tick::Full past staleness deadline must run ONE bounded step_now"
    );

    // 5. Immediate follow-up Tick::Full (< 40 ms later) must NOT fire a second step_now,
    //    proving first_deferred_disk_at was reset cleanly.
    let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
    assert_eq!(
        inner.disk_step_runs_for_test(),
        1,
        "follow-up Tick::Full right after staleness flush must respect the reset deadline"
    );

    // Wait briefly while polling landings for seq 2's staged checkpoint to land durably
    // on SSD while long decoder seq 1 is STILL open.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while telemetry.durable.load(Ordering::Relaxed) == 0 && std::time::Instant::now() < deadline {
        let _ = inner.tick_state_disk_live_metal_for_test(Tick::Poll);
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        telemetry.durable.load(Ordering::Relaxed) > 0,
        "deferred SSD checkpoint must land durably while long decoder stays open"
    );
    assert_eq!(inner.open_turns_len_for_test(), 1);

    // Cleanup final open decoder.
    inner.scheduled_turn_closed(1);
    inner.activate_paged_seq(1).expect("activate 1 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);
}

// ============================================================================
// Test 36: Double-Buffered Prefill Submission & Boundary Failure Drain Stream
// ============================================================================

#[tokio::test]
async fn test_36_double_buffered_prefill_error_propagates_and_drains_stream() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("t36_double_buf_err_drain"));
    write_synthetic_checkpoint(
        &ckpt.0,
        3636,
        CheckpointMode::Random {
            topk: 64,
            mtp_aligned: false,
            with_vision: false,
        },
    );
    let params_path = ckpt.0.join("params.json");
    let raw_params = std::fs::read_to_string(&params_path).expect("read params.json");
    let patched_params = raw_params.replace(
        "\"max_position_embeddings\": 4096",
        "\"max_position_embeddings\": 8192",
    );
    assert_ne!(raw_params, patched_params);
    std::fs::write(&params_path, patched_params).expect("write patched params.json");

    let mut opts = no_disk_opts();
    opts.max_context_tokens = Some(8192);

    // 4,608-token prompt exercises 3 double-buffered windows: [0..2048], [2048..4096], [4096..4608].
    let prompt: Vec<u32> = (0..4608usize)
        .map(|i| 100 + ((i * 19 + 7) % 80) as u32)
        .collect();
    let stream = Stream::generation();

    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    assert_eq!(inner.prefill_error_stream_drains_for_test(), 0);

    // 1. Finding 1: Native submission failure on async window launch must propagate Err
    //    AND drain the stream before returning.
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).expect("activate seq 1");
    let pref_1 = match inner
        .prepare_scheduled_prefix(1, &prompt, &[], true, 0, 32)
        .expect("prepare 1")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    {
        let _fail = mlx_core::array::fail_native_call_at(
            "nemochonk_prefill_window_async_submit",
            "injected_async_window_submit_err",
        );
        let err = inner
            .run_scheduled_prefill_pass(1, &prompt, &pref_1, 0, prompt.len(), stream, true, None)
            .err()
            .expect("async window submission failure must propagate Err");
        assert!(
            err.reason.contains("injected_async_window_submit_err"),
            "unexpected async submit error: {}",
            err.reason
        );
    }
    assert_eq!(
        inner.prefill_error_stream_drains_for_test(),
        1,
        "async window submission failure must drain stream before returning"
    );
    assert_eq!(
        inner.scheduled_prefix_probe(&prompt, 0),
        0,
        "failed prefill must not publish partial prefix boundaries"
    );
    inner.scheduled_turn_closed(1);
    inner.release_scheduled_cache(1).expect("release seq 1");

    // 2. Finding 2: Post-loop boundary materialization failure while an earlier async window
    //    is still in flight must propagate Err AND drain the stream before returning.
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).expect("activate seq 2");
    let pref_2 = match inner
        .prepare_scheduled_prefix(2, &prompt, &[], true, 0, 32)
        .expect("prepare 2")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    {
        let _fail = mlx_core::array::fail_native_call_at(
            "nemochonk_prefill_slice_publish",
            "injected_boundary_publish_err",
        );
        let err = inner
            .run_scheduled_prefill_pass(2, &prompt, &pref_2, 0, prompt.len(), stream, true, None)
            .err()
            .expect("boundary materialization failure must propagate Err");
        assert!(
            err.reason.contains("injected_boundary_publish_err"),
            "unexpected boundary publish error: {}",
            err.reason
        );
    }
    assert_eq!(
        inner.prefill_error_stream_drains_for_test(),
        2,
        "post-loop boundary materialization failure must drain in-flight stream before returning"
    );
    assert!(
        !inner.prefill_slice_already_synchronized(),
        "failed boundary materialization must not claim prefill_slice_already_synchronized"
    );
    assert_eq!(
        inner.scheduled_prefix_probe(&prompt, 0),
        0,
        "failed boundary materialization must clear pending publishes without publishing"
    );
    inner.scheduled_turn_closed(2);
    inner.release_scheduled_cache(2).expect("release seq 2");

    // 3. Subsequent clean multi-window prefill succeeds after both drained failures.
    inner.scheduled_turn_opened(3);
    inner.activate_paged_seq(3).expect("activate seq 3");
    let pref_3 = match inner
        .prepare_scheduled_prefix(3, &prompt, &[], true, 0, 32)
        .expect("prepare 3")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let logits = match inner
        .run_scheduled_prefill_pass(3, &prompt, &pref_3, 0, prompt.len(), stream, true, None)
        .expect("recovery multi-window prefill")
    {
        ScheduledPrefillPass::Done(Some(l)) => l,
        _ => panic!("expected Done(Some(logits))"),
    };
    let vals = logits.to_float32().expect("recovery logits f32");
    assert!(!vals.is_empty() && vals.iter().all(|v| v.is_finite()));
    assert_eq!(
        inner.prefill_error_stream_drains_for_test(),
        2,
        "successful prefill must not increment error stream drain count"
    );
    inner.scheduled_turn_closed(3);
    inner.release_scheduled_cache(3).expect("release seq 3");
}

// ============================================================================
// Test 37: Default INT8 KV Format Resolution & BF16/INT8 SSD Namespace Isolation
// ============================================================================

#[tokio::test]
async fn test_37_default_int8_kv_format_and_bf16_ssd_namespace_isolation() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);

    // 1. `default_nemochonk_kv_format()` and `resolve_kv_format(...)` unit checks.
    let expected_default = if mlx_core::accelerator::host_has_metal()
        || mlx_core::kernels::nemochonk::cuda_kernels_available()
    {
        KvFormat::Int8
    } else {
        KvFormat::Bf16
    };
    assert_eq!(default_nemochonk_kv_format(), expected_default);
    assert_eq!(
        resolve_kv_format(None).expect("None -> default"),
        expected_default
    );
    assert_eq!(
        resolve_kv_format(Some("")).expect("empty -> default"),
        expected_default
    );
    assert_eq!(
        resolve_kv_format(Some("   ")).expect("whitespace -> default"),
        expected_default
    );
    assert_eq!(
        resolve_kv_format(Some("bf16")).expect("bf16"),
        KvFormat::Bf16
    );
    assert_eq!(
        resolve_kv_format(Some("BF16")).expect("BF16"),
        KvFormat::Bf16
    );
    assert_eq!(
        resolve_kv_format(Some("Bf16")).expect("Bf16"),
        KvFormat::Bf16
    );
    assert_eq!(
        resolve_kv_format(Some("int8")).expect("int8"),
        KvFormat::Int8
    );
    assert_eq!(
        resolve_kv_format(Some("INT8")).expect("INT8"),
        KvFormat::Int8
    );
    assert_eq!(
        resolve_kv_format(Some("Int8")).expect("Int8"),
        KvFormat::Int8
    );
    assert_eq!(
        resolve_kv_format(Some("  Int8  ")).expect("trimmed Int8"),
        KvFormat::Int8
    );
    if mlx_core::kernels::nemochonk::cuda_kernels_available() {
        assert_eq!(
            resolve_kv_format(Some("fp8")).expect("fp8 on CUDA"),
            KvFormat::Fp8
        );
        assert_eq!(
            resolve_kv_format(Some("FP8")).expect("FP8 on CUDA"),
            KvFormat::Fp8
        );
        assert_eq!(
            resolve_kv_format(Some("  Fp8  ")).expect("trimmed Fp8 on CUDA"),
            KvFormat::Fp8
        );
    } else {
        let err_fp8 = resolve_kv_format(Some("fp8")).expect_err("fp8 requires CUDA");
        assert!(
            err_fp8.reason.contains("CUDA"),
            "unexpected error for fp8 off CUDA: {}",
            err_fp8.reason
        );
    }
    let err_fp4 = resolve_kv_format(Some("fp4")).expect_err("fp4 must be rejected");
    assert!(
        err_fp4.reason.contains("unsupported kvFormat"),
        "unexpected error for fp4: {}",
        err_fp4.reason
    );
    let err_nvfp4 = resolve_kv_format(Some("nvfp4")).expect_err("nvfp4 must be rejected");
    assert!(
        err_nvfp4.reason.contains("unsupported kvFormat"),
        "unexpected error for nvfp4: {}",
        err_nvfp4.reason
    );

    // 2. Shared `cache_dir` between `int8` and `bf16` produces distinct SSD namespaces,
    //    zero corruption/collision, and clean bit-exact cold SSD restart for `int8`.
    let ckpt = TempDirGuard(unique_temp_dir("t37_kv_ns_ckpt"));
    let shared_ssd_dir = TempDirGuard(unique_temp_dir("t37_kv_ns_ssd"));
    write_synthetic_checkpoint(
        &ckpt.0,
        3737,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let long_system = "You are NemoChonk namespace test. ".repeat(12);
    let prompt_turn1 = vec![
        msg("system", &long_system),
        msg(
            "user",
            "Verify deterministic SSD namespace isolation across int8 and bf16 KV formats.",
        ),
    ];

    let ssd_opts = |kv_format: Option<&str>| NemoChonkLoadOptions {
        kv_format: kv_format.map(str::to_string),
        cache_disk: Some((256u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(shared_ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };

    // 2a. Explicit `int8` load writes prefix state + int8 KV+scale+index blocks to shared `cache_dir`.
    let (ns_int8, int8_r1) = {
        let model = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(ssd_opts(Some("int8"))),
        )
        .await
        .expect("load int8 instance 1");
        assert_eq!(
            model.context_limits().expect("int8 limits").kv_format,
            "int8"
        );
        assert_eq!(model.state_tier_mode(), "persistent");
        let ns = model.state_tier_namespace().expect("int8 SSD namespace");

        let r1 = model
            .chat_session_start(
                clone_msgs(&prompt_turn1),
                Some(greedy_cfg(16, false, Some("i8_1"))),
            )
            .await
            .expect("int8 instance 1 turn 1");
        assert!(
            r1.prompt_tokens > 64,
            "prompt must be > 64 tokens for SSD persistence, got {}",
            r1.prompt_tokens
        );
        assert!(
            model
                .close_cache(now_ms() + 30_000.0)
                .await
                .expect("close int8 cache"),
            "expected int8 close_cache to flush waiting states"
        );
        model.dispose().await.expect("dispose int8 instance 1");
        (ns, r1)
    };

    // 2b. Explicit `bf16` load on the exact same `cache_dir` gets a distinct namespace and zero collisions.
    let (ns_bf16, bf16_r1) = {
        let model = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(ssd_opts(Some("bf16"))),
        )
        .await
        .expect("load bf16 instance 1");
        assert_eq!(
            model.context_limits().expect("bf16 limits").kv_format,
            "bf16"
        );
        assert_eq!(model.state_tier_mode(), "persistent");
        let ns = model.state_tier_namespace().expect("bf16 SSD namespace");
        assert_ne!(
            ns, ns_int8,
            "bf16 and int8 loads must use distinct SSD namespaces in a shared cache_dir"
        );

        let r1 = model
            .chat_session_start(
                clone_msgs(&prompt_turn1),
                Some(greedy_cfg(16, false, Some("b16_1"))),
            )
            .await
            .expect("bf16 instance 1 turn 1");
        assert_eq!(
            r1.cached_tokens, 0,
            "fresh bf16 load must not hit int8 SSD entries"
        );
        assert_eq!(
            model.cold_cache_stats().corruptions,
            0.0,
            "bf16 load sharing cache_dir with int8 must see 0 corruptions"
        );
        assert!(
            model
                .close_cache(now_ms() + 30_000.0)
                .await
                .expect("close bf16 cache"),
            "expected bf16 close_cache to flush waiting states"
        );
        model.dispose().await.expect("dispose bf16 instance 1");
        (ns, r1)
    };

    // 2c. Cold restart `int8` (using default `None` on Metal so default == explicit `"int8"`
    //     namespace parity is also verified!) restores cleanly with bit-exact output.
    {
        let restart_kv = if default_nemochonk_kv_format() == KvFormat::Int8 {
            None
        } else {
            Some("int8")
        };
        let model = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(ssd_opts(restart_kv)),
        )
        .await
        .expect("load int8 cold restart");
        assert_eq!(
            model
                .context_limits()
                .expect("int8 restart limits")
                .kv_format,
            "int8"
        );
        assert_eq!(
            model.state_tier_namespace().as_deref(),
            Some(ns_int8.as_str()),
            "default int8 restart must match explicit int8 SSD namespace"
        );

        let r2 = model
            .chat_session_start(
                clone_msgs(&prompt_turn1),
                Some(greedy_cfg(16, false, Some("i8_2"))),
            )
            .await
            .expect("int8 cold restart turn 1");
        assert!(
            r2.cached_tokens >= 64,
            "expected int8 cold SSD restore cached_tokens >= 64, got {}",
            r2.cached_tokens
        );
        assert_eq!(
            r2.raw_text, int8_r1.raw_text,
            "int8 cold SSD restart diverged from initial int8 run"
        );
        assert_eq!(r2.num_tokens, int8_r1.num_tokens);
        let stats = model.cold_cache_stats();
        assert!(
            stats.hits > 0.0,
            "expected int8 cold_cache_stats().hits > 0, got {stats:?}"
        );
        assert_eq!(
            stats.corruptions, 0.0,
            "expected 0 corruptions on int8 cold SSD restart, got {stats:?}"
        );
        let _ = model.close_cache(now_ms() + 10_000.0).await;
        model.dispose().await.expect("dispose int8 cold restart");
    }

    // 2d. Cold restart `bf16` against the same shared `cache_dir` also restores cleanly.
    {
        let model = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(ssd_opts(Some("bf16"))),
        )
        .await
        .expect("load bf16 cold restart");
        assert_eq!(
            model.state_tier_namespace().as_deref(),
            Some(ns_bf16.as_str())
        );

        let r2 = model
            .chat_session_start(
                clone_msgs(&prompt_turn1),
                Some(greedy_cfg(16, false, Some("b16_2"))),
            )
            .await
            .expect("bf16 cold restart turn 1");
        assert!(
            r2.cached_tokens >= 64,
            "expected bf16 cold SSD restore cached_tokens >= 64, got {}",
            r2.cached_tokens
        );
        assert_eq!(
            r2.raw_text, bf16_r1.raw_text,
            "bf16 cold SSD restart diverged from initial bf16 run"
        );
        let stats = model.cold_cache_stats();
        assert!(stats.hits > 0.0);
        assert_eq!(stats.corruptions, 0.0);
        let _ = model.close_cache(now_ms() + 10_000.0).await;
        model.dispose().await.expect("dispose bf16 cold restart");
    }

    // 2e. On CUDA, explicit `fp8` load on the exact same `cache_dir` gets a third distinct
    //     namespace (distinct from both `int8` and `bf16`), zero collisions, and clean cold restart.
    if mlx_core::kernels::nemochonk::cuda_kernels_available() {
        let (ns_fp8, fp8_r1) = {
            let model = NemoChonkModel::load(
                ckpt.0.to_string_lossy().into_owned(),
                Some(ssd_opts(Some("fp8"))),
            )
            .await
            .expect("load fp8 instance 1");
            assert_eq!(model.context_limits().expect("fp8 limits").kv_format, "fp8");
            assert_eq!(model.state_tier_mode(), "persistent");
            let ns = model.state_tier_namespace().expect("fp8 SSD namespace");
            assert_ne!(
                ns, ns_int8,
                "fp8 and int8 loads must use distinct SSD namespaces in a shared cache_dir"
            );
            assert_ne!(
                ns, ns_bf16,
                "fp8 and bf16 loads must use distinct SSD namespaces in a shared cache_dir"
            );

            let r1 = model
                .chat_session_start(
                    clone_msgs(&prompt_turn1),
                    Some(greedy_cfg(16, false, Some("fp8_1"))),
                )
                .await
                .expect("fp8 instance 1 turn 1");
            assert_eq!(
                r1.cached_tokens, 0,
                "fresh fp8 load must not hit int8/bf16 SSD entries"
            );
            assert_eq!(
                model.cold_cache_stats().corruptions,
                0.0,
                "fp8 load sharing cache_dir must see 0 corruptions"
            );
            assert!(
                model
                    .close_cache(now_ms() + 30_000.0)
                    .await
                    .expect("close fp8 cache"),
                "expected fp8 close_cache to flush waiting states"
            );
            model.dispose().await.expect("dispose fp8 instance 1");
            (ns, r1)
        };

        let model = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(ssd_opts(Some("fp8"))),
        )
        .await
        .expect("load fp8 cold restart");
        assert_eq!(
            model.state_tier_namespace().as_deref(),
            Some(ns_fp8.as_str())
        );
        let r2 = model
            .chat_session_start(
                clone_msgs(&prompt_turn1),
                Some(greedy_cfg(16, false, Some("fp8_2"))),
            )
            .await
            .expect("fp8 cold restart turn 1");
        assert!(
            r2.cached_tokens >= 64,
            "expected fp8 cold SSD restore cached_tokens >= 64, got {}",
            r2.cached_tokens
        );
        assert_eq!(
            r2.raw_text, fp8_r1.raw_text,
            "fp8 cold SSD restart diverged from initial fp8 run"
        );
        let stats = model.cold_cache_stats();
        assert!(stats.hits > 0.0);
        assert_eq!(stats.corruptions, 0.0);
        let _ = model.close_cache(now_ms() + 10_000.0).await;
        model.dispose().await.expect("dispose fp8 cold restart");
    }
}

// ============================================================================
// Test 7 (#[ignore]): Real 95B Chat + MTP + Concurrency + SSD Restart
// ============================================================================

#[tokio::test]
#[ignore = "requires local Mistral 5 / NemoChonk Nano 95B weights (~58 GB)"]
async fn real_95b_chat_and_mtp_and_concurrency_and_ssd_restart() {
    let model_dir = std::env::var("NEMOCHONK_MODEL_DIR").unwrap_or_else(|_| {
        "/Volumes/P4510/.cache/models/mistralai-nemochonk-nano-95b-a7b-preview".to_string()
    });
    assert!(
        Path::new(&model_dir).is_dir(),
        "Real 95B model dir missing: {model_dir}"
    );

    let ssd_dir = TempDirGuard(unique_temp_dir("real_95b_ssd"));
    let opts = || NemoChonkLoadOptions {
        kv_format: Some("bf16".to_string()),
        cache_disk: Some((2u64 * 1024 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };

    let model1 = NemoChonkModel::load(model_dir.clone(), Some(opts()))
        .await
        .expect("load real 95B instance 1");
    assert!(model1.has_block_paged_cache());
    assert!(model1.has_mtp_weights());
    assert!(model1.has_vision());

    let long_sys = "You are a helpful AI assistant. ".repeat(15);
    let p_main = vec![
        msg("system", &long_sys),
        msg("user", "What is 17 * 23? Answer briefly."),
    ];

    // 1. Greedy AR vs Scheduled MTP depth-3 parity.
    let ar = model1
        .chat_session_start(
            clone_msgs(&p_main),
            Some(greedy_cfg(32, false, Some("r_ar"))),
        )
        .await
        .expect("real 95B AR");
    let mtp = model1
        .chat_session_start(
            clone_msgs(&p_main),
            Some(greedy_cfg(32, true, Some("r_mtp"))),
        )
        .await
        .expect("real 95B MTP");
    assert_eq!(mtp.raw_text, ar.raw_text, "real 95B MTP != AR");
    let perf = mtp.performance.as_ref().expect("real 95B MTP perf");
    assert!(perf.mtp_cycles.unwrap_or(0) > 0);
    assert!(perf.mtp_mean_accepted_tokens.unwrap_or(0.0) > 0.0);

    // 2. Concurrent batching parity (2 overlapping sessions).
    let p_b = vec![msg("user", "Name the capital of France in one word.")];
    let (c0, c1) = tokio::join!(
        model1.chat_session_start(
            clone_msgs(&p_main),
            Some(greedy_cfg(16, false, Some("rc0")))
        ),
        model1.chat_session_start(p_b, Some(greedy_cfg(16, false, Some("rc1")))),
    );
    let _ = c0.expect("real 95B conc 0");
    let _ = c1.expect("real 95B conc 1");

    // 3. Flush SSD cache and restart on fresh instance 2.
    assert!(
        model1
            .close_cache(now_ms() + 60_000.0)
            .await
            .expect("close_cache")
    );
    model1.dispose().await.expect("dispose 95B #1");

    let model2 = NemoChonkModel::load(model_dir, Some(opts()))
        .await
        .expect("load real 95B instance 2");
    let r2 = model2
        .chat_session_start(p_main, Some(greedy_cfg(32, false, Some("r_re"))))
        .await
        .expect("real 95B restarted turn");
    assert!(r2.cached_tokens >= 64);
    assert_eq!(r2.raw_text, ar.raw_text);
    let stats = model2.cold_cache_stats();
    assert!(stats.hits > 0.0);
    assert_eq!(stats.corruptions, 0.0);
    let _ = model2.close_cache(now_ms() + 10_000.0).await;
    model2.dispose().await.expect("dispose 95B #2");
}

// ============================================================================
// Test 38: Forced-Serial Mode Defaults to BF16 & Sizes Window with BF16 Plan
// ============================================================================

#[tokio::test]
async fn test_38_force_serial_defaults_to_bf16_and_sizes_window_for_bf16() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t38_force_serial_bf16"));
    write_synthetic_checkpoint(
        &ckpt.0,
        3838,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    // Raise `max_position_embeddings` in `params.json` so a tight `max_memory_bytes`
    // budget binds the planned context window strictly below `trained_window` for both
    // BF16 and INT8, exposing any mismatch between serial flat BF16 cache and INT8 planning.
    let trained_window: u32 = 262_144;
    let params_path = ckpt.0.join("params.json");
    let mut params_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&params_path).expect("read synthetic params.json"),
    )
    .expect("parse synthetic params.json");
    params_json["max_position_embeddings"] = serde_json::json!(trained_window);
    std::fs::write(
        &params_path,
        serde_json::to_string_pretty(&params_json).expect("serialize params.json"),
    )
    .expect("write patched params.json");

    mlx_core::array::memory::clear_cache();
    let baseline_active = mlx_core::array::memory::get_active_memory() as u64;
    let tight_budget = baseline_active
        .saturating_add(mlx_core::engine::memory_plan::PIPELINE_RESERVE_BYTES)
        .saturating_add(mlx_core::engine::memory_plan::RUNTIME_OVERHEAD_RESERVE_BYTES)
        .saturating_add(256u64 << 20);
    let tight_budget_i64 = i64::try_from(tight_budget).expect("tight_budget fits i64");

    let make_opts = |kv_format: Option<&str>| NemoChonkLoadOptions {
        kv_format: kv_format.map(str::to_string),
        cache_disk: Some("0".to_string()),
        persist_paged_cache: Some(false),
        enable_mtp: Some(false),
        load_vision: Some(false),
        max_memory_bytes: Some(tight_budget_i64),
        ..Default::default()
    };

    // 1. Forced-serial default (`kv_format: None`) must resolve to `"bf16"` even on Metal,
    //    disable the paged pool, and size its window using the BF16 footprint.
    let serial_limits = {
        let _serial = ForceSerialGuard::set(Some("1"));
        let model =
            NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(make_opts(None)))
                .await
                .expect("load forced-serial default model");
        assert!(!model.has_block_paged_cache());
        assert_eq!(model.max_concurrent_sequences(), 1);
        let limits = model.context_limits().expect("serial limits");
        assert_eq!(
            limits.kv_format, "bf16",
            "forced-serial default must use bf16 (never int8), got {:?}",
            limits.kv_format
        );
        assert_eq!(limits.paged_block_capacity, 0);
        model.dispose().await.expect("dispose serial model");
        limits
    };

    // 2. Forced-serial with explicit `"int8"` must fail fast with a clear error.
    {
        let _serial = ForceSerialGuard::set(Some("1"));
        let err = match NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(make_opts(Some("int8"))),
        )
        .await
        {
            Ok(model) => {
                let _ = model.dispose().await;
                panic!("forced-serial mode must reject explicit kvFormat='int8'");
            }
            Err(err) => err,
        };
        assert!(
            err.reason.contains("serial mode") && err.reason.contains("int8"),
            "unexpected error for forced-serial int8: {}",
            err.reason
        );
    }

    // 3. Paged explicit `"int8"` under the exact same tight budget gets a strictly larger
    //    context window than forced-serial BF16 (proving serial mode used BF16 sizing).
    mlx_core::array::memory::clear_cache();
    let int8_limits = {
        let _serial = ForceSerialGuard::set(None);
        let model = NemoChonkModel::load(
            ckpt.0.to_string_lossy().into_owned(),
            Some(make_opts(Some("int8"))),
        )
        .await
        .expect("load paged int8 model under tight budget");
        assert!(model.has_block_paged_cache());
        let limits = model.context_limits().expect("paged int8 limits");
        assert_eq!(limits.kv_format, "int8");
        model.dispose().await.expect("dispose paged int8 model");
        limits
    };

    assert!(
        serial_limits.effective_window_tokens < trained_window,
        "tight budget must bind serial BF16 window below trained_window ({trained_window}), got {}",
        serial_limits.effective_window_tokens
    );
    assert!(
        serial_limits.effective_window_tokens < int8_limits.effective_window_tokens,
        "forced-serial BF16 window ({}) must be strictly smaller than paged INT8 window ({}) under the same tight budget",
        serial_limits.effective_window_tokens,
        int8_limits.effective_window_tokens
    );
}

fn argmax_row_logits(logits: &MxArray, row: usize, vocab: usize) -> u32 {
    logits.eval();
    let vals = logits.to_float32().expect("logits to_float32");
    let slice = &vals[row * vocab..(row + 1) * vocab];
    slice
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(idx, _)| idx as u32)
        .unwrap_or(0)
}

// ============================================================================
// Test 39: MemoryGovernor Registration, Telemetry & Clean Drop Unregistration
// ============================================================================

#[tokio::test]
async fn test_39_governor_registration_telemetry_and_clean_drop_unregistration() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t39_gov_reg"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t39_gov_ssd"));
    write_synthetic_checkpoint(
        &ckpt.0,
        3939,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let gov = mlx_core::engine::governor::governor();
    let baseline_registered = gov.registered_models();
    let baseline_pool_bytes = mlx_paged_attn::live_kv_pool_bytes();

    // 1. Paged `NemoChonkModel` registers with `MemoryGovernor`, reports non-null
    //    `memory_governor_status()`, matching `governor_model_id`, and `dflash2_states`.
    {
        let _serial = ForceSerialGuard::set(None);
        let opts = NemoChonkLoadOptions {
            cache_disk: Some((64u64 << 20).to_string()),
            persist_paged_cache: Some(true),
            cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
            ..Default::default()
        };
        let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(opts))
            .await
            .expect("load paged model");
        let limits = model.context_limits().expect("context limits");
        let gov_id = limits
            .governor_model_id
            .expect("paged NemoChonk must report governor_model_id");
        assert!(
            gov_id >= ((0x4E43u64 << 32) as f64) && gov_id <= (((1u64 << 53) - 1) as f64),
            "expected JS-safe family-prefixed 0x4E43 model id, got {gov_id}"
        );
        assert_eq!(gov.registered_models(), baseline_registered + 1);
        assert!(mlx_paged_attn::live_kv_pool_bytes() > baseline_pool_bytes);

        // Run one turn with >= 64 prompt tokens so a prefix state is published.
        let prompt = vec![
            msg(
                "system",
                &"NemoChonk governor telemetry prompt. ".repeat(14),
            ),
            msg("user", "Reply with a short token."),
        ];
        let _ = model
            .chat_session_start(prompt, Some(greedy_cfg(8, false, Some("t39_a"))))
            .await
            .expect("run telemetry turn");

        let status = memory_governor_status().expect("memory_governor_status must be Some");
        assert!(
            status
                .scheduler
                .iter()
                .any(|s| (s.model_id - gov_id).abs() < 1.0),
            "expected scheduler entry for governor_model_id={gov_id}, got {:?}",
            status
                .scheduler
                .iter()
                .map(|s| s.model_id)
                .collect::<Vec<_>>()
        );
        let kv_account = status
            .accounts
            .iter()
            .find(|a| a.name == "kv")
            .map_or(0.0, |a| a.current);
        assert!(
            kv_account > 0.0,
            "expected governor kv account > 0, got {kv_account}"
        );
        assert!(
            status.dflash2_states.entries >= 1.0,
            "expected dflash2_states.entries >= 1 after publishing turn state, got {}",
            status.dflash2_states.entries
        );
        assert_eq!(status.dflash2_states.disk.mode, "persistent");

        let _ = model.close_cache(now_ms() + 10_000.0).await;
        model.dispose().await.expect("dispose paged model");
    }

    assert_eq!(
        gov.registered_models(),
        baseline_registered,
        "disposing NemoChonkModel must cleanly unregister from MemoryGovernor"
    );
    assert_eq!(
        mlx_paged_attn::live_kv_pool_bytes(),
        baseline_pool_bytes,
        "disposing NemoChonkModel must drop KV pool before ModelGuard unregisters"
    );

    // 2. Direct `NemoChonkInner` hooks + clean drop unregistration.
    {
        let _serial = ForceSerialGuard::set(None);
        let opts = NemoChonkLoadOptions {
            cache_disk: Some((64u64 << 20).to_string()),
            persist_paged_cache: Some(false),
            ..Default::default()
        };
        let inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
        assert!(inner.reclaims_in_order());
        assert_eq!(inner.memory_model() >> 32, 0x4E43);
        assert!(inner.memory_model() < (1u64 << 53));
        assert!(inner.memory_governor().is_some());
        assert_eq!(gov.registered_models(), baseline_registered + 1);
        let accounts = inner.memory_accounts().expect("memory_accounts");
        assert!(accounts.kv > 0);
        assert_eq!(accounts.embeddings, 0);
        let state_status = inner.dflash2_state_status().expect("dflash2_state_status");
        assert_eq!(state_status.disk.mode, DiskMode::Temp);
        assert!(state_status.disk.limit_bytes > 0);
        drop(inner);
    }
    assert_eq!(gov.registered_models(), baseline_registered);
    assert_eq!(mlx_paged_attn::live_kv_pool_bytes(), baseline_pool_bytes);

    // 3. Forced-serial load does NOT register with MemoryGovernor.
    {
        let _serial = ForceSerialGuard::set(Some("1"));
        let opts = NemoChonkLoadOptions {
            cache_disk: Some("0".to_string()),
            ..Default::default()
        };
        let inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load serial");
        assert!(!inner.reclaims_in_order());
        assert_eq!(inner.memory_model(), 0);
        assert!(inner.memory_governor().is_none());
        assert_eq!(inner.context_limits().governor_model_id, None);
        assert!(inner.memory_accounts().is_none());
        assert!(inner.dflash2_state_status().is_none());
        assert_eq!(gov.registered_models(), baseline_registered);
    }
}

// ============================================================================
// Test 40: Paged Pool Extent Shrink (`release_free_extents` &
//          `release_cached_extent`) with DSA `Plane::Index` on INT8 and BF16
// ============================================================================

#[tokio::test]
async fn test_40_paged_pool_extent_shrink_preserves_bit_exact_dsa_kv_and_index_int8_and_bf16() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t40_extent_shrink"));
    write_synthetic_checkpoint(
        &ckpt.0,
        4040,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let stream = Stream::default(DeviceType::Gpu);
    let vocab = SYNTHETIC_VOCAB_SIZE;
    let prompt_live: Vec<u32> = (0..64)
        .map(|i| 100 + b'a' as u32 + (i % 19) as u32)
        .collect();
    let prompt_keep_cached: Vec<u32> = (0..64)
        .map(|i| 100 + b'b' as u32 + (i % 17) as u32)
        .collect();
    let prompt_dead: Vec<u32> = (0..64)
        .map(|i| 100 + b'c' as u32 + (i % 13) as u32)
        .collect();

    for kv_fmt in ["int8", "bf16"] {
        let opts = NemoChonkLoadOptions {
            kv_format: Some(kv_fmt.to_string()),
            cache_disk: Some("0".to_string()),
            enable_mtp: Some(false),
            load_vision: Some(false),
            ..Default::default()
        };
        let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts))
            .unwrap_or_else(|e| panic!("load {kv_fmt} inner: {e}"));
        let mut reference = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts))
            .unwrap_or_else(|e| panic!("load {kv_fmt} reference: {e}"));

        // Configure tight runway + 16-block extent quantum so growing and shrinking
        // extents is deterministic and fast on synthetic weights.
        let initial_blocks = {
            let adapter = inner.paged_adapter_mut().expect("adapter");
            let cur = adapter.block_telemetry().expect("telem").total_blocks;
            adapter.set_extent_growth(16);
            adapter.set_extent_runway_blocks(cur);
            cur
        };

        // 1. Prefill live lane `seq 1` on both `inner` and `reference`.
        let prefill_seq = |eng: &mut NemoChonkInner, seq_id: u32, prompt: &[u32]| -> u32 {
            eng.activate_paged_seq(seq_id).unwrap();
            let pref = match eng
                .prepare_scheduled_prefix(seq_id, prompt, &[], true, 0, 32)
                .unwrap()
            {
                ScheduledPrefixAdmission::Ready(p) => p,
                _ => panic!("expected Ready"),
            };
            let logits = eng
                .run_scheduled_prefill_slice(seq_id, prompt, &pref, 0, prompt.len(), stream, true)
                .unwrap()
                .expect("prefill logits");
            argmax_row_logits(&logits, 0, vocab)
        };
        let tok1 = prefill_seq(&mut inner, 1, &prompt_live);
        let tok1_ref = prefill_seq(&mut reference, 1, &prompt_live);
        assert_eq!(
            tok1, tok1_ref,
            "{kv_fmt}: live seq 1 initial token mismatch"
        );

        // Snapshot exact raw KV + scale + Plane::Index bytes for live seq 1's blocks.
        type LayerKvBytes = (Vec<u8>, Vec<u8>);
        type LiveBlockSnapshot = (u32, Vec<LayerKvBytes>);
        let live_blocks_before: Vec<LiveBlockSnapshot> = {
            let adapter = inner.paged_adapter().expect("adapter");
            let table = adapter.block_table_for(1).expect("seq 1 table");
            table
                .blocks()
                .iter()
                .map(|b| {
                    let raw = adapter
                        .layer_kv_pool()
                        .read_block_all_layers(b.block_id)
                        .expect("read live block");
                    (b.block_id, raw)
                })
                .collect()
        };

        // 2. Grow pool by 2 extents (+32 blocks) inside a Governor Scope.
        let grown_ok = inner.force_grow_pool_for_test(32);
        assert!(grown_ok, "{kv_fmt}: expected pool growth above runway");
        let grown_resident = inner
            .paged_adapter()
            .expect("adapter")
            .pool_resident_bytes();
        let grown_total = inner
            .paged_adapter()
            .expect("adapter")
            .block_telemetry()
            .expect("telem")
            .total_blocks;
        assert!(
            grown_total >= initial_blocks + 32,
            "{kv_fmt}: expected grown_total ({grown_total}) >= initial ({initial_blocks}) + 32"
        );
        let grown_live_bytes = mlx_paged_attn::live_kv_pool_bytes();

        // 3. Occupy lower blocks with temporary fillers so `seq 2` (cached-and-relocated)
        //    and `seq 3` (dead-leaf) allocate physical blocks in the UPPER grown extent!
        let mut filler_seqs = Vec::new();
        {
            let adapter = inner.paged_adapter_mut().expect("adapter");
            let dummy = vec![1u32; 32];
            let mut next_seq = 500u32;
            while adapter.block_telemetry().expect("telem").free_blocks > 8 {
                adapter.begin_request(next_seq).expect("begin filler");
                adapter
                    .record_tokens_for(next_seq, &dummy)
                    .expect("record filler");
                filler_seqs.push(next_seq);
                next_seq += 1;
            }
        }
        let _ = prefill_seq(&mut inner, 2, &prompt_keep_cached);
        let _ = prefill_seq(&mut inner, 3, &prompt_dead);
        // Release `seq 2` and `seq 3` as reusable prefix caches, then free all fillers
        // so lower block IDs open up as relocation destinations for `seq 2`'s high blocks!
        {
            let adapter = inner.paged_adapter_mut().expect("adapter");
            adapter
                .register_full_blocks_for_reuse_for(2, &[], 0, false)
                .expect("register seq 2");
            let _ = adapter.release_request_for(2);
            adapter
                .register_full_blocks_for_reuse_for(3, &[], 0, false)
                .expect("register seq 3");
            let _ = adapter.release_request_for(3);
            for fseq in filler_seqs {
                let _ = adapter.release_request_for(fseq);
            }
        }
        inner.release_scheduled_recurrent_for(2);
        inner.release_scheduled_recurrent_for(3);

        // Snapshot raw K/V/scales/Index bytes of `seq 2`'s cached blocks BEFORE shrink
        // (and verify at least one block sits in the upper extent `>= initial_blocks` so
        // `shrink_to` MUST relocate it with `move_blocks` including `Plane::Index`!).
        let empty_keys = vec![Vec::new(); 2];
        let keep_hashes =
            mlx_paged_attn::chain_hashes_per_block(&prompt_keep_cached, 32, &empty_keys, 0);
        let dead_hashes = mlx_paged_attn::chain_hashes_per_block(&prompt_dead, 32, &empty_keys, 0);
        let (keep_raw_before, max_keep_block_id) = {
            let adapter = inner.paged_adapter().expect("adapter");
            let mut raw_list = Vec::new();
            let mut max_id = 0u32;
            for &h in &keep_hashes {
                let blk = adapter
                    .allocator_guard()
                    .cached_block(h)
                    .expect("keep_hashes cached");
                max_id = max_id.max(blk.block_id);
                let raw = adapter
                    .layer_kv_pool()
                    .read_block_all_layers(blk.block_id)
                    .expect("read cached block");
                raw_list.push(raw);
            }
            (raw_list, max_id)
        };
        assert!(
            max_keep_block_id >= initial_blocks,
            "{kv_fmt}: expected cached block to reside in upper extent (>= {initial_blocks}), got {max_keep_block_id}"
        );

        // 4. First test `UnitKey::Extent` (`release_free_extents`): shrinks freeable extents
        //    AND relocates `seq 2` (and `seq 3`) blocks down out of the upper extent!
        let byte_query = VictimQuery {
            rights: TakeRights {
                units: true,
                reserves: Reserves::All,
                certain_reuse: CertainReuse::ResumePoint,
                ..TakeRights::default()
            },
            need: Need {
                bytes: grown_resident,
                ..Need::default()
            },
        };
        let units_extent = inner.victim_units(&byte_query, &prompt_keep_cached);
        let extent_victim = units_extent
            .ahead
            .iter()
            .find(|v| v.key == UnitKey::Extent)
            .cloned()
            .unwrap_or_else(|| panic!("{kv_fmt}: expected UnitKey::Extent in runs.ahead"));
        let taken_extent = inner.take_victim(&byte_query, &extent_victim, &prompt_keep_cached);
        assert_eq!(taken_extent.outcome, FreeOutcome::Met);
        assert!(
            taken_extent.now_bytes > 0,
            "{kv_fmt}: UnitKey::Extent must release bytes"
        );
        let after_extent_resident = inner
            .paged_adapter()
            .expect("adapter")
            .pool_resident_bytes();
        assert!(
            after_extent_resident < grown_resident,
            "{kv_fmt}: pool_resident_bytes must shrink ({after_extent_resident} < {grown_resident})"
        );
        assert!(
            mlx_paged_attn::live_kv_pool_bytes() < grown_live_bytes,
            "{kv_fmt}: live_kv_pool_bytes must decrease after extent shrink"
        );

        // Verify relocated `keep_hashes` blocks moved below `initial_blocks` AND preserved
        // bit-exact K/V/scales/Plane::Index bytes!
        {
            let adapter = inner.paged_adapter().expect("adapter");
            for (idx, (&h, before_raw)) in
                keep_hashes.iter().zip(keep_raw_before.iter()).enumerate()
            {
                let blk = adapter
                    .allocator_guard()
                    .cached_block(h)
                    .unwrap_or_else(|| panic!("{kv_fmt}: keep_hashes[{idx}] lost after shrink"));
                assert!(
                    blk.block_id < initial_blocks,
                    "{kv_fmt}: expected relocated block_id < {initial_blocks}, got {}",
                    blk.block_id
                );
                let after_raw = adapter
                    .layer_kv_pool()
                    .read_block_all_layers(blk.block_id)
                    .expect("read relocated block");
                assert_eq!(
                    after_raw, *before_raw,
                    "{kv_fmt}: relocated block {idx} K/V/scales/Plane::Index bytes diverged!"
                );
            }
            // Verify live lane `seq 1`'s blocks are untouched and bit-exact.
            for (blk_id, before_raw) in &live_blocks_before {
                let after_raw = adapter
                    .layer_kv_pool()
                    .read_block_all_layers(*blk_id)
                    .expect("read live seq 1 block");
                assert_eq!(
                    after_raw, *before_raw,
                    "{kv_fmt}: live lane seq 1 block {blk_id} was corrupted by shrink!"
                );
            }
        }

        // 5. Next test `UnitKey::DeadLeaves` (`release_cached_extent`): grow 1 extent,
        //    fill lower blocks with cached dead leaves (`prompt_dead`), protect
        //    `prompt_keep_cached` (extended by 1 token so `kept[..len-1]` covers both
        //    full 32-token blocks, matching Splash `Walk::reused`), and shrink the extent!
        let mut kept_prompt_65 = prompt_keep_cached.clone();
        kept_prompt_65.push(199);
        assert!(inner.force_grow_pool_for_test(16));
        let before_dl_resident = inner
            .paged_adapter()
            .expect("adapter")
            .pool_resident_bytes();
        // Fill remaining free slots with dead cached blocks so ONLY evicting dead leaves
        // (not free extents alone) can release an extent!
        {
            let adapter = inner.paged_adapter_mut().expect("adapter");
            let mut next_dead_seq = 800u32;
            while adapter.block_telemetry().expect("telem").free_blocks > 0 {
                let dead_toks: Vec<u32> = (0..32).map(|j| 500 + next_dead_seq * 32 + j).collect();
                adapter.begin_request(next_dead_seq).expect("begin dead");
                adapter
                    .record_tokens_for(next_dead_seq, &dead_toks)
                    .expect("record dead");
                adapter
                    .register_full_blocks_for_reuse_for(next_dead_seq, &[], 0, false)
                    .expect("cache dead");
                let _ = adapter.release_request_for(next_dead_seq);
                next_dead_seq += 1;
            }
        }
        // Clear `prompt_dead` state marks so `dead_hashes` are dead leaves too.
        let units_dl = inner.victim_units(&byte_query, &kept_prompt_65);
        let dl_victim = units_dl
            .ahead
            .iter()
            .find(|v| v.key == UnitKey::DeadLeaves)
            .cloned()
            .unwrap_or_else(|| panic!("{kv_fmt}: expected UnitKey::DeadLeaves in runs.ahead"));
        let taken_dl = inner.take_victim(&byte_query, &dl_victim, &kept_prompt_65);
        assert_eq!(taken_dl.outcome, FreeOutcome::Met);
        assert!(taken_dl.now_bytes > 0);
        assert!(
            inner
                .paged_adapter()
                .expect("adapter")
                .pool_resident_bytes()
                < before_dl_resident,
            "{kv_fmt}: DeadLeaves shrink must reduce pool_resident_bytes"
        );
        // Protected `keep_hashes` must still be cached after DeadLeaves shrink!
        {
            let adapter = inner.paged_adapter().expect("adapter");
            assert!(
                keep_hashes.iter().all(|&h| adapter.prefix_cached(h)),
                "{kv_fmt}: kept prompt blocks must survive DeadLeaves shrink"
            );
            let _ = dead_hashes;
        }

        // 6. Continuing live lane `seq 1` decode produces bit-exact tokens vs reference!
        let mut cur_tok = tok1;
        let mut cur_ref = tok1_ref;
        for step in 0..8 {
            let logits = inner
                .run_paged_decode_step_batched(&[(1, cur_tok)])
                .expect("decode seq 1 post-shrink");
            let logits_ref = reference
                .run_paged_decode_step_batched(&[(1, cur_ref)])
                .expect("decode reference seq 1");
            cur_tok = argmax_row_logits(&logits, 0, vocab);
            cur_ref = argmax_row_logits(&logits_ref, 0, vocab);
            assert_eq!(
                cur_tok, cur_ref,
                "{kv_fmt}: post-shrink live lane decode diverged at step {step}"
            );
        }
    }
}

// ============================================================================
// Test 41: SSD-Backed State Eviction (`RamDropped` / `Pending`->`RamDropped` /
//          Urgent `Erased`) + Extent Shrink + 100% `"ssd_state"` Restore Parity
// ============================================================================

#[tokio::test]
async fn test_41_ssd_backed_state_eviction_extent_shrink_and_ssd_restore_parity() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t41_ssd_evict_ckpt"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t41_ssd_evict_dir"));
    write_synthetic_checkpoint(
        &ckpt.0,
        4141,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = NemoChonkLoadOptions {
        cache_disk: Some((64u64 << 20).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        enable_mtp: Some(false),
        load_vision: Some(false),
        ..Default::default()
    };
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let mut reference = NemoChonkInner::load_from_dir(
        &ckpt.0,
        Some(&NemoChonkLoadOptions {
            cache_disk: Some("0".to_string()),
            enable_mtp: Some(false),
            load_vision: Some(false),
            ..Default::default()
        }),
    )
    .expect("load reference");

    let stream = Stream::default(DeviceType::Gpu);
    let vocab = SYNTHETIC_VOCAB_SIZE;
    let make_prompt = |seed: u32, len: usize| -> Vec<u32> {
        (0..len)
            .map(|i| 100 + ((seed * 17 + i as u32 * 5) % 80))
            .collect()
    };
    let prompt_a = make_prompt(1, 112); // replay row = 96 (3 full blocks)
    let prompt_b = make_prompt(2, 112); // replay row = 96
    let prompt_c = make_prompt(3, 112); // replay row = 96
    let replay_row = 96usize;

    // Reference greedy continuation for `prompt_a` (prefill + 8 decode steps).
    let ref_a_tokens: Vec<u32> = {
        reference.activate_paged_seq(1).unwrap();
        let pref = match reference
            .prepare_scheduled_prefix(1, &prompt_a, &[], false, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        // Prefill across the same `[0..replay_row]` + `[replay_row..len]` chunk
        // boundary that `inner` publishes and restores at so non-NAX GPUs (where
        // MLX `steel_gemm_splitk_axpby` split-K partitions and the prefill MoE
        // fallback depend on chunk length) compare identical reduction shapes.
        let _ = reference
            .run_scheduled_prefill_slice(1, &prompt_a, &pref, 0, replay_row, stream, true)
            .unwrap();
        let logits = reference
            .run_scheduled_prefill_slice(
                1,
                &prompt_a,
                &pref,
                replay_row,
                prompt_a.len(),
                stream,
                false,
            )
            .unwrap()
            .expect("ref logits");
        let mut out = vec![argmax_row_logits(&logits, 0, vocab)];
        for _ in 0..8 {
            let last = *out.last().unwrap();
            let l = reference
                .run_paged_decode_step_batched(&[(1, last)])
                .unwrap();
            out.push(argmax_row_logits(&l, 0, vocab));
        }
        out
    };

    // Prefill `prompt_a`, `prompt_b`, `prompt_c` on `inner`, keeping `inner` in
    // RAM-only state for `prompt_a` and `prompt_c` initially by deferring flush
    // while `prompt_b` lands durably.
    let prefill_and_release = |eng: &mut NemoChonkInner, seq_id: u32, prompt: &[u32]| {
        eng.activate_paged_seq(seq_id).unwrap();
        let pref = match eng
            .prepare_scheduled_prefix(seq_id, prompt, &[], true, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        let _ = eng
            .run_scheduled_prefill_slice(seq_id, prompt, &pref, 0, prompt.len(), stream, true)
            .unwrap();
        eng.finalize_paged_turn(false, 0);
    };

    // 1. Subtest B prep: prefill `prompt_b` and let it land durably on SSD first.
    prefill_and_release(&mut inner, 2, &prompt_b);
    let id_b = inner
        .states_for_test()
        .entries()
        .find(|e| e.depth() == replay_row && e.tokens() == &prompt_b[..replay_row])
        .map(|e| e.id())
        .expect("entry_b published");
    for _ in 0..100 {
        let _ = inner.tick_state_disk(Tick::Full { command_pages: 0 });
        if inner
            .states_for_test()
            .get(id_b)
            .and_then(|e| e.disk())
            .is_some_and(|c| c.landed && !c.chain_owed)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        inner
            .states_for_test()
            .get(id_b)
            .and_then(|e| e.disk())
            .is_some_and(|c| c.landed && !c.chain_owed),
        "entry_b must land durably on SSD"
    );

    // Subtest B: Already-landed state -> immediate `RamDropped` (`FreeOutcome::Met`),
    // preserving disk-only entry in `states`.
    let patient_query = VictimQuery {
        rights: TakeRights {
            units: true,
            waits_for_writes: true,
            reserves: Reserves::All,
            certain_reuse: CertainReuse::All,
            ..TakeRights::default()
        },
        need: Need {
            bytes: 1 << 30,
            ..Need::default()
        },
    };
    let victim_b = inner
        .victim_units(&patient_query, &[])
        .into_units()
        .into_iter()
        .find(|v| v.key == UnitKey::Store(id_b))
        .expect("entry_b must be listed as victim");
    let taken_b = inner.take_victim(&patient_query, &victim_b, &[]);
    assert_eq!(
        taken_b.outcome,
        FreeOutcome::Met,
        "already-landed entry_b must immediately RamDropped"
    );
    let entry_b_after = inner
        .states_for_test()
        .get(id_b)
        .expect("disk-only entry_b must remain indexed after RamDropped");
    assert!(entry_b_after.ram().is_none());
    assert!(
        entry_b_after
            .disk()
            .is_some_and(|c| c.landed && !c.chain_owed)
    );

    // 2. Subtest A: RAM-only state `prompt_a` (use live-metal deferral so it stays
    //    `(Some(_), None)` until governor reclaim kicks the SSD spill!) under
    //    `allow_wait == true` -> `Pending` -> landing -> `RamDropped`!
    inner.scheduled_turn_opened(99); // peer open -> defers synchronous SSD write on seq 1
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let pref_a = match inner
        .prepare_scheduled_prefix(1, &prompt_a, &[], true, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(1, &prompt_a, &pref_a, 0, prompt_a.len(), stream, true)
        .unwrap();
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn_live_metal_for_test(false, 0);
    inner.scheduled_turn_closed(99);

    let id_a = inner
        .states_for_test()
        .entries()
        .find(|e| e.depth() == replay_row && e.tokens() == &prompt_a[..replay_row])
        .map(|e| e.id())
        .expect("entry_a published");
    assert!(
        inner.states_for_test().get(id_a).unwrap().ram().is_some()
            && inner.states_for_test().get(id_a).unwrap().disk().is_none(),
        "entry_a must start RAM-only before governor reclaim"
    );

    let victim_a_1 = inner
        .victim_units(&patient_query, &[])
        .into_units()
        .into_iter()
        .find(|v| v.key == UnitKey::Store(id_a))
        .expect("RAM-only entry_a must be listed as victim");
    assert_eq!(victim_a_1.stage, Stage::NeedsWrite);
    let taken_a_1 = inner.take_victim(&patient_query, &victim_a_1, &[]);
    assert_eq!(
        taken_a_1.outcome,
        FreeOutcome::Pending,
        "patient reclaim of RAM-only entry_a must start SSD offload and return Pending"
    );
    assert!(
        inner.states_for_test().get(id_a).unwrap().ram().is_some(),
        "entry_a RAM must remain intact while SSD offload is Pending"
    );

    // Poll until entry_a's state + KV chain land on SSD.
    for _ in 0..120 {
        let _ = inner.tick_state_disk(Tick::Full { command_pages: 0 });
        if inner
            .states_for_test()
            .get(id_a)
            .and_then(|e| e.disk())
            .is_some_and(|c| c.landed && !c.chain_owed)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        inner
            .states_for_test()
            .get(id_a)
            .and_then(|e| e.disk())
            .is_some_and(|c| c.landed && !c.chain_owed),
        "entry_a must land durably on SSD after Pending reclaim"
    );

    // Retry patient reclaim: now drops RAM immediately -> `Met` (`RamDropped`), keeping disk entry!
    let victim_a_2 = inner
        .victim_units(&patient_query, &[])
        .into_units()
        .into_iter()
        .find(|v| v.key == UnitKey::Store(id_a))
        .expect("landed entry_a must be listed as FreeNow victim");
    assert_eq!(victim_a_2.stage, Stage::FreeNow);
    let taken_a_2 = inner.take_victim(&patient_query, &victim_a_2, &[]);
    assert_eq!(
        taken_a_2.outcome,
        FreeOutcome::Met,
        "post-landing reclaim of entry_a must drop RAM (Met)"
    );
    let entry_a_after = inner
        .states_for_test()
        .get(id_a)
        .expect("disk-only entry_a must survive RamDropped");
    assert!(entry_a_after.ram().is_none());
    assert!(
        entry_a_after
            .disk()
            .is_some_and(|c| c.landed && !c.chain_owed)
    );

    // 3. Subtest C: RAM-only state `prompt_c` under urgent `allow_wait == false` ->
    //    immediate `Erased` (no deadlock, entry removed immediately!).
    inner.scheduled_turn_opened(98);
    inner.scheduled_turn_opened(3);
    inner.activate_paged_seq(3).unwrap();
    let pref_c = match inner
        .prepare_scheduled_prefix(3, &prompt_c, &[], true, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(3, &prompt_c, &pref_c, 0, prompt_c.len(), stream, true)
        .unwrap();
    inner.scheduled_turn_closed(3);
    inner.finalize_paged_turn_live_metal_for_test(false, 0);
    inner.scheduled_turn_closed(98);

    let id_c = inner
        .states_for_test()
        .entries()
        .find(|e| e.depth() == replay_row && e.tokens() == &prompt_c[..replay_row])
        .map(|e| e.id())
        .expect("entry_c published");
    let urgent_query = VictimQuery {
        rights: TakeRights {
            units: true,
            waits_for_writes: false,
            reserves: Reserves::All,
            certain_reuse: CertainReuse::All,
            ..TakeRights::default()
        },
        need: Need {
            bytes: 1 << 30,
            ..Need::default()
        },
    };
    let victim_c = inner
        .victim_units(&urgent_query, &[])
        .into_units()
        .into_iter()
        .find(|v| v.key == UnitKey::Store(id_c))
        .expect("entry_c must be listed as victim");
    let taken_c = inner.take_victim(&urgent_query, &victim_c, &[]);
    assert_eq!(
        taken_c.outcome,
        FreeOutcome::Met,
        "urgent reclaim (allow_wait=false) must immediately erase without Pending"
    );
    assert!(
        inner.states_for_test().get(id_c).is_none(),
        "urgent reclaim must erase unlanded entry_c from store"
    );

    // 4. Subtest D: Evict `prompt_a`'s now-unmarked hot KV blocks + shrink extents,
    //    then restore `prompt_a` on a new turn and verify 100% `"ssd_state"` parity!
    {
        let adapter = inner.paged_adapter_mut().expect("adapter");
        let cur = adapter.block_telemetry().expect("telem").total_blocks;
        adapter.set_extent_growth(16);
        adapter.set_extent_runway_blocks(cur);
    }
    assert!(inner.force_grow_pool_for_test(16));
    let before_shrink = inner
        .paged_adapter()
        .expect("adapter")
        .pool_resident_bytes();
    {
        let adapter = inner.paged_adapter_mut().expect("adapter");
        let empty = HashSet::new();
        let evicted = adapter.allocator_guard().evict_cached_outside(&empty);
        assert!(
            evicted >= 3,
            "prompt_a's 3 unmarked KV blocks must evict cleanly after RamDropped, evicted={evicted}"
        );
    }
    let shrink_victim = inner
        .victim_units(&patient_query, &[])
        .ahead
        .into_iter()
        .find(|v| v.key == UnitKey::Extent)
        .expect("Extent victim expected after grow");
    let shrunk = inner.take_victim(&patient_query, &shrink_victim, &[]);
    assert_eq!(shrunk.outcome, FreeOutcome::Met);
    assert!(
        inner
            .paged_adapter()
            .expect("adapter")
            .pool_resident_bytes()
            < before_shrink
    );

    // Restore `prompt_a`: MUST hit `"ssd_state"` at `replay_row` (96) and match `ref_a_tokens` bit-exact!
    inner.activate_paged_seq(10).unwrap();
    let restored_a = match inner
        .prepare_scheduled_prefix(10, &prompt_a, &[], true, 0, 32)
        .expect("SSD restore prompt_a")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    assert_eq!(
        restored_a.match_source, "ssd_state",
        "expected 100% ssd_state restore after RamDropped + KV eviction + extent shrink"
    );
    assert_eq!(restored_a.effective_cached_prefix_len, replay_row);
    let logits_a = inner
        .run_scheduled_prefill_slice(
            10,
            &prompt_a,
            &restored_a,
            replay_row,
            prompt_a.len(),
            stream,
            true,
        )
        .unwrap()
        .expect("restored suffix logits");
    let mut restored_tokens = vec![argmax_row_logits(&logits_a, 0, vocab)];
    for _ in 0..8 {
        let last = *restored_tokens.last().unwrap();
        let l = inner.run_paged_decode_step_batched(&[(10, last)]).unwrap();
        restored_tokens.push(argmax_row_logits(&l, 0, vocab));
    }
    assert_eq!(
        restored_tokens, ref_a_tokens,
        "SSD-restored prompt_a after RamDropped + extent shrink must match cold reference bit-exact"
    );
}

// ============================================================================
// Test 42: Active Lane (`use_state` / `InUse`) & Queued `WantedChains`
//          Protection vs Older Subagent Eviction + Shrink + `reset_caches`
// ============================================================================

#[tokio::test]
async fn test_42_active_lane_in_use_and_wanted_chains_protect_from_eviction_and_shrink() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t42_in_use_wanted"));
    write_synthetic_checkpoint(
        &ckpt.0,
        4242,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = NemoChonkLoadOptions {
        cache_disk: Some("0".to_string()),
        enable_mtp: Some(false),
        load_vision: Some(false),
        ..Default::default()
    };
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let stream = Stream::default(DeviceType::Gpu);

    let make_prompt = |seed: u32| -> Vec<u32> {
        (0..112)
            .map(|i| 100 + ((seed * 23 + i as u32 * 7) % 85))
            .collect()
    };
    let prompt_old = make_prompt(1);
    let prompt_active = make_prompt(2);
    let prompt_wanted = make_prompt(3);
    let prompt_newest = make_prompt(4);

    // Publish 4 distinct subagent states in ascending recency order by installing a
    // static prefix breakpoint at row 96 so disk-off mode publishes the exact 96-token state.
    let publish = |eng: &mut NemoChonkInner, seq_id: u32, prompt: &[u32]| {
        eng.activate_paged_seq(seq_id).unwrap();
        eng.set_seq_prefix_breakpoints(seq_id, prompt.len() as u32, &[96]);
        let pref = match eng
            .prepare_scheduled_prefix(seq_id, prompt, &[], true, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        let _ = eng
            .run_scheduled_prefill_slice(seq_id, prompt, &pref, 0, prompt.len(), stream, true)
            .unwrap();
        eng.finalize_paged_turn(false, 0);
    };
    publish(&mut inner, 1, &prompt_old);
    publish(&mut inner, 2, &prompt_active);
    publish(&mut inner, 3, &prompt_wanted);
    publish(&mut inner, 4, &prompt_newest);

    let find_id = |eng: &NemoChonkInner, prompt: &[u32]| -> u64 {
        eng.states_for_test()
            .entries()
            .find(|e| e.tokens() == &prompt[..96])
            .map(|e| e.id())
            .expect("published entry")
    };
    let id_old = find_id(&inner, &prompt_old);
    let id_active = find_id(&inner, &prompt_active);
    let id_wanted = find_id(&inner, &prompt_wanted);
    let id_newest = find_id(&inner, &prompt_newest);

    // Restore `prompt_active` onto active lane `seq 10` -> marks `id_active` as `InUse`!
    let mut prompt_active_cont = prompt_active[..96].to_vec();
    prompt_active_cont.extend_from_slice(&[110, 111, 112, 113]);
    inner.activate_paged_seq(10).unwrap();
    let pref_active = match inner
        .prepare_scheduled_prefix(10, &prompt_active_cont, &[], true, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    assert_eq!(pref_active.match_source, "ram_state");
    assert_eq!(inner.seq_used_state_block_len_for_test(), 1);
    assert_eq!(
        inner.dflash2_state_status().expect("status").in_use,
        1,
        "restored active lane must report in_use == 1"
    );

    // Protect `prompt_wanted` via `WantedChains`.
    let mut queued_wanted = prompt_wanted[..96].to_vec();
    queued_wanted.push(120);
    inner.set_wanted_chains(WantedChains::new(vec![queued_wanted]));

    // Query victims with `CertainReuse::None` and `in_use: false`:
    // - `id_old` is in `runs.merged` (`Stage::FreeNow`) -> evictable!
    // - `id_active` is ONLY in `runs.after` with `Stage::InUse` -> protected!
    // - `id_wanted` is completely omitted -> protected by `WantedChains`!
    // - `id_newest` is completely omitted -> protected as `resume_point`!
    let query = VictimQuery {
        rights: TakeRights {
            units: true,
            in_use: false,
            reserves: Reserves::All,
            certain_reuse: CertainReuse::None,
            ..TakeRights::default()
        },
        need: Need {
            bytes: 1 << 30,
            ..Need::default()
        },
    };
    let runs = inner.victim_units(&query, &[]);
    assert!(
        runs.merged
            .iter()
            .any(|v| v.key == UnitKey::Store(id_old) && v.stage == Stage::FreeNow),
        "older finished subagent id_old must be evictable in runs.merged"
    );
    assert!(
        !runs
            .merged
            .iter()
            .any(|v| v.key == UnitKey::Store(id_active)),
        "active lane state id_active must NOT be in runs.merged"
    );
    assert!(
        runs.after
            .iter()
            .any(|v| v.key == UnitKey::Store(id_active) && v.stage == Stage::InUse),
        "active lane state id_active must be classified Stage::InUse in runs.after"
    );
    assert!(
        !runs
            .into_units()
            .iter()
            .any(|v| v.key == UnitKey::Store(id_wanted) || v.key == UnitKey::Store(id_newest)),
        "WantedChains (id_wanted) and resume_point (id_newest) must be excluded under CertainReuse::None"
    );

    // Evict `id_old` and confirm `id_active` + `id_wanted` remain intact in RAM.
    let runs2 = inner.victim_units(&query, &[]);
    let old_victim = runs2
        .merged
        .into_iter()
        .find(|v| v.key == UnitKey::Store(id_old))
        .expect("id_old victim");
    let taken_old = inner.take_victim(&query, &old_victim, &[]);
    assert_eq!(taken_old.outcome, FreeOutcome::Met);
    assert!(inner.states_for_test().get(id_old).is_none());
    assert!(inner.states_for_test().get(id_active).is_some());
    assert!(inner.states_for_test().get(id_wanted).is_some());

    // Finalizing active lane `seq 10` even with `reuse_cache == true` MUST release `end_use`!
    inner.activate_paged_seq(10).unwrap();
    inner.finalize_paged_turn(true, 0);
    assert_eq!(
        inner.seq_used_state_block_len_for_test(),
        0,
        "finalize_paged_turn(reuse_cache=true) must release seq_used_state_block"
    );
    assert_eq!(
        inner.dflash2_state_status().expect("status").in_use,
        0,
        "in_use count must return to 0 after finalize_paged_turn"
    );

    // `reset_caches(ResetScope::Command)` must clear `states`, `seq_used_state_block`, and marks.
    inner
        .reset_caches(ResetScope::Command)
        .expect("reset caches");
    assert_eq!(inner.states_for_test().entries().count(), 0);
    assert_eq!(inner.seq_used_state_block_len_for_test(), 0);
    assert_eq!(inner.dflash2_state_status().expect("status").entries, 0);
}

// ============================================================================
// Test 43: `growth_hold` & `pending_verify` Shrink Guards + Scheduled
//          Multi-Lane Prefill/Restore/Decode with `set_admission` & Zero
//          `OutsideScope` Errors
// ============================================================================

#[tokio::test]
async fn test_43_shrink_guards_pending_verify_and_growth_hold_and_zero_outside_scope() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t43_guards_and_sched"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t43_guards_ssd"));
    write_synthetic_checkpoint(
        &ckpt.0,
        4343,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: true,
            with_vision: false,
        },
    );

    let stream = Stream::default(DeviceType::Gpu);
    let vocab = SYNTHETIC_VOCAB_SIZE;

    // 1. Direct `NemoChonkInner` test for BOTH `growth_hold` AND `pending_verify` shrink guards.
    {
        let opts = NemoChonkLoadOptions {
            cache_disk: Some("0".to_string()),
            enable_mtp: Some(true),
            load_vision: Some(false),
            ..Default::default()
        };
        let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
        {
            let adapter = inner.paged_adapter_mut().expect("adapter");
            let cur = adapter.block_telemetry().expect("telem").total_blocks;
            adapter.set_extent_growth(16);
            adapter.set_extent_runway_blocks(cur);
        }
        assert!(inner.force_grow_pool_for_test(32));
        let grown_bytes = inner
            .paged_adapter()
            .expect("adapter")
            .pool_resident_bytes();

        let byte_query = VictimQuery {
            rights: TakeRights {
                units: true,
                reserves: Reserves::All,
                certain_reuse: CertainReuse::All,
                ..TakeRights::default()
            },
            need: Need {
                bytes: grown_bytes,
                ..Need::default()
            },
        };

        // Baseline: `UnitKey::Extent` is advertised.
        let baseline_extent = inner
            .victim_units(&byte_query, &[])
            .ahead
            .into_iter()
            .find(|v| v.key == UnitKey::Extent)
            .expect("UnitKey::Extent must be listed before guards");

        // 1a. `growth_hold` guard blocks BOTH listing and taking `UnitKey::Extent`.
        inner.set_pool_growth_hold(true);
        let held_units = inner.victim_units(&byte_query, &[]);
        assert!(
            !held_units
                .into_units()
                .iter()
                .any(|v| matches!(v.key, UnitKey::Extent | UnitKey::DeadLeaves)),
            "growth_hold must suppress UnitKey::Extent and UnitKey::DeadLeaves"
        );
        let held_take = inner.take_victim(&byte_query, &baseline_extent, &[]);
        assert_eq!(held_take.now_bytes, 0);
        assert_eq!(
            inner
                .paged_adapter()
                .expect("adapter")
                .pool_resident_bytes(),
            grown_bytes
        );
        inner.set_pool_growth_hold(false);

        // 1b. `pending_verify` guard blocks BOTH listing and taking `UnitKey::Extent`.
        let prompt: Vec<u32> = (0..40).map(|i| 100 + (i % 20)).collect();
        inner.activate_paged_seq(1).unwrap();
        let pref = match inner
            .prepare_scheduled_prefix(1, &prompt, &[], true, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        let logits = inner
            .run_scheduled_prefill_slice(1, &prompt, &pref, 0, prompt.len(), stream, true)
            .unwrap()
            .expect("prefill logits");
        let anchor = argmax_row_logits(&logits, 0, vocab);
        let verify_row = ScheduledVerifyRow {
            seq_id: 1,
            first_position: prompt.len() as u32,
            tokens: vec![anchor, 105, 106],
            speculative: true,
        };
        inner.validate_scheduled_verify_row(&verify_row).unwrap();
        let _verify_logits = inner
            .run_scheduled_verify_device(&[verify_row], &[None], false)
            .expect("open verify wave");

        // `pending_verify` is now non-empty!
        let pv_units = inner.victim_units(&byte_query, &[]);
        assert!(
            !pv_units
                .into_units()
                .iter()
                .any(|v| matches!(v.key, UnitKey::Extent | UnitKey::DeadLeaves)),
            "pending_verify must suppress UnitKey::Extent and UnitKey::DeadLeaves"
        );
        let pv_take = inner.take_victim(&byte_query, &baseline_extent, &[]);
        assert_eq!(pv_take.now_bytes, 0);
        assert_eq!(
            inner
                .paged_adapter()
                .expect("adapter")
                .pool_resident_bytes(),
            grown_bytes
        );

        // Commit verify wave -> `pending_verify` clears -> `UnitKey::Extent` shrinks cleanly!
        let commits = inner
            .commit_scheduled_verify(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
            .expect("commit verify wave");
        assert!(commits.into_iter().all(|r| r.is_ok()));
        let post_extent = inner
            .victim_units(&byte_query, &[])
            .ahead
            .into_iter()
            .find(|v| v.key == UnitKey::Extent)
            .expect("UnitKey::Extent must return after commit_scheduled_verify");
        let post_take = inner.take_victim(&byte_query, &post_extent, &[]);
        assert_eq!(post_take.outcome, FreeOutcome::Met);
        assert!(post_take.now_bytes > 0);
        assert!(
            inner
                .paged_adapter()
                .expect("adapter")
                .pool_resident_bytes()
                < grown_bytes
        );
    }

    // 2. Full scheduled multi-lane prefill / restore / decode + MTP running through
    //    `HybridSchedulerState` (`claim_step_rows` -> `claim_rows_in_order` +
    //    `prepare_turn_per_block_booking_hit_only` + `adapter.set_admission(gov)`)
    //    with ZERO `OutsideScope` errors and bit-exact parity!
    {
        let opts = NemoChonkLoadOptions {
            cache_disk: Some((64u64 << 20).to_string()),
            persist_paged_cache: Some(true),
            cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
            enable_mtp: Some(true),
            load_vision: Some(false),
            ..Default::default()
        };
        let model = NemoChonkModel::load(ckpt.0.to_string_lossy().into_owned(), Some(opts))
            .await
            .expect("load scheduled model");
        let shared_sys =
            "Shared multi-agent system prompt for governor scheduled test. ".repeat(14);
        let p1 = vec![
            msg("system", &shared_sys),
            msg("user", "Task A: explain 1."),
        ];
        let p2 = vec![
            msg("system", &shared_sys),
            msg("user", "Task B: explain 2."),
        ];
        let p3 = vec![
            msg("system", &shared_sys),
            msg("user", "Task C: explain 3."),
        ];

        // Concurrent wave 1: 3 lanes prefill + batched decode + MTP under Governor admission.
        let (r1, r2, r3) = tokio::join!(
            model.chat_session_start(clone_msgs(&p1), Some(greedy_cfg(16, true, Some("s43_1")))),
            model.chat_session_start(clone_msgs(&p2), Some(greedy_cfg(16, true, Some("s43_2")))),
            model.chat_session_start(clone_msgs(&p3), Some(greedy_cfg(16, true, Some("s43_3")))),
        );
        let r1 = r1.expect("lane 1 wave 1");
        let r2 = r2.expect("lane 2 wave 1");
        let r3 = r3.expect("lane 3 wave 1");
        assert!(r1.num_tokens > 0 && r2.num_tokens > 0 && r3.num_tokens > 0);

        // Concurrent wave 2: multi-turn continuation & shared-prefix restore across lanes.
        let (r1b, r2b) = tokio::join!(
            model.chat_session_continue(
                vec![msg("user", "Follow up on Task A.")],
                Some(greedy_cfg(12, true, Some("s43_1"))),
            ),
            model.chat_session_start(clone_msgs(&p2), Some(greedy_cfg(16, false, Some("s43_2b")))),
        );
        let r1b = r1b.expect("lane 1 wave 2");
        let r2b = r2b.expect("lane 2 restore wave 2");
        assert!(r1b.num_tokens > 0);
        assert_eq!(
            r2b.raw_text, r2.raw_text,
            "restored turn on scheduled Governor engine must match initial output bit-exact"
        );
        assert!(
            r2b.cached_tokens >= 64,
            "expected cached_tokens >= 64 on prefix restore, got {}",
            r2b.cached_tokens
        );

        let status = memory_governor_status().expect("governor status active");
        assert_eq!(
            status.denied_reservations, 0.0,
            "expected zero denied/OutsideScope reservations in healthy scheduled run"
        );

        let _ = model.close_cache(now_ms() + 10_000.0).await;
        model.dispose().await.expect("dispose scheduled model");
    }
}

// ============================================================================
// Test 44: SSD Restore Governor Admission + Phase-2 Materialize Fault
//          Preserves Valid SSD Object + Genuine Corrupt Payload Still Corrupt
// ============================================================================

#[tokio::test]
async fn test_44_ssd_restore_governor_admission_and_materialize_fault_preserves_ssd_entry() {
    let _lock = test_lock().lock().await;
    let ckpt = TempDirGuard(unique_temp_dir("t44_ssd_restore_admit_ckpt"));
    let ssd_dir = TempDirGuard(unique_temp_dir("t44_ssd_restore_admit_ssd"));
    write_synthetic_checkpoint(
        &ckpt.0,
        4444,
        CheckpointMode::Random {
            topk: 48,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = NemoChonkLoadOptions {
        cache_disk: Some((64u64 << 20).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        enable_mtp: Some(false),
        load_vision: Some(false),
        ..Default::default()
    };
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let mut reference = NemoChonkInner::load_from_dir(
        &ckpt.0,
        Some(&NemoChonkLoadOptions {
            cache_disk: Some("0".to_string()),
            enable_mtp: Some(false),
            load_vision: Some(false),
            ..Default::default()
        }),
    )
    .expect("load reference");

    let stream = Stream::default(DeviceType::Gpu);
    let vocab = SYNTHETIC_VOCAB_SIZE;
    let prompt: Vec<u32> = (0..112).map(|i| 100 + ((i * 7 + 3) % 80)).collect();
    let replay_row = 96usize;

    // 0. Reference greedy continuation for `prompt` (prefill + 6 decode steps).
    let ref_tokens: Vec<u32> = {
        reference.activate_paged_seq(1).unwrap();
        let pref = match reference
            .prepare_scheduled_prefix(1, &prompt, &[], false, 0, 32)
            .unwrap()
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        // Prefill across the same `[0..replay_row]` + `[replay_row..len]` chunk
        // boundary that `inner` publishes and restores at so non-NAX GPUs (where
        // MLX `steel_gemm_splitk_axpby` split-K partitions and the prefill MoE
        // fallback depend on chunk length) compare identical reduction shapes.
        let _ = reference
            .run_scheduled_prefill_slice(1, &prompt, &pref, 0, replay_row, stream, true)
            .unwrap();
        let logits = reference
            .run_scheduled_prefill_slice(1, &prompt, &pref, replay_row, prompt.len(), stream, false)
            .unwrap()
            .expect("ref logits");
        let mut out = vec![argmax_row_logits(&logits, 0, vocab)];
        for _ in 0..6 {
            let last = *out.last().unwrap();
            let l = reference
                .run_paged_decode_step_batched(&[(1, last)])
                .unwrap();
            out.push(argmax_row_logits(&l, 0, vocab));
        }
        out
    };

    // 1. Prefill `prompt` on `inner` (publishing replay state at row 96), let it
    //    land durably on SSD, then drop its RAM copy so row 96 is disk-only.
    inner.activate_paged_seq(1).unwrap();
    let pref = match inner
        .prepare_scheduled_prefix(1, &prompt, &[], true, 0, 32)
        .unwrap()
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(1, &prompt, &pref, 0, prompt.len(), stream, true)
        .unwrap();
    inner.finalize_paged_turn(false, 0);

    let id_96 = inner
        .states_for_test()
        .entries()
        .find(|e| e.depth() == replay_row && e.tokens() == &prompt[..replay_row])
        .map(|e| e.id())
        .expect("entry at row 96 published");
    for _ in 0..120 {
        let _ = inner.tick_state_disk(Tick::Full { command_pages: 0 });
        if inner
            .states_for_test()
            .get(id_96)
            .and_then(|e| e.disk())
            .is_some_and(|c| c.landed && !c.chain_owed)
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        inner
            .states_for_test()
            .get(id_96)
            .and_then(|e| e.disk())
            .is_some_and(|c| c.landed && !c.chain_owed),
        "entry at row 96 must land durably on SSD"
    );

    let patient_query = VictimQuery {
        rights: TakeRights {
            units: true,
            waits_for_writes: true,
            reserves: Reserves::All,
            certain_reuse: CertainReuse::All,
            ..TakeRights::default()
        },
        need: Need {
            bytes: 1 << 30,
            ..Need::default()
        },
    };
    let drop_ram_for = |eng: &mut NemoChonkInner, id| {
        let victim = eng
            .victim_units(&patient_query, &[])
            .into_units()
            .into_iter()
            .find(|v| v.key == UnitKey::Store(id))
            .expect("entry must be listed as victim");
        let taken = eng.take_victim(&patient_query, &victim, &[]);
        assert_eq!(taken.outcome, FreeOutcome::Met);
        let entry = eng
            .states_for_test()
            .get(id)
            .expect("disk-only entry must remain indexed");
        assert!(entry.ram().is_none());
        assert!(entry.disk().is_some_and(|c| c.landed && !c.chain_owed));
    };
    drop_ram_for(&mut inner, id_96);

    let restore_bytes = inner.recurrent_state_bytes();
    assert!(restore_bytes > 0);
    let invalidations_before = inner
        .dflash2_state_status()
        .expect("state status")
        .invalidations;

    // 2. Subtest A: Governor refusal under tight memory budget during SSD restore.
    //    Block pool extent shrink (`growth_hold = true`) so no reclaimable
    //    victims remain, then hold RAII reservations consuming governor headroom
    //    down to `< restore_bytes` so `admit_ssd_state_restore` is genuinely
    //    refused by the MemoryGovernor BEFORE materializing GPU arrays.
    let gov = inner.memory_governor().expect("governor registered");
    inner.set_pool_growth_hold(true);
    let mut held_reservations = Vec::new();
    {
        let claim_handle = gov.open(whole_turn_spec(0), inner.memory_model());
        let _scope = Scope::enter(claim_handle.claim());
        let _ = gov.clear_free_pool();
        let mut chunk = gov.snapshot().headroom.max(1 << 20);
        while chunk >= 256 {
            while let Ok(res) = gov.try_reserve(chunk) {
                held_reservations.push(res);
            }
            chunk /= 2;
        }
        assert!(
            gov.try_reserve(restore_bytes).is_err(),
            "tight governor budget must leave < restore_bytes ({restore_bytes})"
        );
    }
    let denied_before = gov.snapshot().denied_reservations;

    inner.activate_paged_seq(10).unwrap();
    let refused_pref = match inner
        .prepare_scheduled_prefix(10, &prompt, &[], true, 0, 32)
        .expect("governor refusal on SSD restore must fall back cleanly without crashing")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready fallback under tight restore budget"),
    };
    assert!(
        gov.snapshot().denied_reservations > denied_before,
        "SSD restore must invoke MemoryGovernor admission before reading SSD state"
    );
    assert_ne!(
        refused_pref.match_source, "ssd_state",
        "tight governor budget must refuse SSD state restore instead of bypassing admission"
    );
    assert_eq!(refused_pref.effective_cached_prefix_len, 0);
    inner.release_scheduled_cache(10).unwrap();
    inner.set_pool_growth_hold(false);

    // Valid SSD entry MUST be preserved intact (not deleted as corrupt!).
    let entry_after_refusal = inner
        .states_for_test()
        .get(id_96)
        .expect("SSD entry must be preserved after governor refusal");
    assert!(entry_after_refusal.ram().is_none());
    assert!(
        entry_after_refusal
            .disk()
            .is_some_and(|c| c.landed && !c.chain_owed),
        "SSD copy must remain landed and durable after governor refusal"
    );
    assert_eq!(
        inner
            .dflash2_state_status()
            .expect("state status")
            .invalidations,
        invalidations_before,
        "governor refusal must not increment invalidations"
    );

    // Release headroom -> next restore MUST succeed as `"ssd_state"` with bit-exact parity!
    drop(held_reservations);
    inner.activate_paged_seq(11).unwrap();
    let recovered_pref = match inner
        .prepare_scheduled_prefix(11, &prompt, &[], true, 0, 32)
        .expect("SSD restore must succeed once governor headroom returns")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    assert_eq!(recovered_pref.match_source, "ssd_state");
    assert_eq!(recovered_pref.effective_cached_prefix_len, replay_row);
    let logits_a = inner
        .run_scheduled_prefill_slice(
            11,
            &prompt,
            &recovered_pref,
            replay_row,
            prompt.len(),
            stream,
            true,
        )
        .unwrap()
        .expect("restored suffix logits");
    let mut recovered_tokens = vec![argmax_row_logits(&logits_a, 0, vocab)];
    for _ in 0..6 {
        let last = *recovered_tokens.last().unwrap();
        let l = inner.run_paged_decode_step_batched(&[(11, last)]).unwrap();
        recovered_tokens.push(argmax_row_logits(&l, 0, vocab));
    }
    assert_eq!(
        recovered_tokens, ref_tokens,
        "recovered SSD restore after governor refusal must match cold reference bit-exact"
    );
    inner.finalize_paged_turn(false, 0);

    // 3. Subtest B: Injected Phase-2 MLX allocation failure during SSD decode.
    //    Drop RAM again so `id_96` is disk-only, then arm `NemoChonkDecodeAllocFaultGuard`.
    drop_ram_for(&mut inner, id_96);
    {
        let _fault = NemoChonkDecodeAllocFaultGuard::arm("injected Metal allocation failure");
        inner.activate_paged_seq(12).unwrap();
        let fault_pref = match inner
            .prepare_scheduled_prefix(12, &prompt, &[], true, 0, 32)
            .expect("decode allocation failure must fall back cleanly without crashing")
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready cold fallback"),
        };
        assert_ne!(fault_pref.match_source, "ssd_state");
        assert_eq!(fault_pref.effective_cached_prefix_len, 0);
        inner.release_scheduled_cache(12).unwrap();
    }

    // Valid SSD entry MUST still be preserved (NOT deleted as corrupt!).
    let entry_after_fault = inner
        .states_for_test()
        .get(id_96)
        .expect("SSD entry must be preserved after transient Phase-2 decode allocation error");
    assert!(entry_after_fault.ram().is_none());
    assert!(
        entry_after_fault
            .disk()
            .is_some_and(|c| c.landed && !c.chain_owed)
    );
    assert_eq!(
        inner
            .dflash2_state_status()
            .expect("state status")
            .invalidations,
        invalidations_before,
        "transient decode allocation failure must not delete or invalidate SSD entry"
    );

    // After fault clears, next restore succeeds from SSD bit-exact!
    inner.activate_paged_seq(13).unwrap();
    let post_fault_pref = match inner
        .prepare_scheduled_prefix(13, &prompt, &[], true, 0, 32)
        .expect("SSD restore must succeed after transient decode fault clears")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    assert_eq!(post_fault_pref.match_source, "ssd_state");
    assert_eq!(post_fault_pref.effective_cached_prefix_len, replay_row);
    let logits_b = inner
        .run_scheduled_prefill_slice(
            13,
            &prompt,
            &post_fault_pref,
            replay_row,
            prompt.len(),
            stream,
            true,
        )
        .unwrap()
        .expect("post-fault restored suffix logits");
    let mut post_fault_tokens = vec![argmax_row_logits(&logits_b, 0, vocab)];
    for _ in 0..6 {
        let last = *post_fault_tokens.last().unwrap();
        let l = inner.run_paged_decode_step_batched(&[(13, last)]).unwrap();
        post_fault_tokens.push(argmax_row_logits(&l, 0, vocab));
    }
    assert_eq!(
        post_fault_tokens, ref_tokens,
        "SSD restore after transient decode fault must match cold reference bit-exact"
    );
    inner.finalize_paged_turn(false, 0);

    // 4. Subtest C: Genuine corrupt / truncated binary payloads MUST still return
    //    `DecodeOutcome::Corrupt` in Phase 1 (even while Phase-2 alloc fault is armed).
    let (cfg, _) = load_config_from_dir(&ckpt.0).expect("load config");
    let mut state = NemoChonkRecurrentState::zeros(&cfg).expect("zeros state");
    state.seq_len = replay_row;
    let valid_bytes = state.encode_binary().expect("encode binary");

    {
        let _fault = NemoChonkDecodeAllocFaultGuard::arm("should not trigger before Phase 1");

        // Valid payload reaches Phase 2 and returns Materialize under armed fault.
        assert!(matches!(
            NemoChonkRecurrentState::try_decode_binary(&valid_bytes, &cfg, Some(replay_row)),
            DecodeOutcome::Materialize(_)
        ));

        // Truncated payload -> Corrupt.
        assert!(matches!(
            NemoChonkRecurrentState::try_decode_binary(
                &valid_bytes[..valid_bytes.len() - 1],
                &cfg,
                Some(replay_row)
            ),
            DecodeOutcome::Corrupt
        ));

        // Bad magic -> Corrupt.
        let mut bad_magic = valid_bytes.clone();
        bad_magic[0] ^= 0xFF;
        assert!(matches!(
            NemoChonkRecurrentState::try_decode_binary(&bad_magic, &cfg, Some(replay_row)),
            DecodeOutcome::Corrupt
        ));

        // Mismatched expected_seq_len -> Corrupt.
        assert!(matches!(
            NemoChonkRecurrentState::try_decode_binary(&valid_bytes, &cfg, Some(replay_row + 32)),
            DecodeOutcome::Corrupt
        ));

        // Trailing garbage bytes -> Corrupt.
        let mut trailing = valid_bytes.clone();
        trailing.push(0xAA);
        assert!(matches!(
            NemoChonkRecurrentState::try_decode_binary(&trailing, &cfg, Some(replay_row)),
            DecodeOutcome::Corrupt
        ));
    }

    // Without fault guard, valid payload decodes Ok.
    assert!(matches!(
        NemoChonkRecurrentState::try_decode_binary(&valid_bytes, &cfg, Some(replay_row)),
        DecodeOutcome::Ok(decoded) if decoded.seq_len == replay_row
    ));
}

#[tokio::test]
async fn active_peer_stale_disk_uses_step_closed_bounded_without_touching_open_peer() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("nc_step_closed_bounded"));
    let ssd_dir = TempDirGuard(unique_temp_dir("nc_step_closed_bounded_disk"));
    write_synthetic_checkpoint(
        &ckpt.0,
        4242,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = NemoChonkLoadOptions {
        kv_format: Some("bf16".to_string()),
        cache_disk: Some((64u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    inner.set_live_metal_disk_deferral_for_test(true);
    inner.set_deferred_disk_stale_interval_for_test(Some(Duration::from_millis(30)));

    let make_prompt = |seed: u32, len: usize| -> Vec<u32> {
        (0..len)
            .map(|i| 100 + ((i as u32 * 13 + seed * 31) % 70))
            .collect()
    };
    let stream = Stream::generation();

    // Open peer seq 1 stays open across both stale Tick::Full and stale finalize_paged_turn.
    let p_open = make_prompt(1, 112);
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).expect("activate open peer 1");
    let pref_1 = match inner
        .prepare_scheduled_prefix(1, &p_open, &[], true, 0, 32)
        .expect("prepare 1")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(1, &p_open, &pref_1, 0, p_open.len(), stream, true)
        .expect("prefill 1");

    // Complete closed peer seq 2 while peer 1 is open -> defers disk flush.
    let p2 = make_prompt(2, 112);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).expect("activate seq 2");
    let pref_2 = match inner
        .prepare_scheduled_prefix(2, &p2, &[], true, 0, 32)
        .expect("prepare 2")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(2, &p2, &pref_2, 0, p2.len(), stream, true)
        .expect("prefill 2");
    inner.scheduled_turn_closed(2);
    inner
        .activate_paged_seq(2)
        .expect("activate seq 2 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);
    assert_eq!(inner.disk_closed_bounded_runs_for_test(), 0);

    // Wait past staleness interval and fire regular active-peer Tick::Full:
    // must invoke `step_closed_bounded` (NOT unbounded `step_now`) and keep peer 1's open cursor alive.
    std::thread::sleep(Duration::from_millis(45));
    let _ = inner.tick_state_disk_live_metal_for_test(Tick::Full { command_pages: 0 });
    assert_eq!(
        inner.disk_closed_bounded_runs_for_test(),
        1,
        "active-peer stale Tick::Full must route through step_closed_bounded"
    );
    assert_eq!(
        inner.disk_cursor_count_for_test(),
        1,
        "open peer 1's cursor must remain alive after closed peer 2 drains"
    );

    // Complete another peer seq 3 past a fresh staleness deadline while peer 1 is still open:
    // `finalize_paged_turn` must also route through `step_closed_bounded`.
    let p3 = make_prompt(3, 112);
    inner.scheduled_turn_opened(3);
    inner.activate_paged_seq(3).expect("activate seq 3");
    let pref_3 = match inner
        .prepare_scheduled_prefix(3, &p3, &[], true, 0, 32)
        .expect("prepare 3")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };
    let _ = inner
        .run_scheduled_prefill_slice(3, &p3, &pref_3, 0, p3.len(), stream, true)
        .expect("prefill 3");
    std::thread::sleep(Duration::from_millis(45));
    inner.scheduled_turn_closed(3);
    inner
        .activate_paged_seq(3)
        .expect("activate seq 3 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);
    assert_eq!(
        inner.disk_closed_bounded_runs_for_test(),
        2,
        "active-peer stale finalize_paged_turn must route through step_closed_bounded"
    );
    assert_eq!(inner.disk_cursor_count_for_test(), 1);

    // Closing final peer 1 runs regular full `step_now` (not closed_bounded).
    inner.scheduled_turn_closed(1);
    inner
        .activate_paged_seq(1)
        .expect("activate seq 1 finalize");
    inner.finalize_paged_turn_live_metal_for_test(true, 0);
    assert_eq!(
        inner.disk_closed_bounded_runs_for_test(),
        2,
        "final idle peer close must run full step_now rather than step_closed_bounded"
    );
}

#[tokio::test]
async fn minimal_warmup_leaves_zero_dirty_state_and_preserves_adopted_ssd_tier() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("nc_warmup_clean"));
    let ssd_dir = TempDirGuard(unique_temp_dir("nc_warmup_clean_disk"));
    write_synthetic_checkpoint(
        &ckpt.0,
        4343,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    let opts = NemoChonkLoadOptions {
        kv_format: Some("bf16".to_string()),
        cache_disk: Some((64u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };

    // 1. Seed one durable prefix state on SSD and close cleanly.
    let prompt: Vec<u32> = (0..112).map(|i| 100 + ((i as u32 * 17 + 5) % 70)).collect();
    {
        let mut seed = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load seed");
        let stream = Stream::generation();
        seed.scheduled_turn_opened(1);
        seed.activate_paged_seq(1).expect("activate seed");
        let pref = match seed
            .prepare_scheduled_prefix(1, &prompt, &[], true, 0, 32)
            .expect("prepare seed")
        {
            ScheduledPrefixAdmission::Ready(p) => p,
            _ => panic!("expected Ready"),
        };
        let _ = seed
            .run_scheduled_prefill_slice(1, &prompt, &pref, 0, prompt.len(), stream, true)
            .expect("prefill seed");
        seed.scheduled_turn_closed(1);
        seed.activate_paged_seq(1).expect("activate seed finalize");
        seed.finalize_paged_turn(true, 0);
        let telemetry = seed.meta_snapshot().telemetry;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while telemetry.durable.load(Ordering::Relaxed) == 0 && std::time::Instant::now() < deadline
        {
            let _ = seed.tick_state_disk(Tick::Full { command_pages: 0 });
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            telemetry.durable.load(Ordering::Relaxed) >= 1,
            "seed state must land durably on SSD before reload"
        );
    }

    // 2. Reload with adopted SSD state and run `serving_scheduler_minimal` warmup.
    let inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("reload inner");
    let adopted_before = inner.retained_state_entries();
    assert!(
        adopted_before >= 1,
        "expected >= 1 adopted SSD prefix state before warmup"
    );
    let total_blocks_before = inner
        .paged_adapter()
        .expect("paged adapter")
        .block_telemetry()
        .expect("telemetry")
        .total_blocks;

    let progress = mlx_core::engine::load_progress::LoadProgressCell::detached();
    let (state, report) =
        mlx_core::engine::warmup::serving_scheduler_minimal(inner, &progress, true, 64)
            .expect("serving_scheduler_minimal must succeed cleanly on NemoChonkInner");
    let report = report.expect("warmup report must be present");
    assert!(report.steps > 0);
    assert_eq!(
        state.inner.retained_state_entries(),
        adopted_before,
        "warmup must preserve adopted SSD prefix states"
    );
    assert_eq!(
        state.inner.per_sequence_entries(),
        0,
        "warmup must leave zero per-sequence state entries behind"
    );
    assert_eq!(
        state
            .inner
            .paged_adapter()
            .expect("paged adapter")
            .block_telemetry()
            .expect("telemetry")
            .total_blocks,
        total_blocks_before,
        "warmup must preserve initial KV pool size"
    );
}

#[tokio::test]
async fn contended_prefill_yields_before_short_replay_tail_when_budget_exhausted() {
    let _lock = test_lock().lock().await;
    let _serial = ForceSerialGuard::set(None);
    let ckpt = TempDirGuard(unique_temp_dir("nc_replay_tail_yield"));
    write_synthetic_checkpoint(
        &ckpt.0,
        4444,
        CheckpointMode::Random {
            topk: 24,
            mtp_aligned: false,
            with_vision: false,
        },
    );

    // Also verify block-table bucketing helper exported from `forward`.
    assert_eq!(
        mlx_core::models::nemochonk::forward::bucket_block_table_width_for_test(1),
        64
    );
    assert_eq!(
        mlx_core::models::nemochonk::forward::bucket_block_table_width_for_test(65),
        128
    );
    assert_eq!(
        mlx_core::models::nemochonk::forward::bucket_block_table_width_for_test(129),
        256
    );
    assert_eq!(
        mlx_core::models::nemochonk::forward::bucket_block_table_width_for_test(300),
        512
    );

    // Prompt length 80 = 64-tok replay boundary + 16-tok (<= 32) replay tail.
    // With disk tier enabled and `reuse_cache = true`, publish boundary splits
    // [0..64) and [64..80). Under a tiny budget (`0.001 ms`), finishing [0..64)
    // exhausts the pass budget so `run_scheduled_prefill_pass` must yield
    // `Paused` BEFORE running the 16-token replay tail + lm_head!
    let ssd_dir = TempDirGuard(unique_temp_dir("nc_replay_tail_yield_disk"));
    let opts = NemoChonkLoadOptions {
        kv_format: Some("bf16".to_string()),
        cache_disk: Some((64u64 * 1024 * 1024).to_string()),
        persist_paged_cache: Some(true),
        cache_dir: Some(ssd_dir.0.to_string_lossy().into_owned()),
        ..Default::default()
    };
    let mut inner = NemoChonkInner::load_from_dir(&ckpt.0, Some(&opts)).expect("load inner");
    let stream = Stream::generation();
    let prompt: Vec<u32> = (0..80).map(|i| 100 + ((i as u32 * 11 + 3) % 70)).collect();
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).expect("activate seq 1");
    let pref = match inner
        .prepare_scheduled_prefix(1, &prompt, &[], true, 0, 32)
        .expect("prepare seq 1")
    {
        ScheduledPrefixAdmission::Ready(p) => p,
        _ => panic!("expected Ready"),
    };

    let first_pass = inner
        .run_scheduled_prefill_pass(
            1,
            &prompt,
            &pref,
            0,
            prompt.len(),
            stream,
            true,
            Some(0.001),
        )
        .expect("first pass");
    assert!(
        matches!(first_pass, ScheduledPrefillPass::Paused),
        "budget-exhausted pass at replay boundary must yield Paused before running 16-tok replay tail"
    );
    let chunks_after_first = inner.take_recorded_prefill_chunks_for_test();
    assert_eq!(
        chunks_after_first,
        vec![(0, 64)],
        "only [0..64) must have run in the budget-exhausted pass"
    );

    let second_pass = inner
        .run_scheduled_prefill_pass(
            1,
            &prompt,
            &pref,
            0,
            prompt.len(),
            stream,
            false,
            Some(0.001),
        )
        .expect("second pass");
    assert!(
        matches!(second_pass, ScheduledPrefillPass::Done(Some(_))),
        "next pass must complete the [64..80) replay tail and return logits"
    );
    let chunks_after_second = inner.take_recorded_prefill_chunks_for_test();
    assert_eq!(chunks_after_second, vec![(64, 80)]);
}
