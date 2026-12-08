//! Comprehensive synthetic integration tests for Hy4-flash DFly2-B6 wiring:
//!
//! 1. End-to-end greedy & sampled parity (scheduled, exclusive paged, exclusive
//!    flat), explicit `k = 1`, `1 < k < 6`, and `k = 6` acceptance/rollback, and
//!    thinking-budget enforcement.
//! 2. 4-lane concurrent `HybridScheduler` batching (distinct prompt lengths,
//!    mixed AR + DFly2 peers, mixed greedy + sampled), preemption + re-admission,
//!    mid-wave cancellation, and fault isolation (corrupted seed + batch -> solo
//!    retry).
//! 3. Prefix cache hit (warm continuation + RAM `PrefixState` hit -> suffix
//!    prefill seeding -> immediate step-0 drafting) and SSD `identity_text()`
//!    byte-for-byte parity with AR (`mtp off`).
//! 4. Companion discovery (including symlinked canonical parent layout), option
//!    precedence, explicit fail-hard validation, soft auto step-down via
//!    `check_auto_dfly2_fit`, `resolve_params`, `mtp_wave_row_cap`, and
//!    `Residency` metadata (`draft_kind`, `draft_bytes`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rand::SeedableRng;
use rand::rngs::StdRng;

use super::test_support::{
    DenseKind, Rng, Temp, TinyWeightsOpts, kquant_layer, mini_mtp_weights, tiny_cfg,
    tiny_engram_table, tiny_weights_opts,
};
use mlx_core::array::{DType, MxArray};
use mlx_core::cache_limit::coordinator;
use mlx_core::engine::backend::{ChatBackend, ChunkSink, PagedBackend, PagedPrefix, ResetScope};
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::hybrid_scheduler::{
    HybridSchedulerBackend, HybridSchedulerState, ScheduledProposalRequest, ScheduledVerifyCommit,
    ScheduledVerifyRow,
};
use mlx_core::engine::model_command::ModelCommand;
use mlx_core::engine::napi_glue::chat_stream_plumbing;
use mlx_core::engine::plan::SpeculativeKind;
use mlx_core::engine::types::{ChatConfig, ChatResult, ChatStreamChunk};
use mlx_core::model_thread::LoopControl;
use mlx_core::models::hy_v4_flash::bank::KqBank;
use mlx_core::models::hy_v4_flash::chat::{Inner, SpecDrafter};
use mlx_core::models::hy_v4_flash::config::{Attn, HyV4FlashConfig, LayerConfig};
use mlx_core::models::hy_v4_flash::dfly2::weights::{
    Dfly2AttentiveCorrectionWeights, Dfly2AttnWeights, Dfly2Experts, Dfly2HiddenCorrectionWeights,
    Dfly2LayerWeights, Dfly2MoeWeights, Dfly2MtpFusionWeights, Dfly2Weights,
};
use mlx_core::models::hy_v4_flash::dfly2::{
    Dfly2Config, Dfly2DraftModel, DraftRequest, discover_hy4_dfly2_candidates,
    estimate_resident_bytes, is_hy4_dfly2_dir,
};
use mlx_core::models::hy_v4_flash::model::Model;
use mlx_core::models::hy_v4_flash::moe::{AffineExperts, AffineProj, ExpertSource};
use mlx_core::models::hy_v4_flash::mtp::MtpLayer;
use mlx_core::models::hy_v4_flash::paged::PageGeometry;
use mlx_core::models::hy_v4_flash::persist::{Identity, config_digest, identity_text};
use mlx_core::models::hy_v4_flash::prefill::Grid;
use mlx_core::models::hy_v4_flash::rows::F8Table;
use mlx_core::models::hy_v4_flash::scan::{ENGRAM_TABLE, ExpertClass, ExpertLayer, Located, Scan};
use mlx_core::models::hy_v4_flash::sched::{Paged, TestDfly2FaultGuard, mtp_wave_row_cap};
use mlx_core::models::hy_v4_flash::store::{
    AutoDfly2Fit, CachePlan, Classes, DirectMode, Lease, MmapMode, Options, Sizes, Store,
    check_auto_dfly2_fit, profile,
};
use mlx_core::models::hy_v4_flash::weights::{Dense, quantize_sym_q8_array};
use mlx_core::moe_stream::budget::{Limits, ModelSize};
use mlx_core::moe_stream::io::{IoPool, ShardSet};
use mlx_core::stream::Stream;
use mlx_core::tokenizer::ChatMessage;
use mlx_core::transformer::paged_kv_cache_adapter::SeqId;
use mlx_core::utils::gguf::{GgufTensorInfo, GgufTensorType};
use mlx_core::utils::host::HostMemory;

pub(super) fn metal_available() -> bool {
    // SAFETY: pure process-wide Metal availability probe.
    unsafe { mlx_sys::mlx_metal_is_available() }
}

/// 6-layer synthetic Hy4 trunk with 3 indexed layers (`[1, 3, 5]`), Q8-aligned
/// dims (`% 32 == 0`) so `DenseKind::SymQ8` runs the exact row-invariant decode
/// kernels as production Hy4-flash, and `kv_row = 96 + 32 = 128` (`half = 64`,
/// valid paged `head_size`), matching the 3-layer DFly2-B6 layout.
fn tiny_6layer_cfg() -> HyV4FlashConfig {
    let mut cfg = tiny_cfg();
    cfg.context_length = 256;
    cfg.dense_ff = 32;
    cfg.mla = mlx_core::models::hy_v4_flash::config::MlaConfig {
        q_lora_rank: 32,
        kv_lora_rank: 96,
        qk_nope_dim: 32,
        rope_dim: 32,
        head_dim_qk: 64,
        head_dim_v: 32,
        scale: (64.0f32).sqrt().recip(),
    };
    cfg.rope_sections =
        mlx_core::models::hy_v4_flash::config::default_rope_sections(cfg.mla.rope_dim);
    cfg.indexer.head_dim = 64;
    cfg.engram.head_dim = 16;
    let kinds = [
        (Attn::Sliding, 4),
        (Attn::Indexed, 2),
        (Attn::Sliding, 4),
        (Attn::Indexed, 2),
        (Attn::Sliding, 4),
        (Attn::Indexed, 2),
    ];
    cfg.layers = kinds
        .iter()
        .enumerate()
        .map(|(il, &(attn, n_heads))| LayerConfig {
            attn,
            n_heads,
            rope_theta: if attn == Attn::Sliding { 1e4 } else { 1e7 },
            swiglu_limit: 0.5,
            dense_ffn: il == 0,
            engram: (il == 1).then_some(0),
            mtp: false,
        })
        .collect();
    cfg.n_layers = cfg.layers.len();
    cfg
}

const SIX_LAYER_CLASSES: [Option<ExpertClass>; 6] = [
    None,
    Some(ExpertClass::Q6kDown),
    Some(ExpertClass::Q4kDown),
    Some(ExpertClass::Q6kDown),
    Some(ExpertClass::Q4kDown),
    Some(ExpertClass::Q6kDown),
];

fn matching_dfly2_cfg(target: &HyV4FlashConfig) -> Dfly2Config {
    let cfg = Dfly2Config {
        block_size: 6,
        mask_token_id: (target.vocab_size - 1) as u32,
        vocab_size: target.vocab_size,
        hidden_size: target.dim,
        num_hidden_layers: 3,
        num_attention_heads: 2,
        rms_norm_eps: target.norm_eps,
        q_lora_rank: 32,
        kv_lora_rank: target.mla.kv_lora_rank,
        qk_nope_head_dim: target.mla.qk_nope_dim,
        qk_rope_head_dim: target.mla.rope_dim,
        v_head_dim: target.mla.head_dim_v,
        rope_theta: target.rope_theta,
        num_experts: 8,
        num_experts_per_tok: 3,
        moe_intermediate_size: 64,
        routed_expert_hidden_size: 64,
        num_shared_experts: 1,
        route_norm: true,
        router_scaling_factor: 3.998,
        swiglu_limit: 10.0,
        target_kv_layers: vec![1, 3, 5],
        target_index_topk: target.indexer.top_k,
        hidden_correction_intermediate_size: 32,
        attentive_correction_source_layer: 2,
        causal_block: false,
    };
    cfg.validate_against_target(target)
        .expect("synthetic DFly2 config matches target");
    cfg
}

fn f32_arr(vals: &[f32], shape: &[usize]) -> MxArray {
    let sh: Vec<i64> = shape.iter().map(|&x| x as i64).collect();
    MxArray::from_float32(vals, &sh).unwrap()
}

fn bf16_arr(vals: &[f32], shape: &[usize]) -> MxArray {
    f32_arr(vals, shape).astype(DType::BFloat16).unwrap()
}

fn symq8_or_bf16(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Dense {
    let a = bf16_arr(&rng.vec_f32(rows * cols, scale), &[rows, cols]);
    if cols.is_multiple_of(32) {
        quantize_sym_q8_array(&a).unwrap()
    } else {
        Dense::Array(a)
    }
}

pub(super) fn synthetic_dfly2_weights(cfg: &Dfly2Config, seed: u64) -> Dfly2Weights {
    let mut rng = Rng::new(seed);
    let d = cfg.hidden_size;
    let h = cfg.num_attention_heads;
    let q_lora = cfg.q_lora_rank;
    let kv_lora = cfg.kv_lora_rank;
    let kv_row = cfg.kv_row();
    let head_qk = cfg.head_dim_qk();
    let hv = h * cfg.v_head_dim;
    let e = cfg.num_experts;
    let ff = cfg.moe_intermediate_size;
    let lat = cfg.routed_expert_hidden_size;
    let hc_inter = cfg.hidden_correction_intermediate_size;
    let s = 0.2f32;

    let ones = |n: usize, r: &mut Rng| -> MxArray {
        let v: Vec<f32> = r.vec_f32(n, 0.25).into_iter().map(|x| 1.0 + x).collect();
        f32_arr(&v, &[n])
    };

    let mtp_fusion = Dfly2MtpFusionWeights {
        enorm: ones(d, &mut rng),
        hnorm: ones(d, &mut rng),
        gate: f32_arr(&rng.vec_f32(d, 0.5), &[d]),
        eh_proj: symq8_or_bf16(&mut rng, d, 2 * d, s),
    };

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for _ in 0..cfg.num_hidden_layers {
        let k_b = symq8_or_bf16(&mut rng, h * kv_lora, cfg.qk_nope_head_dim, s);
        let v_b = symq8_or_bf16(&mut rng, h * cfg.v_head_dim, kv_lora, s);
        let bias_v = rng.vec_f32(e, 0.3);
        let expert_bias = f32_arr(&bias_v, &[e]);

        let gate_up_bf16 = bf16_arr(&rng.vec_f32(e * 2 * ff * lat, 0.25), &[e, 2 * ff, lat]);
        let down_bf16 = bf16_arr(&rng.vec_f32(e * lat * ff, s), &[e, lat, ff]);
        let g_part = gate_up_bf16
            .slice(&[0, 0, 0], &[e as i64, ff as i64, lat as i64])
            .unwrap();
        let u_part = gate_up_bf16
            .slice(&[0, ff as i64, 0], &[e as i64, (2 * ff) as i64, lat as i64])
            .unwrap();
        let pg = AffineProj::quantize(&g_part, 64, 4).unwrap();
        let pu = AffineProj::quantize(&u_part, 64, 4).unwrap();
        let pd = AffineProj::quantize(&down_bf16, 64, 4).unwrap();
        let experts = Dfly2Experts::Affine4(AffineExperts::new([pg, pu, pd], 64, 4).unwrap());

        let mut self_attn = Dfly2AttnWeights {
            q_a_proj: symq8_or_bf16(&mut rng, q_lora, d, s),
            q_a_layernorm: ones(q_lora, &mut rng),
            q_b_proj: symq8_or_bf16(&mut rng, h * head_qk, q_lora, s),
            kv_a_proj_with_mqa: symq8_or_bf16(&mut rng, kv_row, d, s),
            kv_a_layernorm: ones(kv_lora, &mut rng),
            k_b,
            v_b,
            linear_gate: symq8_or_bf16(&mut rng, hv, d, s),
            o_proj: symq8_or_bf16(&mut rng, d, hv, s),
            post_proj_norm: ones(d, &mut rng),
            learnable_sink_param: f32_arr(&rng.vec_f32(h, 1.0), &[h]),
            q_kv_gate: None,
        };
        let mut mlp = Dfly2MoeWeights {
            gate: Dense::Array(f32_arr(&rng.vec_f32(e * d, 0.4), &[e, d])),
            expert_bias,
            expert_bias_host: bias_v,
            routed_down: symq8_or_bf16(&mut rng, lat, d, 0.25),
            routed_up: symq8_or_bf16(&mut rng, d, lat, s),
            experts,
            shared_gate: symq8_or_bf16(&mut rng, ff, d, 0.25),
            shared_up: symq8_or_bf16(&mut rng, ff, d, 0.25),
            shared_down: symq8_or_bf16(&mut rng, d, ff, s),
            combine_output_norm: ones(d, &mut rng),
            down_shared_gu: None,
        };
        self_attn.fuse().unwrap();
        mlp.fuse().unwrap();
        layers.push(Dfly2LayerWeights {
            input_layernorm: ones(d, &mut rng),
            self_attn,
            post_attention_layernorm: ones(d, &mut rng),
            mlp,
        });
    }

    let ac_k_b = symq8_or_bf16(&mut rng, h * kv_lora, cfg.qk_nope_head_dim, s);
    let ac_v_b = symq8_or_bf16(&mut rng, h * cfg.v_head_dim, kv_lora, s);
    let mut hidden_correction = Dfly2HiddenCorrectionWeights {
        hidden_norm: ones(d, &mut rng),
        embed_norm: ones(d, &mut rng),
        gate_proj: symq8_or_bf16(&mut rng, hc_inter, 2 * d, 0.25),
        up_proj: symq8_or_bf16(&mut rng, hc_inter, 2 * d, 0.25),
        down_proj: symq8_or_bf16(&mut rng, d, hc_inter, s),
        attention: Dfly2AttentiveCorrectionWeights {
            q_in: symq8_or_bf16(&mut rng, q_lora, 2 * d, s),
            q_a_layernorm: ones(q_lora, &mut rng),
            q_b_proj: symq8_or_bf16(&mut rng, h * head_qk, q_lora, s),
            kv_in: symq8_or_bf16(&mut rng, kv_row, 2 * d, s),
            kv_a_layernorm: ones(kv_lora, &mut rng),
            k_b: ac_k_b,
            v_b: ac_v_b,
            o_proj: symq8_or_bf16(&mut rng, d, hv, s),
            learnable_sink_param: f32_arr(&rng.vec_f32(h, 1.0), &[h]),
            block_gate: symq8_or_bf16(&mut rng, h, 2 * d, s),
            block_gate_bias: f32_arr(&rng.vec_f32(h * 16, 0.7), &[h, 16]),
            block_rel_bias: f32_arr(&rng.vec_f32(h * 16, 0.7), &[h, 16]),
            block_sink: f32_arr(&rng.vec_f32(h, 1.0), &[h]),
        },
        z_proj: None,
    };
    hidden_correction.fuse().unwrap();

    Dfly2Weights {
        cfg: cfg.clone(),
        mtp_fusion,
        layers,
        model_norm: ones(d, &mut rng),
        hidden_correction,
        read_bytes: 4096,
        bytes: 4096,
        guard: coordinator().register(0),
    }
}

/// Builds a synthetic 6-layer Hy4 `Inner` (either paged or flat, either AR or
/// DFly2-B6) using identical deterministic target weights so AR and DFly2 runs
/// share the exact same target model.
pub(super) fn build_tiny_hy4_inner(
    with_dfly2: bool,
    paged_mode: bool,
    want_lanes: usize,
) -> (Inner, HyV4FlashConfig, Temp) {
    let cfg = tiny_6layer_cfg();
    let cfg_out = cfg.clone();
    let mut rng = Rng::new(77);
    let mut exp_file = rng.bytes(1024);
    let experts: Vec<Option<ExpertLayer>> = SIX_LAYER_CLASSES
        .iter()
        .enumerate()
        .map(|(il, c)| c.map(|c| kquant_layer(&mut rng, &cfg.moe, il, c, 32, &mut exp_file)))
        .collect();
    let tmp = Temp::new("dfly2-integ");
    let exp_path = tmp.write("experts.bin", &exp_file);
    let engram_rows: u64 = cfg.engram.head_vocab_sizes.iter().sum();
    let engram_path = tmp.write(
        "engram.bin",
        &vec![0u8; engram_rows as usize * cfg.engram.head_dim],
    );
    let paths = vec![exp_path, engram_path];
    let shards = Arc::new(ShardSet::open(&paths).unwrap());
    let engram_loc = Located {
        shard: 1,
        data_offset: 0,
        info: GgufTensorInfo {
            name: ENGRAM_TABLE.into(),
            n_dims: 2,
            dims: vec![cfg.engram.head_dim as u64, engram_rows],
            tensor_type: GgufTensorType::MXFP8,
            offset: 0,
        },
    };
    let table = Arc::new(
        F8Table::open_with_options(Arc::clone(&shards), 1, &engram_loc, &cfg.engram, 1, 1).unwrap(),
    );
    let bank = Arc::new(
        KqBank::new_direct(
            IoPool::new(Arc::clone(&shards), 2).unwrap(),
            &cfg.moe,
            &experts,
        )
        .unwrap(),
    );
    let classes = Classes {
        layers: [3, 2],
        slot: bank.slot_bytes(),
    };
    let p = profile(15_812);
    let size = ModelSize {
        dense: 4 << 20,
        slot: classes.slot[0].max(classes.slot[1]),
        n_experts: cfg.moe.n_experts as u64,
        ctx: cfg.context_length as u64,
    };
    let b_ref = Arc::clone(&bank);
    let w_opts = TinyWeightsOpts {
        seed: 11,
        dense: DenseKind::SymQ8,
        shared_ff: 32,
        router_bias: true,
    };
    let model = Model::new(
        cfg.clone(),
        Box::new(tiny_weights_opts(&cfg, w_opts)),
        move |_| Ok(ExpertSource::Bank(Arc::clone(&b_ref))),
        Box::new(tiny_engram_table(&cfg.engram, 19)),
    )
    .unwrap();
    let drafter = if with_dfly2 {
        let dcfg = matching_dfly2_cfg(&cfg);
        let dw = synthetic_dfly2_weights(&dcfg, 31337);
        let dfly2 = Dfly2DraftModel::new(dw, Some(model.weights().output())).unwrap();
        SpecDrafter::Dfly2(Box::new(dfly2))
    } else {
        SpecDrafter::None
    };
    let lease = Lease::new(p, size, 64, classes, None, None, &bank);
    let store = Store {
        model,
        bank,
        table,
        scan: Scan {
            paths,
            cfg,
            tensors: HashMap::new(),
            experts,
            engram_table: engram_loc,
            mtp: None,
        },
        shards,
        dense_read: 0,
        dense_bytes: size.dense,
        sizes: Sizes {
            dense_trunk: size.dense,
            dense_mtp: 0,
            classes,
            n_experts: 8,
        },
        size,
        profile: p,
        ctx: 256,
        chunk: 32,
        lanes: want_lanes,
        row_cap: 12,
        mtp: false,
        bank_alloc_s: 0.0,
        max_memory: None,
        direct_budget: Some(1 << 30),
        rset_bounded: false,
        lease,
    };
    let grid = Grid::new(32, Vec::new()).unwrap();
    let inner = if paged_mode {
        let paged = Paged::open_with_lookahead(&store, drafter.max_lookahead()).unwrap();
        Inner::for_paged_test_with_drafter(store, drafter, grid, paged).unwrap()
    } else {
        Inner::for_flat_test_with_drafter(store, drafter, grid).unwrap()
    };
    (inner, cfg_out, tmp)
}

/// Builds a synthetic 6-layer Hy4 `Inner` in paged mode with a real `NativeMtp`
/// drafter (`blk.6`), matching `tiny_6layer_cfg()` plus one indexed MTP layer.
pub(super) fn build_tiny_hy4_native_mtp_inner(want_lanes: usize) -> (Inner, HyV4FlashConfig, Temp) {
    let mut cfg = tiny_6layer_cfg();
    let mut mtp_layer = cfg.layers[1].clone();
    mtp_layer.mtp = true;
    mtp_layer.engram = None;
    cfg.layers.push(mtp_layer);
    let cfg_out = cfg.clone();

    let mut rng = Rng::new(77);
    let mut exp_file = rng.bytes(1024);
    let experts: Vec<Option<ExpertLayer>> = SIX_LAYER_CLASSES
        .iter()
        .enumerate()
        .map(|(il, c)| c.map(|c| kquant_layer(&mut rng, &cfg.moe, il, c, 32, &mut exp_file)))
        .collect();
    let tmp = Temp::new("native-mtp-integ");
    let exp_path = tmp.write("experts.bin", &exp_file);
    let engram_rows: u64 = cfg.engram.head_vocab_sizes.iter().sum();
    let engram_path = tmp.write(
        "engram.bin",
        &vec![0u8; engram_rows as usize * cfg.engram.head_dim],
    );
    let paths = vec![exp_path, engram_path];
    let shards = Arc::new(ShardSet::open(&paths).unwrap());
    let engram_loc = Located {
        shard: 1,
        data_offset: 0,
        info: GgufTensorInfo {
            name: ENGRAM_TABLE.into(),
            n_dims: 2,
            dims: vec![cfg.engram.head_dim as u64, engram_rows],
            tensor_type: GgufTensorType::MXFP8,
            offset: 0,
        },
    };
    let table = Arc::new(
        F8Table::open_with_options(Arc::clone(&shards), 1, &engram_loc, &cfg.engram, 1, 1).unwrap(),
    );
    let bank = Arc::new(
        KqBank::new_direct(
            IoPool::new(Arc::clone(&shards), 2).unwrap(),
            &cfg.moe,
            &experts,
        )
        .unwrap(),
    );
    let classes = Classes {
        layers: [3, 2],
        slot: bank.slot_bytes(),
    };
    let p = profile(15_812);
    let size = ModelSize {
        dense: 4 << 20,
        slot: classes.slot[0].max(classes.slot[1]),
        n_experts: cfg.moe.n_experts as u64,
        ctx: cfg.context_length as u64,
    };
    let b_ref = Arc::clone(&bank);
    let w_opts = TinyWeightsOpts {
        seed: 11,
        dense: DenseKind::SymQ8,
        shared_ff: 32,
        router_bias: true,
    };
    let model = Model::new(
        cfg.clone(),
        Box::new(tiny_weights_opts(&cfg, w_opts)),
        move |_| Ok(ExpertSource::Bank(Arc::clone(&b_ref))),
        Box::new(tiny_engram_table(&cfg.engram, 19)),
    )
    .unwrap();
    let mw = mini_mtp_weights(&cfg, 99, 32, 4096);
    let mtp = MtpLayer::new(&cfg, mw, model.weights().token_embd()).unwrap();
    let mtp_bytes = mtp.bytes();
    let drafter = SpecDrafter::NativeMtp(Box::new(mtp));
    let lease = Lease::new(p, size, 64, classes, None, None, &bank);
    let store = Store {
        model,
        bank,
        table,
        scan: Scan {
            paths,
            cfg,
            tensors: HashMap::new(),
            experts,
            engram_table: engram_loc,
            mtp: None,
        },
        shards,
        dense_read: 0,
        dense_bytes: size.dense + mtp_bytes,
        sizes: Sizes {
            dense_trunk: size.dense,
            dense_mtp: mtp_bytes,
            classes,
            n_experts: 8,
        },
        size,
        profile: p,
        ctx: 256,
        chunk: 32,
        lanes: want_lanes,
        row_cap: 12,
        mtp: true,
        bank_alloc_s: 0.0,
        max_memory: None,
        direct_budget: Some(1 << 30),
        rset_bounded: false,
        lease,
    };
    let grid = Grid::new(32, Vec::new()).unwrap();
    let paged = Paged::open_with_lookahead(&store, drafter.max_lookahead()).unwrap();
    let inner = Inner::for_paged_test_with_drafter(store, drafter, grid, paged).unwrap();
    (inner, cfg_out, tmp)
}

fn msg_words(len: usize, seed: usize) -> Vec<ChatMessage> {
    let text = (0..len)
        .map(|i| format!("t{}", 1 + ((seed * 17 + i * 7) % 88)))
        .collect::<Vec<_>>()
        .join(" ");
    vec![
        serde_json::from_value(serde_json::json!({"role": "user", "content": text}))
            .expect("message"),
    ]
}

pub(super) fn msg_from_ids(ids: &[u32]) -> Vec<ChatMessage> {
    let text = ids
        .iter()
        .map(|&id| format!("t{id}"))
        .collect::<Vec<_>>()
        .join(" ");
    vec![
        serde_json::from_value(serde_json::json!({"role": "user", "content": text}))
            .expect("message"),
    ]
}

pub(super) fn chat_cfg(
    owner: &str,
    max_new_tokens: i32,
    enable_mtp: bool,
    temperature: f64,
) -> ChatConfig {
    ChatConfig {
        max_new_tokens: Some(max_new_tokens),
        temperature: Some(temperature),
        top_p: Some(0.95),
        enable_mtp: Some(enable_mtp),
        max_consecutive_tokens: Some(0),
        max_ngram_repeats: Some(0),
        reasoning_effort: Some("none".to_string()),
        cache_owner_id: Some(owner.to_string()),
        ..ChatConfig::default()
    }
}

/// Runs a single sync turn through `HybridSchedulerState` and returns the
/// `ChatResult` and generated token IDs (decoded back through the word-level
/// test tokenizer).
pub(super) fn run_scheduled_sync(
    state: &mut HybridSchedulerState<Inner>,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
) -> (ChatResult, Vec<u32>) {
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let (reply, mut result) = tokio::sync::oneshot::channel();
    let cmd = ChatCmd::SessionStart {
        messages,
        config,
        reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    };
    sender.send(ModelCommand::from_chat(cmd)).unwrap();
    drop(sender);
    let mut out = None;
    for _ in 0..512 {
        if let Ok(r) = result.try_recv() {
            out = Some(r.unwrap());
            break;
        }
        if matches!(state.drive(&mut receiver), LoopControl::Break) {
            if let Ok(r) = result.try_recv() {
                out = Some(r.unwrap());
            }
            break;
        }
    }
    let res = out.expect("scheduled turn did not finish");
    let tok = state.inner.tokenizer().unwrap();
    let ids = if res.text.trim().is_empty() {
        Vec::new()
    } else {
        tok.encode_sync(res.text.trim(), Some(false)).unwrap()
    };
    (res, ids)
}

/// Runs a single exclusive turn directly via `mlx_core::engine::session::session_start`
/// (which routes through `run_paged_dspark_turn` / `run_flat_dspark_turn` /
/// `run_paged_turn` / flat turn according to `execution_plan()`).
fn run_exclusive_turn(
    inner: &mut Inner,
    messages: Vec<ChatMessage>,
    config: ChatConfig,
) -> (ChatResult, Vec<u32>) {
    if inner.paged.is_some() {
        inner.activate_paged_seq(1).unwrap();
    }
    let res = mlx_core::engine::session::session_start(
        inner,
        messages,
        config,
        &Arc::new(AtomicBool::new(false)),
    )
    .unwrap();
    let tok = inner.tokenizer().unwrap();
    let ids = if res.text.trim().is_empty() {
        Vec::new()
    } else {
        tok.encode_sync(res.text.trim(), Some(false)).unwrap()
    };
    (res, ids)
}

fn greedy_ids(logits: &MxArray) -> Vec<u32> {
    let ids = logits.argmax(-1, Some(false)).unwrap();
    ids.eval();
    ids.to_int32().unwrap().iter().map(|&v| v as u32).collect()
}

pub(super) struct TestStream {
    pub(super) cmd: Option<ChatCmd>,
    pub(super) cancelled: Arc<AtomicBool>,
    rx: mlx_core::model_thread::StreamRx<ChatStreamChunk>,
    pub(super) chunks: Vec<ChatStreamChunk>,
    pub(super) done: Option<ChatStreamChunk>,
    pub(super) cancelled_err: bool,
}

impl TestStream {
    pub(super) fn new(messages: Vec<ChatMessage>, config: ChatConfig) -> Self {
        let (plumbing, rx) = chat_stream_plumbing();
        let cancelled = Arc::clone(&plumbing.cancelled);
        let cmd = ChatCmd::StreamSessionStart {
            messages,
            config,
            stream_tx: plumbing.stream_tx,
            cancelled: plumbing.cancelled,
        };
        Self {
            cmd: Some(cmd),
            cancelled,
            rx,
            chunks: Vec::new(),
            done: None,
            cancelled_err: false,
        }
    }

    pub(super) fn send(
        &mut self,
        tx: &tokio::sync::mpsc::UnboundedSender<ModelCommand<std::convert::Infallible>>,
    ) {
        let cmd = self.cmd.take().expect("send once");
        tx.send(ModelCommand::from_chat(cmd)).unwrap();
    }

    pub(super) fn poll(&mut self) -> bool {
        while let Ok(res) = self.rx.try_recv() {
            match res {
                Ok(chunk) => {
                    if chunk.done {
                        self.done = Some(chunk);
                    } else {
                        self.chunks.push(chunk);
                    }
                }
                Err(e) if e.reason == "chat session cancelled" => {
                    self.cancelled_err = true;
                }
                Err(e) => panic!("stream failed: {}", e.reason),
            }
        }
        self.done.is_some() || self.cancelled_err
    }

    pub(super) fn collected_ids(&self, inner: &Inner) -> Vec<u32> {
        let tok = inner.tokenizer().unwrap();
        let text: String = self.chunks.iter().map(|c| c.text.as_str()).collect();
        if text.trim().is_empty() {
            Vec::new()
        } else {
            tok.encode_sync(text.trim(), Some(false)).unwrap()
        }
    }
}

// ============================================================================
// Group 1: End-to-End Greedy & Sampled Parity + Exclusive Paged/Flat + Budget
// ============================================================================

#[test]
fn dfly2_scheduled_greedy_and_sampled_parity_plus_acceptance_lengths() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    const STEPS: usize = 16;
    let mk_prompt = || msg_words(24, 3);

    // 1. AR ground truth via HybridSchedulerState.
    let (ar_inner, _, _ar_tmp) = build_tiny_hy4_inner(false, true, 2);
    let mut ar_sched = HybridSchedulerState::new(ar_inner).unwrap();
    let (_, ar_tokens) = run_scheduled_sync(
        &mut ar_sched,
        mk_prompt(),
        chat_cfg("ar-solo", STEPS as i32, false, 0.0),
    );
    assert_eq!(ar_tokens.len(), STEPS);

    // 2. Scheduled DFly2 greedy parity via HybridSchedulerState.
    let (dfly_inner, _, _dfly_tmp) = build_tiny_hy4_inner(true, true, 2);
    assert!(dfly_inner.supports_scheduled_speculation());
    let mut dfly_sched = HybridSchedulerState::new(dfly_inner).unwrap();
    let (_, dfly_tokens) = run_scheduled_sync(
        &mut dfly_sched,
        mk_prompt(),
        chat_cfg("dfly-solo", STEPS as i32, true, 0.0),
    );
    assert_eq!(
        dfly_tokens, ar_tokens,
        "scheduled DFly2 greedy must match AR target bit-for-bit"
    );
    assert!(
        dfly_sched
            .inner
            .paged()
            .unwrap()
            .spec
            .dfly2_lanes()
            .is_empty(),
        "dfly2_lanes must be empty after completed turn"
    );

    // 3. Explicit k=1 (reject all 5), k=3 (partial accept 2, rollback 3), and
    //    k=6 (full accept 5, rollback 0) verify/commit + seed integrity check!
    let (mut inner, cfg, _tmp2) = build_tiny_hy4_inner(true, true, 2);
    let prompt_ids: Vec<u32> = (0..20u32).map(|i| 1 + ((i * 5 + 3) % 85)).collect();

    // Compute exact AR ground-truth tokens from prompt_ids (15 decode steps).
    inner.activate_paged_seq(1).unwrap();
    let pfx = inner
        .prime_prefix_state(&prompt_ids, false, 32, &[], 0)
        .unwrap();
    let mut t = greedy_ids(
        &inner
            .paged_prefill(&prompt_ids, &pfx, Stream::generation())
            .unwrap()
            .reshape(&[1, 1, -1])
            .unwrap(),
    )[0];
    let mut gt = vec![t];
    for _ in 0..14 {
        t = greedy_ids(&inner.run_paged_decode_step_batched(&[(1, t)]).unwrap())[0];
        gt.push(t);
    }
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);

    // Now run DFly2 prefill + forced cycles for k=1, k=3, k=6 on seq 2!
    let seq: SeqId = 2;
    inner.activate_paged_seq(seq).unwrap();
    let pfx = inner
        .prime_prefix_state(&prompt_ids, false, 32, &[], 0)
        .unwrap();
    assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
    let first_tok = greedy_ids(
        &inner
            .paged_prefill(&prompt_ids, &pfx, Stream::generation())
            .unwrap()
            .reshape(&[1, 1, -1])
            .unwrap(),
    )[0];
    assert_eq!(first_tok, gt[0]);

    let mut pos = prompt_ids.len();
    let mut cursor = 0usize; // gt[cursor] is current anchor
    let mut rng = StdRng::seed_from_u64(99);
    let greedy_params = inner.resolve_params(&chat_cfg("k-test", 16, true, 0.0));
    let wrong = |tok: u32| -> u32 { (tok + 1) % (cfg.vocab_size as u32 - 2) };

    for &want_k in &[1usize, 3usize, 6usize] {
        // First ensure real DFly2 proposal succeeds cleanly from current Dfly2Seed!
        assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
        let prop = inner
            .propose_scheduled(seq, gt[cursor], 5, &greedy_params, &mut rng, false)
            .unwrap();
        assert_eq!(prop.draft_ids.len(), 5);

        // Craft verify tokens with exact `want_k - 1` matching drafts so target
        // accepts exactly `want_k` rows (and rolls back `6 - want_k`).
        let mut verify_tokens = vec![gt[cursor]];
        for j in 0..5 {
            if j < want_k - 1 {
                verify_tokens.push(gt[cursor + 1 + j]);
            } else {
                verify_tokens.push(wrong(gt[cursor + 1 + j]));
            }
        }
        let logits = inner
            .run_scheduled_verify(&[ScheduledVerifyRow {
                seq_id: seq,
                first_position: pos as u32,
                tokens: verify_tokens,
                speculative: true,
            }])
            .unwrap();
        let target_toks = greedy_ids(&logits);
        assert_eq!(target_toks.len(), 6);
        for j in 0..want_k {
            assert_eq!(
                target_toks[j],
                gt[cursor + 1 + j],
                "k={want_k} row {j} mismatch"
            );
        }

        // Commit `keep = want_k`.
        let gen_before = inner
            .paged()
            .unwrap()
            .owners
            .get(seq)
            .unwrap()
            .block_table_gen();
        for r in inner
            .commit_scheduled_verify(&[ScheduledVerifyCommit {
                seq_id: seq,
                keep: want_k,
            }])
            .unwrap()
        {
            r.unwrap();
        }
        pos += want_k;
        cursor += want_k;
        assert_eq!(inner.owner_len(seq), pos);
        let lane = inner.paged().unwrap().spec.dfly2_lanes().get(&seq).unwrap();
        assert!(lane.pending_verify.is_none());
        let seed = lane.seed.as_ref().expect("seed updated on keep > 0");
        assert_eq!(seed.pos, pos);
        assert_eq!(
            seed.block_table_gen, gen_before,
            "rollback must not bump gen"
        );
    }

    // Verify keep=0 drops pending_verify while leaving prior seed untouched at `pos`.
    let prior_seed_pos = inner
        .paged()
        .unwrap()
        .spec
        .dfly2_lanes()
        .get(&seq)
        .unwrap()
        .seed
        .as_ref()
        .unwrap()
        .pos;
    assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
    inner
        .run_scheduled_verify(&[ScheduledVerifyRow {
            seq_id: seq,
            first_position: pos as u32,
            tokens: vec![gt[cursor], 1, 2, 3, 4, 5],
            speculative: true,
        }])
        .unwrap();
    for r in inner
        .commit_scheduled_verify(&[ScheduledVerifyCommit {
            seq_id: seq,
            keep: 0,
        }])
        .unwrap()
    {
        r.unwrap();
    }
    assert_eq!(inner.owner_len(seq), pos);
    assert_eq!(
        inner
            .paged()
            .unwrap()
            .spec
            .dfly2_lanes()
            .get(&seq)
            .unwrap()
            .seed
            .as_ref()
            .unwrap()
            .pos,
        prior_seed_pos
    );

    // 4. Sampled reproducibility for fixed RNG seed.
    let sampled_params = inner.resolve_params(&chat_cfg("sampled", 12, true, 0.85));
    let mut rng_a = StdRng::seed_from_u64(4242);
    let mut rng_b = StdRng::seed_from_u64(4242);
    assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
    let p_a = inner
        .propose_scheduled(seq, gt[cursor], 5, &sampled_params, &mut rng_a, false)
        .unwrap();
    inner.paged_mut().unwrap().spec.budget.close();
    assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
    let p_b = inner
        .propose_scheduled(seq, gt[cursor], 5, &sampled_params, &mut rng_b, false)
        .unwrap();
    assert_eq!(
        p_a.draft_ids, p_b.draft_ids,
        "fixed RNG seed must reproduce"
    );
    assert_eq!(p_a.draft_ids.len(), 5);
    assert_eq!(p_a.draft_dists.len(), 5);
    assert!(
        p_a.draft_ids
            .iter()
            .all(|&id| id >= 0 && (id as usize) < cfg.vocab_size)
    );

    // Also run sampled end-to-end through HybridSchedulerState.
    let (_, sampled_out) = run_scheduled_sync(
        &mut dfly_sched,
        mk_prompt(),
        chat_cfg("dfly-sampled", 10, true, 0.85),
    );
    assert_eq!(sampled_out.len(), 10);
    assert!(sampled_out.iter().all(|&id| (id as usize) < cfg.vocab_size));
}

#[test]
fn dfly2_exclusive_paged_and_flat_turns_match_ar_and_enforce_thinking_budget() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    const STEPS: usize = 12;
    let mk_prompt = || msg_words(22, 5);

    // 1. Exclusive paged AR vs exclusive paged DFly2 (`run_paged_dspark_turn`).
    let (mut ar_paged, _, _t1) = build_tiny_hy4_inner(false, true, 2);
    let (_, ar_paged_ids) = run_exclusive_turn(
        &mut ar_paged,
        mk_prompt(),
        chat_cfg("ep-ar", STEPS as i32, false, 0.0),
    );
    assert_eq!(ar_paged_ids.len(), STEPS);

    let (mut dfly_paged, _, _t2) = build_tiny_hy4_inner(true, true, 2);
    let (_, dfly_paged_ids) = run_exclusive_turn(
        &mut dfly_paged,
        mk_prompt(),
        chat_cfg("ep-dfly", STEPS as i32, true, 0.0),
    );
    assert_eq!(
        dfly_paged_ids, ar_paged_ids,
        "exclusive paged DFly2 turn must match AR bit-for-bit"
    );

    // 2. Exclusive flat AR vs exclusive flat DFly2 (`run_flat_dspark_turn`).
    let (mut ar_flat, _, _t3) = build_tiny_hy4_inner(false, false, 1);
    let (_, ar_flat_ids) = run_exclusive_turn(
        &mut ar_flat,
        mk_prompt(),
        chat_cfg("ef-ar", STEPS as i32, false, 0.0),
    );
    assert_eq!(ar_flat_ids.len(), STEPS);

    let (mut dfly_flat, _, _t4) = build_tiny_hy4_inner(true, false, 1);
    let (_, dfly_flat_ids) = run_exclusive_turn(
        &mut dfly_flat,
        mk_prompt(),
        chat_cfg("ef-dfly", STEPS as i32, true, 0.0),
    );
    assert_eq!(
        dfly_flat_ids, ar_flat_ids,
        "exclusive flat DFly2 turn must match AR bit-for-bit"
    );

    // Flat multi-turn prefix continuation (`cached_prefix_len > 0`).
    let mk_follow_up = || {
        let mut msgs = mk_prompt();
        msgs.push(
            serde_json::from_value(serde_json::json!({
                "role": "assistant",
                "content": dfly_flat_ids.iter().map(|i| format!("t{i}")).collect::<Vec<_>>().join(" ")
            }))
            .unwrap(),
        );
        msgs.extend(msg_words(6, 11));
        msgs
    };
    let (_, ar_flat_t2) = run_exclusive_turn(
        &mut ar_flat,
        mk_follow_up(),
        chat_cfg("ef-ar", 8, false, 0.0),
    );
    let (_, dfly_flat_t2) = run_exclusive_turn(
        &mut dfly_flat,
        mk_follow_up(),
        chat_cfg("ef-dfly", 8, true, 0.0),
    );
    assert_eq!(
        dfly_flat_t2, ar_flat_t2,
        "exclusive flat DFly2 continuation turn must match AR bit-for-bit"
    );

    // 3. Thinking-budget enforcement (`</think>` = token 94 forced cleanly on
    //    both exclusive paged and exclusive flat DFly2 turns).
    dfly_paged.reset_caches(ResetScope::Command).unwrap();
    dfly_flat.reset_caches(ResetScope::Command).unwrap();
    let think_cfg = ChatConfig {
        max_new_tokens: Some(12),
        temperature: Some(0.0),
        enable_mtp: Some(true),
        reasoning_effort: Some("high".to_string()),
        thinking_token_budget: Some(3),
        include_reasoning: Some(true),
        max_consecutive_tokens: Some(0),
        max_ngram_repeats: Some(0),
        ..ChatConfig::default()
    };
    let think_end_id = dfly_paged
        .tokenizer()
        .unwrap()
        .think_end(&think_cfg)
        .think_end_id
        .expect("test tokenizer exposes </think>");
    assert_eq!(think_end_id, 94);

    let (paged_think_res, _) = run_exclusive_turn(&mut dfly_paged, mk_prompt(), think_cfg.clone());
    assert!(
        paged_think_res.thinking.is_some(),
        "exclusive paged DFly2 must produce reasoning before thinking cut"
    );
    assert!(
        !paged_think_res.text.trim().is_empty(),
        "exclusive paged DFly2 must emit answer tokens after forced </think> cut"
    );
    assert!(paged_think_res.num_tokens <= 12);

    let (flat_think_res, _) = run_exclusive_turn(&mut dfly_flat, mk_prompt(), think_cfg);
    assert!(
        flat_think_res.thinking.is_some(),
        "exclusive flat DFly2 must produce reasoning before thinking cut"
    );
    assert!(
        !flat_think_res.text.trim().is_empty(),
        "exclusive flat DFly2 must emit answer tokens after forced </think> cut"
    );
    assert_eq!(
        paged_think_res.thinking, flat_think_res.thinking,
        "exclusive paged and flat DFly2 must produce identical thinking before cut"
    );
    assert_eq!(
        paged_think_res.text, flat_think_res.text,
        "exclusive paged and flat DFly2 must produce identical answer after cut"
    );
}

// ============================================================================
// Group 2: 4-Lane Concurrent HybridScheduler, Preemption, Cancel, Fault Isolation
// ============================================================================

#[test]
fn dfly2_four_lane_concurrent_mixed_ar_and_sampling_matches_ar() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    const STEPS: usize = 12;
    // Four distinct prompt lengths spanning < 32 and > 32 block boundaries.
    let prompt_specs = [(12usize, 1usize), (23, 2), (37, 3), (51, 4)];

    // Solo AR ground truth for lanes 0, 1, 2 (greedy).
    let (ar_inner, _, _ar_tmp) = build_tiny_hy4_inner(false, true, 4);
    let mut ar_sched = HybridSchedulerState::new(ar_inner).unwrap();
    let mut ar_gt = Vec::new();
    for (idx, &(len, seed)) in prompt_specs.iter().take(3).enumerate() {
        let (_, ids) = run_scheduled_sync(
            &mut ar_sched,
            msg_words(len, seed),
            chat_cfg(&format!("ar-{idx}"), STEPS as i32, false, 0.0),
        );
        assert_eq!(ids.len(), STEPS);
        ar_gt.push(ids);
    }

    // 4-lane concurrent DFly2 scheduler:
    // lane 0: DFly2 greedy, lane 1: DFly2 greedy, lane 2: AR peer, lane 3: DFly2 sampled.
    let (dfly_inner, cfg, _dfly_tmp) = build_tiny_hy4_inner(true, true, 4);
    assert_eq!(dfly_inner.paged().unwrap().lanes, 4);
    assert_eq!(
        dfly_inner.paged().unwrap().row_cap,
        24,
        "4-lane DFly2-B6 wave row cap must be 4 * 6 = 24"
    );
    let mut sched = HybridSchedulerState::new(dfly_inner).unwrap();

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut streams = vec![
        TestStream::new(
            msg_words(prompt_specs[0].0, prompt_specs[0].1),
            chat_cfg("l0", STEPS as i32, true, 0.0),
        ),
        TestStream::new(
            msg_words(prompt_specs[1].0, prompt_specs[1].1),
            chat_cfg("l1", STEPS as i32, true, 0.0),
        ),
        TestStream::new(
            msg_words(prompt_specs[2].0, prompt_specs[2].1),
            chat_cfg("l2", STEPS as i32, false, 0.0),
        ),
        TestStream::new(
            msg_words(prompt_specs[3].0, prompt_specs[3].1),
            chat_cfg("l3", STEPS as i32, true, 0.8),
        ),
    ];
    for s in &mut streams {
        s.send(&tx);
    }
    drop(tx);

    for _ in 0..1024 {
        if streams.iter_mut().all(TestStream::poll) {
            break;
        }
        if matches!(sched.drive(&mut rx), LoopControl::Break) {
            for s in &mut streams {
                s.poll();
            }
            break;
        }
    }
    assert!(
        streams.iter_mut().all(TestStream::poll),
        "all 4 concurrent lanes must finish"
    );

    for i in 0..3 {
        let got = streams[i].collected_ids(&sched.inner);
        assert_eq!(
            got, ar_gt[i],
            "lane {i} in 4-lane mixed AR+DFly2 wave must match solo AR bit-for-bit"
        );
    }
    let lane3_ids = streams[3].collected_ids(&sched.inner);
    assert_eq!(lane3_ids.len(), STEPS);
    assert!(lane3_ids.iter().all(|&id| (id as usize) < cfg.vocab_size));
    assert!(sched.inner.paged().unwrap().spec.dfly2_lanes().is_empty());
    assert!(sched.inner.paged().unwrap().spec.open.is_empty());
}

#[test]
fn dfly2_multilane_preemption_and_cancellation() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    // 1. Mid-wave cancellation of 1 lane in a 3-lane concurrent DFly2 wave:
    //    healthy peers finish bit-exact and cancelled lane leaves zero stale state.
    const STEPS: usize = 12;
    let prompt_specs = [(16usize, 10usize), (20, 20), (28, 30)];

    let (ar_inner, _, _t1) = build_tiny_hy4_inner(false, true, 3);
    let mut ar_sched = HybridSchedulerState::new(ar_inner).unwrap();
    let (_, ar0) = run_scheduled_sync(
        &mut ar_sched,
        msg_words(prompt_specs[0].0, prompt_specs[0].1),
        chat_cfg("c-ar0", STEPS as i32, false, 0.0),
    );
    let (_, ar2) = run_scheduled_sync(
        &mut ar_sched,
        msg_words(prompt_specs[2].0, prompt_specs[2].1),
        chat_cfg("c-ar2", STEPS as i32, false, 0.0),
    );

    let (dfly_inner, _, _t2) = build_tiny_hy4_inner(true, true, 3);
    let mut sched = HybridSchedulerState::new(dfly_inner).unwrap();

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut streams = vec![
        TestStream::new(
            msg_words(prompt_specs[0].0, prompt_specs[0].1),
            chat_cfg("c0", STEPS as i32, true, 0.0),
        ),
        TestStream::new(
            msg_words(prompt_specs[1].0, prompt_specs[1].1),
            chat_cfg("c1", STEPS as i32, true, 0.0),
        ),
        TestStream::new(
            msg_words(prompt_specs[2].0, prompt_specs[2].1),
            chat_cfg("c2", STEPS as i32, true, 0.0),
        ),
    ];
    for s in &mut streams {
        s.send(&tx);
    }
    drop(tx);

    let mut passes = 0usize;
    for _ in 0..1024 {
        if streams.iter_mut().all(TestStream::poll) {
            break;
        }
        passes += 1;
        if passes == 2 {
            streams[1].cancelled.store(true, Ordering::Relaxed);
        }
        if matches!(sched.drive(&mut rx), LoopControl::Break) {
            for s in &mut streams {
                s.poll();
            }
            break;
        }
    }
    assert!(streams.iter_mut().all(TestStream::poll));
    assert_eq!(streams[0].collected_ids(&sched.inner), ar0);
    assert_eq!(streams[2].collected_ids(&sched.inner), ar2);
    assert!(
        streams[1].cancelled_err
            || streams[1]
                .done
                .as_ref()
                .and_then(|d| d.finish_reason.as_deref())
                == Some("cancelled"),
        "lane 1 must terminate as cancelled"
    );
    assert!(sched.inner.paged().unwrap().spec.dfly2_lanes().is_empty());
    assert!(sched.inner.paged().unwrap().spec.open.is_empty());

    // 2. Preemption + re-admission mid-generation: preempt drops `dfly2_lanes`,
    //    re-admission recomputes and captures a fresh `Dfly2Seed`, finishing bit-exact.
    let (mut inner, _, _t3) = build_tiny_hy4_inner(true, true, 2);
    let prompt_ids: Vec<u32> = (0..18u32).map(|i| 1 + ((i * 9 + 2) % 85)).collect();

    // AR reference for 10 tokens.
    inner.activate_paged_seq(1).unwrap();
    let pfx = inner
        .prime_prefix_state(&prompt_ids, false, 32, &[], 0)
        .unwrap();
    let mut tok = greedy_ids(
        &inner
            .paged_prefill(&prompt_ids, &pfx, Stream::generation())
            .unwrap()
            .reshape(&[1, 1, -1])
            .unwrap(),
    )[0];
    let mut gt = vec![tok];
    for _ in 1..10 {
        tok = greedy_ids(&inner.run_paged_decode_step_batched(&[(1, tok)]).unwrap())[0];
        gt.push(tok);
    }
    inner.release_scheduled_cache(1).unwrap();
    inner.release_scheduled_recurrent_for(1);

    // Start seq 2, generate 4 tokens with DFly2, then preempt mid-generation!
    let seq: SeqId = 2;
    inner.activate_paged_seq(seq).unwrap();
    let pfx = inner
        .prime_prefix_state(&prompt_ids, true, 32, &[], 0)
        .unwrap();
    assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
    let mut anchor = greedy_ids(
        &inner
            .paged_prefill(&prompt_ids, &pfx, Stream::generation())
            .unwrap()
            .reshape(&[1, 1, -1])
            .unwrap(),
    )[0];
    let mut generated = vec![anchor];
    let params = inner.resolve_params(&chat_cfg("preempt", 10, true, 0.0));
    let mut rng = StdRng::seed_from_u64(7);
    while generated.len() < 4 {
        assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
        let prop = inner
            .propose_scheduled(seq, anchor, 5, &params, &mut rng, false)
            .unwrap();
        let mut toks = vec![anchor];
        toks.extend(prop.draft_ids.iter().map(|&x| x as u32));
        let target = greedy_ids(
            &inner
                .run_scheduled_verify(&[ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: inner.owner_len(seq) as u32,
                    tokens: toks.clone(),
                    speculative: true,
                }])
                .unwrap(),
        );
        let acc = toks[1..]
            .iter()
            .zip(&target)
            .take_while(|(d, t)| d == t)
            .count();
        generated.extend_from_slice(&toks[1..=acc]);
        generated.push(target[acc]);
        anchor = target[acc];
        for r in inner
            .commit_scheduled_verify(&[ScheduledVerifyCommit {
                seq_id: seq,
                keep: 1 + acc,
            }])
            .unwrap()
        {
            r.unwrap();
        }
    }
    assert!(inner.paged().unwrap().spec.dfly2_lanes().contains_key(&seq));

    // Preempt seq 2 cleanly.
    inner
        .preempt_scheduled_cache(
            seq,
            0,
            mlx_core::engine::scheduler::PreemptionMode::Recompute,
        )
        .unwrap();
    inner.release_scheduled_recurrent_for(seq);
    assert!(
        !inner.paged().unwrap().spec.dfly2_lanes().contains_key(&seq),
        "preempt must clear dfly2_lanes entry"
    );

    // Re-admit seq 2 with prompt + already-committed tokens (`generated[..generated.len()-1]`),
    // regenerate Dfly2Seed via final prefill slice, and finish bit-exact to 10 tokens!
    let mut replay_source = prompt_ids.clone();
    replay_source.extend_from_slice(&generated[..generated.len() - 1]);
    inner.activate_paged_seq(seq).unwrap();
    let pfx2 = inner
        .prime_prefix_state(&replay_source, true, 32, &[], 0)
        .unwrap();
    let cached2 = pfx2.effective_cached_prefix_len();
    assert!(
        inner
            .begin_scheduled_speculation(seq, cached2 as u32)
            .unwrap()
    );
    let replayed_anchor = greedy_ids(
        &inner
            .run_scheduled_prefill_slice(
                seq,
                &replay_source,
                &pfx2,
                cached2,
                replay_source.len(),
                Stream::generation(),
                false,
            )
            .unwrap()
            .unwrap()
            .reshape(&[1, 1, -1])
            .unwrap(),
    )[0];
    assert_eq!(replayed_anchor, anchor);
    assert!(
        inner
            .paged()
            .unwrap()
            .spec
            .dfly2_lanes()
            .get(&seq)
            .and_then(|l| l.seed.as_ref())
            .is_some(),
        "re-admission prefill must regenerate Dfly2Seed"
    );
    while generated.len() < 10 {
        assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
        let prop = inner
            .propose_scheduled(seq, anchor, 5, &params, &mut rng, false)
            .unwrap();
        let mut toks = vec![anchor];
        toks.extend(prop.draft_ids.iter().map(|&x| x as u32));
        let target = greedy_ids(
            &inner
                .run_scheduled_verify(&[ScheduledVerifyRow {
                    seq_id: seq,
                    first_position: inner.owner_len(seq) as u32,
                    tokens: toks.clone(),
                    speculative: true,
                }])
                .unwrap(),
        );
        let acc = toks[1..]
            .iter()
            .zip(&target)
            .take_while(|(d, t)| d == t)
            .count();
        generated.extend_from_slice(&toks[1..=acc]);
        generated.push(target[acc]);
        anchor = target[acc];
        for r in inner
            .commit_scheduled_verify(&[ScheduledVerifyCommit {
                seq_id: seq,
                keep: 1 + acc,
            }])
            .unwrap()
        {
            r.unwrap();
        }
    }
    generated.truncate(10);
    assert_eq!(
        generated, gt,
        "preempted and re-admitted DFly2 lane must match AR bit-for-bit"
    );
}

#[test]
fn dfly2_multilane_fault_isolation_seed_mismatch_and_batch_retry() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let (mut inner, _, _tmp) = build_tiny_hy4_inner(true, true, 3);
    let seqs: [SeqId; 3] = [1, 2, 3];
    let mut anchors = Vec::new();
    for (idx, &seq) in seqs.iter().enumerate() {
        let p: Vec<u32> = (0..(12 + idx * 5) as u32)
            .map(|i| 1 + ((i * 7 + seq * 3) % 85))
            .collect();
        inner.activate_paged_seq(seq).unwrap();
        let pfx = inner.prime_prefix_state(&p, false, 32, &[], 0).unwrap();
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        let a = greedy_ids(
            &inner
                .paged_prefill(&p, &pfx, Stream::generation())
                .unwrap()
                .reshape(&[1, 1, -1])
                .unwrap(),
        )[0];
        anchors.push(a);
    }

    let params = inner.resolve_params(&chat_cfg("fault", 16, true, 0.0));

    // Baseline clean 3-lane batched proposals.
    for &seq in &seqs {
        assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
    }
    let mut rngs = [
        StdRng::seed_from_u64(1),
        StdRng::seed_from_u64(2),
        StdRng::seed_from_u64(3),
    ];
    let [r0, r1, r2] = &mut rngs;
    let mut reqs = vec![
        ScheduledProposalRequest {
            seq_id: 1,
            anchor: anchors[0],
            max_drafts: 5,
            params: &params,
            rng: r0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 2,
            anchor: anchors[1],
            max_drafts: 5,
            params: &params,
            rng: r1,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 3,
            anchor: anchors[2],
            max_drafts: 5,
            params: &params,
            rng: r2,
            confidence: false,
        },
    ];
    let baseline: Vec<Vec<i32>> = inner
        .propose_scheduled_batch(&mut reqs)
        .into_iter()
        .map(|r| r.unwrap().draft_ids)
        .collect();
    assert!(baseline.iter().all(|d| d.len() == 5));
    inner.paged_mut().unwrap().spec.budget.close();

    // (a) Simulated Metal batch eval failure -> all 3 lanes recover cleanly via solo retry.
    {
        let _guard = TestDfly2FaultGuard::arm(Some("simulated Metal batch eval failure"), None);
        for &seq in &seqs {
            assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
        }
        let mut rngs2 = [
            StdRng::seed_from_u64(1),
            StdRng::seed_from_u64(2),
            StdRng::seed_from_u64(3),
        ];
        let [r0, r1, r2] = &mut rngs2;
        let mut reqs2 = vec![
            ScheduledProposalRequest {
                seq_id: 1,
                anchor: anchors[0],
                max_drafts: 5,
                params: &params,
                rng: r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 2,
                anchor: anchors[1],
                max_drafts: 5,
                params: &params,
                rng: r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 3,
                anchor: anchors[2],
                max_drafts: 5,
                params: &params,
                rng: r2,
                confidence: false,
            },
        ];
        let retried: Vec<Vec<i32>> = inner
            .propose_scheduled_batch(&mut reqs2)
            .into_iter()
            .map(|r| r.unwrap().draft_ids)
            .collect();
        assert_eq!(
            retried, baseline,
            "solo retry after batch failure must match clean batched proposals bit-for-bit"
        );
    }
    inner.paged_mut().unwrap().spec.budget.close();

    // (b) Simulated batch failure + solo failure on lane 2 -> ONLY lane 2 fails,
    //     lanes 1 and 3 survive via solo retry!
    {
        let _guard = TestDfly2FaultGuard::arm(
            Some("simulated Metal batch eval failure"),
            Some((2, "simulated solo lane 2 failure")),
        );
        for &seq in &seqs {
            assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
        }
        let mut rngs3 = [
            StdRng::seed_from_u64(1),
            StdRng::seed_from_u64(2),
            StdRng::seed_from_u64(3),
        ];
        let [r0, r1, r2] = &mut rngs3;
        let mut reqs3 = vec![
            ScheduledProposalRequest {
                seq_id: 1,
                anchor: anchors[0],
                max_drafts: 5,
                params: &params,
                rng: r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 2,
                anchor: anchors[1],
                max_drafts: 5,
                params: &params,
                rng: r1,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 3,
                anchor: anchors[2],
                max_drafts: 5,
                params: &params,
                rng: r2,
                confidence: false,
            },
        ];
        let out = inner.propose_scheduled_batch(&mut reqs3);
        assert_eq!(out[0].as_ref().unwrap().draft_ids, baseline[0]);
        assert!(out[1].is_err(), "lane 2 solo failure must be isolated");
        assert_eq!(out[2].as_ref().unwrap().draft_ids, baseline[2]);
    }
    inner.paged_mut().unwrap().spec.budget.close();

    // (c) Corrupt lane 2's `block_table_gen` before batch -> ONLY lane 2 fails,
    //     lanes 1 and 3 run cleanly in the batch without interruption!
    inner
        .paged_mut()
        .unwrap()
        .spec
        .dfly2_lanes_mut()
        .get_mut(&2)
        .unwrap()
        .seed
        .as_mut()
        .unwrap()
        .block_table_gen += 99;
    for &seq in &seqs {
        assert!(inner.reserve_scheduled_speculation(seq, 6).unwrap());
    }
    let mut rngs4 = [
        StdRng::seed_from_u64(1),
        StdRng::seed_from_u64(2),
        StdRng::seed_from_u64(3),
    ];
    let [r0, r1, r2] = &mut rngs4;
    let mut reqs4 = vec![
        ScheduledProposalRequest {
            seq_id: 1,
            anchor: anchors[0],
            max_drafts: 5,
            params: &params,
            rng: r0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 2,
            anchor: anchors[1],
            max_drafts: 5,
            params: &params,
            rng: r1,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 3,
            anchor: anchors[2],
            max_drafts: 5,
            params: &params,
            rng: r2,
            confidence: false,
        },
    ];
    let out = inner.propose_scheduled_batch(&mut reqs4);
    assert_eq!(out[0].as_ref().unwrap().draft_ids, baseline[0]);
    match &out[1] {
        Err(e) => assert!(
            e.reason.contains("block_table_gen"),
            "expected block_table_gen error on lane 2, got {}",
            e.reason
        ),
        Ok(_) => panic!("lane 2 with corrupted block_table_gen must fail"),
    }
    assert_eq!(out[2].as_ref().unwrap().draft_ids, baseline[2]);
}

// ============================================================================
// Group 3: Prefix Cache Hit & SSD Identity Parity with AR
// ============================================================================

#[test]
fn dfly2_prefix_cache_hit_and_ssd_identity_match_ar() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let (dfly_inner, cfg, _t1) = build_tiny_hy4_inner(true, true, 2);
    let (ar_inner, _, _t2) = build_tiny_hy4_inner(false, true, 2);

    // 1. SSD cache identity_text() for DFly2 MUST match AR byte-for-byte (`mtp off`).
    assert!(!dfly_inner.store.mtp);
    assert!(!dfly_inner.drafter.is_mtp());
    assert!(dfly_inner.drafter.is_dfly2());
    let page = PageGeometry::of(&cfg).unwrap();
    let shards = vec!["shard0-digest".to_string(), "shard1-digest".to_string()];
    let cdig = config_digest(&cfg);
    let ar_id = identity_text(&Identity {
        shards: &shards,
        config: cdig.clone(),
        page,
        window: cfg.window,
        mtp: ar_inner.drafter.is_mtp(),
        gpu: 0,
        vision_identity: None,
    });
    let dfly_id = identity_text(&Identity {
        shards: &shards,
        config: cdig.clone(),
        page,
        window: cfg.window,
        mtp: dfly_inner.drafter.is_mtp(),
        gpu: 0,
        vision_identity: None,
    });
    let mtp_id = identity_text(&Identity {
        shards: &shards,
        config: cdig,
        page,
        window: cfg.window,
        mtp: true,
        gpu: 0,
        vision_identity: None,
    });
    assert_eq!(
        dfly_id, ar_id,
        "DFly2 SSD cache identity_text() must match AR (`mtp off`) byte-for-byte"
    );
    assert!(dfly_id.contains("mtp off\n"));
    assert_ne!(dfly_id, mtp_id);

    // 2. Prefix cache hit via HybridScheduler:
    //    Turn 1 (40 tokens -> publishes checkpoint/prompt state at row 32).
    //    Turn 2a (warm continuation on same owner: cached > 0, suffix >= 1).
    //    Turn 2b (fresh owner sharing the first 32 tokens -> RAM PrefixState restore!).
    let prefix32: Vec<u32> = (0..32u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let mut prompt1 = prefix32.clone();
    prompt1.extend((0..8u32).map(|i| 10 + i));
    let mut prompt2_branch = prefix32.clone();
    prompt2_branch.extend((0..10u32).map(|i| 50 + i));

    let mut ar_sched = HybridSchedulerState::new(ar_inner).unwrap();
    let mut dfly_sched = HybridSchedulerState::new(dfly_inner).unwrap();

    // Turn 1 on both schedulers.
    let (_, ar_t1) = run_scheduled_sync(
        &mut ar_sched,
        msg_from_ids(&prompt1),
        chat_cfg("owner-a", 8, false, 0.0),
    );
    let (_, dfly_t1) = run_scheduled_sync(
        &mut dfly_sched,
        msg_from_ids(&prompt1),
        chat_cfg("owner-a", 8, true, 0.0),
    );
    assert_eq!(dfly_t1, ar_t1);
    assert!(
        dfly_sched.inner.paged().unwrap().published >= 1,
        "Turn 1 (40 tokens) must publish a prefix state at block boundary 32"
    );

    // Verify state parity (WindowRing, TokTail, and paged KV planes) between
    // AR (M=1 scalar Q8 decode) and DFly2 (M=6 2-MMA hi+lo NAX verify, ~5e-6
    // vs scalar; exact 0-ULP when NAX is disabled) after Turn 1 verify/rollback
    // cycles before Turn 2a warm continuation.
    {
        let nax_on = mlx_core::models::hy_v4_flash::moe::prefill_q8_nax_enabled();
        let f32_tol = if nax_on { 5e-4 } else { 0.0 };
        let f16_tol = if nax_on { 2e-3 } else { 0.0 };
        let ar_p = ar_sched.inner.paged().unwrap();
        let df_p = dfly_sched.inner.paged().unwrap();
        let ar_seq = ar_p.adapter.live_seq_ids()[0];
        let df_seq = df_p.adapter.live_seq_ids()[0];
        let ar_cell = ar_p.owners.get(ar_seq).unwrap();
        let df_cell = df_p.owners.get(df_seq).unwrap();
        assert_eq!(ar_cell.len(), df_cell.len());
        assert_eq!(ar_cell.recent(), df_cell.recent());
        assert_eq!(
            ar_p.adapter.request_tokens_for(ar_seq),
            df_p.adapter.request_tokens_for(df_seq)
        );
        for (li, (al, dl)) in ar_cell.layers().iter().zip(df_cell.layers()).enumerate() {
            match (al, dl) {
                (
                    mlx_core::models::hy_v4_flash::owner::CellLayer::Window(ar),
                    mlx_core::models::hy_v4_flash::owner::CellLayer::Window(dr),
                ) => {
                    let a_rows =
                        super::test_support::read_f32(ar.snapshot().unwrap().rows().unwrap());
                    let d_rows =
                        super::test_support::read_f32(dr.snapshot().unwrap().rows().unwrap());
                    let w = ar.width() as usize;
                    let a_tail = &a_rows[a_rows.len() - 8 * w..];
                    let d_tail = &d_rows[d_rows.len() - 8 * w..];
                    let (mabs, _) = super::test_support::error_stats(a_tail, d_tail);
                    assert!(
                        mabs <= f16_tol,
                        "L{li} WindowRing must match AR within {f16_tol:e}, got max_abs={mabs:e}"
                    );
                }
                (
                    mlx_core::models::hy_v4_flash::owner::CellLayer::Index(ai),
                    mlx_core::models::hy_v4_flash::owner::CellLayer::Index(di),
                ) => {
                    assert_eq!(ai.pooled_len(), di.pooled_len());
                    let at = super::test_support::read_f32(
                        ai.tail().snapshot().unwrap().rows().unwrap(),
                    );
                    let dt = super::test_support::read_f32(
                        di.tail().snapshot().unwrap().rows().unwrap(),
                    );
                    let w = ai.tail().rows().unwrap().shape_at(1).unwrap() as usize;
                    let a_open = &at[at.len() - 3 * w..];
                    let d_open = &dt[dt.len() - 3 * w..];
                    let (mabs, _) = super::test_support::error_stats(a_open, d_open);
                    assert!(
                        mabs <= f32_tol,
                        "L{li} TokTail open group must match AR within {f32_tol:e}, got max_abs={mabs:e}"
                    );
                }
                _ => panic!("mismatched layer types"),
            }
        }
        for pl in 0..3u32 {
            let (ak, av) = mlx_core::models::hy_v4_flash::paged::planes(&ar_p.adapter, pl).unwrap();
            let (dk, dv) = mlx_core::models::hy_v4_flash::paged::planes(&df_p.adapter, pl).unwrap();
            let a_bids = ar_p.adapter.block_table_for(ar_seq).unwrap().block_ids();
            let d_bids = df_p.adapter.block_table_for(df_seq).unwrap().block_ids();
            let ak_v = super::test_support::read_f32(&ak);
            let av_v = super::test_support::read_f32(&av);
            let dk_v = super::test_support::read_f32(&dk);
            let dv_v = super::test_support::read_f32(&dv);
            let half = ak.shape_at(1).unwrap() as usize;
            for pos in 0..ar_cell.len() {
                let a_slot = a_bids[pos / 32] as usize * 32 + (pos % 32);
                let d_slot = d_bids[pos / 32] as usize * 32 + (pos % 32);
                let (k_mabs, _) = super::test_support::error_stats(
                    &ak_v[a_slot * half..(a_slot + 1) * half],
                    &dk_v[d_slot * half..(d_slot + 1) * half],
                );
                assert!(
                    k_mabs <= f16_tol,
                    "PoolLayer {pl} K plane pos {pos} must match AR within {f16_tol:e}, got max_abs={k_mabs:e}"
                );
                let (v_mabs, _) = super::test_support::error_stats(
                    &av_v[a_slot * half..(a_slot + 1) * half],
                    &dv_v[d_slot * half..(d_slot + 1) * half],
                );
                assert!(
                    v_mabs <= f16_tol,
                    "PoolLayer {pl} V plane pos {pos} must match AR within {f16_tol:e}, got max_abs={v_mabs:e}"
                );
            }
        }
    }

    // Turn 2a: warm continuation on owner-a (cached = 40 + 7 = 47, suffix = 7).
    let mut prompt2_warm = prompt1.clone();
    prompt2_warm.extend_from_slice(&dfly_t1);
    prompt2_warm.extend([21, 22, 23, 24, 25, 26]);
    let (_, cold_ar_t2_warm) = run_scheduled_sync(
        &mut ar_sched,
        msg_from_ids(&prompt2_warm),
        chat_cfg("cold-ref", 10, false, 0.0),
    );
    let (res_ar_warm, ar_t2_warm) = run_scheduled_sync(
        &mut ar_sched,
        msg_from_ids(&prompt2_warm),
        chat_cfg("owner-a", 10, false, 0.0),
    );
    let (res_warm, dfly_t2_warm) = run_scheduled_sync(
        &mut dfly_sched,
        msg_from_ids(&prompt2_warm),
        chat_cfg("owner-a", 10, true, 0.0),
    );
    assert_eq!(
        dfly_t2_warm, ar_t2_warm,
        "warm continuation prefix-hit DFly2 turn must match AR bit-for-bit (cold={cold_ar_t2_warm:?}, ar_t1={ar_t1:?}, ar_cached={}, dfly_cached={})",
        res_ar_warm.cached_tokens, res_warm.cached_tokens
    );
    assert!(
        res_warm.cached_tokens > 0,
        "warm continuation must report cached_tokens > 0"
    );

    // Turn 2b: fresh owner-b hitting RAM PrefixState at 32 tokens + 10-token suffix!
    let restored_before = dfly_sched.inner.paged().unwrap().restored;
    let (_, ar_t2_branch) = run_scheduled_sync(
        &mut ar_sched,
        msg_from_ids(&prompt2_branch),
        chat_cfg("owner-b", 10, false, 0.0),
    );
    let (res_branch, dfly_t2_branch) = run_scheduled_sync(
        &mut dfly_sched,
        msg_from_ids(&prompt2_branch),
        chat_cfg("owner-b", 10, true, 0.0),
    );
    assert_eq!(
        dfly_t2_branch, ar_t2_branch,
        "RAM PrefixState-restored DFly2 turn must match AR bit-for-bit"
    );
    assert!(
        dfly_sched.inner.paged().unwrap().restored > restored_before,
        "owner-b must restore from published RAM PrefixState"
    );
    assert!(
        res_branch.cached_tokens >= 32,
        "owner-b must hit >= 32 cached prefix tokens, got {}",
        res_branch.cached_tokens
    );
}

// ============================================================================
// Group 4: Companion Discovery, Option Precedence, Soft Auto Step-Down & Params
// ============================================================================

fn write_fake_dfly2_dir(dir: &std::path::Path) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg_json = r#"{
        "architectures": ["HY4DFlyDraftModel"],
        "model_type": "hy4_angelspec_draft",
        "block_size": 6,
        "sample_from_anchor": false,
        "mask_token_id": 95,
        "vocab_size": 96,
        "hidden_size": 32,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "q_lora_rank": 32,
        "kv_lora_rank": 96,
        "qk_nope_head_dim": 32,
        "qk_rope_head_dim": 32,
        "v_head_dim": 32,
        "gated_mla": true,
        "gating_type": "elementwise",
        "learnable_sink": true,
        "attn_post_proj_norm": true,
        "rope_theta": 1e7,
        "draft_mlp_type": "moe",
        "num_experts": 8,
        "num_experts_per_tok": 3,
        "moe_intermediate_size": 64,
        "routed_expert_hidden_size": 64,
        "num_shared_experts": 1,
        "route_norm": true,
        "router_scaling_factor": 3.998,
        "swiglu_limit": 10.0,
        "sandwich_norm": true,
        "target_kv_layers": [1, 3, 5],
        "target_index_layer": [1, 3, 5],
        "target_index_topk": 16,
        "mtp_fusion": "slot0",
        "enable_hidden_correction": true,
        "hidden_correction_intermediate_size": 32,
        "attentive_correction": true,
        "attentive_correction_source_layer": -1,
        "attentive_correction_block_keys": true,
        "attentive_correction_block_mode": "gated",
        "attentive_correction_block_kv_in": "hidden_embed",
        "causal_block": false
    }"#;
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    // Minimal non-empty safetensors marker file for directory detection.
    std::fs::write(dir.join("model.safetensors"), b"{}").unwrap();
}

#[test]
fn dfly2_options_precedence_and_companion_discovery_with_symlinks() {
    // 1. DraftRequest::from_options precedence rules.
    for disable in ["", "  ", "none", "NONE", "off", "Off"] {
        assert_eq!(
            DraftRequest::from_options(Some(disable), Some("/some/auto".to_string()), Some(true)),
            DraftRequest::Disabled,
            "draft_model_path={disable:?} must disable DFly2"
        );
    }
    assert_eq!(
        DraftRequest::from_options(None, Some("/some/auto".to_string()), Some(false)),
        DraftRequest::Disabled,
        "auto_load_draft=false must disable auto discovery"
    );
    assert_eq!(
        DraftRequest::from_options(
            Some("/explicit/dfly2"),
            Some("/some/auto".to_string()),
            Some(false)
        ),
        DraftRequest::Explicit(PathBuf::from("/explicit/dfly2")),
        "explicit draft_model_path overrides auto_load_draft=false and auto_draft_model_path"
    );
    assert_eq!(
        DraftRequest::from_options(None, Some("/host/auto".to_string()), None),
        DraftRequest::Auto {
            auto_draft_model_path: Some("/host/auto".to_string()),
        }
    );
    assert_eq!(
        DraftRequest::from_options(None, None, Some(true)),
        DraftRequest::Auto {
            auto_draft_model_path: None,
        }
    );

    // 2. Discovery order: <model_dir>/draft > auto_draft_model_path > case-insensitive
    //    <parent>/hy4-flash-dfly2-b6 (including canonical symlinked parent!).
    let tmp = Temp::new("dfly2-discovery");
    let real_parent = tmp.join("real");
    let real_model = real_parent.join("hy4-flash-gguf");
    let sibling = real_parent.join("Hy4-Flash-DFly2-B6"); // mixed case!
    let auto_cand = tmp.join("host-auto-dfly2");
    let nested_draft = real_model.join("draft");
    std::fs::create_dir_all(&real_model).unwrap();
    write_fake_dfly2_dir(&sibling);
    write_fake_dfly2_dir(&auto_cand);
    assert!(is_hy4_dfly2_dir(&sibling));
    assert!(is_hy4_dfly2_dir(&auto_cand));

    // Symlink layout: `<tmp>/links/hy4-flash-gguf -> <tmp>/real/hy4-flash-gguf`
    // with NO sibling in `<tmp>/links/`, ONLY beside the canonical target!
    let links_parent = tmp.join("links");
    std::fs::create_dir_all(&links_parent).unwrap();
    let symlink_model = links_parent.join("hy4-flash-gguf");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&real_model, &symlink_model).unwrap();

    // Without nested draft: auto_draft_model_path precedes canonical sibling!
    #[cfg(unix)]
    {
        let auto_str = auto_cand.to_str().unwrap();
        let cands = discover_hy4_dfly2_candidates(&symlink_model, Some(auto_str));
        assert_eq!(
            cands.len(),
            2,
            "expected auto + canonical sibling: {cands:?}"
        );
        assert_eq!(
            std::fs::canonicalize(&cands[0]).unwrap(),
            std::fs::canonicalize(&auto_cand).unwrap()
        );
        assert_eq!(
            std::fs::canonicalize(&cands[1]).unwrap(),
            std::fs::canonicalize(&sibling).unwrap()
        );

        // Without auto_draft_model_path: finds canonical sibling across symlink!
        let cands_sib = discover_hy4_dfly2_candidates(&symlink_model, None);
        assert_eq!(cands_sib.len(), 1);
        assert_eq!(
            std::fs::canonicalize(&cands_sib[0]).unwrap(),
            std::fs::canonicalize(&sibling).unwrap()
        );

        // With <model_dir>/draft present: nested draft wins #1, then auto, then sibling!
        write_fake_dfly2_dir(&nested_draft);
        let cands_all = discover_hy4_dfly2_candidates(&symlink_model, Some(auto_str));
        assert_eq!(
            cands_all.len(),
            3,
            "expected nested > auto > sibling: {cands_all:?}"
        );
        assert_eq!(
            std::fs::canonicalize(&cands_all[0]).unwrap(),
            std::fs::canonicalize(&nested_draft).unwrap()
        );
        assert_eq!(
            std::fs::canonicalize(&cands_all[1]).unwrap(),
            std::fs::canonicalize(&auto_cand).unwrap()
        );
        assert_eq!(
            std::fs::canonicalize(&cands_all[2]).unwrap(),
            std::fs::canonicalize(&sibling).unwrap()
        );
    }

    // 3. Explicit bad / corrupt DFly2 path fails hard on load & validation.
    let bad_dir = tmp.join("bad-dfly2");
    std::fs::create_dir_all(&bad_dir).unwrap();
    assert!(!is_hy4_dfly2_dir(&bad_dir));
    assert!(Dfly2Config::load(&bad_dir).is_err());
    // Valid config but corrupt safetensors fails estimate_resident_bytes hard!
    assert!(estimate_resident_bytes(&sibling).is_err());
    // Target mismatch fails validate_against_target hard!
    let mut wrong_cfg = matching_dfly2_cfg(&tiny_6layer_cfg());
    wrong_cfg.target_kv_layers = vec![0, 1, 3]; // layer 0 is Sliding!
    assert!(
        wrong_cfg
            .validate_against_target(&tiny_6layer_cfg())
            .is_err()
    );
}

#[test]
fn dfly2_soft_auto_fit_mmap_stepdown_and_params_and_residency() {
    const GIB: u64 = 1 << 30;
    let cfg = tiny_6layer_cfg();
    let sizes = Sizes {
        dense_trunk: 8 * GIB,
        dense_mtp: GIB,
        classes: Classes {
            layers: [3, 2],
            slot: [16 << 20, 16 << 20],
        },
        n_experts: 8,
    };
    let opts = Options {
        max_context: Some(4096),
        chunk_cap: None,
        lanes: 1,
        serial: false,
        plan: CachePlan::Admit,
        max_memory: None,
        mtp: true,
        direct: DirectMode::Off,
        mmap: MmapMode::Auto,
        mmap_prewarm: MmapMode::Auto,
        mmap_chunk_max: 1024,
        extra_fixed_bytes: 0,
    };
    let limits = Limits::default();
    let mk_host = |physical: u64, used: u64| HostMemory {
        physical,
        free: physical.saturating_sub(used),
        anonymous: used,
        ..HostMemory::default()
    };

    // 1. >= 100 GiB Metal host where base fits Mmap, but adding 4 GiB DFly2
    //    pushes MmapMode::Auto out of Mmap -> MUST report `WouldDropMmap`!
    let opts_mmap_edge = Options {
        max_memory: Some(17 * GIB),
        ..opts.clone()
    };
    let host_tight_mmap = mk_host(128 * GIB, 20 * GIB);
    let mapped_bytes = 12 * GIB;
    let fit_drop = check_auto_dfly2_fit(
        &cfg,
        &sizes,
        false,
        4 * GIB,
        0,
        mapped_bytes,
        4096,
        &opts_mmap_edge,
        &limits,
        None,
        true,
        &host_tight_mmap,
        100 * GIB,
    );
    assert!(
        matches!(fit_drop, AutoDfly2Fit::WouldDropMmap { .. }),
        "auto DFly2 must step down cleanly when it would drop Mmap -> Streamed, got {fit_drop:?}"
    );

    // 2. Roomy 128 GiB host -> base & DFly2 both stay in Mmap -> `Fits`!
    let host_roomy = mk_host(128 * GIB, 20 * GIB);
    let fit_ok = check_auto_dfly2_fit(
        &cfg,
        &sizes,
        false,
        4 * GIB,
        0,
        mapped_bytes,
        4096,
        &opts,
        &limits,
        None,
        true,
        &host_roomy,
        100 * GIB,
    );
    assert_eq!(fit_ok, AutoDfly2Fit::Fits);

    // 3. Tight `max_memory` where adding DFly2 fails streamed admission -> `AdmissionFailed`!
    let opts_tight = Options {
        max_memory: Some(10 * GIB),
        mmap: MmapMode::Off,
        ..opts
    };
    let host_small = mk_host(32 * GIB, 4 * GIB);
    let fit_fail = check_auto_dfly2_fit(
        &cfg,
        &sizes,
        false,
        4 * GIB,
        0,
        mapped_bytes,
        4096,
        &opts_tight,
        &limits,
        None,
        true,
        &host_small,
        24 * GIB,
    );
    assert!(
        matches!(fit_fail, AutoDfly2Fit::AdmissionFailed { .. }),
        "expected AdmissionFailed, got {fit_fail:?}"
    );

    // 4. `resolve_params`, `execution_plan`, `mtp_wave_row_cap`, and `Residency` metadata.
    if !metal_available() {
        return;
    }
    let (dfly_paged, _, _t1) = build_tiny_hy4_inner(true, true, 4);
    let (dfly_flat, _, _t2) = build_tiny_hy4_inner(true, false, 1);

    let p_default = dfly_paged.resolve_params(&ChatConfig::default());
    assert!(p_default.enable_mtp);
    assert_eq!(p_default.mtp_depth, 5);
    assert!(!p_default.mtp_adaptive_depth);

    let p_off = dfly_paged.resolve_params(&ChatConfig {
        enable_mtp: Some(false),
        ..Default::default()
    });
    assert!(!p_off.enable_mtp);

    for (asked, want) in [(-1, 1), (0, 1), (1, 1), (3, 3), (5, 5), (9, 5)] {
        let p = dfly_paged.resolve_params(&ChatConfig {
            mtp_depth: Some(asked),
            mtp_adaptive_depth: Some(true),
            ..Default::default()
        });
        assert_eq!(p.mtp_depth, want, "mtp_depth={asked}");
        assert!(!p.mtp_adaptive_depth);
    }

    assert_eq!(
        mtp_wave_row_cap(12, 4, dfly_paged.drafter.max_lookahead(), false),
        24
    );
    let paged_spec = dfly_paged.execution_plan().speculative.unwrap();
    assert_eq!(paged_spec.kind, SpeculativeKind::DraftModel);
    assert!(paged_spec.supports_paged_attention);
    assert!(paged_spec.supports_streaming);

    let flat_spec = dfly_flat.execution_plan().speculative.unwrap();
    assert_eq!(flat_spec.kind, SpeculativeKind::DraftModel);
    assert!(!flat_spec.supports_paged_attention);
    assert!(flat_spec.supports_streaming);

    assert_eq!(dfly_paged.drafter.draft_kind().as_deref(), Some("dfly2-b6"));
    assert!(dfly_paged.drafter.draft_bytes().unwrap() > 0);
}

// ============================================================================
// Group 5: Codex Round 1 Regressions — Flat Cache-Salt & Context-Limit Clamps
// ============================================================================

#[test]
fn dfly2_flat_cache_salt_change_replays_full_prompt_without_dropping_turn1() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let cancelled = Arc::new(AtomicBool::new(false));
    let (mut dfly_flat, _, _t1) = build_tiny_hy4_inner(true, false, 1);

    // Turn 1: establish a live flat DFly2 session under salt "tenant-A".
    let mk_turn1 = || msg_words(20, 7);
    let mut cfg_a = chat_cfg("salt-flat", 6, true, 0.0);
    cfg_a.cache_salt = Some("tenant-A".to_string());
    let res1 =
        mlx_core::engine::session::session_start(&mut dfly_flat, mk_turn1(), cfg_a, &cancelled)
            .unwrap();
    let tok = dfly_flat.tokenizer().unwrap();
    let t1_ids = tok.encode_sync(res1.text.trim(), Some(false)).unwrap();
    assert_eq!(t1_ids.len(), 6);

    // Turn 2: call `session_continue` (delta continuation path `is_delta == true`)
    // with a DIFFERENT `cache_salt` ("tenant-B"). Must invalidate cache, report
    // `cached_tokens == 0`, prefill the FULL conversation (NOT dropping Turn 1),
    // and match a cold AR run on the exact same 3-message conversation bit-for-bit!
    let mk_msgs2 = || {
        let mut msgs = mk_turn1();
        msgs.push(
            serde_json::from_value(serde_json::json!({
                "role": "assistant",
                "content": t1_ids.iter().map(|i| format!("t{i}")).collect::<Vec<_>>().join(" ")
            }))
            .unwrap(),
        );
        msgs.extend(msg_words(8, 13));
        msgs
    };

    let mut cfg_b = chat_cfg("salt-flat", 8, true, 0.0);
    cfg_b.cache_salt = Some("tenant-B".to_string());
    let res2 =
        mlx_core::engine::session::session_continue(&mut dfly_flat, mk_msgs2(), cfg_b, &cancelled)
            .unwrap();
    let t2_ids = tok.encode_sync(res2.text.trim(), Some(false)).unwrap();
    assert_eq!(
        res2.cached_tokens, 0,
        "salt change on flat DFly2 continuation must NOT report Turn 1 as cached"
    );

    // Cold AR ground truth on the exact same 3-message conversation.
    let (mut ar_cold, _, _t2) = build_tiny_hy4_inner(false, false, 1);
    let (_, ar_t2_ids) =
        run_exclusive_turn(&mut ar_cold, mk_msgs2(), chat_cfg("cold-ar", 8, false, 0.0));
    assert_eq!(
        t2_ids, ar_t2_ids,
        "flat DFly2 continuation after cache_salt change must match cold AR bit-for-bit"
    );

    // Sanity check: Turn 3 with the SAME salt ("tenant-B") MUST hit the warm cache
    // AND still match cold AR bit-for-bit!
    let mk_msgs3 = || {
        let mut msgs = mk_msgs2();
        msgs.push(
            serde_json::from_value(serde_json::json!({
                "role": "assistant",
                "content": t2_ids.iter().map(|i| format!("t{i}")).collect::<Vec<_>>().join(" ")
            }))
            .unwrap(),
        );
        msgs.extend(msg_words(5, 19));
        msgs
    };

    let mut cfg_b2 = chat_cfg("salt-flat", 6, true, 0.0);
    cfg_b2.cache_salt = Some("tenant-B".to_string());
    let res3 =
        mlx_core::engine::session::session_continue(&mut dfly_flat, mk_msgs3(), cfg_b2, &cancelled)
            .unwrap();
    let t3_ids = tok.encode_sync(res3.text.trim(), Some(false)).unwrap();
    assert!(
        res3.cached_tokens > 0,
        "same-salt flat DFly2 continuation after salt switch must reuse cache"
    );

    let (mut ar_cold3, _, _t3) = build_tiny_hy4_inner(false, false, 1);
    let (_, ar_t3_ids) = run_exclusive_turn(
        &mut ar_cold3,
        mk_msgs3(),
        chat_cfg("cold-ar3", 6, false, 0.0),
    );
    assert_eq!(
        t3_ids, ar_t3_ids,
        "same-salt Turn 3 flat DFly2 continuation must match cold AR bit-for-bit"
    );
}

#[test]
fn dfly2_flat_and_paged_context_limit_clamps_sync_and_streaming() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    struct CaptureSink {
        chunks: std::sync::Mutex<Vec<ChatStreamChunk>>,
        errors: std::sync::Mutex<Vec<String>>,
    }
    impl ChunkSink for CaptureSink {
        fn send(&self, item: napi::Result<ChatStreamChunk>) {
            match item {
                Ok(c) => self.chunks.lock().unwrap().push(c),
                Err(e) => self.errors.lock().unwrap().push(e.reason),
            }
        }
    }

    let (mut dfly_flat, cfg, _t1) = build_tiny_hy4_inner(true, false, 1);
    let (mut ar_flat, _, _t2) = build_tiny_hy4_inner(false, false, 1);
    let (mut dfly_paged, _, _t3) = build_tiny_hy4_inner(true, true, 1);
    let ctx = cfg.context_length;
    assert_eq!(ctx, 256);

    let tok = dfly_flat.tokenizer().unwrap();
    let probe_cfg = chat_cfg("probe", 4, true, 0.0);
    let overhead = tok
        .apply_chat_template_with_config_for_test(&msg_words(1, 1), true, &probe_cfg, false)
        .unwrap()
        .len()
        - 1;

    // Test exact-limit (`ctx`), near-limit (`ctx - 1`), and 1-draft (`ctx - 2`)
    // prompts with `max_new_tokens = 6` (> remaining context!).
    for &(prompt_len, want_max_out) in &[(ctx, 1usize), (ctx - 1, 2usize), (ctx - 2, 3usize)] {
        let mk_msgs = || msg_words(prompt_len - overhead, prompt_len);
        let rendered = tok
            .apply_chat_template_with_config_for_test(&mk_msgs(), true, &probe_cfg, false)
            .unwrap();
        assert_eq!(
            rendered.len(),
            prompt_len,
            "constructed prompt must have exact rendered token length {prompt_len}"
        );

        // 1. Flat AR sync reference.
        ar_flat.reset_caches(ResetScope::Command).unwrap();
        let (ar_res, ar_ids) =
            run_exclusive_turn(&mut ar_flat, mk_msgs(), chat_cfg("ctx-ar", 6, false, 0.0));
        assert_eq!(ar_res.finish_reason, "length", "prompt_len={prompt_len} AR");
        assert_eq!(ar_ids.len(), want_max_out, "prompt_len={prompt_len} AR len");

        // 2. Flat DFly2 sync.
        dfly_flat.reset_caches(ResetScope::Command).unwrap();
        let (flat_res, flat_ids) = run_exclusive_turn(
            &mut dfly_flat,
            mk_msgs(),
            chat_cfg("ctx-flat-sync", 6, true, 0.0),
        );
        assert_eq!(
            flat_res.finish_reason, "length",
            "prompt_len={prompt_len} flat DFly2 sync finish_reason"
        );
        assert_eq!(
            flat_ids, ar_ids,
            "prompt_len={prompt_len} flat DFly2 sync must match AR bit-for-bit"
        );

        // 3. Flat DFly2 streaming (`session_start_stream`).
        dfly_flat.reset_caches(ResetScope::Command).unwrap();
        let sink = CaptureSink {
            chunks: std::sync::Mutex::new(Vec::new()),
            errors: std::sync::Mutex::new(Vec::new()),
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        mlx_core::engine::session::session_start_stream(
            &mut dfly_flat,
            mk_msgs(),
            chat_cfg("ctx-flat-stream", 6, true, 0.0),
            &sink,
            &cancelled,
        );
        let errs = sink.errors.lock().unwrap();
        assert!(
            errs.is_empty(),
            "prompt_len={prompt_len} flat DFly2 streaming must not error: {errs:?}"
        );
        let chunks = sink.chunks.lock().unwrap();
        let done = chunks
            .iter()
            .find(|c| c.done)
            .expect("streaming must emit terminal done chunk");
        assert_eq!(
            done.finish_reason.as_deref(),
            Some("length"),
            "prompt_len={prompt_len} flat DFly2 streaming finish_reason"
        );
        let stream_text: String = chunks
            .iter()
            .filter(|c| !c.done)
            .map(|c| c.text.as_str())
            .collect();
        let stream_ids = tok.encode_sync(stream_text.trim(), Some(false)).unwrap();
        assert_eq!(
            stream_ids, ar_ids,
            "prompt_len={prompt_len} flat DFly2 streaming tokens must match AR bit-for-bit"
        );

        // 4. Paged DFly2 sync.
        dfly_paged.reset_caches(ResetScope::Command).unwrap();
        let (paged_res, paged_ids) = run_exclusive_turn(
            &mut dfly_paged,
            mk_msgs(),
            chat_cfg("ctx-paged-sync", 6, true, 0.0),
        );
        assert_eq!(
            paged_res.finish_reason, "length",
            "prompt_len={prompt_len} paged DFly2 sync finish_reason"
        );
        assert_eq!(
            paged_ids, ar_ids,
            "prompt_len={prompt_len} paged DFly2 sync must match AR bit-for-bit"
        );
    }
}

// ============================================================================
// Group 6: Sampled-Rows Sparse Support & Early Two-Stage Engram Prefetch
// ============================================================================

#[test]
fn dfly2_scheduled_sampled_rows_sparse_and_early_engram_prefetch() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    // 1. `scheduled_sampled_rows()` must be true for DFly2 and false for NativeMtp & AR.
    let (dfly_check, _, _t_dfly) = build_tiny_hy4_inner(true, true, 2);
    let (mtp_check, _, _t_mtp) = build_tiny_hy4_native_mtp_inner(2);
    let (ar_check, _, _t_ar) = build_tiny_hy4_inner(false, true, 2);
    assert!(
        dfly_check.scheduled_sampled_rows(),
        "DFly2 must enable scheduled_sampled_rows"
    );
    assert!(
        !mtp_check.scheduled_sampled_rows(),
        "NativeMtp must keep scheduled_sampled_rows disabled"
    );
    assert!(
        !ar_check.scheduled_sampled_rows(),
        "AR must keep scheduled_sampled_rows disabled"
    );
    drop((dfly_check, mtp_check, ar_check));

    // 2. Scheduled DFly2 stochastic decode with top_k=20, temperature=0.7 emits
    //    `draft_sparse_dists` (no dense `draft_dists`) and executes cleanly through
    //    `HybridSchedulerState` (mixed sparse sampled + dense fallback + penalized).
    let (mut inner, cfg, _t_sp) = build_tiny_hy4_inner(true, true, 4);
    let p0: Vec<u32> = (0..20u32).map(|i| 1 + ((i * 5 + 1) % 85)).collect();
    let p1: Vec<u32> = (0..26u32).map(|i| 1 + ((i * 7 + 3) % 85)).collect();
    let mut anchors = Vec::new();
    for (seq, prompt) in [(1u32, &p0), (2u32, &p1)] {
        inner.activate_paged_seq(seq).unwrap();
        let pfx = inner.prime_prefix_state(prompt, false, 32, &[], 0).unwrap();
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        let first = greedy_ids(
            &inner
                .paged_prefill(prompt, &pfx, Stream::generation())
                .unwrap()
                .reshape(&[1, 1, -1])
                .unwrap(),
        )[0];
        anchors.push(first);
    }

    let mut sparse_chat = chat_cfg("sp", 12, true, 0.7);
    sparse_chat.top_k = Some(20);
    let sparse_params = inner.resolve_params(&sparse_chat);
    let sampled_rows_on = mlx_core::engine::dspark_turn::sampled_rows_take(&sparse_params);

    assert!(inner.reserve_scheduled_speculation(1, 6).unwrap());
    assert!(inner.reserve_scheduled_speculation(2, 6).unwrap());
    let mut rng0 = StdRng::seed_from_u64(501);
    let mut rng1 = StdRng::seed_from_u64(502);
    let mut reqs = vec![
        ScheduledProposalRequest {
            seq_id: 1,
            anchor: anchors[0],
            max_drafts: 5,
            params: &sparse_params,
            rng: &mut rng0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 2,
            anchor: anchors[1],
            max_drafts: 5,
            params: &sparse_params,
            rng: &mut rng1,
            confidence: false,
        },
    ];
    let props = inner.propose_scheduled_batch(&mut reqs);
    assert_eq!(props.len(), 2);
    for (lane_i, res) in props.into_iter().enumerate() {
        let prop = res.unwrap();
        assert_eq!(prop.draft_ids.len(), 5);
        assert!(prop.device_draft_ids.is_none());
        if sampled_rows_on {
            assert!(
                prop.draft_dists.is_empty(),
                "lane {lane_i} sparse proposal must not materialize dense draft_dists"
            );
            assert!(
                prop.draft_sparse_dists.is_empty(),
                "lane {lane_i} sparse proposal must stay on GPU without host bounce"
            );
            let sparse = prop
                .device_draft_sparse
                .expect("lane sparse proposal must carry DeviceSparseRows");
            assert!(
                sparse.ids.is_available() && sparse.probs.is_available(),
                "lane {lane_i} DeviceSparseRows must already be evaluated"
            );
            let host_sparse = sparse.host().unwrap();
            assert_eq!(host_sparse.len(), 5);
            for (step, sp) in host_sparse.iter().enumerate() {
                let (ids, probs) = sp.candidates();
                assert_eq!(ids.len(), 20);
                let sum: f64 = probs.iter().sum();
                assert!((sum - 1.0).abs() < 1e-5);
                assert!(
                    ids.contains(&prop.draft_ids[step]),
                    "lane {lane_i} step {step} draft token must lie in sparse support"
                );
            }
        }
    }
    drop(inner);

    // Multi-lane concurrent HybridScheduler run exercising sparse sampled-rows + fallbacks.
    const STEPS: usize = 12;
    let (sched_inner, _, _t_sched) = build_tiny_hy4_inner(true, true, 4);
    let mut sched = HybridSchedulerState::new(sched_inner).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut c0 = chat_cfg("sr0", STEPS as i32, true, 0.7);
    c0.top_k = Some(20);
    let mut c1 = chat_cfg("sr1", STEPS as i32, true, 0.7);
    c1.top_k = Some(20);
    let c2 = chat_cfg("sr2-dense", STEPS as i32, true, 0.7);
    let mut c3 = chat_cfg("sr3-pen", STEPS as i32, true, 0.7);
    c3.top_k = Some(20);
    c3.repetition_penalty = Some(1.1);

    let before_rows = mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.get());
    let mut streams = vec![
        TestStream::new(msg_words(16, 1), c0.clone()),
        TestStream::new(msg_words(22, 2), c1),
        TestStream::new(msg_words(18, 3), c2),
        TestStream::new(msg_words(20, 4), c3),
    ];
    for s in &mut streams {
        s.send(&tx);
    }
    drop(tx);
    for _ in 0..1024 {
        if streams.iter_mut().all(TestStream::poll) {
            break;
        }
        if matches!(sched.drive(&mut rx), LoopControl::Break) {
            for s in &mut streams {
                s.poll();
            }
            break;
        }
    }
    assert!(
        streams.iter_mut().all(TestStream::poll),
        "all 4 mixed stochastic lanes must finish cleanly"
    );
    for (i, s) in streams.iter().enumerate() {
        let ids = s.collected_ids(&sched.inner);
        assert_eq!(ids.len(), STEPS, "lane {i} token count");
        assert!(ids.iter().all(|&id| (id as usize) < cfg.vocab_size));
    }
    let after_rows = mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.get());
    if sampled_rows_on {
        assert!(
            after_rows > before_rows,
            "scheduled DFly2 top_k=20 must execute fused submit_sampled_rows ({before_rows} -> {after_rows})"
        );
    }

    // Exclusive paged & exclusive flat turns with top_k=20, temp=0.7 also route through device_sampled_rows.
    let (mut ex_paged, _, _t_ep) = build_tiny_hy4_inner(true, true, 2);
    let (mut ex_flat, _, _t_ef) = build_tiny_hy4_inner(true, false, 1);
    let before_ex = mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.get());
    let (_, ep_ids) = run_exclusive_turn(&mut ex_paged, msg_words(18, 7), c0.clone());
    let (_, ef_ids) = run_exclusive_turn(&mut ex_flat, msg_words(18, 7), c0);
    assert_eq!(ep_ids.len(), STEPS);
    assert_eq!(ef_ids.len(), STEPS);
    let after_ex = mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.get());
    if sampled_rows_on {
        assert!(
            after_ex >= before_ex + 2,
            "exclusive paged & flat DFly2 top_k=20 must use device_sampled_rows ({before_ex} -> {after_ex})"
        );
    }

    // 3. Early two-stage Engram prefetch: `propose_scheduled_batch` warms anchors (Stage 1)
    //    and arms full [anchor, drafts..] prefetch (Stage 2), consumed one-shot by `verify_scheduled`
    //    with ZERO additional Engram prefetches and bitwise identical verify logits!
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum SpyEv {
        Prefetch(usize, usize),
        Take,
        SyncRows(usize),
    }
    struct SpyEngram {
        inner: Arc<F8Table>,
        events: Arc<std::sync::Mutex<Vec<SpyEv>>>,
    }
    impl mlx_core::models::hy_v4_flash::rows::EngramRows for SpyEngram {
        fn rows(&self, layer: usize, ids: &[u32]) -> napi::Result<Vec<f32>> {
            self.events.lock().unwrap().push(SpyEv::SyncRows(layer));
            self.inner.rows(layer, ids)
        }
        fn prefetch(
            &self,
            layer: usize,
            ids: &[u32],
        ) -> napi::Result<Option<mlx_core::models::hy_v4_flash::rows::PrefetchHandle>> {
            self.events
                .lock()
                .unwrap()
                .push(SpyEv::Prefetch(layer, ids.len()));
            self.inner.prefetch(layer, ids)
        }
        fn take_prefetched(
            &self,
            handle: mlx_core::models::hy_v4_flash::rows::PrefetchHandle,
        ) -> napi::Result<Vec<f32>> {
            self.events.lock().unwrap().push(SpyEv::Take);
            self.inner.take_prefetched(handle)
        }
        fn cache_enabled(&self) -> bool {
            self.inner.cache_enabled()
        }
    }

    let build_spy_dfly2_inner = || -> (Inner, Arc<std::sync::Mutex<Vec<SpyEv>>>, Temp) {
        let cfg = tiny_6layer_cfg();
        let mut rng = Rng::new(77);
        let mut exp_file = rng.bytes(1024);
        let experts: Vec<Option<ExpertLayer>> = SIX_LAYER_CLASSES
            .iter()
            .enumerate()
            .map(|(il, c)| c.map(|c| kquant_layer(&mut rng, &cfg.moe, il, c, 32, &mut exp_file)))
            .collect();
        let tmp = Temp::new("dfly2-engram-prefetch");
        let exp_path = tmp.write("experts.bin", &exp_file);
        let engram_rows: u64 = cfg.engram.head_vocab_sizes.iter().sum();
        let engram_bytes: Vec<u8> = (0..(engram_rows as usize * cfg.engram.head_dim))
            .map(|i| ((i * 37 + 13) % 120) as u8)
            .collect();
        let engram_path = tmp.write("engram.bin", &engram_bytes);
        let paths = vec![exp_path, engram_path];
        let shards = Arc::new(ShardSet::open(&paths).unwrap());
        let engram_loc = Located {
            shard: 1,
            data_offset: 0,
            info: GgufTensorInfo {
                name: ENGRAM_TABLE.into(),
                n_dims: 2,
                dims: vec![cfg.engram.head_dim as u64, engram_rows],
                tensor_type: GgufTensorType::MXFP8,
                offset: 0,
            },
        };
        let table = Arc::new(
            F8Table::open_with_options(Arc::clone(&shards), 1, &engram_loc, &cfg.engram, 256, 2)
                .unwrap(),
        );
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let spy = SpyEngram {
            inner: Arc::clone(&table),
            events: Arc::clone(&events),
        };
        let bank = Arc::new(
            KqBank::new_direct(
                IoPool::new(Arc::clone(&shards), 2).unwrap(),
                &cfg.moe,
                &experts,
            )
            .unwrap(),
        );
        let classes = Classes {
            layers: [3, 2],
            slot: bank.slot_bytes(),
        };
        let p = profile(15_812);
        let size = ModelSize {
            dense: 4 << 20,
            slot: classes.slot[0].max(classes.slot[1]),
            n_experts: cfg.moe.n_experts as u64,
            ctx: cfg.context_length as u64,
        };
        let b_ref = Arc::clone(&bank);
        let w_opts = TinyWeightsOpts {
            seed: 11,
            dense: DenseKind::SymQ8,
            shared_ff: 32,
            router_bias: true,
        };
        let model = Model::new(
            cfg.clone(),
            Box::new(tiny_weights_opts(&cfg, w_opts)),
            move |_| Ok(ExpertSource::Bank(Arc::clone(&b_ref))),
            Box::new(spy),
        )
        .unwrap();
        let dcfg = matching_dfly2_cfg(&cfg);
        let dw = synthetic_dfly2_weights(&dcfg, 31337);
        let dfly2 = Dfly2DraftModel::new(dw, Some(model.weights().output())).unwrap();
        let drafter = SpecDrafter::Dfly2(Box::new(dfly2));
        let lease = Lease::new(p, size, 64, classes, None, None, &bank);
        let store = Store {
            model,
            bank,
            table,
            scan: Scan {
                paths,
                cfg,
                tensors: HashMap::new(),
                experts,
                engram_table: engram_loc,
                mtp: None,
            },
            shards,
            dense_read: 0,
            dense_bytes: size.dense,
            sizes: Sizes {
                dense_trunk: size.dense,
                dense_mtp: 0,
                classes,
                n_experts: 8,
            },
            size,
            profile: p,
            ctx: 256,
            chunk: 32,
            lanes: 2,
            row_cap: 12,
            mtp: false,
            bank_alloc_s: 0.0,
            max_memory: None,
            direct_budget: Some(1 << 30),
            rset_bounded: false,
            lease,
        };
        let grid = Grid::new(32, Vec::new()).unwrap();
        let paged = Paged::open_with_lookahead(&store, drafter.max_lookahead()).unwrap();
        let inner = Inner::for_paged_test_with_drafter(store, drafter, grid, paged).unwrap();
        (inner, events, tmp)
    };

    let (mut armed_inner, armed_events, _t_a) = build_spy_dfly2_inner();
    let (mut unarmed_inner, unarmed_events, _t_u) = build_spy_dfly2_inner();
    let n_cols = tiny_6layer_cfg().engram.n_cols();

    let mut armed_anchors = Vec::new();
    let mut unarmed_anchors = Vec::new();
    for (seq, prompt) in [(1u32, &p0), (2u32, &p1)] {
        armed_inner.activate_paged_seq(seq).unwrap();
        let pfx = armed_inner
            .prime_prefix_state(prompt, false, 32, &[], 0)
            .unwrap();
        assert!(armed_inner.begin_scheduled_speculation(seq, 0).unwrap());
        armed_anchors.push(
            greedy_ids(
                &armed_inner
                    .paged_prefill(prompt, &pfx, Stream::generation())
                    .unwrap()
                    .reshape(&[1, 1, -1])
                    .unwrap(),
            )[0],
        );

        unarmed_inner.activate_paged_seq(seq).unwrap();
        let pfx = unarmed_inner
            .prime_prefix_state(prompt, false, 32, &[], 0)
            .unwrap();
        assert!(unarmed_inner.begin_scheduled_speculation(seq, 0).unwrap());
        unarmed_anchors.push(
            greedy_ids(
                &unarmed_inner
                    .paged_prefill(prompt, &pfx, Stream::generation())
                    .unwrap()
                    .reshape(&[1, 1, -1])
                    .unwrap(),
            )[0],
        );
    }
    assert_eq!(armed_anchors, unarmed_anchors);

    let greedy_params = armed_inner.resolve_params(&chat_cfg("engram-pre", 8, true, 0.0));
    assert!(armed_inner.reserve_scheduled_speculation(1, 6).unwrap());
    assert!(armed_inner.reserve_scheduled_speculation(2, 6).unwrap());
    armed_events.lock().unwrap().clear();

    let mut r0 = StdRng::seed_from_u64(1);
    let mut r1 = StdRng::seed_from_u64(2);
    let mut reqs = vec![
        ScheduledProposalRequest {
            seq_id: 1,
            anchor: armed_anchors[0],
            max_drafts: 5,
            params: &greedy_params,
            rng: &mut r0,
            confidence: false,
        },
        ScheduledProposalRequest {
            seq_id: 2,
            anchor: armed_anchors[1],
            max_drafts: 5,
            params: &greedy_params,
            rng: &mut r1,
            confidence: false,
        },
    ];
    let props: Vec<_> = armed_inner
        .propose_scheduled_batch(&mut reqs)
        .into_iter()
        .map(Result::unwrap)
        .collect();
    // Stage 1 (2 anchor tokens * n_cols) + Stage 2 (12 verify tokens * n_cols) must have fired!
    assert_eq!(
        *armed_events.lock().unwrap(),
        vec![
            SpyEv::Prefetch(0, 2 * n_cols),
            SpyEv::Prefetch(0, 12 * n_cols)
        ],
        "propose_scheduled_batch must fire Stage-1 anchor warm + Stage-2 full verify prefetch"
    );

    let verify_rows = vec![
        ScheduledVerifyRow {
            seq_id: 1,
            first_position: p0.len() as u32,
            tokens: std::iter::once(armed_anchors[0])
                .chain(props[0].draft_ids.iter().map(|&d| d as u32))
                .collect(),
            speculative: true,
        },
        ScheduledVerifyRow {
            seq_id: 2,
            first_position: p1.len() as u32,
            tokens: std::iter::once(armed_anchors[1])
                .chain(props[1].draft_ids.iter().map(|&d| d as u32))
                .collect(),
            speculative: true,
        },
    ];

    // Armed verify: must reuse Stage-2 handles directly with ZERO new Prefetch or SyncRows!
    armed_events.lock().unwrap().clear();
    let armed_logits = armed_inner.run_scheduled_verify(&verify_rows).unwrap();
    assert_eq!(
        *armed_events.lock().unwrap(),
        vec![SpyEv::Take],
        "verify_scheduled must consume armed DecodeEngramPrefetch without re-prefetching"
    );

    // Unarmed reference verify (clear any armed prefetch and run fresh): must be bitwise identical!
    assert!(unarmed_inner.reserve_scheduled_speculation(1, 6).unwrap());
    assert!(unarmed_inner.reserve_scheduled_speculation(2, 6).unwrap());
    unarmed_inner.store.model.clear_decode_engram();
    unarmed_events.lock().unwrap().clear();
    let unarmed_logits = unarmed_inner.run_scheduled_verify(&verify_rows).unwrap();
    assert_eq!(
        *unarmed_events.lock().unwrap(),
        vec![SpyEv::Prefetch(0, 12 * n_cols), SpyEv::Take],
    );

    let armed_bits: Vec<u32> = super::test_support::read_f32(&armed_logits)
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let unarmed_bits: Vec<u32> = super::test_support::read_f32(&unarmed_logits)
        .into_iter()
        .map(f32::to_bits)
        .collect();
    assert_eq!(
        armed_bits, unarmed_bits,
        "early armed Engram prefetch must produce bitwise identical verify logits"
    );
}

#[test]
fn dfly2_async_head_multi_lane_parity_and_rollback_safety() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    let p0: Vec<u32> = (0..18u32).map(|i| 1 + ((i * 5 + 3) % 85)).collect();
    let p1: Vec<u32> = (0..22u32).map(|i| 1 + ((i * 7 + 11) % 85)).collect();

    // 1. Direct async_head=true vs async_head=false multi-lane verify+accept+commit parity
    //    and verification that async_head=true emits 0 blocking stats::evals inside verify.
    let (mut async_inner, _, _t_async) = build_tiny_hy4_inner(true, true, 2);
    let (mut sync_inner, _, _t_sync) = build_tiny_hy4_inner(true, true, 2);

    let mut async_anchors = Vec::new();
    let mut sync_anchors = Vec::new();
    for (seq, prompt) in [(1u32, &p0), (2u32, &p1)] {
        async_inner.activate_paged_seq(seq).unwrap();
        let pfx = async_inner
            .prime_prefix_state(prompt, false, 32, &[], 0)
            .unwrap();
        assert!(async_inner.begin_scheduled_speculation(seq, 0).unwrap());
        async_anchors.push(
            greedy_ids(
                &async_inner
                    .paged_prefill(prompt, &pfx, Stream::generation())
                    .unwrap()
                    .reshape(&[1, 1, -1])
                    .unwrap(),
            )[0],
        );

        sync_inner.activate_paged_seq(seq).unwrap();
        let pfx = sync_inner
            .prime_prefix_state(prompt, false, 32, &[], 0)
            .unwrap();
        assert!(sync_inner.begin_scheduled_speculation(seq, 0).unwrap());
        sync_anchors.push(
            greedy_ids(
                &sync_inner
                    .paged_prefill(prompt, &pfx, Stream::generation())
                    .unwrap()
                    .reshape(&[1, 1, -1])
                    .unwrap(),
            )[0],
        );
    }
    assert_eq!(async_anchors, sync_anchors);

    let greedy_params = async_inner.resolve_params(&chat_cfg("async-head", 12, true, 0.0));
    let make_props = |inner: &mut Inner, anchors: &[u32]| {
        assert!(inner.reserve_scheduled_speculation(1, 6).unwrap());
        assert!(inner.reserve_scheduled_speculation(2, 6).unwrap());
        let mut r0 = StdRng::seed_from_u64(42);
        let mut r1 = StdRng::seed_from_u64(43);
        let mut reqs = vec![
            ScheduledProposalRequest {
                seq_id: 1,
                anchor: anchors[0],
                max_drafts: 5,
                params: &greedy_params,
                rng: &mut r0,
                confidence: false,
            },
            ScheduledProposalRequest {
                seq_id: 2,
                anchor: anchors[1],
                max_drafts: 5,
                params: &greedy_params,
                rng: &mut r1,
                confidence: false,
            },
        ];
        inner
            .propose_scheduled_batch(&mut reqs)
            .into_iter()
            .map(Result::unwrap)
            .collect::<Vec<_>>()
    };

    let props_a = make_props(&mut async_inner, &async_anchors);
    let props_s = make_props(&mut sync_inner, &sync_anchors);
    assert_eq!(props_a[0].draft_ids, props_s[0].draft_ids);
    assert_eq!(props_a[1].draft_ids, props_s[1].draft_ids);

    let verify_rows = vec![
        ScheduledVerifyRow {
            seq_id: 1,
            first_position: p0.len() as u32,
            tokens: std::iter::once(async_anchors[0])
                .chain(props_a[0].draft_ids.iter().map(|&d| d as u32))
                .collect(),
            speculative: true,
        },
        ScheduledVerifyRow {
            seq_id: 2,
            first_position: p1.len() as u32,
            tokens: std::iter::once(async_anchors[1])
                .chain(props_a[1].draft_ids.iter().map(|&d| d as u32))
                .collect(),
            speculative: true,
        },
    ];

    let ev_a0 = mlx_core::models::hy_v4_flash::stats::thread_evals();
    let logits_a = async_inner
        .verify_scheduled_inner(&verify_rows, true)
        .unwrap();
    let ev_a_delta = mlx_core::models::hy_v4_flash::stats::thread_evals() - ev_a0;
    assert_eq!(
        ev_a_delta, 0,
        "async_head=true direct DFly2 verify must emit 0 blocking stats::evals inside verify"
    );
    assert_eq!(
        mlx_core::models::hy_v4_flash::stats::deferred(),
        0,
        "async_head=true must flush all deferred arrays non-blockingly"
    );

    // Collapse verify + greedy accept into ONE single GPU eval (just like execute_speculative_rows).
    let accept_toks_a = logits_a.argmax(-1, None).unwrap();
    MxArray::eval_arrays(&[&accept_toks_a]).unwrap();
    let bits_a: Vec<u32> = super::test_support::read_f32(&logits_a)
        .into_iter()
        .map(f32::to_bits)
        .collect();

    // Sync baseline (verify_scheduled uses async_head=false).
    let ev_s0 = mlx_core::models::hy_v4_flash::stats::thread_evals();
    let logits_s = sync_inner.verify_scheduled(&verify_rows).unwrap();
    let ev_s_delta = mlx_core::models::hy_v4_flash::stats::thread_evals() - ev_s0;
    assert_eq!(
        ev_s_delta, 1,
        "sync verify_scheduled must preserve its 1 blocking head eval contract"
    );
    let bits_s: Vec<u32> = super::test_support::read_f32(&logits_s)
        .into_iter()
        .map(f32::to_bits)
        .collect();
    assert_eq!(
        bits_a, bits_s,
        "async_head=true verify logits must match sync verify bit-for-bit"
    );

    // 2. Rollback safety after async_head=true verify: simulate an accept-stage error
    //    (synchronize + keep=0 rollback on both lanes), confirm KV/cells rewind cleanly
    //    to pre-verify positions, then re-verify + partial-commit and confirm exact parity!
    let (mut rb_inner, _, _t_rb) = build_tiny_hy4_inner(true, true, 2);
    for (seq, prompt) in [(1u32, &p0), (2u32, &p1)] {
        rb_inner.activate_paged_seq(seq).unwrap();
        let pfx = rb_inner
            .prime_prefix_state(prompt, false, 32, &[], 0)
            .unwrap();
        assert!(rb_inner.begin_scheduled_speculation(seq, 0).unwrap());
        let _ = rb_inner
            .paged_prefill(prompt, &pfx, Stream::generation())
            .unwrap();
    }
    let _ = make_props(&mut rb_inner, &async_anchors);
    let _in_flight_logits = rb_inner.verify_scheduled_inner(&verify_rows, true).unwrap();
    // Simulate accept failure before eval_scheduled_verify_arrays: drain GPU, then keep=0.
    mlx_core::array::synchronize();
    let rb_commits = rb_inner
        .commit_scheduled_verify(&[
            ScheduledVerifyCommit { seq_id: 1, keep: 0 },
            ScheduledVerifyCommit { seq_id: 2, keep: 0 },
        ])
        .unwrap();
    assert!(rb_commits.iter().all(Result::is_ok));
    assert_eq!(rb_inner.owner_len(1), p0.len());
    assert_eq!(rb_inner.owner_len(2), p1.len());
    assert!(rb_inner.paged().unwrap().spec.open.is_empty());

    // Re-running the same async verify after keep=0 rollback must produce bitwise-identical logits.
    let logits_after_rb = rb_inner.verify_scheduled_inner(&verify_rows, true).unwrap();
    let bits_after_rb: Vec<u32> = super::test_support::read_f32(&logits_after_rb)
        .into_iter()
        .map(f32::to_bits)
        .collect();
    assert_eq!(
        bits_after_rb, bits_s,
        "re-verify after async_head keep=0 rollback must match sync ground truth bit-for-bit"
    );

    // Partial commit (keep=3 on lane 1, keep=1 on lane 2) on both async & sync and verify
    // next-step DFly2 proposals + verify logits stay bitwise identical!
    let commits = [
        ScheduledVerifyCommit { seq_id: 1, keep: 3 },
        ScheduledVerifyCommit { seq_id: 2, keep: 1 },
    ];
    for inner in [&mut async_inner, &mut sync_inner, &mut rb_inner] {
        let res = inner.commit_scheduled_verify(&commits).unwrap();
        assert!(res.iter().all(Result::is_ok));
        assert_eq!(inner.owner_len(1), p0.len() + 3);
        assert_eq!(inner.owner_len(2), p1.len() + 1);
    }

    let next_anchors = [verify_rows[0].tokens[3], verify_rows[1].tokens[1]];
    let next_props_a = make_props(&mut async_inner, &next_anchors);
    let next_props_s = make_props(&mut sync_inner, &next_anchors);
    let next_props_rb = make_props(&mut rb_inner, &next_anchors);
    assert_eq!(next_props_a[0].draft_ids, next_props_s[0].draft_ids);
    assert_eq!(next_props_a[1].draft_ids, next_props_s[1].draft_ids);
    assert_eq!(next_props_rb[0].draft_ids, next_props_s[0].draft_ids);
    assert_eq!(next_props_rb[1].draft_ids, next_props_s[1].draft_ids);

    // 3. End-to-end 2-lane HybridSchedulerState greedy parity against solo AR.
    const STEPS: usize = 12;
    let (ar0_inner, _, _t_ar0) = build_tiny_hy4_inner(false, true, 2);
    let mut ar0_sched = HybridSchedulerState::new(ar0_inner).unwrap();
    let (_, ar0_toks) = run_scheduled_sync(
        &mut ar0_sched,
        msg_from_ids(&p0),
        chat_cfg("ar-lane0", STEPS as i32, false, 0.0),
    );
    let (ar1_inner, _, _t_ar1) = build_tiny_hy4_inner(false, true, 2);
    let mut ar1_sched = HybridSchedulerState::new(ar1_inner).unwrap();
    let (_, ar1_toks) = run_scheduled_sync(
        &mut ar1_sched,
        msg_from_ids(&p1),
        chat_cfg("ar-lane1", STEPS as i32, false, 0.0),
    );

    let (dfly_inner, _, _t_df) = build_tiny_hy4_inner(true, true, 2);
    let mut dfly_sched = HybridSchedulerState::new(dfly_inner).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut s0 = TestStream::new(
        msg_from_ids(&p0),
        chat_cfg("dfly-async-0", STEPS as i32, true, 0.0),
    );
    let mut s1 = TestStream::new(
        msg_from_ids(&p1),
        chat_cfg("dfly-async-1", STEPS as i32, true, 0.0),
    );
    s0.send(&tx);
    s1.send(&tx);
    drop(tx);
    for _ in 0..1024 {
        if s0.poll() && s1.poll() {
            break;
        }
        if matches!(dfly_sched.drive(&mut rx), LoopControl::Break) {
            s0.poll();
            s1.poll();
            break;
        }
    }
    assert!(s0.poll() && s1.poll(), "both DFly2 async lanes must finish");
    assert_eq!(s0.collected_ids(&dfly_sched.inner), ar0_toks);
    assert_eq!(s1.collected_ids(&dfly_sched.inner), ar1_toks);
}

#[test]
fn dfly2_flat_device_sparse_propose_and_turn_executes_without_host_bounce() {
    if !metal_available() {
        return;
    }
    super::exact_f32();

    // 1. Direct `Dfly2Flat::propose` check: sparse stochastic proposal keeps
    //    `device_draft_sparse` on GPU (already evaluated) with empty `draft_sparse_dists`.
    let (mut flat_inner, cfg, _t_flat) = build_tiny_hy4_inner(true, false, 1);
    let prompt_ids: Vec<u32> = (0..18u32).map(|i| 1 + ((i * 5 + 3) % 85)).collect();
    let mut sparse_chat = chat_cfg("flat-dev-sparse", 12, true, 0.7);
    sparse_chat.top_k = Some(20);
    let sparse_params = flat_inner.resolve_params(&sparse_chat);
    let sampled_rows_on = mlx_core::engine::dspark_turn::sampled_rows_take(&sparse_params);

    {
        let mut rng = StdRng::seed_from_u64(0xF1A7);
        let prop = flat_inner
            .flat_dspark_propose_for_test(&prompt_ids, &sparse_params, 5, &mut rng, |logits| {
                greedy_ids(&logits.reshape(&[1, 1, -1]).unwrap())[0]
            })
            .unwrap();
        assert_eq!(prop.draft_ids.len(), 5);
        assert!(prop.device_draft_ids.is_none());
        if sampled_rows_on {
            assert!(prop.draft_dists.is_empty());
            assert!(
                prop.draft_sparse_dists.is_empty(),
                "Dfly2Flat sparse proposal must keep sparse rows on device"
            );
            let dev_sparse = prop
                .device_draft_sparse
                .as_ref()
                .expect("Dfly2Flat sparse proposal must forward device_draft_sparse");
            assert!(
                dev_sparse.ids.is_available() && dev_sparse.probs.is_available(),
                "Dfly2Flat device_draft_sparse must already be evaluated"
            );
            assert_eq!(dev_sparse.vocab_size, cfg.vocab_size);
            assert_eq!(dev_sparse.ids.shape().unwrap().as_ref(), &[5, 20]);
            assert_eq!(dev_sparse.probs.shape().unwrap().as_ref(), &[5, 20]);
            let ids_host = dev_sparse.ids.to_int32().unwrap();
            let probs_host = dev_sparse.probs.to_float32().unwrap();
            for (step, &sampled) in prop.draft_ids.iter().enumerate().take(5) {
                let span = step * 20..(step + 1) * 20;
                let row_ids = &ids_host.as_ref()[span.clone()];
                let row_probs = &probs_host.as_ref()[span];
                let sum: f64 = row_probs.iter().map(|&p| f64::from(p)).sum();
                assert!((sum - 1.0).abs() < 1e-5, "step {step} sum={sum}");
                assert!(
                    row_ids.contains(&sampled),
                    "step {step} sampled token must lie in sparse support"
                );
            }
        }
    }

    // 2. End-to-end exclusive flat DFly2 turn with top_k=20, temp=0.7 routes through
    //    `submit_sampled_rows` with zero host sparse bounces.
    let (mut ex_flat, _, _t_ef) = build_tiny_hy4_inner(true, false, 1);
    let before = mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.get());
    let (_, ids) = run_exclusive_turn(&mut ex_flat, msg_words(18, 7), sparse_chat);
    assert_eq!(ids.len(), 12);
    assert!(ids.iter().all(|&id| (id as usize) < cfg.vocab_size));
    let after = mlx_core::engine::dspark_turn::TEST_SAMPLED_ROWS.with(|c| c.get());
    if sampled_rows_on {
        assert!(
            after > before,
            "exclusive flat DFly2 top_k=20 must route through submit_sampled_rows ({before} -> {after})"
        );
    }
}
