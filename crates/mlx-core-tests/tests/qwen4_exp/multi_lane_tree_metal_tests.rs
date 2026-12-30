//! Metal Multi-Lane VerifyTree tests (Track D1 + D2 + D3-C):
//! 1. `gdn_verify_tree_deferred_lanes[_owned]` bit-exact kernel parity vs solo
//!    `gdn_verify_tree_deferred` across `L = 2..=4`, mixed `prev_masks`, `T_l = 1`
//!    AR peers, non-identity `conv_in_lane_idx`, and per-lane in-place donation +
//!    shared-snapshot safety.
//! 2. End-to-end Metal multi-lane VerifyTree (`L = 3` mixed dense + Regime-3
//!    sparse + AR peer, `L = 4` ragged allocation > 8 nodes under
//!    `mtp_adaptive_depth = true` with `sum(tree_nodes) <= 32`, and `L = 2`
//!    sampled guarded by `mlx_dflash2_sampled_tree_supported()`), with bit-exact
//!    greedy & post-commit AR reference parity.
//! 3. Single checked GPU sync on Wave 2 in-place donation, partial abort /
//!    fault isolation, and clean cleanup on `release_scheduled_cache` /
//!    `preempt_scheduled_cache`.
//! 4. Stage-A eager DFlash2 append + async commit overlap and rollback recovery
//!    under `Inner::with_fail_next_eager_draft_async_eval`.

use mlx_core::array::{DType, MxArray};
use mlx_core::engine::backend::{PagedBackend, PagedPrefix};
use mlx_core::engine::hybrid_scheduler::{
    HybridSchedulerBackend, ScheduledMultiLaneTreeCommit, ScheduledMultiLaneTreeLaneRequest,
};
use mlx_core::engine::types::ChatConfig;
use mlx_core::kernels::qwen4::metal as km;
use mlx_core::models::qwen3_5::config::Qwen3_5Config;
use mlx_core::models::qwen3_5::dflash2::{DFLASH2_DRAFT_PROPOSALS, tiny_dflash2_model_with_block};
use mlx_core::models::qwen4_exp::decoder::draft_cycle::tree_metal::take_mutated_tree_gpu_sync_count;
use mlx_core::models::qwen4_exp::decoder::{DRAFT_VERIFY_ROWS, Decoder};
use mlx_core::models::qwen4_exp::{
    Inner, SavedHistory, gguf, media, memory, paged, prefix_disk, prefix_state, weights,
};
use mlx_core::stream::{DeviceType, Stream};
use mlx_core::transformer::KvFormat;
use mlx_core::transformer::paged_kv_cache_adapter::SeqId;
use rand::SeedableRng;
use std::sync::Arc;

struct LocalRng(u64);

impl LocalRng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        lo + u * (hi - lo)
    }

    fn next_f32(&mut self, bound: f32) -> f32 {
        (self.uniform(0.0, 1.0) * 2.0 - 1.0) * bound
    }

    fn bf16_bytes(&mut self, count: usize, bound: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 2);
        for _ in 0..count {
            out.extend_from_slice(
                &half::bf16::from_f32(self.next_f32(bound))
                    .to_bits()
                    .to_le_bytes(),
            );
        }
        out
    }

    fn f32_bytes(&mut self, count: usize, mut f: impl FnMut(&mut Self) -> f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(count * 4);
        for _ in 0..count {
            out.extend_from_slice(&f(self).to_le_bytes());
        }
        out
    }
}

fn f32_round_bf16(v: f32) -> f32 {
    half::bf16::from_f32(v).to_f32()
}

fn bf16_array(vals: &[f32], shape: &[i64]) -> MxArray {
    MxArray::from_float32(vals, shape)
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap()
}

fn f32_bits(arr: &MxArray) -> Vec<u32> {
    arr.eval();
    arr.to_float32()
        .unwrap()
        .iter()
        .copied()
        .map(f32::to_bits)
        .collect()
}

fn f32_vec(arr: &MxArray) -> Vec<f32> {
    arr.eval();
    arr.astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec()
}

fn argmax_u32(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn tree_topology(parents: &[i32]) -> (Vec<u16>, Vec<i8>) {
    let n = parents.len();
    let mut anc = vec![1u16; n];
    let mut taps = Vec::with_capacity(n * 4);
    let step_back = |idx: i32| -> i32 {
        if idx >= 0 {
            parents[idx as usize]
        } else {
            idx - 1
        }
    };
    for i in 0..n {
        if i > 0 {
            let p = parents[i] as usize;
            anc[i] = anc[p] | (1u16 << i);
        }
        let t3 = i as i32;
        let t2 = step_back(t3);
        let t1 = step_back(t2);
        let t0 = step_back(t1);
        taps.extend_from_slice(&[t0 as i8, t1 as i8, t2 as i8, t3 as i8]);
    }
    (anc, taps)
}

fn test_tokenizer() -> Arc<mlx_core::tokenizer::Qwen3Tokenizer> {
    static TOKENIZER: std::sync::OnceLock<Arc<mlx_core::tokenizer::Qwen3Tokenizer>> =
        std::sync::OnceLock::new();
    Arc::clone(TOKENIZER.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!(
            "mlx-qwen4-ml-tree-metal-tok-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer_path = dir.join("tokenizer.json");
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"chat_template":"a"}"#).unwrap();
        std::fs::write(
            &tokenizer_path,
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"<unk>":2},"unk_token":"<unk>"}}"#,
        )
        .unwrap();
        let tok = Arc::new(
            mlx_core::tokenizer::Qwen3Tokenizer::load_from_file_sync(
                tokenizer_path.to_str().unwrap(),
            )
            .unwrap(),
        );
        let _ = std::fs::remove_dir_all(&dir);
        tok
    }))
}

/// Build a tiny Metal-tree-capable sparse QSA GGUF fixture (`head_dim = 128`,
/// `indexer_n_heads = 4`, `indexer_head_dim = 128`, `ratio = 4`,
/// `indexer_budget = 8 -> topk = 2`, `kh = 16, nh = 48, kd = 128, vd = 128`).
fn write_metal_tree_test_gguf(path: &std::path::Path) {
    use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType, parse_gguf};
    use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;

    let source_path = mlx_core_tests::fixture("qwen4-exp/bf16/paged/model.gguf");
    let source = parse_gguf(&source_path).unwrap();
    let source_bytes = std::fs::read(&source_path).unwrap();
    let mut metadata: Vec<(String, GgufMetaValue)> = source
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let kh = 16usize;
    let nh = 48usize;
    let kd = 128usize;
    let vd = 128usize;
    let qkv_width = 2 * kh * kd + nh * vd;
    let v_width = nh * vd;
    let head_dim = 128usize;
    let idx_heads = 4usize;
    let idx_dim = 128usize;
    let idx_budget = 8usize;
    let overrides = [
        ("ssm.group_count", kh as u32),
        ("ssm.time_step_rank", nh as u32),
        ("ssm.state_size", kd as u32),
        ("ssm.inner_size", v_width as u32),
        ("attention.key_length", head_dim as u32),
        ("attention.indexer.head_count", idx_heads as u32),
        ("attention.indexer.key_length", idx_dim as u32),
        ("attention.indexer.top_k", idx_budget as u32),
        ("expert_feed_forward_length", 32u32),
    ];
    for (key, value) in overrides {
        let full = format!("qwen4exp.{key}");
        let (_, slot) = metadata
            .iter_mut()
            .find(|(name, _)| *name == full)
            .unwrap_or_else(|| panic!("tiny fixture missing {full}"));
        *slot = GgufMetaValue::Uint32(value);
    }
    let meta = |key: &str| {
        metadata
            .iter()
            .find(|(name, _)| name == &format!("qwen4exp.{key}"))
            .and_then(|(_, v)| v.as_u64())
            .unwrap() as usize
    };
    let h = meta("embedding_length");
    let kc = meta("ssm.conv_kernel");
    let attn_nh = meta("attention.head_count");
    let attn_kh = meta("attention.head_count_kv");
    let num_experts = meta("expert_count");

    let mut rng = LocalRng::new(0x7472_6565_4D4C_5431);
    let mut tensors: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    for tensor in &source.tensors {
        if let Some((layer, part)) = weights::routed_expert_tensor(&tensor.name) {
            let mut data = Vec::new();
            for block in 0..num_experts * 32 {
                data.extend(half::f16::from_f32(0.015625).to_bits().to_le_bytes());
                data.extend(half::f16::from_f32(-0.25).to_bits().to_le_bytes());
                for byte in 0..20 {
                    data.push((block * 29 + byte * 17 + layer * 31 + part * 43) as u8);
                }
            }
            tensors.push((
                tensor.name.clone(),
                vec![32, 32, num_experts as u64],
                GgufTensorType::Q5_1,
                data,
            ));
            continue;
        }
        let local = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.').map(|(_, l)| l))
            .unwrap_or(tensor.name.as_str());
        let (shape, ty, data) = match local {
            "ssm_conv1d.weight" => (
                vec![qkv_width, kc],
                GgufTensorType::F32,
                rng.f32_bytes(qkv_width * kc, |r| r.next_f32(0.25)),
            ),
            "ssm_a" => (
                vec![nh],
                GgufTensorType::F32,
                rng.f32_bytes(nh, |r| -(0.15 + r.next_f32(0.25).abs())),
            ),
            "ssm_dt.bias" => (
                vec![nh],
                GgufTensorType::F32,
                rng.f32_bytes(nh, |r| r.next_f32(0.3)),
            ),
            "ssm_norm.weight" => (
                vec![vd],
                GgufTensorType::F32,
                rng.f32_bytes(vd, |r| 1.0 + r.next_f32(0.1)),
            ),
            "attn_qkv.weight" => (
                vec![qkv_width, h],
                GgufTensorType::BF16,
                rng.bf16_bytes(qkv_width * h, 1.0 / (h as f32).sqrt()),
            ),
            "attn_gate.weight" => (
                vec![v_width, h],
                GgufTensorType::BF16,
                rng.bf16_bytes(v_width * h, 1.0 / (h as f32).sqrt()),
            ),
            "ssm_alpha.weight" | "ssm_beta.weight" => (
                vec![nh, h],
                GgufTensorType::BF16,
                rng.bf16_bytes(nh * h, 1.0 / (h as f32).sqrt()),
            ),
            "ssm_out.weight" => (
                vec![h, v_width],
                GgufTensorType::BF16,
                rng.bf16_bytes(h * v_width, 1.0 / (v_width as f32).sqrt()),
            ),
            "attn_q.weight" => (
                vec![attn_nh * 2 * head_dim, h],
                GgufTensorType::BF16,
                rng.bf16_bytes(attn_nh * 2 * head_dim * h, 0.25),
            ),
            "attn_k.weight" | "attn_v.weight" => (
                vec![attn_kh * head_dim, h],
                GgufTensorType::BF16,
                rng.bf16_bytes(attn_kh * head_dim * h, 0.25),
            ),
            "attn_output.weight" => (
                vec![h, attn_nh * head_dim],
                GgufTensorType::BF16,
                rng.bf16_bytes(h * attn_nh * head_dim, 0.0625),
            ),
            "attn_q_norm.weight" | "attn_k_norm.weight" => (
                vec![head_dim],
                GgufTensorType::F32,
                rng.f32_bytes(head_dim, |r| 1.0 + r.next_f32(0.1)),
            ),
            "indexer.q_proj.weight" => (
                vec![idx_heads * idx_dim, h],
                GgufTensorType::BF16,
                rng.bf16_bytes(idx_heads * idx_dim * h, 0.35),
            ),
            "indexer.k_proj.weight" => (
                vec![idx_dim, h],
                GgufTensorType::BF16,
                rng.bf16_bytes(idx_dim * h, 0.35),
            ),
            "indexer.q_norm.weight" | "indexer.k_norm.weight" => (
                vec![idx_dim],
                GgufTensorType::F32,
                rng.f32_bytes(idx_dim, |r| 1.0 + r.next_f32(0.1)),
            ),
            _ => {
                let start = (source.data_offset + tensor.offset) as usize;
                let end = start + tensor.data_size().unwrap() as usize;
                let row_major: Vec<usize> = tensor.dims.iter().rev().map(|&d| d as usize).collect();
                (
                    row_major,
                    tensor.tensor_type,
                    source_bytes[start..end].to_vec(),
                )
            }
        };
        let dims = shape.iter().rev().map(|&d| d as u64).collect();
        tensors.push((tensor.name.clone(), dims, ty, data));
    }
    let meta_refs: Vec<_> = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let descs: Vec<_> = tensors
        .iter()
        .map(|(n, d, t, b)| (n.as_str(), d.as_slice(), *t, b.as_slice()))
        .collect();
    let bytes = build_minimal_gguf(&meta_refs, &descs);
    std::fs::write(path, bytes).unwrap();
}

fn make_metal_tree_inner(
    gguf_path: &std::path::Path,
    kv_format: KvFormat,
    attach_draft: bool,
) -> (Inner, usize) {
    let store = weights::Store::open_fixture(gguf_path, None).unwrap();
    let mut cfg = gguf::config(&store).unwrap();
    cfg.max_position_embeddings = cfg.max_position_embeddings.max(256);
    cfg.kv_format = kv_format;
    cfg.ple_layer_ids.clear();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, &cfg).unwrap();
    let mut decoder = Decoder::new(cfg.clone(), store).unwrap();
    decoder.weights.plan_fixture_store().unwrap();
    decoder.register_cache_limit();
    decoder.weights.select_residency(0).unwrap();
    decoder.weights.prepare_hot().unwrap();
    decoder.weights.start_direct_fill().unwrap();
    let probe = MxArray::from_uint32(&[0], &[1]).unwrap();
    for layer in 0..decoder.config.num_hidden_layers {
        decoder
            .weights
            .device_expert_slots(layer, &probe)
            .unwrap()
            .expect("direct layer slots must be filled");
    }
    decoder.weights.start_direct_fill().unwrap();
    decoder.weights.publish_live();
    decoder.residency_changed();
    decoder.paged = Some(paged::create_fixture(&cfg).unwrap());
    assert!(
        decoder.metal_tree_capable(),
        "test fixture must satisfy metal_tree_capable()"
    );
    let mut inner = Inner {
        decoder,
        tokenizer: test_tokenizer(),
        defaults: Default::default(),
        saved_history: SavedHistory::default(),
        rows: Default::default(),
        row_access_seq: 0,
        row_last_used: Default::default(),
        evicted_barrier_seqs: Vec::new(),
        in_chat_barrier: false,
        pending_turn_salt: std::cell::Cell::new(None),
        active_seq: None,
        mtp: Default::default(),
        has_mtp: false,
        vision,
        media_prefill: None,
        media_specs: Default::default(),
        exclusive_draft_armed: false,
        _pool_guard: None,
        memory_plan: mlx_core::engine::memory_plan::MemoryPlan::with_dynamic(memory::WORKING_BYTES),
        max_context: None,
        open_turns: Default::default(),
        active_scheduled_seqs: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(Vec::new()),
        ssd_prefix_cells: Default::default(),
        ssd_kv_no_publish_seqs: Default::default(),
        prefill_runs: Default::default(),
        disk: None,
        telemetry: Arc::new(prefix_disk::Telemetry::default()),
        draft: None,
        ssd_kv_plan: None,
        ssd_kv_owner: None,
        paged_restore_pending: false,
        preserve_warm_paged_on_abort: false,
        preserve_warm_ssd_on_abort: None,
        turn_explicit_max_new_tokens: None,
        max_lanes: mlx_core::models::qwen4_exp::LANES,
    };
    let mut full_depth = DRAFT_VERIFY_ROWS - 1;
    if attach_draft {
        let draft_target = Qwen3_5Config {
            rope_scaling: None,
            qwen35_gguf_gdn_layout: None,
            kv_format: None,
            vocab_size: cfg.vocab_size as i32,
            hidden_size: cfg.hidden_size as i32,
            num_layers: cfg.num_hidden_layers as i32,
            num_heads: cfg.num_attention_heads as i32,
            num_kv_heads: cfg.num_key_value_heads as i32,
            intermediate_size: 64,
            rms_norm_eps: cfg.rms_norm_eps,
            head_dim: 8,
            tie_word_embeddings: false,
            attention_bias: false,
            max_position_embeddings: cfg.max_position_embeddings as i32,
            pad_token_id: 0,
            eos_token_id: 2,
            bos_token_id: 1,
            linear_num_value_heads: 2,
            linear_num_key_heads: 2,
            linear_key_head_dim: 8,
            linear_value_head_dim: 8,
            linear_conv_kernel_dim: 4,
            full_attention_interval: cfg.full_attention_interval as i32,
            partial_rotary_factor: 0.25,
            rope_theta: cfg.rope_theta(),
            paged_cache_memory_mb: None,
            paged_block_size: None,
            n_mtp_layers: 0,
        };
        unsafe { mlx_sys::mlx_seed(0xD2B0_F1A5) };
        let draft = tiny_dflash2_model_with_block(&draft_target, DFLASH2_DRAFT_PROPOSALS).unwrap();
        full_depth = (DRAFT_VERIFY_ROWS - 1).min(draft.config.block_size.max(1));
        inner.set_draft(Some(Arc::new(draft))).unwrap();
    }
    (inner, full_depth)
}

fn make_chat_params(
    temperature: f32,
    mtp_depth: usize,
    adaptive: bool,
) -> mlx_core::engine::params::ChatParams {
    let mut params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(f64::from(temperature)),
        enable_mtp: Some(true),
        mtp_depth: Some(mtp_depth as i32),
        mtp_adaptive_depth: Some(adaptive),
        ..Default::default()
    });
    params.mtp_depth = mtp_depth;
    if let Some(sc) = params.sampling_config.as_mut() {
        sc.temperature = Some(f64::from(temperature));
    }
    params
}

fn prefill_seq(inner: &mut Inner, seq: SeqId, tokens: &[u32]) -> Vec<f32> {
    inner.activate_paged_seq(seq).unwrap();
    let prefix = inner.prime_prefix_state(tokens, false, 32, &[], 0).unwrap();
    let logits = inner
        .paged_prefill(tokens, &prefix, Stream::default(DeviceType::Gpu))
        .unwrap();
    f32_vec(&logits)
}

/// Independent sequential AR reference (`decoder.step`) starting from `prompt`
/// and `first_anchor`, returning `(emitted_tokens, next_step_logits)` for
/// `emitted_count` generated tokens followed by one probe token.
fn run_greedy_ar_reference_with_probe(
    gguf_path: &std::path::Path,
    kv_format: KvFormat,
    prompt: &[u32],
    first_anchor: u32,
    emitted_count: usize,
    probe_tok: u32,
) -> (Vec<u32>, Vec<f32>) {
    let (mut ar, _) = make_metal_tree_inner(gguf_path, kv_format, false);
    ar.scheduled_turn_opened(1);
    let _ = prefill_seq(&mut ar, 1, prompt);
    ar.activate_paged_seq(1).unwrap();
    let mut cur = first_anchor;
    let mut emitted = Vec::with_capacity(emitted_count);
    for _ in 0..emitted_count {
        let logits = f32_vec(&ar.decoder.step(cur).unwrap());
        let next = argmax_u32(&logits);
        emitted.push(next);
        cur = next;
    }
    let probe_logits = f32_vec(&ar.decoder.step(probe_tok).unwrap());
    (emitted, probe_logits)
}

/// Kernel parity: `gdn_verify_tree_deferred_lanes` (borrowed & owned) MUST
/// match solo `gdn_verify_tree_deferred` bit-for-bit across `L = 2..=8`,
/// mixed `prev_masks` (`0`, contiguous, non-contiguous tree bitmask), `T_l = 1`
/// AR peers mixed with branching trees (`T_tot <= 32`), non-identity
/// `conv_in_lane_idx`, and per-lane in-place donation + shared-snapshot safety.
#[test]
fn gdn_verify_tree_deferred_lanes_matches_solo_parity() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    const D: usize = 128;
    const KC: usize = 4;
    const HIST: usize = KC - 1;
    const EPS: f64 = 1e-6;
    let mut rng = LocalRng::new(0x5452_4545_4C4E_0001);

    let make_gpu_state = |vals: &[f32], hv: usize| -> MxArray {
        let s = MxArray::from_float32(vals, &[1, hv as i64, D as i64, D as i64]).unwrap();
        let dev = s.deep_copy().unwrap();
        dev.eval();
        mlx_core::array::synchronize();
        dev
    };

    // 8 distinct tree topologies:
    //   - 1-node AR peer
    //   - 6-node branching tree
    //   - 9-node asymmetric branching tree
    //   - 12-node deep + branching tree
    //   - 4 more 1-node AR peers (total 1 + 6 + 9 + 12 + 4 = 32 <= 32)
    let lane_parents: [&[i32]; 8] = [
        &[-1],
        &[-1, 0, 1, 2, 0, 4],
        &[-1, 0, 1, 2, 3, 1, 5, 6, 0],
        &[-1, 0, 1, 2, 3, 4, 5, 6, 2, 8, 1, 10],
        &[-1],
        &[-1],
        &[-1],
        &[-1],
    ];
    let lane_prev_lens: [usize; 8] = [4, 6, 5, 4, 4, 4, 4, 4];
    let lane_prev_masks: [u32; 8] = [0b1011, 0b10101, 0, 0b111, 0, 0, 0, 0];

    for &(hk, hv, tiled_heads, sigmoid_gate) in
        &[(16usize, 48usize, true, true), (16, 32, false, false)]
    {
        let w = (2 * hk + hv) * D;
        let z_dim = hv * D;

        let conv_w = MxArray::from_float32(
            &(0..w * KC)
                .map(|_| rng.uniform(-0.2, 0.2))
                .collect::<Vec<_>>(),
            &[w as i64, KC as i64],
        )
        .unwrap();
        let scale = MxArray::from_float32(
            &(0..hv)
                .map(|_| rng.uniform(-0.5, -0.05))
                .collect::<Vec<_>>(),
            &[hv as i64],
        )
        .unwrap();
        let dt = MxArray::from_float32(
            &(0..hv).map(|_| rng.uniform(-0.3, 0.3)).collect::<Vec<_>>(),
            &[hv as i64],
        )
        .unwrap();
        let norm_w = MxArray::from_float32(
            &(0..D).map(|_| rng.uniform(0.7, 1.3)).collect::<Vec<_>>(),
            &[D as i64],
        )
        .unwrap();

        for num_lanes in [2usize, 3, 4, 5, 6, 7, 8] {
            let tag = format!("lanes(L={num_lanes},hk={hk},hv={hv},sig={sigmoid_gate})");
            let mut row_offsets = vec![0i32; num_lanes + 1];
            let mut prev_row_offsets = vec![0i32; num_lanes];
            let mut prev_masks = Vec::with_capacity(num_lanes);
            let mut conv_in_lane_idx = Vec::with_capacity(num_lanes);
            let mut all_anc = Vec::<u16>::new();
            let mut all_taps = Vec::<i8>::new();

            let mut per_qkv = Vec::with_capacity(num_lanes);
            let mut per_z = Vec::with_capacity(num_lanes);
            let mut per_a = Vec::with_capacity(num_lanes);
            let mut per_b = Vec::with_capacity(num_lanes);
            let mut per_conv_in = Vec::with_capacity(num_lanes);
            let mut per_prev_qkv = Vec::with_capacity(num_lanes);
            let mut per_prev_k = Vec::with_capacity(num_lanes);
            let mut per_prev_v = Vec::with_capacity(num_lanes);
            let mut per_prev_g = Vec::with_capacity(num_lanes);
            let mut per_prev_beta = Vec::with_capacity(num_lanes);
            let mut per_state_vals = Vec::with_capacity(num_lanes);
            let mut solo_refs = Vec::with_capacity(num_lanes);

            let mut cur_r = 0i32;
            let mut cur_p = 0i32;
            for l in 0..num_lanes {
                let parents = lane_parents[l];
                let t_l = parents.len();
                let p_l = lane_prev_lens[l];
                let pmask = lane_prev_masks[l];
                let (anc, taps) = tree_topology(parents);
                row_offsets[l] = cur_r;
                cur_r += t_l as i32;
                row_offsets[l + 1] = cur_r;
                prev_row_offsets[l] = cur_p;
                cur_p += p_l as i32;
                prev_masks.push(pmask);
                // Reversed `conv_in_lane_idx` to exercise non-identity indexing.
                conv_in_lane_idx.push((num_lanes - 1 - l) as u32);
                all_anc.extend_from_slice(&anc);
                all_taps.extend_from_slice(&taps);

                let qkv_l = bf16_array(
                    &(0..t_l * w)
                        .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                        .collect::<Vec<_>>(),
                    &[1, t_l as i64, w as i64],
                );
                let z_l = bf16_array(
                    &(0..t_l * z_dim)
                        .map(|_| f32_round_bf16(rng.uniform(-0.8, 0.8)))
                        .collect::<Vec<_>>(),
                    &[1, t_l as i64, z_dim as i64],
                );
                let a_l = bf16_array(
                    &(0..t_l * hv)
                        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                        .collect::<Vec<_>>(),
                    &[1, t_l as i64, hv as i64],
                );
                let b_l = bf16_array(
                    &(0..t_l * hv)
                        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                        .collect::<Vec<_>>(),
                    &[1, t_l as i64, hv as i64],
                );
                let conv_in_l = bf16_array(
                    &(0..HIST * w)
                        .map(|_| f32_round_bf16(rng.uniform(-0.6, 0.6)))
                        .collect::<Vec<_>>(),
                    &[1, HIST as i64, w as i64],
                );
                let pqkv_l = bf16_array(
                    &(0..p_l * w)
                        .map(|_| f32_round_bf16(rng.uniform(-0.7, 0.7)))
                        .collect::<Vec<_>>(),
                    &[p_l as i64, w as i64],
                );
                let pk_l = bf16_array(
                    &(0..p_l * hk * D)
                        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                        .collect::<Vec<_>>(),
                    &[p_l as i64, hk as i64, D as i64],
                );
                let pv_l = bf16_array(
                    &(0..p_l * hv * D)
                        .map(|_| f32_round_bf16(rng.uniform(-0.5, 0.5)))
                        .collect::<Vec<_>>(),
                    &[p_l as i64, hv as i64, D as i64],
                );
                let pg_l = MxArray::from_float32(
                    &(0..p_l * hv)
                        .map(|_| rng.uniform(0.7, 0.99))
                        .collect::<Vec<_>>(),
                    &[p_l as i64, hv as i64],
                )
                .unwrap();
                let pb_l = MxArray::from_float32(
                    &(0..p_l * hv)
                        .map(|_| rng.uniform(0.05, 0.5))
                        .collect::<Vec<_>>(),
                    &[p_l as i64, hv as i64],
                )
                .unwrap();
                let s_vals: Vec<f32> = (0..hv * D * D).map(|_| rng.uniform(-0.3, 0.3)).collect();
                let s_solo = make_gpu_state(&s_vals, hv);
                let anc_u32: Vec<u32> = anc.iter().map(|&x| u32::from(x)).collect();
                let taps_i32: Vec<i32> = taps.iter().map(|&x| i32::from(x)).collect();
                let anc_arr = MxArray::from_uint32(&anc_u32, &[t_l as i64]).unwrap();
                let taps_arr = MxArray::from_int32(&taps_i32, &[t_l as i64, KC as i64]).unwrap();
                let pmask_arr = MxArray::from_uint32(&[pmask], &[1]).unwrap();
                let solo = km::gdn_verify_tree_deferred(
                    &qkv_l,
                    &z_l,
                    &a_l,
                    &b_l,
                    &conv_w,
                    &scale,
                    &dt,
                    &norm_w,
                    &s_solo,
                    &conv_in_l,
                    &pqkv_l,
                    &pk_l,
                    &pv_l,
                    &pg_l,
                    &pb_l,
                    &pmask_arr,
                    &anc_arr,
                    &taps_arr,
                    EPS,
                    tiled_heads,
                    sigmoid_gate,
                )
                .unwrap()
                .expect("solo gdn_verify_tree_deferred must admit");
                solo.state_out.eval();
                solo_refs.push(solo);

                per_qkv.push(qkv_l);
                per_z.push(z_l);
                per_a.push(a_l);
                per_b.push(b_l);
                per_conv_in.push(conv_in_l);
                per_prev_qkv.push(pqkv_l);
                per_prev_k.push(pk_l);
                per_prev_v.push(pv_l);
                per_prev_g.push(pg_l);
                per_prev_beta.push(pb_l);
                per_state_vals.push(s_vals);
            }

            let qkv_cat = MxArray::concatenate_many(per_qkv.iter().collect(), Some(1)).unwrap();
            let z_cat = MxArray::concatenate_many(per_z.iter().collect(), Some(1)).unwrap();
            let a_cat = MxArray::concatenate_many(per_a.iter().collect(), Some(1)).unwrap();
            let b_cat = MxArray::concatenate_many(per_b.iter().collect(), Some(1)).unwrap();
            // Reverse `per_conv_in` order so `conv_in_lane_idx = [L-1, ..., 0]` resolves each lane.
            let conv_in_cat =
                MxArray::concatenate_many(per_conv_in.iter().rev().collect(), Some(0)).unwrap();
            let pqkv_cat =
                MxArray::concatenate_many(per_prev_qkv.iter().collect(), Some(0)).unwrap();
            let pk_cat = MxArray::concatenate_many(per_prev_k.iter().collect(), Some(0)).unwrap();
            let pv_cat = MxArray::concatenate_many(per_prev_v.iter().collect(), Some(0)).unwrap();
            let pg_cat = MxArray::concatenate_many(per_prev_g.iter().collect(), Some(0)).unwrap();
            let pb_cat =
                MxArray::concatenate_many(per_prev_beta.iter().collect(), Some(0)).unwrap();

            // A. Owned call:
            //    - Lane 0 (`pmask != 0`, unique): MUST donate exact buffer in-place.
            //    - Lane 1 (`pmask != 0`, shared snapshot): MUST allocate fresh buffer & leave snapshot untouched.
            //    - Lane 2 (`pmask == 0` when L >= 3): MUST alias read-only with zero mutation.
            let mut owned_states = Vec::with_capacity(num_lanes);
            let mut orig_ptrs = Vec::with_capacity(num_lanes);
            for vals in &per_state_vals {
                let s = make_gpu_state(vals, hv);
                orig_ptrs.push(s.buffer_ptr());
                owned_states.push(s);
            }
            let lane1_snap = owned_states[1].clone();
            let lane1_orig_bits: Vec<u32> = per_state_vals[1]
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect();

            let km::GdnDeferredLanesOutcome::Ready(got) = km::gdn_verify_tree_deferred_lanes_owned(
                &qkv_cat,
                &z_cat,
                &a_cat,
                &b_cat,
                &conv_w,
                &scale,
                &dt,
                &norm_w,
                owned_states,
                &conv_in_cat,
                &pqkv_cat,
                &pk_cat,
                &pv_cat,
                &pg_cat,
                &pb_cat,
                &row_offsets,
                &prev_row_offsets,
                &prev_masks,
                &conv_in_lane_idx,
                &all_anc,
                &all_taps,
                EPS,
                tiled_heads,
                sigmoid_gate,
            )
            .unwrap() else {
                panic!("{tag} gdn_verify_tree_deferred_lanes_owned not admitted");
            };
            for st in &got.state_outs {
                st.eval();
            }
            got.out.eval();
            got.conv_out.eval();
            got.k_tape.eval();
            got.v_tape.eval();
            got.g_tape.eval();
            got.beta_tape.eval();

            assert_eq!(
                got.state_outs[0].buffer_ptr(),
                orig_ptrs[0],
                "{tag} lane 0 unique active state MUST donate exact buffer in-place"
            );
            assert_ne!(
                got.state_outs[1].buffer_ptr(),
                orig_ptrs[1],
                "{tag} lane 1 shared active state MUST NOT donate in-place"
            );
            assert_eq!(
                f32_bits(&lane1_snap),
                lane1_orig_bits,
                "{tag} lane 1 shared snapshot MUST NOT be mutated"
            );
            if num_lanes >= 3 {
                assert_eq!(
                    got.state_outs[2].buffer_ptr(),
                    orig_ptrs[2],
                    "{tag} lane 2 inactive (prev_mask == 0) state MUST alias read-only"
                );
            }

            for l in 0..num_lanes {
                let r0 = i64::from(row_offsets[l]);
                let r1 = i64::from(row_offsets[l + 1]);
                let ref_l = &solo_refs[l];
                let out_l = got.out.slice_axis(1, r0, r1).unwrap();
                let conv_l = got
                    .conv_out
                    .slice_axis(0, l as i64, (l + 1) as i64)
                    .unwrap();
                let k_l = got.k_tape.slice_axis(0, r0, r1).unwrap();
                let v_l = got.v_tape.slice_axis(0, r0, r1).unwrap();
                let g_l = got.g_tape.slice_axis(0, r0, r1).unwrap();
                let beta_l = got.beta_tape.slice_axis(0, r0, r1).unwrap();

                assert_eq!(
                    out_l.to_uint16_native().unwrap(),
                    ref_l.out.to_uint16_native().unwrap(),
                    "{tag} lane {l} out mismatch vs solo"
                );
                assert_eq!(
                    conv_l.to_uint16_native().unwrap(),
                    ref_l.conv_out.to_uint16_native().unwrap(),
                    "{tag} lane {l} conv_out mismatch vs solo"
                );
                assert_eq!(
                    k_l.to_uint16_native().unwrap(),
                    ref_l.k_tape.to_uint16_native().unwrap(),
                    "{tag} lane {l} k_tape mismatch vs solo"
                );
                assert_eq!(
                    v_l.to_uint16_native().unwrap(),
                    ref_l.v_tape.to_uint16_native().unwrap(),
                    "{tag} lane {l} v_tape mismatch vs solo"
                );
                assert_eq!(
                    f32_bits(&g_l),
                    f32_bits(&ref_l.g_tape),
                    "{tag} lane {l} g_tape mismatch vs solo"
                );
                assert_eq!(
                    f32_bits(&beta_l),
                    f32_bits(&ref_l.beta_tape),
                    "{tag} lane {l} beta_tape mismatch vs solo"
                );
                assert_eq!(
                    f32_bits(&got.state_outs[l]),
                    f32_bits(&ref_l.state_out),
                    "{tag} lane {l} state_out mismatch vs solo"
                );
            }
        }
    }
}

/// 2. End-to-end Metal multi-lane VerifyTree:
/// - Case A (`L = 3`): mixed dense + Regime-3 sparse + AR peer (`sum(max_nodes) = 33 > 32`)
///   across 2 greedy waves (Wave 1 fresh + Wave 2 deferred GDN fold & in-place donation),
///   verifying exact AR parity & post-commit step parity for ALL 3 lanes.
/// - Case B (`L = 4`, `mtp_adaptive_depth = true`): 4 speculative lanes (`sum(max_nodes) = 64 > 32`)
///   where lane 1 has a strong SAM hit so joint survival allocation gives lane 1 `> 8` nodes
///   while `sum(tree_nodes) <= 32`, matching AR reference bit-for-bit.
/// - Case C (`L = 2` sampled, guarded by `mlx_dflash2_sampled_tree_supported()`):
///   2 sampled multi-lane waves committing cleanly and matching AR post-commit logits.
#[test]
fn multi_lane_tree_metal_e2e_greedy_sampled_mixed_sparse_and_ragged() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ml-tree-metal-e2e-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-e2e.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    // --- Case A: L=3 mixed dense + Regime-3 sparse + AR peer, greedy, 2 waves ---
    {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompts: [Vec<u32>; 3] = [
            // Lane 1: dense (len 4 <= budget 8)
            (0..4).map(|i| ((i * 5 + 3) % vocab) as u32).collect(),
            // Lane 2: Regime-3 sparse boundary straddler (len 10, ratio=4, budget=8)
            (0..10).map(|i| ((i * 7 + 5) % vocab) as u32).collect(),
            // Lane 3: AR peer (len 6)
            (0..6).map(|i| ((i * 11 + 2) % vocab) as u32).collect(),
        ];
        let mut histories: Vec<Vec<u32>> = prompts.to_vec();
        let mut first_anchors = Vec::with_capacity(3);
        let mut anchors = Vec::with_capacity(3);
        let mut emitted_all: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (idx, prompt) in prompts.iter().enumerate() {
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            if idx < 2 {
                assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            }
            let logits = prefill_seq(&mut inner, seq, prompt);
            let a = argmax_u32(&logits);
            first_anchors.push(a);
            anchors.push(a);
            histories[idx].push(a);
        }

        let greedy_fixed = make_chat_params(0.0, full_depth, false);
        let mut rngs = [
            rand::rngs::StdRng::seed_from_u64(0xA101),
            rand::rngs::StdRng::seed_from_u64(0xA102),
            rand::rngs::StdRng::seed_from_u64(0xA103),
        ];

        for wave in 0..2 {
            let _ = take_mutated_tree_gpu_sync_count();
            let [r0, r1, r2] = &mut rngs;
            let mut reqs = vec![
                ScheduledMultiLaneTreeLaneRequest {
                    seq_id: 1,
                    anchor: anchors[0],
                    first_position: (histories[0].len() - 1) as u32,
                    max_nodes: 16,
                    max_depth: 15,
                    speculative: true,
                    token_history: &histories[0],
                    params: &greedy_fixed,
                    suppressed_open_token: None,
                    stop_tokens: &[],
                    rng: Some(r0),
                },
                ScheduledMultiLaneTreeLaneRequest {
                    seq_id: 2,
                    anchor: anchors[1],
                    first_position: (histories[1].len() - 1) as u32,
                    max_nodes: 16,
                    max_depth: 15,
                    speculative: true,
                    token_history: &histories[1],
                    params: &greedy_fixed,
                    suppressed_open_token: None,
                    stop_tokens: &[],
                    rng: Some(r1),
                },
                ScheduledMultiLaneTreeLaneRequest {
                    seq_id: 3,
                    anchor: anchors[2],
                    first_position: (histories[2].len() - 1) as u32,
                    max_nodes: 1,
                    max_depth: 0,
                    speculative: false,
                    token_history: &histories[2],
                    params: &greedy_fixed,
                    suppressed_open_token: None,
                    stop_tokens: &[],
                    rng: Some(r2),
                },
            ];
            let outs: Vec<_> = inner
                .try_verify_scheduled_multi_lane_tree(&mut reqs)
                .unwrap()
                .expect("L=3 mixed dense+sparse+AR Metal multi-lane tree must admit")
                .into_iter()
                .map(Result::unwrap)
                .collect();
            let total_rows: usize = outs.iter().map(|o| o.tree.tree_nodes).sum();
            assert!(
                total_rows <= 32,
                "wave {wave} total_rows={total_rows} must stay <= 32"
            );
            assert!(outs[0].tree.tree_nodes >= 2);
            assert!(outs[1].tree.tree_nodes >= 2);
            assert_eq!(
                outs[2].tree.tree_nodes, 1,
                "AR peer lane MUST be pinned to 1 node"
            );

            let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..3)
                .map(|l| ScheduledMultiLaneTreeCommit {
                    seq_id: (l + 1) as u32,
                    keep_nodes: &outs[l].tree.accepted_nodes,
                    is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                    emitted_tokens: &outs[l].tree.emitted_tokens,
                })
                .collect();
            let cres = inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .unwrap();
            assert!(cres.iter().all(Result::is_ok));
            if wave == 1 {
                assert_eq!(
                    take_mutated_tree_gpu_sync_count(),
                    1,
                    "Wave 2 in-place donated multi-lane Metal tree MUST execute checked GPU sync ONCE"
                );
            }

            for l in 0..3 {
                let emitted = &outs[l].tree.emitted_tokens;
                assert!(!emitted.is_empty());
                emitted_all[l].extend_from_slice(emitted);
                histories[l].extend_from_slice(emitted);
                anchors[l] = *emitted.last().unwrap();
            }
        }

        // Verify exact greedy tokens AND post-commit AR logits parity for all 3 lanes!
        for l in 0..3 {
            let seq = (l + 1) as u32;
            let probe = anchors[l];
            let (want_emitted, want_probe) = run_greedy_ar_reference_with_probe(
                &gguf_path,
                KvFormat::Bf16,
                &prompts[l],
                first_anchors[l],
                emitted_all[l].len(),
                probe,
            );
            assert_eq!(
                emitted_all[l], want_emitted,
                "Case A lane {seq} greedy emitted tokens must match sequential AR"
            );
            inner.activate_paged_seq(seq).unwrap();
            let got_probe = f32_vec(&inner.decoder.step(probe).unwrap());
            let max_diff = got_probe
                .iter()
                .zip(want_probe.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "Case A lane {seq} post-commit AR probe parity max_diff={max_diff}"
            );
        }
    }

    // --- Case B: L=4 adaptive ragged allocation (> 8 nodes on SAM-boosted lane, sum <= 32) ---
    {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        let vocab = inner.decoder.config.vocab_size;
        // Lane 1 has a repeating 64-token verbatim prefix followed by 16 continuation
        // tokens when anchored on `p1_base[63]` (`143 + 1 + 16 = 160 <= 256` ctx) ->
        // SAM (`length >= 64` bucket, 0.86..0.99 per-step survival even when the
        // untrained draft disagrees) lifts Lane 1 well past the old flat 32/4=8 cap
        // while uncertain peers stay compact!
        let p1_base: Vec<u32> = (0..80usize)
            .map(|i| ((i * 13 + i * i * 7 + 5) % vocab) as u32)
            .collect();
        let mut p1 = p1_base.clone();
        p1.extend_from_slice(&p1_base[..63]);
        let prompts: [Vec<u32>; 4] = [
            p1,
            (0..4).map(|i| ((i * 3 + 1) % vocab) as u32).collect(),
            (0..10).map(|i| ((i * 5 + 2) % vocab) as u32).collect(),
            (0..5).map(|i| ((i * 7 + 4) % vocab) as u32).collect(),
        ];
        let mut histories: Vec<Vec<u32>> = prompts.to_vec();
        let mut anchors = Vec::with_capacity(4);
        for (idx, prompt) in prompts.iter().enumerate() {
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            let logits = prefill_seq(&mut inner, seq, prompt);
            let a = if idx == 0 {
                p1_base[63]
            } else {
                argmax_u32(&logits)
            };
            anchors.push(a);
            histories[idx].push(a);
        }

        let greedy_adaptive = make_chat_params(0.0, full_depth, true);
        let mut rngs = [
            rand::rngs::StdRng::seed_from_u64(0xB201),
            rand::rngs::StdRng::seed_from_u64(0xB202),
            rand::rngs::StdRng::seed_from_u64(0xB203),
            rand::rngs::StdRng::seed_from_u64(0xB204),
        ];
        let [r0, r1, r2, r3] = &mut rngs;
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 16,
                max_depth: 15,
                speculative: true,
                token_history: &histories[0],
                params: &greedy_adaptive,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 16,
                max_depth: 15,
                speculative: true,
                token_history: &histories[1],
                params: &greedy_adaptive,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r1),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 3,
                anchor: anchors[2],
                first_position: (histories[2].len() - 1) as u32,
                max_nodes: 16,
                max_depth: 15,
                speculative: true,
                token_history: &histories[2],
                params: &greedy_adaptive,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r2),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 4,
                anchor: anchors[3],
                first_position: (histories[3].len() - 1) as u32,
                max_nodes: 16,
                max_depth: 15,
                speculative: true,
                token_history: &histories[3],
                params: &greedy_adaptive,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r3),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("L=4 adaptive SAM-boosted Metal multi-lane tree must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let total_rows: usize = outs.iter().map(|o| o.tree.tree_nodes).sum();
        assert!(
            total_rows <= 32,
            "L=4 ragged total_rows={total_rows} must stay <= 32"
        );
        let tree_nodes_vec: Vec<usize> = outs.iter().map(|o| o.tree.tree_nodes).collect();
        assert!(
            outs[0].tree.tree_nodes > 8,
            "L=4 ragged allocation MUST lift lane 1 above the old flat 32/4=8 cap (got {tree_nodes_vec:?}, vocab={vocab}, avail_window={})",
            inner
                .decoder
                .context_window
                .saturating_sub(histories[0].len() - 1)
        );
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..4)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));

        for l in 0..4 {
            let emitted = &outs[l].tree.emitted_tokens;
            let probe = *emitted.last().unwrap();
            let (want_emitted, want_probe) = run_greedy_ar_reference_with_probe(
                &gguf_path,
                KvFormat::Bf16,
                &prompts[l],
                anchors[l],
                emitted.len(),
                probe,
            );
            assert_eq!(
                emitted,
                &want_emitted,
                "Case B lane {} ragged emitted tokens must match AR",
                l + 1
            );
            inner.activate_paged_seq((l + 1) as u32).unwrap();
            let got_probe = f32_vec(&inner.decoder.step(probe).unwrap());
            let max_diff = got_probe
                .iter()
                .zip(want_probe.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "Case B lane {} post-commit parity max_diff={max_diff}",
                l + 1
            );
        }
    }

    // --- Case C: L=2 sampled Metal multi-lane tree (guarded for paravirt macOS CI) ---
    if unsafe { mlx_sys::mlx_dflash2_sampled_tree_supported() } {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompts: [Vec<u32>; 2] = [
            (0..6).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
            (0..10).map(|i| ((i * 7 + 3) % vocab) as u32).collect(),
        ];
        let mut histories: Vec<Vec<u32>> = prompts.to_vec();
        let mut anchors = Vec::with_capacity(2);
        let mut committed_seqs: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
        for (idx, prompt) in prompts.iter().enumerate() {
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            let logits = prefill_seq(&mut inner, seq, prompt);
            let a = argmax_u32(&logits);
            anchors.push(a);
            histories[idx].push(a);
        }

        let sampled_params = make_chat_params(0.8, full_depth, false);
        let mut r0 = rand::rngs::StdRng::seed_from_u64(0xC301);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0xC302);
        for _wave in 0..2 {
            let mut reqs = vec![
                ScheduledMultiLaneTreeLaneRequest {
                    seq_id: 1,
                    anchor: anchors[0],
                    first_position: (histories[0].len() - 1) as u32,
                    max_nodes: 8,
                    max_depth: 7,
                    speculative: true,
                    token_history: &histories[0],
                    params: &sampled_params,
                    suppressed_open_token: None,
                    stop_tokens: &[],
                    rng: Some(&mut r0),
                },
                ScheduledMultiLaneTreeLaneRequest {
                    seq_id: 2,
                    anchor: anchors[1],
                    first_position: (histories[1].len() - 1) as u32,
                    max_nodes: 8,
                    max_depth: 7,
                    speculative: true,
                    token_history: &histories[1],
                    params: &sampled_params,
                    suppressed_open_token: None,
                    stop_tokens: &[],
                    rng: Some(&mut r1),
                },
            ];
            let outs: Vec<_> = inner
                .try_verify_scheduled_multi_lane_tree(&mut reqs)
                .unwrap()
                .expect("L=2 sampled Metal multi-lane tree must admit")
                .into_iter()
                .map(Result::unwrap)
                .collect();
            let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
                .map(|l| ScheduledMultiLaneTreeCommit {
                    seq_id: (l + 1) as u32,
                    keep_nodes: &outs[l].tree.accepted_nodes,
                    is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                    emitted_tokens: &outs[l].tree.emitted_tokens,
                })
                .collect();
            let cres = inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .unwrap();
            assert!(cres.iter().all(Result::is_ok));
            for l in 0..2 {
                let emitted = &outs[l].tree.emitted_tokens;
                assert!(!emitted.is_empty());
                assert!(emitted.iter().all(|&t| (t as usize) < vocab));
                // Record the actual target tokens consumed into decoder history:
                // anchor + all accepted draft tokens (everything except the final bonus token).
                let accepted_len = outs[l].tree.accepted_nodes.len();
                committed_seqs[l].push(anchors[l]);
                committed_seqs[l].extend_from_slice(&emitted[..accepted_len - 1]);
                histories[l].extend_from_slice(emitted);
                anchors[l] = *emitted.last().unwrap();
            }
        }

        // Verify post-commit KV & GDN state parity against sequential AR replaying
        // the exact same committed token sequence on each sampled lane.
        for l in 0..2 {
            let seq = (l + 1) as u32;
            let probe = anchors[l];
            inner.activate_paged_seq(seq).unwrap();
            let got_probe = f32_vec(&inner.decoder.step(probe).unwrap());

            let (mut ar, _) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, false);
            ar.scheduled_turn_opened(1);
            let _ = prefill_seq(&mut ar, 1, &prompts[l]);
            ar.activate_paged_seq(1).unwrap();
            for &tok in &committed_seqs[l] {
                let _ = ar.decoder.step(tok).unwrap();
            }
            let want_probe = f32_vec(&ar.decoder.step(probe).unwrap());
            let max_diff = got_probe
                .iter()
                .zip(want_probe.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "Case C sampled lane {seq} post-commit AR parity max_diff={max_diff}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// 5-8 lane Metal multi-lane VerifyTree: the Qwen4 Metal backend advertises
/// the validated 8-lane cap, and every lane set from 5 through 8 admits a
/// greedy tree wave whose emitted tokens match sequential AR.
#[test]
fn multi_lane_tree_metal_five_to_eight_lane_greedy_parity() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ml-tree-metal-5-8-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-5-8.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    for num_lanes in 5usize..=8 {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        inner.max_lanes = 8;
        assert_eq!(
            inner.multi_lane_tree_max_lanes(),
            8,
            "Qwen4 Metal must advertise the validated 8-lane tree cap"
        );
        let vocab = inner.decoder.config.vocab_size;
        let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(num_lanes);
        let mut histories: Vec<Vec<u32>> = Vec::with_capacity(num_lanes);
        let mut anchors = Vec::with_capacity(num_lanes);
        for idx in 0..num_lanes {
            let prompt: Vec<u32> = (0..6)
                .map(|i| ((i * (idx * 4 + 5) + idx * 3 + 2) % vocab) as u32)
                .collect();
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            let logits = prefill_seq(&mut inner, seq, &prompt);
            let anchor = argmax_u32(&logits);
            let mut history = prompt.clone();
            history.push(anchor);
            prompts.push(prompt);
            histories.push(history);
            anchors.push(anchor);
        }

        let params = make_chat_params(0.0, full_depth, false);
        let mut rngs: Vec<rand::rngs::StdRng> = (0..num_lanes)
            .map(|idx| {
                rand::rngs::StdRng::seed_from_u64(0xD500_0000 + num_lanes as u64 * 16 + idx as u64)
            })
            .collect();
        let mut reqs: Vec<ScheduledMultiLaneTreeLaneRequest<'_>> = Vec::with_capacity(num_lanes);
        for (idx, rng) in rngs.iter_mut().enumerate() {
            reqs.push(ScheduledMultiLaneTreeLaneRequest {
                seq_id: (idx + 1) as u32,
                anchor: anchors[idx],
                first_position: (histories[idx].len() - 1) as u32,
                max_nodes: 4,
                max_depth: 3,
                speculative: true,
                token_history: &histories[idx],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(rng),
            });
        }
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .unwrap_or_else(|| panic!("L={num_lanes} Metal multi-lane tree must admit"))
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(outs.len(), num_lanes);
        let total_rows: usize = outs.iter().map(|o| o.tree.tree_nodes).sum();
        assert!(
            total_rows <= 32,
            "L={num_lanes} total_rows={total_rows} must stay <= 32"
        );
        assert!(
            outs.iter().all(|o| o.tree.tree_nodes >= 1),
            "L={num_lanes} every lane must produce a non-empty tree"
        );

        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..num_lanes)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(
            cres.iter().all(Result::is_ok),
            "L={num_lanes} commit results must all succeed"
        );
        let expected_accepted: usize = outs
            .iter()
            .map(|o| o.tree.accepted_nodes.len().saturating_sub(1))
            .sum();
        let live = &inner.decoder.weights.live;
        assert_eq!(
            live.tree_multi_cycles
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "L={num_lanes} tree_multi_cycles"
        );
        assert_eq!(
            live.tree_multi_lanes
                .load(std::sync::atomic::Ordering::Relaxed),
            num_lanes as u64,
            "L={num_lanes} tree_multi_lanes"
        );
        assert_eq!(
            live.tree_multi_nodes
                .load(std::sync::atomic::Ordering::Relaxed),
            total_rows as u64,
            "L={num_lanes} tree_multi_nodes"
        );
        assert_eq!(
            live.tree_multi_accepted
                .load(std::sync::atomic::Ordering::Relaxed),
            expected_accepted as u64,
            "L={num_lanes} tree_multi_accepted"
        );
        assert_eq!(
            live.tree_multi_wide_cycles
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "L={num_lanes} tree_multi_wide_cycles"
        );
        assert_eq!(
            live.tree_multi_wide_nodes
                .load(std::sync::atomic::Ordering::Relaxed),
            total_rows as u64,
            "L={num_lanes} tree_multi_wide_nodes"
        );
        assert_eq!(
            live.tree_multi_wide_accepted
                .load(std::sync::atomic::Ordering::Relaxed),
            expected_accepted as u64,
            "L={num_lanes} tree_multi_wide_accepted"
        );
        assert_eq!(
            live.tree_multi_wide_verify_micros
                .load(std::sync::atomic::Ordering::Relaxed),
            live.tree_multi_verify_micros
                .load(std::sync::atomic::Ordering::Relaxed),
            "L={num_lanes} wide verify micros must match aggregate for a single wide wave"
        );
        assert_eq!(
            live.tree_multi2_cycles
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert_eq!(
            live.tree_multi3_cycles
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert_eq!(
            live.tree_multi4_cycles
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert_eq!(
            live.tree_multi2_accepted
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert_eq!(
            live.tree_multi3_accepted
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        assert_eq!(
            live.tree_multi4_accepted
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );

        for l in 0..num_lanes {
            let emitted = &outs[l].tree.emitted_tokens;
            let (want, _) = run_greedy_ar_reference_with_probe(
                &gguf_path,
                KvFormat::Bf16,
                &prompts[l],
                anchors[l],
                emitted.len(),
                0,
            );
            assert_eq!(
                emitted,
                &want,
                "L={num_lanes} lane {} greedy emitted tokens must match AR",
                l + 1
            );
        }
    }

    // Mixed 5-lane wave (4 speculative + 1 AR-only peer): the AR-only peer
    // keeps only its anchor (`keep == 1`, `accepted_draft_count == 0`) and
    // must contribute 0 to `tree_multi_accepted` / `tree_multi_wide_accepted`.
    {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        inner.max_lanes = 8;
        let vocab = inner.decoder.config.vocab_size;
        let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(5);
        let mut histories: Vec<Vec<u32>> = Vec::with_capacity(5);
        let mut anchors = Vec::with_capacity(5);
        for idx in 0..5usize {
            let prompt: Vec<u32> = (0..6)
                .map(|i| ((i * (idx * 4 + 7) + idx * 5 + 1) % vocab) as u32)
                .collect();
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            if idx < 4 {
                assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            }
            let logits = prefill_seq(&mut inner, seq, &prompt);
            let anchor = argmax_u32(&logits);
            let mut history = prompt.clone();
            history.push(anchor);
            prompts.push(prompt);
            histories.push(history);
            anchors.push(anchor);
        }

        let params = make_chat_params(0.0, full_depth, false);
        let mut rngs: Vec<rand::rngs::StdRng> = (0..4)
            .map(|idx| rand::rngs::StdRng::seed_from_u64(0xD500_AA00 + idx as u64))
            .collect();
        let mut reqs: Vec<ScheduledMultiLaneTreeLaneRequest<'_>> = Vec::with_capacity(5);
        for (idx, rng) in rngs.iter_mut().enumerate() {
            reqs.push(ScheduledMultiLaneTreeLaneRequest {
                seq_id: (idx + 1) as u32,
                anchor: anchors[idx],
                first_position: (histories[idx].len() - 1) as u32,
                max_nodes: 4,
                max_depth: 3,
                speculative: true,
                token_history: &histories[idx],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(rng),
            });
        }
        reqs.push(ScheduledMultiLaneTreeLaneRequest {
            seq_id: 5,
            anchor: anchors[4],
            first_position: (histories[4].len() - 1) as u32,
            max_nodes: 1,
            max_depth: 0,
            speculative: false,
            token_history: &histories[4],
            params: &params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: None,
        });
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("mixed 5-lane Metal multi-lane tree must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        assert_eq!(outs.len(), 5);
        assert_eq!(outs[4].tree.tree_nodes, 1, "AR-only peer must run 1 node");
        assert_eq!(
            outs[4].tree.accepted_nodes.len(),
            1,
            "AR-only peer must keep only its anchor"
        );
        assert_eq!(
            outs[4].tree.accepted_draft_count, 0,
            "AR-only peer must have 0 accepted drafts"
        );

        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..5)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(
            cres.iter().all(Result::is_ok),
            "mixed 5-lane commit results must all succeed"
        );
        let expected_spec_accepted: usize = outs[..4]
            .iter()
            .map(|o| o.tree.accepted_nodes.len().saturating_sub(1))
            .sum();
        let expected_all_accepted: usize = outs
            .iter()
            .map(|o| o.tree.accepted_nodes.len().saturating_sub(1))
            .sum();
        assert_eq!(
            expected_all_accepted, expected_spec_accepted,
            "AR-only peer must contribute 0 accepted drafts"
        );
        let live = &inner.decoder.weights.live;
        assert_eq!(
            live.tree_multi_cycles
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        assert_eq!(
            live.tree_multi_lanes
                .load(std::sync::atomic::Ordering::Relaxed),
            5
        );
        assert_eq!(
            live.tree_multi_accepted
                .load(std::sync::atomic::Ordering::Relaxed),
            expected_spec_accepted as u64,
            "mixed 5-lane tree_multi_accepted must count only accepted drafts"
        );
        assert_eq!(
            live.tree_multi_wide_cycles
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        assert_eq!(
            live.tree_multi_wide_accepted
                .load(std::sync::atomic::Ordering::Relaxed),
            expected_spec_accepted as u64,
            "mixed 5-lane tree_multi_wide_accepted must count only accepted drafts"
        );
        for l in 0..5 {
            let emitted = &outs[l].tree.emitted_tokens;
            let (want, _) = run_greedy_ar_reference_with_probe(
                &gguf_path,
                KvFormat::Bf16,
                &prompts[l],
                anchors[l],
                emitted.len(),
                0,
            );
            assert_eq!(
                emitted,
                &want,
                "mixed 5-lane lane {} greedy emitted tokens must match AR",
                l + 1
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Phase 1: an Int8 DFlash2 linear verify wave crossing a 32-token boundary
/// publishes a rolling `StateClass::Checkpoint` at that boundary. Turn close
/// promotes it, and the next turn's prompt containing the previous generated
/// tokens restores at 32 instead of re-prefilling them. The restored suffix
/// logits match a cold full-prompt prefill within the existing Metal INT8
/// prefix-reuse tolerance.
#[test]
fn metal_int8_decode_prefix_linear_partial_boundary_restores() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-linear-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-linear.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    inner.scheduled_turn_opened(1);
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);
    let tokens = vec![
        anchor,
        (anchor + 1) % vocab as u32,
        (anchor + 2) % vocab as u32,
    ];
    let first_position = inner.decoder.history.len() as u32;
    inner
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position,
            tokens: tokens.clone(),
            speculative: true,
        }])
        .unwrap();
    inner
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    assert_eq!(inner.decoder.history.len(), 33);
    let cp = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 32 && e.checkpoint())
        .expect("a rolling checkpoint at the crossed depth-32 boundary");
    let expected_32 = [prompt.as_slice(), &tokens[..2]].concat();
    assert_eq!(cp.tokens(), expected_32.as_slice());
    let cp_id = cp.id();

    // Add one more generated token and close the turn: the final history is
    // 34, so promotion must use the rolling depth-32 checkpoint.
    let probe = (anchor + 3) % vocab as u32;
    let _ = inner.decoder.step(probe).unwrap();
    assert_eq!(inner.decoder.history.len(), 34);
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);
    let promoted = inner
        .prefix_states
        .store
        .get(cp_id)
        .expect("promoted checkpoint remains in the store");
    assert!(
        !promoted.checkpoint(),
        "turn-close promotion makes it durable"
    );
    assert!(inner.prefix_states.decode_tracks.is_empty());

    let mut next_prompt = prompt.clone();
    next_prompt.extend_from_slice(&tokens);
    next_prompt.push(probe);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).unwrap();
    let prefix = inner
        .prime_prefix_state(&next_prompt, true, 32, &[], 0)
        .unwrap();
    assert_eq!(
        prefix.effective_cached_prefix_len(),
        32,
        "next turn restores through the generated tokens at the depth-32 boundary"
    );
    let restored = f32_vec(
        &inner
            .paged_prefill(
                &next_prompt[32..],
                &prefix,
                Stream::default(DeviceType::Gpu),
            )
            .unwrap(),
    );

    let mut cold = make_metal_tree_inner(&gguf_path, KvFormat::Int8, false).0;
    cold.scheduled_turn_opened(2);
    let cold_logits = prefill_seq(&mut cold, 2, &next_prompt);
    let max_diff = restored
        .iter()
        .zip(cold_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 5e-2,
        "restored generated-token prefix vs cold prefill max_diff={max_diff}"
    );
    assert_eq!(
        argmax_u32(&restored),
        argmax_u32(&cold_logits),
        "T=0 greedy token must agree under bounded INT8 prefix parity"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// The generated-token checkpoint is reused as `cachedTokens` on the next
/// turn: when the prior output ends on a block boundary, the cache extends
/// through the full prior prompt plus all previous generated output.
#[test]
fn metal_int8_decode_prefix_cached_tokens_cover_all_generated_output() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-cached-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-cached.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    inner.scheduled_turn_opened(1);
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 9 + 1) % vocab) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let _ = inner
        .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
        .unwrap();
    let output: Vec<u32> = (0..34).map(|i| ((i * 3 + 6) % vocab) as u32).collect();
    for chunk in output.chunks(3) {
        inner
            .verify_mtp(&[ScheduledVerifyRow {
                seq_id: 1,
                first_position: inner.decoder.history.len() as u32,
                tokens: chunk.to_vec(),
                speculative: true,
            }])
            .unwrap();
        inner
            .commit_mtp(&[ScheduledVerifyCommit {
                seq_id: 1,
                keep: chunk.len(),
            }])
            .unwrap()
            .remove(0)
            .unwrap();
    }
    assert_eq!(inner.decoder.history.len(), prompt.len() + output.len());
    let cp = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 64 && e.checkpoint())
        .expect("a rolling checkpoint at the exact end of the generated output");
    assert_eq!(cp.tokens().len(), 64);

    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);
    let mut next_prompt = prompt.clone();
    next_prompt.extend_from_slice(&output);
    next_prompt.push((output[33] + 1) % vocab as u32);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).unwrap();
    let next_prefix = inner
        .prime_prefix_state(&next_prompt, true, 32, &[], 0)
        .unwrap();
    assert_eq!(
        next_prefix.effective_cached_prefix_len(),
        prompt.len() + output.len(),
        "cachedTokens must include the full previous prompt and generated output"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// The ordinary batched AR decode hook also captures an exact block
/// boundary with the Metal decode-prefix path active (the full trace mixes linear
/// AR steps with its verify waves).
#[test]
fn metal_int8_decode_prefix_ar_step_captures_exact_boundary() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-ar-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-ar.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    inner.scheduled_turn_opened(1);
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..31).map(|i| ((i * 3 + 2) % vocab) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);
    inner.run_paged_decode_step_batched(&[(1, anchor)]).unwrap();
    assert_eq!(inner.decoder.history.len(), 32);
    let cp_id = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 32 && e.checkpoint())
        .expect("AR decode must capture the exact depth-32 boundary")
        .id();
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);
    assert!(
        !inner
            .prefix_states
            .store
            .get(cp_id)
            .expect("promoted AR checkpoint")
            .checkpoint()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Phase 2: a Metal verify-tree wave crossing a 32-token boundary captures the
/// GDN/PLE cell at the crossed boundary from the tree ticket's tapes (not from
/// the post-commit end state). The next turn restores through the generated
/// tokens at depth 32 and matches a cold prefill within the Metal INT8
/// prefix-reuse tolerance.
#[test]
fn metal_int8_decode_prefix_tree_partial_boundary_restores() {
    use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-tree-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-tree.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    inner.scheduled_turn_opened(1);
    assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..31).map(|i| ((i * 7 + 2) % vocab) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);
    let mut history = prompt.clone();
    history.push(anchor);
    let params = make_chat_params(0.0, full_depth, false);
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xD3C0_DE01);
    let _ = inner
        .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
            seq_id: 1,
            anchor,
            first_position: prompt.len() as u32,
            max_nodes: 8,
            max_depth: full_depth,
            token_history: &history,
            params: &params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: &mut rng,
        })
        .unwrap()
        .expect("the Int8 DFlash2 fixture must admit a solo Metal tree");
    let tree_tokens = inner
        .open_solo_tree_tokens_for_test(1)
        .expect("verified Metal solo tree is open");
    assert!(tree_tokens.len() >= 2);
    assert_eq!(tree_tokens[0], anchor);

    // Commit a real two-node path through the verified tree. This crosses
    // depth 32 at the anchor, so the checkpoint must come from the tree
    // ticket's partial-boundary reconstruction rather than the end state.
    let keep_nodes = [0usize, 1usize];
    let emitted = [tree_tokens[0], tree_tokens[1]];
    inner
        .commit_scheduled_solo_verify_tree(1, &keep_nodes, true, &emitted)
        .unwrap();
    assert_eq!(inner.decoder.history.len(), 33);
    let cp = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 32 && e.checkpoint())
        .expect("a rolling checkpoint at the tree-crossed depth-32 boundary");
    let expected_32 = [prompt.as_slice(), &tree_tokens[..1]].concat();
    assert_eq!(cp.tokens(), expected_32.as_slice());

    let probe = (anchor + 4) % vocab as u32;
    let _ = inner.decoder.step(probe).unwrap();
    assert_eq!(inner.decoder.history.len(), 34);
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);

    let mut next_prompt = prompt.clone();
    next_prompt.extend_from_slice(&tree_tokens[..2]);
    next_prompt.push(probe);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).unwrap();
    let next_prefix = inner
        .prime_prefix_state(&next_prompt, true, 32, &[], 0)
        .unwrap();
    assert_eq!(
        next_prefix.effective_cached_prefix_len(),
        32,
        "next turn restores through the tree-generated tokens at the depth-32 boundary"
    );
    let restored = f32_vec(
        &inner
            .paged_prefill(
                &next_prompt[32..],
                &next_prefix,
                Stream::default(DeviceType::Gpu),
            )
            .unwrap(),
    );

    let mut cold = make_metal_tree_inner(&gguf_path, KvFormat::Int8, false).0;
    cold.scheduled_turn_opened(2);
    let cold_logits = prefill_seq(&mut cold, 2, &next_prompt);
    let max_diff = restored
        .iter()
        .zip(cold_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 5e-2,
        "restored tree-generated prefix vs cold prefill max_diff={max_diff}"
    );
    assert_eq!(
        argmax_u32(&restored),
        argmax_u32(&cold_logits),
        "T=0 greedy token must agree under bounded INT8 tree prefix parity"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Phase 2 multi-lane variant: the crossed boundary is captured from a lane's
/// Metal multi-lane tree ticket while a peer lane commits in the same wave.
#[test]
fn metal_int8_decode_prefix_multi_lane_tree_boundary_captures() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-multi-tree-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-multi-tree.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    let vocab = inner.decoder.config.vocab_size;
    let prompts: [Vec<u32>; 2] = [
        (0..31).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
        (0..5).map(|i| ((i * 11 + 3) % vocab) as u32).collect(),
    ];
    let mut histories = prompts.to_vec();
    let mut anchors = Vec::new();
    for (idx, prompt) in prompts.iter().enumerate() {
        let seq = (idx + 1) as u32;
        inner.scheduled_turn_opened(seq);
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        inner.activate_paged_seq(seq).unwrap();
        let prefix = inner.prime_prefix_state(prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let anchor = argmax_u32(&logits);
        anchors.push(anchor);
        histories[idx].push(anchor);
    }
    let params = make_chat_params(0.0, full_depth, false);
    let mut rngs = [
        rand::rngs::StdRng::seed_from_u64(0xD3C0_DE11),
        rand::rngs::StdRng::seed_from_u64(0xD3C0_DE12),
    ];
    let [r0, r1] = &mut rngs;
    let mut reqs = vec![
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 1,
            anchor: anchors[0],
            first_position: (histories[0].len() - 1) as u32,
            max_nodes: 8,
            max_depth: full_depth,
            speculative: true,
            token_history: &histories[0],
            params: &params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(r0),
        },
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 2,
            anchor: anchors[1],
            first_position: (histories[1].len() - 1) as u32,
            max_nodes: 8,
            max_depth: full_depth,
            speculative: true,
            token_history: &histories[1],
            params: &params,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(r1),
        },
    ];
    let outs: Vec<_> = inner
        .try_verify_scheduled_multi_lane_tree(&mut reqs)
        .unwrap()
        .expect("the Int8 DFlash2 fixture must admit a two-lane Metal tree")
        .into_iter()
        .map(Result::unwrap)
        .collect();
    let tree_tokens = inner
        .pending_multi_lane_tree_tokens_for_test(1)
        .expect("multi-lane lane 1 tree is open");
    assert!(tree_tokens.len() >= 2);
    assert_eq!(tree_tokens[0], anchors[0]);
    let keep_lane1 = [0usize, 1usize];
    let emitted_lane1 = [tree_tokens[0], tree_tokens[1]];
    let commits = [
        ScheduledMultiLaneTreeCommit {
            seq_id: 1,
            keep_nodes: &keep_lane1,
            is_contiguous_prefix: true,
            emitted_tokens: &emitted_lane1,
        },
        ScheduledMultiLaneTreeCommit {
            seq_id: 2,
            keep_nodes: &outs[1].tree.accepted_nodes,
            is_contiguous_prefix: outs[1].tree.is_contiguous_prefix,
            emitted_tokens: &outs[1].tree.emitted_tokens,
        },
    ];
    let results = inner
        .commit_scheduled_multi_lane_verify_tree(&commits)
        .unwrap();
    assert!(results.iter().all(Result::is_ok));
    let cp = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 32 && e.checkpoint())
        .expect("multi-lane tree crossing must publish the depth-32 checkpoint");
    let expected_32 = [prompts[0].as_slice(), &tree_tokens[..1]].concat();
    assert_eq!(cp.tokens(), expected_32.as_slice());

    for seq in [1u32, 2] {
        inner.scheduled_turn_closed(seq);
        inner.activate_paged_seq(seq).unwrap();
        inner.finalize_paged_turn(true, 0);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// The Metal INT8 + DFlash2 decode-prefix feature is on by default for
/// eligible loads, while ineligible loads stay on the prompt-only path.
#[test]
fn metal_decode_prefix_enabled_by_default_and_gated_off_for_ineligible_loads() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-gates-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-gates.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let prime_and_check_tracks = |mut inner: Inner, expect_track: bool, label: &str| {
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..30).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let _ = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        assert_eq!(
            inner.prefix_states.decode_tracks.contains_key(&1),
            expect_track,
            "{label}"
        );
    };

    prime_and_check_tracks(
        make_metal_tree_inner(&gguf_path, KvFormat::Int8, true).0,
        true,
        "Metal INT8 + DFlash2 must create decode tracks by default",
    );

    let (mut inline_mtp, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    inline_mtp.has_mtp = true;
    prime_and_check_tracks(inline_mtp, false, "native inline MTP must stay gated off");

    let (mut exclusive, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    exclusive.exclusive_turn = true;
    prime_and_check_tracks(exclusive, false, "exclusive turns must stay gated off");

    // Media digests are cleared by a cold prime reset, so exercise the gate on
    // a warm continuation where the digests survive priming.
    {
        let (mut media, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = media.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..30).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        media.scheduled_turn_opened(1);
        media.activate_paged_seq(1).unwrap();
        let prefix = media.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let _ = media
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap();
        media.scheduled_turn_closed(1);
        media.finalize_paged_turn(true, 0);
        let mut continuation = prompt.clone();
        continuation.push(prompt[0]);
        media.decoder.media_digests.push([0; 4]);
        media.scheduled_turn_opened(1);
        let _ = media
            .prime_prefix_state(&continuation, true, 32, &[], 0)
            .unwrap();
        assert!(
            !media.decoder.media_digests.is_empty(),
            "warm continuation must preserve the media digests"
        );
        assert!(
            !media.prefix_states.decode_tracks.contains_key(&1),
            "media metadata must stay gated off"
        );
    }

    prime_and_check_tracks(
        make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true).0,
        false,
        "non-INT8 KV formats must stay gated off",
    );

    let (mut no_draft, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    no_draft.draft = None;
    prime_and_check_tracks(
        no_draft,
        false,
        "a load without the DFlash2 draft must stay gated off",
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Exact continuation: an exact-boundary decode checkpoint restored into a
/// new turn and stepped with the same decode kernel produces bit-identical
/// target logits to continuing the original live sequence.
#[test]
fn metal_int8_decode_prefix_exact_continuation_parity() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-exact-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-exact.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    // Bit-exact GDN state restoration needs the FP32 prefix codec; the
    // default INT8 codec is covered by the bounded cold-prefill tests.
    let _fp32_state = mlx_core::models::qwen4_exp::decoder::scoped_prefix_state_fp32(true);
    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    inner.scheduled_turn_opened(1);
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 3 + 7) % vocab) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);
    let tokens = [anchor, (anchor + 2) % vocab as u32];
    inner
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: inner.decoder.history.len() as u32,
            tokens: tokens.to_vec(),
            speculative: true,
        }])
        .unwrap();
    inner
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
        .unwrap()
        .remove(0)
        .unwrap();
    assert_eq!(inner.decoder.history.len(), 32);
    let probe = (anchor + 6) % vocab as u32;
    let live_probe = inner
        .decoder
        .step(probe)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);

    let mut next_prompt = prompt.clone();
    next_prompt.extend_from_slice(&tokens);
    next_prompt.push(probe);
    next_prompt.push((anchor + 7) % vocab as u32);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).unwrap();
    let restored_prefix = inner
        .prime_prefix_state(&next_prompt, true, 32, &[], 0)
        .unwrap();
    assert_eq!(restored_prefix.effective_cached_prefix_len(), 32);
    let restored_probe = inner
        .decoder
        .step(probe)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    assert_eq!(
        live_probe.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        restored_probe
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "restored checkpoint exact continuation must be bit-identical"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Preemption retires the disposable rolling checkpoint through the same path
/// as Design B; a preempted turn cannot leave a stale generated-token state.
#[test]
fn metal_int8_decode_prefix_preemption_discards_rolling_checkpoint() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};
    use mlx_core::engine::scheduler::PreemptionMode;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-preempt-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-preempt.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    inner.scheduled_turn_opened(1);
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 5 + 9) % vocab) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);
    let tokens = [
        anchor,
        (anchor + 1) % vocab as u32,
        (anchor + 2) % vocab as u32,
    ];
    inner
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: inner.decoder.history.len() as u32,
            tokens: tokens.to_vec(),
            speculative: true,
        }])
        .unwrap();
    inner
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    let cp_id = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 32 && e.checkpoint())
        .expect("rolling checkpoint before preemption")
        .id();
    inner.activate_paged_seq(1).unwrap();
    inner
        .preempt_scheduled_cache(1, 0, PreemptionMode::Recompute)
        .unwrap();
    assert!(inner.prefix_states.decode_tracks.is_empty());
    assert!(
        inner.prefix_states.store.entries().all(|e| e.id() != cp_id),
        "preemption must retire the rolling generated-token checkpoint"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// `preempt_scheduled_cache_with_prompt`:
/// 1. Discards short-reply rolling checkpoints (`depth < prompt_replay + 2048`).
/// 2. Promotes long-reply rolling checkpoints (`depth >= prompt_replay + 2048`)
///    to durable `Ordinary`, validates via `request_tokens_for(seq)` even while
///    another peer seq is active, registers blocks, and releases victim's
///    `BlockTable`.
/// 3. Never fails victim release when a peer's pending Metal tree commit fails
///    during preemption (quarantines the failing peer instead).
#[test]
fn metal_int8_decode_prefix_preemption_with_prompt_preserves_long_reply_and_discards_short() {
    use mlx_core::disk_tier::prefix_disk::MINIMUM_ROWS;
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};
    use mlx_core::engine::scheduler::PreemptionMode;
    use mlx_core::models::qwen4_exp::paged;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-preempt-prompt-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-preempt-prompt.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    // Part 1: Short reply (< prompt_replay + 2048) must still be discarded.
    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    let cfg = inner.decoder.config.clone();
    inner.decoder.paged = Some(paged::create_with_blocks(&cfg, 96, 96).unwrap());
    inner.scheduled_turn_opened(1);
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 5 + 9) % vocab) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);
    let tokens = [
        anchor,
        (anchor + 1) % vocab as u32,
        (anchor + 2) % vocab as u32,
    ];
    inner
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: inner.decoder.history.len() as u32,
            tokens: tokens.to_vec(),
            speculative: true,
        }])
        .unwrap();
    inner
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    let short_cp = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 32 && e.checkpoint())
        .expect("short-reply rolling checkpoint")
        .id();
    inner
        .preempt_scheduled_cache_with_prompt(1, prompt.len() as u32, 0, PreemptionMode::Recompute)
        .unwrap();
    assert!(
        inner.prefix_states.store.get(short_cp).is_none(),
        "short reply (< prompt_replay + 2048) rolling checkpoint must be discarded"
    );

    // Part 2: Long reply (depth = 2048 >= prompt_replay (0) + 2048) while
    // another peer seq 2 is the active adapter sequence.
    inner.release_scheduled_recurrent_for(1);
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let seed32: Vec<u32> = (0..32).map(|i| ((i * 5 + 9) % vocab) as u32).collect();
    let p2 = inner.prime_prefix_state(&seed32, true, 32, &[], 0).unwrap();
    let _ = inner
        .paged_prefill(&seed32, &p2, Stream::default(DeviceType::Gpu))
        .unwrap();
    let grid = inner.decoder.prefill_slice_size();
    let long_cell = inner
        .decoder
        .cell(grid)
        .unwrap()
        .expect("32-token boundary must yield a valid Cell");
    let long_depth = MINIMUM_ROWS; // 2048
    let extra_tokens: Vec<u32> = (seed32.len()..long_depth)
        .map(|i| ((i * 7 + 3) % vocab) as u32)
        .collect();
    {
        let adapter = inner.decoder.paged.as_mut().unwrap();
        adapter.reserve_rows(extra_tokens.len() as u32).unwrap();
        adapter.record_tokens(&extra_tokens).unwrap();
    }
    inner.decoder.history.extend_from_slice(&extra_tokens);
    inner
        .store_bf16_decode_checkpoint_checked_for_test(1, long_depth, long_cell)
        .unwrap();
    let long_cp = inner
        .prefix_states
        .decode_tracks
        .get(&1)
        .and_then(|t| t.checkpoint)
        .expect("long-reply rolling checkpoint must be tracked")
        .0;
    assert!(inner.prefix_states.store.get(long_cp).unwrap().checkpoint());

    // Activate peer seq 2 so `adapter.active_seq_id() != Some(1)` during preemption.
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).unwrap();
    let peer_prompt: Vec<u32> = (0..16).map(|i| ((i * 3 + 1) % vocab) as u32).collect();
    let p_peer = inner
        .prime_prefix_state(&peer_prompt, true, 32, &[], 0)
        .unwrap();
    let _ = inner
        .paged_prefill(&peer_prompt, &p_peer, Stream::default(DeviceType::Gpu))
        .unwrap();
    assert_eq!(inner.active_seq, Some(2));

    inner
        .preempt_scheduled_cache_with_prompt(1, prompt.len() as u32, 0, PreemptionMode::Recompute)
        .unwrap();
    assert!(
        !inner.prefix_states.decode_tracks.contains_key(&1),
        "promoted long-reply tracker must be removed on preemption"
    );
    let promoted = inner
        .prefix_states
        .store
        .get(long_cp)
        .expect("long-reply checkpoint must survive preemption");
    assert!(
        !promoted.checkpoint(),
        "long-reply rolling checkpoint >= prompt_replay + 2048 must be promoted to Ordinary"
    );
    assert!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_none(),
        "victim seq 1's BlockTable must be released"
    );
    assert_eq!(
        inner.decoder.paged.as_ref().unwrap().active_seq_id(),
        Some(2),
        "active peer seq 2 must be restored on adapter after victim preemption"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// A state-room refusal while capturing a rolling checkpoint is non-fatal:
/// the verify commit succeeds and the turn closes normally without a
/// generated-token state.
#[test]
fn metal_int8_decode_prefix_capture_refusal_is_nonfatal() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-refusal-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-refusal.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    inner.scheduled_turn_opened(1);
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 7 + 11) % vocab) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);
    let tokens = [
        anchor,
        (anchor + 1) % vocab as u32,
        (anchor + 2) % vocab as u32,
    ];
    inner.prefix_states.room_override = Some(0);
    inner
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: inner.decoder.history.len() as u32,
            tokens: tokens.to_vec(),
            speculative: true,
        }])
        .unwrap();
    inner
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    assert_eq!(inner.decoder.history.len(), 33);
    assert!(
        inner
            .prefix_states
            .store
            .entries()
            .all(|e| !(e.depth() == 32 && e.checkpoint())),
        "room refusal must skip the checkpoint, not fail the turn"
    );
    assert!(inner.prefix_states.counters.refused_room > 0);
    inner.prefix_states.room_override = None;
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);
    assert!(inner.prefix_states.decode_tracks.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

/// Concurrent adoption: another open turn can restore a rolling checkpoint
/// while its owner still decodes. `use_state` makes it durable, and the
/// owner's later turn-close promotion must not retire the adopted state.
#[test]
fn metal_int8_decode_prefix_concurrent_adoption_is_stable() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-adopt-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-adopt.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    inner.scheduled_turn_opened(1);
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 11 + 5) % vocab) as u32).collect();
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);
    let tokens = [
        anchor,
        (anchor + 1) % vocab as u32,
        (anchor + 2) % vocab as u32,
    ];
    inner
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position: inner.decoder.history.len() as u32,
            tokens: tokens.to_vec(),
            speculative: true,
        }])
        .unwrap();
    inner
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    let cp_id = inner
        .prefix_states
        .store
        .entries()
        .find(|e| e.depth() == 32 && e.checkpoint())
        .expect("rolling checkpoint before adoption")
        .id();

    // A second open turn restores the rolling checkpoint while its owner
    // is still live.
    let mut adopted_prompt = prompt.clone();
    adopted_prompt.extend_from_slice(&tokens[..2]);
    adopted_prompt.push((anchor + 9) % vocab as u32);
    inner.scheduled_turn_opened(2);
    inner.activate_paged_seq(2).unwrap();
    let adopted_prefix = inner
        .prime_prefix_state(&adopted_prompt, true, 32, &[], 0)
        .unwrap();
    assert_eq!(adopted_prefix.effective_cached_prefix_len(), 32);
    assert!(
        !inner
            .prefix_states
            .store
            .get(cp_id)
            .expect("adopted checkpoint entry")
            .checkpoint(),
        "use_state must make an adopted checkpoint ordinary"
    );
    let _ = inner
        .paged_prefill(
            &adopted_prompt[32..],
            &adopted_prefix,
            Stream::default(DeviceType::Gpu),
        )
        .unwrap();

    // The owner closes later; its promotion must preserve the adopted
    // entry used by the peer.
    inner.activate_paged_seq(1).unwrap();
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);
    assert!(inner.prefix_states.store.get(cp_id).is_some());
    inner.activate_paged_seq(2).unwrap();
    inner.scheduled_turn_closed(2);
    inner.finalize_paged_turn(true, 0);
    assert!(inner.prefix_states.store.get(cp_id).is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

/// Promoted generated-token states participate in the idle demotion tier and
/// survive both idle demotion and a full model restart through the SSD cache.
/// The disposable rolling checkpoint is gone after promotion; the ordinary
/// state keeps its RAM copy only until the idle sweep and restores from disk.
#[test]
fn metal_int8_decode_prefix_promotes_to_ssd_survives_idle_and_restart() {
    use mlx_core::engine::backend::ChatBackend;
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};
    use std::time::{Duration, Instant};

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-ssd-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-ssd.gguf");
    write_metal_tree_test_gguf(&gguf_path);
    let cache_root = dir.join("cache");
    let temp_root = dir.join("tmp");
    std::fs::create_dir_all(&cache_root).unwrap();
    std::fs::create_dir_all(&temp_root).unwrap();
    let options = mlx_core::disk_tier::DiskTierOptions {
        temp_root: Some(temp_root),
        ..mlx_core::disk_tier::DiskTierOptions::from_load(
            Some("1073741824"),
            true,
            Some(cache_root.to_string_lossy().into_owned()),
        )
        .unwrap()
    };
    let identity = "decode-prefix-ssd";
    let next_prompt: Vec<u32> = {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        inner.open_prefix_disk(&options, Some(identity), None);
        assert!(inner.disk.is_some());
        inner.disk.as_mut().unwrap().minimum = 32;
        inner.scheduled_turn_opened(1);
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..30).map(|i| ((i * 13 + 7) % vocab) as u32).collect();
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let anchor = argmax_u32(&logits);
        let tokens = [
            anchor,
            (anchor + 1) % vocab as u32,
            (anchor + 2) % vocab as u32,
        ];
        inner
            .verify_mtp(&[ScheduledVerifyRow {
                seq_id: 1,
                first_position: inner.decoder.history.len() as u32,
                tokens: tokens.to_vec(),
                speculative: true,
            }])
            .unwrap();
        inner
            .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
            .unwrap()
            .remove(0)
            .unwrap();
        let cp_id = inner
            .prefix_states
            .store
            .entries()
            .find(|e| e.depth() == 32 && e.checkpoint())
            .expect("rolling checkpoint before turn close")
            .id();
        inner.scheduled_turn_closed(1);
        inner.finalize_paged_turn(true, 0);
        assert!(
            !inner
                .prefix_states
                .store
                .get(cp_id)
                .expect("promoted state")
                .checkpoint(),
            "promotion happens before SSD/idle handling"
        );
        inner.flush_disk(Instant::now() + Duration::from_secs(20));
        assert!(
            inner
                .prefix_states
                .store
                .get(cp_id)
                .is_some_and(|e| e.disk().is_some()),
            "promoted decode state must be handed to the SSD tier"
        );

        // Close all turns and enable immediate idle demotion. The promoted
        // ordinary state may drop its RAM copy only after its chain is SSD
        // intact; the disposable rolling checkpoint is already gone.
        inner.prefix_states.idle_demote_delay_override = Some(Duration::ZERO);
        inner.set_turn_cancel_flag(None);
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            inner.tick_state_disk(mlx_core::disk_tier::state_disk::Tick::Poll);
            if inner
                .prefix_states
                .store
                .get(cp_id)
                .is_some_and(|e| e.ram().is_none())
            {
                break;
            }
            assert!(Instant::now() < deadline, "idle demotion never ran");
            std::thread::sleep(Duration::from_millis(10));
        }
        let intact = inner.prefix_states.store.get(cp_id).is_some_and(|entry| {
            inner
                .disk
                .as_ref()
                .is_some_and(|disk| disk.entry_ssd_intact(entry))
        });
        assert!(intact, "demoted promoted state must be SSD-intact");
        assert!(
            inner
                .prefix_states
                .store
                .entries()
                .all(|e| e.id() != cp_id || !e.checkpoint()),
            "the disposable rolling checkpoint must not survive promotion"
        );
        let mut prompt_out = prompt.clone();
        prompt_out.extend_from_slice(&tokens);
        prompt_out.push((anchor + 5) % vocab as u32);
        prompt_out.push((anchor + 6) % vocab as u32);
        prompt_out
    };

    // A fresh model over the same persistent namespace restores the promoted
    // generated-token state from SSD.
    let mut restarted = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true).0;
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        restarted.open_prefix_disk(&options, Some(identity), None);
        if restarted
            .disk
            .as_ref()
            .is_some_and(|disk| disk.tier().persistent)
        {
            restarted.disk.as_mut().unwrap().minimum = 32;
            break;
        }
        restarted.disk = None;
        assert!(Instant::now() < deadline, "the namespace stays held");
        std::thread::sleep(Duration::from_millis(10));
    }
    restarted.scheduled_turn_opened(2);
    restarted.activate_paged_seq(2).unwrap();
    let prefix = restarted
        .prime_prefix_state(&next_prompt, true, 32, &[], 0)
        .unwrap();
    assert_eq!(
        prefix.effective_cached_prefix_len(),
        32,
        "restart restores the promoted decode state at the depth-32 boundary"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Partial abort / fault isolation and cache release/preempt cleanup on an
/// open multi-lane Metal tree wave.
#[test]
fn multi_lane_tree_metal_abort_isolation_and_release_cleanup() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ml-tree-metal-abort-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-abort.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
    let vocab = inner.decoder.config.vocab_size;
    let p1: Vec<u32> = (0..6).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
    let p2: Vec<u32> = (0..10).map(|i| ((i * 7 + 3) % vocab) as u32).collect();

    inner.scheduled_turn_opened(1);
    assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
    let a1 = argmax_u32(&prefill_seq(&mut inner, 1, &p1));
    let mut h1 = p1.clone();
    h1.push(a1);

    inner.scheduled_turn_opened(2);
    assert!(inner.begin_scheduled_speculation(2, 0).unwrap());
    let a2 = argmax_u32(&prefill_seq(&mut inner, 2, &p2));
    let mut h2 = p2.clone();
    h2.push(a2);

    let greedy = make_chat_params(0.0, full_depth, false);
    let mut r0 = rand::rngs::StdRng::seed_from_u64(0xD401);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(0xD402);

    // A. Open a 2-lane wave, abort ONLY seq 2, and commit seq 1 cleanly.
    let mut reqs = vec![
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 1,
            anchor: a1,
            first_position: p1.len() as u32,
            max_nodes: 8,
            max_depth: 7,
            speculative: true,
            token_history: &h1,
            params: &greedy,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r0),
        },
        ScheduledMultiLaneTreeLaneRequest {
            seq_id: 2,
            anchor: a2,
            first_position: p2.len() as u32,
            max_nodes: 8,
            max_depth: 7,
            speculative: true,
            token_history: &h2,
            params: &greedy,
            suppressed_open_token: None,
            stop_tokens: &[],
            rng: Some(&mut r1),
        },
    ];
    let outs: Vec<_> = inner
        .try_verify_scheduled_multi_lane_tree(&mut reqs)
        .unwrap()
        .expect("abort-isolation wave must admit")
        .into_iter()
        .map(Result::unwrap)
        .collect();

    // Abort only seq 2; seq 2 must revert to its exact pre-wave history/KV len.
    inner.abort_scheduled_multi_lane_verify_tree(&[2]);
    let commit1 = [ScheduledMultiLaneTreeCommit {
        seq_id: 1,
        keep_nodes: &outs[0].tree.accepted_nodes,
        is_contiguous_prefix: outs[0].tree.is_contiguous_prefix,
        emitted_tokens: &outs[0].tree.emitted_tokens,
    }];
    let cres = inner
        .commit_scheduled_multi_lane_verify_tree(&commit1)
        .unwrap();
    assert!(cres.len() == 1 && cres[0].is_ok());

    // Surviving seq 1 matches sequential AR reference bit-for-bit.
    let probe1 = *outs[0].tree.emitted_tokens.last().unwrap();
    let (want1, want_probe1) = run_greedy_ar_reference_with_probe(
        &gguf_path,
        KvFormat::Bf16,
        &p1,
        a1,
        outs[0].tree.emitted_tokens.len(),
        probe1,
    );
    assert_eq!(outs[0].tree.emitted_tokens, want1);
    inner.activate_paged_seq(1).unwrap();
    let got_probe1 = f32_vec(&inner.decoder.step(probe1).unwrap());
    let diff1 = got_probe1
        .iter()
        .zip(want_probe1.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff1 < 5e-2, "surviving seq 1 parity diff={diff1}");

    // Aborted seq 2 must still be intact at pre-wave `p2.len()` and match AR on `a2`.
    inner.activate_paged_seq(2).unwrap();
    assert_eq!(inner.decoder.history.len(), p2.len());
    let got_a2_logits = f32_vec(&inner.decoder.step(a2).unwrap());
    let (_, want_a2_logits) =
        run_greedy_ar_reference_with_probe(&gguf_path, KvFormat::Bf16, &p2, a2, 0, a2);
    let diff2 = got_a2_logits
        .iter()
        .zip(want_a2_logits.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff2 < 5e-2, "aborted seq 2 intact parity diff={diff2}");

    // B. Per-lane sampled submit fault isolation (guarded for paravirt macOS CI).
    if unsafe { mlx_sys::mlx_dflash2_sampled_tree_supported() } {
        let (mut s_inner, s_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        s_inner.scheduled_turn_opened(1);
        assert!(s_inner.begin_scheduled_speculation(1, 0).unwrap());
        let sa1 = argmax_u32(&prefill_seq(&mut s_inner, 1, &p1));
        let mut sh1 = p1.clone();
        sh1.push(sa1);
        s_inner.scheduled_turn_opened(2);
        assert!(s_inner.begin_scheduled_speculation(2, 0).unwrap());
        let sa2 = argmax_u32(&prefill_seq(&mut s_inner, 2, &p2));
        let mut sh2 = p2.clone();
        sh2.push(sa2);
        s_inner.draft.as_mut().unwrap().fail_sampled_tree_submit_seq = Some(1);

        let sampled = make_chat_params(0.8, s_depth, false);
        let mut sr0 = rand::rngs::StdRng::seed_from_u64(0xD501);
        let mut sr1 = rand::rngs::StdRng::seed_from_u64(0xD502);
        let mut sreqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: sa1,
                first_position: p1.len() as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &sh1,
                params: &sampled,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut sr0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: sa2,
                first_position: p2.len() as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &sh2,
                params: &sampled,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut sr1),
            },
        ];
        let souts = s_inner
            .try_verify_scheduled_multi_lane_tree(&mut sreqs)
            .unwrap()
            .expect("sampled submit fault isolation must admit");
        assert!(
            souts[0].is_err(),
            "fault-injected seq 1 must return per-lane Err"
        );
        let ok2 = souts[1]
            .as_ref()
            .expect("healthy peer seq 2 must survive seq 1 sampled submit failure");
        let c2 = [ScheduledMultiLaneTreeCommit {
            seq_id: 2,
            keep_nodes: &ok2.tree.accepted_nodes,
            is_contiguous_prefix: ok2.tree.is_contiguous_prefix,
            emitted_tokens: &ok2.tree.emitted_tokens,
        }];
        let scres = s_inner
            .commit_scheduled_multi_lane_verify_tree(&c2)
            .unwrap();
        assert!(scres.len() == 1 && scres[0].is_ok());
    }

    // C. Releasing a sequence while a multi-lane wave is open cleans up without leaking.
    {
        let (mut r_inner, r_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        r_inner.scheduled_turn_opened(1);
        assert!(r_inner.begin_scheduled_speculation(1, 0).unwrap());
        let ra1 = argmax_u32(&prefill_seq(&mut r_inner, 1, &p1));
        let mut rh1 = p1.clone();
        rh1.push(ra1);
        r_inner.scheduled_turn_opened(2);
        assert!(r_inner.begin_scheduled_speculation(2, 0).unwrap());
        let ra2 = argmax_u32(&prefill_seq(&mut r_inner, 2, &p2));
        let mut rh2 = p2.clone();
        rh2.push(ra2);
        let r_greedy = make_chat_params(0.0, r_depth, false);
        let mut rr0 = rand::rngs::StdRng::seed_from_u64(0xD601);
        let mut rr1 = rand::rngs::StdRng::seed_from_u64(0xD602);
        let mut rreqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: ra1,
                first_position: p1.len() as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &rh1,
                params: &r_greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut rr0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: ra2,
                first_position: p2.len() as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &rh2,
                params: &r_greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut rr1),
            },
        ];
        let _ = r_inner
            .try_verify_scheduled_multi_lane_tree(&mut rreqs)
            .unwrap()
            .expect("release-cleanup wave must admit");
        r_inner.release_scheduled_cache(1).unwrap();
        r_inner
            .preempt_scheduled_cache(2, 0, mlx_core::engine::scheduler::PreemptionMode::Recompute)
            .unwrap();
        assert!(
            r_inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none()
        );
        assert!(
            r_inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(2)
                .is_none()
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Track D3-C: Stage-A eager DFlash2 append + async commit overlap across
/// consecutive Metal multi-lane waves, plus fault-injected eager-draft rollback
/// recovery that never fails already-committed target turns.
#[test]
fn multi_lane_tree_metal_eager_append_overlap_and_rollback() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ml-tree-metal-eager-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-eager.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
    let vocab = inner.decoder.config.vocab_size;
    let prompts: [Vec<u32>; 2] = [
        (0..6).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
        (0..10).map(|i| ((i * 7 + 3) % vocab) as u32).collect(),
    ];
    let mut histories: Vec<Vec<u32>> = prompts.to_vec();
    let mut first_anchors = Vec::with_capacity(2);
    let mut anchors = Vec::with_capacity(2);
    let mut emitted_all: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    for (idx, prompt) in prompts.iter().enumerate() {
        let seq = (idx + 1) as u32;
        inner.scheduled_turn_opened(seq);
        assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        let a = argmax_u32(&prefill_seq(&mut inner, seq, prompt));
        first_anchors.push(a);
        anchors.push(a);
        histories[idx].push(a);
    }

    let greedy = make_chat_params(0.0, full_depth, false);
    let mut r0 = rand::rngs::StdRng::seed_from_u64(0xE100);
    let mut r1 = rand::rngs::StdRng::seed_from_u64(0xE200);

    // Wave 0: healthy Stage-A eager append inside commit must drain `pending_taps`
    // and advance `draft_lane_context(seq).logical_len()` to `histories[l].len() - 1`.
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Wave 0 must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
            let seq = (l + 1) as u32;
            assert_eq!(
                inner.draft_lane_context(seq).unwrap().logical_len() as usize,
                histories[l].len() - 1,
                "Wave 0 lane {seq} must eagerly append inside Metal commit"
            );
            assert_eq!(inner.draft_lane_pending_taps_len(seq), Some(0));
        }
    }

    // Wave 1: inject eager draft flush failure AFTER target commit succeeds.
    let pre_fault_ctx_lens = [
        inner.draft_lane_context(1).unwrap().logical_len(),
        inner.draft_lane_context(2).unwrap().logical_len(),
    ];
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Wave 1 must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = Inner::with_fail_next_eager_draft_async_eval(|| {
            inner.commit_scheduled_multi_lane_verify_tree(&commits)
        })
        .expect("eager draft flush failure MUST NOT fail target commit");
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
            let seq = (l + 1) as u32;
            assert_eq!(
                inner.draft_lane_context(seq).unwrap().logical_len(),
                pre_fault_ctx_lens[l],
                "Wave 1 lane {seq} draft context must roll back on eager flush failure"
            );
            assert_eq!(
                inner.draft_lane_pending_taps_len(seq),
                Some(1),
                "Wave 1 lane {seq} must preserve pending_taps for Wave 2 catch-up"
            );
        }
    }

    // Wave 2: recover cleanly from preserved `pending_taps` and resume eager append.
    {
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[0],
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &histories[1],
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Wave 2 recovery must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        for (l, out) in outs.iter().enumerate() {
            assert!(
                out.tree.tree_nodes >= 2,
                "Wave 2 lane {} must resume multi-node speculation",
                l + 1
            );
        }
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        for l in 0..2 {
            let emitted = &outs[l].tree.emitted_tokens;
            emitted_all[l].extend_from_slice(emitted);
            histories[l].extend_from_slice(emitted);
            anchors[l] = *emitted.last().unwrap();
            let seq = (l + 1) as u32;
            assert_eq!(
                inner.draft_lane_context(seq).unwrap().logical_len() as usize,
                histories[l].len() - 1,
                "Wave 2 lane {seq} must resume eager commit append after recovery"
            );
            assert_eq!(inner.draft_lane_pending_taps_len(seq), Some(0));
        }
    }

    for l in 0..2 {
        let seq = (l + 1) as u32;
        let probe = anchors[l];
        let (want_emitted, want_probe) = run_greedy_ar_reference_with_probe(
            &gguf_path,
            KvFormat::Bf16,
            &prompts[l],
            first_anchors[l],
            emitted_all[l].len(),
            probe,
        );
        assert_eq!(
            emitted_all[l], want_emitted,
            "lane {seq} must match sequential AR bit-for-bit after eager-append fault recovery"
        );
        inner.activate_paged_seq(seq).unwrap();
        let got_probe = f32_vec(&inner.decoder.step(probe).unwrap());
        let max_diff = got_probe
            .iter()
            .zip(want_probe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "lane {seq} post-recovery AR probe parity max_diff={max_diff}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Codex R1 Finding 2 regression: async target commit writes submitted by
/// `commit_scheduled_multi_lane_verify_tree` stay tracked in
/// `decoder.pending_tree_commit_seqs` (with `has_submitted_tree_commit_pool_writes`)
/// until checked GPU stream completion, so a post-commit Metal stream fault is
/// caught at turn-close, next-wave entry, or peer release and quarantines ALL
/// committed lanes.
#[test]
fn multi_lane_tree_metal_async_commit_stream_fault_quarantines_all_owners() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ml-tree-metal-commit-fault-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-commit-fault.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    // Helper: run a 2-lane Wave 1 commit with `base = 3` (`ratio = 4`), so
    // `keep >= 1` guarantees real QSA index-block pool writes are submitted
    // asynchronously during `commit_scheduled_multi_lane_verify_tree`.
    let run_committed_wave1 = |extra_peer_seq3: bool| -> (Inner, usize, [Vec<u32>; 2], [u32; 2]) {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        let vocab = inner.decoder.config.vocab_size;
        let p1: Vec<u32> = (0..3).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
        let p2: Vec<u32> = (0..3).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
        inner.scheduled_turn_opened(1);
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        let a1 = argmax_u32(&prefill_seq(&mut inner, 1, &p1));
        let mut h1 = p1;
        h1.push(a1);

        inner.scheduled_turn_opened(2);
        assert!(inner.begin_scheduled_speculation(2, 0).unwrap());
        let a2 = argmax_u32(&prefill_seq(&mut inner, 2, &p2));
        let mut h2 = p2;
        h2.push(a2);

        if extra_peer_seq3 {
            let p3: Vec<u32> = (0..4).map(|i| ((i * 11 + 2) % vocab) as u32).collect();
            inner.scheduled_turn_opened(3);
            let _ = prefill_seq(&mut inner, 3, &p3);
        }

        let greedy = make_chat_params(0.0, full_depth, false);
        let mut r0 = rand::rngs::StdRng::seed_from_u64(0xF501);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0xF502);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: a1,
                first_position: (h1.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h1,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: a2,
                first_position: (h2.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h2,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Wave 1 must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        assert!(
            inner.decoder.has_pending_tree_commit(),
            "async multi-lane target commit MUST stay tracked until checked GPU completion"
        );
        assert!(
            inner.decoder.has_submitted_tree_commit_pool_writes,
            "base=3 QSA block completion MUST record submitted pool writes"
        );
        assert!(inner.decoder.pending_tree_commit_owns(1));
        assert!(inner.decoder.pending_tree_commit_owns(2));

        h1.extend_from_slice(&outs[0].tree.emitted_tokens);
        h2.extend_from_slice(&outs[1].tree.emitted_tokens);
        let next_a1 = *outs[0].tree.emitted_tokens.last().unwrap();
        let next_a2 = *outs[1].tree.emitted_tokens.last().unwrap();
        (inner, full_depth, [h1, h2], [next_a1, next_a2])
    };

    // Case A: Turn close (`finalize_paged_turn`) catches post-commit stream
    // fault, invalidates seq 1's warm cache, AND quarantines peer seq 2!
    {
        let (mut inner, _, _, _) = run_committed_wave1(false);
        inner.activate_paged_seq(1).unwrap();
        inner.scheduled_turn_closed(1);
        {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::finalize_paged_turn::sync",
                "injected_ml_commit_finalize_fault",
            );
            inner.finalize_paged_turn(true, 0);
        }
        assert!(!inner.decoder.has_pending_tree_commit());
        assert!(
            inner.decoder.history.is_empty(),
            "seq 1 must invalidate warm decoder history after post-commit fault"
        );
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_none(),
            "seq 1 must release its paged request after post-commit fault"
        );
        let q2 = inner
            .decoder
            .check_tree_commit_failed(2)
            .expect_err("peer seq 2 MUST be quarantined when shared multi-lane commit faults");
        assert!(q2.reason.contains("injected_ml_commit_finalize_fault"));

        // Finalizing peer seq 2 must also invalidate seq 2's warm cache.
        inner.activate_paged_seq(2).unwrap();
        inner.scheduled_turn_closed(2);
        inner.finalize_paged_turn(true, 0);
        assert!(inner.decoder.history.is_empty());
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(2)
                .is_none()
        );
    }

    // Case B: Next-wave entry (`try_verify_scheduled_multi_lane_tree`) catches
    // post-commit stream fault and quarantines BOTH committed lanes.
    {
        let (mut inner, full_depth, [h1, h2], [a1, a2]) = run_committed_wave1(false);
        let greedy = make_chat_params(0.0, full_depth, false);
        let mut r0 = rand::rngs::StdRng::seed_from_u64(0xF601);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0xF602);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: a1,
                first_position: (h1.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h1,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: a2,
                first_position: (h2.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h2,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::multi_lane_tree_entry::sync",
                "injected_ml_commit_next_wave_fault",
            );
            inner
                .try_verify_scheduled_multi_lane_tree(&mut reqs)
                .expect("Wave 2 entry isolates quarantined lanes per-lane")
                .expect("Wave 2 entry must return per-lane results when all lanes are quarantined")
        };
        assert_eq!(outs.len(), 2);
        assert!(
            outs[0]
                .as_ref()
                .err()
                .expect("lane 0 must fail")
                .reason
                .contains("injected_ml_commit_next_wave_fault")
        );
        assert!(
            outs[1]
                .as_ref()
                .err()
                .expect("lane 1 must fail")
                .reason
                .contains("injected_ml_commit_next_wave_fault")
        );
        assert!(!inner.decoder.has_pending_tree_commit());
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(1)
                .unwrap_err()
                .reason
                .contains("injected_ml_commit_next_wave_fault")
        );
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(2)
                .unwrap_err()
                .reason
                .contains("injected_ml_commit_next_wave_fault")
        );
    }

    // Case C: Releasing an unrelated peer (`release_scheduled_cache(3)`) catches
    // the shared commit fault BEFORE `drain_paged_writes_before_release`,
    // quarantines BOTH committed lanes 1 & 2, and still releases peer 3 cleanly!
    {
        let (mut inner, _, _, _) = run_committed_wave1(true);
        {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::release_cache::sync",
                "injected_ml_commit_release_fault",
            );
            inner.release_scheduled_cache(3).expect(
                "releasing unrelated peer 3 must succeed while quarantining faulted owners",
            );
        }
        assert!(!inner.decoder.has_pending_tree_commit());
        assert!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(3)
                .is_none(),
            "unrelated peer 3 must have its block table released cleanly"
        );
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(1)
                .unwrap_err()
                .reason
                .contains("injected_ml_commit_release_fault")
        );
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(2)
                .unwrap_err()
                .reason
                .contains("injected_ml_commit_release_fault")
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Codex R2 Finding 1 regression: an unrelated healthy peer prefill
/// (`run_scheduled_prefill_pass` OR cold `prepare_scheduled_prefix` triggering
/// `decoder.reset()`) confirms any pending multi-lane Metal tree commit first,
/// quarantining ALL faulted commit owners (`seq 1` & `seq 2`) while allowing
/// the innocent healthy peer (`seq 3`) to prefill cleanly with AR parity.
#[test]
fn multi_lane_tree_metal_peer_prefill_isolates_commit_fault_and_quarantines_owners() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledPrefillPass, ScheduledPrefixAdmission};

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ml-tree-metal-peer-prefill-fault-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-peer-prefill-fault.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let gpu = Stream::default(DeviceType::Gpu);
    let (mut ref_inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, false);
    let vocab = ref_inner.decoder.config.vocab_size;
    let p3: Vec<u32> = (0..6).map(|i| ((i * 11 + 2) % vocab) as u32).collect();
    ref_inner.scheduled_turn_opened(3);
    let ref_logits3 = prefill_seq(&mut ref_inner, 3, &p3);
    drop(ref_inner);

    let setup_wave1 = |pre_prepare_seq3: bool| {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        let p1: Vec<u32> = (0..3).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
        let p2: Vec<u32> = (0..3).map(|i| ((i * 7 + 3) % vocab) as u32).collect();

        let pre_prefix3 = if pre_prepare_seq3 {
            inner.scheduled_turn_opened(3);
            let Ok(ScheduledPrefixAdmission::Ready(prefix3)) =
                inner.prepare_scheduled_prefix(3, &p3, &[], false, 0, 32)
            else {
                panic!("seq 3 prefix admission must succeed");
            };
            Some(prefix3)
        } else {
            None
        };

        inner.scheduled_turn_opened(1);
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        let a1 = argmax_u32(&prefill_seq(&mut inner, 1, &p1));
        let mut h1 = p1;
        h1.push(a1);

        inner.scheduled_turn_opened(2);
        assert!(inner.begin_scheduled_speculation(2, 0).unwrap());
        let a2 = argmax_u32(&prefill_seq(&mut inner, 2, &p2));
        let mut h2 = p2;
        h2.push(a2);

        let greedy = make_chat_params(0.0, full_depth, false);
        let mut r0 = rand::rngs::StdRng::seed_from_u64(0xE101);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0xE102);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: a1,
                first_position: (h1.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h1,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: a2,
                first_position: (h2.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h2,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Wave 1 must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &outs[l].tree.accepted_nodes,
                is_contiguous_prefix: outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &outs[l].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        assert!(inner.decoder.has_pending_tree_commit());
        assert!(inner.decoder.pending_tree_commit_owns(1));
        assert!(inner.decoder.pending_tree_commit_owns(2));
        (inner, pre_prefix3)
    };

    // Case A: `run_scheduled_prefill_pass` for healthy peer `seq 3` catches the
    // pending `[1, 2]` commit fault, quarantines BOTH `1` & `2`, and succeeds!
    {
        let (mut inner, prefix3) = setup_wave1(true);
        let prefix3 = prefix3.unwrap();
        inner.activate_paged_seq(3).unwrap();
        assert!(
            inner.decoder.has_pending_tree_commit(),
            "switching active row to seq 3 must preserve unconfirmed [1, 2] commit tracking"
        );
        let pass = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::scheduled_prefill::sync",
                "injected_peer_prefill_commit_fault",
            );
            inner
                .run_scheduled_prefill_pass(3, &p3, &prefix3, 0, p3.len(), gpu, true, None)
                .expect("unrelated healthy peer seq 3 prefill must NOT fail on [1, 2] commit fault")
        };
        let got_logits3 = match pass {
            ScheduledPrefillPass::Done(Some(arr)) => f32_vec(&arr),
            ScheduledPrefillPass::Done(None) => {
                panic!("expected Done(Some(logits)), got Done(None)")
            }
            ScheduledPrefillPass::Paused => panic!("expected Done(Some(logits)), got Paused"),
        };
        assert_eq!(argmax_u32(&got_logits3), argmax_u32(&ref_logits3));
        assert!(!inner.decoder.has_pending_tree_commit());
        assert!(inner.decoder.check_tree_commit_failed(3).is_ok());
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(1)
                .unwrap_err()
                .reason
                .contains("injected_peer_prefill_commit_fault")
        );
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(2)
                .unwrap_err()
                .reason
                .contains("injected_peer_prefill_commit_fault")
        );
    }

    // Case B: Cold `prepare_scheduled_prefix` (`prime_prefix_state_inner` ->
    // `decoder.reset()`) for fresh peer `seq 3` catches the pending `[1, 2]`
    // commit fault BEFORE `decoder.reset()`, quarantines BOTH `1` & `2`, and
    // lets `seq 3` prepare + prefill cleanly!
    {
        let (mut inner, _) = setup_wave1(false);
        inner.scheduled_turn_opened(3);
        let prefix3 = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::prime_prefix_reset::sync",
                "injected_cold_prefix_reset_commit_fault",
            );
            let Ok(ScheduledPrefixAdmission::Ready(prefix3)) =
                inner.prepare_scheduled_prefix(3, &p3, &[], false, 0, 32)
            else {
                panic!("healthy cold peer seq 3 prefix admission must succeed");
            };
            prefix3
        };
        assert!(!inner.decoder.has_pending_tree_commit());
        assert!(inner.decoder.check_tree_commit_failed(3).is_ok());
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(1)
                .unwrap_err()
                .reason
                .contains("injected_cold_prefix_reset_commit_fault")
        );
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(2)
                .unwrap_err()
                .reason
                .contains("injected_cold_prefix_reset_commit_fault")
        );
        inner.activate_paged_seq(3).unwrap();
        let pass = inner
            .run_scheduled_prefill_pass(3, &p3, &prefix3, 0, p3.len(), gpu, true, None)
            .expect("healthy cold peer seq 3 prefill must succeed after quarantining [1, 2]");
        let got_logits3 = match pass {
            ScheduledPrefillPass::Done(Some(arr)) => f32_vec(&arr),
            ScheduledPrefillPass::Done(None) => {
                panic!("expected Done(Some(logits)), got Done(None)")
            }
            ScheduledPrefillPass::Paused => panic!("expected Done(Some(logits)), got Paused"),
        };
        assert_eq!(argmax_u32(&got_logits3), argmax_u32(&ref_logits3));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Codex R2 Finding 2 regression: when a next multi-lane Metal tree wave
/// mixes a faulted commit owner (`seq 1`) with an unaffected healthy peer
/// (`seq 3`, tested in BOTH speculative and AR-peer modes), `seq 1` and its
/// co-owner `seq 2` are quarantined and `outs[0]` returns `Err`, while healthy
/// `seq 3` succeeds in `outs[1]`, commits cleanly, and matches AR reference.
#[test]
fn multi_lane_tree_metal_next_wave_isolates_quarantined_owner_from_healthy_peer() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();

    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ml-tree-metal-wave-isolate-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-wave-isolate.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    for peer3_speculative in [true, false] {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        let vocab = inner.decoder.config.vocab_size;
        let p1: Vec<u32> = (0..3).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
        let p2: Vec<u32> = (0..3).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
        let p3: Vec<u32> = (0..6).map(|i| ((i * 11 + 2) % vocab) as u32).collect();

        inner.scheduled_turn_opened(1);
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        let a1 = argmax_u32(&prefill_seq(&mut inner, 1, &p1));
        let mut h1 = p1;
        h1.push(a1);

        inner.scheduled_turn_opened(2);
        assert!(inner.begin_scheduled_speculation(2, 0).unwrap());
        let a2 = argmax_u32(&prefill_seq(&mut inner, 2, &p2));
        let mut h2 = p2;
        h2.push(a2);

        inner.scheduled_turn_opened(3);
        if peer3_speculative {
            assert!(inner.begin_scheduled_speculation(3, 0).unwrap());
        }
        let a3 = argmax_u32(&prefill_seq(&mut inner, 3, &p3));
        let mut h3 = p3.clone();
        h3.push(a3);

        // Wave 1: commit [1, 2], leaving pending_tree_commit_seqs == [1, 2].
        let greedy = make_chat_params(0.0, full_depth, false);
        let mut r0 = rand::rngs::StdRng::seed_from_u64(0xD101);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0xD102);
        let mut w1_reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: a1,
                first_position: (h1.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h1,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: a2,
                first_position: (h2.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h2,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
        ];
        let w1_outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut w1_reqs)
            .unwrap()
            .expect("Wave 1 must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let w1_commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = (0..2)
            .map(|l| ScheduledMultiLaneTreeCommit {
                seq_id: (l + 1) as u32,
                keep_nodes: &w1_outs[l].tree.accepted_nodes,
                is_contiguous_prefix: w1_outs[l].tree.is_contiguous_prefix,
                emitted_tokens: &w1_outs[l].tree.emitted_tokens,
            })
            .collect();
        let w1_cres = inner
            .commit_scheduled_multi_lane_verify_tree(&w1_commits)
            .unwrap();
        assert!(w1_cres.iter().all(Result::is_ok));
        assert!(inner.decoder.pending_tree_commit_owns(1));
        assert!(inner.decoder.pending_tree_commit_owns(2));
        h1.extend_from_slice(&w1_outs[0].tree.emitted_tokens);
        let next_a1 = *w1_outs[0].tree.emitted_tokens.last().unwrap();

        // Wave 2: mixed [faulted owner seq 1, healthy peer seq 3] with injected
        // post-commit stream fault on entry.
        let mut r2_0 = rand::rngs::StdRng::seed_from_u64(0xD201);
        let mut r2_3 = rand::rngs::StdRng::seed_from_u64(0xD203);
        let mut w2_reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: next_a1,
                first_position: (h1.len() - 1) as u32,
                max_nodes: 8,
                max_depth: 7,
                speculative: true,
                token_history: &h1,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r2_0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 3,
                anchor: a3,
                first_position: (h3.len() - 1) as u32,
                max_nodes: if peer3_speculative { 8 } else { 1 },
                max_depth: if peer3_speculative { 7 } else { 0 },
                speculative: peer3_speculative,
                token_history: &h3,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: peer3_speculative.then_some(&mut r2_3 as &mut dyn rand::Rng),
            },
        ];
        let w2_outs = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::multi_lane_tree_entry::sync",
                "injected_next_wave_isolation_fault",
            );
            inner
                .try_verify_scheduled_multi_lane_tree(&mut w2_reqs)
                .expect("Wave 2 must NOT return wave-level Err when healthy peer seq 3 can proceed")
                .expect("Wave 2 must return per-lane results isolating seq 1 from seq 3")
        };
        assert_eq!(w2_outs.len(), 2);
        assert!(
            w2_outs[0]
                .as_ref()
                .err()
                .expect("faulted owner seq 1 must fail per-lane")
                .reason
                .contains("injected_next_wave_isolation_fault"),
            "faulted owner seq 1 must fail per-lane (peer3_spec={peer3_speculative})"
        );
        let out3 = w2_outs[1]
            .as_ref()
            .expect("healthy peer seq 3 MUST succeed without collateral failure");
        assert!(!out3.tree.emitted_tokens.is_empty());
        if !peer3_speculative {
            assert_eq!(out3.tree.tree_nodes, 1);
            assert_eq!(out3.tree.emitted_tokens.len(), 1);
        }
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(1)
                .unwrap_err()
                .reason
                .contains("injected_next_wave_isolation_fault")
        );
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(2)
                .unwrap_err()
                .reason
                .contains("injected_next_wave_isolation_fault")
        );
        assert!(inner.decoder.check_tree_commit_failed(3).is_ok());

        // Commit ONLY healthy peer seq 3 and verify exact AR reference parity.
        let commit3 = [ScheduledMultiLaneTreeCommit {
            seq_id: 3,
            keep_nodes: &out3.tree.accepted_nodes,
            is_contiguous_prefix: out3.tree.is_contiguous_prefix,
            emitted_tokens: &out3.tree.emitted_tokens,
        }];
        let cres3 = inner
            .commit_scheduled_multi_lane_verify_tree(&commit3)
            .unwrap();
        assert_eq!(cres3.len(), 1);
        assert!(cres3[0].is_ok());

        let probe_tok = *out3.tree.emitted_tokens.last().unwrap();
        let (want_emitted, want_probe) = run_greedy_ar_reference_with_probe(
            &gguf_path,
            KvFormat::Bf16,
            &p3,
            a3,
            out3.tree.emitted_tokens.len(),
            probe_tok,
        );
        assert_eq!(
            out3.tree.emitted_tokens, want_emitted,
            "healthy peer seq 3 emitted tokens must match AR (peer3_spec={peer3_speculative})"
        );
        inner.activate_paged_seq(3).unwrap();
        let got_probe = f32_vec(&inner.decoder.step(probe_tok).unwrap());
        let max_diff = got_probe
            .iter()
            .zip(want_probe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "healthy peer seq 3 post-commit AR probe parity max_diff={max_diff} (peer3_spec={peer3_speculative})"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Codex R3 Findings 1 & 2 regression:
/// (A) Even a contiguous PLE-only commit (`has_submitted_tree_commit_pool_writes == false`)
/// records `pending_tree_commit_fault_epoch`, so if `try_grow_pool` consumes the
/// one-shot Metal error and bumps `gpu_sync_fault_epoch`, later confirmation
/// still fails closed and quarantines ALL commit owners.
/// (B) When prior multi-lane commit owners (`seq 1` & `seq 2`) are paused and
/// an unrelated healthy solo turn (`seq 3`) runs `try_verify_scheduled_solo_tree`,
/// a fault in `[seq 1, seq 2]`'s pending commit quarantines ONLY `[seq 1, seq 2]`
/// while healthy solo `seq 3` succeeds cleanly and matches AR reference.
#[test]
fn multi_lane_tree_metal_ple_only_epoch_and_solo_peer_isolation() {
    use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-ml-tree-metal-r3-reg-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("metal-tree-r3-reg.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    // Case A: PLE-only unconfirmed commit (no pool-write flags) detects a new
    // adapter fault epoch raised before confirmation (e.g. by `try_grow_pool`).
    {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        let vocab = inner.decoder.config.vocab_size;
        let p1: Vec<u32> = (0..3).map(|i| ((i * 5 + 1) % vocab) as u32).collect();
        let p2: Vec<u32> = (0..3).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
        inner.scheduled_turn_opened(1);
        inner.scheduled_turn_opened(2);
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        assert!(inner.begin_scheduled_speculation(2, 0).unwrap());
        let a1 = argmax_u32(&prefill_seq(&mut inner, 1, &p1));
        let a2 = argmax_u32(&prefill_seq(&mut inner, 2, &p2));
        let mut h1 = p1.clone();
        h1.push(a1);
        let mut h2 = p2.clone();
        h2.push(a2);
        let greedy = make_chat_params(0.0, full_depth, false);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0xE101);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(0xE102);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: a1,
                first_position: p1.len() as u32,
                max_nodes: 6,
                max_depth: 5,
                speculative: true,
                token_history: &h1,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: a2,
                first_position: p2.len() as u32,
                max_nodes: 6,
                max_depth: 5,
                speculative: true,
                token_history: &h2,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r2),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Wave 1 must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = [1u32, 2]
            .iter()
            .enumerate()
            .map(|(i, &seq_id)| ScheduledMultiLaneTreeCommit {
                seq_id,
                keep_nodes: &outs[i].tree.accepted_nodes,
                is_contiguous_prefix: outs[i].tree.is_contiguous_prefix,
                emitted_tokens: &outs[i].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        assert_eq!(inner.decoder.pending_tree_commit_owners(), &[1, 2]);
        assert!(
            inner.decoder.pending_tree_commit_fault_epoch.is_some(),
            "every unconfirmed commit must snapshot pending_tree_commit_fault_epoch"
        );
        // Simulate a contiguous PLE-only commit (no pool-write flags set) whose
        // GPU error was already consumed by `try_grow_pool` (advancing epoch).
        inner.decoder.has_deferred_tree_commit_pool_writes = false;
        inner.decoder.has_submitted_tree_commit_pool_writes = false;
        inner
            .decoder
            .paged
            .as_mut()
            .unwrap()
            .mark_gpu_sync_faulted();
        // Turn-close on seq 1 MUST detect the advanced fault epoch and
        // quarantine BOTH owners even without pool-write flags set.
        inner.activate_paged_seq(1).unwrap();
        inner.scheduled_turn_closed(1);
        inner.finalize_paged_turn(true, 0);
        assert!(
            inner.decoder.check_tree_commit_failed(2).is_err(),
            "PLE-only commit co-owner seq 2 must be quarantined when fault epoch advanced"
        );
        assert!(!inner.decoder.has_pending_tree_commit());
    }

    // Case B: Paused prior multi-lane owners [1, 2] with a faulted async commit
    // MUST NOT fail an unrelated healthy solo turn (seq 3).
    {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Bf16, true);
        let vocab = inner.decoder.config.vocab_size;
        let p1: Vec<u32> = (0..3).map(|i| ((i * 5 + 2) % vocab) as u32).collect();
        let p2: Vec<u32> = (0..3).map(|i| ((i * 7 + 4) % vocab) as u32).collect();
        let p3: Vec<u32> = (0..3).map(|i| ((i * 3 + 5) % vocab) as u32).collect();
        for seq in [1u32, 2, 3] {
            inner.scheduled_turn_opened(seq);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
        }
        let a1 = argmax_u32(&prefill_seq(&mut inner, 1, &p1));
        let a2 = argmax_u32(&prefill_seq(&mut inner, 2, &p2));
        let a3 = argmax_u32(&prefill_seq(&mut inner, 3, &p3));
        let mut h1 = p1.clone();
        h1.push(a1);
        let mut h2 = p2.clone();
        h2.push(a2);
        let mut h3 = p3.clone();
        h3.push(a3);

        let greedy = make_chat_params(0.0, full_depth, false);
        let mut r1 = rand::rngs::StdRng::seed_from_u64(0xE201);
        let mut r2 = rand::rngs::StdRng::seed_from_u64(0xE202);
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: a1,
                first_position: p1.len() as u32,
                max_nodes: 6,
                max_depth: 5,
                speculative: true,
                token_history: &h1,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r1),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: a2,
                first_position: p2.len() as u32,
                max_nodes: 6,
                max_depth: 5,
                speculative: true,
                token_history: &h2,
                params: &greedy,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(&mut r2),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Wave 1 must admit")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let commits: Vec<ScheduledMultiLaneTreeCommit<'_>> = [1u32, 2]
            .iter()
            .enumerate()
            .map(|(i, &seq_id)| ScheduledMultiLaneTreeCommit {
                seq_id,
                keep_nodes: &outs[i].tree.accepted_nodes,
                is_contiguous_prefix: outs[i].tree.is_contiguous_prefix,
                emitted_tokens: &outs[i].tree.emitted_tokens,
            })
            .collect();
        let cres = inner
            .commit_scheduled_multi_lane_verify_tree(&commits)
            .unwrap();
        assert!(cres.iter().all(Result::is_ok));
        assert_eq!(inner.decoder.pending_tree_commit_owners(), &[1, 2]);

        // Now seq 1 & seq 2 are paused; scheduler picks unrelated healthy solo seq 3!
        let mut r3 = rand::rngs::StdRng::seed_from_u64(0xE203);
        let solo_out = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::solo_tree_entry::sync",
                "injected_solo_peer_commit_fault",
            );
            inner
                .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                    seq_id: 3,
                    anchor: a3,
                    first_position: p3.len() as u32,
                    max_nodes: 8,
                    max_depth: 7,
                    token_history: &h3,
                    params: &greedy,
                    suppressed_open_token: None,
                    stop_tokens: &[],
                    rng: &mut r3,
                })
                .expect("healthy solo seq 3 MUST NOT fail on paused peers' commit fault")
                .expect("healthy solo seq 3 must run solo Metal tree")
        };
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(1)
                .unwrap_err()
                .reason
                .contains("injected_solo_peer_commit_fault"),
            "paused owner seq 1 must be quarantined"
        );
        assert!(
            inner
                .decoder
                .check_tree_commit_failed(2)
                .unwrap_err()
                .reason
                .contains("injected_solo_peer_commit_fault"),
            "paused owner seq 2 must be quarantined"
        );
        assert!(inner.decoder.check_tree_commit_failed(3).is_ok());

        inner
            .commit_scheduled_solo_verify_tree(
                3,
                &solo_out.tree.accepted_nodes,
                solo_out.tree.is_contiguous_prefix,
                &solo_out.tree.emitted_tokens,
            )
            .unwrap();
        let probe_tok = *solo_out.tree.emitted_tokens.last().unwrap();
        let (want_emitted, want_probe) = run_greedy_ar_reference_with_probe(
            &gguf_path,
            KvFormat::Bf16,
            &p3,
            a3,
            solo_out.tree.emitted_tokens.len(),
            probe_tok,
        );
        assert_eq!(solo_out.tree.emitted_tokens, want_emitted);
        inner.activate_paged_seq(3).unwrap();
        let got_probe = f32_vec(&inner.decoder.step(probe_tok).unwrap());
        let max_diff = got_probe
            .iter()
            .zip(want_probe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "healthy solo seq 3 AR parity max_diff={max_diff}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// `pass_invariant_text_keys_enabled()` is load-invariant: toggling
/// `exclusive_turn` or activating a peer row with `media_digests` must not
/// flip prefix key computation, so scheduled and exclusive text turns share
/// the same pass-invariant prefix keys.
#[test]
fn pass_invariant_text_keys_stable_across_exclusive_and_media_rows() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir =
        std::env::temp_dir().join(format!("mlx-qwen4-pass-inv-keys-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("pass-inv-keys.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    assert!(
        !inner.metal_single_pass_prefix_enabled(),
        "tiny tree fixture exercises pass_invariant_text_keys via metal_int8_decode_prefix_capable"
    );
    assert!(inner.pass_invariant_text_keys_enabled());

    inner.exclusive_turn = true;
    assert!(
        inner.pass_invariant_text_keys_enabled(),
        "exclusive_turn must not flip pass_invariant_text_keys_enabled"
    );
    inner.exclusive_turn = false;

    inner.decoder.media_digests.push([1, 2, 3, 4]);
    assert!(
        inner.pass_invariant_text_keys_enabled(),
        "active-row media_digests must not flip pass_invariant_text_keys_enabled"
    );
    inner.decoder.media_digests.clear();

    // Publish a promoted depth-32 prefix under a scheduled turn, then verify
    // an exclusive turn restores it with matching pass-invariant keys while
    // staying gated off from creating decode tracks.
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..30).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);
    let tokens = vec![
        anchor,
        (anchor + 1) % vocab as u32,
        (anchor + 2) % vocab as u32,
    ];
    let first_position = inner.decoder.history.len() as u32;
    inner
        .verify_mtp(&[ScheduledVerifyRow {
            seq_id: 1,
            first_position,
            tokens: tokens.clone(),
            speculative: true,
        }])
        .unwrap();
    inner
        .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 3 }])
        .unwrap()
        .remove(0)
        .unwrap();
    inner.scheduled_turn_closed(1);
    inner.finalize_paged_turn(true, 0);

    let mut next_prompt = prompt.clone();
    next_prompt.extend_from_slice(&tokens);
    next_prompt.push((anchor + 5) % vocab as u32);
    inner.exclusive_turn = true;
    inner.activate_paged_seq(2).unwrap();
    let excl_prefix = inner
        .prime_prefix_state(&next_prompt, true, 32, &[], 0)
        .unwrap();
    assert_eq!(
        excl_prefix.effective_cached_prefix_len(),
        32,
        "exclusive turn must restore the pass-invariant depth-32 prefix cached by a scheduled turn"
    );
    assert!(
        !inner.prefix_states.decode_tracks.contains_key(&2),
        "exclusive turn must remain gated off from decode tracks"
    );
    inner.exclusive_turn = false;
    inner
        .decoder
        .weights
        .live
        .promotions
        .fetch_add(1, std::sync::atomic::Ordering::Release);
    assert!(
        !inner.pass_invariant_text_keys_enabled(),
        "promoted store must disable metal_int8_decode_prefix_capable"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Fault injection on Metal verify-tree decode checkpoints: a GPU sync fault
/// while confirming a boundary-crossing multi-lane or solo tree commit must
/// return `Err`, quarantine owning sequences, and publish neither a checkpoint
/// in `prefix_states.store` nor blocks in `BlockAllocator`.
#[test]
fn metal_int8_decode_prefix_tree_commit_fault_does_not_publish_checkpoint() {
    use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
    use mlx_core::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-ckpt-fault-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-ckpt-fault.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    // Case 1: Multi-lane Metal verify-tree boundary commit GPU sync fault.
    {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompts: [Vec<u32>; 2] = [
            (0..31).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
            (0..5).map(|i| ((i * 11 + 3) % vocab) as u32).collect(),
        ];
        let mut histories = prompts.to_vec();
        let mut anchors = Vec::new();
        for (idx, prompt) in prompts.iter().enumerate() {
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            inner.activate_paged_seq(seq).unwrap();
            let prefix = inner.prime_prefix_state(prompt, true, 32, &[], 0).unwrap();
            let logits = f32_vec(
                &inner
                    .paged_prefill(prompt, &prefix, Stream::default(DeviceType::Gpu))
                    .unwrap(),
            );
            let anchor = argmax_u32(&logits);
            anchors.push(anchor);
            histories[idx].push(anchor);
        }
        let params = make_chat_params(0.0, full_depth, false);
        let mut rngs = [
            rand::rngs::StdRng::seed_from_u64(0xFA17_0001),
            rand::rngs::StdRng::seed_from_u64(0xFA17_0002),
        ];
        let [r0, r1] = &mut rngs;
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: full_depth,
                speculative: true,
                token_history: &histories[0],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: full_depth,
                speculative: true,
                token_history: &histories[1],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Int8 DFlash2 fixture must admit a two-lane Metal tree")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let tree_tokens = inner
            .pending_multi_lane_tree_tokens_for_test(1)
            .expect("multi-lane lane 1 tree is open");
        assert!(tree_tokens.len() >= 2);
        let keep_lane1 = [0usize, 1usize];
        let emitted_lane1 = [tree_tokens[0], tree_tokens[1]];
        let expected_32 = [prompts[0].as_slice(), &tree_tokens[..1]].concat();
        let expected_chain =
            compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();
        let commits = [
            ScheduledMultiLaneTreeCommit {
                seq_id: 1,
                keep_nodes: &keep_lane1,
                is_contiguous_prefix: true,
                emitted_tokens: &emitted_lane1,
            },
            ScheduledMultiLaneTreeCommit {
                seq_id: 2,
                keep_nodes: &outs[1].tree.accepted_nodes,
                is_contiguous_prefix: outs[1].tree.is_contiguous_prefix,
                emitted_tokens: &outs[1].tree.emitted_tokens,
            },
        ];
        let err = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::prefix::multi_lane_tree_checkpoint::sync",
                "injected_multi_lane_ckpt_sync_fault",
            );
            inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .expect_err("multi-lane checkpoint GPU sync fault must fail commit")
        };
        assert!(
            err.reason.contains("injected_multi_lane_ckpt_sync_fault"),
            "unexpected error: {err}"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "faulted multi-lane commit must not publish depth-32 checkpoint"
        );
        assert_eq!(
            inner.prefix_states.counters.refused_register, 0,
            "GPU sync fault must not be swallowed into refused_register"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "faulted multi-lane commit must not register blocks in BlockAllocator"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_err(),
            "lane 1 must be quarantined"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(2).is_err(),
            "lane 2 must be quarantined"
        );
        assert!(!inner.decoder.has_pending_tree_commit());
    }

    // Case 2: Solo Metal verify-tree boundary commit GPU sync fault.
    {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        inner.scheduled_turn_opened(1);
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..31).map(|i| ((i * 7 + 2) % vocab) as u32).collect();
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let anchor = argmax_u32(&logits);
        let mut history = prompt.clone();
        history.push(anchor);
        let params = make_chat_params(0.0, full_depth, false);
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xFA17_0003);
        let _ = inner
            .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                seq_id: 1,
                anchor,
                first_position: prompt.len() as u32,
                max_nodes: 8,
                max_depth: full_depth,
                token_history: &history,
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: &mut rng,
            })
            .unwrap()
            .expect("Int8 DFlash2 fixture must admit a solo Metal tree");
        let tree_tokens = inner
            .open_solo_tree_tokens_for_test(1)
            .expect("verified Metal solo tree is open");
        assert!(tree_tokens.len() >= 2);
        let keep_nodes = [0usize, 1usize];
        let emitted = [tree_tokens[0], tree_tokens[1]];
        let expected_32 = [prompt.as_slice(), &tree_tokens[..1]].concat();
        let expected_chain =
            compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();
        let err = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::prefix::solo_tree_checkpoint::sync",
                "injected_solo_ckpt_sync_fault",
            );
            inner
                .commit_scheduled_solo_verify_tree(1, &keep_nodes, true, &emitted)
                .expect_err("solo checkpoint GPU sync fault must fail commit")
        };
        assert!(
            err.reason.contains("injected_solo_ckpt_sync_fault"),
            "unexpected error: {err}"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "faulted solo commit must not publish depth-32 checkpoint"
        );
        assert_eq!(
            inner.prefix_states.counters.refused_register, 0,
            "GPU sync fault must not be swallowed into refused_register"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "faulted solo commit must not register blocks in BlockAllocator"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_err(),
            "solo seq 1 must be quarantined"
        );
        assert!(!inner.decoder.has_pending_tree_commit());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Fault injection on Metal checkpoint `Cell` GPU confirmation: when an exact
/// 32-token boundary verify-tree commit succeeds on the tree commit itself, a
/// GPU sync fault while confirming the freshly captured `Cell` at
/// `"qwen4::prefix::decode_checkpoint::sync"` must fail the faulted lane,
/// quarantine it, publish no depth-32 entry in `prefix_states.store`, register
/// zero blocks in `BlockAllocator`, and in multi-lane waves keep healthy peers
/// isolated so they commit `Ok(())` and continue decoding cleanly.
#[test]
fn metal_int8_decode_prefix_exact_boundary_cell_sync_fault_does_not_publish() {
    use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
    use mlx_core::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-cell-sync-fault-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-cell-sync-fault.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    // Case 1: Solo Metal verify-tree exact 32-token boundary commit.
    {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        inner.scheduled_turn_opened(1);
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..30).map(|i| ((i * 7 + 2) % vocab) as u32).collect();
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let anchor = argmax_u32(&logits);
        let mut history = prompt.clone();
        history.push(anchor);
        let params = make_chat_params(0.0, full_depth, false);
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xFA17_0101);
        let _ = inner
            .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                seq_id: 1,
                anchor,
                first_position: prompt.len() as u32,
                max_nodes: 8,
                max_depth: full_depth,
                token_history: &history,
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: &mut rng,
            })
            .unwrap()
            .expect("Int8 DFlash2 fixture must admit a solo Metal tree");
        let tree_tokens = inner
            .open_solo_tree_tokens_for_test(1)
            .expect("verified Metal solo tree is open");
        assert!(tree_tokens.len() >= 2);
        let keep_nodes = [0usize, 1usize];
        let emitted = [tree_tokens[0], tree_tokens[1]];
        let expected_32 = [prompt.as_slice(), &tree_tokens[..2]].concat();
        let expected_chain =
            compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();
        let err = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::prefix::decode_checkpoint::sync",
                "injected_solo_exact_cell_sync_fault",
            );
            inner
                .commit_scheduled_solo_verify_tree(1, &keep_nodes, true, &emitted)
                .expect_err("solo exact-boundary cell GPU sync fault must fail commit")
        };
        assert!(
            err.reason.contains("injected_solo_exact_cell_sync_fault"),
            "unexpected error: {err}"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_err(),
            "solo seq 1 must be quarantined after checkpoint cell GPU sync fault"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "faulted solo exact-boundary commit must not publish depth-32 checkpoint"
        );
        assert_eq!(
            inner.prefix_states.counters.refused_register, 0,
            "checkpoint cell sync fault must not be swallowed into refused_register"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "faulted solo exact-boundary commit must register zero blocks in BlockAllocator"
        );
    }

    // Case 2: Multi-lane Metal verify-tree exact 32-token boundary commit.
    {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompts: [Vec<u32>; 2] = [
            (0..30).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
            (0..5).map(|i| ((i * 11 + 3) % vocab) as u32).collect(),
        ];
        let mut histories = prompts.to_vec();
        let mut anchors = Vec::new();
        for (idx, prompt) in prompts.iter().enumerate() {
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            inner.activate_paged_seq(seq).unwrap();
            let prefix = inner.prime_prefix_state(prompt, true, 32, &[], 0).unwrap();
            let logits = f32_vec(
                &inner
                    .paged_prefill(prompt, &prefix, Stream::default(DeviceType::Gpu))
                    .unwrap(),
            );
            let anchor = argmax_u32(&logits);
            anchors.push(anchor);
            histories[idx].push(anchor);
        }
        let params = make_chat_params(0.0, full_depth, false);
        let mut rngs = [
            rand::rngs::StdRng::seed_from_u64(0xFA17_0201),
            rand::rngs::StdRng::seed_from_u64(0xFA17_0202),
        ];
        let [r0, r1] = &mut rngs;
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: full_depth,
                speculative: true,
                token_history: &histories[0],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: full_depth,
                speculative: true,
                token_history: &histories[1],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Int8 DFlash2 fixture must admit a two-lane Metal tree")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let tree_tokens = inner
            .pending_multi_lane_tree_tokens_for_test(1)
            .expect("multi-lane lane 1 tree is open");
        assert!(tree_tokens.len() >= 2);
        let keep_lane1 = [0usize, 1usize];
        let emitted_lane1 = [tree_tokens[0], tree_tokens[1]];
        let expected_32 = [prompts[0].as_slice(), &tree_tokens[..2]].concat();
        let expected_chain =
            compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();
        let commits = [
            ScheduledMultiLaneTreeCommit {
                seq_id: 1,
                keep_nodes: &keep_lane1,
                is_contiguous_prefix: true,
                emitted_tokens: &emitted_lane1,
            },
            ScheduledMultiLaneTreeCommit {
                seq_id: 2,
                keep_nodes: &outs[1].tree.accepted_nodes,
                is_contiguous_prefix: outs[1].tree.is_contiguous_prefix,
                emitted_tokens: &outs[1].tree.emitted_tokens,
            },
        ];
        let results = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::prefix::decode_checkpoint::sync",
                "injected_multi_lane_exact_cell_sync_fault",
            );
            inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .expect(
                    "multi-lane exact-boundary cell GPU sync fault must isolate to the faulted lane",
                )
        };
        assert_eq!(results.len(), 2);
        let err = results[0]
            .as_ref()
            .expect_err("faulted lane 1 must return Err on exact-boundary checkpoint sync fault");
        assert!(
            err.reason
                .contains("injected_multi_lane_exact_cell_sync_fault"),
            "unexpected error: {err}"
        );
        assert!(
            results[1].is_ok(),
            "healthy peer lane 2 must commit Ok(()) despite lane 1 checkpoint fault: {:?}",
            results[1]
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_err(),
            "lane 1 must be quarantined after checkpoint cell GPU sync fault"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(2).is_ok(),
            "healthy peer lane 2 must not be quarantined after lane 1 checkpoint fault"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "faulted multi-lane exact-boundary commit must not publish depth-32 checkpoint"
        );
        assert_eq!(
            inner.prefix_states.counters.refused_register, 0,
            "checkpoint cell sync fault must not be swallowed into refused_register"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "faulted multi-lane exact-boundary commit must register zero blocks in BlockAllocator"
        );

        // Healthy peer lane 2 continues decoding cleanly and matches an
        // independent sequential AR reference on its next probe step.
        let probe2 = *outs[1]
            .tree
            .emitted_tokens
            .last()
            .expect("lane 2 emitted at least one token");
        let (want2, want_probe2) = run_greedy_ar_reference_with_probe(
            &gguf_path,
            KvFormat::Int8,
            &prompts[1],
            anchors[1],
            outs[1].tree.emitted_tokens.len(),
            probe2,
        );
        assert_eq!(
            outs[1].tree.emitted_tokens, want2,
            "healthy peer lane 2 emitted tokens must match sequential AR"
        );
        inner.activate_paged_seq(2).unwrap();
        let got_probe2 = f32_vec(&inner.decoder.step(probe2).unwrap());
        let diff2 = got_probe2
            .iter()
            .zip(want_probe2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff2 < 5e-2,
            "healthy peer lane 2 post-commit AR probe parity diff={diff2}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Fused greedy AR decode (`decode_step_rows_greedy` solo and
/// `decode_lanes_greedy` 2-lane) captures rolling depth-32 checkpoints on an
/// eligible Metal INT8 + DFlash2 load so off-grid turns (depth 33) promote and
/// restore the depth-32 checkpoint on a fresh sequence with bounded INT8 parity.
#[test]
fn metal_int8_decode_prefix_greedy_ar_solo_and_lanes_capture_and_restore() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-decode-prefix-greedy-ar-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("decode-prefix-greedy-ar.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    // Part A: Solo `decode_step_rows_greedy` crossing depth 32, ending at 33.
    {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..31).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let tok0 = argmax_u32(&logits);

        let tok1 = inner
            .run_scheduled_decode_greedy(&[(1, tok0)])
            .unwrap()
            .astype(DType::Uint32)
            .unwrap()
            .to_uint32()
            .unwrap()[0];
        assert_eq!(inner.decoder.history.len(), 32);
        let expected_32 = [prompt.as_slice(), &[tok0]].concat();
        let cp = inner
            .prefix_states
            .store
            .entries()
            .find(|e| e.depth() == 32 && e.checkpoint())
            .expect("solo greedy AR must capture rolling depth-32 checkpoint");
        assert_eq!(cp.tokens(), expected_32.as_slice());
        let cp_id = cp.id();

        let _ = inner.run_scheduled_decode_greedy(&[(1, tok1)]).unwrap();
        assert_eq!(inner.decoder.history.len(), 33);
        inner.scheduled_turn_closed(1);
        inner.finalize_paged_turn(true, 0);
        assert!(
            !inner
                .prefix_states
                .store
                .get(cp_id)
                .expect("promoted solo greedy checkpoint")
                .checkpoint(),
            "turn-close must promote solo greedy rolling checkpoint"
        );

        let mut next_prompt = prompt;
        next_prompt.push(tok0);
        next_prompt.push(tok1);
        next_prompt.push((tok1 + 1) % vocab as u32);
        inner.scheduled_turn_opened(2);
        inner.activate_paged_seq(2).unwrap();
        let next_prefix = inner
            .prime_prefix_state(&next_prompt, true, 32, &[], 0)
            .unwrap();
        assert_eq!(
            next_prefix.effective_cached_prefix_len(),
            32,
            "fresh seq must restore promoted solo greedy depth-32 checkpoint"
        );
        let restored = f32_vec(
            &inner
                .paged_prefill(
                    &next_prompt[32..],
                    &next_prefix,
                    Stream::default(DeviceType::Gpu),
                )
                .unwrap(),
        );
        let mut cold = make_metal_tree_inner(&gguf_path, KvFormat::Int8, false).0;
        cold.scheduled_turn_opened(2);
        let cold_logits = prefill_seq(&mut cold, 2, &next_prompt);
        let max_diff = restored
            .iter()
            .zip(cold_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "solo greedy restored prefix vs cold prefill max_diff={max_diff}"
        );
        assert_eq!(
            argmax_u32(&restored),
            argmax_u32(&cold_logits),
            "solo greedy restored prefix T=0 argmax must agree with cold prefill"
        );
    }

    // Part B: 2-lane `decode_lanes_greedy` crossing depth 32, ending at 33.
    {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompts: [Vec<u32>; 2] = [
            (0..31).map(|i| ((i * 7 + 1) % vocab) as u32).collect(),
            (0..31).map(|i| ((i * 11 + 5) % vocab) as u32).collect(),
        ];
        let mut anchors = Vec::with_capacity(2);
        for (idx, prompt) in prompts.iter().enumerate() {
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            inner.activate_paged_seq(seq).unwrap();
            let prefix = inner.prime_prefix_state(prompt, true, 32, &[], 0).unwrap();
            let logits = f32_vec(
                &inner
                    .paged_prefill(prompt, &prefix, Stream::default(DeviceType::Gpu))
                    .unwrap(),
            );
            anchors.push(argmax_u32(&logits));
        }

        let next_toks = inner
            .run_scheduled_decode_greedy(&[(1, anchors[0]), (2, anchors[1])])
            .unwrap()
            .astype(DType::Uint32)
            .unwrap()
            .to_uint32()
            .unwrap()
            .to_vec();
        assert_eq!(next_toks.len(), 2);

        let mut cp_ids = Vec::with_capacity(2);
        for l in 0..2 {
            let expected_32 = [prompts[l].as_slice(), &[anchors[l]]].concat();
            let cp = inner
                .prefix_states
                .store
                .entries()
                .find(|e| e.depth() == 32 && e.checkpoint() && e.tokens() == expected_32.as_slice())
                .unwrap_or_else(|| {
                    panic!(
                        "2-lane greedy AR lane {} must capture rolling depth-32 checkpoint",
                        l + 1
                    )
                });
            cp_ids.push(cp.id());
        }

        let _ = inner
            .run_scheduled_decode_greedy(&[(1, next_toks[0]), (2, next_toks[1])])
            .unwrap();
        assert_eq!(
            inner
                .decoder
                .weights
                .live
                .lane_steps
                .load(std::sync::atomic::Ordering::Relaxed),
            2,
            "2-lane greedy AR must dispatch through decode_lanes_greedy"
        );
        for seq in [1u32, 2] {
            inner.activate_paged_seq(seq).unwrap();
            assert_eq!(inner.decoder.history.len(), 33);
            inner.scheduled_turn_closed(seq);
            inner.finalize_paged_turn(true, 0);
        }
        for (l, &cp_id) in cp_ids.iter().enumerate() {
            assert!(
                !inner
                    .prefix_states
                    .store
                    .get(cp_id)
                    .unwrap_or_else(|| panic!("promoted 2-lane greedy checkpoint lane {}", l + 1))
                    .checkpoint(),
                "turn-close must promote 2-lane greedy rolling checkpoint for lane {}",
                l + 1
            );
        }

        for l in 0..2 {
            let fresh_seq = (3 + l) as u32;
            let mut next_prompt = prompts[l].clone();
            next_prompt.push(anchors[l]);
            next_prompt.push(next_toks[l]);
            next_prompt.push((next_toks[l] + 1) % vocab as u32);
            inner.scheduled_turn_opened(fresh_seq);
            inner.activate_paged_seq(fresh_seq).unwrap();
            let next_prefix = inner
                .prime_prefix_state(&next_prompt, true, 32, &[], 0)
                .unwrap();
            assert_eq!(
                next_prefix.effective_cached_prefix_len(),
                32,
                "fresh seq {fresh_seq} must restore promoted 2-lane greedy depth-32 checkpoint"
            );
            let restored = f32_vec(
                &inner
                    .paged_prefill(
                        &next_prompt[32..],
                        &next_prefix,
                        Stream::default(DeviceType::Gpu),
                    )
                    .unwrap(),
            );
            inner.scheduled_turn_closed(fresh_seq);
            inner.finalize_paged_turn(false, 0);

            let mut cold = make_metal_tree_inner(&gguf_path, KvFormat::Int8, false).0;
            cold.scheduled_turn_opened(fresh_seq);
            let cold_logits = prefill_seq(&mut cold, fresh_seq, &next_prompt);
            let max_diff = restored
                .iter()
                .zip(cold_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-2,
                "2-lane greedy lane {} restored prefix vs cold prefill max_diff={max_diff}",
                l + 1
            );
            assert_eq!(
                argmax_u32(&restored),
                argmax_u32(&cold_logits),
                "2-lane greedy lane {} restored prefix T=0 argmax must agree with cold prefill",
                l + 1
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Fault injection on partial-boundary Metal tree checkpoint confirmation:
/// `cell_from_metal_tree_prefix` stays lazy (never invoking
/// `"qwen4::prefix::mtp_checkpoint"`), so no GPU work is submitted until
/// `store_bf16_decode_checkpoint_checked` -> `confirm_metal_decode_checkpoint_cell`
/// runs per lane AFTER `eval_pending_tree_commit` succeeds:
/// - Solo partial-boundary commit fails cleanly on both submission
///   (`"qwen4::prefix::decode_checkpoint"`) and completion sync
///   (`"qwen4::prefix::decode_checkpoint::sync"`), quarantines `seq 1`,
///   publishes no depth-32 checkpoint or blocks, and invalidates live state on
///   turn close.
/// - Multi-lane partial-boundary commit lets `eval_pending_tree_commit` succeed
///   for the wave, fails ONLY the faulted lane (`results[0].is_err()`) on both
///   submission and completion sync faults, quarantines ONLY lane 1, publishes
///   nothing, and lets healthy peer lane 2 commit `Ok(())` and continue
///   decoding cleanly with AR parity.
#[test]
fn metal_int8_decode_prefix_partial_boundary_cell_fault_aborts_and_isolates() {
    use mlx_core::engine::hybrid_scheduler::ScheduledSoloTreeVerifyRequest;
    use mlx_core::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-partial-boundary-fault-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("partial-boundary-fault.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let fault_cases = [
        (
            "qwen4::prefix::decode_checkpoint",
            "injected_partial_boundary_ckpt_submit_fault",
        ),
        (
            "qwen4::prefix::decode_checkpoint::sync",
            "injected_partial_boundary_ckpt_sync_fault",
        ),
    ];

    // Case 1: Solo partial-boundary commit (31 -> 33 crossing boundary 32).
    for (fault_ctx, fault_msg) in fault_cases {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        inner.scheduled_turn_opened(1);
        assert!(inner.begin_scheduled_speculation(1, 0).unwrap());
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..31).map(|i| ((i * 7 + 2) % vocab) as u32).collect();
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let anchor = argmax_u32(&logits);
        let mut history = prompt.clone();
        history.push(anchor);
        let params = make_chat_params(0.0, full_depth, false);
        let mut rng = rand::rngs::StdRng::seed_from_u64(0xFA17_0301);
        let _ = inner
            .try_verify_scheduled_solo_tree(ScheduledSoloTreeVerifyRequest {
                seq_id: 1,
                anchor,
                first_position: prompt.len() as u32,
                max_nodes: 8,
                max_depth: full_depth,
                token_history: &history,
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: &mut rng,
            })
            .unwrap()
            .expect("Int8 DFlash2 fixture must admit a solo Metal tree");
        let tree_tokens = inner
            .open_solo_tree_tokens_for_test(1)
            .expect("verified Metal solo tree is open");
        assert!(tree_tokens.len() >= 2);
        let keep_nodes = [0usize, 1usize];
        let emitted = [tree_tokens[0], tree_tokens[1]];
        let expected_32 = [prompt.as_slice(), &tree_tokens[..1]].concat();
        let expected_chain =
            compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();
        let err = {
            let _fail_cell = mlx_core::array::fail_native_call_at(fault_ctx, fault_msg);
            inner
                .commit_scheduled_solo_verify_tree(1, &keep_nodes, true, &emitted)
                .expect_err("solo partial-boundary cell confirm fault must fail commit")
        };
        assert!(
            err.reason.contains(fault_msg),
            "unexpected error for {fault_ctx}: {err}"
        );
        assert!(
            inner.open_solo_tree_tokens_for_test(1).is_none(),
            "faulted solo commit must consume the open tree ({fault_ctx})"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_err(),
            "faulted solo partial-boundary commit must quarantine seq 1 ({fault_ctx})"
        );
        assert!(
            !inner.decoder.has_pending_tree_commit(),
            "solo target tree commit must have already flushed cleanly before checkpoint fault ({fault_ctx})"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "faulted solo partial-boundary commit must not publish depth-32 checkpoint ({fault_ctx})"
        );
        assert_eq!(
            inner.prefix_states.counters.refused_register, 0,
            "checkpoint confirm fault must not be swallowed into refused_register ({fault_ctx})"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "faulted solo partial-boundary commit must register zero blocks ({fault_ctx})"
        );
        inner.scheduled_turn_closed(1);
        inner.finalize_paged_turn(true, 0);
        let adapter = inner.decoder.paged.as_ref().unwrap();
        assert!(
            adapter.block_table_for(1).is_none() && !adapter.is_live_for_continue_for(1),
            "turn close on quarantined solo seq 1 must invalidate and release live state ({fault_ctx})"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_ok(),
            "turn close must clear quarantine marker on seq 1 ({fault_ctx})"
        );
    }

    // Case 2: Multi-lane partial-boundary commit (lane 1: 31 -> 33, lane 2: healthy peer).
    for (fault_ctx, fault_msg) in fault_cases {
        let (mut inner, full_depth) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompts: [Vec<u32>; 2] = [
            (0..31).map(|i| ((i * 5 + 1) % vocab) as u32).collect(),
            (0..5).map(|i| ((i * 11 + 3) % vocab) as u32).collect(),
        ];
        let mut histories = prompts.to_vec();
        let mut anchors = Vec::new();
        for (idx, prompt) in prompts.iter().enumerate() {
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            assert!(inner.begin_scheduled_speculation(seq, 0).unwrap());
            inner.activate_paged_seq(seq).unwrap();
            let prefix = inner.prime_prefix_state(prompt, true, 32, &[], 0).unwrap();
            let logits = f32_vec(
                &inner
                    .paged_prefill(prompt, &prefix, Stream::default(DeviceType::Gpu))
                    .unwrap(),
            );
            let anchor = argmax_u32(&logits);
            anchors.push(anchor);
            histories[idx].push(anchor);
        }
        let params = make_chat_params(0.0, full_depth, false);
        let mut rngs = [
            rand::rngs::StdRng::seed_from_u64(0xFA17_0302),
            rand::rngs::StdRng::seed_from_u64(0xFA17_0303),
        ];
        let [r0, r1] = &mut rngs;
        let mut reqs = vec![
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 1,
                anchor: anchors[0],
                first_position: (histories[0].len() - 1) as u32,
                max_nodes: 8,
                max_depth: full_depth,
                speculative: true,
                token_history: &histories[0],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r0),
            },
            ScheduledMultiLaneTreeLaneRequest {
                seq_id: 2,
                anchor: anchors[1],
                first_position: (histories[1].len() - 1) as u32,
                max_nodes: 8,
                max_depth: full_depth,
                speculative: true,
                token_history: &histories[1],
                params: &params,
                suppressed_open_token: None,
                stop_tokens: &[],
                rng: Some(r1),
            },
        ];
        let outs: Vec<_> = inner
            .try_verify_scheduled_multi_lane_tree(&mut reqs)
            .unwrap()
            .expect("Int8 DFlash2 fixture must admit a two-lane Metal tree")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let tree_tokens = inner
            .pending_multi_lane_tree_tokens_for_test(1)
            .expect("multi-lane lane 1 tree is open");
        assert!(tree_tokens.len() >= 2);
        let keep_lane1 = [0usize, 1usize];
        let emitted_lane1 = [tree_tokens[0], tree_tokens[1]];
        let expected_32 = [prompts[0].as_slice(), &tree_tokens[..1]].concat();
        let expected_chain =
            compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();
        let commits = [
            ScheduledMultiLaneTreeCommit {
                seq_id: 1,
                keep_nodes: &keep_lane1,
                is_contiguous_prefix: true,
                emitted_tokens: &emitted_lane1,
            },
            ScheduledMultiLaneTreeCommit {
                seq_id: 2,
                keep_nodes: &outs[1].tree.accepted_nodes,
                is_contiguous_prefix: outs[1].tree.is_contiguous_prefix,
                emitted_tokens: &outs[1].tree.emitted_tokens,
            },
        ];
        let results = {
            let _fail_cell = mlx_core::array::fail_native_call_at(fault_ctx, fault_msg);
            inner
                .commit_scheduled_multi_lane_verify_tree(&commits)
                .expect(
                    "multi-lane partial-boundary cell confirm fault must not poison eval_pending_tree_commit",
                )
        };
        assert!(
            !inner.decoder.has_pending_tree_commit(),
            "eval_pending_tree_commit must succeed and drain the wave before per-lane checkpoint confirm ({fault_ctx})"
        );
        assert_eq!(results.len(), 2);
        let err = results[0]
            .as_ref()
            .expect_err("faulted lane 1 must return Err on partial-boundary checkpoint fault");
        assert!(
            err.reason.contains(fault_msg),
            "unexpected error for {fault_ctx}: {err}"
        );
        assert!(
            results[1].is_ok(),
            "healthy peer lane 2 must commit Ok(()) despite lane 1 partial-boundary fault ({fault_ctx}): {:?}",
            results[1]
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_err(),
            "faulted lane 1 must be quarantined ({fault_ctx})"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(2).is_ok(),
            "healthy peer lane 2 must not be quarantined ({fault_ctx})"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "faulted multi-lane partial-boundary commit must not publish depth-32 checkpoint ({fault_ctx})"
        );
        assert_eq!(
            inner.prefix_states.counters.refused_register, 0,
            "checkpoint confirm fault must not be swallowed into refused_register ({fault_ctx})"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "faulted multi-lane partial-boundary commit must register zero blocks ({fault_ctx})"
        );

        // Healthy peer lane 2 continues decoding cleanly with AR parity.
        let probe2 = *outs[1]
            .tree
            .emitted_tokens
            .last()
            .expect("lane 2 emitted at least one token");
        let (want2, want_probe2) = run_greedy_ar_reference_with_probe(
            &gguf_path,
            KvFormat::Int8,
            &prompts[1],
            anchors[1],
            outs[1].tree.emitted_tokens.len(),
            probe2,
        );
        assert_eq!(
            outs[1].tree.emitted_tokens, want2,
            "healthy peer lane 2 emitted tokens must match sequential AR ({fault_ctx})"
        );
        inner.activate_paged_seq(2).unwrap();
        let got_probe2 = f32_vec(&inner.decoder.step(probe2).unwrap());
        let diff2 = got_probe2
            .iter()
            .zip(want_probe2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff2 < 5e-2,
            "healthy peer lane 2 post-commit AR probe parity diff={diff2} ({fault_ctx})"
        );

        // Closing quarantined lane 1 invalidates and releases only lane 1.
        inner.activate_paged_seq(1).unwrap();
        inner.scheduled_turn_closed(1);
        inner.finalize_paged_turn(true, 0);
        let adapter = inner.decoder.paged.as_ref().unwrap();
        assert!(
            adapter.block_table_for(1).is_none() && !adapter.is_live_for_continue_for(1),
            "turn close on quarantined lane 1 must invalidate and release only lane 1 ({fault_ctx})"
        );
        assert!(
            adapter.block_table_for(2).is_some(),
            "closing quarantined lane 1 must preserve healthy peer lane 2 ({fault_ctx})"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Fault injection on turn-close exact-boundary checkpoint capture: when
/// `finalize_paged_turn(true, 0)` hits a GPU sync fault at
/// `"qwen4::prefix::decode_checkpoint::sync"`, it must invalidate and release
/// live paged state (not park a quarantined owner warm), publish no depth-32
/// checkpoint or KV blocks, and clear the quarantine marker so reusing `seq`
/// on a later turn succeeds cleanly.
#[test]
fn metal_int8_decode_prefix_turn_close_checkpoint_fault_invalidates_live_state() {
    use mlx_core::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-turn-close-ckpt-fault-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("turn-close-ckpt-fault.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
    let vocab = inner.decoder.config.vocab_size;
    let prompt: Vec<u32> = (0..31).map(|i| ((i * 5 + 7) % vocab) as u32).collect();
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
    let logits = f32_vec(
        &inner
            .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
            .unwrap(),
    );
    let anchor = argmax_u32(&logits);

    // Step directly to exact depth 32 without capturing a rolling checkpoint,
    // matching a production turn (512-token rolling stride) closing on a
    // 32-token boundary.
    let _ = f32_vec(&inner.decoder.step(anchor).unwrap());
    assert_eq!(inner.decoder.history.len(), 32);
    assert!(
        inner
            .prefix_states
            .decode_tracks
            .get(&1)
            .is_some_and(|t| t.checkpoint.is_none()),
        "seq 1 must reach turn close with no prior rolling checkpoint"
    );
    assert!(
        inner
            .decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_some()
    );

    let expected_32 = [prompt.as_slice(), &[anchor]].concat();
    let expected_chain =
        compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();
    {
        let _fail_sync = mlx_core::array::fail_native_call_at(
            "qwen4::prefix::decode_checkpoint::sync",
            "injected_turn_close_ckpt_sync_fault",
        );
        inner.scheduled_turn_closed(1);
        inner.finalize_paged_turn(true, 0);
    }

    assert!(
        inner.prefix_states.store.entries().all(|e| e.depth() != 32),
        "turn-close checkpoint sync fault must not publish depth-32 checkpoint"
    );
    let adapter = inner.decoder.paged.as_ref().unwrap();
    assert_eq!(
        adapter.prefix_cached_len(&expected_chain),
        0,
        "turn-close checkpoint sync fault must register zero blocks in BlockAllocator"
    );
    assert!(
        adapter.block_table_for(1).is_none(),
        "turn-close checkpoint sync fault must release live paged request instead of keeping it warm"
    );
    assert!(
        !adapter.is_live_for_continue_for(1),
        "turn-close checkpoint sync fault must not park seq 1 warm for continuation"
    );
    assert!(
        inner.decoder.history.is_empty(),
        "turn-close checkpoint sync fault must reset decoder history"
    );
    assert!(
        inner.decoder.check_tree_commit_failed(1).is_ok(),
        "turn-close teardown must clear quarantine marker on seq 1"
    );
    assert!(
        !inner.prefix_states.decode_tracks.contains_key(&1),
        "turn-close teardown must remove decode track for seq 1"
    );

    // Reusing seq 1 on a fresh turn must succeed cleanly (no stale quarantine).
    let fresh_prompt: Vec<u32> = (0..6).map(|i| ((i * 3 + 1) % vocab) as u32).collect();
    inner.scheduled_turn_opened(1);
    inner.activate_paged_seq(1).unwrap();
    let fresh_prefix = inner
        .prime_prefix_state(&fresh_prompt, true, 32, &[], 0)
        .unwrap();
    let fresh_logits = f32_vec(
        &inner
            .paged_prefill(
                &fresh_prompt,
                &fresh_prefix,
                Stream::default(DeviceType::Gpu),
            )
            .unwrap(),
    );
    let fresh_tok = argmax_u32(&fresh_logits);
    let _ = inner
        .run_scheduled_decode_greedy(&[(1, fresh_tok)])
        .expect("fresh turn reusing seq 1 after turn-close fault teardown must succeed");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Fault injection on Metal greedy AR rolling checkpoint capture:
/// - Confirming the shared forward before solo/batched greedy AR rolling
///   checkpoint capture fails the step cleanly and publishes no checkpoint.
/// - A checkpoint cell GPU sync fault during solo greedy AR returns `Err`
///   instead of returning `Ok(tok)`, quarantines `seq`, and publishes nothing.
#[test]
fn metal_int8_decode_prefix_greedy_ar_ckpt_fault_fails_step() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-greedy-ar-ckpt-fault-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("greedy-ar-ckpt-fault.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    // Case 1: Solo greedy AR shared forward confirmation sync fault at boundary 32.
    {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..31).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let tok0 = argmax_u32(&logits);

        let err = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::decode_step_greedy_ckpt::sync",
                "injected_solo_greedy_fwd_sync_fault",
            );
            inner
                .run_scheduled_decode_greedy(&[(1, tok0)])
                .err()
                .expect("solo greedy AR forward confirmation fault must fail step")
        };
        assert!(
            err.reason.contains("injected_solo_greedy_fwd_sync_fault"),
            "unexpected error: {err}"
        );
        assert!(
            inner.decoder.history.is_empty(),
            "solo greedy AR forward confirmation fault must reset decoder"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "solo greedy AR forward confirmation fault must not publish depth-32 checkpoint"
        );
    }

    // Case 2: Solo greedy AR checkpoint cell sync fault at boundary 32.
    {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..31).map(|i| ((i * 5 + 3) % vocab) as u32).collect();
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let tok0 = argmax_u32(&logits);

        let err = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::prefix::decode_checkpoint::sync",
                "injected_solo_greedy_cell_sync_fault",
            );
            inner
                .run_scheduled_decode_greedy(&[(1, tok0)])
                .err()
                .expect("solo greedy AR checkpoint cell sync fault must fail step")
        };
        assert!(
            err.reason.contains("injected_solo_greedy_cell_sync_fault"),
            "unexpected error: {err}"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_err(),
            "solo greedy AR checkpoint cell fault must quarantine seq 1"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "solo greedy AR checkpoint cell fault must not publish depth-32 checkpoint"
        );
    }

    // Case 3: 2-lane greedy AR shared batch forward confirmation sync fault.
    {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompts: [Vec<u32>; 2] = [
            (0..31).map(|i| ((i * 7 + 1) % vocab) as u32).collect(),
            (0..5).map(|i| ((i * 11 + 5) % vocab) as u32).collect(),
        ];
        let mut anchors = Vec::with_capacity(2);
        for (idx, prompt) in prompts.iter().enumerate() {
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            inner.activate_paged_seq(seq).unwrap();
            let prefix = inner.prime_prefix_state(prompt, true, 32, &[], 0).unwrap();
            let logits = f32_vec(
                &inner
                    .paged_prefill(prompt, &prefix, Stream::default(DeviceType::Gpu))
                    .unwrap(),
            );
            anchors.push(argmax_u32(&logits));
        }

        let err = {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::decoder::decode_lanes_greedy_ckpt::sync",
                "injected_lanes_greedy_fwd_sync_fault",
            );
            inner
                .run_scheduled_decode_greedy(&[(1, anchors[0]), (2, anchors[1])])
                .err()
                .expect("2-lane greedy AR batch forward confirmation fault must fail batch")
        };
        assert!(
            err.reason.contains("injected_lanes_greedy_fwd_sync_fault"),
            "unexpected error: {err}"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "2-lane greedy AR batch forward fault must not publish depth-32 checkpoint"
        );
        let adapter = inner.decoder.paged.as_ref().unwrap();
        assert!(
            adapter.block_table_for(1).is_none() && adapter.block_table_for(2).is_none(),
            "2-lane greedy AR batch forward fault must release both lanes cleanly"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Turn-close late-refusal regression on Metal INT8 decode checkpoints:
/// 1. When `cell_lazy` builds a checkpoint on Metal and
///    `store_bf16_decode_checkpoint_checked` refuses due to late room or live
///    host-memory pressure, ZERO Metal GPU work is submitted
///    (`"qwen4::prefix_cell::quantize"`, `"qwen4::prefix::decode_checkpoint"`,
///    `"qwen4::prefix::decode_checkpoint::sync"`, and any native eval/sync
///    never fire), no checkpoint or KV block is published, and the live row
///    remains healthy and parks warm on turn close.
/// 2. When admission succeeds on turn close and
///    `"qwen4::prefix::decode_checkpoint::sync"` faults, `finalize_paged_turn`
///    invalidates and releases the live row instead of parking it warm.
#[test]
fn metal_int8_decode_prefix_turn_close_late_refusal_submits_zero_gpu_work() {
    use mlx_core::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-turn-close-late-refusal-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("turn-close-late-refusal.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let gpu_contexts = [
        "qwen4::prefix_cell::quantize",
        "qwen4::prefix::decode_checkpoint",
        "qwen4::prefix::decode_checkpoint::sync",
    ];

    // Case 1: Late room and late live-memory refusal submit ZERO Metal GPU work,
    // publish nothing, and leave the live row healthy through turn close.
    {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..31).map(|i| ((i * 5 + 7) % vocab) as u32).collect();
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let anchor = argmax_u32(&logits);
        let _ = f32_vec(&inner.decoder.step(anchor).unwrap());
        assert_eq!(inner.decoder.history.len(), 32);
        assert!(inner.preflight_bf16_decode_checkpoint(1, 32));
        let grid = inner.decoder.prefill_slice_size();
        let expected_32 = [prompt.as_slice(), &[anchor]].concat();
        let expected_chain =
            compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();

        // 1a. Late room refusal after `cell_lazy` builds the checkpoint graph.
        for ctx in gpu_contexts {
            let before_room = inner.prefix_states.counters.refused_room;
            let _no_gpu = mlx_core::array::fail_native_call_at(
                ctx,
                "late_room_refusal_must_not_submit_gpu_work",
            );
            let cell = inner
                .decoder
                .cell_lazy_for_test(grid)
                .unwrap()
                .expect("lazy depth-32 cell must build without flushing");
            inner.prefix_states.room_override = Some(0);
            inner
                .store_bf16_decode_checkpoint_checked_for_test(1, 32, cell)
                .expect("late room refusal must drop lazy cell without submitting GPU work");
            inner.prefix_states.room_override = None;
            assert!(
                inner.prefix_states.counters.refused_room > before_room,
                "late room refusal must increment refused_room ({ctx})"
            );
        }
        {
            let before_room = inner.prefix_states.counters.refused_room;
            let _no_any_gpu =
                mlx_core::array::fail_next_native_call("late_room_refusal_must_not_call_mlx_gpu");
            let cell = inner
                .decoder
                .cell_lazy_for_test(grid)
                .unwrap()
                .expect("lazy depth-32 cell must build with zero native eval/sync");
            inner.prefix_states.room_override = Some(0);
            inner
                .store_bf16_decode_checkpoint_checked_for_test(1, 32, cell)
                .expect("late room refusal must drop lazy cell with zero native eval/sync");
            inner.prefix_states.room_override = None;
            assert!(inner.prefix_states.counters.refused_room > before_room);
        }

        // 1b. Late live host-memory refusal after `cell_lazy` builds the graph.
        let tight_host = memory::HostMemory {
            physical: 64 << 30,
            free: 0,
            file: 0,
            ..memory::HostMemory::default()
        };
        for ctx in gpu_contexts {
            let before_live = inner.prefix_states.counters.refused_live;
            let _no_gpu = mlx_core::array::fail_native_call_at(
                ctx,
                "late_live_refusal_must_not_submit_gpu_work",
            );
            let cell = inner
                .decoder
                .cell_lazy_for_test(grid)
                .unwrap()
                .expect("lazy depth-32 cell must build without flushing");
            {
                let _tight = memory::scoped_test_host(tight_host);
                inner
                    .store_bf16_decode_checkpoint_checked_for_test(1, 32, cell)
                    .expect("late live refusal must drop lazy cell without submitting GPU work");
            }
            assert!(
                inner.prefix_states.counters.refused_live > before_live,
                "late live refusal must increment refused_live ({ctx})"
            );
        }
        {
            let before_live = inner.prefix_states.counters.refused_live;
            let _no_any_gpu =
                mlx_core::array::fail_next_native_call("late_live_refusal_must_not_call_mlx_gpu");
            let cell = inner
                .decoder
                .cell_lazy_for_test(grid)
                .unwrap()
                .expect("lazy depth-32 cell must build with zero native eval/sync");
            {
                let _tight = memory::scoped_test_host(tight_host);
                inner
                    .store_bf16_decode_checkpoint_checked_for_test(1, 32, cell)
                    .expect("late live refusal must drop lazy cell with zero native eval/sync");
            }
            assert!(inner.prefix_states.counters.refused_live > before_live);
        }

        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "late room/live refusals must publish no depth-32 checkpoint"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "late room/live refusals must register zero blocks"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_ok(),
            "late room/live refusals must not quarantine healthy seq 1"
        );

        // Turn close under tight live pressure submits zero GPU work and parks
        // the live row warm and healthy.
        {
            let _tight = memory::scoped_test_host(tight_host);
            let _no_any_gpu = mlx_core::array::fail_next_native_call(
                "turn_close_refusal_must_not_submit_gpu_work",
            );
            inner.scheduled_turn_closed(1);
            inner.finalize_paged_turn(true, 0);
        }
        let adapter = inner.decoder.paged.as_ref().unwrap();
        assert!(
            adapter.block_table_for(1).is_some() && adapter.is_live_for_continue_for(1),
            "turn close after late refusal must keep the healthy live row parked warm"
        );
        assert_eq!(inner.decoder.history.len(), 32);
        assert!(inner.decoder.check_tree_commit_failed(1).is_ok());
        assert!(inner.prefix_states.store.entries().all(|e| e.depth() != 32));
        let next_logits = f32_vec(&inner.decoder.step((anchor + 1) % vocab as u32).unwrap());
        assert!(
            next_logits.iter().all(|v| v.is_finite()),
            "healthy live row must continue decoding cleanly after late refusal"
        );
    }

    // Case 2: When admission succeeds on turn close and
    // `"qwen4::prefix::decode_checkpoint::sync"` faults, `finalize_paged_turn`
    // invalidates and releases the live row.
    {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..31).map(|i| ((i * 5 + 7) % vocab) as u32).collect();
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let anchor = argmax_u32(&logits);
        let _ = f32_vec(&inner.decoder.step(anchor).unwrap());
        assert_eq!(inner.decoder.history.len(), 32);
        {
            let _fail_sync = mlx_core::array::fail_native_call_at(
                "qwen4::prefix::decode_checkpoint::sync",
                "injected_turn_close_admitted_sync_fault",
            );
            inner.scheduled_turn_closed(1);
            inner.finalize_paged_turn(true, 0);
        }
        let adapter = inner.decoder.paged.as_ref().unwrap();
        assert!(
            adapter.block_table_for(1).is_none() && !adapter.is_live_for_continue_for(1),
            "admitted turn-close checkpoint sync fault must invalidate and release live row"
        );
        assert!(inner.decoder.history.is_empty());
        assert!(inner.decoder.check_tree_commit_failed(1).is_ok());
        assert!(inner.prefix_states.store.entries().all(|e| e.depth() != 32));
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Fault injection on `commit_mtp` linear-verify Metal decode checkpoints:
/// In a 2-lane `verify_mtp` + `commit_mtp` wave where lane 1 crosses a 32-token
/// boundary (both partial boundary `30 -> 33` and exact boundary `30 -> 32`), a
/// checkpoint GPU confirmation fault at `"qwen4::prefix::decode_checkpoint::sync"`
/// (or submission fault at `"qwen4::prefix::decode_checkpoint"`) must return
/// `Err` for ONLY lane 1, quarantine ONLY lane 1, publish no depth-32 checkpoint
/// or KV blocks, and return `Ok(())` for healthy peer lane 2 so lane 2 continues
/// decoding cleanly.
#[test]
fn metal_int8_decode_prefix_commit_mtp_ckpt_sync_fault_isolates_lane() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};
    use mlx_core::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-commit-mtp-ckpt-fault-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("commit-mtp-ckpt-fault.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let cases = [
        (
            "partial_submit",
            3usize,
            "qwen4::prefix::decode_checkpoint",
            "injected_commit_mtp_partial_submit_fault",
        ),
        (
            "partial_sync",
            3usize,
            "qwen4::prefix::decode_checkpoint::sync",
            "injected_commit_mtp_partial_sync_fault",
        ),
        (
            "exact_sync",
            2usize,
            "qwen4::prefix::decode_checkpoint::sync",
            "injected_commit_mtp_exact_sync_fault",
        ),
    ];

    for (label, lane1_keep, fault_ctx, fault_msg) in cases {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        let vocab = inner.decoder.config.vocab_size;
        let prompts: [Vec<u32>; 2] = [
            (0..30).map(|i| ((i * 7 + 5) % vocab) as u32).collect(),
            (0..5).map(|i| ((i * 11 + 3) % vocab) as u32).collect(),
        ];
        let mut anchors = Vec::with_capacity(2);
        for (idx, prompt) in prompts.iter().enumerate() {
            let seq = (idx + 1) as u32;
            inner.scheduled_turn_opened(seq);
            inner.activate_paged_seq(seq).unwrap();
            let prefix = inner.prime_prefix_state(prompt, true, 32, &[], 0).unwrap();
            let logits = f32_vec(
                &inner
                    .paged_prefill(prompt, &prefix, Stream::default(DeviceType::Gpu))
                    .unwrap(),
            );
            anchors.push(argmax_u32(&logits));
        }
        let lane1_tokens = vec![
            anchors[0],
            (anchors[0] + 1) % vocab as u32,
            (anchors[0] + 2) % vocab as u32,
        ];
        let lane2_tokens = vec![
            anchors[1],
            (anchors[1] + 1) % vocab as u32,
            (anchors[1] + 2) % vocab as u32,
        ];
        let verify_logits = inner
            .verify_mtp(&[
                ScheduledVerifyRow {
                    seq_id: 1,
                    first_position: prompts[0].len() as u32,
                    tokens: lane1_tokens.clone(),
                    speculative: true,
                },
                ScheduledVerifyRow {
                    seq_id: 2,
                    first_position: prompts[1].len() as u32,
                    tokens: lane2_tokens.clone(),
                    speculative: true,
                },
            ])
            .unwrap();
        let _ = f32_vec(&verify_logits);

        let expected_32 = [prompts[0].as_slice(), &lane1_tokens[..2]].concat();
        let expected_chain =
            compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();

        let results = {
            let _fail = mlx_core::array::fail_native_call_at(fault_ctx, fault_msg);
            inner
                .commit_mtp(&[
                    ScheduledVerifyCommit {
                        seq_id: 1,
                        keep: lane1_keep,
                    },
                    ScheduledVerifyCommit { seq_id: 2, keep: 2 },
                ])
                .expect("2-lane commit_mtp must isolate checkpoint fault to lane 1")
        };
        assert_eq!(results.len(), 2, "case {label}");
        let err = results[0]
            .as_ref()
            .expect_err("faulted lane 1 must return Err from commit_mtp");
        assert!(
            err.reason.contains(fault_msg),
            "case {label} unexpected error: {err}"
        );
        assert!(
            results[1].is_ok(),
            "case {label} healthy peer lane 2 must return Ok(()): {:?}",
            results[1]
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_err(),
            "case {label} faulted lane 1 must be quarantined"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(2).is_ok(),
            "case {label} healthy peer lane 2 must not be quarantined"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "case {label} faulted lane 1 must not publish a depth-32 checkpoint"
        );
        assert_eq!(
            inner.prefix_states.counters.refused_register, 0,
            "case {label} checkpoint fault must not be swallowed into refused_register"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "case {label} faulted lane 1 must register zero KV blocks"
        );

        // Healthy peer lane 2 committed cleanly and continues decoding with AR parity.
        inner.activate_paged_seq(2).unwrap();
        assert_eq!(inner.decoder.history.len(), 7, "case {label}");
        assert_eq!(
            inner.decoder.paged.as_ref().unwrap().request_tokens().len(),
            7,
            "case {label}"
        );
        let probe2 = (anchors[1] + 3) % vocab as u32;
        let got_probe2 = f32_vec(&inner.decoder.step(probe2).unwrap());
        let mut ref_inner = make_metal_tree_inner(&gguf_path, KvFormat::Int8, false).0;
        ref_inner.scheduled_turn_opened(2);
        let _ = prefill_seq(&mut ref_inner, 2, &prompts[1]);
        let _ = f32_vec(&ref_inner.decoder.step(lane2_tokens[0]).unwrap());
        let _ = f32_vec(&ref_inner.decoder.step(lane2_tokens[1]).unwrap());
        let want_probe2 = f32_vec(&ref_inner.decoder.step(probe2).unwrap());
        let diff2 = got_probe2
            .iter()
            .zip(want_probe2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff2 < 5e-2,
            "case {label} healthy peer lane 2 post-commit AR probe parity diff={diff2}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// Exact-boundary Metal INT8 decode checkpoint admission must charge transient
/// FP32 GDN replay peak allocations (`row_state_bytes`) in addition to the
/// compressed INT8 checkpoint cell + lineage bytes.
///
/// With live host headroom strictly between `cell_need` and
/// `cell_need + replay_bytes`:
/// 1. `commit_mtp` landing on exact boundary 32 with deferred `metal_pending_gdn`
///    live refuses in preflight (`refused_live` grows), returns `Ok([Ok(())])`
///    without quarantining seq 1, submits ZERO checkpoint GPU work, and
///    publishes no depth-32 checkpoint or KV blocks.
/// 2. Even after `cell_lazy` folds `metal_pending_gdn` into unevaluated lazy
///    `caches[i].recurrent`, late admission in `store_bf16_decode_checkpoint_checked`
///    still charges `replay_bytes`, refuses without submitting GPU work, and
///    publishes nothing.
#[test]
fn metal_int8_decode_prefix_exact_boundary_replay_peak_refuses_without_submission() {
    use mlx_core::engine::hybrid_scheduler::{ScheduledVerifyCommit, ScheduledVerifyRow};
    use mlx_core::models::qwen3_5::dflash2_state::store::lineage_bytes;
    use mlx_core::models::qwen3_5::gdn_checkpoint_store::compute_paged_prefix_block_hashes;

    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let dir = std::env::temp_dir().join(format!(
        "mlx-qwen4-exact-boundary-replay-peak-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let gguf_path = dir.join("exact-boundary-replay-peak.gguf");
    write_metal_tree_test_gguf(&gguf_path);

    let gpu_contexts = [
        "qwen4::prefix_cell::quantize",
        "qwen4::prefix::decode_checkpoint",
        "qwen4::prefix::decode_checkpoint::sync",
    ];

    for ctx in gpu_contexts {
        let (mut inner, _) = make_metal_tree_inner(&gguf_path, KvFormat::Int8, true);
        assert!(inner.decoder.weights.plan.use_direct_turn_floor());
        let vocab = inner.decoder.config.vocab_size;
        let prompt: Vec<u32> = (0..30).map(|i| ((i * 7 + 5) % vocab) as u32).collect();
        inner.scheduled_turn_opened(1);
        inner.activate_paged_seq(1).unwrap();
        let prefix = inner.prime_prefix_state(&prompt, true, 32, &[], 0).unwrap();
        let logits = f32_vec(
            &inner
                .paged_prefill(&prompt, &prefix, Stream::default(DeviceType::Gpu))
                .unwrap(),
        );
        let anchor = argmax_u32(&logits);
        let verify_tokens = vec![
            anchor,
            (anchor + 1) % vocab as u32,
            (anchor + 2) % vocab as u32,
        ];
        let verify_logits = inner
            .verify_mtp(&[ScheduledVerifyRow {
                seq_id: 1,
                first_position: prompt.len() as u32,
                tokens: verify_tokens.clone(),
                speculative: true,
            }])
            .unwrap();
        let _ = f32_vec(&verify_logits);

        let grid = inner.decoder.prefill_slice_size();
        let cell_bytes = memory::state_bytes(&inner.decoder.config, 32, grid as u64, false);
        let cell_need = cell_bytes.saturating_add(lineage_bytes(32, 1));
        let replay_bytes = memory::row_state_bytes(&inner.decoder.config);
        assert!(replay_bytes > 0, "test config must have linear GDN layers");
        let headroom = cell_need.saturating_add((replay_bytes / 2).max(1));
        assert!(headroom > cell_need && headroom < cell_need.saturating_add(replay_bytes));
        let tight_for_replay = memory::HostMemory {
            physical: 16 << 30,
            free: memory::DIRECT_TURN_FLOOR.saturating_add(headroom),
            file: 0,
            ..memory::HostMemory::default()
        };
        {
            let _tight = memory::scoped_test_host(tight_for_replay);
            assert!(
                inner.state_fits_live_for_store(cell_need, cell_need, cell_bytes),
                "ctx={ctx} headroom must fit compressed cell_need alone"
            );
            assert!(
                !inner.state_fits_live_for_store(
                    cell_need.saturating_add(replay_bytes),
                    cell_need.saturating_add(replay_bytes),
                    cell_bytes,
                ),
                "ctx={ctx} headroom must refuse cell_need + replay_bytes"
            );
        }

        let expected_32 = [prompt.as_slice(), &verify_tokens[..2]].concat();
        let expected_chain =
            compute_paged_prefix_block_hashes(&expected_32, 32, 32, &[Vec::new()], 0).unwrap();
        let linear_layer = (0..inner.decoder.config.num_hidden_layers)
            .find(|&i| inner.decoder.config.linear(i))
            .expect("test fixture must have a linear GDN layer");

        let before_refused = inner.prefix_states.counters.refused_live;
        let results = {
            let _tight = memory::scoped_test_host(tight_for_replay);
            let _no_gpu = mlx_core::array::fail_native_call_at(
                ctx,
                "exact_boundary_replay_peak_refusal_must_not_submit_gpu_work",
            );
            inner
                .commit_mtp(&[ScheduledVerifyCommit { seq_id: 1, keep: 2 }])
                .expect("replay-peak refusal during commit_mtp must not fail wave")
        };
        assert_eq!(results.len(), 1, "ctx={ctx}");
        assert!(
            results[0].is_ok(),
            "ctx={ctx} commit_mtp must return Ok(()) on replay-peak refusal: {:?}",
            results[0]
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_ok(),
            "ctx={ctx} replay-peak refusal must not quarantine healthy seq 1"
        );
        assert!(
            inner.prefix_states.counters.refused_live > before_refused,
            "ctx={ctx} replay-peak refusal must increment refused_live"
        );
        assert!(
            inner.decoder.has_metal_pending_gdn(linear_layer),
            "ctx={ctx} preflight refusal must leave deferred metal_pending_gdn untouched"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "ctx={ctx} replay-peak refusal must publish no depth-32 checkpoint"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "ctx={ctx} replay-peak refusal must register zero KV blocks"
        );

        // Late admission path: even after `cell_lazy` folds `metal_pending_gdn`
        // into unevaluated `caches[i].recurrent`, `store_bf16_decode_checkpoint_checked`
        // must still charge `replay_bytes` and drop the lazy cell with zero GPU work.
        let before_late_refused = inner.prefix_states.counters.refused_live;
        {
            let _tight = memory::scoped_test_host(tight_for_replay);
            let _no_gpu = mlx_core::array::fail_native_call_at(
                ctx,
                "late_replay_peak_refusal_must_not_submit_gpu_work",
            );
            let cell = inner
                .decoder
                .cell_lazy_for_test(grid)
                .unwrap()
                .expect("lazy depth-32 cell must build without flushing");
            assert!(
                !inner.decoder.has_metal_pending_gdn(linear_layer),
                "ctx={ctx} cell_lazy must fold metal_pending_gdn into lazy caches"
            );
            inner
                .store_bf16_decode_checkpoint_checked_for_test(1, 32, cell)
                .expect("late replay-peak refusal must drop lazy cell without submitting GPU work");
        }
        assert!(
            inner.prefix_states.counters.refused_live > before_late_refused,
            "ctx={ctx} late replay-peak refusal must increment refused_live"
        );
        assert!(
            inner.prefix_states.store.entries().all(|e| e.depth() != 32),
            "ctx={ctx} late replay-peak refusal must publish no depth-32 checkpoint"
        );
        assert_eq!(
            inner
                .decoder
                .paged
                .as_ref()
                .unwrap()
                .prefix_cached_len(&expected_chain),
            0,
            "ctx={ctx} late replay-peak refusal must register zero KV blocks"
        );
        assert!(
            inner.decoder.check_tree_commit_failed(1).is_ok(),
            "ctx={ctx} late replay-peak refusal must not quarantine healthy seq 1"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}
