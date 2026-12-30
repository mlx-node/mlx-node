//! End-to-end bit-exact parity and lifecycle tests for 256K SSD-streamed KV
//! (`SsdKvPool`) on Metal QSA native Int8 geometry.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use mlx_core::array::{DType, MxArray};
use mlx_core::engine::backend::{
    ChatBackend, DecodeStep, PagedBackend, PagedPrefix, ResetScope, TurnOutput, WholeTurnArgs,
};
use mlx_core::engine::cmd::ChatCmd;
use mlx_core::engine::hybrid_scheduler::{HybridSchedulerBackend, HybridSchedulerState};
use mlx_core::engine::memory_plan::{ContextBounds, LanePlan, MemoryPlan, PoolPlan};
use mlx_core::engine::plan::{DecoderPlan, MediaCapabilities, MediaInputs, TurnPlan};
use mlx_core::engine::types::ChatConfig;
use mlx_core::models::qwen4_exp::load_plan::{
    SsdKvPlan, full_attention_layers, ssd_kv_eligible_config,
};
use mlx_core::models::qwen4_exp::ssd_kv::{
    SSD_KV_INDEX_DIM, SSD_KV_INDEX_PAGE_BYTES, SSD_KV_INDEX_ROWS_PER_PAGE, SSD_KV_PAGE_TOKENS,
    SSD_KV_RECORD_BYTES, SSD_KV_WRITE_STAGING_BUDGET_BYTES, SsdKvFormat, SsdKvPool, SsdKvPreflight,
    SsdKvResetOutcome, SsdKvStaging, TestWriteBehind, scoped_hydration_barrier_for_test,
    scoped_swap_free_space_override, scoped_trip_prefill_cancel_after_checks_for_test,
    test_swap_file_create,
};
use mlx_core::models::qwen4_exp::{
    Inner, LANES, SavedHistory, config, decoder, media, memory, paged, prefix_disk, prefix_state,
    weights,
};
use mlx_core::stream::{DeviceType, Stream};
use mlx_core::tokenizer::{ChatMessage, Qwen3Tokenizer};
use mlx_core::transformer::KvFormat;
use mlx_paged_attn::SsdKvPlanes;
use napi::Error;

use super::support::TempDir;

const QSA_NUM_ATTENTION_HEADS: usize = 16;
const QSA_NUM_KV_HEADS: usize = 2;
const QSA_HEAD_DIM: usize = 256;
const QSA_INDEXER_HEADS: usize = 4;
const QSA_INDEXER_DIM: usize = 128;
const QSA_COMPRESS_RATIO: usize = 4;
const QSA_INDEXER_BUDGET: usize = 32; // topk = 8
const QSA_MAX_POSITIONS: usize = 2048;
const QSA_NUM_LAYERS: usize = 8; // 2 QSA layers (3, 7) + 6 GDN layers

fn metal_ssd_kv_available() -> bool {
    mlx_core::accelerator::host_has_metal() && !mlx_core::accelerator::cuda_ops_available()
}

fn gpu_stream() -> Stream {
    Stream::default(DeviceType::Gpu)
}

fn deterministic_bf16_payload(name: &str, count: usize, scale: f32) -> Vec<u8> {
    let seed = name
        .bytes()
        .fold(17u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b.into()));
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count as u64 {
        let x = (i.wrapping_add(seed)).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        let value = if scale == 0.0 {
            // Centered HF RMSNorm uses (weight + 1.0); small varied offsets keep norms well-conditioned.
            ((x % 201) as f32 / 1000.0) - 0.1
        } else {
            ((x % 2001) as f32 / 1000.0 - 1.0) * scale
        };
        out.extend_from_slice(&half::bf16::from_f32(value).to_bits().to_le_bytes());
    }
    out
}

/// Build a synthetic 8-layer Qwen4 BF16/Int8 checkpoint whose QSA + indexer
/// geometry hits the real Metal tiled `sparse_qsa_prefill` +
/// `paged_qsa_attention_gated_batch` kernels (2 full-attention QSA layers).
fn write_metal_qsa_int8_fixture(dir: &Path) -> config::Config {
    let source = mlx_core_tests::fixture("qwen4-exp").join("bf16/paged");
    let mut raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.join("config.json")).unwrap()).unwrap();
    let text = &mut raw["text_config"];
    text["num_hidden_layers"] = QSA_NUM_LAYERS.into();
    text["num_attention_heads"] = QSA_NUM_ATTENTION_HEADS.into();
    text["num_key_value_heads"] = QSA_NUM_KV_HEADS.into();
    text["head_dim"] = QSA_HEAD_DIM.into();
    text["indexer_n_heads"] = QSA_INDEXER_HEADS.into();
    text["indexer_head_dim"] = QSA_INDEXER_DIM.into();
    text["indexer_compress_ratio"] = QSA_COMPRESS_RATIO.into();
    text["indexer_budget"] = QSA_INDEXER_BUDGET.into();
    text["max_position_embeddings"] = QSA_MAX_POSITIONS.into();
    text["rope_parameters"]["partial_rotary_factor"] = 0.25.into();
    text["rope_parameters"]["mrope_section"] = serde_json::json!([12, 10, 10]);
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&raw).unwrap()).unwrap();

    let mut c = config::Config::parse(&raw).unwrap();
    c.kv_format = KvFormat::Int8;
    c.activation_bf16 = true;
    assert_eq!(c.rope_dims(), 64);
    assert_eq!(full_attention_layers(&c), 2);
    assert!(
        ssd_kv_eligible_config(&c, false, true, true),
        "synthetic fixture must satisfy ssd_kv_eligible_config"
    );
    assert!(
        !memory::with_metal_qsa_native_supported(Some(false), || {
            ssd_kv_eligible_config(&c, false, true, true)
        }),
        "ssd_kv_eligible_config must reject hosts without compiled Metal tiled QSA kernels"
    );

    let (h, hd) = (c.hidden_size, c.head_dim);
    let (nh, kh) = (c.num_attention_heads, c.num_key_value_heads);
    let (ih, id) = (c.indexer_n_heads, c.indexer_head_dim);

    let bytes = std::fs::read(source.join("model.safetensors")).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    let data = &bytes[8 + header_len..];

    let widen_spec = |name: &str| -> Option<(Vec<usize>, f32)> {
        let specs: [(&str, Vec<usize>, f32); 9] = [
            ("self_attn.q_proj.weight", vec![nh * 2 * hd, h], 0.25),
            ("self_attn.k_proj.weight", vec![kh * hd, h], 0.25),
            ("self_attn.v_proj.weight", vec![kh * hd, h], 0.25),
            ("self_attn.o_proj.weight", vec![h, nh * hd], 0.0625),
            ("self_attn.q_norm.weight", vec![hd], 0.0),
            ("self_attn.k_norm.weight", vec![hd], 0.0),
            (
                "self_attn.indexer.index_qk_proj.weight",
                vec![(ih + 1) * id, h],
                0.5,
            ),
            ("self_attn.indexer.q_layernorm.weight", vec![id], 0.0),
            ("self_attn.indexer.k_layernorm.weight", vec![id], 0.0),
        ];
        specs
            .into_iter()
            .find(|(suffix, _, _)| name.ends_with(suffix))
            .map(|(_, shape, scale)| (shape, scale))
    };

    let mut tensors: Vec<(String, serde_json::Value, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, meta) in &header {
        if name == "__metadata__" || name.starts_with("mtp.") {
            continue;
        }
        let offsets = meta["data_offsets"].as_array().unwrap();
        let (a, b) = (
            offsets[0].as_u64().unwrap() as usize,
            offsets[1].as_u64().unwrap() as usize,
        );
        let orig_shape: Vec<usize> = meta["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect();
        let orig_dtype = meta["dtype"].clone();
        let orig_bytes = &data[a..b];

        let emit =
            |out_name: String,
             out_tensors: &mut Vec<(String, serde_json::Value, Vec<usize>, Vec<u8>)>| {
                if let Some((shape, scale)) = widen_spec(&out_name) {
                    let count: usize = shape.iter().product();
                    let payload = deterministic_bf16_payload(&out_name, count, scale);
                    out_tensors.push((out_name, "BF16".into(), shape, payload));
                } else {
                    out_tensors.push((
                        out_name,
                        orig_dtype.clone(),
                        orig_shape.clone(),
                        orig_bytes.to_vec(),
                    ));
                }
            };

        emit(name.clone(), &mut tensors);

        // Clone layers 0..4 into layers 4..8 (skipping layer 1's PLE since `ple_layer_ids = [2]`).
        if let Some(rest) = name.strip_prefix("model.language_model.layers.")
            && let Some((idx_str, suffix)) = rest.split_once('.')
            && let Ok(src_layer) = idx_str.parse::<usize>()
            && src_layer < 4
            && !suffix.starts_with("ple.")
        {
            let cloned_name = format!("model.language_model.layers.{}.{suffix}", src_layer + 4);
            emit(cloned_name, &mut tensors);
        }
    }

    let mut out_header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, payload) in &tensors {
        out_header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + payload.len()],
            }),
        );
        offset += payload.len();
    }
    let mut head = serde_json::to_vec(&out_header).unwrap();
    while !head.len().is_multiple_of(8) {
        head.push(b' ');
    }
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head);
    for (_, _, _, payload) in &tensors {
        file.extend(payload);
    }
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    c
}

fn metal_qsa_int8_fixture() -> (&'static Path, &'static config::Config) {
    static FIXTURE: OnceLock<(TempDir, config::Config)> = OnceLock::new();
    let (dir, config) = FIXTURE.get_or_init(|| {
        let dir = TempDir::new("qwen4-ssd-kv-fixture");
        let config = write_metal_qsa_int8_fixture(dir.path());
        (dir, config)
    });
    (dir.path(), config)
}

fn word_tokenizer(vocab_size: usize) -> Arc<Qwen3Tokenizer> {
    let dir = TempDir::new("qwen4-ssd-kv-tok");
    let mut vocab = serde_json::Map::new();
    for id in 0..vocab_size {
        vocab.insert(format!("t{id}"), serde_json::json!(id));
    }
    vocab.insert("<unk>".into(), serde_json::json!(0));
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}"#,
    )
    .unwrap();
    let tokenizer_path = dir.path().join("tokenizer.json");
    std::fs::write(
        &tokenizer_path,
        serde_json::to_vec(&serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "<unk>"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    Arc::new(Qwen3Tokenizer::load_from_file_sync(tokenizer_path.to_str().unwrap()).unwrap())
}

fn new_decoder(dir: &Path, c: &config::Config) -> decoder::Decoder {
    let store = weights::Store::open_fixture(dir, None).unwrap();
    decoder::Decoder::new(c.clone(), store).unwrap()
}

fn new_in_ram_decoder(dir: &Path, c: &config::Config, blocks: u32) -> decoder::Decoder {
    let mut dec = new_decoder(dir, c);
    let mut adapter = paged::create_with_blocks(c, blocks, blocks).unwrap();
    adapter.begin_request(1).unwrap();
    dec.paged = Some(adapter);
    dec
}

fn new_ssd_kv_decoder(
    dir: &Path,
    c: &config::Config,
    hot_slots: u32,
    max_tokens: u32,
) -> decoder::Decoder {
    let mut dec = new_decoder(dir, c);
    let num_qsa_layers = full_attention_layers(c);
    dec.ssd_kv = Some(SsdKvPool::new(num_qsa_layers, hot_slots, max_tokens).unwrap());
    dec
}

fn build_inner(
    dir: &Path,
    c: &config::Config,
    initial_blocks: u32,
    max_blocks: u32,
    physical_window: u32,
    ssd_kv_plan: Option<SsdKvPlan>,
    context_window: usize,
) -> Inner {
    let store = weights::Store::open_fixture(dir, None).unwrap();
    let vision = media::Vision::metadata(&serde_json::Value::Null, &store, c).unwrap();
    let mut dec = decoder::Decoder::new(c.clone(), store).unwrap();
    dec.context_window = context_window;
    let adapter = paged::create_with_blocks(c, initial_blocks, max_blocks).unwrap();
    let bytes_per_block = adapter.bytes_per_block().unwrap();
    dec.paged = Some(adapter);

    let mut memory_plan = MemoryPlan::with_dynamic(memory::WORKING_BYTES);
    memory_plan.pool = Some(PoolPlan {
        max_blocks,
        runway_blocks: initial_blocks,
        initial_blocks,
        bytes_per_block,
        lane: LanePlan {
            window: ContextBounds {
                window: c.served_context_tokens().max(physical_window),
                resident: physical_window,
            },
            lane_bytes: memory::row_state_bytes(c),
            extent_pages: 0,
            capacity_pages: u64::from(max_blocks),
            kv_bytes: u64::from(max_blocks) * bytes_per_block,
            transient_bytes: 0,
            minimum_bytes: 0,
        },
        lanes: 1,
    });

    Inner {
        decoder: dec,
        tokenizer: word_tokenizer(c.vocab_size),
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
        media_specs: HashMap::new(),
        exclusive_draft_armed: false,
        _pool_guard: None,
        memory_plan,
        max_context: None,
        open_turns: Default::default(),
        active_scheduled_seqs: Default::default(),
        exclusive_turn: false,
        wired: None,
        prefix_states: prefix_state::States::new(Vec::new()),
        prefill_runs: Default::default(),
        disk: None,
        telemetry: Arc::new(prefix_disk::Telemetry::default()),
        draft: None,
        ssd_kv_plan,
        ssd_kv_owner: None,
        paged_restore_pending: false,
        preserve_warm_paged_on_abort: false,
        preserve_warm_ssd_on_abort: None,
        turn_explicit_max_new_tokens: None,
        max_lanes: LANES,
    }
}

fn make_ssd_plan(
    c: &config::Config,
    virtual_window_tokens: u32,
    physical_window_tokens: u32,
    hot_slots_per_layer: u32,
) -> SsdKvPlan {
    let num_layers = full_attention_layers(c);
    let max_logical_blocks = virtual_window_tokens.div_ceil(SSD_KV_PAGE_TOKENS as u32);
    let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE as u32);
    let index_bytes =
        (num_layers as u64) * u64::from(num_idx_pages) * (SSD_KV_INDEX_PAGE_BYTES as u64);
    let hot_bytes =
        (num_layers as u64) * u64::from(hot_slots_per_layer) * (SSD_KV_RECORD_BYTES as u64);
    SsdKvPlan {
        format: mlx_core::models::qwen4_exp::ssd_kv::SsdKvFormat::Int8,
        virtual_window_tokens,
        physical_window_tokens,
        num_layers,
        hot_slots_per_layer,
        index_bytes,
        budget_bytes: index_bytes + hot_bytes + (16 << 20),
    }
}

/// Varied deterministic token sequence across `[3, vocab_size)` so indexer
/// queries pick diverse 4-token blocks across the full sequence.
fn varied_tokens(len: usize, seed: u64, vocab_size: usize) -> Vec<u32> {
    let usable = (vocab_size - 3) as u64;
    let mut state = seed ^ 0xA076_1D64_78BD_642F;
    (0..len)
        .map(|i| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407 ^ (i as u64));
            3 + (((state >> 33) ^ (state >> 17)) % usable) as u32
        })
        .collect()
}

fn assert_logits_bit_exact(actual: &MxArray, expected: &MxArray, label: &str) {
    let adt = actual.dtype().unwrap();
    let edt = expected.dtype().unwrap();
    assert_eq!(adt, edt, "{label}: dtype mismatch ({adt:?} vs {edt:?})");
    assert_eq!(
        actual.shape().unwrap().as_ref(),
        expected.shape().unwrap().as_ref(),
        "{label}: shape mismatch"
    );

    if adt == DType::BFloat16 {
        let ab = actual.to_uint16_native().unwrap();
        let eb = expected.to_uint16_native().unwrap();
        assert_eq!(ab.len(), eb.len(), "{label}: bf16 length mismatch");
        if ab != eb {
            let first = (0..ab.len()).find(|&i| ab[i] != eb[i]).unwrap();
            let count = (0..ab.len()).filter(|&i| ab[i] != eb[i]).count();
            let af = half::bf16::from_bits(ab[first]).to_f32();
            let ef = half::bf16::from_bits(eb[first]).to_f32();
            panic!(
                "{label}: {count}/{} BF16 values differ; first at idx {first}: \
                 actual={:#06x} ({af}) vs expected={:#06x} ({ef})",
                ab.len(),
                ab[first],
                eb[first]
            );
        }
    }

    let af: Vec<u32> = actual
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .iter()
        .map(|v| {
            assert!(v.is_finite(), "{label}: non-finite actual value {v}");
            v.to_bits()
        })
        .collect();
    let ef: Vec<u32> = expected
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .iter()
        .map(|v| {
            assert!(v.is_finite(), "{label}: non-finite expected value {v}");
            v.to_bits()
        })
        .collect();
    assert_eq!(af.len(), ef.len(), "{label}: f32 length mismatch");
    if af != ef {
        let first = (0..af.len()).find(|&i| af[i] != ef[i]).unwrap();
        let count = (0..af.len()).filter(|&i| af[i] != ef[i]).count();
        panic!(
            "{label}: {count}/{} F32 values differ; first at idx {first}: \
             actual={:#010x} ({}) vs expected={:#010x} ({})",
            af.len(),
            af[first],
            f32::from_bits(af[first]),
            ef[first],
            f32::from_bits(ef[first]),
        );
    }
}

fn greedy_token(logits: &MxArray) -> u32 {
    let last = logits.shape().unwrap().len() as i32 - 1;
    logits
        .argmax(last, Some(false))
        .unwrap()
        .item_at_uint32(0)
        .unwrap()
}

/// Test 1: End-to-end chunked prefill with heavy SSD spill + Case B query-row
/// sub-tiling + 16 AR decode steps match in-RAM `LayerKVPool` bit-exact.
#[test]
fn ssd_kv_decoder_prefill_subtiling_and_ar_decode_match_in_ram_paged_bit_exact() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    assert!(
        mlx_core::kernels::qwen4::metal::sparse_qsa_prefill_supported(
            c.num_attention_heads as i32,
            true,
        ),
        "host Metal metallib must export sparse QSA Int8 kernels"
    );

    // 640 prompt tokens (160 4-token blocks) + 16 AR decode tokens (164 blocks).
    // With `hot_slots = 36` (= tile_rows * (topk + 1) = 4 * 9, 144 hot tokens),
    // > 78% of the sequence spills to SSD while keeping every Case B sub-tile
    // aligned to the Metal kernel's `tile_rows = 4` query tiles.
    let prompt = varied_tokens(640, 0x1111_2222_3333_4444, c.vocab_size);
    let decode_tokens = varied_tokens(16, 0x5555_6666_7777_8888, c.vocab_size);
    // Non-32-aligned and non-4-aligned chunks (span <= 13 blocks <= hot_slots = 36).
    let chunk_sizes = [50usize, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 40];
    assert_eq!(chunk_sizes.iter().sum::<usize>(), prompt.len());

    let mut reference = new_in_ram_decoder(dir, c, 24);
    let mut candidate = new_ssd_kv_decoder(dir, c, 36, 1024);

    let mut pos = 0usize;
    let mut ref_prefill_logits = None;
    let mut cand_prefill_logits = None;
    for (ci, &sz) in chunk_sizes.iter().enumerate() {
        let slice = &prompt[pos..pos + sz];
        let is_last = pos + sz == prompt.len();
        let rl = reference.prefill_chunk(slice, None, is_last).unwrap();
        let cl = candidate.prefill_chunk(slice, None, is_last).unwrap();
        if is_last {
            ref_prefill_logits = Some(rl);
            cand_prefill_logits = Some(cl);
        }
        assert_eq!(
            candidate.history.len(),
            reference.history.len(),
            "history length mismatch after chunk {ci}"
        );
        pos += sz;
    }

    assert_logits_bit_exact(
        cand_prefill_logits.as_ref().unwrap(),
        ref_prefill_logits.as_ref().unwrap(),
        "Test 1 prefill final logits",
    );

    for (step_idx, &tok) in decode_tokens.iter().enumerate() {
        let rl = reference.step(tok).unwrap();
        let cl = candidate.step(tok).unwrap();
        assert_logits_bit_exact(&cl, &rl, &format!("Test 1 AR decode step {step_idx}"));
    }

    let stats = candidate.ssd_kv.as_ref().unwrap().stats().clone();
    eprintln!("[Test 1] SsdKvStats: {stats:?}");
    assert!(
        stats.evictions > 0,
        "expected evictions > 0, got {:?}",
        stats
    );
    assert!(
        stats.ssd_reads > 0,
        "expected ssd_reads > 0, got {:?}",
        stats
    );
    assert!(
        stats.ssd_writes > 0,
        "expected ssd_writes > 0, got {:?}",
        stats
    );
    assert!(
        stats.prefill_sub_tiles > 0,
        "expected Case B query-row sub-tiling (prefill_sub_tiles > 0), got {:?}",
        stats
    );
}

/// Test 2: Speculative `verify_chunk` (8 rows and 6 rows) + non-4-aligned
/// rollback (`259` and `261`) + subsequent AR `step()` match in-RAM
/// `LayerKVPool` bit-exact under heavy SSD spill.
#[test]
fn ssd_kv_verify_chunk_and_rollback_match_in_ram_paged_bit_exact() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();

    // 384 prompt tokens (96 4-token blocks) in chunks of 64 with `hot_slots = 36`
    // (144 hot tokens -> > 62% spilled to SSD before verify1, with tile-aligned sub-tiling).
    let prompt = varied_tokens(384, 0xAAAA_BBBB_CCCC_DDDD, c.vocab_size);
    let verify1 = varied_tokens(8, 0x1357_9BDF_2468_ACE0, c.vocab_size);
    let verify2 = varied_tokens(6, 0x2468_ACE0_1357_9BDF, c.vocab_size);
    let ar_tokens = varied_tokens(6, 0x9999_8888_7777_6666, c.vocab_size);

    let mut reference = new_in_ram_decoder(dir, c, 16);
    let mut candidate = new_ssd_kv_decoder(dir, c, 36, 1024);

    for chunk in prompt.chunks(64) {
        reference.prefill_chunk(chunk, None, false).unwrap();
        candidate.prefill_chunk(chunk, None, false).unwrap();
    }

    // Round 1: verify 8 tokens at position 384.
    let (ref_v1_logits, ref_v1_states) = reference.verify_chunk(&verify1).unwrap();
    let (cand_v1_logits, cand_v1_states) = candidate.verify_chunk(&verify1).unwrap();
    assert_eq!(ref_v1_states.len(), 8);
    assert_eq!(cand_v1_states.len(), 8);
    for row in 0..8i64 {
        let r_row = ref_v1_logits.slice_axis(0, row, row + 1).unwrap();
        let c_row = cand_v1_logits.slice_axis(0, row, row + 1).unwrap();
        assert_logits_bit_exact(&c_row, &r_row, &format!("Test 2 verify1 row {row}"));
    }

    // Roll back to keep = 3 (len = 387, non-4-aligned frontier!).
    let keep1 = 3usize;
    reference
        .paged
        .as_mut()
        .unwrap()
        .rollback_last_tokens((verify1.len() - keep1) as u32)
        .unwrap();
    reference.restore_state(ref_v1_states[keep1 - 1].clone());

    candidate
        .ssd_kv
        .as_mut()
        .unwrap()
        .rollback_to_len(prompt.len() + keep1)
        .unwrap();
    candidate.restore_state(cand_v1_states[keep1 - 1].clone());
    assert_eq!(reference.history.len(), 387);
    assert_eq!(candidate.history.len(), 387);
    assert_eq!(
        candidate.ssd_kv.as_ref().unwrap().request_tokens().len(),
        387
    );

    // Round 2: verify 6 tokens starting at non-4-aligned frontier 387.
    let (ref_v2_logits, ref_v2_states) = reference.verify_chunk(&verify2).unwrap();
    let (cand_v2_logits, cand_v2_states) = candidate.verify_chunk(&verify2).unwrap();
    assert_eq!(ref_v2_states.len(), 6);
    assert_eq!(cand_v2_states.len(), 6);
    for row in 0..6i64 {
        let r_row = ref_v2_logits.slice_axis(0, row, row + 1).unwrap();
        let c_row = cand_v2_logits.slice_axis(0, row, row + 1).unwrap();
        assert_logits_bit_exact(&c_row, &r_row, &format!("Test 2 verify2 row {row}"));
    }

    // Roll back to keep = 2 (len = 389, non-4-aligned frontier!).
    let keep2 = 2usize;
    reference
        .paged
        .as_mut()
        .unwrap()
        .rollback_last_tokens((verify2.len() - keep2) as u32)
        .unwrap();
    reference.restore_state(ref_v2_states[keep2 - 1].clone());

    candidate
        .ssd_kv
        .as_mut()
        .unwrap()
        .rollback_to_len(387 + keep2)
        .unwrap();
    candidate.restore_state(cand_v2_states[keep2 - 1].clone());
    assert_eq!(reference.history.len(), 389);
    assert_eq!(candidate.history.len(), 389);
    assert_eq!(
        candidate.ssd_kv.as_ref().unwrap().request_tokens().len(),
        389
    );

    // Follow with 6 AR decode steps and verify bit-exact parity on every step.
    for (step_idx, &tok) in ar_tokens.iter().enumerate() {
        let rl = reference.step(tok).unwrap();
        let cl = candidate.step(tok).unwrap();
        assert_logits_bit_exact(
            &cl,
            &rl,
            &format!("Test 2 post-rollback AR step {step_idx}"),
        );
    }

    let stats = candidate.ssd_kv.as_ref().unwrap().stats().clone();
    eprintln!("[Test 2] SsdKvStats: {stats:?}");
    assert!(
        stats.evictions > 0,
        "expected evictions > 0 in verify+rollback test, got {:?}",
        stats
    );
    assert!(
        stats.ssd_reads > 0,
        "expected ssd_reads > 0 in verify+rollback test, got {:?}",
        stats
    );
}

/// Drive one `PagedBackend` turn (prime -> prefill -> 4 decode steps -> finalize -> save)
/// and return `(cached_len, prefill_logits, generated_tokens, decode_logits)`.
fn run_paged_turn(
    inner: &mut Inner,
    prompt: &[u32],
    decode_steps: usize,
    salt: u64,
) -> (usize, MxArray, Vec<u32>, Vec<MxArray>) {
    let prefix = inner
        .prime_prefix_state(prompt, true, 32, &[], salt)
        .unwrap();
    let cached = prefix.effective_cached_prefix_len();
    assert_eq!(prefix.suffix_len(), prompt.len() - cached);
    let prefill_logits = inner
        .paged_prefill(&prompt[cached..], &prefix, gpu_stream())
        .unwrap();

    let mut generated = Vec::with_capacity(decode_steps);
    let mut step_logits = Vec::with_capacity(decode_steps);
    let mut next_tok = greedy_token(&prefill_logits);
    {
        let mut stepper = inner.begin_paged_decode().unwrap();
        for _ in 0..decode_steps {
            let tok_arr = MxArray::from_int32(&[next_tok as i32], &[1]).unwrap();
            let (logits, _) = stepper.forward_with_token(&tok_arr, next_tok).unwrap();
            generated.push(next_tok);
            next_tok = greedy_token(&logits);
            step_logits.push(logits);
        }
        stepper.end_decode().unwrap();
    }
    inner.finalize_paged_turn(true, salt);
    inner
        .save_paged_history(prompt, &generated, false, true)
        .unwrap();
    (cached, prefill_logits, generated, step_logits)
}

/// Test 3: Live `LayerKVPool -> SsdKvPool` migration (zero re-prefill, zero
/// double allocation), multi-turn continuation already in `SsdKvPool`,
/// over-limit rejection without corruption, and clean `reset_caches` restore.
#[test]
fn ssd_kv_live_migration_multiturn_continuation_and_restore_parity() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt = 42u64;

    // Small physical pool: 6 blocks = 192 physical tokens, physical_window = 185.
    // `hot_slots_per_layer = 36` (= tile_rows * (topk + 1) = 4 * 9, 144 hot tokens)
    // keeps Case B sub-tiling tile-aligned for bit-exact parity while spilling
    // heavily to SSD on Turn 2 (240 tokens) and Turn 3 (380 tokens).
    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    cand.activate_paged_seq(1).unwrap();

    // Large in-RAM reference (16 blocks = 512 tokens, no SSD KV).
    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;
    reference.activate_paged_seq(1).unwrap();

    // --- Turn 1: 96 tokens (fits in LayerKVPool!) + 4 decode tokens -> history = 100 ---
    let turn1_prompt = varied_tokens(96, 0x1010_2020_3030_4040, c.vocab_size);
    let (ref_c1, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &turn1_prompt, 4, salt);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &turn1_prompt, 4, salt);
    assert_eq!(cand_c1, 0);
    assert_eq!(ref_c1, 0);
    assert!(
        cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none(),
        "Turn 1 (96 <= 185) must remain on in-RAM LayerKVPool"
    );
    assert_eq!(cand.decoder.history.len(), 100);
    assert_eq!(cand_g1, ref_g1);
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 3 Turn 1 prefill logits");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d1[i],
            &ref_d1[i],
            &format!("Test 3 Turn 1 decode {i}"),
        );
    }

    // --- Turn 2: warm continuation extending to 240 tokens (> physical_window = 185!) ---
    // Must migrate live 100-token prefix from LayerKVPool -> SsdKvPool with ZERO re-prefill.
    let mut turn2_prompt = turn1_prompt.clone();
    turn2_prompt.extend_from_slice(&cand_g1);
    assert_eq!(turn2_prompt.len(), 100);
    turn2_prompt.extend(varied_tokens(140, 0x2020_3030_4040_5050, c.vocab_size));
    assert_eq!(turn2_prompt.len(), 240);

    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &turn2_prompt, 4, salt);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &turn2_prompt, 4, salt);
    assert_eq!(
        cand_c2, 100,
        "Turn 2 must migrate live 100-token prefix with zero re-prefill"
    );
    assert_eq!(ref_c2, 100);
    assert!(
        cand.decoder.paged.is_none() && cand.decoder.ssd_kv.is_some(),
        "Turn 2 must drop LayerKVPool and activate SsdKvPool (zero double allocation)"
    );
    assert_eq!(cand.decoder.history.len(), 244);
    assert_eq!(cand_g2, ref_g2);
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 3 Turn 2 prefill logits");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d2[i],
            &ref_d2[i],
            &format!("Test 3 Turn 2 decode {i}"),
        );
    }

    // --- Turn 3: warm continuation ALREADY in SsdKvPool extending 244 -> 380 tokens ---
    let mut turn3_prompt = turn2_prompt.clone();
    turn3_prompt.extend_from_slice(&cand_g2);
    assert_eq!(turn3_prompt.len(), 244);
    turn3_prompt.extend(varied_tokens(136, 0x3030_4040_5050_6060, c.vocab_size));
    assert_eq!(turn3_prompt.len(), 380);

    let (ref_c3, ref_p3, ref_g3, ref_d3) = run_paged_turn(&mut reference, &turn3_prompt, 4, salt);
    let (cand_c3, cand_p3, cand_g3, cand_d3) = run_paged_turn(&mut cand, &turn3_prompt, 4, salt);
    assert_eq!(
        cand_c3, 244,
        "Turn 3 must resume warm 244-token SSD KV prefix"
    );
    assert_eq!(ref_c3, 244);
    assert!(cand.decoder.paged.is_none() && cand.decoder.ssd_kv.is_some());
    assert_eq!(cand.decoder.history.len(), 384);
    assert_eq!(cand_g3, ref_g3);
    assert_logits_bit_exact(&cand_p3, &ref_p3, "Test 3 Turn 3 prefill logits");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d3[i],
            &ref_d3[i],
            &format!("Test 3 Turn 3 decode {i}"),
        );
    }

    let stats = cand.decoder.ssd_kv.as_ref().unwrap().stats().clone();
    eprintln!("[Test 3] SsdKvStats after Turn 3: {stats:?}");
    assert!(
        stats.evictions > 0,
        "expected evictions > 0, got {:?}",
        stats
    );
    assert!(
        stats.ssd_reads > 0,
        "expected ssd_reads > 0, got {:?}",
        stats
    );

    // Verify `prefill_rows_at` caps window size to `hot_slots * 4 - (history % 4)`
    // so multi-window `paged_prefill` suffixes exceeding `hot_slots` blocks never
    // fail `prepare_write_blocks`.
    assert_eq!(cand.decoder.prefill_rows_at(384), 144);
    assert_eq!(cand.decoder.prefill_rows_at(385), 143);
    assert_eq!(cand.decoder.prefill_rows_at(387), 141);
    let mut turn3b_prompt = turn3_prompt.clone();
    turn3b_prompt.extend_from_slice(&cand_g3);
    assert_eq!(turn3b_prompt.len(), 384);
    turn3b_prompt.extend(varied_tokens(200, 0x6060_7070_8080_9090, c.vocab_size));
    assert_eq!(turn3b_prompt.len(), 584);
    let (cand_c3b, cand_p3b, _, _) = run_paged_turn(&mut cand, &turn3b_prompt, 0, salt);
    assert_eq!(cand_c3b, 384);
    assert_eq!(cand.decoder.history.len(), 584);
    assert!(
        cand_p3b
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .iter()
            .all(|v| v.is_finite()),
        "multi-window SSD KV suffix (> hot_slots * 4) must produce finite logits"
    );

    // --- Step 4: Over-limit rejection (> virtual_window_tokens = 1024) without corruption ---
    let over_limit = varied_tokens(1025, 0x7777_8888_9999_AAAA, c.vocab_size);
    let err = cand
        .prime_prefix_state(&over_limit, true, 32, &[], salt)
        .err()
        .expect("1025 tokens must exceed virtual_window_tokens = 1024");
    assert!(
        err.reason.contains("context_length_exceeded"),
        "expected context_length_exceeded error, got: {}",
        err.reason
    );
    assert!(
        cand.decoder.ssd_kv.is_some(),
        "over-limit rejection must not drop or corrupt active SsdKvPool"
    );
    assert_eq!(
        cand.decoder.history.len(),
        584,
        "over-limit rejection must preserve decoder history"
    );
    assert_eq!(
        cand.decoder.ssd_kv.as_ref().unwrap().request_tokens().len(),
        584,
        "over-limit rejection must preserve SsdKvPool recorded tokens"
    );

    // --- Step 5: Clean reset_caches restore back to LayerKVPool + fresh short turn ---
    cand.reset_caches(ResetScope::Command).unwrap();
    assert!(
        cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none(),
        "reset_caches(Command) must drop SsdKvPool and restore LayerKVPool"
    );
    assert_eq!(cand.ssd_kv_owner, None);

    cand.activate_paged_seq(2).unwrap();
    let short_prompt = varied_tokens(64, 0x4444_5555_6666_7777, c.vocab_size);
    let (cand_cs, cand_ps, cand_gs, cand_ds) = run_paged_turn(&mut cand, &short_prompt, 4, salt);
    assert_eq!(cand_cs, 0);
    assert!(
        cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none(),
        "fresh short turn after reset must run on restored LayerKVPool"
    );

    reference.reset_caches(ResetScope::Command).unwrap();
    reference.activate_paged_seq(2).unwrap();
    let (_, ref_ps, ref_gs, ref_ds) = run_paged_turn(&mut reference, &short_prompt, 4, salt);
    assert_eq!(cand_gs, ref_gs);
    assert_logits_bit_exact(&cand_ps, &ref_ps, "Test 3 post-reset short turn prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_ds[i],
            &ref_ds[i],
            &format!("Test 3 post-reset short turn decode {i}"),
        );
    }
}

fn make_chat_cmd(owner: &str, text: String, max_new_tokens: Option<i32>) -> ChatCmd {
    let message: ChatMessage =
        serde_json::from_value(serde_json::json!({"role": "user", "content": text})).unwrap();
    let (reply, _rx) = tokio::sync::oneshot::channel();
    ChatCmd::SessionStart {
        messages: vec![message],
        config: ChatConfig {
            cache_owner_id: Some(owner.to_string()),
            max_new_tokens,
            temperature: Some(0.0),
            ..Default::default()
        },
        reply,
        cancelled: Arc::new(AtomicBool::new(false)),
    }
}

/// Test 4: `Inner::turn_requires_exclusive_ssd_kv` and `HybridSchedulerState`
/// routing with `ssd_kv_plan = Some(...)`.
#[test]
fn ssd_kv_hybrid_scheduler_routes_long_prompt_exclusively() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();

    // Physical window = 32,768 tokens (1024 max blocks, only 16 blocks allocated initially),
    // virtual window = 262,144 tokens (256K).
    let physical_window = 32_768u32;
    let virtual_window = 262_144u32;
    let ssd_plan = make_ssd_plan(c, virtual_window, physical_window, 24);
    let inner = build_inner(
        dir,
        c,
        16,
        1024,
        physical_window,
        Some(ssd_plan),
        virtual_window as usize,
    );

    assert!(inner.supports_exclusive_ssd_kv());
    assert!(!inner.has_active_ssd_kv());

    // 1. Short prompt (<= physical - 8192) with max_new_tokens: None -> false.
    assert!(
        !inner.turn_requires_exclusive_ssd_kv(1, 1024, None),
        "short prompt with default max_new_tokens must stay on scheduled multi-lane path"
    );
    assert!(
        !inner.turn_requires_exclusive_ssd_kv(1, physical_window - 8_192, None),
        "prompt at exact physical - 8192 boundary must stay on scheduled path"
    );
    assert!(
        !inner.turn_requires_exclusive_ssd_kv(1, 1024, Some(4_096)),
        "short prompt + small max_new_tokens within physical window must stay scheduled"
    );

    // 2. Short prompt with explicit large max_new_tokens crossing physical -> true.
    assert!(
        inner.turn_requires_exclusive_ssd_kv(1, 1024, Some(32_000)),
        "short prompt + explicit max_new_tokens crossing physical must route exclusively"
    );

    // 3. Long prompt (> physical - 8192) -> true.
    assert!(
        inner.turn_requires_exclusive_ssd_kv(1, physical_window - 8_192 + 1, None),
        "prompt past physical - 8192 headroom must route exclusively"
    );
    assert!(
        inner.turn_requires_exclusive_ssd_kv(1, 40_000, None),
        "prompt exceeding physical window must route exclusively"
    );

    // Verify HybridSchedulerState routing directly.
    let mut state = HybridSchedulerState::new(inner).unwrap();
    let short_text = "t3 t4 t5 t6 t7 t8".to_string();
    let short_cmd_check = make_chat_cmd("owner-a", short_text.clone(), None);
    assert!(
        !state.chat_requires_barrier_for_test(&short_cmd_check),
        "short prompt without active SSD KV must not require barrier"
    );
    let short_cmd_schedule = make_chat_cmd("owner-a", short_text.clone(), None);
    assert!(
        state.park_prepared_in_held_for_test(short_cmd_schedule),
        "short prompt with max_new_tokens=None must be prepared on scheduled multi-lane path"
    );

    // Explicit large max_new_tokens crossing physical_window triggers FallbackExclusive.
    let large_gen_cmd = make_chat_cmd("owner-b", short_text.clone(), Some(40_000));
    assert!(
        !state.park_prepared_in_held_for_test(large_gen_cmd),
        "prompt with explicit max_new_tokens crossing physical must fall back to exclusive lane"
    );

    // 4. While decoder.ssd_kv.is_some(): has_active_ssd_kv() == true and chat_requires_barrier == true.
    let num_qsa_layers = full_attention_layers(c);
    state.inner.decoder.paged = None;
    state.inner.decoder.ssd_kv = Some(SsdKvPool::new(num_qsa_layers, 16, 1024).unwrap());
    assert!(state.inner.has_active_ssd_kv());
    assert!(
        state.inner.turn_requires_exclusive_ssd_kv(1, 16, None),
        "any prompt while SsdKvPool is active must route exclusively"
    );
    let barrier_cmd = make_chat_cmd("owner-c", short_text, None);
    assert!(
        state.chat_requires_barrier_for_test(&barrier_cmd),
        "chat_requires_barrier must return true while decoder.ssd_kv is active"
    );
}

/// Regression Test 5 (Codex Finding #1): A second owner arriving and aborting
/// before acquiring `SsdKvPool` (e.g. over-context rejection ->
/// `abort_paged_turn`) must NEVER tear down the current owner's warm
/// `SsdKvPool` or parked recurrent state. When owner A returns, it resumes
/// warm at its exact frontier with zero re-prefill and bit-exact logits.
#[test]
fn ssd_kv_failed_second_owner_abort_preserves_first_owner_warm_pool() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 101u64;
    let salt_b = 202u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;

    // Owner A (seq 1) runs a spilled turn (240 tokens > physical 185) + 4 decode steps.
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let a_turn1 = varied_tokens(240, 0x1357_2468_ABCD_EF01, c.vocab_size);
    let (ref_c1, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &a_turn1, 4, salt_a);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &a_turn1, 4, salt_a);
    assert_eq!(cand_c1, 0);
    assert_eq!(ref_c1, 0);
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    let a_frontier = a_turn1.len() + cand_g1.len();
    assert_eq!(cand.decoder.history.len(), a_frontier);
    assert_eq!(cand_g1, ref_g1);
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 5 owner A turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d1[i],
            &ref_d1[i],
            &format!("Test 5 owner A turn 1 decode {i}"),
        );
    }

    // Owner B (seq 2) arrives (parking owner A in `cand.rows[1]`), fails
    // `prime_prefix_state` with an over-context prompt, and calls `abort_paged_turn`.
    cand.activate_paged_seq(2).unwrap();
    assert_eq!(cand.active_seq, Some(2));
    assert!(cand.rows.contains_key(&1));
    let over_limit = varied_tokens(1025, 0xBEEF_CAFE_1234_5678, c.vocab_size);
    let err = cand
        .prime_prefix_state(&over_limit, true, 32, &[], salt_b)
        .err()
        .expect("1025-token prompt must exceed virtual_window_tokens = 1024");
    assert!(
        err.reason.contains("context_length_exceeded"),
        "expected context_length_exceeded, got: {}",
        err.reason
    );
    cand.abort_paged_turn();

    // Owner A's warm `SsdKvPool`, ownership tuple, and parked recurrent row must survive intact.
    assert!(
        cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none(),
        "non-owner abort must preserve owner A's active SsdKvPool"
    );
    assert_eq!(
        cand.ssd_kv_owner,
        Some((1, salt_a)),
        "non-owner abort must preserve ssd_kv_owner"
    );
    assert!(
        cand.rows.contains_key(&1),
        "non-owner abort must preserve owner A's parked recurrent state"
    );
    assert_eq!(
        cand.active_seq, None,
        "non-owner abort must clear the aborted non-owner's active_seq"
    );

    // Owner A returns with a continuation prompt: warm hit at `a_frontier`, zero re-prefill, bit-exact!
    cand.activate_paged_seq(1).unwrap();
    let mut a_turn2 = a_turn1.clone();
    a_turn2.extend_from_slice(&cand_g1);
    assert_eq!(a_turn2.len(), a_frontier);
    a_turn2.extend(varied_tokens(80, 0xCAFE_BABE_9876_5432, c.vocab_size));

    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &a_turn2, 4, salt_a);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &a_turn2, 4, salt_a);
    assert_eq!(
        cand_c2, a_frontier,
        "owner A must resume warm at exact frontier with zero re-prefill"
    );
    assert_eq!(ref_c2, a_frontier);
    assert_eq!(cand_g2, ref_g2);
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 5 owner A turn 2 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d2[i],
            &ref_d2[i],
            &format!("Test 5 owner A turn 2 decode {i}"),
        );
    }
}

/// Regression Test 6 (Codex Finding #4): If a `LayerKVPool` restore after
/// `SsdKvPool` teardown fails (`paged_restore_pending == true`, both pools
/// `None`), turns MUST refuse to fall through to flat KV, `execution_plan`
/// stays paged, and once pool restoration succeeds (`reset_caches` or
/// `prime_prefix_state`), normal paged turns resume bit-exact.
#[test]
fn ssd_kv_failed_restore_blocks_flat_kv_fallback_and_recovers_on_retry() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt = 77u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;

    // Simulate a failed paged-pool restore after SSD KV teardown.
    let saved_pool = cand.memory_plan.pool.take();
    assert!(saved_pool.is_some());
    cand.decoder.paged = None;
    cand.decoder.ssd_kv = None;
    cand.paged_restore_pending = true;

    assert!(
        cand.has_kv_pool(),
        "has_kv_pool must stay true while paged_restore_pending"
    );
    assert!(
        cand.execution_plan().paged_attention.is_some(),
        "execution_plan must not silently fall back to flat KV while paged_restore_pending"
    );
    assert!(
        cand.has_active_ssd_kv(),
        "scheduler must route through exclusive barrier while paged_restore_pending"
    );
    assert!(
        cand.turn_requires_exclusive_ssd_kv(1, 32, None),
        "turn_requires_exclusive_ssd_kv must force exclusive recovery while paged_restore_pending"
    );

    let short_prompt = varied_tokens(64, 0x1234_ABCD_5678_EF01, c.vocab_size);
    cand.activate_paged_seq(1).unwrap();
    let err = cand
        .prime_prefix_state(&short_prompt, true, 32, &[], salt)
        .err()
        .expect("prime_prefix_state must fail instead of falling through to flat KV");
    assert!(
        err.reason.contains("failed to restore paged pool"),
        "expected paged restore error, got: {}",
        err.reason
    );
    assert!(cand.paged_restore_pending);
    assert!(cand.decoder.paged.is_none());

    let reset_err = cand
        .reset_caches(ResetScope::Command)
        .expect_err("reset_caches must report restore failure while pool plan is missing");
    assert!(
        reset_err.reason.contains("failed to restore paged pool"),
        "expected paged restore error on reset_caches, got: {}",
        reset_err.reason
    );
    assert!(cand.paged_restore_pending);

    // Restore `memory_plan.pool`: `reset_caches(ResetScope::Command)` recovers `LayerKVPool`.
    cand.memory_plan.pool = saved_pool;
    cand.reset_caches(ResetScope::Command).unwrap();
    assert!(!cand.paged_restore_pending);
    assert!(cand.decoder.paged.is_some());
    assert!(cand.decoder.ssd_kv.is_none());
    assert!(!cand.has_active_ssd_kv());

    // Also verify automatic recovery directly on `prime_prefix_state` retry,
    // followed by a full bit-exact short turn on the restored `LayerKVPool`.
    cand.decoder.paged = None;
    cand.paged_restore_pending = true;
    cand.activate_paged_seq(2).unwrap();
    let (cand_c, cand_p, cand_g, cand_d) = run_paged_turn(&mut cand, &short_prompt, 4, salt);
    assert_eq!(cand_c, 0);
    assert!(!cand.paged_restore_pending);
    assert!(cand.decoder.paged.is_some());
    assert!(cand.decoder.ssd_kv.is_none());

    reference.activate_paged_seq(2).unwrap();
    let (_, ref_p, ref_g, ref_d) = run_paged_turn(&mut reference, &short_prompt, 4, salt);
    assert_eq!(cand_g, ref_g);
    assert_logits_bit_exact(&cand_p, &ref_p, "Test 6 post-recovery short turn prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d[i],
            &ref_d[i],
            &format!("Test 6 post-recovery short turn decode {i}"),
        );
    }
}

struct EnvVarGuard {
    key: &'static str,
    prev: Option<std::ffi::OsString>,
}

impl EnvVarGuard {
    fn set(key: &'static str, value: impl AsRef<std::ffi::OsStr>) -> Self {
        let prev = std::env::var_os(key);
        // SAFETY: `ssd_kv_tests` runs with `--test-threads=1` and restores on Drop.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, prev }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: `ssd_kv_tests` runs with `--test-threads=1`.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

/// Regression Test 7 (Codex Round 2 Finding #2): Swap-file/worker preflight AND
/// pre-drop live-ceiling checks MUST fail BEFORE releasing live requests,
/// resetting `prefix_states`, evicting parked peers, or dropping `LayerKVPool`.
/// Peer A's live block table, parked recurrent row, published prefix state, and
/// warm continuation must survive intact and match reference logits bit-exact.
#[test]
fn ssd_kv_preflight_failure_preserves_live_paged_peer_state() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 301u64;
    let salt_b = 302u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    cand.prefix_states.open = vec![1, 2];
    let own_pool_bytes = cand
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .pool_allocated_bytes()
        .unwrap();
    cand._pool_guard = Some(mlx_core::cache_limit::coordinator().register_pool(own_pool_bytes));

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;
    reference.prefix_states.open = vec![1, 2];

    // Peer A (seq 1) runs a short turn on LayerKVPool with an assistant-open
    // marker at offset 70 so a prefix_state is published at row 64.
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let mut peer_a_turn1 = varied_tokens(96, 0x3131_4242_5353_6464, c.vocab_size);
    peer_a_turn1[70] = 1;
    peer_a_turn1[71] = 2;

    let (_, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &peer_a_turn1, 4, salt_a);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &peer_a_turn1, 4, salt_a);
    assert_eq!(cand_c1, 0);
    assert_eq!(cand_g1, ref_g1);
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 7 Peer A Turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d1[i],
            &ref_d1[i],
            &format!("Test 7 Peer A Turn 1 decode {i}"),
        );
    }
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    assert!(
        cand.decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "Peer A must hold a live block table in LayerKVPool"
    );
    let prefix_entries_before = cand.prefix_states.store.bytes().entries;
    assert!(
        prefix_entries_before > 0,
        "Peer A Turn 1 must publish at least one prefix_state entry"
    );

    let peer_b_long = varied_tokens(240, 0x7171_8282_9393_A4A4, c.vocab_size);

    // (a) Unwritable `MLX_QWEN4_SSD_KV_DIR` (regular file blocks `create_dir_all` even as root).
    let temp = TempDir::new("qwen4-ssd-kv-preflight-unwritable");
    let blocker_file = temp.path().join("not-a-directory");
    std::fs::write(&blocker_file, b"blocker").unwrap();
    {
        let _env = EnvVarGuard::set("MLX_QWEN4_SSD_KV_DIR", &blocker_file);
        cand.activate_paged_seq(2).unwrap();
        assert!(cand.rows.contains_key(&1), "Peer A must be parked in rows");
        let err = cand
            .prime_prefix_state(&peer_b_long, true, 32, &[], salt_b)
            .err()
            .expect("unwritable swap directory must fail SSD KV preflight");
        assert!(
            err.reason.contains("SwapFile::create"),
            "expected SwapFile::create error, got: {}",
            err.reason
        );
        cand.abort_paged_turn();
    }

    assert!(
        cand.decoder.paged.is_some()
            && cand.decoder.ssd_kv.is_none()
            && !cand.paged_restore_pending,
        "(a) preflight failure must leave LayerKVPool installed"
    );
    assert!(
        cand.decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "(a) preflight failure must preserve Peer A's live block table"
    );
    assert!(
        cand.rows.contains_key(&1),
        "(a) preflight failure must preserve Peer A's parked recurrent row"
    );
    assert_eq!(
        cand.prefix_states.store.bytes().entries,
        prefix_entries_before,
        "(a) preflight failure must not reset prefix_states"
    );

    // (b) Sibling memory pressure pushing projected post-swap bytes over `ceiling_bytes()`.
    let live = memory::live_memory().expect("Metal live_memory must be readable");
    let expected_ssd_bytes = ssd_plan.index_bytes.saturating_add(
        (ssd_plan.num_layers as u64)
            .saturating_mul(u64::from(ssd_plan.hot_slots_per_layer))
            .saturating_mul(SSD_KV_RECORD_BYTES as u64),
    );
    // `ceiling_bytes() == hard_budget_bytes - 768 MiB` (256 MiB pipeline + 512 MiB runtime).
    let reserves = 768u64 << 20;
    let target_ceiling = live
        .active_bytes
        .saturating_add(expected_ssd_bytes)
        .saturating_add(128 << 20);
    cand.memory_plan.hard_budget_bytes = target_ceiling.saturating_add(reserves);
    assert_eq!(cand.memory_plan.ceiling_bytes(), target_ceiling);

    {
        let _sibling = mlx_core::cache_limit::coordinator().register_pool(256 << 20);
        cand.activate_paged_seq(2).unwrap();
        let err = cand
            .prime_prefix_state(&peer_b_long, true, 32, &[], salt_b)
            .err()
            .expect("sibling pool pressure must decline SSD KV activation before drop");
        assert!(
            err.reason.contains("exceeds memory ceiling"),
            "expected ceiling refusal error, got: {}",
            err.reason
        );
        cand.abort_paged_turn();
    }

    assert!(
        cand.decoder.paged.is_some()
            && cand.decoder.ssd_kv.is_none()
            && !cand.paged_restore_pending,
        "(b) headroom refusal must leave LayerKVPool installed"
    );
    assert!(
        cand.decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_some(),
        "(b) headroom refusal must preserve Peer A's live block table"
    );
    assert!(
        cand.rows.contains_key(&1),
        "(b) headroom refusal must preserve Peer A's parked recurrent row"
    );
    assert_eq!(
        cand.prefix_states.store.bytes().entries,
        prefix_entries_before,
        "(b) headroom refusal must not reset prefix_states"
    );

    // Peer A resumes warm on LayerKVPool with zero re-prefill and bit-exact logits.
    cand.activate_paged_seq(1).unwrap();
    let mut peer_a_turn2 = peer_a_turn1.clone();
    peer_a_turn2.extend_from_slice(&cand_g1);
    let peer_a_frontier = peer_a_turn2.len();
    assert_eq!(peer_a_frontier, 100);
    peer_a_turn2.extend(varied_tokens(40, 0xA1A1_B2B2_C3C3_D4D4, c.vocab_size));

    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &peer_a_turn2, 4, salt_a);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &peer_a_turn2, 4, salt_a);
    assert_eq!(
        cand_c2, peer_a_frontier,
        "Peer A must still hit warm live prefix after both rejected Peer B activations"
    );
    assert_eq!(ref_c2, peer_a_frontier);
    assert_eq!(cand_g2, ref_g2);
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 7 Peer A Turn 2 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d2[i],
            &ref_d2[i],
            &format!("Test 7 Peer A Turn 2 decode {i}"),
        );
    }
}

/// Regression Test 8 (Codex Round 2 Finding #3): A late async write-behind
/// failure after turn finalization must NEVER strand a dead `SsdKvPool` under
/// the old owner:
/// - Owner B handoff tears down the broken pool, creates a fresh healthy
///   `SsdKvPool`, takes ownership, and completes bit-exact.
/// - Direct Owner A warm reuse (`activate_ssd_kv(..., true)`) rejects and tears
///   down the dead pool cleanly so subsequent turns recover.
/// - Owner A's `prime_prefix_state` warm continuation rejects warm reuse of the
///   broken pool, rebuilds a fresh healthy `SsdKvPool`, and completes bit-exact.
/// - Broken-pool handoff when disk is also unwritable still tears down the dead
///   pool and restores `LayerKVPool` instead of stranding the broken pool.
#[test]
fn ssd_kv_late_write_error_recovers_on_handoff_without_stranding_pool() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 401u64;
    let salt_b = 402u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;

    // 1. Owner A runs a spilled turn (activates SsdKvPool and keeps it warm).
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let prompt_a = varied_tokens(240, 0x1122_3344_5566_7788, c.vocab_size);
    let (_, ref_pa, ref_ga, ref_da) = run_paged_turn(&mut reference, &prompt_a, 4, salt_a);
    let (cand_ca, cand_pa, cand_ga, cand_da) = run_paged_turn(&mut cand, &prompt_a, 4, salt_a);
    assert_eq!(cand_ca, 0);
    assert_eq!(cand_ga, ref_ga);
    assert_logits_bit_exact(&cand_pa, &ref_pa, "Test 8 Owner A turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_da[i],
            &ref_da[i],
            &format!("Test 8 Owner A turn 1 decode {i}"),
        );
    }
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));

    // Inject late async write-behind failure after Owner A finalized cleanly.
    cand.decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .inject_writer_error_for_test("injected ENOSPC");
    assert!(
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .check_writer_health()
            .is_err()
    );

    // 2. Owner B handoff: `ssd_kv.reset()` hits the sticky error, tears down
    // the dead pool, creates a brand-new healthy `SsdKvPool`, and completes bit-exact.
    cand.activate_paged_seq(2).unwrap();
    reference.activate_paged_seq(2).unwrap();
    let prompt_b = varied_tokens(240, 0x8877_6655_4433_2211, c.vocab_size);
    let (_, ref_pb, ref_gb, ref_db) = run_paged_turn(&mut reference, &prompt_b, 4, salt_b);
    let (cand_cb, cand_pb, cand_gb, cand_db) = run_paged_turn(&mut cand, &prompt_b, 4, salt_b);
    assert_eq!(cand_cb, 0);
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());
    assert!(
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .check_writer_health()
            .is_ok(),
        "handoff must replace dead pool with a fresh healthy SsdKvPool"
    );
    assert_eq!(cand.ssd_kv_owner, Some((2, salt_b)));
    assert!(
        !cand.rows.contains_key(&1),
        "handoff recovery must release old owner A's stale parked recurrent state"
    );
    assert_eq!(cand_gb, ref_gb);
    assert_logits_bit_exact(&cand_pb, &ref_pb, "Test 8 Owner B handoff prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_db[i],
            &ref_db[i],
            &format!("Test 8 Owner B handoff decode {i}"),
        );
    }

    // 3. Direct Owner B warm reuse (`activate_ssd_kv(..., true)`) after a late
    // write error must fail AND tear down the broken pool (never strand it).
    cand.decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .inject_writer_error_for_test("injected ENOSPC warm-reuse");
    let warm_err = cand
        .activate_ssd_kv(2, salt_b, true)
        .expect_err("warm reuse on unhealthy writer must fail");
    assert!(
        warm_err.reason.contains("injected ENOSPC warm-reuse"),
        "expected injected writer error, got: {}",
        warm_err.reason
    );
    assert!(
        cand.decoder.ssd_kv.is_none()
            && cand.ssd_kv_owner.is_none()
            && cand.decoder.paged.is_some()
            && !cand.paged_restore_pending,
        "failed warm reuse must tear down the dead pool and restore LayerKVPool"
    );

    // 4. Subsequent retry succeeds, then another late write error before Owner B's
    // `prime_prefix_state` warm continuation rejects warm reuse (`cached == 0`),
    // rebuilds a fresh healthy `SsdKvPool`, and matches reference bit-exact.
    let (cand_cb2, cand_pb2, cand_gb2, _) = run_paged_turn(&mut cand, &prompt_b, 4, salt_b);
    assert_eq!(cand_cb2, 0);
    assert_eq!(cand_gb2, ref_gb);
    assert_logits_bit_exact(&cand_pb2, &ref_pb, "Test 8 Owner B retry prefill");
    assert!(cand.decoder.ssd_kv.is_some());

    cand.decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .inject_writer_error_for_test("injected ENOSPC continuation");
    let mut prompt_b_cont = prompt_b.clone();
    prompt_b_cont.extend_from_slice(&cand_gb2);
    prompt_b_cont.extend(varied_tokens(56, 0xCAFE_0123_4567_89AB, c.vocab_size));

    // Compare against a fresh cold prefill on `reference` (since `cand` rejects
    // warm reuse and cold-prefills `prompt_b_cont`, avoiding the 4 prior AR
    // decode GEMV rows that a warm `reference` would retain).
    reference.activate_paged_seq(4).unwrap();
    let (ref_cbc, ref_pbc, ref_gbc, ref_dbc) =
        run_paged_turn(&mut reference, &prompt_b_cont, 4, salt_b);
    assert_eq!(ref_cbc, 0);
    let (cand_cbc, cand_pbc, cand_gbc, cand_dbc) =
        run_paged_turn(&mut cand, &prompt_b_cont, 4, salt_b);
    assert_eq!(
        cand_cbc, 0,
        "warm continuation on an unhealthy writer must reject warm reuse and rebuild cold"
    );
    assert!(cand.decoder.ssd_kv.is_some());
    assert!(
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .check_writer_health()
            .is_ok()
    );
    assert_eq!(cand_gbc, ref_gbc);
    assert_logits_bit_exact(
        &cand_pbc,
        &ref_pbc,
        "Test 8 Owner B post-error cold recovery prefill",
    );
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_dbc[i],
            &ref_dbc[i],
            &format!("Test 8 Owner B post-error cold recovery decode {i}"),
        );
    }

    // 5. `finalize_paged_turn` with `reuse = true` must also catch an
    // already-failed writer and immediately tear down the dead pool instead of
    // keeping it warm.
    cand.decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .inject_writer_error_for_test("injected ENOSPC finalize");
    cand.finalize_paged_turn(true, salt_b);
    assert!(
        cand.decoder.ssd_kv.is_none()
            && cand.ssd_kv_owner.is_none()
            && cand.decoder.paged.is_some()
            && !cand.paged_restore_pending,
        "finalize_paged_turn must tear down an unhealthy SsdKvPool and restore LayerKVPool"
    );

    // 6. Broken-pool handoff when swap dir is ALSO unwritable must still drop
    // the dead pool (never strand it under the old owner) and restore LayerKVPool.
    cand.activate_paged_seq(2).unwrap();
    let _ = run_paged_turn(&mut cand, &prompt_b, 2, salt_b);
    assert!(cand.decoder.ssd_kv.is_some());
    cand.decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .inject_writer_error_for_test("injected ENOSPC unwritable");
    let temp = TempDir::new("qwen4-ssd-kv-broken-unwritable");
    let blocker_file = temp.path().join("not-a-directory");
    std::fs::write(&blocker_file, b"blocker").unwrap();
    {
        let _env = EnvVarGuard::set("MLX_QWEN4_SSD_KV_DIR", &blocker_file);
        cand.activate_paged_seq(3).unwrap();
        let err = cand
            .prime_prefix_state(&prompt_a, true, 32, &[], salt_a)
            .err()
            .expect("recreating SsdKvPool in unwritable dir must fail");
        assert!(
            err.reason.contains("SwapFile::create"),
            "expected SwapFile::create error, got: {}",
            err.reason
        );
    }
    assert!(
        cand.decoder.ssd_kv.is_none() && cand.ssd_kv_owner.is_none(),
        "dead SsdKvPool must never remain stranded after failed recovery"
    );
    assert!(
        cand.decoder.paged.is_some() && !cand.paged_restore_pending,
        "LayerKVPool must be restored cleanly when fresh SsdKvPool preflight fails"
    );
}

/// Regression Test 9 (Codex Round 2 Finding #4): `restore_paged_pool_locked`
/// must enforce live headroom against `memory_plan.ceiling_bytes()` before
/// recreating `LayerKVPool`, keep `paged_restore_pending == true` (blocking
/// flat-KV fallback) while sibling pressure persists, and restore cleanly to
/// bit-exact paged execution once the sibling pool releases.
#[test]
fn ssd_kv_paged_restore_respects_live_ceiling_and_recovers_after_sibling_release() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt = 501u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    let initial_pool_bytes = cand
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .pool_allocated_bytes()
        .unwrap();
    cand._pool_guard = Some(mlx_core::cache_limit::coordinator().register_pool(initial_pool_bytes));

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;

    // Activate SsdKvPool on a long turn (240 tokens > physical 185).
    cand.activate_paged_seq(1).unwrap();
    let long_prompt = varied_tokens(240, 0x5151_6262_7373_8484, c.vocab_size);
    let _ = run_paged_turn(&mut cand, &long_prompt, 4, salt);
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());

    // Set a finite `hard_budget_bytes` so `ceiling_bytes()` leaves enough room
    // for `active_bytes + runway_bytes`, then register a sibling pool guard
    // leaving strictly less headroom than `runway_blocks * bytes_per_block + RESTORE_STAGING_BYTES`.
    let pool_plan = cand.memory_plan.pool.unwrap();
    let runway_bytes = u64::from(pool_plan.runway_blocks)
        .saturating_mul(pool_plan.bytes_per_block)
        .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES);
    let live = memory::live_memory().expect("Metal live_memory must be readable");
    let reserves = 768u64 << 20;
    let target_ceiling = live
        .active_bytes
        .saturating_add(runway_bytes)
        .saturating_add(128 << 20);
    cand.memory_plan.hard_budget_bytes = target_ceiling.saturating_add(reserves);
    assert_eq!(cand.memory_plan.ceiling_bytes(), target_ceiling);

    let sibling_guard = mlx_core::cache_limit::coordinator().register_pool(256 << 20);

    let restore_err = cand
        .deactivate_ssd_kv_and_restore_paged()
        .expect_err("restore_paged_pool_locked must decline when sibling pool exceeds ceiling");
    assert!(
        restore_err
            .reason
            .contains("Qwen4 paged KV pool restore declined"),
        "expected paged restore ceiling error, got: {}",
        restore_err.reason
    );
    assert!(cand.decoder.ssd_kv.is_none());
    assert!(cand.decoder.paged.is_none());
    assert!(cand.paged_restore_pending);
    assert_eq!(cand.ssd_kv_owner, None);
    assert!(
        cand.has_kv_pool() && cand.execution_plan().paged_attention.is_some(),
        "flat-KV fallback must stay blocked while paged_restore_pending"
    );

    // Subsequent turn while sibling guard is still held must refuse flat-KV fallback.
    let short_prompt = varied_tokens(64, 0x9191_A2A2_B3B3_C4C4, c.vocab_size);
    cand.activate_paged_seq(2).unwrap();
    let turn_err = cand
        .prime_prefix_state(&short_prompt, true, 32, &[], salt)
        .err()
        .expect("subsequent turn must refuse while sibling pressure blocks paged restore");
    assert!(
        turn_err.reason.contains("failed to restore paged pool"),
        "expected paged restore refusal on turn, got: {}",
        turn_err.reason
    );
    assert!(cand.paged_restore_pending && cand.decoder.paged.is_none());

    // Release sibling pressure -> `reset_caches(Command)` restores LayerKVPool
    // cleanly and the next short turn matches reference logits bit-exact!
    drop(sibling_guard);
    cand.reset_caches(ResetScope::Command).unwrap();
    assert!(!cand.paged_restore_pending);
    assert!(cand.decoder.paged.is_some());
    assert!(cand.decoder.ssd_kv.is_none());

    cand.activate_paged_seq(2).unwrap();
    reference.activate_paged_seq(2).unwrap();
    let (cand_c, cand_p, cand_g, cand_d) = run_paged_turn(&mut cand, &short_prompt, 4, salt);
    let (_, ref_p, ref_g, ref_d) = run_paged_turn(&mut reference, &short_prompt, 4, salt);
    assert_eq!(cand_c, 0);
    assert_eq!(cand_g, ref_g);
    assert_logits_bit_exact(&cand_p, &ref_p, "Test 9 post-recovery short turn prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d[i],
            &ref_d[i],
            &format!("Test 9 post-recovery short turn decode {i}"),
        );
    }
}

/// Regression Test 10 (Codex Round 3 Finding #1): `SwapFile::create` MUST check
/// free disk space on the swap volume before `activate_ssd_kv` drops
/// `LayerKVPool`, resets `prefix_states`, or evicts parked peers. When the swap
/// directory is writable (file open succeeds) but lacks enough free space for
/// the swap file, both cold Peer B activation and live Peer A migration fail
/// cleanly, leaving Peer A's live warm continuation bit-exact.
#[test]
fn ssd_kv_disk_space_preflight_failure_preserves_live_peer() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 601u64;
    let salt_b = 602u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    cand.prefix_states.open = vec![1, 2];

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;
    reference.prefix_states.open = vec![1, 2];

    // Warm up Peer A (seq 1) in `LayerKVPool` with a published prefix state.
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let mut peer_a_turn1 = varied_tokens(96, 0x6161_7272_8383_9494, c.vocab_size);
    peer_a_turn1[70] = 1;
    peer_a_turn1[71] = 2;

    let (_, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &peer_a_turn1, 4, salt_a);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &peer_a_turn1, 4, salt_a);
    assert_eq!(cand_c1, 0);
    assert_eq!(cand_g1, ref_g1);
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 10 Peer A Turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d1[i],
            &ref_d1[i],
            &format!("Test 10 Peer A Turn 1 decode {i}"),
        );
    }
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    let prefix_entries_before = cand.prefix_states.store.bytes().entries;
    assert!(prefix_entries_before > 0);

    // Park Peer A by activating Peer B, then hold a 1024-byte free-space
    // override on the real writable temp directory so `OpenOptions::create_new`
    // succeeds and the `fstatvfs` preflight rejects activation before teardown.
    cand.activate_paged_seq(2).unwrap();
    assert!(cand.rows.contains_key(&1), "Peer A must be parked in rows");
    {
        let _space = scoped_swap_free_space_override(Some(1024));
        let err = cand
            .activate_ssd_kv(2, salt_b, false)
            .expect_err("Peer B cold activate_ssd_kv must fail when swap volume lacks free space");
        assert!(
            err.reason.contains("insufficient free disk space"),
            "expected insufficient free disk space error, got: {}",
            err.reason
        );
        assert!(
            cand.decoder.paged.is_some()
                && cand.decoder.ssd_kv.is_none()
                && !cand.paged_restore_pending
        );
        assert!(cand.rows.contains_key(&1));
        assert!(
            cand.decoder
                .paged
                .as_ref()
                .unwrap()
                .block_table_for(1)
                .is_some(),
            "Peer A live block table must survive failed Peer B disk-space preflight"
        );
        assert_eq!(
            cand.prefix_states.store.bytes().entries,
            prefix_entries_before,
            "prefix_states must survive failed disk-space preflight"
        );

        // Also verify the live-migration staging path (`preserve_live_prefix = true`)
        // fails cleanly on free-space preflight without disturbing Peer A.
        cand.activate_paged_seq(1).unwrap();
        let mig_err = cand
            .activate_ssd_kv(1, salt_a, true)
            .expect_err("Peer A live migration must fail when swap volume lacks free space");
        assert!(
            mig_err.reason.contains("insufficient free disk space"),
            "expected insufficient free disk space error on migration, got: {}",
            mig_err.reason
        );
    }

    assert!(
        cand.decoder.paged.is_some()
            && cand.decoder.ssd_kv.is_none()
            && !cand.paged_restore_pending
    );
    assert!(
        cand.decoder
            .paged
            .as_ref()
            .unwrap()
            .block_table_for(1)
            .is_some()
    );
    assert_eq!(
        cand.prefix_states.store.bytes().entries,
        prefix_entries_before
    );

    // Peer A resumes warm on `LayerKVPool` with zero re-prefill and bit-exact logits.
    let mut peer_a_turn2 = peer_a_turn1.clone();
    peer_a_turn2.extend_from_slice(&cand_g1);
    let peer_a_frontier = peer_a_turn2.len();
    assert_eq!(peer_a_frontier, 100);
    peer_a_turn2.extend(varied_tokens(40, 0xB1B1_C2C2_D3D3_E4E4, c.vocab_size));

    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &peer_a_turn2, 4, salt_a);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &peer_a_turn2, 4, salt_a);
    assert_eq!(
        cand_c2, peer_a_frontier,
        "Peer A must still hit warm live prefix after disk-space preflight rejection"
    );
    assert_eq!(ref_c2, peer_a_frontier);
    assert_eq!(cand_g2, ref_g2);
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 10 Peer A Turn 2 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d2[i],
            &ref_d2[i],
            &format!("Test 10 Peer A Turn 2 decode {i}"),
        );
    }
}

/// Regression Test 11 (Codex Round 3 Finding #4): Cancellation before migration
/// staging, mid-staging inside `SsdKvStaging::extract_from_paged_cancellable`,
/// and right after acquiring `pool_growth_lock()` MUST abort `activate_ssd_kv`
/// cleanly BEFORE releasing live requests, resetting `prefix_states`, evicting
/// parked Peer A, or dropping `LayerKVPool`. Both Owner B and parked Peer A
/// must subsequently resume warm in `LayerKVPool` and match reference bit-exact.
#[test]
fn ssd_kv_migration_cancellation_preserves_owner_and_peer_state() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 701u64;
    let salt_b = 702u64;

    // 10 physical 32-token blocks (320 tokens) lets Peer A and Owner B both
    // retain live block tables + run warm continuations simultaneously.
    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 10, 10, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    cand.prefix_states.open = vec![1, 2];

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;
    reference.prefix_states.open = vec![1, 2];

    // 1. Warm up Peer A (seq 1): 64 prompt + 4 decode = 68 tokens (3 pages).
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let mut peer_a_turn1 = varied_tokens(64, 0x1A1A_2B2B_3C3C_4D4D, c.vocab_size);
    peer_a_turn1[38] = 1;
    peer_a_turn1[39] = 2;

    let (_, ref_pa1, ref_ga1, ref_da1) = run_paged_turn(&mut reference, &peer_a_turn1, 4, salt_a);
    let (cand_ca1, cand_pa1, cand_ga1, cand_da1) =
        run_paged_turn(&mut cand, &peer_a_turn1, 4, salt_a);
    assert_eq!(cand_ca1, 0);
    assert_eq!(cand_ga1, ref_ga1);
    assert_logits_bit_exact(&cand_pa1, &ref_pa1, "Test 11 Peer A Turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_da1[i],
            &ref_da1[i],
            &format!("Test 11 Peer A Turn 1 decode {i}"),
        );
    }

    // 2. Warm up Owner B (seq 2): 64 prompt + 4 decode = 68 tokens (3 pages),
    // parking Peer A in `cand.rows[&1]`.
    cand.activate_paged_seq(2).unwrap();
    reference.activate_paged_seq(2).unwrap();
    let owner_b_turn1 = varied_tokens(64, 0x5E5E_6F6F_7070_8181, c.vocab_size);

    let (_, ref_pb1, ref_gb1, ref_db1) = run_paged_turn(&mut reference, &owner_b_turn1, 4, salt_b);
    let (cand_cb1, cand_pb1, cand_gb1, cand_db1) =
        run_paged_turn(&mut cand, &owner_b_turn1, 4, salt_b);
    assert_eq!(cand_cb1, 0);
    assert_eq!(cand_gb1, ref_gb1);
    assert_logits_bit_exact(&cand_pb1, &ref_pb1, "Test 11 Owner B Turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_db1[i],
            &ref_db1[i],
            &format!("Test 11 Owner B Turn 1 decode {i}"),
        );
    }
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    assert!(cand.rows.contains_key(&1), "Peer A must remain parked");
    let prefix_entries_before = cand.prefix_states.store.bytes().entries;
    assert!(prefix_entries_before > 0);

    let assert_state_intact = |inner: &Inner, label: &str| {
        assert!(
            inner.decoder.paged.is_some()
                && inner.decoder.ssd_kv.is_none()
                && !inner.paged_restore_pending,
            "{label}: LayerKVPool must remain installed and SsdKvPool inactive"
        );
        let adapter = inner.decoder.paged.as_ref().unwrap();
        assert!(
            adapter.block_table_for(1).is_some(),
            "{label}: Peer A live block table must remain intact"
        );
        assert!(
            adapter.block_table_for(2).is_some(),
            "{label}: Owner B live block table must remain intact"
        );
        assert!(
            inner.rows.contains_key(&1),
            "{label}: Peer A parked recurrent row must remain intact"
        );
        assert_eq!(
            inner.decoder.history.len(),
            68,
            "{label}: Owner B history must remain intact"
        );
        assert_eq!(
            inner.prefix_states.store.bytes().entries,
            prefix_entries_before,
            "{label}: prefix_states must not be reset"
        );
    };

    let cancel_flag = Arc::new(AtomicBool::new(false));
    cand.decoder.cancelled = Some(Arc::clone(&cancel_flag));

    // (a) Pre-cancelled before entering `activate_ssd_kv`.
    cancel_flag.store(true, Ordering::Relaxed);
    let err_pre = cand
        .activate_ssd_kv(2, salt_b, true)
        .expect_err("pre-cancelled activate_ssd_kv must return cancellation error");
    assert!(
        err_pre.reason.contains("cancelled"),
        "expected cancellation error, got: {}",
        err_pre.reason
    );
    assert_state_intact(&cand, "(a) pre-cancelled");

    // (b) Cancelled mid-staging inside `extract_from_paged_cancellable`:
    // check #1 = activate_ssd_kv entry, #2 = pre-SwapFile, #3 = layer 0 start
    // (trips flag -> layer 0 stages -> #4 at layer 1 start returns Err!).
    cancel_flag.store(false, Ordering::Relaxed);
    {
        let _trip = decoder::trip_cancel_after_checks(3);
        let err_mid = cand
            .activate_ssd_kv(2, salt_b, true)
            .expect_err("mid-staging cancellation must abort activate_ssd_kv");
        assert!(
            err_mid.reason.contains("cancelled"),
            "expected mid-staging cancellation error, got: {}",
            err_mid.reason
        );
        assert!(
            cancel_flag.load(Ordering::Relaxed),
            "mid-staging trip_cancel_after_checks(3) must have tripped cancel_flag"
        );
    }
    assert_state_intact(&cand, "(b) mid-staging");

    // (c) Cancelled after staging finishes and right after acquiring
    // `pool_growth_lock()` (before dropping `LayerKVPool` or evicting Peer A):
    // checks #1..#4 pass (#4 at layer 1 start trips flag -> staging + worker
    // preflight finish -> #5 under `pool_growth_lock()` returns Err!).
    cancel_flag.store(false, Ordering::Relaxed);
    {
        let _trip = decoder::trip_cancel_after_checks(4);
        let err_lock = cand
            .activate_ssd_kv(2, salt_b, true)
            .expect_err("under-lock cancellation must abort before peer eviction");
        assert!(
            err_lock.reason.contains("cancelled"),
            "expected under-lock cancellation error, got: {}",
            err_lock.reason
        );
        assert!(
            cancel_flag.load(Ordering::Relaxed),
            "under-lock trip_cancel_after_checks(4) must have tripped cancel_flag"
        );
    }
    assert_state_intact(&cand, "(c) under pool_growth_lock");

    // Clear cancellation: BOTH Owner B and parked Peer A must resume warm on
    // `LayerKVPool` (`cached == 68`) and match reference logits bit-exact!
    cancel_flag.store(false, Ordering::Relaxed);
    cand.decoder.cancelled = None;

    let mut owner_b_turn2 = owner_b_turn1.clone();
    owner_b_turn2.extend_from_slice(&cand_gb1);
    assert_eq!(owner_b_turn2.len(), 68);
    owner_b_turn2.extend(varied_tokens(28, 0x9292_A3A3_B4B4_C5C5, c.vocab_size));

    let (ref_cb2, ref_pb2, ref_gb2, ref_db2) =
        run_paged_turn(&mut reference, &owner_b_turn2, 4, salt_b);
    let (cand_cb2, cand_pb2, cand_gb2, cand_db2) =
        run_paged_turn(&mut cand, &owner_b_turn2, 4, salt_b);
    assert_eq!(
        cand_cb2, 68,
        "Owner B must resume warm at 68 tokens after cancelled migrations"
    );
    assert_eq!(ref_cb2, 68);
    assert_eq!(cand_gb2, ref_gb2);
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    assert_logits_bit_exact(&cand_pb2, &ref_pb2, "Test 11 Owner B Turn 2 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_db2[i],
            &ref_db2[i],
            &format!("Test 11 Owner B Turn 2 decode {i}"),
        );
    }

    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let mut peer_a_turn2 = peer_a_turn1.clone();
    peer_a_turn2.extend_from_slice(&cand_ga1);
    assert_eq!(peer_a_turn2.len(), 68);
    peer_a_turn2.extend(varied_tokens(28, 0xD6D6_E7E7_F8F8_0909, c.vocab_size));

    let (ref_ca2, ref_pa2, ref_ga2, ref_da2) =
        run_paged_turn(&mut reference, &peer_a_turn2, 4, salt_a);
    let (cand_ca2, cand_pa2, cand_ga2, cand_da2) =
        run_paged_turn(&mut cand, &peer_a_turn2, 4, salt_a);
    assert_eq!(
        cand_ca2, 68,
        "Peer A must resume warm at 68 tokens after Owner B cancelled migrations"
    );
    assert_eq!(ref_ca2, 68);
    assert_eq!(cand_ga2, ref_ga2);
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    assert_logits_bit_exact(&cand_pa2, &ref_pa2, "Test 11 Peer A Turn 2 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_da2[i],
            &ref_da2[i],
            &format!("Test 11 Peer A Turn 2 decode {i}"),
        );
    }
}

/// Regression Test 12 (Codex Round 3 Finding #5): `deactivate_ssd_kv_and_restore_paged`
/// MUST shut down and join `WriteBehind` + `ReadPool` threads OUTSIDE
/// `pool_growth_lock()`, so a stalled or slow swap `pwrite` never blocks
/// concurrent sibling models' pool load/grow/restore operations.
#[test]
fn ssd_kv_teardown_joins_writer_outside_pool_growth_lock() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt = 801u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    cand.activate_paged_seq(1).unwrap();

    // Activate `SsdKvPool` on a real spilled turn so `WriteBehind` is active.
    let long_prompt = varied_tokens(240, 0x8080_9191_A2A2_B3B3, c.vocab_size);
    let _ = run_paged_turn(&mut cand, &long_prompt, 4, salt);
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());

    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    cand.decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .set_writer_shutdown_barrier_for_test(Arc::clone(&entered), Arc::clone(&release));

    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let (mu, cv) = &*self.0;
            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
            *go = true;
            cv.notify_all();
        }
    }

    let (teardown_res, lock_was_free) = std::thread::scope(|scope| {
        let entered_obs = Arc::clone(&entered);
        let release_obs = Arc::clone(&release);
        // Run the observer on a scoped thread (`Inner` holds non-`Send` test
        // hooks in `DraftSlot`) while the main thread runs
        // `deactivate_ssd_kv_and_restore_paged()`. `ReleaseOnDrop` ensures the
        // writer is always released even if an assertion panics.
        let observer = scope.spawn(move || {
            let _release_guard = ReleaseOnDrop(release_obs);
            let (mu, cv) = &*entered_obs;
            let mut reached = mu.lock().unwrap();
            while !*reached {
                let (guard, timeout) = cv
                    .wait_timeout(reached, std::time::Duration::from_secs(10))
                    .unwrap();
                assert!(
                    !timeout.timed_out(),
                    "timed out waiting for SsdKvPool writer to reach shutdown barrier"
                );
                reached = guard;
            }
            // Teardown is actively blocked joining `WriteBehind`;
            // `pool_growth_lock()` MUST remain unlocked for sibling models.
            paged::try_lock_pool_growth_for_test()
        });

        let res = cand.deactivate_ssd_kv_and_restore_paged();
        let unlocked = observer.join().expect("observer thread must not panic");
        (res, unlocked)
    });

    assert!(
        lock_was_free,
        "pool_growth_lock() must NOT be held while joining SsdKvPool I/O threads during teardown"
    );
    teardown_res.expect("deactivate_ssd_kv_and_restore_paged must succeed");

    assert!(cand.decoder.paged.is_some());
    assert!(cand.decoder.ssd_kv.is_none());
    assert!(!cand.paged_restore_pending);
    assert_eq!(cand.ssd_kv_owner, None);
}

/// Regression Test 13 (Codex Round 4 Finding #2): When a warm `LayerKVPool`
/// owner fails `activate_ssd_kv` pre-commit during `prime_prefix_state` or
/// `ChatBackend::run_paged_turn` (cancellation before/during staging or under
/// `pool_growth_lock`, or disk free-space preflight refusal), the subsequent
/// `abort_paged_turn()` MUST preserve the owner's live `LayerKVPool` request,
/// `decoder.history`, `saved_history` (`cached_token_history()` for
/// `execute_exclusive_owner_barrier`), and parked peers. Clearing the failure
/// and retrying the long continuation migrates warm with zero re-prefill and
/// matches reference logits bit-exact.
#[test]
fn ssd_kv_whole_turn_migration_cancel_preserves_warm_session_and_retries() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 901u64;
    let salt_b = 902u64;

    // 10 physical 32-token blocks (320 tokens) lets Peer B and Owner A both
    // stay warm in `LayerKVPool` simultaneously; `physical_window = 185` forces
    // `LayerKVPool -> SsdKvPool` live migration on a 240-token continuation.
    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 10, 10, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    cand.prefix_states.open = vec![1, 2];

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;
    reference.prefix_states.open = vec![1, 2];

    // 1. Warm up Peer B (seq 2) with a published prefix state.
    cand.activate_paged_seq(2).unwrap();
    let mut peer_b_turn1 = varied_tokens(64, 0x2A2A_3B3B_4C4C_5D5D, c.vocab_size);
    peer_b_turn1[38] = 1;
    peer_b_turn1[39] = 2;
    let _ = run_paged_turn(&mut cand, &peer_b_turn1, 4, salt_b);

    // 2. Warm up Owner A (seq 1): 96 prompt + 4 decode = 100 tokens (parks Peer B in `rows[&2]`).
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let owner_a_turn1 = varied_tokens(96, 0x1010_3232_5454_7676, c.vocab_size);
    let (_, ref_pa1, ref_ga1, ref_da1) = run_paged_turn(&mut reference, &owner_a_turn1, 4, salt_a);
    let (cand_ca1, cand_pa1, cand_ga1, cand_da1) =
        run_paged_turn(&mut cand, &owner_a_turn1, 4, salt_a);
    assert_eq!(cand_ca1, 0);
    assert_eq!(cand_ga1, ref_ga1);
    assert_logits_bit_exact(&cand_pa1, &ref_pa1, "Test 13 Owner A Turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_da1[i],
            &ref_da1[i],
            &format!("Test 13 Owner A Turn 1 decode {i}"),
        );
    }
    let owner_a_frontier = owner_a_turn1.len() + cand_ga1.len();
    assert_eq!(owner_a_frontier, 100);
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    assert!(cand.rows.contains_key(&2), "Peer B must remain parked");
    let prefix_entries_before = cand.prefix_states.store.bytes().entries;
    assert!(prefix_entries_before > 0);

    // Build long continuation for Owner A (240 tokens > physical_window = 185).
    let mut owner_a_turn2 = owner_a_turn1.clone();
    owner_a_turn2.extend_from_slice(&cand_ga1);
    assert_eq!(owner_a_turn2.len(), owner_a_frontier);
    owner_a_turn2.extend(varied_tokens(140, 0x9898_7676_5454_3232, c.vocab_size));
    assert_eq!(owner_a_turn2.len(), 240);

    let assert_warm_session_intact = |inner: &Inner, label: &str| {
        assert!(
            inner.decoder.paged.is_some()
                && inner.decoder.ssd_kv.is_none()
                && !inner.paged_restore_pending,
            "{label}: LayerKVPool must stay installed and SsdKvPool inactive"
        );
        assert!(
            !inner.preserve_warm_paged_on_abort,
            "{label}: preserve_warm_paged_on_abort must be consumed by abort_paged_turn"
        );
        let adapter = inner.decoder.paged.as_ref().unwrap();
        assert!(
            adapter.is_live_for_continue_for(1),
            "{label}: Owner A must remain live for continuation in LayerKVPool"
        );
        assert!(
            adapter.block_table_for(2).is_some(),
            "{label}: parked Peer B live block table must remain intact"
        );
        assert!(
            inner.rows.contains_key(&2),
            "{label}: parked Peer B recurrent row must remain intact"
        );
        assert_eq!(
            inner.decoder.history.len(),
            owner_a_frontier,
            "{label}: Owner A decoder.history must remain intact"
        );
        assert_eq!(
            inner.cached_token_history(),
            inner.decoder.history.as_slice(),
            "{label}: saved_history must stay non-empty and match decoder.history for execute_exclusive_owner_barrier"
        );
        assert_eq!(
            inner.prefix_states.store.bytes().entries,
            prefix_entries_before,
            "{label}: prefix_states must remain intact"
        );
    };

    let cancel_flag = Arc::new(AtomicBool::new(false));
    cand.decoder.cancelled = Some(Arc::clone(&cancel_flag));

    // (a) Pre-cancelled whole-turn error path (`prime_prefix_state` -> `Err` -> `abort_paged_turn`).
    cancel_flag.store(true, Ordering::Relaxed);
    let err_pre = cand
        .prime_prefix_state(&owner_a_turn2, true, 32, &[], salt_a)
        .err()
        .expect("pre-cancelled prime_prefix_state must return cancellation error");
    assert!(
        err_pre.reason.contains("cancelled"),
        "expected cancellation error, got: {}",
        err_pre.reason
    );
    cand.abort_paged_turn();
    assert_warm_session_intact(&cand, "(a) pre-cancelled prime + abort");

    // (b) Mid-staging cancellation through `prime_prefix_state` -> `abort_paged_turn`:
    // checks #1/#2 in prime_prefix_state_inner, #3 activate_ssd_kv entry, #4 pre-SwapFile,
    // #5 layer 0 start (trips flag -> layer 0 stages -> #6 layer 1 start returns Err!).
    cancel_flag.store(false, Ordering::Relaxed);
    {
        let _trip = decoder::trip_cancel_after_checks(5);
        let err_mid = cand
            .prime_prefix_state(&owner_a_turn2, true, 32, &[], salt_a)
            .err()
            .expect("mid-staging cancellation must fail prime_prefix_state");
        assert!(
            err_mid.reason.contains("cancelled"),
            "expected mid-staging cancellation error, got: {}",
            err_mid.reason
        );
        assert!(cancel_flag.load(Ordering::Relaxed));
    }
    cand.abort_paged_turn();
    assert_warm_session_intact(&cand, "(b) mid-staging cancel prime + abort");

    // (c) Under-`pool_growth_lock` cancellation through `prime_prefix_state` -> `abort_paged_turn`:
    // #6 layer 1 start trips flag -> staging + worker preflight complete ->
    // #7 under `pool_growth_lock()` returns Err before dropping `LayerKVPool`.
    cancel_flag.store(false, Ordering::Relaxed);
    {
        let _trip = decoder::trip_cancel_after_checks(6);
        let err_lock = cand
            .prime_prefix_state(&owner_a_turn2, true, 32, &[], salt_a)
            .err()
            .expect("under-lock cancellation must fail prime_prefix_state");
        assert!(
            err_lock.reason.contains("cancelled"),
            "expected under-lock cancellation error, got: {}",
            err_lock.reason
        );
        assert!(cancel_flag.load(Ordering::Relaxed));
    }
    cand.abort_paged_turn();
    assert_warm_session_intact(&cand, "(c) under-lock cancel prime + abort");

    // (d) Disk free-space preflight refusal through `prime_prefix_state` -> `abort_paged_turn`.
    cancel_flag.store(false, Ordering::Relaxed);
    {
        let _space = scoped_swap_free_space_override(Some(1024));
        let err_disk = cand
            .prime_prefix_state(&owner_a_turn2, true, 32, &[], salt_a)
            .err()
            .expect("disk free-space preflight failure must fail prime_prefix_state");
        assert!(
            err_disk.reason.contains("insufficient free disk space"),
            "expected insufficient free disk space error, got: {}",
            err_disk.reason
        );
    }
    cand.abort_paged_turn();
    assert_warm_session_intact(&cand, "(d) disk-space preflight failure prime + abort");

    // (e) Real `ChatBackend::run_paged_turn` (driving `engine::paged_turn::run_paged_turn`
    // lines 299-304 directly) cancelled mid-staging!
    cancel_flag.store(false, Ordering::Relaxed);
    {
        let tok = Arc::clone(&cand.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-a".to_string()),
            max_new_tokens: Some(4),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut params = cand.resolve_params(&chat_cfg);
        params.cache_salt = salt_a;
        params.reuse_cache = true;
        params.max_new_tokens = 4;
        let thinking = cand.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &owner_a_turn2,
            tokenizer: &tok,
            eos_id: 0,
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
        let _trip = decoder::trip_cancel_after_checks(5);
        let err_turn = ChatBackend::run_paged_turn(&mut cand, &mut whole_args)
            .err()
            .expect("run_paged_turn cancelled mid-staging must return cancellation error");
        assert!(
            err_turn.reason.contains("cancelled"),
            "expected run_paged_turn cancellation error, got: {}",
            err_turn.reason
        );
        assert!(cancel_flag.load(Ordering::Relaxed));
    }
    assert_warm_session_intact(
        &cand,
        "(e) real ChatBackend::run_paged_turn mid-staging cancel",
    );

    // Clear cancellation and retry Owner A's long continuation: must hit warm
    // 100-token prefix, migrate cleanly to SsdKvPool, and match reference bit-exact!
    cancel_flag.store(false, Ordering::Relaxed);
    cand.decoder.cancelled = None;

    let (ref_c2, ref_p2, ref_g2, ref_d2) =
        run_paged_turn(&mut reference, &owner_a_turn2, 4, salt_a);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &owner_a_turn2, 4, salt_a);
    assert_eq!(
        cand_c2, owner_a_frontier,
        "retry after cancelled whole-turn migrations must hit warm 100-token prefix with zero re-prefill"
    );
    assert_eq!(ref_c2, owner_a_frontier);
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());
    assert_eq!(cand_g2, ref_g2);
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 13 Owner A retry Turn 2 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d2[i],
            &ref_d2[i],
            &format!("Test 13 Owner A retry Turn 2 decode {i}"),
        );
    }
}

/// Regression Test 14 (Codex Round 4 Finding #3): `activate_ssd_kv` MUST
/// hydrate migrated index pages and any incomplete partial frontier block
/// OUTSIDE `pool_growth_lock()` so disk reads never block concurrent sibling
/// models' pool load/grow/restore operations, while still producing bit-exact
/// continuation logits after migration.
#[test]
fn ssd_kv_migration_hydrates_staged_pages_outside_pool_growth_lock() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt = 951u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    let initial_pool_bytes = cand
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .pool_allocated_bytes()
        .unwrap();
    cand._pool_guard = Some(mlx_core::cache_limit::coordinator().register_pool(initial_pool_bytes));
    cand.activate_paged_seq(1).unwrap();

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;
    reference.activate_paged_seq(1).unwrap();

    // Warm up Owner A in `LayerKVPool` to a NON-4-aligned frontier (96 + 3 = 99
    // tokens, 99 % 4 == 3) so `hydrate_from_staging` streams BOTH staged index
    // pages AND pre-faults the partial frontier block 24 into hot slot 0.
    let turn1_prompt = varied_tokens(96, 0x3333_4444_5555_6666, c.vocab_size);
    let (_, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &turn1_prompt, 3, salt);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &turn1_prompt, 3, salt);
    assert_eq!(cand_c1, 0);
    assert_eq!(cand_g1, ref_g1);
    assert_eq!(cand.decoder.history.len(), 99);
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 14 Turn 1 prefill");
    for i in 0..3 {
        assert_logits_bit_exact(
            &cand_d1[i],
            &ref_d1[i],
            &format!("Test 14 Turn 1 decode {i}"),
        );
    }

    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));

    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let (mu, cv) = &*self.0;
            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
            *go = true;
            cv.notify_all();
        }
    }

    let (migrate_res, lock_was_free) = std::thread::scope(|scope| {
        let entered_obs = Arc::clone(&entered);
        let release_obs = Arc::clone(&release);
        let observer = scope.spawn(move || {
            let _release_guard = ReleaseOnDrop(release_obs);
            let (mu, cv) = &*entered_obs;
            let mut reached = mu.lock().unwrap();
            while !*reached {
                let (guard, timeout) = cv
                    .wait_timeout(reached, std::time::Duration::from_secs(10))
                    .unwrap();
                assert!(
                    !timeout.timed_out(),
                    "timed out waiting for SsdKvPool::hydrate_from_staging to reach barrier"
                );
                reached = guard;
            }
            // Main thread is actively paused inside `hydrate_from_staging`;
            // `pool_growth_lock()` MUST remain unlocked for sibling models!
            paged::try_lock_pool_growth_for_test()
        });

        let _barrier =
            scoped_hydration_barrier_for_test(Arc::clone(&entered), Arc::clone(&release));
        let res = cand.activate_ssd_kv(1, salt, true);
        let unlocked = observer.join().expect("observer thread must not panic");
        (res, unlocked)
    });

    assert!(
        lock_was_free,
        "pool_growth_lock() must NOT be held while hydrating staged index pages and partial frontier from disk"
    );
    migrate_res.expect("activate_ssd_kv live migration must succeed");
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());
    assert!(!cand.paged_restore_pending);
    assert_eq!(cand.ssd_kv_owner, Some((1, salt)));

    // Follow with a warm continuation extending 99 -> 240 tokens + 4 decode steps
    // and verify exact warm frontier hit + bit-exact logits parity.
    let mut turn2_prompt = turn1_prompt.clone();
    turn2_prompt.extend_from_slice(&cand_g1);
    assert_eq!(turn2_prompt.len(), 99);
    turn2_prompt.extend(varied_tokens(141, 0x7777_8888_9999_BBBB, c.vocab_size));
    assert_eq!(turn2_prompt.len(), 240);

    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &turn2_prompt, 4, salt);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &turn2_prompt, 4, salt);
    assert_eq!(
        cand_c2, 99,
        "post-migration continuation must hit warm non-4-aligned 99-token frontier"
    );
    assert_eq!(ref_c2, 99);
    assert_eq!(cand_g2, ref_g2);
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 14 Turn 2 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d2[i],
            &ref_d2[i],
            &format!("Test 14 Turn 2 decode {i}"),
        );
    }
}

/// Regression Test 15 (Codex Round 5 Finding #1): Explicit output budgets
/// (`prompt_len + explicit_max_new_tokens > physical_limit`) MUST trigger
/// `SsdKvPool` migration AT `prime_prefix_state_inner` BEFORE prefill mutates
/// a warm `LayerKVPool` prefix, preserving the intact warm session + parked
/// peers when pre-commit disk preflight or staging cancellation fails, while
/// omitted `max_new_tokens` (rest-of-window budget) MUST NOT force SSD KV on a
/// short prompt.
#[test]
fn ssd_kv_explicit_max_new_tokens_migrates_at_prime_and_preserves_warm_session_on_failure() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 981u64;
    let salt_b = 982u64;

    // 10 physical 32-token blocks (320 tokens) lets Peer B and Owner A both
    // stay warm in `LayerKVPool`; `physical_window = 185` (headroom = 0) keeps
    // a 180-token continuation below `physical_limit - headroom`, so ONLY an
    // explicit `config.max_new_tokens = Some(8)` (`180 + 8 = 188 > 185`)
    // crosses `physical_limit`.
    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 10, 10, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    cand.prefix_states.open = vec![1, 2];

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;
    reference.prefix_states.open = vec![1, 2];

    // 1. Warm up Peer B (seq 2) with a published prefix state.
    cand.activate_paged_seq(2).unwrap();
    let mut peer_b_turn1 = varied_tokens(64, 0x3A3A_4B4B_5C5C_6D6D, c.vocab_size);
    peer_b_turn1[38] = 1;
    peer_b_turn1[39] = 2;
    let _ = run_paged_turn(&mut cand, &peer_b_turn1, 4, salt_b);

    // 2. Warm up Owner A (seq 1): 96 prompt + 4 decode = 100 tokens (parks Peer B in `rows[&2]`).
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let owner_a_turn1 = varied_tokens(96, 0x1122_3344_5566_7788, c.vocab_size);
    let (_, ref_pa1, ref_ga1, ref_da1) = run_paged_turn(&mut reference, &owner_a_turn1, 4, salt_a);
    let (cand_ca1, cand_pa1, cand_ga1, cand_da1) =
        run_paged_turn(&mut cand, &owner_a_turn1, 4, salt_a);
    assert_eq!(cand_ca1, 0);
    assert_eq!(cand_ga1, ref_ga1);
    assert_logits_bit_exact(&cand_pa1, &ref_pa1, "Test 15 Owner A Turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_da1[i],
            &ref_da1[i],
            &format!("Test 15 Owner A Turn 1 decode {i}"),
        );
    }
    let owner_a_frontier = owner_a_turn1.len() + cand_ga1.len();
    assert_eq!(owner_a_frontier, 100);
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    assert!(cand.rows.contains_key(&2), "Peer B must remain parked");
    let prefix_entries_before = cand.prefix_states.store.bytes().entries;
    assert!(prefix_entries_before > 0);

    // 3. Build a 180-token continuation for Owner A:
    //    `180 <= physical_limit - headroom (185 - 0)`, so prompt length alone
    //    fits in `LayerKVPool`; only explicit `max_new_tokens = Some(8)`
    //    (`180 + 8 = 188 > 185`) crosses `physical_limit`.
    let mut owner_a_turn2 = owner_a_turn1.clone();
    owner_a_turn2.extend_from_slice(&cand_ga1);
    assert_eq!(owner_a_turn2.len(), owner_a_frontier);
    owner_a_turn2.extend(varied_tokens(80, 0x8877_6655_4433_2211, c.vocab_size));
    assert_eq!(owner_a_turn2.len(), 180);
    assert!(
        !cand.turn_requires_exclusive_ssd_kv(1, owner_a_turn2.len() as u32, None),
        "180-token prompt alone must stay below physical_limit - headroom"
    );
    assert!(
        cand.turn_requires_exclusive_ssd_kv(1, owner_a_turn2.len() as u32, Some(8)),
        "180-token prompt + explicit max_new_tokens=8 must require exclusive SSD KV"
    );

    let assert_warm_session_intact = |inner: &Inner, label: &str| {
        assert!(
            inner.decoder.paged.is_some()
                && inner.decoder.ssd_kv.is_none()
                && !inner.paged_restore_pending,
            "{label}: LayerKVPool must stay installed and SsdKvPool inactive"
        );
        assert!(
            !inner.preserve_warm_paged_on_abort,
            "{label}: preserve_warm_paged_on_abort must be consumed by abort_paged_turn"
        );
        assert_eq!(
            inner.turn_explicit_max_new_tokens, None,
            "{label}: turn_explicit_max_new_tokens must be cleared on exit"
        );
        let adapter = inner.decoder.paged.as_ref().unwrap();
        assert!(
            adapter.is_live_for_continue_for(1),
            "{label}: Owner A must remain live for continuation in LayerKVPool"
        );
        assert!(
            adapter.block_table_for(2).is_some(),
            "{label}: parked Peer B live block table must remain intact"
        );
        assert!(
            inner.rows.contains_key(&2),
            "{label}: parked Peer B recurrent row must remain intact"
        );
        assert_eq!(
            inner.decoder.history.len(),
            owner_a_frontier,
            "{label}: Owner A decoder.history must remain unmutated at pre-prime frontier"
        );
        assert_eq!(
            inner.cached_token_history(),
            inner.decoder.history.as_slice(),
            "{label}: saved_history must stay non-empty and match decoder.history for execute_exclusive_owner_barrier"
        );
        assert_eq!(
            inner.prefix_states.store.bytes().entries,
            prefix_entries_before,
            "{label}: prefix_states must remain intact"
        );
    };

    let run_whole_turn = |inner: &mut Inner,
                          tokens: &[u32],
                          explicit_max_new: Option<i32>,
                          params_max_new: i32,
                          eos_id: u32,
                          cancel: Option<&AtomicBool>| {
        let tok = Arc::clone(&inner.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-a".to_string()),
            max_new_tokens: explicit_max_new,
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut params = inner.resolve_params(&chat_cfg);
        params.cache_salt = salt_a;
        params.reuse_cache = true;
        params.max_new_tokens = params_max_new;
        let thinking = inner.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut whole_args = WholeTurnArgs {
            tokens,
            tokenizer: &tok,
            eos_id,
            config: &chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: cancel,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        ChatBackend::run_paged_turn(inner, &mut whole_args)
    };

    // (a) Disk free-space preflight failure through `ChatBackend::run_paged_turn`:
    //     MUST fail at `prime_prefix_state_inner` before mutating Owner A's warm prefix!
    {
        let _space = scoped_swap_free_space_override(Some(1024));
        let err_disk = run_whole_turn(&mut cand, &owner_a_turn2, Some(8), 8, 0, None)
            .err()
            .expect("explicit-output-crossing turn must fail disk preflight at prime");
        assert!(
            err_disk.reason.contains("insufficient free disk space"),
            "expected insufficient free disk space error, got: {}",
            err_disk.reason
        );
    }
    assert_warm_session_intact(&cand, "(a) explicit max_new_tokens disk preflight failure");

    // (b) Mid-staging cancellation through `ChatBackend::run_paged_turn`:
    //     checks #1/#2 in prime_prefix_state_inner, #3 activate_ssd_kv entry,
    //     #4 pre-SwapFile, #5 layer 0 start (trips -> #6 layer 1 start returns Err).
    let cancel_flag = Arc::new(AtomicBool::new(false));
    cand.decoder.cancelled = Some(Arc::clone(&cancel_flag));
    {
        let _trip = decoder::trip_cancel_after_checks(5);
        let err_cancel =
            run_whole_turn(&mut cand, &owner_a_turn2, Some(8), 8, 0, Some(&cancel_flag))
                .err()
                .expect("explicit-output-crossing turn cancelled mid-staging must fail at prime");
        assert!(
            err_cancel.reason.contains("cancelled"),
            "expected mid-staging cancellation error, got: {}",
            err_cancel.reason
        );
        assert!(cancel_flag.load(Ordering::Relaxed));
    }
    assert_warm_session_intact(&cand, "(b) explicit max_new_tokens mid-staging cancel");

    // (c) Clear failure and retry: MUST migrate warm 100-token prefix at prime
    //     into `SsdKvPool` and match the in-RAM reference exactly!
    cancel_flag.store(false, Ordering::Relaxed);
    cand.decoder.cancelled = None;

    let cand_out = run_whole_turn(&mut cand, &owner_a_turn2, Some(8), 8, 0, None)
        .expect("retry after clearing failure must migrate cleanly at prime and complete");
    let ref_out = run_whole_turn(&mut reference, &owner_a_turn2, Some(8), 8, 0, None)
        .expect("reference turn must complete");
    let (TurnOutput::Complete(cand_res), TurnOutput::Complete(ref_res)) = (cand_out, ref_out)
    else {
        panic!("expected non-streaming TurnOutput::Complete");
    };
    assert_eq!(cand.turn_explicit_max_new_tokens, None);
    assert_eq!(
        cand_res.cached_tokens, owner_a_frontier as u32,
        "retry must migrate warm 100-token prefix at prime with zero re-prefill"
    );
    assert_eq!(cand_res.cached_tokens, ref_res.cached_tokens);
    assert_eq!(cand_res.num_tokens, 8);
    assert_eq!(cand_res.raw_text, ref_res.raw_text);
    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending,
        "explicit-output-crossing turn must have migrated to SsdKvPool at prime"
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert_eq!(
        cand.decoder.history, reference.decoder.history,
        "migrated SSD KV turn must match in-RAM reference token-for-token"
    );

    // (d) Omitted `max_new_tokens = None` (rest-of-window budget clamped to
    //     `1024 - 96 = 928 > physical_limit = 185`) MUST NOT force SSD KV on a
    //     short prompt!
    cand.reset_caches(ResetScope::Command).unwrap();
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    cand.activate_paged_seq(1).unwrap();
    let omitted_out = run_whole_turn(&mut cand, &owner_a_turn1, None, i32::MAX, ref_ga1[0], None)
        .expect("short prompt with omitted max_new_tokens must complete on LayerKVPool");
    assert!(matches!(omitted_out, TurnOutput::Complete(_)));
    assert_eq!(cand.turn_explicit_max_new_tokens, None);
    assert!(
        cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none(),
        "omitted max_new_tokens (rest-of-window budget) must NOT unnecessarily force SsdKvPool"
    );
}

fn encode_test_png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    let img = image::RgbImage::from_pixel(width, height, image::Rgb(rgb));
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .unwrap();
    out
}

/// Regression Test 16 (Codex Round 6 Finding #1): A synthesized rest-of-window
/// `max_new_tokens` budget (`max_new_tokens_is_default: Some(true)`) MUST be
/// ignored by `ChatConfig::explicit_max_new_tokens()`, `turn_requires_exclusive_ssd_kv`,
/// and `ChatBackend::run_paged_turn` so short prompts stay on `LayerKVPool`,
/// while the same budget passed explicitly (`max_new_tokens_is_default: None`)
/// MUST route exclusively and activate `SsdKvPool`.
#[test]
fn ssd_kv_synthesized_default_budget_stays_in_ram_while_explicit_budget_activates_ssd() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt = 1001u64;

    let physical_window = 185u32;
    let effective_window = 1024usize;
    let ssd_plan = make_ssd_plan(c, effective_window as u32, physical_window, 36);
    let mut cand = build_inner(
        dir,
        c,
        8,
        8,
        physical_window,
        Some(ssd_plan),
        effective_window,
    );
    cand.in_chat_barrier = true;

    let mut reference = build_inner(dir, c, 16, 16, 512, None, effective_window);
    reference.in_chat_barrier = true;

    let short_prompt = varied_tokens(96, 0x5151_6262_7373_8484, c.vocab_size);
    let rest_of_window_budget = (effective_window - short_prompt.len()) as i32;
    assert!(
        short_prompt.len() + rest_of_window_budget as usize > physical_window as usize,
        "rest-of-window budget must cross physical_window"
    );

    // Run reference to discover the deterministic first generated token as EOS
    // so `ChatBackend::run_paged_turn` with `max_new_tokens = 928` terminates
    // cleanly after 1 decode step.
    reference.activate_paged_seq(1).unwrap();
    let (_, _, ref_g, _) = run_paged_turn(&mut reference, &short_prompt, 2, salt);
    let stop_eos = ref_g[0];
    reference.reset_caches(ResetScope::Command).unwrap();
    reference.activate_paged_seq(1).unwrap();

    let run_whole = |inner: &mut Inner, chat_cfg: &ChatConfig| {
        let tok = Arc::clone(&inner.tokenizer);
        let mut params = inner.resolve_params(chat_cfg);
        params.cache_salt = salt;
        params.reuse_cache = true;
        params.max_new_tokens = rest_of_window_budget;
        let thinking = inner.thinking_setup(chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &short_prompt,
            tokenizer: &tok,
            eos_id: stop_eos,
            config: chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        ChatBackend::run_paged_turn(inner, &mut whole_args)
    };

    // (a) Synthesized default rest-of-window budget (`max_new_tokens_is_default: Some(true)`):
    //     MUST NOT route exclusive and MUST stay on `LayerKVPool`.
    let synthesized_cfg = ChatConfig {
        cache_owner_id: Some("owner-a".to_string()),
        max_new_tokens: Some(rest_of_window_budget),
        max_new_tokens_is_default: Some(true),
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    assert_eq!(synthesized_cfg.explicit_max_new_tokens(), None);
    assert!(
        !cand.turn_requires_exclusive_ssd_kv(
            1,
            short_prompt.len() as u32,
            synthesized_cfg.explicit_max_new_tokens(),
        ),
        "synthesized default rest-of-window budget must NOT route exclusively to SSD KV"
    );

    cand.activate_paged_seq(1).unwrap();
    let ref_out = run_whole(&mut reference, &synthesized_cfg).expect("reference must succeed");
    let synth_out = run_whole(&mut cand, &synthesized_cfg)
        .expect("short prompt with synthesized default budget must succeed on LayerKVPool");
    let (TurnOutput::Complete(ref_res), TurnOutput::Complete(synth_res)) = (ref_out, synth_out)
    else {
        panic!("expected non-streaming TurnOutput::Complete");
    };
    assert_eq!(cand.turn_explicit_max_new_tokens, None);
    assert!(
        cand.decoder.paged.is_some()
            && cand.decoder.ssd_kv.is_none()
            && !cand.paged_restore_pending,
        "synthesized default budget must keep LayerKVPool active and never activate SsdKvPool"
    );
    assert_eq!(synth_res.raw_text, ref_res.raw_text);
    assert_eq!(cand.decoder.history, reference.decoder.history);

    // (b) Identical numeric budget passed explicitly (`max_new_tokens_is_default: None`):
    //     MUST route exclusively and activate `SsdKvPool`.
    cand.reset_caches(ResetScope::Command).unwrap();
    cand.activate_paged_seq(1).unwrap();
    let explicit_cfg = ChatConfig {
        cache_owner_id: Some("owner-a".to_string()),
        max_new_tokens: Some(rest_of_window_budget),
        max_new_tokens_is_default: None,
        temperature: Some(0.0),
        reuse_cache: Some(true),
        ..Default::default()
    };
    assert_eq!(
        explicit_cfg.explicit_max_new_tokens(),
        Some(rest_of_window_budget)
    );
    assert!(
        cand.turn_requires_exclusive_ssd_kv(
            1,
            short_prompt.len() as u32,
            explicit_cfg.explicit_max_new_tokens(),
        ),
        "explicit max_new_tokens crossing physical_window must route exclusively to SSD KV"
    );

    let explicit_out = run_whole(&mut cand, &explicit_cfg)
        .expect("short prompt with explicit crossing budget must activate SsdKvPool");
    let TurnOutput::Complete(explicit_res) = explicit_out else {
        panic!("expected non-streaming TurnOutput::Complete");
    };
    assert_eq!(cand.turn_explicit_max_new_tokens, None);
    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending,
        "explicit crossing max_new_tokens must activate SsdKvPool"
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt)));
    assert_eq!(explicit_res.raw_text, ref_res.raw_text);
    assert_eq!(cand.decoder.history, reference.decoder.history);
}

/// Regression Test 17 (Codex Round 6 Finding #2): Pre-commit errors in
/// `prime_prefix_state_inner` (early cancellation, `context_length_exceeded`,
/// or lazy ViT failure) on an active warm `SsdKvPool` owner MUST preserve the
/// healthy `SsdKvPool`, ownership tuple, and non-empty `cached_token_history()`
/// across `abort_paged_turn` so `execute_exclusive_owner_barrier` keeps the
/// owner parked and the next continuation retries warm with zero cold re-prefill.
#[test]
fn ssd_kv_early_cancel_on_warm_ssd_continuation_preserves_owner_and_retries_warm() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 1101u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;

    // 1. Establish warm SSD KV session for Owner A (seq 1): 240 prompt + 4 decode = 244 tokens.
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let a_turn1 = varied_tokens(240, 0x2468_1357_AAAA_BBBB, c.vocab_size);
    let (_, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &a_turn1, 4, salt_a);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &a_turn1, 4, salt_a);
    assert_eq!(cand_c1, 0);
    assert_eq!(cand_g1, ref_g1);
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 17 Owner A Turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d1[i],
            &ref_d1[i],
            &format!("Test 17 Owner A Turn 1 decode {i}"),
        );
    }
    let a_frontier = a_turn1.len() + cand_g1.len();
    assert_eq!(a_frontier, 244);
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));

    let assert_warm_ssd_owner_intact = |inner: &Inner, label: &str| {
        assert!(
            inner.decoder.ssd_kv.is_some()
                && inner.decoder.paged.is_none()
                && !inner.paged_restore_pending,
            "{label}: warm SsdKvPool must remain active"
        );
        assert_eq!(
            inner.ssd_kv_owner,
            Some((1, salt_a)),
            "{label}: ssd_kv_owner must remain Owner A"
        );
        assert_eq!(
            inner.preserve_warm_ssd_on_abort, None,
            "{label}: preserve_warm_ssd_on_abort must be consumed by abort_paged_turn"
        );
        assert_eq!(
            inner.turn_explicit_max_new_tokens, None,
            "{label}: turn_explicit_max_new_tokens must be cleared on exit"
        );
        assert_eq!(
            inner.decoder.history.len(),
            a_frontier,
            "{label}: Owner A decoder.history must remain intact at warm frontier"
        );
        assert_eq!(
            inner.cached_token_history(),
            inner.decoder.history.as_slice(),
            "{label}: saved_history must stay non-empty so execute_exclusive_owner_barrier preserves Owner A"
        );
        assert_eq!(
            inner
                .decoder
                .ssd_kv
                .as_ref()
                .unwrap()
                .request_tokens()
                .len(),
            a_frontier,
            "{label}: SsdKvPool recorded tokens must remain intact"
        );
    };

    // Build Owner A's continuation (244 cached prefix + 80 new tokens = 324 tokens).
    let mut a_turn2 = a_turn1.clone();
    a_turn2.extend_from_slice(&cand_g1);
    assert_eq!(a_turn2.len(), a_frontier);
    a_turn2.extend(varied_tokens(80, 0x9988_7766_5544_3322, c.vocab_size));
    assert_eq!(a_turn2.len(), 324);

    // (a) Pre-cancelled continuation through real `ChatBackend::run_paged_turn`
    //     (drives `prime_prefix_state` -> `Err` -> `abort_paged_turn`).
    let cancel_flag = Arc::new(AtomicBool::new(true));
    cand.decoder.cancelled = Some(Arc::clone(&cancel_flag));
    {
        let tok = Arc::clone(&cand.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-a".to_string()),
            max_new_tokens: Some(4),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut params = cand.resolve_params(&chat_cfg);
        params.cache_salt = salt_a;
        params.reuse_cache = true;
        params.max_new_tokens = 4;
        let thinking = cand.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &a_turn2,
            tokenizer: &tok,
            eos_id: 0,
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
        let err = ChatBackend::run_paged_turn(&mut cand, &mut whole_args)
            .err()
            .expect("pre-cancelled warm SSD continuation must return cancellation error");
        assert!(
            err.reason.contains("cancelled"),
            "expected cancellation error, got: {}",
            err.reason
        );
    }
    assert_warm_ssd_owner_intact(&cand, "(a) early cancel via ChatBackend::run_paged_turn");

    // (b) Over-context rejection (`context_length_exceeded`) on warm SSD owner
    //     followed by `abort_paged_turn`.
    cancel_flag.store(false, Ordering::Relaxed);
    cand.decoder.cancelled = None;
    let over_limit = varied_tokens(1025, 0xCAFE_1111_2222_3333, c.vocab_size);
    let err_ctx = cand
        .prime_prefix_state(&over_limit, true, 32, &[], salt_a)
        .err()
        .expect("1025-token prompt must fail context_length_exceeded");
    assert!(
        err_ctx.reason.contains("context_length_exceeded"),
        "expected context_length_exceeded, got: {}",
        err_ctx.reason
    );
    cand.abort_paged_turn();
    assert_warm_ssd_owner_intact(&cand, "(b) context_length_exceeded prime + abort");

    // (c) Failed media/ViT continuation on warm SSD owner via `run_multimodal_turn_owned`
    //     (`prepare_media_suffix_embeddings` fails pre-commit before mutating SsdKvPool).
    {
        let mut a_turn2_img = a_turn1.clone();
        a_turn2_img.extend_from_slice(&cand_g1);
        a_turn2_img.extend_from_slice(&[
            mlx_core::vision::qwen::prompt::IMAGE_TOKEN_ID as u32,
            3,
            4,
        ]);
        let png = encode_test_png(32, 32, [20, 40, 60]);
        let tok = Arc::clone(&cand.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-a".to_string()),
            max_new_tokens: Some(4),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut params = cand.resolve_params(&chat_cfg);
        params.cache_salt = salt_a;
        params.reuse_cache = true;
        params.max_new_tokens = 4;
        let thinking = cand.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::IMAGES,
            context_media: MediaCapabilities::IMAGES,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let whole_args = WholeTurnArgs {
            tokens: &a_turn2_img,
            tokenizer: &tok,
            eos_id: 0,
            config: &chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        let err_media = ChatBackend::run_multimodal_turn_owned(&mut cand, whole_args, vec![png])
            .err()
            .expect("missing vision weights must fail prepare_media_suffix_embeddings");
        assert!(
            err_media.reason.contains("omits vision weights"),
            "expected vision load failure inside prime_prefix_state_inner, got: {}",
            err_media.reason
        );
        assert!(cand.media_prefill.is_none());
    }
    assert_warm_ssd_owner_intact(&cand, "(c) media/ViT failure via run_multimodal_turn_owned");

    // (d) Retry Owner A's continuation: MUST hit exact 244-token warm SSD KV
    //     prefix (zero cold re-prefill) and match reference bit-exact!
    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &a_turn2, 4, salt_a);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &a_turn2, 4, salt_a);
    assert_eq!(
        cand_c2, a_frontier,
        "retry after pre-commit aborts must hit warm 244-token SSD KV prefix with zero cold re-prefill"
    );
    assert_eq!(ref_c2, a_frontier);
    assert_eq!(cand_g2, ref_g2);
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 17 Owner A retry Turn 2 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d2[i],
            &ref_d2[i],
            &format!("Test 17 Owner A retry Turn 2 decode {i}"),
        );
    }
}

/// Regression Test 18 (Codex Round 6 Finding #3): When Owner B submits a short
/// image turn while Owner A holds an active warm `SsdKvPool`, `prime_prefix_state_inner`
/// MUST prepare image embeddings and recheck cancellation BEFORE calling
/// `deactivate_ssd_kv_and_restore_paged()`, so a failing ViT/media turn or early
/// cancellation from Owner B leaves Owner A's `SsdKvPool`, ownership tuple, and
/// parked `DecoderState` completely intact.
#[test]
fn ssd_kv_failed_short_image_turn_preserves_other_owners_warm_ssd_cache() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 1201u64;
    let salt_b = 1202u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;

    // 1. Establish warm SSD KV session for Owner A (seq 1): 240 prompt + 4 decode = 244 tokens.
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let a_turn1 = varied_tokens(240, 0x3579_2468_CCCC_DDDD, c.vocab_size);
    let (_, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &a_turn1, 4, salt_a);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &a_turn1, 4, salt_a);
    assert_eq!(cand_c1, 0);
    assert_eq!(cand_g1, ref_g1);
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 18 Owner A Turn 1 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d1[i],
            &ref_d1[i],
            &format!("Test 18 Owner A Turn 1 decode {i}"),
        );
    }
    let a_frontier = a_turn1.len() + cand_g1.len();
    assert_eq!(a_frontier, 244);
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));

    // 2. Owner B (seq 2) activates (parking Owner A in `cand.rows[&1]`) and
    //    submits a SHORT image turn (expands to 70 tokens <= physical 185) via
    //    real `ChatBackend::run_multimodal_turn_owned`, failing deterministically
    //    in `prepare_media_suffix_embeddings` (missing vision weights).
    cand.activate_paged_seq(2).unwrap();
    assert_eq!(cand.active_seq, Some(2));
    assert!(cand.rows.contains_key(&1), "Owner A must be parked in rows");

    let b_short_img_prompt = vec![
        3u32,
        4,
        5,
        mlx_core::vision::qwen::prompt::IMAGE_TOKEN_ID as u32,
        6,
        7,
        8,
    ];
    let png = encode_test_png(32, 32, [12, 34, 56]);
    {
        let tok = Arc::clone(&cand.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-b".to_string()),
            max_new_tokens: Some(4),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut params = cand.resolve_params(&chat_cfg);
        params.cache_salt = salt_b;
        params.reuse_cache = true;
        params.max_new_tokens = 4;
        let thinking = cand.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::IMAGES,
            context_media: MediaCapabilities::IMAGES,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let whole_args = WholeTurnArgs {
            tokens: &b_short_img_prompt,
            tokenizer: &tok,
            eos_id: 0,
            config: &chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        let err = ChatBackend::run_multimodal_turn_owned(&mut cand, whole_args, vec![png])
            .err()
            .expect("short image turn without vision weights must fail deterministically");
        assert!(
            err.reason.contains("omits vision weights"),
            "expected vision load failure inside prime_prefix_state_inner, got: {}",
            err.reason
        );
    }

    // Owner A's warm `SsdKvPool`, ownership tuple, and parked state MUST remain intact!
    assert!(cand.media_prefill.is_none());
    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending,
        "failed short image turn from Owner B must NOT deactivate Owner A's warm SsdKvPool"
    );
    assert_eq!(
        cand.ssd_kv_owner,
        Some((1, salt_a)),
        "Owner A must remain ssd_kv_owner"
    );
    assert!(
        cand.rows.contains_key(&1),
        "Owner A's parked DecoderState in rows must remain intact"
    );
    assert_eq!(
        cand.active_seq, None,
        "aborted non-owner B must have its active_seq cleared"
    );
    assert!(
        cand.cached_token_history().is_empty(),
        "aborted non-owner B must expose empty saved_history for barrier cleanup"
    );

    // 3. Owner A resumes (`activate_paged_seq(1)`) with a continuation: MUST hit
    //    exact 244-token warm SSD KV prefix (zero cold re-prefill) and match
    //    reference bit-exact!
    cand.activate_paged_seq(1).unwrap();
    let mut a_turn2 = a_turn1.clone();
    a_turn2.extend_from_slice(&cand_g1);
    assert_eq!(a_turn2.len(), a_frontier);
    a_turn2.extend(varied_tokens(80, 0xDEAD_BEEF_1122_3344, c.vocab_size));

    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &a_turn2, 4, salt_a);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &a_turn2, 4, salt_a);
    assert_eq!(
        cand_c2, a_frontier,
        "Owner A must resume warm from its SSD KV prefix at exact frontier"
    );
    assert_eq!(ref_c2, a_frontier);
    assert_eq!(cand_g2, ref_g2);
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 18 Owner A Turn 2 prefill");
    for i in 0..4 {
        assert_logits_bit_exact(
            &cand_d2[i],
            &ref_d2[i],
            &format!("Test 18 Owner A Turn 2 decode {i}"),
        );
    }
}

fn synthetic_ssd_kv_draft(
    cfg: &config::Config,
) -> Arc<mlx_core::models::qwen3_5::dflash2::DFlash2Model> {
    let target = mlx_core::models::qwen3_5::config::Qwen3_5Config {
        rope_scaling: None,
        qwen35_gguf_gdn_layout: None,
        kv_format: None,
        vocab_size: cfg.vocab_size as i32,
        hidden_size: cfg.hidden_size as i32,
        num_layers: cfg.num_hidden_layers as i32,
        num_heads: 4,
        num_kv_heads: 2,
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
        full_attention_interval: 4,
        partial_rotary_factor: 0.25,
        rope_theta: 10_000.0,
        paged_cache_memory_mb: None,
        paged_block_size: None,
        n_mtp_layers: 0,
    };
    unsafe { mlx_sys::mlx_seed(0x55D0_F1A5) };
    Arc::new(
        mlx_core::models::qwen3_5::dflash2::tiny_dflash2_model_with_block(
            &target,
            mlx_core::models::qwen3_5::dflash2::DFLASH2_DRAFT_PROPOSALS,
        )
        .unwrap(),
    )
}

/// Regression Test 19 (PR #517 Codex P2): When a short exclusive DFlash2
/// speculative turn starts on in-RAM `LayerKVPool` (e.g., an image turn or
/// omitted rest-of-window budget turn) and generation crosses `LayerKVPool`'s
/// physical ceiling mid-speculation, `BarrierKvReclaimer::ensure_kv_headroom`
/// MUST migrate live KV to `SsdKvPool` (instead of letting
/// `reserve_cycle_lookahead` return `Ok(false)` / exhaust), disable tree verify
/// near the physical boundary and once on `SsdKvPool`, record evicted parked
/// peers in `evicted_barrier_seqs`, and continue DFlash2 verify/commit/decode
/// past `physical_limit` with 100% bit-exact parity against an in-RAM reference.
#[test]
fn ssd_kv_speculative_barrier_migrates_mid_turn_when_outgrowing_ram_pool() {
    use mlx_core::engine::backend::DsparkStepper;
    use mlx_core::engine::plan::SpeculativeKind;

    if !metal_ssd_kv_available() {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 1301u64;
    let salt_b = 1302u64;
    let draft = synthetic_ssd_kv_draft(c);

    // Part A: Direct `DraftStepper` + `BarrierKvReclaimer` boundary & migration
    // parity (`physical_window = 185`, `virtual_window = 512`, `hot_slots = 36`).
    let physical_window = 185u32;
    let virtual_window = 512u32;
    let ssd_plan = make_ssd_plan(c, virtual_window, physical_window, 36);
    // 10 physical blocks (320 tokens) lets parked Peer B (seq 2, 3 blocks) and
    // Owner A (seq 1, 6 blocks = 181 tokens) both stay live in `LayerKVPool`
    // simultaneously before Owner A crosses `physical_window = 185`.
    let mut cand = build_inner(
        dir,
        c,
        10,
        10,
        physical_window,
        Some(ssd_plan),
        virtual_window as usize,
    );
    cand.in_chat_barrier = true;
    cand.set_draft(Some(Arc::clone(&draft))).unwrap();

    let mut reference = build_inner(
        dir,
        c,
        16,
        16,
        virtual_window,
        None,
        virtual_window as usize,
    );
    reference.in_chat_barrier = true;
    reference.set_draft(Some(Arc::clone(&draft))).unwrap();

    // Park idle Peer B (seq 2, 64 prompt + 4 decode = 68 tokens) in `cand.rows`.
    cand.activate_paged_seq(2).unwrap();
    let peer_b_prompt = varied_tokens(64, 0x2B2B_3C3C_4D4D_5E5E, c.vocab_size);
    let _ = run_paged_turn(&mut cand, &peer_b_prompt, 4, salt_b);
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());

    // Activate Owner A (seq 1) with DFlash2 taps armed, parking Peer B in `rows[&2]`.
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    assert!(cand.rows.contains_key(&2), "Peer B must be parked in rows");
    cand.decoder.draft_taps_on(&draft).unwrap();
    reference.decoder.draft_taps_on(&draft).unwrap();

    // Prefill 160 tokens (`160 + 16 = 176 <= 185`) first to verify tree verify
    // stays eligible while > 16 tokens below `physical_limit`.
    let prompt_160 = varied_tokens(160, 0x1919_2A2A_3B3B_4C4C, c.vocab_size);
    let prefix_c1 = cand
        .prime_prefix_state(&prompt_160, true, 32, &[], salt_a)
        .unwrap();
    let prefix_r1 = reference
        .prime_prefix_state(&prompt_160, true, 32, &[], salt_a)
        .unwrap();
    assert_eq!(prefix_c1.effective_cached_prefix_len(), 0);
    assert_eq!(prefix_r1.effective_cached_prefix_len(), 0);
    let p1_c = cand
        .paged_prefill(&prompt_160, &prefix_c1, gpu_stream())
        .unwrap();
    let p1_r = reference
        .paged_prefill(&prompt_160, &prefix_r1, gpu_stream())
        .unwrap();
    assert_logits_bit_exact(&p1_c, &p1_r, "Test 19 Part A initial 160-token prefill");
    assert!(cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none());
    {
        let mut stepper = cand
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("draft_stepper must be Some");
        stepper.set_tree_enabled_for_test(true);
        assert!(
            stepper.supports_tree_verify(),
            "tree verify must remain allowed when 160 + 16 <= physical_limit (185)"
        );
    }

    // Advance Owner A to `181` tokens (`physical_limit - 4`, 21 more tokens)
    // still inside `LayerKVPool`, right next to `physical_limit = 185`.
    cand.finalize_paged_turn(true, salt_a);
    reference.finalize_paged_turn(true, salt_a);
    let mut prompt_181 = prompt_160.clone();
    prompt_181.extend(varied_tokens(21, 0x5D5D_6E6E_7F7F_8080, c.vocab_size));
    assert_eq!(prompt_181.len(), 181);
    cand.decoder.draft_taps_on(&draft).unwrap();
    reference.decoder.draft_taps_on(&draft).unwrap();
    let prefix_c2 = cand
        .prime_prefix_state(&prompt_181, true, 32, &[], salt_a)
        .unwrap();
    let prefix_r2 = reference
        .prime_prefix_state(&prompt_181, true, 32, &[], salt_a)
        .unwrap();
    assert_eq!(prefix_c2.effective_cached_prefix_len(), 160);
    assert_eq!(prefix_r2.effective_cached_prefix_len(), 160);
    let p2_c = cand
        .paged_prefill(&prompt_181[160..], &prefix_c2, gpu_stream())
        .unwrap();
    let p2_r = reference
        .paged_prefill(&prompt_181[160..], &prefix_r2, gpu_stream())
        .unwrap();
    assert_logits_bit_exact(&p2_c, &p2_r, "Test 19 Part A 181-token boundary prefill");
    assert!(
        cand.decoder.paged.is_some() && cand.decoder.ssd_kv.is_none(),
        "181-token prompt (<= physical_limit 185) must stay on in-RAM LayerKVPool before speculation"
    );
    assert!(
        cand.rows.contains_key(&2),
        "Peer B must still be parked before migration"
    );

    // Cross `physical_limit` mid-speculation inside `DraftStepper`:
    // 1. Boundary guard disables tree verify (`181 + 16 = 197 > 185`) while still in RAM.
    // 2. `reserve_cycle_lookahead(8)` (`181 + 8 = 189 > 185 <= 512`) triggers live
    //    migration `LayerKVPool -> SsdKvPool` and returns `Ok(true)` (NOT `Ok(false)`!).
    // 3. `supports_tree_verify()` stays `false` on `SsdKvPool`.
    // 4. 8-row `verify` (`181..189`, crossing `physical_limit`) + `commit(5, 8)`
    //    (rolling back to `186`) matches large in-RAM reference bit-exact!
    let verify_tokens = varied_tokens(8, 0x9191_A2A2_B3B3_C4C4, c.vocab_size);
    {
        let mut cand_stepper = cand
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("cand draft_stepper");
        let mut ref_stepper = reference
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("ref draft_stepper");

        cand_stepper.set_tree_enabled_for_test(true);
        assert!(
            !cand_stepper.supports_tree_verify(),
            "tree verify must be disabled within 16 tokens of physical_limit when ssd_kv_plan is active"
        );
        assert!(
            !cand_stepper.supports_sampled_tree_verify(),
            "sampled tree verify must be disabled within 16 tokens of physical_limit"
        );

        let cand_reserved = cand_stepper
            .reserve_cycle_lookahead(decoder::DRAFT_VERIFY_ROWS)
            .expect("reserve_cycle_lookahead must migrate cleanly to SsdKvPool");
        let ref_reserved = ref_stepper
            .reserve_cycle_lookahead(decoder::DRAFT_VERIFY_ROWS)
            .unwrap();
        assert!(
            cand_reserved,
            "reserve_cycle_lookahead crossing physical_limit must migrate and return Ok(true), not exhaust"
        );
        assert!(ref_reserved);
        assert!(
            cand_stepper.decoder().paged.is_none() && cand_stepper.decoder().ssd_kv.is_some(),
            "reserve_cycle_lookahead must have migrated live KV from LayerKVPool to SsdKvPool"
        );
        assert!(
            !cand_stepper.supports_tree_verify(),
            "supports_tree_verify must stay false once migrated onto SsdKvPool"
        );
        assert!(
            !cand_stepper.supports_sampled_tree_verify(),
            "supports_sampled_tree_verify must stay false once migrated onto SsdKvPool"
        );

        let cand_out = cand_stepper.verify(&verify_tokens).unwrap();
        let ref_out = ref_stepper.verify(&verify_tokens).unwrap();
        for row in 0..8i64 {
            let c_row = cand_out.logits.slice_axis(1, row, row + 1).unwrap();
            let r_row = ref_out.logits.slice_axis(1, row, row + 1).unwrap();
            assert_logits_bit_exact(&c_row, &r_row, &format!("Test 19 Part A verify row {row}"));
        }

        // Roll back 8 -> keep 5 (`181 + 5 = 186 > physical_limit = 185`).
        cand_stepper.commit(5, 8).unwrap();
        ref_stepper.commit(5, 8).unwrap();
    }

    assert!(
        cand.decoder.paged.is_none()
            && cand.decoder.ssd_kv.is_some()
            && !cand.paged_restore_pending,
        "SsdKvPool must stay installed after speculative migration + commit"
    );
    assert_eq!(
        cand.ssd_kv_owner,
        Some((1, salt_a)),
        "mid-speculation migration must bind ssd_kv_owner to (active_seq, salt)"
    );
    assert!(
        !cand.rows.contains_key(&2),
        "parked Peer B must be evicted from rows during mid-speculation SSD KV migration"
    );
    assert!(
        cand.evicted_barrier_seqs.contains(&2),
        "evicted parked Peer B must be recorded in evicted_barrier_seqs for draft-lane cleanup"
    );
    assert_eq!(cand.decoder.history.len(), 186);
    assert_eq!(reference.decoder.history.len(), 186);
    assert_eq!(
        cand.decoder.ssd_kv.as_ref().unwrap().request_tokens().len(),
        186
    );

    // Follow with 6 AR decode steps past `physical_limit` (`186..192`) and verify
    // 100% bit-exact BF16/F32 parity on every single step.
    let ar_tokens = varied_tokens(6, 0xD5D5_E6E6_F7F7_0808, c.vocab_size);
    for (step_idx, &tok) in ar_tokens.iter().enumerate() {
        let cl = cand.decoder.step(tok).unwrap();
        let rl = reference.decoder.step(tok).unwrap();
        assert_logits_bit_exact(
            &cl,
            &rl,
            &format!("Test 19 Part A post-migration AR step {step_idx}"),
        );
    }

    // Part B: Full end-to-end `ChatBackend::run_paged_turn` with DFlash2
    // speculative decoding + synthesized rest-of-window budget (`max_new_tokens_is_default: Some(true)`)
    // starting in `LayerKVPool` near `physical_limit` and generating past
    // `physical_limit` through real `run_paged_speculative_decode` -> `run_dspark_turn`.
    let mut cand_e2e = build_inner(
        dir,
        c,
        10,
        10,
        physical_window,
        Some(ssd_plan),
        virtual_window as usize,
    );
    cand_e2e.decoder.weights.plan.direct = true;
    cand_e2e.in_chat_barrier = true;
    cand_e2e.set_draft(Some(Arc::clone(&draft))).unwrap();

    let mut ref_e2e = build_inner(
        dir,
        c,
        16,
        16,
        virtual_window,
        None,
        virtual_window as usize,
    );
    ref_e2e.decoder.weights.plan.direct = true;
    ref_e2e.in_chat_barrier = true;
    ref_e2e.set_draft(Some(Arc::clone(&draft))).unwrap();

    // Park Peer B (seq 2) with a live draft lane so we verify
    // `run_paged_speculative_decode` cleans up Peer B's draft lane after migration!
    cand_e2e.activate_paged_seq(2).unwrap();
    cand_e2e.begin_draft_turn(2).unwrap();
    let _ = run_paged_turn(&mut cand_e2e, &peer_b_prompt, 4, salt_b);
    assert!(cand_e2e.draft_lane_context(2).is_some());

    // Prompt of 176 tokens (`176 + 8 = 184 <= physical_limit = 185`, so BOTH
    // `prime_prefix_state` AND `admit_paged_speculative_decode` stay in RAM),
    // generating 16 tokens (`176 + 16 = 192 > 185`) with synthesized default
    // rest-of-window budget so migration triggers strictly mid-speculation
    // inside `DraftStepper` -> `BarrierKvReclaimer`.
    let e2e_prompt = varied_tokens(176, 0xCAFE_5555_6666_7777, c.vocab_size);
    assert!(
        e2e_prompt.len() + decoder::DRAFT_VERIFY_ROWS <= physical_window as usize,
        "initial admission lookahead must fit in LayerKVPool so migration happens mid-speculation"
    );
    cand_e2e.activate_paged_seq(1).unwrap();
    ref_e2e.activate_paged_seq(1).unwrap();
    assert!(cand_e2e.decoder.paged.is_some() && cand_e2e.decoder.ssd_kv.is_none());
    assert!(cand_e2e.rows.contains_key(&2));

    let run_spec_turn = |inner: &mut Inner| {
        let tok = Arc::clone(&inner.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-a".to_string()),
            max_new_tokens: Some(16),
            max_new_tokens_is_default: Some(true),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            enable_mtp: Some(true),
            report_performance: Some(true),
            ..Default::default()
        };
        assert_eq!(chat_cfg.explicit_max_new_tokens(), None);
        let mut params = inner.resolve_params(&chat_cfg);
        params.cache_salt = salt_a;
        params.reuse_cache = true;
        params.max_new_tokens = 16;
        let thinking = inner.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &e2e_prompt,
            tokenizer: &tok,
            eos_id: 0,
            config: &chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        ChatBackend::run_paged_turn(inner, &mut whole_args)
    };

    let cand_out = run_spec_turn(&mut cand_e2e)
        .expect("end-to-end speculative barrier turn crossing physical_limit must migrate cleanly");
    let ref_out = run_spec_turn(&mut ref_e2e).expect("reference speculative turn must succeed");
    let (TurnOutput::Complete(cand_res), TurnOutput::Complete(ref_res)) = (cand_out, ref_out)
    else {
        panic!("expected non-streaming TurnOutput::Complete");
    };

    assert!(
        cand_res
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "end-to-end turn must execute DFlash2 speculative verify cycles across physical_limit"
    );
    assert_eq!(cand_res.num_tokens, 16);
    assert_eq!(cand_res.raw_text, ref_res.raw_text);
    assert!(
        cand_e2e.decoder.history.len() > physical_window as usize,
        "end-to-end speculative generation must cross physical_limit ({physical_window})"
    );
    assert_eq!(
        cand_e2e.decoder.history, ref_e2e.decoder.history,
        "mid-speculation migrated SSD KV turn must match large in-RAM reference token-for-token"
    );
    assert!(
        cand_e2e.decoder.paged.is_none()
            && cand_e2e.decoder.ssd_kv.is_some()
            && !cand_e2e.paged_restore_pending,
        "end-to-end speculative turn must finish migrated onto SsdKvPool"
    );
    assert_eq!(cand_e2e.ssd_kv_owner, Some((1, salt_a)));
    assert!(
        !cand_e2e.rows.contains_key(&2),
        "parked Peer B must be evicted on mid-speculation SSD KV migration"
    );
    assert!(
        cand_e2e.draft_lane_context(2).is_none(),
        "run_paged_speculative_decode must clean up evicted Peer B's draft lane"
    );

    // Part C: Dynamic `LayerKVPool` capped by host headroom BELOW `physical_limit`
    // (`initial = 6` blocks = 192 tokens, `max = 10` blocks = 320 tokens,
    // `physical_window = 320`, headroom probe capped at 6 blocks): when
    // `plan_barrier_kv_step` returns `BarrierHeadroom::Unfulfillable` at
    // `target_tokens = 196 <= 320`, `BarrierKvReclaimer::ensure_kv_headroom`
    // MUST still migrate live KV to `SsdKvPool` and return `Ok(true)`.
    let dyn_physical = 320u32;
    let dyn_plan = make_ssd_plan(c, virtual_window, dyn_physical, 36);
    let mut cand_dyn = build_inner(
        dir,
        c,
        6,
        10,
        dyn_physical,
        Some(dyn_plan),
        virtual_window as usize,
    );
    {
        let adapter = cand_dyn.decoder.paged.as_mut().unwrap();
        adapter.set_extent_growth(1);
        adapter.set_grow_headroom_probe_override(Some(Arc::new(|req| Ok(req.min(6)))));
    }
    cand_dyn.in_chat_barrier = true;
    cand_dyn.set_draft(Some(Arc::clone(&draft))).unwrap();
    cand_dyn.activate_paged_seq(1).unwrap();
    cand_dyn.decoder.draft_taps_on(&draft).unwrap();
    let dyn_prompt = varied_tokens(188, 0xABCD_1234_5678_90EF, c.vocab_size);
    let dyn_prefix = cand_dyn
        .prime_prefix_state(&dyn_prompt, true, 32, &[], salt_a)
        .unwrap();
    assert_eq!(dyn_prefix.effective_cached_prefix_len(), 0);
    let _ = cand_dyn
        .paged_prefill(&dyn_prompt, &dyn_prefix, gpu_stream())
        .unwrap();
    assert!(cand_dyn.decoder.paged.is_some() && cand_dyn.decoder.ssd_kv.is_none());
    {
        let mut stepper = cand_dyn
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("dyn draft_stepper");
        let reserved = stepper
            .reserve_cycle_lookahead(decoder::DRAFT_VERIFY_ROWS)
            .expect("headroom-capped dynamic pool must fall back to SSD KV migration");
        assert!(
            reserved,
            "Unfulfillable dynamic RAM growth with active ssd_kv_plan must migrate and return Ok(true)"
        );
        assert!(stepper.decoder().paged.is_none() && stepper.decoder().ssd_kv.is_some());
    }
    assert_eq!(cand_dyn.ssd_kv_owner, Some((1, salt_a)));
}

/// Regression Test 20 (R7 #2): When a healthy `SsdKvPool` is active for Owner A
/// and a sibling model leaves insufficient RAM runway headroom to restore
/// `LayerKVPool`, an incoming short turn (from peer Owner B via both
/// `prime_prefix_state` + `abort_paged_turn` and `ChatBackend::run_paged_turn`,
/// or a non-warm short turn from Owner A itself) MUST be declined BEFORE
/// shutting down or dropping `SsdKvPool`. Owner A keeps its healthy warm
/// `SsdKvPool` + parked state intact and resumes bit-exact; meanwhile explicit
/// `reset_caches(ResetScope::Command)` still drops `SsdKvPool` under sibling
/// pressure (setting `paged_restore_pending = true`).
#[test]
fn ssd_kv_short_peer_turn_headroom_refusal_preserves_healthy_ssd_owner() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 1401u64;
    let salt_b = 1402u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    let initial_pool_bytes = cand
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .pool_allocated_bytes()
        .unwrap();
    cand._pool_guard = Some(mlx_core::cache_limit::coordinator().register_pool(initial_pool_bytes));

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;

    // 1. Establish a warm SsdKvPool session for Owner A (seq 1): 240 prompt + 4 decode = 244 tokens.
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let a_turn1 = varied_tokens(240, 0x1401_2502_3603_4704, c.vocab_size);
    let (_, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &a_turn1, 4, salt_a);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &a_turn1, 4, salt_a);
    assert_eq!(cand_c1, 0);
    assert_eq!(cand_g1, ref_g1);
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 20 Owner A Turn 1 prefill");
    for (i, (cl, rl)) in cand_d1.iter().zip(ref_d1.iter()).enumerate() {
        assert_logits_bit_exact(cl, rl, &format!("Test 20 Owner A Turn 1 decode {i}"));
    }
    let a_frontier = a_turn1.len() + cand_g1.len();
    assert_eq!(a_frontier, 244);
    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));

    // 2. Configure a finite `hard_budget_bytes` (`ceiling_bytes() > 0`) and
    //    register a sibling pool guard leaving strictly less headroom than
    //    `runway_blocks * bytes_per_block + RESTORE_STAGING_BYTES`.
    mlx_core::array::memory::clear_cache();
    let pool_plan = cand.memory_plan.pool.unwrap();
    let runway_bytes = u64::from(pool_plan.runway_blocks)
        .saturating_mul(pool_plan.bytes_per_block)
        .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES);
    let live = memory::live_memory().expect("Metal live_memory must be readable");
    let reserves = 768u64 << 20;
    let target_ceiling = live
        .active_bytes
        .saturating_add(runway_bytes)
        .saturating_add(128 << 20);
    cand.memory_plan.hard_budget_bytes = target_ceiling.saturating_add(reserves);
    assert_eq!(cand.memory_plan.ceiling_bytes(), target_ceiling);

    let sibling_guard = mlx_core::cache_limit::coordinator().register_pool(512 << 20);

    let short_prompt = varied_tokens(64, 0x5805_6906_7A07_8B08, c.vocab_size);

    // 3(a). Owner B (seq 2) parks Owner A in `cand.rows[&1]` and submits a short
    //       turn via `prime_prefix_state` + `abort_paged_turn`.
    cand.activate_paged_seq(2).unwrap();
    assert_eq!(cand.active_seq, Some(2));
    assert!(cand.rows.contains_key(&1), "Owner A must be parked in rows");

    let err_prime = cand
        .prime_prefix_state(&short_prompt, true, 32, &[], salt_b)
        .err()
        .expect("short peer turn under sibling pressure must decline before dropping SsdKvPool");
    assert!(
        err_prime
            .reason
            .contains("Qwen4 paged KV pool restore declined"),
        "expected paged restore headroom refusal, got: {}",
        err_prime.reason
    );
    cand.abort_paged_turn();

    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending,
        "(a) headroom refusal on short peer turn must keep Owner A's SsdKvPool intact"
    );
    assert!(
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .check_writer_health()
            .is_ok(),
        "(a) Owner A's SsdKvPool writer must remain healthy (not shut down)"
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert!(cand.rows.contains_key(&1));
    assert_eq!(cand.active_seq, None);

    // 3(b). Owner B (seq 2) submits a short turn through real `ChatBackend::run_paged_turn`.
    cand.activate_paged_seq(2).unwrap();
    assert!(cand.rows.contains_key(&1));
    {
        let tok = Arc::clone(&cand.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-b".to_string()),
            max_new_tokens: Some(4),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut params = cand.resolve_params(&chat_cfg);
        params.cache_salt = salt_b;
        params.reuse_cache = true;
        params.max_new_tokens = 4;
        let thinking = cand.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &short_prompt,
            tokenizer: &tok,
            eos_id: 0,
            config: &chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        let err_turn = ChatBackend::run_paged_turn(&mut cand, &mut whole_args)
            .err()
            .expect("run_paged_turn for short peer turn must decline under sibling pressure");
        assert!(
            err_turn
                .reason
                .contains("Qwen4 paged KV pool restore declined"),
            "expected paged restore headroom refusal on run_paged_turn, got: {}",
            err_turn.reason
        );
    }
    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending,
        "(b) run_paged_turn refusal must preserve Owner A's SsdKvPool"
    );
    assert!(
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .check_writer_health()
            .is_ok()
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert!(cand.rows.contains_key(&1));
    assert_eq!(cand.active_seq, None);

    // 3(c). Owner A (seq 1) submits a non-warm short turn (`reuse_cache = false`)
    //       under sibling pressure: `preserve_warm_ssd_on_abort` must ALSO keep
    //       Owner A's warm `SsdKvPool` and `decoder.history` intact!
    cand.activate_paged_seq(1).unwrap();
    assert_eq!(cand.decoder.history.len(), a_frontier);
    {
        let tok = Arc::clone(&cand.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-a".to_string()),
            max_new_tokens: Some(4),
            temperature: Some(0.0),
            reuse_cache: Some(false),
            ..Default::default()
        };
        let mut params = cand.resolve_params(&chat_cfg);
        params.cache_salt = salt_a;
        params.reuse_cache = false;
        params.max_new_tokens = 4;
        let thinking = cand.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &short_prompt,
            tokenizer: &tok,
            eos_id: 0,
            config: &chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        let err_self_short = ChatBackend::run_paged_turn(&mut cand, &mut whole_args)
            .err()
            .expect(
                "owner A short turn under sibling pressure must decline before dropping SsdKvPool",
            );
        assert!(
            err_self_short
                .reason
                .contains("Qwen4 paged KV pool restore declined"),
            "expected paged restore headroom refusal on owner A short turn, got: {}",
            err_self_short.reason
        );
    }
    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending,
        "(c) refused short turn from Owner A must preserve warm SsdKvPool"
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert_eq!(cand.decoder.history.len(), a_frontier);

    // 4. Owner A resumes warm directly from `SsdKvPool` with zero re-prefill and
    //    100% bit-exact logits against the in-RAM reference!
    let mut a_turn2 = a_turn1.clone();
    a_turn2.extend_from_slice(&cand_g1);
    assert_eq!(a_turn2.len(), a_frontier);
    a_turn2.extend(varied_tokens(80, 0x9C09_AD0A_BE0B_CF0C, c.vocab_size));

    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &a_turn2, 4, salt_a);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &a_turn2, 4, salt_a);
    assert_eq!(
        cand_c2, a_frontier,
        "Owner A must resume warm from preserved SsdKvPool at exact frontier"
    );
    assert_eq!(ref_c2, a_frontier);
    assert_eq!(cand_g2, ref_g2);
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 20 Owner A Turn 2 prefill");
    for (i, (cl, rl)) in cand_d2.iter().zip(ref_d2.iter()).enumerate() {
        assert_logits_bit_exact(cl, rl, &format!("Test 20 Owner A Turn 2 decode {i}"));
    }

    // 5. Explicit `reset_caches(ResetScope::Command)` MUST STILL drop `SsdKvPool`
    //    even under sibling pressure (setting `paged_restore_pending = true`).
    let reset_err = cand.reset_caches(ResetScope::Command).expect_err(
        "explicit reset_caches must still report restore refusal under sibling pressure",
    );
    assert!(
        reset_err
            .reason
            .contains("Qwen4 paged KV pool restore declined"),
        "expected paged restore refusal from reset_caches, got: {}",
        reset_err.reason
    );
    assert!(
        cand.decoder.ssd_kv.is_none()
            && cand.decoder.paged.is_none()
            && cand.ssd_kv_owner.is_none()
            && cand.paged_restore_pending,
        "explicit reset_caches must still tear down SsdKvPool and mark paged_restore_pending under sibling pressure"
    );

    // Releasing sibling pressure lets `reset_caches(Command)` restore `LayerKVPool`.
    drop(sibling_guard);
    cand.reset_caches(ResetScope::Command).unwrap();
    assert!(
        cand.decoder.paged.is_some()
            && cand.decoder.ssd_kv.is_none()
            && !cand.paged_restore_pending
    );
}

/// Regression Test 21 (R7 #3): When Owner B initiates an `SsdKvPool` handoff
/// while Owner A holds a warm session with spilled/dirty blocks and cancellation
/// trips DURING `writer.drain()` inside `SsdKvPool::reset_cancellable`,
/// `activate_ssd_kv_checked` MUST return the cancellation error pre-commit
/// WITHOUT zeroing `planes`, clearing `tokens`, resetting layers, or switching
/// `ssd_kv_owner`. After clearing cancellation, Owner A resumes warm from
/// `SsdKvPool` with 100% bit-exact logits.
#[test]
fn ssd_kv_handoff_cancel_during_writer_drain_preserves_current_owner() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 1501u64;
    let salt_b = 1502u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;

    // 1. Establish warm SsdKvPool session for Owner A (seq 1) with heavy spill
    //    (240 prompt + 4 decode = 244 tokens; hot_slots = 36 -> 144 hot tokens).
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let a_turn1 = varied_tokens(240, 0x1501_2602_3703_4804, c.vocab_size);
    let (_, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &a_turn1, 4, salt_a);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &a_turn1, 4, salt_a);
    assert_eq!(cand_c1, 0);
    assert_eq!(cand_g1, ref_g1);
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 21 Owner A Turn 1 prefill");
    for (i, (cl, rl)) in cand_d1.iter().zip(ref_d1.iter()).enumerate() {
        assert_logits_bit_exact(cl, rl, &format!("Test 21 Owner A Turn 1 decode {i}"));
    }
    let a_frontier = a_turn1.len() + cand_g1.len();
    assert_eq!(a_frontier, 244);
    assert!(cand.decoder.ssd_kv.is_some() && cand.decoder.paged.is_none());
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert!(
        cand.decoder.ssd_kv.as_ref().unwrap().stats().evictions > 0,
        "Owner A session must have spilled/dirty blocks on SSD"
    );

    // Snapshot Owner A's BF16 index rows from `planes` to prove `planes` are NOT zeroed.
    let index_snapshot_before: Vec<u16> = cand
        .decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .index_rows_ref(0, 8)
        .unwrap()
        .to_uint16_native()
        .unwrap();
    assert!(
        index_snapshot_before.iter().any(|&bits| bits != 0),
        "Owner A's index plane must be non-zero before handoff"
    );

    let b_long = varied_tokens(240, 0x5905_6A06_7B07_8C08, c.vocab_size);
    let cancel_flag = Arc::new(AtomicBool::new(false));

    // 2(a). Owner B (seq 2) parks Owner A in `cand.rows[&1]` and submits a long
    //       turn via `prime_prefix_state` + `abort_paged_turn`, with cancellation
    //       tripped deterministically DURING `writer.drain()`.
    cand.activate_paged_seq(2).unwrap();
    assert_eq!(cand.active_seq, Some(2));
    assert!(cand.rows.contains_key(&1), "Owner A must be parked in rows");
    cand.decoder.cancelled = Some(Arc::clone(&cancel_flag));

    let drain_hook_fired = Arc::new(AtomicBool::new(false));
    {
        let flag_for_hook = Arc::clone(&cancel_flag);
        let fired_for_hook = Arc::clone(&drain_hook_fired);
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .set_writer_drain_hook_for_test(move || {
                fired_for_hook.store(true, Ordering::Release);
                flag_for_hook.store(true, Ordering::Release);
            });
    }

    let err_prime = cand
        .prime_prefix_state(&b_long, true, 32, &[], salt_b)
        .err()
        .expect("cancel during writer.drain must abort Owner B's SSD KV handoff");
    assert!(
        drain_hook_fired.load(Ordering::Acquire),
        "cancellation must have been tripped inside writer.drain()"
    );
    assert!(
        err_prime.reason.contains("cancelled"),
        "expected cancellation error, got: {}",
        err_prime.reason
    );
    cand.abort_paged_turn();
    cand.decoder.cancelled = None;

    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending,
        "(a) cancel during writer.drain must preserve Owner A's SsdKvPool"
    );
    assert_eq!(
        cand.ssd_kv_owner,
        Some((1, salt_a)),
        "(a) cancel during writer.drain must not switch ssd_kv_owner"
    );
    assert!(
        cand.rows.contains_key(&1),
        "(a) cancel during writer.drain must preserve Owner A's parked DecoderState"
    );
    assert_eq!(cand.active_seq, None);
    assert_eq!(
        cand.decoder.ssd_kv.as_ref().unwrap().request_tokens().len(),
        a_frontier,
        "(a) SsdKvPool recorded tokens must stay untouched"
    );
    assert!(
        cand.decoder.ssd_kv.as_ref().unwrap().has_cold_blocks(0),
        "(a) SsdKvPool layer cold metadata must stay untouched"
    );
    let index_snapshot_after_a: Vec<u16> = cand
        .decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .index_rows_ref(0, 8)
        .unwrap()
        .to_uint16_native()
        .unwrap();
    assert_eq!(
        index_snapshot_after_a, index_snapshot_before,
        "(a) SsdKvPool Metal planes must NOT be zeroed when cancelled during writer.drain()"
    );

    // 2(b). Also verify Owner B's long turn through real `ChatBackend::run_paged_turn`
    //       cancelled during `writer.drain()` preserves Owner A identically.
    cancel_flag.store(false, Ordering::Release);
    drain_hook_fired.store(false, Ordering::Release);
    cand.activate_paged_seq(2).unwrap();
    assert!(cand.rows.contains_key(&1));
    cand.decoder.cancelled = Some(Arc::clone(&cancel_flag));
    {
        let flag_for_hook = Arc::clone(&cancel_flag);
        let fired_for_hook = Arc::clone(&drain_hook_fired);
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .set_writer_drain_hook_for_test(move || {
                fired_for_hook.store(true, Ordering::Release);
                flag_for_hook.store(true, Ordering::Release);
            });
    }
    {
        let tok = Arc::clone(&cand.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-b".to_string()),
            max_new_tokens: Some(4),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut params = cand.resolve_params(&chat_cfg);
        params.cache_salt = salt_b;
        params.reuse_cache = true;
        params.max_new_tokens = 4;
        let thinking = cand.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &b_long,
            tokenizer: &tok,
            eos_id: 0,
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
        let err_turn = ChatBackend::run_paged_turn(&mut cand, &mut whole_args)
            .err()
            .expect("run_paged_turn cancelled during writer.drain must fail");
        assert!(drain_hook_fired.load(Ordering::Acquire));
        assert!(
            err_turn.reason.contains("cancelled"),
            "expected cancellation error on run_paged_turn, got: {}",
            err_turn.reason
        );
    }
    cand.decoder.cancelled = None;
    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert!(cand.rows.contains_key(&1));
    assert_eq!(cand.active_seq, None);

    // 2(c). Also verify Owner A (seq 1) submitting a non-warm long turn
    //       (`reuse = false`) cancelled during `writer.drain()` preserves its
    //       own warm `SsdKvPool` and `decoder.history` via `preserve_warm_ssd_on_abort`.
    cancel_flag.store(false, Ordering::Release);
    drain_hook_fired.store(false, Ordering::Release);
    cand.activate_paged_seq(1).unwrap();
    assert_eq!(cand.decoder.history.len(), a_frontier);
    cand.decoder.cancelled = Some(Arc::clone(&cancel_flag));
    {
        let flag_for_hook = Arc::clone(&cancel_flag);
        let fired_for_hook = Arc::clone(&drain_hook_fired);
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .set_writer_drain_hook_for_test(move || {
                fired_for_hook.store(true, Ordering::Release);
                flag_for_hook.store(true, Ordering::Release);
            });
    }
    let err_self = cand
        .prime_prefix_state(&b_long, false, 32, &[], salt_a)
        .err()
        .expect("Owner A non-warm long turn cancelled during writer.drain must fail");
    assert!(drain_hook_fired.load(Ordering::Acquire));
    assert!(err_self.reason.contains("cancelled"));
    cand.abort_paged_turn();
    cand.decoder.cancelled = None;

    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert_eq!(cand.decoder.history.len(), a_frontier);
    let index_snapshot_after_c: Vec<u16> = cand
        .decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .index_rows_ref(0, 8)
        .unwrap()
        .to_uint16_native()
        .unwrap();
    assert_eq!(index_snapshot_after_c, index_snapshot_before);

    // 3. Clear cancellation and resume Owner A warm from `SsdKvPool`:
    //    MUST hit exact 244-token frontier (zero re-prefill) and match reference bit-exact!
    let mut a_turn2 = a_turn1.clone();
    a_turn2.extend_from_slice(&cand_g1);
    assert_eq!(a_turn2.len(), a_frontier);
    a_turn2.extend(varied_tokens(80, 0x9D09_AE0A_BF0B_C00C, c.vocab_size));

    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &a_turn2, 4, salt_a);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &a_turn2, 4, salt_a);
    assert_eq!(
        cand_c2, a_frontier,
        "Owner A must resume warm from SsdKvPool at exact frontier after cancelled handoffs"
    );
    assert_eq!(ref_c2, a_frontier);
    assert_eq!(cand_g2, ref_g2);
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 21 Owner A Turn 2 prefill");
    for (i, (cl, rl)) in cand_d2.iter().zip(ref_d2.iter()).enumerate() {
        assert_logits_bit_exact(cl, rl, &format!("Test 21 Owner A Turn 2 decode {i}"));
    }
}

/// Regression Test 22: Zero-TOCTOU atomic `deactivate_ssd_kv_for_incoming_turn`
/// + out-of-lock `SsdKvDetachedIo` thread join.
///
/// 1. Establishes a warm `SsdKvPool` session for Owner A with finite
///    `memory_plan.hard_budget_bytes` and plenty of initial headroom (so any
///    pre-quiesce check WOULD pass).
/// 2. Uses `set_writer_drain_hook_for_test` to register a large sibling pool
///    guard **DURING `quiesce_for_reset()`** (between quiesce and acquiring
///    `pool_growth_lock()`): both `prime_prefix_state` + `abort_paged_turn` and
///    `ChatBackend::run_paged_turn` for Owner B MUST decline under the single
///    `pool_growth_lock()` critical section while leaving Owner A's `SsdKvPool`,
///    `WriteBehind`, `ReadPool`, `ssd_kv_owner`, and parked row 100% alive and
///    usable.
/// 3. Owner A immediately continues warm on its STILL-LIVE `SsdKvPool` across
///    additional evictions/writes through the still-running `WriteBehind` with
///    100% bit-exact logits against the in-RAM reference.
/// 4. Once sibling pressure clears so headroom DOES pass, verifies with
///    `set_writer_shutdown_barrier_for_test` that
///    `deactivate_ssd_kv_for_incoming_turn` drops `SsdKvDetachedIo` (joining
///    `WriteBehind` + `ReadPool`) strictly OUTSIDE `pool_growth_lock()`
///    (`paged::try_lock_pool_growth_for_test() == true` at the barrier) and
///    restores `LayerKVPool` cleanly for Owner B's short turn (bit-exact).
#[test]
fn ssd_kv_short_peer_turn_sibling_growth_during_quiesce_preserves_healthy_ssd_owner() {
    if !metal_ssd_kv_available() {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let salt_a = 1601u64;
    let salt_b = 1602u64;

    let ssd_plan = make_ssd_plan(c, 1024, 185, 36);
    let mut cand = build_inner(dir, c, 6, 6, 185, Some(ssd_plan), 1024);
    cand.in_chat_barrier = true;
    let initial_pool_bytes = cand
        .decoder
        .paged
        .as_ref()
        .unwrap()
        .pool_allocated_bytes()
        .unwrap();
    cand._pool_guard = Some(mlx_core::cache_limit::coordinator().register_pool(initial_pool_bytes));

    let mut reference = build_inner(dir, c, 16, 16, 512, None, 1024);
    reference.in_chat_barrier = true;

    // 1. Establish a warm SsdKvPool session for Owner A (seq 1): 240 prompt + 4 decode = 244 tokens.
    cand.activate_paged_seq(1).unwrap();
    reference.activate_paged_seq(1).unwrap();
    let a_turn1 = varied_tokens(240, 0x1601_2702_3803_4904, c.vocab_size);
    let (_, ref_p1, ref_g1, ref_d1) = run_paged_turn(&mut reference, &a_turn1, 4, salt_a);
    let (cand_c1, cand_p1, cand_g1, cand_d1) = run_paged_turn(&mut cand, &a_turn1, 4, salt_a);
    assert_eq!(cand_c1, 0);
    assert_eq!(cand_g1, ref_g1);
    assert_logits_bit_exact(&cand_p1, &ref_p1, "Test 22 Owner A Turn 1 prefill");
    for (i, (cl, rl)) in cand_d1.iter().zip(ref_d1.iter()).enumerate() {
        assert_logits_bit_exact(cl, rl, &format!("Test 22 Owner A Turn 1 decode {i}"));
    }
    let a_frontier = a_turn1.len() + cand_g1.len();
    assert_eq!(a_frontier, 244);
    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert!(
        cand.decoder.ssd_kv.as_ref().unwrap().stats().evictions > 0,
        "Owner A session must have spilled blocks onto SSD"
    );

    // 2. Configure finite `hard_budget_bytes` with 128 MiB spare headroom
    //    (so pre-quiesce headroom WOULD pass before sibling growth arrives).
    mlx_core::array::memory::clear_cache();
    let pool_plan = cand.memory_plan.pool.unwrap();
    let runway_bytes = u64::from(pool_plan.runway_blocks)
        .saturating_mul(pool_plan.bytes_per_block)
        .saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES);
    let live = memory::live_memory().expect("Metal live_memory must be readable");
    let reserves = 768u64 << 20;
    let target_ceiling = live
        .active_bytes
        .saturating_add(runway_bytes)
        .saturating_add(128 << 20);
    cand.memory_plan.hard_budget_bytes = target_ceiling.saturating_add(reserves);
    assert_eq!(cand.memory_plan.ceiling_bytes(), target_ceiling);

    let short_prompt = varied_tokens(64, 0x5A05_6B06_7C07_8D08, c.vocab_size);
    let injected_sibling: Arc<Mutex<Option<mlx_core::cache_limit::PoolCacheLimitGuard>>> =
        Arc::new(Mutex::new(None));
    let drain_hook_fired = Arc::new(AtomicBool::new(false));

    // 3(a). Owner B (seq 2) via `prime_prefix_state` + `abort_paged_turn`:
    //       sibling pool registers 512 MiB DURING `quiesce_for_reset()`!
    cand.activate_paged_seq(2).unwrap();
    assert_eq!(cand.active_seq, Some(2));
    assert!(cand.rows.contains_key(&1), "Owner A must be parked in rows");
    {
        let sibling_slot = Arc::clone(&injected_sibling);
        let fired_slot = Arc::clone(&drain_hook_fired);
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .set_writer_drain_hook_for_test(move || {
                let guard = mlx_core::cache_limit::coordinator().register_pool(512 << 20);
                *sibling_slot.lock().unwrap() = Some(guard);
                fired_slot.store(true, Ordering::Release);
            });
    }

    let err_prime = cand
        .prime_prefix_state(&short_prompt, true, 32, &[], salt_b)
        .err()
        .expect("sibling growth during quiesce_for_reset must decline short peer turn");
    assert!(
        drain_hook_fired.load(Ordering::Acquire),
        "(a) sibling growth must have been injected inside quiesce_for_reset"
    );
    assert!(
        err_prime
            .reason
            .contains("Qwen4 paged KV pool restore declined"),
        "expected paged restore headroom refusal, got: {}",
        err_prime.reason
    );
    cand.abort_paged_turn();

    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending,
        "(a) TOCTOU sibling growth refusal must preserve Owner A's SsdKvPool"
    );
    assert!(
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .check_writer_health()
            .is_ok(),
        "(a) Owner A's WriteBehind worker must remain alive and healthy"
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert!(cand.rows.contains_key(&1));
    assert_eq!(cand.active_seq, None);

    // Clear the sibling guard so pre-quiesce headroom passes again for 3(b).
    *injected_sibling.lock().unwrap() = None;
    drain_hook_fired.store(false, Ordering::Release);

    // 3(b). Owner B (seq 2) via real `ChatBackend::run_paged_turn`:
    //       sibling pool registers 512 MiB DURING `quiesce_for_reset()`!
    cand.activate_paged_seq(2).unwrap();
    assert!(cand.rows.contains_key(&1));
    {
        let sibling_slot = Arc::clone(&injected_sibling);
        let fired_slot = Arc::clone(&drain_hook_fired);
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .set_writer_drain_hook_for_test(move || {
                let guard = mlx_core::cache_limit::coordinator().register_pool(512 << 20);
                *sibling_slot.lock().unwrap() = Some(guard);
                fired_slot.store(true, Ordering::Release);
            });
    }
    {
        let tok = Arc::clone(&cand.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("owner-b".to_string()),
            max_new_tokens: Some(4),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            ..Default::default()
        };
        let mut params = cand.resolve_params(&chat_cfg);
        params.cache_salt = salt_b;
        params.reuse_cache = true;
        params.max_new_tokens = 4;
        let thinking = cand.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Autoregressive,
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &short_prompt,
            tokenizer: &tok,
            eos_id: 0,
            config: &chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        let err_turn = ChatBackend::run_paged_turn(&mut cand, &mut whole_args)
            .err()
            .expect("run_paged_turn must decline when sibling grows during quiesce_for_reset");
        assert!(
            drain_hook_fired.load(Ordering::Acquire),
            "(b) sibling growth must have been injected inside quiesce_for_reset"
        );
        assert!(
            err_turn
                .reason
                .contains("Qwen4 paged KV pool restore declined"),
            "expected paged restore headroom refusal on run_paged_turn, got: {}",
            err_turn.reason
        );
    }

    assert!(
        cand.decoder.ssd_kv.is_some()
            && cand.decoder.paged.is_none()
            && !cand.paged_restore_pending,
        "(b) run_paged_turn TOCTOU refusal must preserve Owner A's SsdKvPool"
    );
    assert!(
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .check_writer_health()
            .is_ok(),
        "(b) Owner A's WriteBehind worker must remain alive and healthy"
    );
    assert_eq!(cand.ssd_kv_owner, Some((1, salt_a)));
    assert!(cand.rows.contains_key(&1));
    assert_eq!(cand.active_seq, None);

    // 4. Owner A immediately continues warm on its STILL-LIVE `SsdKvPool`
    //    (with +160 new tokens -> 404 tokens, forcing additional evictions and
    //    async writes through the still-running `WriteBehind`) while matching
    //    reference logits 100% bit-exact!
    let evictions_before = cand.decoder.ssd_kv.as_ref().unwrap().stats().evictions;
    let writes_before = cand.decoder.ssd_kv.as_ref().unwrap().stats().ssd_writes;

    cand.activate_paged_seq(1).unwrap();
    let mut a_turn2 = a_turn1.clone();
    a_turn2.extend_from_slice(&cand_g1);
    assert_eq!(a_turn2.len(), a_frontier);
    a_turn2.extend(varied_tokens(160, 0x9E09_AF0A_B00B_C10C, c.vocab_size));

    let (ref_c2, ref_p2, ref_g2, ref_d2) = run_paged_turn(&mut reference, &a_turn2, 4, salt_a);
    let (cand_c2, cand_p2, cand_g2, cand_d2) = run_paged_turn(&mut cand, &a_turn2, 4, salt_a);
    assert_eq!(
        cand_c2, a_frontier,
        "Owner A must resume warm from preserved SsdKvPool at exact frontier"
    );
    assert_eq!(ref_c2, a_frontier);
    assert_eq!(cand_g2, ref_g2);
    assert_logits_bit_exact(&cand_p2, &ref_p2, "Test 22 Owner A Turn 2 prefill");
    for (i, (cl, rl)) in cand_d2.iter().zip(ref_d2.iter()).enumerate() {
        assert_logits_bit_exact(cl, rl, &format!("Test 22 Owner A Turn 2 decode {i}"));
    }
    let stats_after = cand.decoder.ssd_kv.as_ref().unwrap().stats();
    assert!(
        stats_after.evictions > evictions_before && stats_after.ssd_writes > writes_before,
        "Owner A continuation must exercise live evictions and async WriteBehind writes (evictions {} -> {}, writes {} -> {})",
        evictions_before,
        stats_after.evictions,
        writes_before,
        stats_after.ssd_writes
    );
    assert!(
        cand.decoder
            .ssd_kv
            .as_ref()
            .unwrap()
            .check_writer_health()
            .is_ok()
    );

    // 5. Release sibling guard so headroom DOES pass, and verify via
    //    `set_writer_shutdown_barrier_for_test` that
    //    `deactivate_ssd_kv_for_incoming_turn` joins `SsdKvDetachedIo`
    //    strictly OUTSIDE `pool_growth_lock()`, then runs Owner B's short turn
    //    bit-exact on the restored `LayerKVPool`.
    *injected_sibling.lock().unwrap() = None;
    mlx_core::array::memory::clear_cache();
    let live_after = memory::live_memory().expect("Metal live_memory must be readable");
    let passing_ceiling = live_after
        .active_bytes
        .saturating_add(runway_bytes)
        .saturating_add(128 << 20);
    cand.memory_plan.hard_budget_bytes = passing_ceiling.saturating_add(reserves);

    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    cand.decoder
        .ssd_kv
        .as_ref()
        .unwrap()
        .set_writer_shutdown_barrier_for_test(Arc::clone(&entered), Arc::clone(&release));

    struct ReleaseOnDrop(Arc<(Mutex<bool>, Condvar)>);
    impl Drop for ReleaseOnDrop {
        fn drop(&mut self) {
            let (mu, cv) = &*self.0;
            let mut go = mu.lock().unwrap_or_else(|e| e.into_inner());
            *go = true;
            cv.notify_all();
        }
    }

    cand.activate_paged_seq(2).unwrap();
    reference.activate_paged_seq(2).unwrap();
    let ((b_cached, b_prefill, b_gen, b_decode), lock_was_free) = std::thread::scope(|scope| {
        let entered_obs = Arc::clone(&entered);
        let release_obs = Arc::clone(&release);
        let observer = scope.spawn(move || {
            let _release_guard = ReleaseOnDrop(release_obs);
            let (mu, cv) = &*entered_obs;
            let mut reached = mu.lock().unwrap();
            while !*reached {
                let (guard, timeout) = cv
                    .wait_timeout(reached, std::time::Duration::from_secs(10))
                    .unwrap();
                assert!(
                    !timeout.timed_out(),
                    "timed out waiting for detached SsdKvPool writer to reach shutdown barrier"
                );
                reached = guard;
            }
            // `deactivate_ssd_kv_for_incoming_turn` is actively joining
            // `SsdKvDetachedIo`; `pool_growth_lock()` MUST already be unlocked.
            paged::try_lock_pool_growth_for_test()
        });

        let turn_out = run_paged_turn(&mut cand, &short_prompt, 4, salt_b);
        let unlocked = observer.join().expect("observer thread must not panic");
        (turn_out, unlocked)
    });

    assert!(
        lock_was_free,
        "pool_growth_lock() must NOT be held while joining SsdKvDetachedIo in deactivate_ssd_kv_for_incoming_turn"
    );
    assert!(
        cand.decoder.paged.is_some()
            && cand.decoder.ssd_kv.is_none()
            && !cand.paged_restore_pending
            && cand.ssd_kv_owner.is_none(),
        "passing short peer turn must cleanly restore LayerKVPool and drop SsdKvPool"
    );
    assert!(
        !cand.rows.contains_key(&1),
        "Owner A parked recurrent state must be released after committing SSD->paged swap"
    );

    let (_, ref_bp, ref_bg, ref_bd) = run_paged_turn(&mut reference, &short_prompt, 4, salt_b);
    assert_eq!(b_cached, 0);
    assert_eq!(b_gen, ref_bg);
    assert_logits_bit_exact(&b_prefill, &ref_bp, "Test 22 Owner B restored prefill");
    for (i, (cl, rl)) in b_decode.iter().zip(ref_bd.iter()).enumerate() {
        assert_logits_bit_exact(cl, rl, &format!("Test 22 Owner B restored decode {i}"));
    }
}

// ============================================================================
// Direct SsdKvPool / WriteBehind / SsdKvStaging Unit Tests
// ============================================================================

fn make_tagged_record(layer: usize, logical_block: u32, version: u8) -> [u8; SSD_KV_RECORD_BYTES] {
    let mut rec = [0u8; SSD_KV_RECORD_BYTES];
    for (i, byte) in rec.iter_mut().enumerate() {
        let x = (layer as u64)
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add((logical_block as u64).wrapping_mul(0x7F4A_7C15))
            .wrapping_add((version as u64).wrapping_mul(0x517C_C1B7))
            .wrapping_add((i as u64).wrapping_mul(0x0131))
            .wrapping_add(0x2D);
        *byte = ((x ^ (x >> 8) ^ (x >> 16)) & 0xFF) as u8;
    }
    rec
}

#[test]
fn ssd_kv_eviction_write_behind_and_parallel_pread_roundtrip() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 16;
    const MAX_TOKENS: u32 = 256;
    const TOTAL_BLOCKS: u32 = MAX_TOKENS / (SSD_KV_PAGE_TOKENS as u32); // 64

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    assert_eq!(pool.num_layers(), NUM_LAYERS);
    assert_eq!(pool.hot_slots(), HOT_SLOTS);
    assert_eq!(pool.max_tokens(), MAX_TOKENS);
    assert_eq!(pool.max_logical_blocks(), TOTAL_BLOCKS);
    assert!(pool.allocated_bytes() > 0);

    // Write unique tagged records into all 64 logical blocks across 2 layers in
    // 4-block (16-token) waves, forcing heavy eviction (`>= 48` blocks/layer).
    for chunk_start in (0..TOTAL_BLOCKS).step_by(4) {
        let base = (chunk_start as usize) * SSD_KV_PAGE_TOKENS;
        let rows = 4 * SSD_KV_PAGE_TOKENS;
        for layer in 0..NUM_LAYERS {
            let (bt, slot_map) = pool.prepare_write_blocks(layer, base, rows).unwrap();
            assert_eq!(bt.shape_at(0).unwrap(), 1);
            assert_eq!(bt.shape_at(1).unwrap(), (chunk_start + 4) as i64);
            assert_eq!(slot_map.len(), rows);

            for b in chunk_start..(chunk_start + 4) {
                let slot = pool.layer_logical_to_slot_for_test(layer)[b as usize];
                assert!(
                    slot >= 0,
                    "block {b} must be resident after prepare_write_blocks"
                );
                let rec = make_tagged_record(layer, b, 1);
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .write_kv_slot(layer, slot as u32, &rec)
                        .unwrap();
                }
            }
        }
    }

    assert!(pool.has_cold_blocks(0));
    assert!(pool.has_cold_blocks(1));
    assert!(
        pool.stats().evictions >= 96,
        "expected >= 96 evictions, got {}",
        pool.stats().evictions
    );
    assert!(pool.stats().ssd_writes > 0);
    assert!(pool.stats().ssd_write_blocks >= 96);
    assert_eq!(
        pool.stats().ssd_write_bytes,
        pool.stats().ssd_write_blocks * (SSD_KV_RECORD_BYTES as u64)
    );

    // Phase 1: Pause writer to deterministically verify `in_flight` RAM hits
    // AND generation-ordered overwrites (`gen 1` -> `gen 2`) before disk flush.
    pool.drain_writer_for_test().unwrap();
    pool.set_writer_paused_for_test(true);

    // Touch block 60 (currently resident in last wave 48..64) with version 2,
    // then fault in 16 cold blocks (0..16) to force block 60 into `in_flight`.
    let l0_slot_60 = pool.layer_logical_to_slot_for_test(0)[60];
    assert!(l0_slot_60 >= 0);
    let rec_60_v2 = make_tagged_record(0, 60, 2);
    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
    unsafe {
        pool.planes_for_test()
            .write_kv_slot(0, l0_slot_60 as u32, &rec_60_v2)
            .unwrap();
    }
    pool.set_layer_slot_dirty_for_test(0, l0_slot_60 as usize, 1);

    let cold_wave: Vec<u32> = (0..16).collect();
    pool.ensure_blocks_resident_and_build_table(0, &cold_wave, TOTAL_BLOCKS as usize)
        .unwrap();
    assert_eq!(
        pool.layer_logical_to_slot_for_test(0)[60],
        -1,
        "block 60 should be evicted when all 16 hot slots load 0..16"
    );

    // Immediately fault block 60 back while writer is paused -> MUST be an in-flight hit!
    let inflight_before = pool.stats().inflight_hits;
    pool.ensure_blocks_resident_and_build_table(0, &[60], TOTAL_BLOCKS as usize)
        .unwrap();
    assert_eq!(pool.stats().inflight_hits, inflight_before + 1);
    let slot_60_back = pool.layer_logical_to_slot_for_test(0)[60];
    assert!(slot_60_back >= 0);
    let mut actual_60 = [0u8; SSD_KV_RECORD_BYTES];
    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
    unsafe {
        pool.planes_for_test()
            .read_kv_slot(0, slot_60_back as u32, &mut actual_60)
            .unwrap();
    }
    assert_eq!(actual_60, rec_60_v2);

    // Overwrite block 60 back to version 1 and evict again while paused (tests gen_new > gen_old).
    let rec_60_v1 = make_tagged_record(0, 60, 1);
    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
    unsafe {
        pool.planes_for_test()
            .write_kv_slot(0, slot_60_back as u32, &rec_60_v1)
            .unwrap();
    }
    pool.set_layer_slot_dirty_for_test(0, slot_60_back as usize, 1);
    pool.ensure_blocks_resident_and_build_table(0, &cold_wave, TOTAL_BLOCKS as usize)
        .unwrap();

    // Unpause and drain -> FIFO writer MUST flush gen 1 then gen 2 (version 1 final on disk).
    pool.set_writer_paused_for_test(false);
    pool.drain_writer_for_test().unwrap();

    // Phase 2: Post-drain SSD parallel `pread` verification!
    // First: scattered subset (> 2 runs -> exercises persistent parallel ReadPool workers!).
    let scattered = [1u32, 7, 13, 19, 25, 31, 37, 43, 49, 55, 60, 63, 7, 60, 999];
    for layer in 0..NUM_LAYERS {
        let bt = pool
            .ensure_blocks_resident_and_build_table(layer, &scattered, TOTAL_BLOCKS as usize)
            .unwrap();
        let bt_vec = bt.to_int32().unwrap();
        assert_eq!(bt_vec.len(), TOTAL_BLOCKS as usize);
        for &b in &scattered {
            if b >= TOTAL_BLOCKS {
                continue;
            }
            let slot = pool.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(slot >= 0);
            assert_eq!(bt_vec[b as usize], slot);
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .read_kv_slot(layer, slot as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(
                actual,
                make_tagged_record(layer, b, 1),
                "scattered read mismatch layer={layer} block={b}"
            );
        }
    }

    // Re-requesting the exact same subset MUST be 100% hot hits (zero SSD reads).
    let reads_before = pool.stats().ssd_reads;
    let hits_before = pool.stats().hot_hits;
    pool.ensure_blocks_resident_and_build_table(0, &scattered, TOTAL_BLOCKS as usize)
        .unwrap();
    assert_eq!(pool.stats().ssd_reads, reads_before);
    assert_eq!(pool.stats().hot_hits, hits_before + 12);

    // Phase 3: Contiguous runs verifying EVERY SINGLE BYTE of all 64 blocks across both layers.
    for layer in 0..NUM_LAYERS {
        for start in (0..TOTAL_BLOCKS).step_by(HOT_SLOTS as usize) {
            let run: Vec<u32> = (start..(start + HOT_SLOTS)).collect();
            pool.ensure_blocks_resident_and_build_table(layer, &run, TOTAL_BLOCKS as usize)
                .unwrap();
            for &b in &run {
                let slot = pool.layer_logical_to_slot_for_test(layer)[b as usize];
                assert!(slot >= 0);
                let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .read_kv_slot(layer, slot as u32, &mut actual)
                        .unwrap();
                }
                assert_eq!(
                    actual,
                    make_tagged_record(layer, b, 1),
                    "full scan mismatch layer={layer} block={b}"
                );
            }
        }
    }

    let stats = pool.stats();
    assert!(stats.hot_hits > 0);
    assert!(stats.inflight_hits > 0);
    assert!(stats.ssd_reads > 0);
    assert!(stats.ssd_read_blocks > 0);
    assert_eq!(
        stats.ssd_read_bytes,
        stats.ssd_read_blocks * (SSD_KV_RECORD_BYTES as u64)
    );
}

#[test]
fn ssd_kv_partial_block_write_faults_cold_block_first() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    let mut pool = SsdKvPool::new(1, 4, 64).unwrap();

    // Write tokens 0..2 into block 0.
    let (_bt, slot_map) = pool.prepare_write_blocks(0, 0, 2).unwrap();
    assert_eq!(slot_map, vec![0, 1]);
    let slot0 = pool.layer_logical_to_slot_for_test(0)[0];
    assert_eq!(slot0, 0);

    // Populate distinct bytes for tokens 0 and 1 inside block 0 (leave tokens 2 and 3 zero).
    let mut block0_prefix = [0u8; SSD_KV_RECORD_BYTES];
    for h in 0..2 {
        for lt in 0..2 {
            let k_off = h * 1024 + lt * 256;
            let v_off = 2048 + h * 1024 + lt * 256;
            let ks_off = 4096 + h * 16 + lt * 4;
            let vs_off = 4128 + h * 16 + lt * 4;
            for d in 0..256 {
                block0_prefix[k_off + d] = ((h * 64 + lt * 32 + d) as u8).wrapping_add(0x11);
                block0_prefix[v_off + d] = ((h * 64 + lt * 32 + d) as u8).wrapping_add(0x73);
            }
            block0_prefix[ks_off..ks_off + 4]
                .copy_from_slice(&((0x3F80_0000u32 + (h as u32) * 16 + lt as u32).to_le_bytes()));
            block0_prefix[vs_off..vs_off + 4]
                .copy_from_slice(&((0x4000_0000u32 + (h as u32) * 16 + lt as u32).to_le_bytes()));
        }
    }
    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
    unsafe {
        pool.planes_for_test()
            .write_kv_slot(0, slot0 as u32, &block0_prefix)
            .unwrap();
    }

    // Write blocks 1..9 (2 waves of 4 blocks) to force block 0 to evict to SSD.
    for wave in 0..2 {
        let base = (1 + wave * 4) * SSD_KV_PAGE_TOKENS;
        let (_bt, _) = pool
            .prepare_write_blocks(0, base, 4 * SSD_KV_PAGE_TOKENS)
            .unwrap();
        for b in (1 + wave * 4)..(5 + wave * 4) {
            let s = pool.layer_logical_to_slot_for_test(0)[b];
            assert!(s >= 0);
            // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .write_kv_slot(0, s as u32, &make_tagged_record(0, b as u32, 1))
                    .unwrap();
            }
        }
    }
    assert_eq!(pool.layer_logical_to_slot_for_test(0)[0], -1);
    assert_eq!(pool.layer_on_disk_for_test(0)[0], 1);
    pool.drain_writer_for_test().unwrap();

    // Now call `prepare_write_blocks(0, 2, 2)` (mid-block `base % 4 == 2`!):
    // block 0 MUST be faulted back from SSD before writing tokens 2..4!
    let reads_before = pool.stats().ssd_reads;
    let (_bt, sm) = pool.prepare_write_blocks(0, 2, 2).unwrap();
    let restored_slot = pool.layer_logical_to_slot_for_test(0)[0];
    assert!(restored_slot >= 0);
    assert_eq!(sm, vec![restored_slot * 4 + 2, restored_slot * 4 + 3]);
    assert_eq!(pool.stats().ssd_reads, reads_before + 1);

    let mut actual = [0u8; SSD_KV_RECORD_BYTES];
    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
    unsafe {
        pool.planes_for_test()
            .read_kv_slot(0, restored_slot as u32, &mut actual)
            .unwrap();
    }
    assert_eq!(
        actual, block0_prefix,
        "tokens 0..2 of cold block 0 must be faulted back and preserved"
    );

    // Also test `prepare_write_single(0, 3)` when block 0 is evicted again.
    pool.prepare_write_blocks(0, 4, 16).unwrap();
    assert_eq!(pool.layer_logical_to_slot_for_test(0)[0], -1);
    pool.drain_writer_for_test().unwrap();

    let single_slot = pool.prepare_write_single(0, 3).unwrap();
    let restored_slot2 = pool.layer_logical_to_slot_for_test(0)[0];
    assert!(restored_slot2 >= 0);
    assert_eq!(single_slot, restored_slot2 * 4 + 3);
    let mut actual2 = [0u8; SSD_KV_RECORD_BYTES];
    // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
    unsafe {
        pool.planes_for_test()
            .read_kv_slot(0, restored_slot2 as u32, &mut actual2)
            .unwrap();
    }
    assert_eq!(actual2, block0_prefix);
}

#[test]
fn ssd_kv_rollback_discards_tail_blocks_and_preserves_prefix() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, 128).unwrap();

    let all_tokens: Vec<u32> = (0..80).collect();
    pool.record_tokens(&all_tokens).unwrap();

    // Write blocks 0..20 in 4-block waves (early blocks spill to SSD since hot_slots=8).
    for wave in (0..20u32).step_by(4) {
        for layer in 0..NUM_LAYERS {
            pool.prepare_write_blocks(
                layer,
                (wave as usize) * SSD_KV_PAGE_TOKENS,
                4 * SSD_KV_PAGE_TOKENS,
            )
            .unwrap();
            for b in wave..(wave + 4) {
                let s = pool.layer_logical_to_slot_for_test(layer)[b as usize];
                assert!(s >= 0);
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .write_kv_slot(layer, s as u32, &make_tagged_record(layer, b, 3))
                        .unwrap();
                }
            }
        }
    }
    assert!(pool.has_cold_blocks(0));
    assert!(pool.has_cold_blocks(1));

    // Roll back to 42 tokens (`42.div_ceil(4) = 11` blocks kept: 0..11; 11..20 discarded).
    pool.rollback_to_len(42).unwrap();
    assert_eq!(pool.request_tokens().len(), 42);
    assert_eq!(pool.request_tokens(), &all_tokens[..42]);

    for layer in 0..NUM_LAYERS {
        for b in 11..20 {
            assert_eq!(pool.layer_logical_to_slot_for_test(layer)[b], -1);
            assert_eq!(pool.layer_on_disk_for_test(layer)[b], 0);
        }
        let resident = pool
            .layer_slot_to_logical_for_test(layer)
            .iter()
            .filter(|&&l| l >= 0)
            .count();
        assert_eq!(
            resident + pool.layer_free_slots_len_for_test(layer),
            HOT_SLOTS as usize,
            "slot accounting must stay exact after rollback"
        );

        // Verify blocks 0..11 read back bit-exact.
        for range in [&[0u32, 1, 2, 3, 4, 5, 6, 7][..], &[8u32, 9, 10][..]] {
            pool.ensure_blocks_resident_and_build_table(layer, range, 11)
                .unwrap();
            for &b in range {
                let s = pool.layer_logical_to_slot_for_test(layer)[b as usize];
                assert!(s >= 0);
                let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .read_kv_slot(layer, s as u32, &mut actual)
                        .unwrap();
                }
                assert_eq!(
                    actual,
                    make_tagged_record(layer, b, 3),
                    "rollback prefix mismatch layer={layer} block={b}"
                );
            }
        }

        // Discarded block 11 must fail to fault in.
        assert!(
            pool.ensure_blocks_resident_and_build_table(layer, &[11], 12)
                .is_err()
        );
    }
}

#[test]
fn ssd_kv_zero_double_alloc_migration_from_layer_kv_pool() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{LayerKVPool, PageLayout, PagedAttentionConfig};

    const NUM_LAYERS: usize = 2;
    const NUM_PAGES: u32 = 4; // 128 tokens capacity
    const SEQ_TOKENS: usize = 102; // 26 4-token blocks; block 25 is partial (2 tokens)
    const NUM_4TOK_BLOCKS: usize = 26;
    const KV_PAGE_BYTES: usize = 2 * 32 * 256;
    const SCALE_PAGE_BYTES: usize = 2 * 32 * 4;
    const IDX_PAGE_BYTES: usize = 8 * 128 * 2;

    let config = PagedAttentionConfig {
        block_size: 32,
        gpu_memory_mb: 256,
        head_size: 256,
        num_kv_heads: 2,
        num_layers: NUM_LAYERS as u32,
        max_seq_len: Some(128),
        max_batch_size: Some(2),
    };
    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 8,
        index_dimension: 128,
    };
    let source_pool =
        LayerKVPool::new_with_layout(config, NUM_PAGES, NUM_PAGES, MetalDtype::Int8, layout)
            .unwrap();

    // Use non-identity physical page order to verify logical-to-physical mapping.
    let page_ids = [3u32, 1, 0, 2];

    let tag_kv = |layer: usize, phys_page: u32, is_v: usize, h: usize, t: usize, d: usize| -> u8 {
        let x = (layer as u64)
            .wrapping_mul(0x9E37)
            .wrapping_add((phys_page as u64).wrapping_mul(0x7F4A))
            .wrapping_add((is_v as u64).wrapping_mul(0x517C))
            .wrapping_add((h as u64).wrapping_mul(0x3C6E))
            .wrapping_add((t as u64).wrapping_mul(0x1B87))
            .wrapping_add((d as u64).wrapping_mul(0x0101))
            .wrapping_add(23);
        ((x ^ (x >> 8)) & 0xFF) as u8
    };
    let tag_scale = |layer: usize, phys_page: u32, is_v: usize, h: usize, t: usize| -> [u8; 4] {
        let val: u32 = ((layer as u32) << 24)
            | ((phys_page & 0xF) << 20)
            | ((is_v as u32) << 16)
            | ((h as u32) << 8)
            | (t as u32)
            | 0x3F80_0000;
        val.to_le_bytes()
    };
    let tag_index = |layer: usize, phys_page: u32, idx: usize| -> u8 {
        let x = (layer as u64)
            .wrapping_mul(0x45D9)
            .wrapping_add((phys_page as u64).wrapping_mul(0x27D4))
            .wrapping_add((idx as u64).wrapping_mul(0x0131))
            .wrapping_add(0xA5);
        ((x ^ (x >> 8)) & 0xFF) as u8
    };

    let expected_record = |layer: usize, logical_block: usize| -> [u8; SSD_KV_RECORD_BYTES] {
        let logical_page = logical_block / 8;
        let sub = logical_block % 8;
        let phys_page = page_ids[logical_page];
        let mut rec = [0u8; SSD_KV_RECORD_BYTES];
        for h in 0..2 {
            for lt in 0..4 {
                let t = sub * 4 + lt;
                for d in 0..256 {
                    rec[h * 1024 + lt * 256 + d] = tag_kv(layer, phys_page, 0, h, t, d);
                    rec[2048 + h * 1024 + lt * 256 + d] = tag_kv(layer, phys_page, 1, h, t, d);
                }
                let ks_off = 4096 + h * 16 + lt * 4;
                rec[ks_off..ks_off + 4].copy_from_slice(&tag_scale(layer, phys_page, 0, h, t));
                let vs_off = 4128 + h * 16 + lt * 4;
                rec[vs_off..vs_off + 4].copy_from_slice(&tag_scale(layer, phys_page, 1, h, t));
            }
        }
        rec
    };

    // Populate all 4 pages in `LayerKVPool`.
    for phys_page in 0..NUM_PAGES {
        let mut owned: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(NUM_LAYERS);
        for layer in 0..NUM_LAYERS {
            let mut key_blob = vec![0u8; KV_PAGE_BYTES + SCALE_PAGE_BYTES];
            let mut val_blob = vec![0u8; KV_PAGE_BYTES + SCALE_PAGE_BYTES + IDX_PAGE_BYTES];
            for h in 0..2 {
                for t in 0..32 {
                    let kv_base = (h * 32 + t) * 256;
                    for d in 0..256 {
                        key_blob[kv_base + d] = tag_kv(layer, phys_page, 0, h, t, d);
                        val_blob[kv_base + d] = tag_kv(layer, phys_page, 1, h, t, d);
                    }
                    let s_base = KV_PAGE_BYTES + (h * 32 + t) * 4;
                    key_blob[s_base..s_base + 4]
                        .copy_from_slice(&tag_scale(layer, phys_page, 0, h, t));
                    val_blob[s_base..s_base + 4]
                        .copy_from_slice(&tag_scale(layer, phys_page, 1, h, t));
                }
            }
            let idx_base = KV_PAGE_BYTES + SCALE_PAGE_BYTES;
            for i in 0..IDX_PAGE_BYTES {
                val_blob[idx_base + i] = tag_index(layer, phys_page, i);
            }
            owned.push((key_blob, val_blob));
        }
        let refs: Vec<(&[u8], &[u8])> = owned
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        source_pool
            .write_block_all_layers(phys_page, &refs)
            .unwrap();
    }

    // Stage BEFORE dropping `source_pool`, then drop `source_pool` + clear cache,
    // then build `SsdKvPool::from_staging` with zero double GPU allocation!
    // SAFETY: `source_pool` was populated synchronously from host memory in
    // this single-threaded test with no GPU work in flight.
    let staging =
        unsafe { SsdKvStaging::extract_from_paged(&source_pool, &page_ids, SEQ_TOKENS, 256) }
            .unwrap();
    drop(source_pool);
    mlx_core::array::clear_cache();

    let tokens: Vec<u32> = (1000..(1000 + SEQ_TOKENS as u32)).collect();
    let mut pool = SsdKvPool::from_staging(staging, 8, tokens.clone()).unwrap();
    assert_eq!(pool.request_tokens(), tokens.as_slice());

    for layer in 0..NUM_LAYERS {
        assert!(pool.has_cold_blocks(layer));

        // Verify incomplete frontier block 25 is ALREADY hot in slot 0 and dirty!
        assert_eq!(pool.layer_logical_to_slot_for_test(layer)[25], 0);
        assert_eq!(pool.layer_slot_to_logical_for_test(layer)[0], 25);
        assert_eq!(pool.layer_dirty_for_test(layer)[0], 1);
        let mut frontier_actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .read_kv_slot(layer, 0, &mut frontier_actual)
                .unwrap();
        }
        assert_eq!(
            frontier_actual,
            expected_record(layer, 25),
            "pre-faulted frontier block 25 mismatch layer={layer}"
        );

        // Verify all 4 migrated index pages match bit-for-bit.
        for (logical_page, &phys_page) in page_ids.iter().enumerate() {
            let mut actual_idx = [0u8; SSD_KV_INDEX_PAGE_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .read_index_page(layer, logical_page as u32, &mut actual_idx)
                    .unwrap();
            }
            for (i, &b) in actual_idx.iter().enumerate() {
                assert_eq!(
                    b,
                    tag_index(layer, phys_page, i),
                    "index page mismatch layer={layer} logical_page={logical_page} i={i}"
                );
            }
        }

        // Verify all 26 4-token KV blocks match bit-for-bit when faulted in.
        for start in (0..NUM_4TOK_BLOCKS).step_by(8) {
            let end = (start + 8).min(NUM_4TOK_BLOCKS);
            let batch: Vec<u32> = (start..end).map(|b| b as u32).collect();
            pool.ensure_blocks_resident_and_build_table(layer, &batch, NUM_4TOK_BLOCKS)
                .unwrap();
            for &b in &batch {
                let slot = pool.layer_logical_to_slot_for_test(layer)[b as usize];
                assert!(slot >= 0);
                let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .read_kv_slot(layer, slot as u32, &mut actual)
                        .unwrap();
                }
                assert_eq!(
                    actual,
                    expected_record(layer, b as usize),
                    "migrated KV block mismatch layer={layer} block={b}"
                );
            }
        }

        // Verify `store_index_rows` + `index_rows` works directly on the migrated index plane.
        let new_row_vals: Vec<f32> = (0..SSD_KV_INDEX_DIM)
            .map(|i| (layer as f32) * 10.0 + (i as f32) * 0.25)
            .collect();
        let new_row = MxArray::from_float32(&new_row_vals, &[1, SSD_KV_INDEX_DIM as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let written_plane = pool.store_index_rows(layer, &new_row, 26).unwrap();
        assert_eq!(written_plane.shape_at(1).unwrap(), 8);
        assert_eq!(written_plane.shape_at(2).unwrap(), 128);
        let rows_view = pool.index_rows(layer, 27).unwrap();
        MxArray::eval_arrays(&[&rows_view]).unwrap();
        assert_eq!(rows_view.shape_at(0).unwrap(), 27);
        assert_eq!(rows_view.shape_at(1).unwrap(), 128);
        let row26 = rows_view
            .slice_axis(0, 26, 27)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let expected_bf16 = new_row
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(row26.as_ref(), expected_bf16.as_ref());
    }
    pool.eval_pending_gpu_writes().unwrap();
}

#[test]
fn ssd_kv_reset_reuses_buffers_cleanly() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    let mut pool = SsdKvPool::new(2, 4, 64).unwrap();
    pool.record_tokens(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();

    // Spill blocks across both layers.
    for wave in (0..12u32).step_by(4) {
        for layer in 0..2 {
            pool.prepare_write_blocks(
                layer,
                (wave as usize) * SSD_KV_PAGE_TOKENS,
                4 * SSD_KV_PAGE_TOKENS,
            )
            .unwrap();
            for b in wave..(wave + 4) {
                let s = pool.layer_logical_to_slot_for_test(layer)[b as usize];
                // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .write_kv_slot(layer, s as u32, &make_tagged_record(layer, b, 5))
                        .unwrap();
                }
            }
        }
    }
    assert!(pool.has_cold_blocks(0));
    assert!(pool.has_cold_blocks(1));

    pool.reset().unwrap();
    assert!(pool.request_tokens().is_empty());
    for layer in 0..2 {
        assert!(!pool.has_cold_blocks(layer));
        assert_eq!(pool.layer_free_slots_len_for_test(layer), 4);
        assert!(
            pool.layer_logical_to_slot_for_test(layer)
                .iter()
                .all(|&s| s == -1)
        );
        assert!(pool.layer_on_disk_for_test(layer).iter().all(|&d| d == 0));
        for slot in 0..4u32 {
            let mut buf = [0xFFu8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .read_kv_slot(layer, slot, &mut buf)
                    .unwrap();
            }
            assert!(buf.iter().all(|&b| b == 0));
        }
    }

    // Fresh writes & evictions after reset must work cleanly.
    pool.record_tokens(&[42, 43, 44, 45]).unwrap();
    for wave in (0..8u32).step_by(4) {
        pool.prepare_write_blocks(
            0,
            (wave as usize) * SSD_KV_PAGE_TOKENS,
            4 * SSD_KV_PAGE_TOKENS,
        )
        .unwrap();
        for b in wave..(wave + 4) {
            let s = pool.layer_logical_to_slot_for_test(0)[b as usize];
            // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .write_kv_slot(0, s as u32, &make_tagged_record(0, b, 9))
                    .unwrap();
            }
        }
    }
    assert!(pool.has_cold_blocks(0));
    pool.drain_writer_for_test().unwrap();
    pool.ensure_blocks_resident_and_build_table(0, &[0, 1, 2, 3], 8)
        .unwrap();
    for b in 0..4u32 {
        let s = pool.layer_logical_to_slot_for_test(0)[b as usize];
        let mut actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .read_kv_slot(0, s as u32, &mut actual)
                .unwrap();
        }
        assert_eq!(actual, make_tagged_record(0, b, 9));
    }
}

#[test]
fn ssd_kv_sync_preserves_other_layer_unsubmitted_gpu_busy() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    let mut pool = SsdKvPool::new(2, 4, 64).unwrap();
    let (k0, v0, ks0, vs0) = pool.kv_pool_arrays(0).unwrap();
    let (k1, v1, ks1, vs1) = pool.kv_pool_arrays(1).unwrap();
    pool.commit_kv_write(0, k0, v0, ks0, vs0);
    pool.commit_kv_write(1, k1, v1, ks1, vs1);

    // Syncing layer 0 must NOT clear `gpu_busy` on layer 1 while layer 1 still
    // holds unsubmitted pending writers.
    let syncs_before = pool.stats().gpu_syncs;
    pool.sync_layer_before_cpu_touch(0).unwrap();
    assert_eq!(pool.stats().gpu_syncs, syncs_before + 1);
    assert!(!pool.layer_gpu_busy_for_test(0));
    assert!(pool.layer_gpu_busy_for_test(1));

    // After external async submission (`mark_pending_gpu_writes_submitted`),
    // layer 1 must still trigger a GPU sync before CPU touch.
    pool.mark_pending_gpu_writes_submitted();
    assert!(pool.layer_gpu_busy_for_test(1));
    pool.sync_layer_before_cpu_touch(1).unwrap();
    assert_eq!(pool.stats().gpu_syncs, syncs_before + 2);
    assert!(!pool.layer_gpu_busy_for_test(1));
}

#[test]
fn ssd_kv_write_staging_never_exceeds_budget() {
    // Part 1: Platform-independent `WriteBehind::reserve_staging` checks.
    let writer = TestWriteBehind::new(1, 16, 2).unwrap();

    // Any single request > 16 MiB must be rejected immediately, even on an empty queue.
    assert!(
        writer
            .reserve_staging(SSD_KV_WRITE_STAGING_BUDGET_BYTES + 1)
            .is_err()
    );
    assert_eq!(writer.reserved_bytes(), 0);

    // Dropping an unsubmitted `StagingLease` must release its reserved bytes cleanly.
    {
        let _lease = writer.reserve_staging(4 * 1024 * 1024).unwrap();
        assert_eq!(writer.reserved_bytes(), 4 * 1024 * 1024);
    }
    assert_eq!(writer.reserved_bytes(), 0);
    drop(writer);

    // Part 2: Burst eviction of 4,608 dirty blocks (> 4,500 blocks, ~18.28 MiB > 16 MiB)
    // in a single `prepare_write_blocks` call must chunk, apply backpressure, and never
    // exceed `SSD_KV_WRITE_STAGING_BUDGET_BYTES`.
    if !SsdKvPlanes::is_supported_for(SsdKvFormat::Int8) {
        return;
    }

    const BURST_BLOCKS: u32 = 4_608;
    const MAX_TOKENS: u32 = BURST_BLOCKS * 2 * (SSD_KV_PAGE_TOKENS as u32);
    assert!(
        (BURST_BLOCKS as u64) * (SSD_KV_RECORD_BYTES as u64) > 18 * 1024 * 1024,
        "burst payload must exceed 18 MiB"
    );

    let make_burst_record = |block: u32| -> [u8; SSD_KV_RECORD_BYTES] {
        let fill = ((block.wrapping_mul(37) ^ (block >> 4)) & 0xFF) as u8;
        let mut rec = [fill; SSD_KV_RECORD_BYTES];
        let tag = block.to_le_bytes();
        rec[0..4].copy_from_slice(&tag);
        rec[2048..2052].copy_from_slice(&tag);
        rec[4096..4100].copy_from_slice(&tag);
        rec[4156..4160].copy_from_slice(&tag);
        rec
    };

    let mut pool = SsdKvPool::new(1, BURST_BLOCKS, MAX_TOKENS).unwrap();
    assert!(
        pool.writer_reserve_staging_for_test(SSD_KV_WRITE_STAGING_BUDGET_BYTES + 1)
            .is_err()
    );

    // Wave 1: Fill all 4,608 hot slots with dirty tagged blocks.
    pool.prepare_write_blocks(0, 0, (BURST_BLOCKS as usize) * SSD_KV_PAGE_TOKENS)
        .unwrap();
    for b in 0..BURST_BLOCKS {
        let slot = pool.layer_logical_to_slot_for_test(0)[b as usize];
        assert!(slot >= 0);
        let rec = make_burst_record(b);
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .write_kv_slot(0, slot as u32, &rec)
                .unwrap();
        }
    }

    // Wave 2: Evict ALL 4,608 dirty blocks in ONE single call (~18.28 MiB > 16 MiB budget).
    pool.prepare_write_blocks(
        0,
        (BURST_BLOCKS as usize) * SSD_KV_PAGE_TOKENS,
        (BURST_BLOCKS as usize) * SSD_KV_PAGE_TOKENS,
    )
    .unwrap();

    let peak = pool.writer_peak_reserved_bytes_for_test();
    assert!(
        peak > 0,
        "expected non-zero staging reservation during burst"
    );
    assert!(
        peak <= SSD_KV_WRITE_STAGING_BUDGET_BYTES,
        "peak reserved staging bytes {peak} exceeded budget {SSD_KV_WRITE_STAGING_BUDGET_BYTES}"
    );
    assert_eq!(pool.stats().evictions, u64::from(BURST_BLOCKS));
    assert_eq!(pool.stats().ssd_write_blocks, u64::from(BURST_BLOCKS));
    assert_eq!(
        pool.stats().ssd_write_bytes,
        u64::from(BURST_BLOCKS) * (SSD_KV_RECORD_BYTES as u64)
    );
    assert!(
        pool.stats().ssd_writes >= 5,
        "expected >= 5 bounded write chunks for {BURST_BLOCKS} blocks, got {}",
        pool.stats().ssd_writes
    );

    pool.drain_writer_for_test().unwrap();
    assert_eq!(pool.writer_reserved_bytes_for_test(), 0);

    // Verify chunk-boundary records across all 5 sub-batches read back bit-exact from SSD.
    let sample_blocks = [
        0u32, 1, 1023, 1024, 2047, 2048, 3071, 3072, 4095, 4096, 4606, 4607,
    ];
    pool.ensure_blocks_resident_and_build_table(0, &sample_blocks, (BURST_BLOCKS * 2) as usize)
        .unwrap();
    for &b in &sample_blocks {
        let slot = pool.layer_logical_to_slot_for_test(0)[b as usize];
        assert!(slot >= 0);
        let mut actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `pool` and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .read_kv_slot(0, slot as u32, &mut actual)
                .unwrap();
        }
        assert_eq!(
            actual,
            make_burst_record(b),
            "burst-evicted record mismatch at block {b}"
        );
    }
}

#[test]
fn ssd_kv_prunes_completed_pending_readers_without_dropping_lazy_ones() {
    if !SsdKvPlanes::is_supported_for(SsdKvFormat::Int8) {
        return;
    }

    let mut pool = SsdKvPool::new(2, 4, 64).unwrap();
    let base = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();

    // Lazy reader 1 on layer 0: must be tracked while unevaluated.
    let lazy1 = base.add(&base).unwrap();
    assert!(!lazy1.is_available());
    pool.record_kv_reader(0, &lazy1);
    assert_eq!(pool.layer_pending_readers_for_test(0).len(), 1);
    assert!(pool.layer_gpu_busy_for_test(0));

    // Once lazy1 finishes evaluating, recording lazy2 must prune lazy1 so
    // completed reader outputs do not accumulate across prefill chunks.
    MxArray::eval_arrays(&[&lazy1]).unwrap();
    assert!(lazy1.is_available());
    let lazy2 = base.mul(&base).unwrap();
    assert!(!lazy2.is_available());
    pool.record_kv_reader(0, &lazy2);
    assert_eq!(pool.layer_pending_readers_for_test(0).len(), 1);
    assert!(!pool.layer_pending_readers_for_test(0)[0].is_available());

    // Keep an unevaluated reader on layer 1, then finish lazy2 on layer 0.
    let lazy_l1 = base.add(&base).unwrap();
    assert!(!lazy_l1.is_available());
    pool.record_kv_reader(1, &lazy_l1);
    MxArray::eval_arrays(&[&lazy2]).unwrap();
    assert!(lazy2.is_available());

    // `mark_pending_gpu_writes_submitted` must prune completed `lazy2` on
    // layer 0 while preserving unevaluated `lazy_l1` on layer 1 AND keeping
    // `gpu_busy = true` until an explicit GPU sync occurs.
    pool.mark_pending_gpu_writes_submitted();
    assert!(pool.layer_pending_readers_for_test(0).is_empty());
    assert!(pool.layer_gpu_busy_for_test(0));
    assert_eq!(pool.layer_pending_readers_for_test(1).len(), 1);
    assert!(pool.layer_gpu_busy_for_test(1));

    // An already-available reader must not grow `pending_readers`.
    pool.record_kv_reader(0, &lazy2);
    assert!(pool.layer_pending_readers_for_test(0).is_empty());
    assert!(pool.layer_gpu_busy_for_test(0));
}

#[test]
fn ssd_kv_preflight_and_writer_health_check() {
    assert!(SsdKvPreflight::prepare_empty(0, 64).is_err());
    assert!(SsdKvPreflight::prepare_empty(1, 0).is_err());

    let preflight = SsdKvPreflight::prepare_empty(2, 64).unwrap();
    if !SsdKvPlanes::is_supported_for(SsdKvFormat::Int8) {
        return;
    }
    // Reject mismatched token count or zero hot slots cleanly.
    assert!(SsdKvPool::from_preflight(preflight, 0, Vec::new()).is_err());

    let preflight = SsdKvPreflight::prepare_empty(2, 64).unwrap();
    let mut pool = SsdKvPool::from_preflight(preflight, 4, Vec::new()).unwrap();
    assert!(pool.check_writer_health().is_ok());

    pool.inject_writer_error_for_test("simulated ENOSPC");
    let health_err = pool
        .check_writer_health()
        .expect_err("injected writer error must fail check_writer_health");
    assert!(health_err.reason.contains("simulated ENOSPC"));
    let reset_err = pool
        .reset()
        .expect_err("injected writer error must fail reset()");
    assert!(reset_err.reason.contains("simulated ENOSPC"));
}

#[test]
fn ssd_kv_swap_free_space_preflight_and_shutdown_io_idempotent() {
    {
        let _guard = scoped_swap_free_space_override(Some(1024));
        let err = test_swap_file_create(2, 256, 32)
            .expect_err("1024 bytes available must fail SwapFile::create free-space preflight");
        assert!(
            err.reason.contains("insufficient free disk space"),
            "expected insufficient free disk space error, got: {}",
            err.reason
        );
    }
    // Restored after guard drop: SwapFile::create succeeds on normal disk.
    assert!(test_swap_file_create(2, 256, 32).is_ok());

    if !SsdKvPlanes::is_supported_for(SsdKvFormat::Int8) {
        return;
    }
    let mut pool = SsdKvPool::new(1, 4, 64).unwrap();
    // Calling `shutdown_io()` twice before `Drop` must be cleanly idempotent.
    pool.shutdown_io();
    pool.shutdown_io();
    drop(pool);
}

#[test]
fn ssd_kv_staging_extract_cancellable_checks_before_swap_per_layer_and_every_16_pages() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{LayerKVPool, PageLayout, PagedAttentionConfig};

    const NUM_LAYERS: usize = 2;
    const NUM_PAGES: u32 = 20; // > 16 pages so every-16-pages check fires at page 16!
    const SEQ_TOKENS: usize = (NUM_PAGES as usize) * 32;

    let config = PagedAttentionConfig {
        block_size: 32,
        gpu_memory_mb: 256,
        head_size: 256,
        num_kv_heads: 2,
        num_layers: NUM_LAYERS as u32,
        max_seq_len: Some(SEQ_TOKENS as u32),
        max_batch_size: Some(1),
    };
    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 8,
        index_dimension: 128,
    };
    let source_pool =
        LayerKVPool::new_with_layout(config, NUM_PAGES, NUM_PAGES, MetalDtype::Int8, layout)
            .unwrap();
    let page_ids: Vec<u32> = (0..NUM_PAGES).collect();

    // Full run: 1 pre-swap + 2 layers * (1 layer-start + 1 at page 16) = 5 checks.
    let checks = AtomicUsize::new(0);
    // SAFETY: Single-threaded test with exclusive ownership of `source_pool` and no GPU work.
    let staged = unsafe {
        SsdKvStaging::extract_from_paged_cancellable(
            &source_pool,
            &page_ids,
            SEQ_TOKENS,
            1024,
            || {
                checks.fetch_add(1, Ordering::Relaxed);
                Ok(())
            },
        )
    }
    .unwrap();
    assert_eq!(checks.load(Ordering::Relaxed), 5);
    drop(staged);

    // Cancel on check #3 (page 16 of layer 0): aborts mid-layer!
    let abort_checks = AtomicUsize::new(0);
    // SAFETY: Single-threaded test with exclusive ownership of `source_pool` and no GPU work.
    let err = unsafe {
        SsdKvStaging::extract_from_paged_cancellable(
            &source_pool,
            &page_ids,
            SEQ_TOKENS,
            1024,
            || {
                let n = abort_checks.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 3 {
                    Err(Error::from_reason("prefill cancelled"))
                } else {
                    Ok(())
                }
            },
        )
    }
    .err()
    .expect("check #3 at page 16 must abort staging");
    assert!(err.reason.contains("prefill cancelled"));
    assert_eq!(abort_checks.load(Ordering::Relaxed), 3);
}

#[test]
fn ssd_kv_allocate_from_preflight_defers_hydration_and_fires_barrier() {
    if !SsdKvPlanes::is_supported_for(SsdKvFormat::Int8) {
        return;
    }
    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::{LayerKVPool, PageLayout, PagedAttentionConfig};

    // Empty preflight requires no hydration.
    let empty_pf = SsdKvPreflight::prepare_empty(2, 64).unwrap();
    let (_empty_pool, empty_hydration) =
        SsdKvPool::allocate_from_preflight(empty_pf, 4, Vec::new()).unwrap();
    assert!(empty_hydration.is_none());

    // Staged migration with a non-4-aligned frontier (35 tokens: 9 blocks,
    // partial frontier block 8) returns `Some(hydration)` and performs zero
    // hydration until `hydrate_from_staging` is explicitly invoked.
    const NUM_LAYERS: usize = 2;
    const SEQ_TOKENS: usize = 35;
    let config = PagedAttentionConfig {
        block_size: 32,
        gpu_memory_mb: 256,
        head_size: 256,
        num_kv_heads: 2,
        num_layers: NUM_LAYERS as u32,
        max_seq_len: Some(64),
        max_batch_size: Some(1),
    };
    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 8,
        index_dimension: 128,
    };
    let source_pool = LayerKVPool::new_with_layout(config, 2, 2, MetalDtype::Int8, layout).unwrap();
    // SAFETY: Single-threaded test with exclusive ownership of `source_pool`.
    let staging =
        unsafe { SsdKvStaging::extract_from_paged(&source_pool, &[0, 1], SEQ_TOKENS, 128) }
            .unwrap();
    let preflight = SsdKvPreflight::from_staging(staging).unwrap();
    let tokens: Vec<u32> = (0..SEQ_TOKENS as u32).collect();
    let (mut pool, hydration) = SsdKvPool::allocate_from_preflight(preflight, 8, tokens)
        .expect("allocate_from_preflight must succeed");
    let hydration = hydration.expect("non-empty staged migration must return SsdKvHydration");

    // Before `hydrate_from_staging`: no blocks marked on_disk or pre-faulted.
    for layer in 0..pool.num_layers() {
        assert!(pool.layer_on_disk_for_test(layer).iter().all(|&b| b == 0));
        assert_eq!(pool.layer_logical_to_slot_for_test(layer)[8], -1);
        assert!(!pool.layer_evicted_any_for_test(layer));
    }

    // Verify the deterministic hydration barrier triggers during `hydrate_from_staging`.
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let _guard = scoped_hydration_barrier_for_test(Arc::clone(&entered), Arc::clone(&release));
    std::thread::scope(|scope| {
        let entered_obs = Arc::clone(&entered);
        let release_obs = Arc::clone(&release);
        let obs = scope.spawn(move || {
            let (mu, cv) = &*entered_obs;
            let mut reached = mu.lock().unwrap();
            while !*reached {
                reached = cv.wait(reached).unwrap();
            }
            let (rmu, rcv) = &*release_obs;
            let mut go = rmu.lock().unwrap();
            *go = true;
            rcv.notify_all();
        });
        pool.hydrate_from_staging(hydration).unwrap();
        obs.join().unwrap();
    });

    for layer in 0..pool.num_layers() {
        assert!(
            pool.layer_on_disk_for_test(layer)[..9]
                .iter()
                .all(|&b| b == 1)
        );
        assert_eq!(pool.layer_logical_to_slot_for_test(layer)[8], 0);
        assert_eq!(pool.layer_slot_to_logical_for_test(layer)[0], 8);
        assert_eq!(pool.layer_dirty_for_test(layer)[0], 1);
        assert!(pool.layer_evicted_any_for_test(layer));
    }
}

#[test]
fn ssd_kv_reset_cancellable_preserves_state_on_cancel_during_drain() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    let mut pool = SsdKvPool::new(2, 4, 64).unwrap();
    let tokens: Vec<u32> = (10..58).collect();
    pool.record_tokens(&tokens).unwrap();

    // Populate 12 blocks across both layers so blocks 0..8 spill to SSD and
    // blocks 8..12 stay hot in `planes`.
    for wave in (0..12u32).step_by(4) {
        for layer in 0..2 {
            pool.prepare_write_blocks(
                layer,
                (wave as usize) * SSD_KV_PAGE_TOKENS,
                4 * SSD_KV_PAGE_TOKENS,
            )
            .unwrap();
            for b in wave..(wave + 4) {
                let s = pool.layer_logical_to_slot_for_test(layer)[b as usize];
                // SAFETY: Single-threaded test with exclusive ownership of `pool`.
                unsafe {
                    pool.planes_for_test()
                        .write_kv_slot(layer, s as u32, &make_tagged_record(layer, b, 7))
                        .unwrap();
                }
            }
        }
    }
    // Populate `index_array` views so we verify `quiesce_for_reset` keeps them intact.
    for layer in 0..2 {
        let _ = pool.index_pool_array(layer).unwrap();
        assert!(pool.layer_has_index_array_for_test(layer));
    }

    // Trip cancellation DURING `writer.drain()`.
    let cancelled = Arc::new(AtomicBool::new(false));
    let hook_fired = Arc::new(AtomicBool::new(false));
    {
        let c_hook = Arc::clone(&cancelled);
        let f_hook = Arc::clone(&hook_fired);
        pool.set_writer_drain_hook_for_test(move || {
            f_hook.store(true, Ordering::Release);
            c_hook.store(true, Ordering::Release);
        });
    }
    let outcome = pool
        .reset_cancellable(|| {
            if cancelled.load(Ordering::Acquire) {
                Err(Error::from_reason("prefill cancelled"))
            } else {
                Ok(())
            }
        })
        .expect("post-drain cancellation must return Ok(Cancelled), not writer Err");
    assert!(hook_fired.load(Ordering::Acquire));
    assert!(
        matches!(outcome, SsdKvResetOutcome::Cancelled(ref err) if err.reason.contains("cancelled"))
    );

    // Tokens, layer metadata, index_array views, hot slots, and spilled cold
    // blocks MUST all remain completely intact!
    assert_eq!(pool.request_tokens(), tokens.as_slice());
    for layer in 0..2 {
        assert!(pool.has_cold_blocks(layer));
        assert!(pool.layer_has_index_array_for_test(layer));
        for b in 8..12u32 {
            let s = pool.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(s >= 0, "hot block {b} must stay resident after cancel");
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `pool`.
            unsafe {
                pool.planes_for_test()
                    .read_kv_slot(layer, s as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(actual, make_tagged_record(layer, b, 7));
        }
        // Verify cold blocks fault back bit-exact from SSD too.
        pool.ensure_blocks_resident_and_build_table(layer, &[0, 1, 2, 3], 12)
            .unwrap();
        for b in 0..4u32 {
            let s = pool.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(s >= 0);
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `pool`.
            unsafe {
                pool.planes_for_test()
                    .read_kv_slot(layer, s as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(actual, make_tagged_record(layer, b, 7));
        }
    }

    // Clearing cancellation lets `reset_cancellable` commit cleanly.
    cancelled.store(false, Ordering::Release);
    let ok_outcome = pool.reset_cancellable(|| Ok(())).unwrap();
    assert!(matches!(ok_outcome, SsdKvResetOutcome::Reset));
    assert!(pool.request_tokens().is_empty());
    for layer in 0..pool.num_layers() {
        assert!(!pool.layer_evicted_any_for_test(layer));
        assert!(!pool.layer_has_index_array_for_test(layer));
        assert_eq!(pool.layer_free_slots_len_for_test(layer), 4);
    }

    // A sticky writer I/O error still surfaces as `Err`, NOT `Cancelled`.
    pool.inject_writer_error_for_test("simulated drain failure");
    let io_err = pool
        .reset_cancellable(|| Ok(()))
        .err()
        .expect("writer I/O error must return Err from reset_cancellable");
    assert!(io_err.reason.contains("simulated drain failure"));
}

#[test]
fn ssd_kv_detach_io_releases_planes_without_joining_workers_until_dropped() {
    if !SsdKvPlanes::is_supported_for(SsdKvFormat::Int8) {
        return;
    }
    let mut pool = SsdKvPool::new(2, 8, 128).unwrap();
    let _ = pool.index_pool_array(0).unwrap();

    // Exercise a parallel multi-run `ReadPool` dispatch (>2 non-contiguous
    // runs) before `detach_io` to verify no reader worker retains `planes`.
    for wave in (0..16u32).step_by(4) {
        pool.prepare_write_blocks(0, (wave as usize) * SSD_KV_PAGE_TOKENS, 16)
            .unwrap();
        for b in wave..(wave + 4) {
            let s = pool.layer_logical_to_slot_for_test(0)[b as usize];
            // SAFETY: Single-threaded test with exclusive ownership of `pool`.
            unsafe {
                pool.planes_for_test()
                    .write_kv_slot(0, s as u32, &make_tagged_record(0, b, 3))
                    .unwrap();
            }
        }
    }
    pool.drain_writer_for_test().unwrap();
    pool.ensure_blocks_resident_and_build_table(0, &[0, 2, 4, 6], 16)
        .unwrap();
    let planes_weak = Arc::downgrade(pool.planes_for_test());

    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    pool.set_writer_shutdown_barrier_for_test(Arc::clone(&entered), Arc::clone(&release));

    // `detach_io` must release Metal planes/views immediately (refcount -> 0)
    // WITHOUT signaling shutdown or joining the writer thread.
    let detached = pool.detach_io();
    assert!(
        planes_weak.upgrade().is_none(),
        "detach_io must release the final Arc<SsdKvPlanes> immediately before workers join"
    );
    assert!(
        !*entered.0.lock().unwrap(),
        "detach_io must not signal or join WriteBehind before SsdKvDetachedIo is dropped"
    );

    // Dropping `SsdKvDetachedIo` must signal shutdown and join the writer.
    std::thread::scope(|scope| {
        let entered_obs = Arc::clone(&entered);
        let release_obs = Arc::clone(&release);
        let obs = scope.spawn(move || {
            let (mu, cv) = &*entered_obs;
            let mut reached = mu.lock().unwrap();
            while !*reached {
                let (guard, timeout) = cv
                    .wait_timeout(reached, std::time::Duration::from_secs(10))
                    .unwrap();
                assert!(
                    !timeout.timed_out(),
                    "timed out waiting for detached WriteBehind to reach shutdown barrier"
                );
                reached = guard;
            }
            let (rmu, rcv) = &*release_obs;
            let mut go = rmu.lock().unwrap();
            *go = true;
            rcv.notify_all();
        });
        drop(detached);
        obs.join().expect("observer thread must not panic");
    });
}

#[cfg(target_os = "macos")]
#[test]
fn ssd_kv_swap_file_zero_ubc_mincore_and_concurrent_rmw_hygiene() {
    use mlx_core::models::qwen4_exp::ssd_kv::{
        TEST_SWAP_IO_ALIGN, TestAlignedSwapBuf, TestSwapFile,
    };
    use std::fs::OpenOptions;
    use std::os::unix::io::AsRawFd;
    use uuid::Uuid;

    fn count_resident_pages_fd(fd: std::os::unix::io::RawFd, len: usize) -> (usize, usize) {
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let n_pages = len.div_ceil(page_size);
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        assert_ne!(ptr, libc::MAP_FAILED, "mmap failed");
        let mut vec = vec![0u8; n_pages];
        let rc = unsafe { libc::mincore(ptr, len, vec.as_mut_ptr() as *mut libc::c_char) };
        assert_eq!(rc, 0, "mincore failed");
        unsafe {
            libc::munmap(ptr, len);
        }
        (vec.iter().filter(|&&b| (b & 1) != 0).count(), n_pages)
    }

    // 1. Write 64 packed 4,160-byte records individually (exercising partial
    //    16 KiB head/tail RMW on shared pages) + read all 64 back -> 0 UBC pages!
    let swap = Arc::new(TestSwapFile::create(1, 64, 4).expect("SwapFile::create"));
    assert_eq!(
        swap.index_area_base() % (TEST_SWAP_IO_ALIGN as u64),
        0,
        "index_area_base must be 16 KiB-aligned"
    );
    let mut scratch = TestAlignedSwapBuf::new();
    for b in 0..64u32 {
        let rec = make_tagged_record(0, b, 11);
        let off = swap.kv_offset(0, b);
        swap.write_all_at_with_buf(off, &rec, &mut scratch)
            .expect("aligned swap write");
    }
    // Verify bit-exact read back via aligned scratch.
    for b in 0..64u32 {
        let expected = make_tagged_record(0, b, 11);
        let off = swap.kv_offset(0, b);
        let got = swap
            .read_exact_at_aligned(off, SSD_KV_RECORD_BYTES, &mut scratch)
            .expect("aligned swap read");
        assert_eq!(got, &expected[..], "block {b} mismatch after RMW");
    }
    let swap_len = swap.file_len().expect("swap metadata") as usize;
    assert_eq!(swap_len % TEST_SWAP_IO_ALIGN, 0);
    let (swap_resident, swap_pages) = count_resident_pages_fd(swap.as_raw_fd(), swap_len);
    assert_eq!(
        swap_resident, 0,
        "SwapFile F_NOCACHE aligned RMW + read must leave 0/{swap_pages} pages in UBC (got {swap_resident})"
    );

    // 2. Positive control: normal cached temp file write+read MUST populate UBC.
    let ctrl_path = std::env::temp_dir().join(format!(
        "ssd_kv_mincore_ctrl_{}_{}.tmp",
        std::process::id(),
        Uuid::new_v4()
    ));
    {
        use std::io::{Read, Seek, SeekFrom, Write};
        let mut ctrl = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&ctrl_path)
            .unwrap();
        let blob = vec![0x5Au8; swap_len];
        ctrl.write_all(&blob).unwrap();
        ctrl.seek(SeekFrom::Start(0)).unwrap();
        let mut back = vec![0u8; swap_len];
        ctrl.read_exact(&mut back).unwrap();
        let (ctrl_res, ctrl_pages) = count_resident_pages_fd(ctrl.as_raw_fd(), swap_len);
        assert!(
            ctrl_res > 0,
            "positive control cached file must populate UBC (got 0/{ctrl_pages})"
        );
    }
    let _ = std::fs::remove_file(&ctrl_path);

    // 3. Concurrent stress: writer thread updates odd blocks via WriteBehind
    //    RMW while reader threads continuously read even sibling blocks
    //    sharing the exact same 16 KiB pages!
    let done = Arc::new(AtomicBool::new(false));
    std::thread::scope(|scope| {
        for r_id in 0..3usize {
            let swap_r = Arc::clone(&swap);
            let done_r = Arc::clone(&done);
            scope.spawn(move || {
                let mut r_scratch = TestAlignedSwapBuf::new();
                let mut iter = 0usize;
                while !done_r.load(Ordering::Acquire) || iter < 10 {
                    for b in (0..64u32).step_by(2) {
                        let expected = make_tagged_record(0, b, 11);
                        let off = swap_r.kv_offset(0, b);
                        let got = swap_r
                            .read_exact_at_aligned(off, SSD_KV_RECORD_BYTES, &mut r_scratch)
                            .expect("concurrent reader pread");
                        assert_eq!(
                            got,
                            &expected[..],
                            "reader {r_id} observed corruption on even block {b}"
                        );
                    }
                    iter += 1;
                }
            });
        }

        let mut w_scratch = TestAlignedSwapBuf::new();
        for round in 0..8u8 {
            for b in (1..64u32).step_by(2) {
                let rec = make_tagged_record(0, b, 100 + round);
                let off = swap.kv_offset(0, b);
                swap.write_all_at_with_buf(off, &rec, &mut w_scratch)
                    .expect("concurrent writer RMW");
            }
        }
        done.store(true, Ordering::Release);
    });

    // Verify final state of both even (untouched) and odd (round 7) blocks.
    for b in 0..64u32 {
        let tag = if b.is_multiple_of(2) { 11 } else { 107 };
        let expected = make_tagged_record(0, b, tag);
        let got = swap
            .read_exact_at_aligned(swap.kv_offset(0, b), SSD_KV_RECORD_BYTES, &mut scratch)
            .unwrap();
        assert_eq!(got, &expected[..], "final mismatch on block {b}");
    }
    let (final_resident, _) = count_resident_pages_fd(swap.as_raw_fd(), swap_len);
    assert_eq!(
        final_resident, 0,
        "SwapFile must remain 0-UBC after concurrent RMW stress (got {final_resident})"
    );
}

// ============================================================================
// MFlashKV SSD KV Latency-Hiding Unit Tests (Metal Indexer, LRU, Prefetch Wave,
// Layer-Grouped Prefill, and Decode Prefetch Modes)
// ============================================================================

/// Deterministic dyadic BF16 values (`k * 0.25` for `k in -8..=8`).
/// Every 128-dim dot product is an exact multiple of `1/16` (<= 512), fitting
/// cleanly in FP32 with 0-ULP summation-order error across CPU, SIMD, and NAX.
fn det_dyadic_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let k = ((s >> 40) % 17) as i32 - 8;
            (k as f32) * 0.25
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn cpu_ssd_indexer_block_score(
    q_row: &[f32],
    plane_f32: &[f32],
    bt_vals: &[i32],
    rows_per_page: usize,
    heads: usize,
    dim: usize,
    scale: f32,
    blk: usize,
) -> f32 {
    let phys = bt_vals[blk / rows_per_page] as usize;
    let slot = blk % rows_per_page;
    let k_off = (phys * rows_per_page + slot) * dim;
    let k = &plane_f32[k_off..k_off + dim];
    let mut s = 0.0f32;
    for h in 0..heads {
        let q = &q_row[h * dim..(h + 1) * dim];
        let mut dot = 0.0f32;
        for d in 0..dim {
            dot += q[d] * k[d];
        }
        if dot > 0.0 {
            s += dot;
        }
    }
    s * scale
}

#[inline]
fn cpu_is_resident(blk: usize, res_bits: &[u32]) -> bool {
    let w = blk >> 5;
    w < res_bits.len() && ((res_bits[w] >> (blk & 31)) & 1u32) != 0
}

#[inline]
fn cpu_score_key(v: f32) -> u32 {
    if v > 0.0 { v.to_bits() } else { 0u32 }
}

fn cpu_select_topk_from_scores(scores: &[f32], active: &[bool], topk: usize) -> Vec<i32> {
    let mut pairs: Vec<(u32, usize)> = scores
        .iter()
        .enumerate()
        .filter(|&(b, _)| active[b])
        .map(|(b, &sc)| (cpu_score_key(sc), b))
        .collect();
    // Descending score key, earliest block ID wins ties.
    pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    pairs.truncate(topk);
    let mut ids: Vec<i32> = pairs.into_iter().map(|(_, b)| b as i32).collect();
    ids.sort_unstable();
    ids.resize(topk, -1);
    ids
}

fn build_resident_bitmap(nb: usize, mut pred: impl FnMut(usize) -> bool) -> Vec<u32> {
    let n_words = nb.div_ceil(32);
    let mut words = vec![0u32; n_words];
    for b in 0..nb {
        if pred(b) {
            words[b >> 5] |= 1u32 << (b & 31);
        }
    }
    words
}

fn assert_logits_all_finite(logits: &MxArray, label: &str) {
    let vals = logits.astype(DType::Float32).unwrap().to_float32().unwrap();
    assert!(!vals.is_empty(), "{label}: empty logits");
    for (idx, &v) in vals.iter().enumerate() {
        assert!(v.is_finite(), "{label}: non-finite logit at idx {idx}: {v}");
    }
}

#[test]
fn ssd_kv_metal_indexer_dual_matches_cpu_reference() {
    if !mlx_core::accelerator::host_has_metal()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }

    use mlx_core::kernels::qwen4::metal as km;

    let heads = 4usize;
    let dim = 128usize;
    let topk = 512usize;
    let rows_per_page = 8usize;
    let scale = 1.0f32 / (dim as f32).sqrt();

    // 2500 pages * 8 blocks/page = 20,000 blocks (80K tokens).
    let num_pages = 2500usize;
    let total_plane_blocks = num_pages * rows_per_page;
    let plane_bf16 = MxArray::from_float32(
        &det_dyadic_f32(total_plane_blocks * dim, 3101),
        &[num_pages as i64, rows_per_page as i64, dim as i64],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    let plane_f32 = plane_bf16.to_float32().unwrap().to_vec();

    // Coprime permutation of physical pages (`row_to_logical` page table, gcd(173, 2500) == 1).
    let bt_vals: Vec<i32> = (0..num_pages)
        .map(|p| ((p * 173 + 29) % num_pages) as i32)
        .collect();
    let bt = MxArray::from_int32(&bt_vals, &[1, num_pages as i64]).unwrap();

    // Case 1: Normal dyadic scores across T={1, 7, 8}, sparse (< topk) & dense (> topk)
    // residency bitmaps, nb <= topk, nb = 4096, and nb = 20,000 (> 16K uncached regime).
    let scenarios: &[(usize, usize, &str)] = &[
        (1, 200, "small_sparse"),
        (8, 200, "small_sparse"),
        (1, 4096, "sparse_lt_topk"),
        (7, 4096, "sparse_lt_topk"),
        (8, 4096, "sparse_lt_topk"),
        (1, 4096, "dense_gt_topk"),
        (7, 4096, "dense_gt_topk"),
        (8, 4096, "dense_gt_topk"),
        (1, 4096, "empty_bitmap"),
        (8, 4096, "short_bitmap_bounds"),
        (1, 20_000, "sparse_lt_topk"),
        (7, 20_000, "dense_gt_topk"),
        (8, 20_000, "dense_gt_topk"),
    ];

    for &(t, nb, kind) in scenarios {
        let iq = MxArray::from_float32(
            &det_dyadic_f32(t * heads * dim, 4201 + (t * 131 + nb) as u64),
            &[t as i64, heads as i64, dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let iq_f32 = iq.to_float32().unwrap().to_vec();
        let r2l = MxArray::zeros(&[t as i64], Some(DType::Int32)).unwrap();
        let nb_arr = MxArray::from_int32(&vec![nb as i32; t], &[t as i64]).unwrap();

        let res_words: Vec<u32> = match kind {
            "small_sparse" => build_resident_bitmap(nb, |b| b >= 11 && b % 4 == 3),
            "sparse_lt_topk" => {
                // ~180 resident blocks strictly below topk=512, leaving early IDs 0..40 cold.
                let stride = (nb / 180).max(1);
                build_resident_bitmap(nb, |b| b >= 40 && (b - 40).is_multiple_of(stride))
            }
            "dense_gt_topk" => {
                // ~35% resident (> topk), with mixed partial 4-block nibbles & all-cold words.
                build_resident_bitmap(nb, |b| b >= 37 && ((b * 13 + 5) % 19) < 7)
            }
            "empty_bitmap" => Vec::new(),
            "short_bitmap_bounds" => {
                // Only first 64 words (2048 blocks) present; blocks 2048..nb must be cold.
                let full = build_resident_bitmap(2048, |b| b % 3 == 1);
                assert!(full.len() < nb.div_ceil(32));
                full
            }
            _ => unreachable!(),
        };
        let res_arr = MxArray::from_uint32(&res_words, &[res_words.len() as i64]).unwrap();

        let plain_ids = km::paged_indexer_select(&iq, &plane_bf16, &bt, &r2l, &nb_arr, topk, nb)
            .unwrap()
            .expect("paged_indexer_select must succeed on Metal")
            .to_int32()
            .unwrap()
            .to_vec();
        let (dual_res, dual_all) =
            km::paged_indexer_select_dual(&iq, &plane_bf16, &bt, &r2l, &nb_arr, &res_arr, topk, nb)
                .unwrap()
                .expect("paged_indexer_select_dual must succeed on Metal");
        let got_res_ids = dual_res.to_int32().unwrap().to_vec();
        let got_all_ids = dual_all.to_int32().unwrap().to_vec();
        assert_eq!(got_res_ids.len(), t * topk);
        assert_eq!(
            got_all_ids, plain_ids,
            "T={t} nb={nb} kind={kind}: dual.1 (out_all) must match paged_indexer_select bit-for-bit"
        );

        let active: Vec<bool> = (0..nb).map(|b| cpu_is_resident(b, &res_words)).collect();
        let res_count = active.iter().filter(|&&a| a).count();

        for r in 0..t {
            let q_row = &iq_f32[r * heads * dim..(r + 1) * heads * dim];
            let scores: Vec<f32> = (0..nb)
                .map(|b| {
                    if active[b] {
                        cpu_ssd_indexer_block_score(
                            q_row,
                            &plane_f32,
                            &bt_vals,
                            rows_per_page,
                            heads,
                            dim,
                            scale,
                            b,
                        )
                    } else {
                        -1.0
                    }
                })
                .collect();
            let want_res = cpu_select_topk_from_scores(&scores, &active, topk);
            let got_res = &got_res_ids[r * topk..(r + 1) * topk];

            // Critical residency invariant: ZERO cold blocks may ever appear in dual.0.
            for (k, &id) in got_res.iter().enumerate() {
                if id == -1 {
                    assert!(
                        k >= res_count,
                        "T={t} nb={nb} kind={kind} r={r} k={k}: unexpected -1 before res_count={res_count}"
                    );
                } else {
                    let bu = id as usize;
                    assert!(
                        bu < nb && active[bu],
                        "T={t} nb={nb} kind={kind} r={r} k={k}: leaked COLD block {id}!"
                    );
                }
            }
            assert_eq!(
                got_res,
                want_res.as_slice(),
                "T={t} nb={nb} kind={kind} r={r}: dual.0 (out_resident) diverged from CPU reference"
            );
        }
    }

    // Case 2: Adversarial all-zero-score tie (`iq = all zeros` -> every block scores 0.0f!).
    // Blocks 0..64 are strictly COLD so earliest-ID tie-breaking would leak cold blocks
    // immediately if cold gating failed, while `dual.1` must still select 0..topk.
    for &(t, nb, sparse) in &[
        (1usize, 4096usize, true),
        (7, 4096, false),
        (8, 4096, false),
        (1, 20_000, true),
        (7, 20_000, false),
        (8, 20_000, false),
    ] {
        let iq_zero =
            MxArray::zeros(&[t as i64, heads as i64, dim as i64], Some(DType::BFloat16)).unwrap();
        let r2l = MxArray::zeros(&[t as i64], Some(DType::Int32)).unwrap();
        let nb_arr = MxArray::from_int32(&vec![nb as i32; t], &[t as i64]).unwrap();

        let res_words = if sparse {
            // 150 resident blocks starting at block 64 (< topk).
            build_resident_bitmap(nb, |b| (64..64 + 150 * 7).contains(&b) && (b - 64) % 7 == 0)
        } else {
            // > topk resident blocks starting at block 64 (0..64 strictly cold).
            build_resident_bitmap(nb, |b| b >= 64 && b % 3 == 1)
        };
        let res_arr = MxArray::from_uint32(&res_words, &[res_words.len() as i64]).unwrap();

        let plain_ids =
            km::paged_indexer_select(&iq_zero, &plane_bf16, &bt, &r2l, &nb_arr, topk, nb)
                .unwrap()
                .expect("paged_indexer_select zero-tie must succeed on Metal")
                .to_int32()
                .unwrap()
                .to_vec();
        let (dual_res, dual_all) = km::paged_indexer_select_dual(
            &iq_zero,
            &plane_bf16,
            &bt,
            &r2l,
            &nb_arr,
            &res_arr,
            topk,
            nb,
        )
        .unwrap()
        .expect("paged_indexer_select_dual zero-tie must succeed on Metal");
        let got_res_ids = dual_res.to_int32().unwrap().to_vec();
        let got_all_ids = dual_all.to_int32().unwrap().to_vec();

        assert_eq!(
            got_all_ids, plain_ids,
            "zero-tie T={t} nb={nb} sparse={sparse}: dual.1 must match paged_indexer_select bit-for-bit"
        );

        let mut expected_res: Vec<i32> = (0..nb)
            .filter(|&b| cpu_is_resident(b, &res_words))
            .take(topk)
            .map(|b| b as i32)
            .collect();
        expected_res.resize(topk, -1);

        for r in 0..t {
            let got = &got_res_ids[r * topk..(r + 1) * topk];
            for &id in got {
                if id >= 0 {
                    assert!(
                        cpu_is_resident(id as usize, &res_words),
                        "zero-tie T={t} nb={nb} sparse={sparse} r={r}: leaked COLD block {id}!"
                    );
                }
            }
            assert_eq!(
                got,
                expected_res.as_slice(),
                "zero-tie T={t} nb={nb} sparse={sparse} r={r}: expected earliest resident blocks only"
            );
        }
    }
}

#[test]
fn ssd_kv_true_lru_evicts_oldest_and_updates_resident_bits() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    // Part 1: True LRU policy (`set_evict_policy_lru_for_test(true)`).
    let mut lru_pool = SsdKvPool::new(1, 4, 32).unwrap();
    lru_pool.set_evict_policy_lru_for_test(true);

    // Write blocks 0, 1, 2, 3 -> LRU order: head 3 -> 2 -> 1 -> 0 tail.
    for b in 0..4usize {
        let tok_slot = lru_pool
            .prepare_write_single(0, b * SSD_KV_PAGE_TOKENS)
            .unwrap();
        assert!(tok_slot >= 0);
    }
    let bits_full = lru_pool
        .resident_bits_array(0)
        .unwrap()
        .to_uint32()
        .unwrap()
        .to_vec();
    assert_eq!(
        bits_full[0] & 0x1F,
        0b0_1111,
        "blocks 0..4 must be resident"
    );

    // Touch block 0 -> moves 0 to MRU so 1 becomes LRU (head 0 -> 3 -> 2 -> 1 tail).
    lru_pool
        .ensure_blocks_resident_and_build_table(0, &[0], 4)
        .unwrap();

    // Write block 4 -> MUST evict block 1 (NOT block 0!).
    let tok_slot4 = lru_pool
        .prepare_write_single(0, 4 * SSD_KV_PAGE_TOKENS)
        .unwrap();
    assert!(tok_slot4 >= 0);

    let l2s = lru_pool.layer_logical_to_slot_for_test(0);
    assert_eq!(l2s[1], -1, "LRU must evict oldest untouched block 1");
    assert!(l2s[0] >= 0, "LRU must retain recently touched block 0");
    assert!(l2s[2] >= 0, "LRU must retain block 2");
    assert!(l2s[3] >= 0, "LRU must retain block 3");
    assert!(l2s[4] >= 0, "LRU must map newly written block 4");

    let bits_lru = lru_pool
        .resident_bits_array(0)
        .unwrap()
        .to_uint32()
        .unwrap()
        .to_vec();
    assert_eq!(
        bits_lru[0] & 0x1F,
        (1u32 << 0) | (1u32 << 2) | (1u32 << 3) | (1u32 << 4),
        "LRU resident_bits_array must have {{0, 2, 3, 4}} set and bit 1 cleared (got {:#x})",
        bits_lru[0]
    );

    // Part 2: Clock policy (`set_evict_policy_lru_for_test(false)`) on the exact same
    // sequence: all 4 slots start with referenced=1 and hand=0, so touching block 0
    // leaves referenced=[1,1,1,1] and Clock sweeps & evicts slot 0 (block 0)!
    let mut clock_pool = SsdKvPool::new(1, 4, 32).unwrap();
    clock_pool.set_evict_policy_lru_for_test(false);
    for b in 0..4usize {
        clock_pool
            .prepare_write_single(0, b * SSD_KV_PAGE_TOKENS)
            .unwrap();
    }
    clock_pool
        .ensure_blocks_resident_and_build_table(0, &[0], 4)
        .unwrap();
    clock_pool
        .prepare_write_single(0, 4 * SSD_KV_PAGE_TOKENS)
        .unwrap();

    let clock_l2s = clock_pool.layer_logical_to_slot_for_test(0);
    assert_eq!(
        clock_l2s[0], -1,
        "Clock hand starting at slot 0 must evict block 0 after clearing referenced bits"
    );
    assert!(clock_l2s[1] >= 0, "Clock must retain block 1");
    assert!(clock_l2s[2] >= 0, "Clock must retain block 2");
    assert!(clock_l2s[3] >= 0, "Clock must retain block 3");
    assert!(clock_l2s[4] >= 0, "Clock must map newly written block 4");

    let bits_clock = clock_pool
        .resident_bits_array(0)
        .unwrap()
        .to_uint32()
        .unwrap()
        .to_vec();
    assert_eq!(
        bits_clock[0] & 0x1F,
        (1u32 << 1) | (1u32 << 2) | (1u32 << 3) | (1u32 << 4),
        "Clock resident_bits_array must have {{1, 2, 3, 4}} set and bit 0 cleared (got {:#x})",
        bits_clock[0]
    );
}

#[test]
fn ssd_kv_async_prefetch_wave_multi_layer_roundtrip_and_abort() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 4;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64; // 16 logical blocks

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    pool.set_evict_policy_lru_for_test(true);

    // Write tagged records for blocks 0..12 across all 4 layers -> spills blocks 0..4 to disk.
    for b in 0..12u32 {
        let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
        for layer in 0..NUM_LAYERS {
            let tok_slot = pool.prepare_write_single(layer, pos).unwrap();
            let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
            let rec = make_tagged_record(layer, b, 1);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .write_kv_slot(layer, slot, &rec)
                    .unwrap();
            }
        }
    }
    pool.drain_writer_for_test().unwrap();

    // Confirm blocks 0..4 are cold on disk in every layer.
    for layer in 0..NUM_LAYERS {
        let l2s = pool.layer_logical_to_slot_for_test(layer);
        let on_disk = pool.layer_on_disk_for_test(layer);
        let bits = pool
            .resident_bits_array(layer)
            .unwrap()
            .to_uint32()
            .unwrap()
            .to_vec();
        for b in 0..4usize {
            assert_eq!(l2s[b], -1, "layer {layer} block {b} should be cold on disk");
            assert_ne!(
                on_disk[b], 0,
                "layer {layer} block {b} must be marked on_disk"
            );
            assert_eq!(
                (bits[0] >> b) & 1,
                0,
                "layer {layer} resident_bits[{b}] must be 0"
            );
        }
    }

    // Phase 1: Multi-layer async prefetch wave roundtrip.
    let reqs: [(usize, &[u32]); 4] = [(0, &[0, 1]), (1, &[0, 2]), (2, &[1, 3]), (3, &[0, 1, 2])];
    let reads_before = pool.stats().ssd_read_blocks;
    let mut wave = pool
        .begin_async_prefetch_wave(48, &reqs, 12, None, 2)
        .unwrap();
    for &(layer, req_blocks) in &reqs {
        let count = pool
            .finish_async_prefetch_wave_layer(&mut wave, layer)
            .unwrap();
        assert_eq!(
            count,
            Some(req_blocks.len()),
            "layer {layer}: expected {} blocks prefetched",
            req_blocks.len()
        );
    }
    pool.finish_async_prefetch_wave(wave).unwrap();

    let total_req_blocks: u64 = reqs.iter().map(|(_, bs)| bs.len() as u64).sum();
    assert!(
        pool.stats().ssd_read_blocks >= reads_before + total_req_blocks,
        "expected ssd_read_blocks to increase by at least {total_req_blocks}, got {} -> {}",
        reads_before,
        pool.stats().ssd_read_blocks
    );

    for &(layer, req_blocks) in &reqs {
        let bits = pool
            .resident_bits_array(layer)
            .unwrap()
            .to_uint32()
            .unwrap()
            .to_vec();
        for &b in req_blocks {
            assert_eq!(
                (bits[0] >> b) & 1,
                1,
                "layer {layer} block {b} must be set in resident_bits after wave"
            );
            let slot = pool.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(slot >= 0, "layer {layer} block {b} must be hot after wave");
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .read_kv_slot(layer, slot as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(
                actual,
                make_tagged_record(layer, b, 1),
                "layer {layer} block {b} KV+scale bytes corrupted after async prefetch wave"
            );
        }
    }

    // Phase 2: Spill blocks 0..4 again, launch another wave, and immediately abort it.
    let upper_hot: [u32; 8] = [4, 5, 6, 7, 8, 9, 10, 11];
    for layer in 0..NUM_LAYERS {
        pool.ensure_blocks_resident_and_build_table(layer, &upper_hot, 12)
            .unwrap();
        pool.unpin_layer(layer);
    }
    pool.drain_writer_for_test().unwrap();

    let wave2 = pool
        .begin_async_prefetch_wave(48, &reqs, 12, None, 2)
        .unwrap();
    pool.abort_async_prefetch_wave(wave2);

    // Subsequent writes + full `hot_slots = 8` fault-in MUST succeed with ZERO leaked
    // `pinned = 2` slots (requesting all 8 hot slots simultaneously proves 0/8 leaked!).
    let all_hot_probe: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    for layer in 0..NUM_LAYERS {
        let tok_slot = pool.prepare_write_single(layer, 48).unwrap();
        assert!(
            tok_slot >= 0,
            "layer {layer}: prepare_write_single failed after abort"
        );
        pool.ensure_blocks_resident_and_build_table(layer, &all_hot_probe, 13)
            .unwrap();
        for b in 0..4u32 {
            let slot = pool.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(slot >= 0);
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .read_kv_slot(layer, slot as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(
                actual,
                make_tagged_record(layer, b, 1),
                "layer {layer} block {b} corrupted after wave abort + reload"
            );
        }
    }
}

#[test]
fn ssd_kv_layer_grouped_prefill_matches_in_ram_paged_bit_exact() {
    if !metal_ssd_kv_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();

    // 8 layers = 2 QSA layers (3, 7).
    // prompt = 256 tokens (64 blocks), hot_slots = 48 (192 hot tokens):
    //   prompt_blocks (64) > hot_slots (48),
    //   total_slots = 2 * 48 = 96 >= 64,
    //   planned_width = (96 / 64).min(2) = 1 < num_qsa (2)
    //   -> 2 layer groups exercising multi-group `LayerBoundaryFile`!
    // chunk_size = 128 -> 2 chunks ([0..128], [128..256]) across the boundary file.
    let prompt = varied_tokens(256, 0x2468_1357_9BDF_0246, c.vocab_size);
    let ar_tokens = varied_tokens(4, 0xCAFE_BABE_1234_5678, c.vocab_size);
    let verify_tokens = varied_tokens(6, 0xDEAD_BEEF_8765_4321, c.vocab_size);
    let post_rb_tokens = varied_tokens(2, 0x0102_0304_0506_0708, c.vocab_size);
    let tap_layers = [1usize, 3, 5, 7]; // spans both Group 0 (0..4) and Group 1 (4..8)

    let mut reference = new_in_ram_decoder(dir, c, 16);
    let mut candidate = new_ssd_kv_decoder(dir, c, 48, 1024);
    candidate.prefill_chunk_size = 128;
    candidate.set_ssd_kv_prefetch_for_test(Some(false));

    reference
        .set_hidden_taps_with_mode(Some(&tap_layers), decoder::hidden_taps::TapMode::StreamMean)
        .unwrap();
    candidate
        .set_hidden_taps_with_mode(Some(&tap_layers), decoder::hidden_taps::TapMode::StreamMean)
        .unwrap();

    reference
        .prefill_chunk(&prompt[..128], None, false)
        .unwrap();
    let ref_prefill_logits = reference.prefill_chunk(&prompt[128..], None, true).unwrap();
    let cand_prefill_logits = candidate
        .prefill_ssd_kv_layer_grouped(&prompt, true)
        .unwrap();

    // Verify zero attention fault-in reads beyond sequential post-prefill warmup
    // and zero prefill sub-tiles during layer-grouped prefill!
    let prefill_stats = candidate.ssd_kv.as_ref().unwrap().stats().clone();
    assert!(
        prefill_stats.prefill_warm_read_blocks > 0,
        "layer-grouped prefill must record warmup reads (got {prefill_stats:?})"
    );
    assert_eq!(
        prefill_stats.ssd_read_blocks, prefill_stats.prefill_warm_read_blocks,
        "layer-grouped prefill must perform zero attention fault-in reads beyond warmup (got {prefill_stats:?})"
    );
    assert_eq!(
        prefill_stats.ssd_read_bytes,
        prefill_stats.prefill_warm_read_blocks * (SSD_KV_RECORD_BYTES as u64),
        "ssd_read_bytes must equal prefill_warm_read_blocks * SSD_KV_RECORD_BYTES (got {prefill_stats:?})"
    );
    assert!(
        prefill_stats.ssd_reads > 0,
        "layer-grouped prefill warmup must record ssd_reads > 0 (got {prefill_stats:?})"
    );
    assert_eq!(
        prefill_stats.prefill_sub_tiles, 0,
        "layer-grouped prefill must perform 0 sub-tiles (got {prefill_stats:?})"
    );
    assert!(
        candidate.ssd_kv.as_ref().unwrap().has_cold_blocks(0)
            && candidate.ssd_kv.as_ref().unwrap().has_cold_blocks(1),
        "expected spilled cold blocks on both QSA layers after layer-grouped prefill"
    );

    assert_logits_bit_exact(
        &cand_prefill_logits,
        &ref_prefill_logits,
        "layer-grouped prefill final logits",
    );

    // Assert BIT-EXACT HiddenTaps across both layer groups and both chunks.
    let ref_taps = reference.take_hidden_taps();
    let cand_taps = candidate.take_hidden_taps();
    assert_eq!(cand_taps.len(), ref_taps.len(), "tap pass count mismatch");
    assert_eq!(cand_taps.len(), 2, "expected 2 chunk tap passes");
    for (p_idx, (ct, rt)) in cand_taps.iter().zip(ref_taps.iter()).enumerate() {
        assert_eq!(ct.first, rt.first, "tap pass {p_idx} first-row mismatch");
        assert_eq!(ct.hidden.len(), rt.hidden.len());
        for (l_idx, (ch, rh)) in ct.hidden.iter().zip(rt.hidden.iter()).enumerate() {
            assert_logits_bit_exact(
                ch,
                rh,
                &format!(
                    "layer-grouped prefill tap pass={p_idx} layer={}",
                    tap_layers[l_idx]
                ),
            );
        }
    }

    // 4 AR decode steps -> BIT-EXACT.
    for (step_idx, &tok) in ar_tokens.iter().enumerate() {
        let rl = reference.step(tok).unwrap();
        let cl = candidate.step(tok).unwrap();
        assert_logits_bit_exact(
            &cl,
            &rl,
            &format!("layer-grouped post-prefill AR step {step_idx}"),
        );
    }

    // 1 verify_chunk (6 rows) -> BIT-EXACT.
    let base_before_verify = reference.history.len();
    assert_eq!(candidate.history.len(), base_before_verify);
    let (ref_v_logits, ref_v_states) = reference.verify_chunk(&verify_tokens).unwrap();
    let (cand_v_logits, cand_v_states) = candidate.verify_chunk(&verify_tokens).unwrap();
    for row in 0..verify_tokens.len() as i64 {
        let rr = ref_v_logits.slice_axis(0, row, row + 1).unwrap();
        let cr = cand_v_logits.slice_axis(0, row, row + 1).unwrap();
        assert_logits_bit_exact(&cr, &rr, &format!("layer-grouped verify row {row}"));
    }

    // Roll back to keep = 3 (non-4-aligned frontier) + 2 AR decode steps -> BIT-EXACT.
    let keep = 3usize;
    reference
        .paged
        .as_mut()
        .unwrap()
        .rollback_last_tokens((verify_tokens.len() - keep) as u32)
        .unwrap();
    reference.restore_state(ref_v_states[keep - 1].clone());

    candidate
        .ssd_kv
        .as_mut()
        .unwrap()
        .rollback_to_len(base_before_verify + keep)
        .unwrap();
    candidate.restore_state(cand_v_states[keep - 1].clone());

    for (step_idx, &tok) in post_rb_tokens.iter().enumerate() {
        let rl = reference.step(tok).unwrap();
        let cl = candidate.step(tok).unwrap();
        assert_logits_bit_exact(
            &cl,
            &rl,
            &format!("layer-grouped post-rollback AR step {step_idx}"),
        );
    }
}

#[test]
fn ssd_kv_step_ahead_decode_and_auto_default_preserve_coherence() {
    if !metal_ssd_kv_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let (dir, base_cfg) = metal_qsa_int8_fixture();

    // Small sparse-eligible config: indexer_budget = 8 -> topk = 2,
    // 8 layers = 2 QSA layers, hot_slots = 4, prompt = 24 tokens (6 blocks > hot_slots = 4
    // AND nb = 6 > topk = 2) so sparse cold selection + prefetch ACTUALLY triggers!
    let mut c = base_cfg.clone();
    c.indexer_budget = 8;
    assert_eq!(c.indexer_n_heads, 4);
    assert_eq!(c.indexer_head_dim, 128);
    assert_eq!(c.indexer_compress_ratio, 4);
    assert_eq!(full_attention_layers(&c), 2);

    let prompt = varied_tokens(24, 0x7777_8888_9999_AAAA, c.vocab_size);
    let ar_tokens = varied_tokens(4, 0x1122_3344_5566_7788, c.vocab_size);
    let verify_tokens = varied_tokens(4, 0xAABB_CCDD_EEFF_0011, c.vocab_size);
    let post_rb_tokens = varied_tokens(2, 0x55AA_33CC_0F0F_F0F0, c.vocab_size);
    let keep = 2usize;

    // Build in-RAM LayerKVPool reference trajectory once.
    let mut reference = new_in_ram_decoder(dir, &c, 8);
    let ref_prefill = reference.prefill_chunk(&prompt, None, true).unwrap();
    let ref_ar: Vec<MxArray> = ar_tokens
        .iter()
        .map(|&tok| reference.step(tok).unwrap())
        .collect();
    let base_before_verify = reference.history.len();
    let (ref_verify, ref_v_states) = reference.verify_chunk(&verify_tokens).unwrap();
    reference
        .paged
        .as_mut()
        .unwrap()
        .rollback_last_tokens((verify_tokens.len() - keep) as u32)
        .unwrap();
    reference.restore_state(ref_v_states[keep - 1].clone());
    let ref_post_rb: Vec<MxArray> = post_rb_tokens
        .iter()
        .map(|&tok| reference.step(tok).unwrap())
        .collect();

    // Helper to run one prefetch setting end-to-end:
    // prefill -> 4 AR -> verify -> rollback -> 2 AR -> reset -> post-reset reuse.
    // `setting`: `None` leaves `Decoder::new`'s default `Auto` untouched, `Some(val)` calls
    // `set_ssd_kv_prefetch_for_test(val)`.
    let run_setting = |label: &str,
                       setting: Option<Option<bool>>,
                       assert_bit_exact: bool,
                       require_ssd_reads: bool| {
        let mut cand = new_ssd_kv_decoder(dir, &c, 4, 256);
        if let Some(opt) = setting {
            cand.set_ssd_kv_prefetch_for_test(opt);
        }

        let cand_prefill = cand.prefill_ssd_kv_layer_grouped(&prompt, true).unwrap();
        assert_logits_bit_exact(
            &cand_prefill,
            &ref_prefill,
            &format!("{label} prefill logits"),
        );
        assert!(
            cand.ssd_kv.as_ref().unwrap().has_cold_blocks(0)
                && cand.ssd_kv.as_ref().unwrap().has_cold_blocks(1),
            "{label}: expected cold blocks on both QSA layers after prefill"
        );

        for (step_idx, &tok) in ar_tokens.iter().enumerate() {
            let cl = cand.step(tok).unwrap();
            let step_label = format!("{label} AR step {step_idx}");
            if assert_bit_exact {
                assert_logits_bit_exact(&cl, &ref_ar[step_idx], &step_label);
            } else {
                assert_logits_all_finite(&cl, &step_label);
            }
        }

        let (cand_verify, cand_v_states) = cand.verify_chunk(&verify_tokens).unwrap();
        assert_eq!(cand_v_states.len(), verify_tokens.len());
        for row in 0..verify_tokens.len() as i64 {
            let cr = cand_verify.slice_axis(0, row, row + 1).unwrap();
            let row_label = format!("{label} verify row {row}");
            if assert_bit_exact {
                let rr = ref_verify.slice_axis(0, row, row + 1).unwrap();
                assert_logits_bit_exact(&cr, &rr, &row_label);
            } else {
                assert_logits_all_finite(&cr, &row_label);
            }
        }

        // Rollback + post-rollback AR steps.
        cand.ssd_kv
            .as_mut()
            .unwrap()
            .rollback_to_len(base_before_verify + keep)
            .unwrap();
        cand.restore_state(cand_v_states[keep - 1].clone());
        assert_eq!(cand.history.len(), base_before_verify + keep);

        for (step_idx, &tok) in post_rb_tokens.iter().enumerate() {
            let cl = cand.step(tok).unwrap();
            let step_label = format!("{label} post-rollback AR step {step_idx}");
            if assert_bit_exact {
                assert_logits_bit_exact(&cl, &ref_post_rb[step_idx], &step_label);
            } else {
                assert_logits_all_finite(&cl, &step_label);
            }
        }

        let stats = cand.ssd_kv.as_ref().unwrap().stats().clone();
        if require_ssd_reads {
            assert!(
                stats.ssd_read_blocks > 0,
                "{label}: expected ssd_read_blocks > 0, got {stats:?}"
            );
        }

        // Clean reset + post-reset reuse (must abort/clear wave state cleanly).
        cand.reset();
        cand.ssd_kv.as_mut().unwrap().reset().unwrap();
        assert!(cand.history.is_empty());
        assert!(cand.ssd_kv.as_ref().unwrap().request_tokens().is_empty());

        let reuse_prefill = cand.prefill_ssd_kv_layer_grouped(&prompt, true).unwrap();
        assert_logits_bit_exact(
            &reuse_prefill,
            &ref_prefill,
            &format!("{label} post-reset reuse prefill"),
        );
        for (step_idx, &tok) in ar_tokens.iter().take(2).enumerate() {
            let cl = cand.step(tok).unwrap();
            let step_label = format!("{label} post-reset reuse AR step {step_idx}");
            if assert_bit_exact {
                assert_logits_bit_exact(&cl, &ref_ar[step_idx], &step_label);
            } else {
                assert_logits_all_finite(&cl, &step_label);
            }
        }
    };

    // 1. Default Decoder::new (`Auto`) on tiny pool (< 2048 hot_slots) -> stays Off -> BIT-EXACT!
    run_setting("default_auto", None, true, false);
    // 2. Explicit `None` (`Auto`) -> stays Off on tiny pool -> BIT-EXACT!
    run_setting("explicit_auto", Some(None), true, false);
    // 3. Explicit `Some(false)` (`Off`) -> BIT-EXACT!
    run_setting("explicit_off", Some(Some(false)), true, false);
    // 4. Explicit `Some(true)` (`On`, unbiased step_ahead multi-layer ReadWave) ->
    //    finite logits, ssd_read_blocks > 0, clean rollback, reset, and post-reset reuse!
    run_setting("step_ahead_on", Some(Some(true)), false, true);
}

#[test]
fn ssd_kv_stale_prefetch_handles_rejected_after_reset_and_rollback() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64; // 16 logical blocks

    let fill_and_spill = |pool: &mut SsdKvPool, num_blocks: u32, version: u8| {
        pool.reset().unwrap();
        pool.set_evict_policy_lru_for_test(true);
        let toks = vec![1u32; (num_blocks as usize) * SSD_KV_PAGE_TOKENS];
        pool.record_tokens(&toks).unwrap();
        for b in 0..num_blocks {
            let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
            for layer in 0..NUM_LAYERS {
                let tok_slot = pool.prepare_write_single(layer, pos).unwrap();
                let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
                let rec = make_tagged_record(layer, b, version);
                // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .write_kv_slot(layer, slot, &rec)
                        .unwrap();
                }
            }
        }
        pool.drain_writer_for_test().unwrap();
    };

    let write_and_verify_fresh_hot = |pool: &mut SsdKvPool, layers: &[usize], version: u8| {
        for &layer in layers {
            for b in 0..HOT_SLOTS {
                let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
                let tok_slot = pool.prepare_write_single(layer, pos).unwrap();
                let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
                let rec = make_tagged_record(layer, b, version);
                // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .write_kv_slot(layer, slot, &rec)
                        .unwrap();
                }
            }
            assert_eq!(
                pool.layer_free_slots_len_for_test(layer),
                0,
                "layer {layer}: free_slots must be 0 after filling all {HOT_SLOTS} hot slots"
            );
            for b in 0..HOT_SLOTS {
                let slot = pool.layer_logical_to_slot_for_test(layer)[b as usize];
                assert!(slot >= 0, "layer {layer} block {b} must remain hot");
                let mut actual = [0u8; SSD_KV_RECORD_BYTES];
                // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .read_kv_slot(layer, slot as u32, &mut actual)
                        .unwrap();
                }
                assert_eq!(
                    actual,
                    make_tagged_record(layer, b, version),
                    "layer {layer} block {b} corrupted after stale abort"
                );
            }
        }
    };

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    let reqs: [(usize, &[u32]); 2] = [(0, &[0, 1]), (1, &[0, 2])];

    // 1. Reset invalidates multi-layer PendingSsdPrefetchWave (finish_layer/finish -> Err, abort -> clean).
    fill_and_spill(&mut pool, 12, 2);
    let mut wave_reset = pool
        .begin_async_prefetch_wave(48, &reqs, 12, None, 2)
        .unwrap();
    pool.reset().unwrap();
    assert!(
        pool.finish_async_prefetch_wave_layer(&mut wave_reset, 0)
            .is_err(),
        "finish_async_prefetch_wave_layer must reject stale handle after reset()"
    );
    assert!(
        pool.finish_async_prefetch_wave(wave_reset).is_err(),
        "finish_async_prefetch_wave must reject stale handle after reset()"
    );

    fill_and_spill(&mut pool, 12, 2);
    let wave_reset_abort = pool
        .begin_async_prefetch_wave(48, &reqs, 12, None, 2)
        .unwrap();
    pool.reset().unwrap();
    pool.abort_async_prefetch_wave(wave_reset_abort);
    write_and_verify_fresh_hot(&mut pool, &[0, 1], 22);

    // 2. Rollback invalidates PendingSsdPrefetchWave.
    fill_and_spill(&mut pool, 12, 4);
    let mut wave_rb = pool
        .begin_async_prefetch_wave(48, &reqs, 12, None, 2)
        .unwrap();
    pool.rollback_to_len(40).unwrap();
    assert!(
        pool.finish_async_prefetch_wave_layer(&mut wave_rb, 0)
            .is_err(),
        "finish_async_prefetch_wave_layer must reject stale handle after rollback_to_len()"
    );
    assert!(
        pool.finish_async_prefetch_wave(wave_rb).is_err(),
        "finish_async_prefetch_wave must reject stale handle after rollback_to_len()"
    );

    // 3. Non-destructive cross-pool wave rejection + clean recovery on BOTH pools.
    let mut pool_a = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    let mut pool_b = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    write_and_verify_fresh_hot(&mut pool_b, &[0, 1], 77);

    // Start `wave_a` on `pool_a`, pass `&mut wave_a` to `pool_b` (must reject non-destructively!).
    fill_and_spill(&mut pool_a, 12, 6);
    let mut wave_a = pool_a
        .begin_async_prefetch_wave(48, &reqs, 12, None, 2)
        .unwrap();
    assert!(
        pool_b
            .finish_async_prefetch_wave_layer(&mut wave_a, 0)
            .is_err(),
        "pool_b.finish_async_prefetch_wave_layer must reject pool_a handle"
    );

    // `pool_a` MUST still commit `wave_a` cleanly WITHOUT resetting `pool_a`!
    assert_eq!(
        pool_a
            .finish_async_prefetch_wave_layer(&mut wave_a, 0)
            .unwrap(),
        Some(2),
        "pool_a must still commit layer 0 after non-destructive cross-pool rejection"
    );
    assert_eq!(
        pool_a
            .finish_async_prefetch_wave_layer(&mut wave_a, 1)
            .unwrap(),
        Some(2),
        "pool_a must still commit layer 1 after non-destructive cross-pool rejection"
    );
    pool_a.finish_async_prefetch_wave(wave_a).expect(
        "pool_a.finish_async_prefetch_wave must succeed cleanly after cross-pool rejection",
    );
    for &(layer, blocks) in &reqs {
        for &b in blocks {
            let slot = pool_a.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(slot >= 0, "pool_a layer {layer} block {b} must be hot");
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool_a
                    .planes_for_test()
                    .read_kv_slot(layer, slot as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(
                actual,
                make_tagged_record(layer, b, 6),
                "pool_a layer {layer} block {b} corrupted after cross-pool rejection + commit"
            );
        }
    }

    // Cross-pool `finish_async_prefetch_wave` and `abort_async_prefetch_wave` must also reject/ignore
    // without touching `pool_b`'s hot slots.
    fill_and_spill(&mut pool_a, 12, 7);
    let wave_a2 = pool_a
        .begin_async_prefetch_wave(48, &reqs, 12, None, 2)
        .unwrap();
    assert!(
        pool_b.finish_async_prefetch_wave(wave_a2).is_err(),
        "pool_b.finish_async_prefetch_wave must reject pool_a handle"
    );
    fill_and_spill(&mut pool_a, 12, 8);
    let wave_a3 = pool_a
        .begin_async_prefetch_wave(48, &reqs, 12, None, 2)
        .unwrap();
    pool_b.abort_async_prefetch_wave(wave_a3);

    // Verify `pool_b`'s existing hot slots and contents were completely untouched.
    for layer in 0..NUM_LAYERS {
        assert_eq!(
            pool_b.layer_free_slots_len_for_test(layer),
            0,
            "pool_b layer {layer} free_slots mutated by cross-pool handle"
        );
        for b in 0..HOT_SLOTS {
            let slot = pool_b.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(slot >= 0, "pool_b layer {layer} block {b} evicted/dropped");
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool_b
                    .planes_for_test()
                    .read_kv_slot(layer, slot as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(
                actual,
                make_tagged_record(layer, b, 77),
                "pool_b layer {layer} block {b} mutated by cross-pool handle"
            );
        }
    }

    // Verify `pool_b` remains clean and able to run its own wave end-to-end!
    fill_and_spill(&mut pool_b, 12, 88);
    let mut wave_b = pool_b
        .begin_async_prefetch_wave(48, &reqs, 12, None, 2)
        .unwrap();
    assert_eq!(
        pool_b
            .finish_async_prefetch_wave_layer(&mut wave_b, 0)
            .unwrap(),
        Some(2)
    );
    assert_eq!(
        pool_b
            .finish_async_prefetch_wave_layer(&mut wave_b, 1)
            .unwrap(),
        Some(2)
    );
    pool_b.finish_async_prefetch_wave(wave_b).unwrap();
    for &(layer, blocks) in &reqs {
        for &b in blocks {
            let slot = pool_b.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(slot >= 0, "pool_b layer {layer} block {b} must be hot");
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool_b
                    .planes_for_test()
                    .read_kv_slot(layer, slot as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(
                actual,
                make_tagged_record(layer, b, 88),
                "pool_b layer {layer} block {b} mismatch after own wave"
            );
        }
    }

    // Cleanly reset `pool_a` afterwards.
    pool_a.reset().unwrap();
}

#[test]
fn ssd_kv_layer_prefill_exit_failure_blocks_false_ok_reset_and_recovers() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64;
    const PROMPT_TOKENS: usize = 48; // 12 blocks > hot_slots = 8, total_slots = 16 -> width = 1
    const PROMPT_BLOCKS: usize = PROMPT_TOKENS / SSD_KV_PAGE_TOKENS;

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    let width = pool.enter_layer_prefill(PROMPT_TOKENS).unwrap();
    assert_eq!(width, Some(1));
    pool.record_tokens(&[1u32; PROMPT_TOKENS]).unwrap();

    // Write tagged records into both layer groups' prefill windows and flush sequentially to swap.
    for q in 0..NUM_LAYERS {
        for b in 0..PROMPT_BLOCKS as u32 {
            let rec = make_tagged_record(q, b, 15);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test().write_kv_slot(q, b, &rec).unwrap();
            }
        }
        pool.flush_layer_prefill_group(q, q + 1, PROMPT_BLOCKS, None)
            .unwrap();
    }

    // Arm deterministic layer-1 allocation failure inside `exit_layer_prefill`.
    {
        let _fail_guard =
            mlx_paged_attn::ssd_kv_planes::scoped_fail_exit_layer_prefill_at_layer(Some(1));
        assert!(
            pool.exit_layer_prefill_and_warm(PROMPT_BLOCKS, None)
                .is_err(),
            "exit_layer_prefill_and_warm must propagate layer-1 allocation failure"
        );
        // Once `exit_layer_prefill` dropped `prefill_window` and failed mid-allocation,
        // `in_layer_prefill()` AND `has_normal_kv_planes()` must BOTH be false, and
        // every window/normal op must reject calls until recovery succeeds!
        assert!(
            !pool.in_layer_prefill(),
            "failed exit_layer_prefill_and_warm must leave in_layer_prefill() == false"
        );
        assert!(
            !pool.has_normal_kv_planes(),
            "failed exit_layer_prefill_and_warm must leave has_normal_kv_planes() == false"
        );
        assert!(pool.prepare_write_blocks(0, 0, 4).is_err());
        assert!(pool.record_tokens(&[1u32]).is_err());
        assert!(
            pool.flush_layer_prefill_group(0, 1, PROMPT_BLOCKS, None)
                .is_err()
        );
        // Critical invariant: while normal KV planes remain unallocated, `pool.reset()`
        // MUST return Err instead of silently returning Ok(()) with missing KV planes!
        assert!(
            pool.reset().is_err(),
            "pool.reset() must fail while exit_layer_prefill fault injection is still armed"
        );
        assert!(!pool.in_layer_prefill());
        assert!(!pool.has_normal_kv_planes());
        assert!(pool.prepare_write_blocks(0, 0, 4).is_err());
        assert!(pool.record_tokens(&[1u32]).is_err());
        assert!(
            pool.flush_layer_prefill_group(0, 1, PROMPT_BLOCKS, None)
                .is_err()
        );
    }

    // After dropping the fault guard, `pool.reset()` MUST recover normal KV planes cleanly.
    pool.reset()
        .expect("pool.reset() must succeed once exit_layer_prefill fault is cleared");

    // Verify normal writes and readback succeed across all layers after recovery.
    for layer in 0..NUM_LAYERS {
        for b in 0..HOT_SLOTS {
            let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
            let tok_slot = pool.prepare_write_single(layer, pos).unwrap();
            let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
            let rec = make_tagged_record(layer, b, 99);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .write_kv_slot(layer, slot, &rec)
                    .unwrap();
            }
        }
        for b in 0..HOT_SLOTS {
            let slot = pool.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(slot >= 0, "recovered layer {layer} block {b} must be hot");
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .read_kv_slot(layer, slot as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(
                actual,
                make_tagged_record(layer, b, 99),
                "recovered layer {layer} block {b} readback mismatch"
            );
        }
    }
}

#[test]
fn ssd_kv_layer_prefill_combined_disk_budget_falls_back_to_chunked() {
    if !metal_ssd_kv_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();

    // Same 8-layer (2 QSA) geometry as `ssd_kv_layer_grouped_prefill_matches_in_ram_paged_bit_exact`:
    // prompt = 256 (64 blocks), hot_slots = 48 -> planned_width = 1 < 2 (2 groups -> boundary file).
    let prompt = varied_tokens(256, 0x3141_5926_5358_9793, c.vocab_size);

    let mut reference = new_in_ram_decoder(dir, c, 16);
    reference
        .prefill_chunk(&prompt[..128], None, false)
        .unwrap();
    let ref_logits = reference.prefill_chunk(&prompt[128..], None, true).unwrap();

    let mut candidate = new_ssd_kv_decoder(dir, c, 48, 1024);
    candidate.prefill_chunk_size = 128;
    candidate.set_ssd_kv_prefetch_for_test(Some(false));

    let required_swap_bytes = candidate.ssd_kv.as_ref().unwrap().required_swap_bytes();
    assert!(required_swap_bytes > 0);

    // Override available swap space to cover SwapFile alone (+ 1024 B), NOT SwapFile + LayerBoundaryFile!
    let _disk_guard = scoped_swap_free_space_override(Some(required_swap_bytes + 1024));

    // Direct layer-grouped prefill must be cleanly refused BEFORE mutating pool state.
    assert!(
        candidate
            .prefill_ssd_kv_layer_grouped(&prompt, true)
            .is_err(),
        "prefill_ssd_kv_layer_grouped must reject when free space cannot fit SwapFile + LayerBoundaryFile"
    );
    assert!(
        candidate.history.is_empty(),
        "refused layer-grouped prefill must leave decoder history untouched"
    );
    assert!(
        candidate
            .ssd_kv
            .as_ref()
            .unwrap()
            .request_tokens()
            .is_empty(),
        "refused layer-grouped prefill must leave SsdKvPool untouched"
    );

    // `prefill_prompt` under the exact same override must fall back cleanly to chunk-first prefill
    // and produce BIT-EXACT logits matching the in-RAM LayerKVPool reference!
    let cand_logits = candidate.prefill_prompt(&prompt).unwrap();
    assert_logits_bit_exact(
        &cand_logits,
        &ref_logits,
        "chunk-first fallback prefill logits under tight combined disk budget",
    );
    let stats = candidate.ssd_kv.as_ref().unwrap().stats().clone();
    assert_eq!(
        stats.prefill_warm_read_blocks, 0,
        "chunk-first fallback must NOT execute layer-grouped warmup (got {stats:?})"
    );
    assert!(
        stats.evictions > 0,
        "chunk-first fallback with 64 blocks > 48 hot_slots must spill to SSD (got {stats:?})"
    );
}

#[test]
fn ssd_kv_active_prefetch_conflicts_and_rollback_reclaims_reserved_slots() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64; // 16 logical blocks

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();

    let fill_and_spill = |pool: &mut SsdKvPool, num_blocks: u32, version: u8| {
        pool.reset().unwrap();
        pool.set_evict_policy_lru_for_test(true);
        let toks = vec![1u32; (num_blocks as usize) * SSD_KV_PAGE_TOKENS];
        pool.record_tokens(&toks).unwrap();
        for b in 0..num_blocks {
            let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
            for layer in 0..NUM_LAYERS {
                let tok_slot = pool.prepare_write_single(layer, pos).unwrap();
                let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
                let rec = make_tagged_record(layer, b, version);
                // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .write_kv_slot(layer, slot, &rec)
                        .unwrap();
                }
            }
        }
        pool.drain_writer_for_test().unwrap();
    };

    // 1. Overlapping begin_async_prefetch_wave and uncommitted layer ops are rejected.
    fill_and_spill(&mut pool, 12, 1);
    let reqs: [(usize, &[u32]); 2] = [(0, &[0, 1]), (1, &[0, 2])];
    let mut wave = pool
        .begin_async_prefetch_wave(48, &reqs, 12, None, 0)
        .unwrap();

    // Starting any second wave while `wave` is active must fail cleanly.
    assert!(
        pool.begin_async_prefetch_wave(48, &reqs, 12, None, 0)
            .is_err(),
        "second begin_async_prefetch_wave must fail while wave is active"
    );

    // Uncommitted layers 0 and 1 must reject conflicting write/residency calls.
    assert!(pool.prepare_write_single(0, 48).is_err());
    assert!(pool.prepare_write_blocks(0, 48, 4).is_err());
    assert!(
        pool.ensure_blocks_resident_and_build_table(0, &[0, 1], 12)
            .is_err()
    );
    assert!(pool.prepare_write_single(1, 48).is_err());

    // Committing layer 0 unlocks layer 0 for writes & inline residency while layer 1 stays guarded!
    assert_eq!(
        pool.finish_async_prefetch_wave_layer(&mut wave, 0).unwrap(),
        Some(2)
    );
    let _ = pool.prepare_write_single(0, 48).unwrap();
    let _ = pool
        .ensure_blocks_resident_and_build_table(0, &[0, 1, 2, 3], 13)
        .unwrap();
    assert!(
        pool.prepare_write_single(1, 48).is_err(),
        "layer 1 must remain blocked while uncommitted in active wave"
    );
    assert_eq!(
        pool.finish_async_prefetch_wave_layer(&mut wave, 1).unwrap(),
        Some(2)
    );
    pool.finish_async_prefetch_wave(wave).unwrap();

    // 2. Rollback while a wave has reserved `pinned == 2` slots MUST reclaim ALL reserved slots
    //    so a full `HOT_SLOTS`-wide residency request succeeds afterward with zero leaked slots.
    let full_working_set: Vec<u32> = (0..HOT_SLOTS).collect();
    fill_and_spill(&mut pool, 12, 3);
    let wave_rb = pool
        .begin_async_prefetch_wave(48, &reqs, 12, None, 0)
        .unwrap();
    pool.rollback_to_len(40).unwrap(); // keeps blocks 0..10 (10 blocks, >= HOT_SLOTS = 8)
    assert!(
        pool.finish_async_prefetch_wave(wave_rb).is_err(),
        "rollback must invalidate pending wave handle"
    );
    for layer in 0..NUM_LAYERS {
        let _bt = pool
            .ensure_blocks_resident_and_build_table(layer, &full_working_set, 10)
            .expect(
                "full hot_slots residency must succeed after wave rollback reclaims reserved slots",
            );
        for b in 0..HOT_SLOTS {
            let slot = pool.layer_logical_to_slot_for_test(layer)[b as usize];
            assert!(slot >= 0, "layer {layer} block {b} must be hot");
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .read_kv_slot(layer, slot as u32, &mut actual)
                    .unwrap();
            }
            assert_eq!(actual, make_tagged_record(layer, b, 3));
        }
    }

    // 3. Cancellation flag aborts both `flush_layer_prefill_group` and `exit_layer_prefill_and_warm`.
    pool.reset().unwrap();
    let width = pool.enter_layer_prefill(48).unwrap();
    assert_eq!(width, Some(1));
    pool.record_tokens(&[1u32; 48]).unwrap();
    let cancelled = AtomicBool::new(true);
    assert!(
        pool.flush_layer_prefill_group(0, 1, 12, Some(&cancelled))
            .is_err(),
        "flush_layer_prefill_group must observe cancellation"
    );
    cancelled.store(false, Ordering::Relaxed);
    pool.flush_layer_prefill_group(0, 1, 12, Some(&cancelled))
        .unwrap();
    pool.flush_layer_prefill_group(1, 2, 12, Some(&cancelled))
        .unwrap();
    cancelled.store(true, Ordering::Relaxed);
    assert!(
        pool.exit_layer_prefill_and_warm(12, Some(&cancelled))
            .is_err(),
        "exit_layer_prefill_and_warm must observe cancellation"
    );
    pool.abort_layer_prefill().unwrap();
    pool.reset().unwrap();
}

#[test]
fn ssd_kv_layer_prefill_mid_group_cancel_preserves_trailing_slot() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    // 4 QSA layers, hot_slots = 8 -> total_slots = 32; prompt_blocks = 12 (48 tokens)
    // => planned_width = (32 / 12).min(4) = 2 -> Group 0 covers layers 0..2!
    const NUM_LAYERS: usize = 4;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64;
    const PROMPT_TOKENS: usize = 48;
    const PROMPT_BLOCKS: usize = PROMPT_TOKENS / SSD_KV_PAGE_TOKENS; // 12

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    let width = pool.enter_layer_prefill(PROMPT_TOKENS).unwrap();
    assert_eq!(width, Some(2), "expected 2-layer prefill group");
    pool.record_tokens(&[1u32; PROMPT_TOKENS]).unwrap();

    // Populate unique tagged records for all 12 blocks of both layers in Group 0 (layers 0 and 1).
    for q in 0..2usize {
        for b in 0..PROMPT_BLOCKS as u32 {
            let rec = make_tagged_record(q, b, 33);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test().write_kv_slot(q, b, &rec).unwrap();
            }
        }
    }

    // Trip cancellation deterministically right between layer 0 and layer 1 inside
    // `flush_layer_prefill_group(0, 2, 12, Some(&cancelled))`:
    //   check #1 (entry) -> ok
    //   check #2 (q=0 top) -> ok
    //   check #3 (q=0 chunk 0) -> ok, trips `cancelled = true`; layer 0 finishes flushing to disk
    //   check #4 (q=1 top) -> Err("prefill cancelled")!
    let cancelled = AtomicBool::new(false);
    {
        let _trip = scoped_trip_prefill_cancel_after_checks_for_test(3);
        let err = pool
            .flush_layer_prefill_group(0, 2, PROMPT_BLOCKS, Some(&cancelled))
            .expect_err("mid-group cancellation must abort flush_layer_prefill_group");
        assert!(
            err.reason.contains("cancelled"),
            "expected cancellation error, got: {}",
            err.reason
        );
    }

    assert!(
        pool.layer_on_disk_for_test(0)[..PROMPT_BLOCKS]
            .iter()
            .all(|&v| v == 1),
        "layer 0 must have completed flushing before mid-group cancellation at layer 1"
    );
    assert!(
        pool.layer_on_disk_for_test(1)[..PROMPT_BLOCKS]
            .iter()
            .all(|&v| v == 0),
        "layer 1 must not have flushed after mid-group cancellation"
    );

    // Critical invariant: layer 0's trailing slot (`prompt_blocks - 1`) MUST NOT be prematurely
    // zeroed when the group cancels mid-group!
    let trailing_slot = (PROMPT_BLOCKS - 1) as u32;
    for q in 0..2usize {
        let mut actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .read_kv_slot(q, trailing_slot, &mut actual)
                .unwrap();
        }
        assert_eq!(
            actual,
            make_tagged_record(q, trailing_slot, 33),
            "layer {q} trailing slot {trailing_slot} was prematurely zeroed on mid-group cancel"
        );
    }

    // Once cancellation clears and the whole group finishes flushing, trailing slots for BOTH
    // layers in the group are zeroed post-group, while disk records stay intact!
    cancelled.store(false, Ordering::Relaxed);
    pool.flush_layer_prefill_group(0, 2, PROMPT_BLOCKS, Some(&cancelled))
        .unwrap();
    let zero_rec = [0u8; SSD_KV_RECORD_BYTES];
    for q in 0..2usize {
        let mut actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .read_kv_slot(q, trailing_slot, &mut actual)
                .unwrap();
        }
        assert_eq!(
            actual, zero_rec,
            "layer {q} trailing slot {trailing_slot} must be zeroed after whole group flushes"
        );
    }

    // Flush Group 1 (layers 2..4) and exit layer prefill -> verify flushed trailing block 11
    // from layers 0 and 1 roundtrips bit-exact from swap!
    for q in 2..NUM_LAYERS {
        for b in 0..PROMPT_BLOCKS as u32 {
            let rec = make_tagged_record(q, b, 33);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test().write_kv_slot(q, b, &rec).unwrap();
            }
        }
    }
    pool.flush_layer_prefill_group(2, 4, PROMPT_BLOCKS, None)
        .unwrap();
    pool.exit_layer_prefill_and_warm(PROMPT_BLOCKS, None)
        .unwrap();
    for q in 0..NUM_LAYERS {
        pool.ensure_blocks_resident_and_build_table(q, &[trailing_slot], PROMPT_BLOCKS)
            .unwrap();
        let slot = pool.layer_logical_to_slot_for_test(q)[trailing_slot as usize];
        assert!(slot >= 0);
        let mut actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .read_kv_slot(q, slot as u32, &mut actual)
                .unwrap();
        }
        assert_eq!(
            actual,
            make_tagged_record(q, trailing_slot, 33),
            "layer {q} trailing block {trailing_slot} readback from swap mismatch"
        );
    }
}

#[test]
fn ssd_kv_stale_wave_handle_does_not_pin_planes_across_detach_io() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64;

    let fill_and_spill = |pool: &mut SsdKvPool, num_blocks: u32, version: u8| {
        pool.reset().unwrap();
        pool.set_evict_policy_lru_for_test(true);
        let toks = vec![1u32; (num_blocks as usize) * SSD_KV_PAGE_TOKENS];
        pool.record_tokens(&toks).unwrap();
        for b in 0..num_blocks {
            let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
            for layer in 0..NUM_LAYERS {
                let tok_slot = pool.prepare_write_single(layer, pos).unwrap();
                let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
                let rec = make_tagged_record(layer, b, version);
                // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
                unsafe {
                    pool.planes_for_test()
                        .write_kv_slot(layer, slot, &rec)
                        .unwrap();
                }
            }
        }
        pool.drain_writer_for_test().unwrap();
    };

    let reqs: [(usize, &[u32]); 2] = [(0, &[0, 1]), (1, &[0, 2])];

    // 1. Stale wave kept alive across `reset()` + `detach_io()` must NOT hold a
    //    strong reference to `SsdKvPlanes` (otherwise `debug_assert_eq!(Arc::strong_count(&planes), 1)` trips).
    let mut pool1 = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    fill_and_spill(&mut pool1, 12, 1);
    let stale_after_reset = pool1
        .begin_async_prefetch_wave(48, &reqs, 12, None, 0)
        .unwrap();
    pool1.reset().unwrap();
    assert!(
        stale_after_reset.is_layer_io_done(0) && stale_after_reset.is_layer_io_done(1),
        "weak wave handle must report io done once reset drops the active ReadJob"
    );
    let detached1 = pool1.detach_io();
    drop(detached1);
    assert!(stale_after_reset.is_layer_io_done(0));
    drop(stale_after_reset);

    // 2. Stale wave kept alive across `rollback_to_len()` + `detach_io()`.
    let mut pool2 = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    fill_and_spill(&mut pool2, 12, 2);
    let stale_after_rollback = pool2
        .begin_async_prefetch_wave(48, &reqs, 12, None, 0)
        .unwrap();
    pool2.rollback_to_len(40).unwrap();
    assert!(
        stale_after_rollback.is_layer_io_done(0) && stale_after_rollback.is_layer_io_done(1),
        "weak wave handle must report io done once rollback drops the active ReadJob"
    );
    let detached2 = pool2.detach_io();
    drop(detached2);
    assert!(stale_after_rollback.is_layer_io_done(0));
    drop(stale_after_rollback);

    // 3. Active (un-reset) wave kept alive across direct `detach_io()`, including
    //    concurrent background polling of `is_layer_io_done(0)` across a barrier
    //    to prove `PendingSsdPrefetchWave` can NEVER pin `Arc<SsdKvPlanes>`.
    let mut pool3 = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    fill_and_spill(&mut pool3, 12, 3);
    let active_wave = pool3
        .begin_async_prefetch_wave(48, &reqs, 12, None, 0)
        .unwrap();
    let start_barrier = Arc::new(std::sync::Barrier::new(2));
    let stop_polling = Arc::new(AtomicBool::new(false));
    let b_bg = Arc::clone(&start_barrier);
    let stop_bg = Arc::clone(&stop_polling);
    let poller = std::thread::spawn(move || {
        b_bg.wait();
        let mut saw_done = false;
        while !stop_bg.load(Ordering::Acquire) {
            if active_wave.is_layer_io_done(0) && active_wave.is_layer_io_done(1) {
                saw_done = true;
            }
            std::thread::yield_now();
        }
        assert!(
            active_wave.is_layer_io_done(0) && active_wave.is_layer_io_done(1),
            "wave completion must report done after reset + detach_io"
        );
        (active_wave, saw_done)
    });
    start_barrier.wait();
    std::thread::yield_now();
    pool3.reset().unwrap();
    let detached3 = pool3.detach_io();
    stop_polling.store(true, Ordering::Release);
    let (returned_wave, saw_done) = poller.join().unwrap();
    assert!(saw_done || returned_wave.is_layer_io_done(0));
    drop(detached3);
    drop(returned_wave);
}

#[test]
fn ssd_kv_decoder_exit_layer_prefill_failure_blocks_mutation_and_self_heals_on_retry() {
    if !metal_ssd_kv_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();

    // 8 layers = 2 QSA layers (3, 7); hot_slots = 48 (192 hot tokens).
    // `long_prompt` = 256 tokens (64 blocks) triggers 2-group layer prefill.
    // `short_prompt` = 64 tokens (16 blocks <= 48 hot_slots) runs ordinary chunked prefill.
    let long_prompt = varied_tokens(256, 0x1122_3344_5566_7788, c.vocab_size);
    let short_prompt = varied_tokens(64, 0x8877_6655_4433_2211, c.vocab_size);

    let mut reference = new_in_ram_decoder(dir, c, 16);
    let ref_short_logits = reference.prefill_prompt(&short_prompt).unwrap();

    let mut candidate = new_ssd_kv_decoder(dir, c, 48, 1024);
    candidate.prefill_chunk_size = 128;
    candidate.set_ssd_kv_prefetch_for_test(Some(false));

    // Inject layer-1 allocation failure so BOTH `exit_layer_prefill_and_warm`
    // AND `abort_layer_prefill` fail during layer-grouped prefill cleanup.
    {
        let _fail_guard =
            mlx_paged_attn::ssd_kv_planes::scoped_fail_exit_layer_prefill_at_layer(Some(1));
        assert!(
            candidate
                .prefill_ssd_kv_layer_grouped(&long_prompt, true)
                .is_err(),
            "layer-grouped prefill must fail when exit_layer_prefill fails on layer 1"
        );
        let ssd = candidate.ssd_kv.as_ref().unwrap();
        assert!(
            !ssd.has_normal_kv_planes(),
            "pool must report missing normal KV planes after abort_layer_prefill fails"
        );
        assert!(
            ssd.request_tokens().is_empty(),
            "failed abort_layer_prefill must still clear tokens"
        );
        assert_eq!(ssd.layer_free_slots_len_for_test(0), 48);
        assert_eq!(ssd.layer_free_slots_len_for_test(1), 48);

        // While the fault stays active, ordinary prefill and direct `prepare_write_blocks`
        // MUST fail cleanly WITHOUT mutating tokens or layer slot tables.
        assert!(
            candidate.prefill_prompt(&short_prompt).is_err(),
            "ordinary prefill must fail while normal KV planes remain missing"
        );
        assert!(
            candidate
                .ssd_kv
                .as_ref()
                .unwrap()
                .request_tokens()
                .is_empty(),
            "failed ordinary prefill must NOT mutate SsdKvPool tokens"
        );
        assert_eq!(
            candidate
                .ssd_kv
                .as_ref()
                .unwrap()
                .layer_free_slots_len_for_test(0),
            48,
            "failed ordinary prefill must NOT mutate layer 0 free_slots"
        );
        assert_eq!(
            candidate
                .ssd_kv
                .as_ref()
                .unwrap()
                .layer_free_slots_len_for_test(1),
            48,
            "failed ordinary prefill must NOT mutate layer 1 free_slots"
        );
        assert!(
            candidate
                .ssd_kv
                .as_mut()
                .unwrap()
                .prepare_write_blocks(0, 0, 8)
                .is_err(),
            "prepare_write_blocks must reject missing normal KV planes"
        );
        assert_eq!(
            candidate
                .ssd_kv
                .as_ref()
                .unwrap()
                .layer_free_slots_len_for_test(0),
            48,
            "rejected prepare_write_blocks must NOT consume free_slots"
        );
        assert_eq!(
            candidate
                .ssd_kv
                .as_ref()
                .unwrap()
                .layer_logical_to_slot_for_test(0)[0],
            -1,
            "rejected prepare_write_blocks must NOT map logical slots"
        );
    }

    // Once allocation pressure clears, retrying ordinary `prefill_prompt` directly
    // (WITHOUT calling `ssd_kv.reset()`) must self-heal normal KV planes and match
    // the in-RAM reference logits bit-exact!
    let cand_short_logits = candidate
        .prefill_prompt(&short_prompt)
        .expect("ordinary prefill must self-heal missing normal KV planes once pressure clears");
    assert!(
        candidate.ssd_kv.as_ref().unwrap().has_normal_kv_planes(),
        "normal KV planes must be restored after self-healing retry"
    );
    assert_logits_bit_exact(
        &cand_short_logits,
        &ref_short_logits,
        "self-healed ordinary prefill after failed abort_layer_prefill",
    );
}

#[test]
fn ssd_kv_exit_layer_prefill_mid_warmup_cancel_gates_pool_until_reset() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64;
    const PROMPT_TOKENS: usize = 48; // 12 blocks > hot_slots = 8 -> width = 1
    const PROMPT_BLOCKS: usize = PROMPT_TOKENS / SSD_KV_PAGE_TOKENS;

    let setup_and_cancel_mid_warmup = |pool: &mut SsdKvPool, version: u8| {
        pool.reset().unwrap();
        let width = pool.enter_layer_prefill(PROMPT_TOKENS).unwrap();
        assert_eq!(width, Some(1));
        pool.record_tokens(&[1u32; PROMPT_TOKENS]).unwrap();

        for q in 0..NUM_LAYERS {
            for b in 0..PROMPT_BLOCKS as u32 {
                let rec = make_tagged_record(q, b, version);
                // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
                unsafe {
                    pool.planes_for_test().write_kv_slot(q, b, &rec).unwrap();
                }
            }
            pool.flush_layer_prefill_group(q, q + 1, PROMPT_BLOCKS, None)
                .unwrap();
        }

        // Trip cancellation deterministically right AFTER layer 0 finishes warming
        // (checks: #1 entry, #2 pre-exit, #3 layer 0 top, #4 layer 0 sink chunk,
        // #5 layer 0 tail chunk -> flips `cancelled = true`; #6 layer 1 top -> Err!).
        let cancelled = AtomicBool::new(false);
        {
            let _trip = scoped_trip_prefill_cancel_after_checks_for_test(5);
            let err = pool
                .exit_layer_prefill_and_warm(PROMPT_BLOCKS, Some(&cancelled))
                .expect_err("mid-warmup cancellation at layer 1 must return Err");
            assert!(
                err.reason.contains("cancelled"),
                "expected cancellation error, got: {}",
                err.reason
            );
        }

        // Pool must report `!has_normal_kv_planes()` and `!in_layer_prefill()`,
        // and reject every normal and prefill-window op until `reset()` or `abort_layer_prefill()`.
        assert!(
            !pool.has_normal_kv_planes(),
            "WarmIncomplete pool must report has_normal_kv_planes() == false"
        );
        assert!(
            !pool.in_layer_prefill(),
            "WarmIncomplete pool must report in_layer_prefill() == false"
        );
        assert!(
            pool.ensure_blocks_resident_and_build_table(0, &[0, 1], PROMPT_BLOCKS)
                .is_err(),
            "ensure_blocks_resident_and_build_table must reject WarmIncomplete pool"
        );
        assert!(
            pool.prepare_write_single(0, 0).is_err(),
            "prepare_write_single must reject WarmIncomplete pool"
        );
        assert!(
            pool.prepare_write_blocks(0, 0, 4).is_err(),
            "prepare_write_blocks must reject WarmIncomplete pool"
        );
        assert!(
            pool.kv_pool_arrays(0).is_err(),
            "kv_pool_arrays must reject WarmIncomplete pool"
        );
        assert!(
            pool.build_current_block_table(0, PROMPT_BLOCKS).is_err(),
            "build_current_block_table must reject WarmIncomplete pool"
        );
        assert!(
            pool.flush_layer_prefill_group(0, 1, PROMPT_BLOCKS, None)
                .is_err(),
            "flush_layer_prefill_group must reject WarmIncomplete pool"
        );
        assert!(
            pool.index_pool_array(0).is_err(),
            "index_pool_array must reject WarmIncomplete pool"
        );
        assert!(
            pool.index_rows_ref(0, 1).is_err(),
            "index_rows_ref must reject WarmIncomplete pool"
        );
        let dummy_idx_keys =
            MxArray::zeros(&[1, SSD_KV_INDEX_DIM as i64], Some(DType::BFloat16)).unwrap();
        assert!(
            pool.store_index_rows(0, &dummy_idx_keys, 0).is_err(),
            "store_index_rows must reject WarmIncomplete pool"
        );
    };

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();

    // 1. Recovery via `reset()`.
    setup_and_cancel_mid_warmup(&mut pool, 41);
    pool.reset()
        .expect("reset() must clear WarmIncomplete and restore pool cleanly");
    assert!(pool.has_normal_kv_planes());
    let _ = pool.prepare_write_single(0, 0).unwrap();
    let _ = pool.kv_pool_arrays(0).unwrap();
    let _ = pool.build_current_block_table(0, 1).unwrap();

    // 2. Recovery via `abort_layer_prefill()`.
    setup_and_cancel_mid_warmup(&mut pool, 42);
    pool.abort_layer_prefill()
        .expect("abort_layer_prefill() must clear WarmIncomplete and restore pool cleanly");
    assert!(pool.has_normal_kv_planes());
    let _ = pool.prepare_write_single(1, 0).unwrap();
    let _ = pool.kv_pool_arrays(1).unwrap();
    let _ = pool.build_current_block_table(1, 1).unwrap();
}

#[test]
fn ssd_kv_exit_layer_prefill_rejects_unflushed_layers_on_reused_swap_file() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64;
    const PROMPT_TOKENS: usize = 48; // 12 blocks > hot_slots = 8 -> width = 1
    const PROMPT_BLOCKS: usize = PROMPT_TOKENS / SSD_KV_PAGE_TOKENS;

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();

    // Sequence 1: populate and flush BOTH layers to the swap file, then reset.
    assert_eq!(pool.enter_layer_prefill(PROMPT_TOKENS).unwrap(), Some(1));
    pool.record_tokens(&[1u32; PROMPT_TOKENS]).unwrap();
    for q in 0..NUM_LAYERS {
        for b in 0..PROMPT_BLOCKS as u32 {
            let rec = make_tagged_record(q, b, 10);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test().write_kv_slot(q, b, &rec).unwrap();
            }
        }
        pool.flush_layer_prefill_group(q, q + 1, PROMPT_BLOCKS, None)
            .unwrap();
    }
    pool.exit_layer_prefill_and_warm(PROMPT_BLOCKS, None)
        .unwrap();
    pool.reset().unwrap();

    // Sequence 2 on the SAME reused swap file: flush ONLY layer 0 (leaving layer 1 unflushed).
    assert_eq!(pool.enter_layer_prefill(PROMPT_TOKENS).unwrap(), Some(1));
    pool.record_tokens(&[2u32; PROMPT_TOKENS]).unwrap();
    for b in 0..PROMPT_BLOCKS as u32 {
        let rec = make_tagged_record(0, b, 20);
        // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
        unsafe {
            pool.planes_for_test().write_kv_slot(0, b, &rec).unwrap();
        }
    }
    pool.flush_layer_prefill_group(0, 1, PROMPT_BLOCKS, None)
        .unwrap();

    // Calling `exit_layer_prefill_and_warm` with layer 1 unflushed MUST return Err
    // (refusing to publish stale Sequence-1 swap records for layer 1) while leaving
    // the active prefill window intact so the caller can finish flushing layer 1!
    let err = pool
        .exit_layer_prefill_and_warm(PROMPT_BLOCKS, None)
        .expect_err("exit_layer_prefill_and_warm must reject unflushed layer 1");
    assert!(
        err.reason.contains("unflushed"),
        "expected unflushed error, got: {}",
        err.reason
    );
    assert!(
        pool.in_layer_prefill(),
        "rejected exit_layer_prefill_and_warm must leave active prefill window intact"
    );

    // Finish flushing layer 1 with Sequence-2 records, then exit cleanly and verify readback.
    for b in 0..PROMPT_BLOCKS as u32 {
        let rec = make_tagged_record(1, b, 20);
        // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
        unsafe {
            pool.planes_for_test().write_kv_slot(1, b, &rec).unwrap();
        }
    }
    pool.flush_layer_prefill_group(1, 2, PROMPT_BLOCKS, None)
        .unwrap();
    pool.exit_layer_prefill_and_warm(PROMPT_BLOCKS, None)
        .unwrap();
    assert!(pool.has_normal_kv_planes());

    pool.ensure_blocks_resident_and_build_table(1, &[0, 5, 11], PROMPT_BLOCKS)
        .unwrap();
    for b in [0u32, 5, 11] {
        let slot = pool.layer_logical_to_slot_for_test(1)[b as usize];
        assert!(slot >= 0);
        let mut actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .read_kv_slot(1, slot as u32, &mut actual)
                .unwrap();
        }
        assert_eq!(
            actual,
            make_tagged_record(1, b, 20),
            "layer 1 block {b} must contain Sequence-2 data, not stale Sequence-1 swap data"
        );
    }
}

#[test]
fn ssd_kv_flush_layer_prefill_group_rejects_repeat_flush_preserving_trailing_block() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64;
    const PROMPT_TOKENS: usize = 48; // 12 blocks > hot_slots = 8; total_slots = 16 -> width = 1 (or 24 / 12 = 2 with 4 layers)
    const PROMPT_BLOCKS: usize = PROMPT_TOKENS / SSD_KV_PAGE_TOKENS;
    let trailing_block = (PROMPT_BLOCKS - 1) as u32;

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    assert_eq!(pool.enter_layer_prefill(PROMPT_TOKENS).unwrap(), Some(1));
    pool.record_tokens(&[7u32; PROMPT_TOKENS]).unwrap();

    // Flush both layers sequentially; each completed flush zeroes its window's trailing slot.
    for q in 0..NUM_LAYERS {
        for b in 0..PROMPT_BLOCKS as u32 {
            let rec = make_tagged_record(q, b, 55);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test().write_kv_slot(q, b, &rec).unwrap();
            }
        }
        pool.flush_layer_prefill_group(q, q + 1, PROMPT_BLOCKS, None)
            .unwrap();
    }

    // Cancel `exit_layer_prefill_and_warm` right at entry (before dropping the window).
    let cancelled = AtomicBool::new(true);
    assert!(
        pool.exit_layer_prefill_and_warm(PROMPT_BLOCKS, Some(&cancelled))
            .is_err(),
        "cancelled exit_layer_prefill_and_warm must fail before dropping window"
    );
    assert!(pool.in_layer_prefill());

    // Calling `flush_layer_prefill_group` a second time for an already-flushed group MUST
    // return Err and MUST NOT overwrite the valid trailing block on disk with the zeroed window slot!
    for q in 0..NUM_LAYERS {
        let err = pool
            .flush_layer_prefill_group(q, q + 1, PROMPT_BLOCKS, None)
            .expect_err("repeat flush_layer_prefill_group for already-flushed layer must fail");
        assert!(
            err.reason.contains("already flushed"),
            "expected already-flushed error, got: {}",
            err.reason
        );
    }

    // Reject mismatched `prompt_blocks` (`0` or shortened `prompt_blocks - 1`) without
    // dropping the active prefill window!
    for bad_blocks in [0usize, PROMPT_BLOCKS - 1] {
        let err = pool
            .exit_layer_prefill_and_warm(bad_blocks, None)
            .expect_err("exit_layer_prefill_and_warm must reject prompt_blocks != window_slots");
        assert!(
            err.reason.contains("window_slots"),
            "expected window_slots mismatch error for {bad_blocks}, got: {}",
            err.reason
        );
        assert!(
            pool.in_layer_prefill(),
            "rejected exit_layer_prefill_and_warm({bad_blocks}) must leave active prefill window intact"
        );
    }

    // Subsequent `exit_layer_prefill_and_warm` succeeds and reads back the original non-zero
    // trailing KV block bit-exact for every layer!
    pool.exit_layer_prefill_and_warm(PROMPT_BLOCKS, None)
        .unwrap();
    assert!(pool.has_normal_kv_planes());
    for q in 0..NUM_LAYERS {
        pool.ensure_blocks_resident_and_build_table(q, &[trailing_block], PROMPT_BLOCKS)
            .unwrap();
        let slot = pool.layer_logical_to_slot_for_test(q)[trailing_block as usize];
        assert!(slot >= 0);
        let mut actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .read_kv_slot(q, slot as u32, &mut actual)
                .unwrap();
        }
        assert_eq!(
            actual,
            make_tagged_record(q, trailing_block, 55),
            "layer {q} trailing block {trailing_block} must stay intact (not zeroed)"
        );
    }
}

#[test]
fn ssd_kv_headroom_top_up_evicts_past_existing_free_slots_and_avoids_repeat_sync() {
    if !mlx_core::accelerator::host_has_metal() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64;

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    pool.set_evict_policy_lru_for_test(true);

    // Fill 5 hot blocks on both layers -> `free_slots.len() == 3` (< min_write_headroom = 4).
    pool.record_tokens(&[1u32; 5 * SSD_KV_PAGE_TOKENS]).unwrap();
    for b in 0..5u32 {
        let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
        for layer in 0..NUM_LAYERS {
            let tok_slot = pool.prepare_write_single(layer, pos).unwrap();
            let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
            let rec = make_tagged_record(layer, b, 66);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .write_kv_slot(layer, slot, &rec)
                    .unwrap();
            }
        }
    }
    for layer in 0..NUM_LAYERS {
        assert_eq!(pool.layer_free_slots_len_for_test(layer), 3);
    }

    let reqs: [(usize, &[u32]); 2] = [(0, &[2, 3]), (1, &[2, 3])];
    let evicts_before = pool.stats().evictions;

    // First all-hit wave with `min_write_headroom = 4` must evict 1 unpinned slot per layer
    // so `free_slots.len()` rises from 3 -> 4 (instead of recycling the 3 already-free slots).
    let mut wave1 = pool
        .begin_async_prefetch_wave(20, &reqs, 5, None, 4)
        .unwrap();
    for layer in 0..NUM_LAYERS {
        assert_eq!(
            pool.finish_async_prefetch_wave_layer(&mut wave1, layer)
                .unwrap(),
            Some(0)
        );
    }
    pool.finish_async_prefetch_wave(wave1).unwrap();

    for layer in 0..NUM_LAYERS {
        assert_eq!(
            pool.layer_free_slots_len_for_test(layer),
            4,
            "layer {layer} headroom top-up must advance free_slots from 3 -> 4"
        );
    }
    assert_eq!(
        pool.stats().evictions - evicts_before,
        NUM_LAYERS as u64,
        "expected exactly 1 unpinned eviction per layer during headroom top-up"
    );

    // Second identical all-hit wave with `min_write_headroom = 4` now sees `free_now == 4 >= 4`
    // and must trigger ZERO additional GPU syncs and ZERO additional evictions!
    let syncs_after_wave1 = pool.stats().gpu_syncs;
    let evicts_after_wave1 = pool.stats().evictions;
    let mut wave2 = pool
        .begin_async_prefetch_wave(20, &reqs, 5, None, 4)
        .unwrap();
    for layer in 0..NUM_LAYERS {
        assert_eq!(
            pool.finish_async_prefetch_wave_layer(&mut wave2, layer)
                .unwrap(),
            Some(0)
        );
    }
    pool.finish_async_prefetch_wave(wave2).unwrap();

    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_after_wave1,
        "second all-hit wave must trigger 0 additional GPU syncs once headroom is topped up"
    );
    assert_eq!(
        pool.stats().evictions,
        evicts_after_wave1,
        "second all-hit wave must trigger 0 additional evictions once headroom is topped up"
    );

    // Confirm the evicted LRU block 0 was persisted cleanly to swap and faults back bit-exact.
    pool.drain_writer_for_test().unwrap();
    for layer in 0..NUM_LAYERS {
        pool.ensure_blocks_resident_and_build_table(layer, &[0], 5)
            .unwrap();
        let slot = pool.layer_logical_to_slot_for_test(layer)[0];
        assert!(slot >= 0);
        let mut actual = [0u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
        unsafe {
            pool.planes_for_test()
                .read_kv_slot(layer, slot as u32, &mut actual)
                .unwrap();
        }
        assert_eq!(actual, make_tagged_record(layer, 0, 66));
    }
}

fn cuda_ssd_kv_available() -> bool {
    !mlx_core::accelerator::host_has_metal()
        && mlx_core::accelerator::cuda_ops_available()
        && mlx_core::models::qwen4_exp::cuda_paged_qsa_sm_supported()
        && mlx_core::models::qwen4_exp::cuda_qwen4_fast_enabled()
        && SsdKvPlanes::is_supported_for(mlx_core::models::qwen4_exp::ssd_kv::SsdKvFormat::Bf16)
}

fn write_cuda_qsa_fixture(dir: &Path, kv_format: KvFormat) -> config::Config {
    write_cuda_qsa_fixture_opts(dir, kv_format, false)
}

fn write_cuda_qsa_fixture_opts(
    dir: &Path,
    kv_format: KvFormat,
    include_mtp: bool,
) -> config::Config {
    let source = mlx_core_tests::fixture("qwen4-exp").join("bf16/paged");
    let mut raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(source.join("config.json")).unwrap()).unwrap();
    let text = &mut raw["text_config"];
    text["num_hidden_layers"] = QSA_NUM_LAYERS.into();
    text["num_attention_heads"] = QSA_NUM_ATTENTION_HEADS.into();
    text["num_key_value_heads"] = QSA_NUM_KV_HEADS.into();
    text["head_dim"] = QSA_HEAD_DIM.into();
    text["indexer_n_heads"] = QSA_INDEXER_HEADS.into();
    text["indexer_head_dim"] = QSA_INDEXER_DIM.into();
    text["indexer_compress_ratio"] = QSA_COMPRESS_RATIO.into();
    text["indexer_budget"] = QSA_INDEXER_BUDGET.into();
    text["max_position_embeddings"] = QSA_MAX_POSITIONS.into();
    text["rope_parameters"]["partial_rotary_factor"] = 0.25.into();
    text["rope_parameters"]["mrope_section"] = serde_json::json!([12, 10, 10]);
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&raw).unwrap()).unwrap();

    let mut c = config::Config::parse(&raw).unwrap();
    c.kv_format = kv_format;
    c.activation_bf16 = true;

    let (h, hd) = (c.hidden_size, c.head_dim);
    let (nh, kh) = (c.num_attention_heads, c.num_key_value_heads);
    let (ih, id) = (c.indexer_n_heads, c.indexer_head_dim);

    let bytes = std::fs::read(source.join("model.safetensors")).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    let data = &bytes[8 + header_len..];

    let widen_spec = |name: &str| -> Option<(Vec<usize>, f32)> {
        let specs: [(&str, Vec<usize>, f32); 9] = [
            ("self_attn.q_proj.weight", vec![nh * 2 * hd, h], 0.25),
            ("self_attn.k_proj.weight", vec![kh * hd, h], 0.25),
            ("self_attn.v_proj.weight", vec![kh * hd, h], 0.25),
            ("self_attn.o_proj.weight", vec![h, nh * hd], 0.0625),
            ("self_attn.q_norm.weight", vec![hd], 0.0),
            ("self_attn.k_norm.weight", vec![hd], 0.0),
            (
                "self_attn.indexer.index_qk_proj.weight",
                vec![(ih + 1) * id, h],
                0.5,
            ),
            ("self_attn.indexer.q_layernorm.weight", vec![id], 0.0),
            ("self_attn.indexer.k_layernorm.weight", vec![id], 0.0),
        ];
        specs
            .into_iter()
            .find(|(suffix, _, _)| name.ends_with(suffix))
            .map(|(_, shape, scale)| (shape, scale))
    };

    let mut tensors: Vec<(String, serde_json::Value, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, meta) in &header {
        if name == "__metadata__" || (!include_mtp && name.starts_with("mtp.")) {
            continue;
        }
        let offsets = meta["data_offsets"].as_array().unwrap();
        let (a, b) = (
            offsets[0].as_u64().unwrap() as usize,
            offsets[1].as_u64().unwrap() as usize,
        );
        let orig_shape: Vec<usize> = meta["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect();
        let orig_dtype = meta["dtype"].clone();
        let orig_bytes = &data[a..b];

        let emit =
            |out_name: String,
             out_tensors: &mut Vec<(String, serde_json::Value, Vec<usize>, Vec<u8>)>| {
                if let Some((shape, scale)) = widen_spec(&out_name) {
                    let count: usize = shape.iter().product();
                    let payload = deterministic_bf16_payload(&out_name, count, scale);
                    out_tensors.push((out_name, "BF16".into(), shape, payload));
                } else {
                    out_tensors.push((
                        out_name,
                        orig_dtype.clone(),
                        orig_shape.clone(),
                        orig_bytes.to_vec(),
                    ));
                }
            };

        emit(name.clone(), &mut tensors);

        if let Some(rest) = name.strip_prefix("model.language_model.layers.")
            && let Some((idx_str, suffix)) = rest.split_once('.')
            && let Ok(src_layer) = idx_str.parse::<usize>()
            && src_layer < 4
            && !suffix.starts_with("ple.")
        {
            let cloned_name = format!("model.language_model.layers.{}.{suffix}", src_layer + 4);
            emit(cloned_name, &mut tensors);
        }
    }

    let mut out_header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, payload) in &tensors {
        out_header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [offset, offset + payload.len()],
            }),
        );
        offset += payload.len();
    }
    let mut head = serde_json::to_vec(&out_header).unwrap();
    while !head.len().is_multiple_of(8) {
        head.push(b' ');
    }
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head);
    for (_, _, _, payload) in &tensors {
        file.extend(payload);
    }
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    c
}

fn assert_logits_close_cuda(
    actual: &MxArray,
    expected: &MxArray,
    max_abs_tol: f32,
    require_same_argmax: bool,
    label: &str,
) {
    let af: Vec<f32> = actual
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    let ef: Vec<f32> = expected
        .astype(DType::Float32)
        .unwrap()
        .to_float32()
        .unwrap()
        .to_vec();
    assert_eq!(af.len(), ef.len(), "{label}: length mismatch");
    let mut max_diff = 0.0f32;
    let mut best_a = (0usize, f32::NEG_INFINITY);
    let mut best_e = (0usize, f32::NEG_INFINITY);
    for (idx, (&a, &e)) in af.iter().zip(ef.iter()).enumerate() {
        assert!(a.is_finite(), "{label}: non-finite actual at {idx}: {a}");
        assert!(e.is_finite(), "{label}: non-finite expected at {idx}: {e}");
        max_diff = max_diff.max((a - e).abs());
        if a > best_a.1 {
            best_a = (idx, a);
        }
        if e > best_e.1 {
            best_e = (idx, e);
        }
    }
    assert!(
        max_diff <= max_abs_tol,
        "{label}: max abs diff {max_diff} exceeds tol {max_abs_tol} (actual argmax={}, expected argmax={})",
        best_a.0,
        best_e.0
    );
    if require_same_argmax {
        assert_eq!(
            best_a.0, best_e.0,
            "{label}: argmax mismatch ({} vs {}, max_diff={max_diff})",
            best_a.0, best_e.0
        );
    }
}

fn run_cuda_ssd_kv_parity_for_format(
    kv_format: KvFormat,
    ssd_fmt: mlx_core::models::qwen4_exp::ssd_kv::SsdKvFormat,
) {
    use mlx_core::models::qwen4_exp::ssd_kv::SsdKvPool;

    if !cuda_ssd_kv_available() || !SsdKvPlanes::is_supported_for(ssd_fmt) {
        return;
    }

    let dir = TempDir::new(&format!("qwen4-cuda-ssd-kv-{ssd_fmt:?}"));
    let c = write_cuda_qsa_fixture(dir.path(), kv_format);
    let num_qsa = full_attention_layers(&c);
    assert_eq!(num_qsa, 2);

    // 96-token prompt = 24 four-token blocks (> topk=8 -> sparse QSA active).
    // `hot_slots = 16` (< 24 blocks) forces cold spills, evictions, and
    // layer-grouped prefill (`total_slots = 32 >= 24`, `width = 1`, `groups = 2`).
    let prompt = varied_tokens(96, 0xC0DA_55D0, c.vocab_size);
    let decode_tokens = varied_tokens(8, 0xDEC0_DE01, c.vocab_size);
    const HOT_SLOTS: u32 = 16;
    const MAX_TOKENS: u32 = 512;

    // 0. Bit-exact spilled decode test: 64-token prompt fills all 16 hot slots
    // with zero prefill sub-tiling (so prefill is bit-exact with all-hot), then
    // 12 AR decode steps cross 3 block boundaries (`blocks 16..19`), forcing
    // dirty evictions to SSD and cold faults back from SSD. Every single step
    // MUST match all-hot `SsdKvPool` bit-exact (0.0 diff).
    {
        let p64 = varied_tokens(64, 0xB17E_AC70, c.vocab_size);
        let d12 = varied_tokens(12, 0xD120_0001, c.vocab_size);
        let mut hot64 = new_decoder(dir.path(), &c);
        hot64.context_window = MAX_TOKENS as usize;
        hot64.ssd_kv = Some(SsdKvPool::new_with_format(num_qsa, 64, MAX_TOKENS, ssd_fmt).unwrap());
        hot64.set_ssd_kv_prefetch_for_test(Some(false));
        let hot64_pf = hot64.prefill_prompt(&p64).unwrap();
        let hot64_steps: Vec<MxArray> = d12.iter().map(|&tok| hot64.step(tok).unwrap()).collect();

        let mut spill64 = new_decoder(dir.path(), &c);
        spill64.context_window = MAX_TOKENS as usize;
        spill64.ssd_kv =
            Some(SsdKvPool::new_with_format(num_qsa, HOT_SLOTS, MAX_TOKENS, ssd_fmt).unwrap());
        spill64.set_ssd_kv_prefetch_for_test(Some(false));
        let spill64_pf = spill64.prefill_prompt(&p64).unwrap();
        assert_logits_close_cuda(
            &spill64_pf,
            &hot64_pf,
            0.0,
            true,
            &format!("CUDA {ssd_fmt:?} bit-exact spill64 prefill"),
        );
        for (j, &tok) in d12.iter().enumerate() {
            let out = spill64.step(tok).unwrap();
            assert_logits_close_cuda(
                &out,
                &hot64_steps[j],
                0.0,
                true,
                &format!("CUDA {ssd_fmt:?} bit-exact spill64 decode step {j}"),
            );
        }
        let s64 = spill64.ssd_kv.as_ref().unwrap().stats().clone();
        assert!(
            s64.evictions > 0 && s64.ssd_writes > 0 && s64.ssd_reads > 0,
            "CUDA {ssd_fmt:?} spill64 must exercise evictions ({}), writes ({}), and reads ({})",
            s64.evictions,
            s64.ssd_writes,
            s64.ssd_reads
        );
    }

    // 1a. Reference in-RAM `LayerKVPool` decoder (single 96-token prefill chunk).
    let mut ref_dec = new_in_ram_decoder(dir.path(), &c, 32);
    ref_dec.context_window = MAX_TOKENS as usize;
    let ref_prefill = ref_dec.prefill_prompt(&prompt).unwrap();
    let mut ref_decode = Vec::with_capacity(decode_tokens.len());
    for &tok in &decode_tokens {
        ref_decode.push(ref_dec.step(tok).unwrap());
    }

    // 1b. Reference in-RAM `LayerKVPool` decoder with identical 48+48 chunking.
    let mut ref_2c = new_in_ram_decoder(dir.path(), &c, 32);
    ref_2c.context_window = MAX_TOKENS as usize;
    let _ = ref_2c.prefill_chunk(&prompt[..48], None, false).unwrap();
    let ref_2c_prefill = ref_2c.prefill_chunk(&prompt[48..], None, true).unwrap();
    let mut ref_2c_decode = Vec::with_capacity(decode_tokens.len());
    for &tok in &decode_tokens {
        ref_2c_decode.push(ref_2c.step(tok).unwrap());
    }

    // 1c. All-hot `SsdKvPool` (`hot_slots = 64`, zero eviction/spilling) with 48+48 chunking.
    let mut hot_dec = new_decoder(dir.path(), &c);
    hot_dec.context_window = MAX_TOKENS as usize;
    hot_dec.ssd_kv = Some(SsdKvPool::new_with_format(num_qsa, 64, MAX_TOKENS, ssd_fmt).unwrap());
    hot_dec.set_ssd_kv_prefetch_for_test(Some(false));
    let _ = hot_dec.prefill_chunk(&prompt[..48], None, false).unwrap();
    let hot_prefill = hot_dec.prefill_chunk(&prompt[48..], None, true).unwrap();
    let mut hot_decode = Vec::with_capacity(decode_tokens.len());
    for &tok in &decode_tokens {
        hot_decode.push(hot_dec.step(tok).unwrap());
    }
    assert_logits_close_cuda(
        &hot_prefill,
        &ref_2c_prefill,
        1e-2,
        true,
        &format!("CUDA {ssd_fmt:?} all-hot SsdKvPool vs LayerKVPool (48+48) prefill"),
    );
    for (step_idx, out) in hot_decode.iter().enumerate() {
        assert_logits_close_cuda(
            out,
            &ref_2c_decode[step_idx],
            2e-2,
            true,
            &format!(
                "CUDA {ssd_fmt:?} all-hot SsdKvPool vs LayerKVPool (48+48) decode step {step_idx}"
            ),
        );
    }

    // 2. Chunk-first `SsdKvPool` with cold spills + sub-tiling (`PREFETCH=0` exact mode).
    let mut exact_dec = new_decoder(dir.path(), &c);
    exact_dec.context_window = MAX_TOKENS as usize;
    exact_dec.ssd_kv =
        Some(SsdKvPool::new_with_format(num_qsa, HOT_SLOTS, MAX_TOKENS, ssd_fmt).unwrap());
    exact_dec.set_ssd_kv_prefetch_for_test(Some(false));
    // Two 48-token chunks: chunk 1 writes blocks 0..12, chunk 2 writes blocks 12..24
    // (evicting blocks from chunk 1 -> `has_cold == true`, forcing `ssd_kv_index_select_cuda`
    // + cold faulting / sub-tiling).
    let _ = exact_dec.prefill_chunk(&prompt[..48], None, false).unwrap();
    let exact_prefill = exact_dec.prefill_chunk(&prompt[48..], None, true).unwrap();
    // Sub-tiled prefill (`hot_slots=16 < qt_bq * (topk + 1)`) alters `qt_bq` tile
    // grouping by ~1 BF16 ULP (`~0.01`), which can occasionally flip a close top-8
    // tie on later decode steps while preserving exact argmax.
    assert_logits_close_cuda(
        &exact_prefill,
        &hot_prefill,
        2e-2,
        true,
        &format!("CUDA {ssd_fmt:?} spilled vs all-hot SsdKvPool prefill"),
    );
    assert_logits_close_cuda(
        &exact_prefill,
        &ref_2c_prefill,
        2e-2,
        true,
        &format!("CUDA {ssd_fmt:?} chunk-first PREFETCH=0 vs LayerKVPool (48+48) prefill"),
    );
    for (step_idx, &tok) in decode_tokens.iter().enumerate() {
        let out = exact_dec.step(tok).unwrap();
        assert_logits_close_cuda(
            &out,
            &hot_decode[step_idx],
            0.25,
            true,
            &format!("CUDA {ssd_fmt:?} spilled vs all-hot SsdKvPool decode step {step_idx}"),
        );
        assert_logits_close_cuda(
            &out,
            &ref_2c_decode[step_idx],
            0.25,
            true,
            &format!("CUDA {ssd_fmt:?} PREFETCH=0 vs LayerKVPool (48+48) decode step {step_idx}"),
        );
    }
    let exact_stats = exact_dec.ssd_kv.as_ref().unwrap().stats().clone();
    assert!(
        exact_stats.ssd_writes > 0
            && exact_stats.ssd_reads > 0
            && exact_stats.prefill_sub_tiles > 0,
        "CUDA {ssd_fmt:?} PREFETCH=0 must exercise SSD writes ({}), reads ({}), and prefill sub-tiles ({})",
        exact_stats.ssd_writes,
        exact_stats.ssd_reads,
        exact_stats.prefill_sub_tiles
    );

    // 3. Layer-grouped prefill (`prefill_ssd_kv_layer_grouped`) + `PREFETCH=1`
    // step-ahead `ReadWave` + MFlashKV adaptive residency bonus.
    let mut lg_dec = new_decoder(dir.path(), &c);
    lg_dec.context_window = MAX_TOKENS as usize;
    lg_dec.ssd_kv =
        Some(SsdKvPool::new_with_format(num_qsa, HOT_SLOTS, MAX_TOKENS, ssd_fmt).unwrap());
    let lg_prefill = lg_dec.prefill_ssd_kv_layer_grouped(&prompt, true).unwrap();
    assert_logits_close_cuda(
        &lg_prefill,
        &ref_prefill,
        1e-2,
        true,
        &format!("CUDA {ssd_fmt:?} layer-grouped prefill"),
    );
    let after_prefill_stats = lg_dec.ssd_kv.as_ref().unwrap().stats().clone();
    assert!(
        after_prefill_stats.ssd_writes > 0,
        "CUDA {ssd_fmt:?} layer-grouped prefill must flush groups to SSD swap"
    );

    lg_dec.set_ssd_kv_prefetch_for_test(Some(true));
    let mut step0_syncs = 0u64;
    for (step_idx, &tok) in decode_tokens.iter().enumerate() {
        let out = lg_dec.step(tok).unwrap();
        // Step 0 runs exact bootstrap; steps 1..N run zero-sync 1-step-ahead `ReadWave`
        // (`ssd_kv_attention_batch_dual_cuda` + adaptive residency bonus), so logits
        // stay close and finite even under 1-step lag.
        let tol = if step_idx == 0 { 2e-2 } else { 0.5 };
        assert_logits_close_cuda(
            &out,
            &ref_decode[step_idx],
            tol,
            step_idx == 0,
            &format!("CUDA {ssd_fmt:?} PREFETCH=1 decode step {step_idx}"),
        );
        if step_idx == 0 {
            step0_syncs = lg_dec.ssd_kv.as_ref().unwrap().stats().gpu_syncs;
        }
    }
    let final_stats = lg_dec.ssd_kv.as_ref().unwrap().stats().clone();
    assert!(
        final_stats.ssd_reads > after_prefill_stats.ssd_reads
            || final_stats.hot_hits > after_prefill_stats.hot_hits,
        "CUDA {ssd_fmt:?} PREFETCH=1 decode must record hot hits or SSD reads"
    );
    // Verify step-ahead wave avoids per-layer mid-pass syncs on steps 1..N.
    assert!(
        final_stats.gpu_syncs >= step0_syncs,
        "CUDA {ssd_fmt:?} PREFETCH=1 gpu_syncs counter monotonic"
    );
}

#[test]
fn cuda_ssd_kv_prefill_decode_and_layer_prefill_parity() {
    use mlx_core::models::qwen4_exp::ssd_kv::SsdKvFormat;

    run_cuda_ssd_kv_parity_for_format(KvFormat::Bf16, SsdKvFormat::Bf16);
    if mlx_core::models::qwen4_exp::cuda_sm_supports_nvfp4_kv(mlx_core::accelerator::caps().cuda_sm)
    {
        run_cuda_ssd_kv_parity_for_format(KvFormat::Nvfp4, SsdKvFormat::Nvfp4);
    }
}

#[test]
fn cuda_ssd_kv_load_plan_and_migration_lifecycle() {
    use mlx_core::models::qwen4_exp::load_plan::ssd_kv_format_for_config;
    use mlx_core::models::qwen4_exp::ssd_kv::{SSD_KV_MAX_CONTEXT_TOKENS, SsdKvFormat};

    if !cuda_ssd_kv_available() {
        return;
    }

    let dir = TempDir::new("qwen4-cuda-ssd-kv-migrate");
    let c_bf16 = write_cuda_qsa_fixture(dir.path(), KvFormat::Bf16);
    assert_eq!(
        ssd_kv_format_for_config(&c_bf16, false),
        Some(SsdKvFormat::Bf16)
    );
    assert!(ssd_kv_eligible_config(&c_bf16, false, true, false));
    // CUDA allows `has_mtp == true` (normal VRAM turns keep MTP; SSD-KV turns bypass MTP).
    assert!(ssd_kv_eligible_config(&c_bf16, true, true, false));
    assert!(!ssd_kv_eligible_config(&c_bf16, false, false, false));

    let num_layers = full_attention_layers(&c_bf16);
    let hot_slots: u32 = 16;
    let max_logical_blocks = 512u32.div_ceil(SSD_KV_PAGE_TOKENS as u32);
    let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE as u32);
    let index_bytes = (num_layers as u64)
        * u64::from(num_idx_pages)
        * (SsdKvFormat::Bf16.index_page_bytes() as u64);
    let hot_bytes =
        (num_layers as u64) * u64::from(hot_slots) * (SsdKvFormat::Bf16.record_bytes() as u64);
    let plan = SsdKvPlan {
        format: SsdKvFormat::Bf16,
        virtual_window_tokens: 512,
        physical_window_tokens: 64,
        num_layers,
        hot_slots_per_layer: hot_slots,
        index_bytes,
        budget_bytes: index_bytes + hot_bytes + SSD_KV_WRITE_STAGING_BUDGET_BYTES,
    };

    // Verify `SsdKvPlan::resolve` returns `None` by default when physical >= virtual (zero overhead).
    let ample_pool = PoolPlan {
        max_blocks: 128,
        runway_blocks: 4,
        initial_blocks: 4,
        bytes_per_block: 1 << 20,
        lane: LanePlan {
            window: ContextBounds {
                window: SSD_KV_MAX_CONTEXT_TOKENS,
                resident: SSD_KV_MAX_CONTEXT_TOKENS,
            },
            lane_bytes: 0,
            extent_pages: 4,
            capacity_pages: 128,
            kv_bytes: 128 << 20,
            transient_bytes: 0,
            minimum_bytes: 0,
        },
        lanes: 1,
    };
    assert_eq!(
        SsdKvPlan::resolve(&c_bf16, &ample_pool, true, true, None, false),
        None,
        "SsdKvPlan::resolve must stay inactive by default when physical >= virtual"
    );

    // Live migration: prefill 64 tokens on `LayerKVPool`, migrate to `SsdKvPool`,
    // decode 4 tokens, compare against continuous `LayerKVPool`, then restore `LayerKVPool`.
    let prompt = varied_tokens(64, 0x1122_3344, c_bf16.vocab_size);
    let decode_tokens = varied_tokens(4, 0x5566_7788, c_bf16.vocab_size);

    let mut ref_dec = new_in_ram_decoder(dir.path(), &c_bf16, 32);
    ref_dec.context_window = 512;
    let _ = ref_dec.prefill_prompt(&prompt).unwrap();
    let ref_steps: Vec<MxArray> = decode_tokens
        .iter()
        .map(|&t| ref_dec.step(t).unwrap())
        .collect();

    let mut inner = build_inner(dir.path(), &c_bf16, 8, 16, 64, Some(plan), 512);
    inner.has_mtp = true;
    inner
        .decoder
        .paged
        .as_mut()
        .unwrap()
        .begin_request(1)
        .unwrap();
    inner.active_seq = Some(1);
    let _ = inner.decoder.prefill_prompt(&prompt).unwrap();
    inner.activate_ssd_kv(1, 0, true).unwrap();
    assert!(inner.decoder.ssd_kv.is_some());
    assert!(inner.decoder.paged.is_none());
    assert_eq!(
        inner.decoder.ssd_kv.as_ref().unwrap().format(),
        SsdKvFormat::Bf16
    );
    inner.decoder.set_ssd_kv_prefetch_for_test(Some(false));

    for (j, &tok) in decode_tokens.iter().enumerate() {
        let out = inner.decoder.step(tok).unwrap();
        assert_logits_close_cuda(
            &out,
            &ref_steps[j],
            2e-2,
            true,
            &format!("CUDA migrated LayerKVPool -> SsdKvPool step {j}"),
        );
    }

    inner.deactivate_ssd_kv_and_restore_paged().unwrap();
    assert!(inner.decoder.ssd_kv.is_none());
    assert!(inner.decoder.paged.is_some());
}

fn decode_e4m3_byte(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 15 && (b & 0x07) == 7 {
        0.0
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
}

/// CPU reference for dual-output top-K over linear FP8 E4M3 `index_pool`:
/// computes exact `scores[b]`, then returns `(sel_res, sel_next)` sorted ascending.
fn cpu_ref_dual_topk_e4m3(
    iq_bf16: &[u16],        // [4, 128] for a single query row
    index_pool_e4m3: &[u8], // [nb, 128]
    res_bits: &[u32],
    complete: usize,
    topk: usize,
    residency_bonus: f32,
) -> (Vec<i32>, Vec<i32>) {
    const ID: usize = 128;
    const INV_SQRT_ID: f32 = 0.088_388_346_f32;
    let iq_f32: Vec<f32> = iq_bf16
        .iter()
        .map(|&bits| half::bf16::from_bits(bits).to_f32())
        .collect();

    let mut scores = vec![0.0f32; complete];
    let mut sum_finite = 0.0f64;
    for b in 0..complete {
        let k_row = &index_pool_e4m3[b * ID..(b + 1) * ID];
        let mut sum_relu = 0.0f32;
        for h in 0..4 {
            let q_row = &iq_f32[h * ID..(h + 1) * ID];
            let mut dot = 0.0f32;
            for d in 0..ID {
                dot += q_row[d] * decode_e4m3_byte(k_row[d]);
            }
            if dot > 0.0 {
                sum_relu += dot;
            }
        }
        let sc = sum_relu * INV_SQRT_ID;
        scores[b] = sc;
        if sc.is_finite() {
            sum_finite += sc as f64;
        }
    }

    let is_res = |b: usize| -> bool {
        let w = b >> 5;
        w < res_bits.len() && ((res_bits[w] >> (b & 31)) & 1) != 0
    };

    let delta = if complete > topk && residency_bonus > 0.0 {
        let mean = (sum_finite as f32) / (complete as f32);
        residency_bonus * mean.max(0.1f32)
    } else {
        0.0f32
    };

    // Unbiased resident-only top-K (tie-break by smaller block id, output ascending).
    let mut res_cands: Vec<(f32, usize)> = (0..complete)
        .filter(|&b| is_res(b))
        .map(|b| (scores[b], b))
        .collect();
    res_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut sel_res: Vec<i32> = res_cands
        .into_iter()
        .take(topk)
        .map(|(_, b)| b as i32)
        .collect();
    sel_res.sort_unstable();
    while sel_res.len() < topk {
        sel_res.push(-1);
    }

    // All-blocks top-K with optional residency bonus on resident blocks.
    let mut all_cands: Vec<(f32, usize)> = (0..complete)
        .map(|b| {
            let sc = if delta > 0.0 && is_res(b) {
                scores[b] + delta
            } else {
                scores[b]
            };
            (sc, b)
        })
        .collect();
    all_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut sel_next: Vec<i32> = all_cands
        .into_iter()
        .take(topk)
        .map(|(_, b)| b as i32)
        .collect();
    sel_next.sort_unstable();
    while sel_next.len() < topk {
        sel_next.push(-1);
    }

    (sel_res, sel_next)
}

#[test]
fn cuda_ssd_kv_dual_split_topk_with_residency_bonus() {
    if !cuda_ssd_kv_available() {
        return;
    }

    // Repro exact live E2E geometry:
    //   nb = 15971 (and 16000) > 4096 -> topk_splits = 15
    //   hot_slots = 4096, topk = 512, NVFP4 KV pool + FP8 E4M3 linear index pool
    //   4+ consecutive steps changing residency_bonus 0.0 -> 0.15 -> 0.30 -> 0.50 -> 1.50
    //   with CUDA Graphs enabled (default).
    const NB_CAP: usize = 16000;
    const NB_LIVE: usize = 15971;
    const HOT_SLOTS: usize = 4096;
    const TOPK: usize = 512;
    const HQ: usize = 16;
    const HKV: usize = 2;
    const ID: usize = 128;

    let num_idx_pages = NB_CAP / 8;
    assert_eq!(num_idx_pages * 8, NB_CAP);

    // Deterministic non-NaN FP8 E4M3 index pool with both active and zero-score blocks
    // (coprime with resident stride 3 so resident blocks contain both rich positive scores
    // AND hundreds of 0.0 ReLU scores).
    let mut idx_bytes = vec![0u8; NB_CAP * ID];
    let mut st = 0x1234_5678_9ABC_DEF0u64;
    for b in 0..NB_CAP {
        let force_neg = (b % 5) == 0;
        for d in 0..ID {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407 ^ ((b as u64) << 8) ^ (d as u64));
            // Keep E4M3 exponent in 3..10 (well-behaved finite values, never NaN 0x7F/0xFF).
            let exp = 3u8 + (((st >> 40) % 7) as u8);
            let mant = ((st >> 32) & 0x07) as u8;
            let sign = if force_neg || ((st >> 48) & 3) == 0 {
                0x80u8
            } else {
                0x00u8
            };
            idx_bytes[b * ID + d] = sign | (exp << 3) | mant;
        }
    }
    let index_pool =
        MxArray::from_uint8(&idx_bytes, &[num_idx_pages as i64, 8, ID as i64]).unwrap();

    // NVFP4 KV pool: [HOT_SLOTS, Hkv, 4, 128] uint8 + scales [HOT_SLOTS, Hkv, 4, 16] uint8.
    let kv_elems = HOT_SLOTS * HKV * 4 * 128;
    let sc_elems = HOT_SLOTS * HKV * 4 * 16;
    let k_pool = MxArray::from_uint8(
        &vec![0x21u8; kv_elems],
        &[HOT_SLOTS as i64, HKV as i64, 4, 128],
    )
    .unwrap();
    let v_pool = MxArray::from_uint8(
        &vec![0x12u8; kv_elems],
        &[HOT_SLOTS as i64, HKV as i64, 4, 128],
    )
    .unwrap();
    let k_scales = MxArray::from_uint8(
        &vec![0x38u8; sc_elems],
        &[HOT_SLOTS as i64, HKV as i64, 4, 16],
    )
    .unwrap();
    let v_scales = MxArray::from_uint8(
        &vec![0x38u8; sc_elems],
        &[HOT_SLOTS as i64, HKV as i64, 4, 16],
    )
    .unwrap();

    // Resident bitset + block table: mark 4096 blocks resident (spread across 0..NB_CAP).
    let res_words = NB_CAP.div_ceil(32);
    let mut res_bits_host = vec![0u32; res_words];
    let mut bt_host = vec![-1i32; NB_CAP + 4];
    let mut slot = 0i32;
    for b in (0..NB_CAP).step_by(3) {
        if slot < HOT_SLOTS as i32 {
            res_bits_host[b >> 5] |= 1u32 << (b & 31);
            bt_host[b] = slot;
            slot += 1;
        }
    }
    // Fill remaining hot slots at the tail near NB_LIVE.
    let mut b_fill = NB_LIVE - 1;
    while slot < HOT_SLOTS as i32 {
        if bt_host[b_fill] < 0 {
            res_bits_host[b_fill >> 5] |= 1u32 << (b_fill & 31);
            bt_host[b_fill] = slot;
            slot += 1;
        }
        b_fill -= 1;
    }
    let res_bits = MxArray::from_uint32(&res_bits_host, &[res_words as i64]).unwrap();
    let bt = MxArray::from_int32(&bt_host, &[bt_host.len() as i64]).unwrap();

    // Build BF16 query `q [1, Hq, 1, 256]` and positive-biased `iq [1, 4, 128]`.
    let q_f32: Vec<f32> = (0..HQ * 256)
        .map(|i| (((i * 37) % 200) as f32 - 100.0) * 0.01)
        .collect();
    let q = MxArray::from_float32(&q_f32, &[1, HQ as i64, 1, 256])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

    let iq_f32: Vec<f32> = (0..4 * ID)
        .map(|i| 0.05 + (((i * 29) % 100) as f32) * 0.005)
        .collect();
    let iq = MxArray::from_float32(&iq_f32, &[1, 4, ID as i64])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    iq.eval();
    let iq_bf16 = iq.to_uint16_native().unwrap();

    let scale = (256.0f32).powf(-0.5);

    // 1. Test `ssd_kv_attention_batch_dual_cuda` across 5 consecutive steps with CUDA Graphs ON,
    //    transitioning residency_bonus: 0.0 -> 0.15 -> 0.30 -> 0.50 -> 1.50 on both NB_LIVE=15971 and NB_CAP=16000!
    let bonuses = [0.0f32, 0.15, 0.30, 0.50, 1.50];
    for &nb in &[NB_LIVE, NB_CAP] {
        let q_end_val = (nb as i32) * 4 + 3;
        let qends = MxArray::from_int32(&[q_end_val], &[1]).unwrap();

        for (step, &bonus) in bonuses.iter().enumerate() {
            let (attn, sel_next) = mlx_core::kernels::qwen4::ssd_kv_attention_batch_dual_cuda(
                &q,
                &iq,
                None,
                &k_pool,
                &v_pool,
                Some(&k_scales),
                Some(&v_scales),
                &index_pool,
                &bt,
                &qends,
                &res_bits,
                nb,
                scale,
                TOPK,
                bonus,
            )
            .unwrap()
            .expect("ssd_kv_attention_batch_dual_cuda returned None");
            attn.eval();
            sel_next.eval();

            let attn_vals = attn.astype(DType::Float32).unwrap().to_float32().unwrap();
            assert!(
                attn_vals.iter().all(|v| v.is_finite()),
                "nb={nb} step={step} bonus={bonus}: non-finite attn output"
            );

            let gpu_sel_next = sel_next.to_int32().unwrap();
            let (ref_sel_res, ref_sel_next) =
                cpu_ref_dual_topk_e4m3(&iq_bf16, &idx_bytes, &res_bits_host, nb, TOPK, bonus);
            assert_eq!(
                gpu_sel_next.len(),
                TOPK,
                "nb={nb} step={step} bonus={bonus}: sel_next len mismatch"
            );
            assert!(
                gpu_sel_next.windows(2).all(|w| w[0] < w[1]),
                "nb={nb} step={step} bonus={bonus}: sel_next not strictly ascending"
            );
            assert_eq!(
                gpu_sel_next.as_ref(),
                ref_sel_next.as_slice(),
                "nb={nb} step={step} bonus={bonus}: attention_batch_dual sel_next mismatch vs CPU ref"
            );

            // Also test `ssd_kv_index_select_dual_cuda` and verify BOTH `sel_res` and `sel_next`!
            let base_pos = nb * 4 + 3;
            let (idx_sel_res, idx_sel_next) =
                mlx_core::kernels::qwen4::ssd_kv_index_select_dual_cuda(
                    &iq,
                    None,
                    &index_pool,
                    &res_bits,
                    base_pos,
                    nb,
                    TOPK,
                    bonus,
                )
                .unwrap()
                .expect("ssd_kv_index_select_dual_cuda returned None");
            idx_sel_res.eval();
            idx_sel_next.eval();

            let gpu_idx_res = idx_sel_res.to_int32().unwrap();
            let gpu_idx_next = idx_sel_next.to_int32().unwrap();
            assert_eq!(
                gpu_idx_res.as_ref(),
                ref_sel_res.as_slice(),
                "nb={nb} step={step} bonus={bonus}: index_select_dual sel_res mismatch vs CPU ref"
            );
            assert_eq!(
                gpu_idx_next.as_ref(),
                ref_sel_next.as_slice(),
                "nb={nb} step={step} bonus={bonus}: index_select_dual sel_next mismatch vs CPU ref"
            );
        }
    }

    // 2. Multi-layer single-CUDA-Graph stress test: enqueue 4 back-to-back lazy
    //    `ssd_kv_attention_batch_dual_cuda` calls sharing the per-stream workspace
    //    (with bonuses 0.0, 0.15, 0.30, 1.50) before evaluating any of them,
    //    verifying inter-layer WAR safety across `scores_dec`, `topk_cand_*`, and `row_delta`.
    let qends_live = MxArray::from_int32(&[(NB_LIVE as i32) * 4 + 3], &[1]).unwrap();
    let multi_bonuses = [0.0f32, 0.15, 0.30, 1.50];
    let mut queued: Vec<(f32, MxArray, MxArray)> = Vec::with_capacity(multi_bonuses.len());
    for &bonus in &multi_bonuses {
        let (attn, sel_next) = mlx_core::kernels::qwen4::ssd_kv_attention_batch_dual_cuda(
            &q,
            &iq,
            None,
            &k_pool,
            &v_pool,
            Some(&k_scales),
            Some(&v_scales),
            &index_pool,
            &bt,
            &qends_live,
            &res_bits,
            NB_LIVE,
            scale,
            TOPK,
            bonus,
        )
        .unwrap()
        .expect("multi-layer ssd_kv_attention_batch_dual_cuda returned None");
        queued.push((bonus, attn, sel_next));
    }
    let mut eval_refs: Vec<&MxArray> = Vec::with_capacity(queued.len() * 2);
    for (_, attn, sel_next) in &queued {
        eval_refs.push(attn);
        eval_refs.push(sel_next);
    }
    MxArray::eval_arrays(&eval_refs).unwrap();

    for (layer_idx, (bonus, attn, sel_next)) in queued.into_iter().enumerate() {
        let attn_vals = attn.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert!(
            attn_vals.iter().all(|v| v.is_finite()),
            "multi-layer graph layer={layer_idx} bonus={bonus}: non-finite attn"
        );
        let gpu_sel_next = sel_next.to_int32().unwrap();
        let (_, ref_sel_next) =
            cpu_ref_dual_topk_e4m3(&iq_bf16, &idx_bytes, &res_bits_host, NB_LIVE, TOPK, bonus);
        assert_eq!(
            gpu_sel_next.as_ref(),
            ref_sel_next.as_slice(),
            "multi-layer graph layer={layer_idx} bonus={bonus}: sel_next mismatch vs CPU ref"
        );
    }
}

#[test]
fn cuda_ssd_kv_ownerless_native_mtp_routing_and_force_serial() {
    use mlx_core::engine::model_command::ModelCommand;
    use mlx_core::model_thread::LoopControl;
    use mlx_core::models::qwen4_exp::ssd_kv::SsdKvFormat;

    if !cuda_ssd_kv_available() {
        return;
    }

    const FORCE_SERIAL_CHILD: &str = "MLX_QWEN4_CUDA_SSD_KV_OWNERLESS_MTP_SERIAL_CHILD";
    const TEST_NAME: &str =
        "ssd_kv_tests::cuda_ssd_kv_ownerless_native_mtp_routing_and_force_serial";

    let build_cuda_mtp_ssd_scheduler = |dir: &Path| {
        let c = write_cuda_qsa_fixture_opts(dir, KvFormat::Bf16, true);
        let num_layers = full_attention_layers(&c);
        let hot_slots: u32 = 16;
        let physical_window: u32 = 64;
        let virtual_window: u32 = 512;
        let max_logical_blocks = virtual_window.div_ceil(SSD_KV_PAGE_TOKENS as u32);
        let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE as u32);
        let index_bytes = (num_layers as u64)
            * u64::from(num_idx_pages)
            * (SsdKvFormat::Bf16.index_page_bytes() as u64);
        let hot_bytes =
            (num_layers as u64) * u64::from(hot_slots) * (SsdKvFormat::Bf16.record_bytes() as u64);
        let plan = SsdKvPlan {
            format: SsdKvFormat::Bf16,
            virtual_window_tokens: virtual_window,
            physical_window_tokens: physical_window,
            num_layers,
            hot_slots_per_layer: hot_slots,
            index_bytes,
            budget_bytes: index_bytes + hot_bytes + SSD_KV_WRITE_STAGING_BUDGET_BYTES,
        };
        let mut inner = build_inner(
            dir,
            &c,
            8,
            16,
            physical_window,
            Some(plan),
            virtual_window as usize,
        );
        inner.has_mtp = true;
        inner.decoder.weights.finish_fixture_load().unwrap();
        let state = HybridSchedulerState::new(inner).unwrap();
        (c, state)
    };

    let make_prompt = |n_tokens: usize, seed: u64, vocab_size: usize| -> String {
        varied_tokens(n_tokens, seed, vocab_size)
            .into_iter()
            .map(|id| format!("t{id}"))
            .collect::<Vec<_>>()
            .join(" ")
    };

    let drive_ownerless_mtp_start = |state: &mut HybridSchedulerState<Inner>,
                                     content: String,
                                     max_new_tokens: i32|
     -> napi::Result<mlx_core::engine::types::ChatResult> {
        let msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": content,
        }))
        .unwrap();
        let config = ChatConfig {
            max_new_tokens: Some(max_new_tokens),
            temperature: Some(0.0),
            enable_mtp: Some(true),
            mtp_depth: Some(2),
            mtp_adaptive_depth: Some(false),
            report_performance: Some(true),
            cache_owner_id: None,
            ..Default::default()
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        let (reply, mut rx) = tokio::sync::oneshot::channel();
        let cmd = ModelCommand::<std::convert::Infallible>::from_chat(ChatCmd::SessionStart {
            messages: vec![msg],
            config,
            reply,
            cancelled,
        });
        let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
        sender.send(cmd).unwrap();
        for _ in 0..2048 {
            if let Ok(result) = rx.try_recv() {
                return result;
            }
            assert!(matches!(state.drive(&mut receiver), LoopControl::Continue));
        }
        panic!("ownerless MTP turn did not finish");
    };

    if std::env::var_os(FORCE_SERIAL_CHILD).is_some() {
        assert!(
            HybridSchedulerState::<Inner>::force_serial(),
            "child must run with MLX_SERVE_FORCE_SERIAL=1"
        );
        let dir = TempDir::new("qwen4-cuda-ssd-kv-ownerless-mtp-serial");
        let (c, mut state) = build_cuda_mtp_ssd_scheduler(dir.path());

        // Short ownerless NativeMtp turn (does NOT need SSD-KV) under
        // MLX_SERVE_FORCE_SERIAL=1 must still return the exact existing error.
        let short_prompt = make_prompt(16, 0x5EED_0001, c.vocab_size);
        let err = drive_ownerless_mtp_start(&mut state, short_prompt, 4)
            .expect_err("short ownerless NativeMtp turn must fail under MLX_SERVE_FORCE_SERIAL=1");
        assert!(
            err.reason
                .starts_with("qwen4_exp runs enableMtp only on its shared scheduler"),
            "unexpected error: {}",
            err.reason
        );
        assert!(
            err.reason.contains("MLX_SERVE_FORCE_SERIAL"),
            "error must name MLX_SERVE_FORCE_SERIAL: {}",
            err.reason
        );
        assert!(
            state.inner.decoder.paged.is_some() && state.inner.decoder.ssd_kv.is_none(),
            "rejected short turn must leave LayerKVPool active"
        );

        // Long ownerless NativeMtp turn exceeding physical_context_limit (64)
        // routes to exclusive SSD-KV AR and succeeds even under FORCE_SERIAL=1.
        let long_prompt = make_prompt(96, 0x5EED_0002, c.vocab_size);
        let long_res = drive_ownerless_mtp_start(&mut state, long_prompt, 4).expect(
            "long ownerless NativeMtp turn exceeding physical limit must succeed on SSD-KV",
        );
        assert!(!long_res.text.is_empty());
        assert_eq!(
            long_res.performance.as_ref().and_then(|p| p.mtp_cycles),
            None,
            "SSD-KV turn must decode AR without native MTP cycles"
        );
        assert!(
            state.inner.decoder.ssd_kv.is_some() && state.inner.decoder.paged.is_none(),
            "long turn must have migrated to SsdKvPool"
        );

        // Immediately after the long turn leaves `SsdKvPool` warm, a fresh short
        // ownerless NativeMtp turn under MLX_SERVE_FORCE_SERIAL=1 must still be
        // rejected with the exact MLX_SERVE_FORCE_SERIAL error.
        let fresh_short_prompt = make_prompt(16, 0x5EED_0003, c.vocab_size);
        let post_ssd_err = drive_ownerless_mtp_start(&mut state, fresh_short_prompt, 4)
            .expect_err(
                "fresh short ownerless NativeMtp turn after warm SsdKvPool must still fail under MLX_SERVE_FORCE_SERIAL=1",
            );
        assert!(
            post_ssd_err
                .reason
                .starts_with("qwen4_exp runs enableMtp only on its shared scheduler"),
            "unexpected post-SSD error: {}",
            post_ssd_err.reason
        );
        assert!(
            post_ssd_err.reason.contains("MLX_SERVE_FORCE_SERIAL"),
            "post-SSD error must name MLX_SERVE_FORCE_SERIAL: {}",
            post_ssd_err.reason
        );
        return;
    }

    // Parent process (normal scheduler mode, MLX_SERVE_FORCE_SERIAL unset):
    let dir = TempDir::new("qwen4-cuda-ssd-kv-ownerless-mtp");
    let (c, mut state) = build_cuda_mtp_ssd_scheduler(dir.path());

    // 1. Short ownerless NativeMtp turn (16 <= physical_window = 64):
    //    must succeed on the scheduled lane with active native MTP cycles!
    let short_prompt = make_prompt(16, 0x1001_2002, c.vocab_size);
    let short_res = drive_ownerless_mtp_start(&mut state, short_prompt.clone(), 6)
        .expect("short ownerless NativeMtp turn must succeed on scheduled lane");
    let short_mtp_cycles = short_res.performance.as_ref().and_then(|p| p.mtp_cycles);
    assert!(
        short_mtp_cycles.is_some_and(|n| n > 0),
        "short ownerless turn must run native MTP on scheduled lane, got mtp_cycles={short_mtp_cycles:?}"
    );
    assert!(
        state.inner.decoder.paged.is_some() && state.inner.decoder.ssd_kv.is_none(),
        "short turn must stay on in-RAM LayerKVPool"
    );

    // 2. Long ownerless NativeMtp turn (96 > physical_window = 64):
    //    must route via FallbackExclusive -> run_paged_turn -> SsdKvPool AR and succeed!
    let long_prompt = make_prompt(96, 0x3003_4004, c.vocab_size);
    let long_res = drive_ownerless_mtp_start(&mut state, long_prompt, 4)
        .expect("long ownerless NativeMtp turn exceeding physical limit must succeed on SSD-KV");
    assert!(!long_res.text.is_empty());
    assert_eq!(
        long_res.performance.as_ref().and_then(|p| p.mtp_cycles),
        None,
        "long SSD-KV turn must decode AR cleanly"
    );
    assert!(
        state.inner.decoder.ssd_kv.is_some() && state.inner.decoder.paged.is_none(),
        "long turn must activate SsdKvPool and drop LayerKVPool"
    );

    // 3. Follow-up short ownerless turn while SsdKvPool is active restores LayerKVPool,
    //    and the next short ownerless NativeMtp turn runs back on the scheduled lane!
    let restore_res = drive_ownerless_mtp_start(&mut state, short_prompt.clone(), 4)
        .expect("follow-up short ownerless turn after SSD-KV must restore LayerKVPool and succeed");
    assert!(!restore_res.text.is_empty());
    assert!(
        state.inner.decoder.paged.is_some() && state.inner.decoder.ssd_kv.is_none(),
        "short follow-up turn must deactivate SsdKvPool and restore LayerKVPool"
    );
    let back_on_sched = drive_ownerless_mtp_start(&mut state, short_prompt, 6)
        .expect("subsequent short ownerless NativeMtp turn must resume scheduled lane");
    let resumed_cycles = back_on_sched
        .performance
        .as_ref()
        .and_then(|p| p.mtp_cycles);
    assert!(
        resumed_cycles.is_some_and(|n| n > 0),
        "subsequent short turn must run native MTP on scheduled lane again, got {resumed_cycles:?}"
    );

    // 4. Verify MLX_SERVE_FORCE_SERIAL=1 in an isolated child process so we do not
    //    mutate process-wide env vars while sibling tests run in parallel.
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", TEST_NAME, "--nocapture"])
        .env(FORCE_SERIAL_CHILD, "1")
        .env("MLX_SERVE_FORCE_SERIAL", "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("test result: ok. 1 passed"),
        "MLX_SERVE_FORCE_SERIAL=1 child failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
fn cuda_ssd_kv_zero_all_failure_poisons_pool_and_triggers_recreate() {
    if !cuda_ssd_kv_available() || !SsdKvPlanes::is_supported_for(SsdKvFormat::Bf16) {
        return;
    }

    // 1. Direct SsdKvPool::reset_cancellable must propagate CUDA zero_all error
    //    and poison the pool rather than falsely reporting Reset.
    let mut pool = SsdKvPool::new_with_format(2, 4, 64, SsdKvFormat::Bf16).unwrap();
    pool.record_tokens(&[11, 22, 33, 44]).unwrap();
    SsdKvPlanes::inject_zero_all_failure_once_for_test();
    let err = pool
        .reset_cancellable(|| Ok(()))
        .err()
        .expect("failed CUDA zero_all must return Err from reset_cancellable");
    assert!(
        err.reason.contains("device clear failed"),
        "unexpected error: {}",
        err.reason
    );
    assert_eq!(
        pool.request_tokens(),
        &[11, 22, 33, 44],
        "failed reset must not clear tokens"
    );
    assert!(
        pool.check_writer_health().is_err(),
        "failed CUDA zero_all must mark pool unusable"
    );
    assert!(
        !pool.has_normal_kv_planes(),
        "failed CUDA zero_all must clear has_normal_kv_planes"
    );
    assert!(
        pool.kv_pool_arrays_opt(0).is_err(),
        "direct kv_pool_arrays_opt must fail on corrupted pool"
    );
    assert!(
        pool.prepare_write_single(0, 4).is_err(),
        "direct prepare_write_single must fail on corrupted pool"
    );
    drop(pool);

    // 2. Owner-switch via Inner::activate_ssd_kv must tear down the failed pool
    //    and allocate a fresh healthy SsdKvPool instead of reassigning the dirty one.
    let dir = TempDir::new("qwen4-cuda-ssd-kv-zero-all-fail");
    let c = write_cuda_qsa_fixture_opts(dir.path(), KvFormat::Bf16, false);
    let num_layers = full_attention_layers(&c);
    let hot_slots: u32 = 8;
    let max_logical_blocks = 256u32.div_ceil(SSD_KV_PAGE_TOKENS as u32);
    let num_idx_pages = max_logical_blocks.div_ceil(SSD_KV_INDEX_ROWS_PER_PAGE as u32);
    let index_bytes = (num_layers as u64)
        * u64::from(num_idx_pages)
        * (SsdKvFormat::Bf16.index_page_bytes() as u64);
    let hot_bytes =
        (num_layers as u64) * u64::from(hot_slots) * (SsdKvFormat::Bf16.record_bytes() as u64);
    let ssd_plan = SsdKvPlan {
        format: SsdKvFormat::Bf16,
        virtual_window_tokens: 256,
        physical_window_tokens: 64,
        num_layers,
        hot_slots_per_layer: hot_slots,
        index_bytes,
        budget_bytes: index_bytes + hot_bytes + SSD_KV_WRITE_STAGING_BUDGET_BYTES,
    };
    let mut inner = build_inner(dir.path(), &c, 4, 8, 64, Some(ssd_plan), 256);
    inner.in_chat_barrier = true;
    inner.activate_ssd_kv(1, 101, false).unwrap();
    let old_planes_ptr = Arc::as_ptr(inner.decoder.ssd_kv.as_ref().unwrap().planes_for_test());

    SsdKvPlanes::inject_zero_all_failure_once_for_test();
    inner
        .activate_ssd_kv(2, 202, false)
        .expect("activate_ssd_kv must tear down poisoned pool and recreate fresh for new owner");
    let new_pool = inner
        .decoder
        .ssd_kv
        .as_ref()
        .expect("recreated SsdKvPool must be active");
    let new_planes_ptr = Arc::as_ptr(new_pool.planes_for_test());
    assert_ne!(
        old_planes_ptr, new_planes_ptr,
        "owner switch after CUDA zero_all failure must allocate fresh planes, never reuse dirty ones"
    );
    assert!(new_pool.check_writer_health().is_ok());
}

/// Regression test for Fix A: cold exclusive SSD-KV DFlash2 turns must keep
/// layer-grouped prefill hidden taps in `decoder` until `draft_stepper()`
/// creates the lane and drains them, populating fused draft K/V rows rather
/// than silently dropping prefill taps and leaving `kv_end == 0`.
#[test]
fn ssd_kv_cold_exclusive_dflash2_preserves_prefill_hidden_taps() {
    use mlx_core::engine::plan::SpeculativeKind;

    if !metal_ssd_kv_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let _host = memory::scoped_fixture_host();
    let (dir, c) = metal_qsa_int8_fixture();
    let draft = synthetic_ssd_kv_draft(c);
    let expected_ring_rows = (draft.config.sliding_window - 1) as i64;
    let physical_window = 185u32;
    let virtual_window = 1024u32;
    // hot_slots = 48 -> 192 hot tokens < 256 prompt tokens -> layer-grouped prefill
    // (2 QSA layers * 48 = 96 total slots >= 64 prompt blocks -> 2 layer groups).
    let ssd_plan = make_ssd_plan(c, virtual_window, physical_window, 48);
    let prompt = varied_tokens(256, 0xA0A1_B0B1_C0C1_D0D1, c.vocab_size);
    let salt = 4101u64;

    // Part 1: Direct cold exclusive path (`prime_prefix_state` -> `paged_prefill`
    // -> `draft_stepper` -> `propose_block`) with NO pre-existing draft lane.
    let mut cand = build_inner(
        dir,
        c,
        6,
        6,
        physical_window,
        Some(ssd_plan),
        virtual_window as usize,
    );
    cand.in_chat_barrier = true;
    cand.decoder.weights.plan.direct = true;
    cand.decoder.prefill_chunk_size = 128;
    cand.decoder.set_ssd_kv_prefetch_for_test(Some(false));
    cand.set_draft(Some(Arc::clone(&draft))).unwrap();
    cand.activate_paged_seq(1).unwrap();
    cand.decoder.draft_taps_on(&draft).unwrap();
    assert!(
        cand.draft_lane_context(1).is_none(),
        "cold exclusive turn must not pre-create draft lane before draft_stepper()"
    );

    let mut reference = build_inner(
        dir,
        c,
        16,
        16,
        virtual_window,
        None,
        virtual_window as usize,
    );
    reference.in_chat_barrier = true;
    reference.decoder.weights.plan.direct = true;
    reference.decoder.prefill_chunk_size = 128;
    reference.set_draft(Some(Arc::clone(&draft))).unwrap();
    reference.activate_paged_seq(1).unwrap();
    reference.decoder.draft_taps_on(&draft).unwrap();

    let prefix_c = cand
        .prime_prefix_state(&prompt, true, 32, &[], salt)
        .unwrap();
    let prefix_r = reference
        .prime_prefix_state(&prompt, true, 32, &[], salt)
        .unwrap();
    assert_eq!(prefix_c.effective_cached_prefix_len(), 0);
    assert_eq!(prefix_r.effective_cached_prefix_len(), 0);
    assert!(
        cand.decoder.paged.is_none() && cand.decoder.ssd_kv.is_some(),
        "cold 256-token prompt (> physical_window=185) must activate SsdKvPool"
    );

    let cand_prefill = cand
        .paged_prefill(&prompt, &prefix_c, gpu_stream())
        .unwrap();
    let ref_prefill = reference
        .paged_prefill(&prompt, &prefix_r, gpu_stream())
        .unwrap();
    assert_logits_bit_exact(
        &cand_prefill,
        &ref_prefill,
        "Fix A Part 1 cold exclusive SSD-KV prefill logits",
    );
    {
        let stats = cand.decoder.ssd_kv.as_ref().unwrap().stats();
        assert!(
            stats.prefill_warm_read_blocks > 0,
            "cold exclusive SSD-KV prompt must run layer-grouped prefill (got {stats:?})"
        );
        assert_eq!(
            stats.prefill_sub_tiles, 0,
            "layer-grouped prefill must perform 0 sub-tiles (got {stats:?})"
        );
    }
    assert!(
        cand.draft_lane_context(1).is_none(),
        "lane 1 must still be absent right after cold paged_prefill"
    );
    assert!(
        cand.draft_bytes_held() > 0,
        "prefill hidden taps must stay buffered in decoder until draft_stepper() consumes them"
    );

    let anchor = greedy_token(&cand_prefill);
    let greedy_params = mlx_core::engine::params::extract_chat_params(&ChatConfig {
        temperature: Some(0.0),
        ..Default::default()
    });
    let mut rng_c = rand::rng();
    let mut rng_r = rand::rng();
    let (cand_ids, ref_ids) = {
        let mut cand_stepper = cand
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("cand draft_stepper");
        let mut ref_stepper = reference
            .draft_stepper(decoder::DRAFT_VERIFY_ROWS)
            .unwrap()
            .expect("ref draft_stepper");
        let c_prop = cand_stepper
            .propose_block(anchor, &greedy_params, &mut rng_c, false)
            .unwrap();
        let r_prop = ref_stepper
            .propose_block(anchor, &greedy_params, &mut rng_r, false)
            .unwrap();
        (c_prop.ids, r_prop.ids)
    };
    assert!(
        !cand_ids.is_empty(),
        "first cycle after cold SSD-KV prefill must produce draft proposals"
    );
    assert_eq!(
        cand_ids, ref_ids,
        "first cycle draft proposals after cold exclusive SSD-KV prefill must match reference"
    );

    let cand_ctx = cand
        .draft_lane_context(1)
        .expect("draft_stepper() must create lane 1 context");
    let ref_ctx = reference
        .draft_lane_context(1)
        .expect("reference draft_stepper() must create lane 1 context");
    assert_eq!(cand_ctx.logical_len(), prompt.len() as i32);
    assert_eq!(
        cand_ctx.kv_end,
        prompt.len() as i32,
        "cold exclusive SSD-KV prefill must populate draft context K/V rows (kv_end must not stay 0)"
    );
    assert_eq!(cand_ctx.token_history(), prompt.as_slice());

    let cand_views = cand_ctx.window_views();
    let ref_views = ref_ctx.window_views();
    assert_eq!(cand_views.len(), ref_views.len());
    assert!(!cand_views.is_empty());
    for (layer_idx, (cv, rv)) in cand_views.iter().zip(ref_views.iter()).enumerate() {
        let (ck, cv_arr) = cv.as_ref().unwrap_or_else(|| {
            panic!("Fix A Part 1 layer {layer_idx}: draft context K/V view must be populated")
        });
        let (rk, rv_arr) = rv.as_ref().unwrap_or_else(|| {
            panic!("Fix A Part 1 layer {layer_idx}: reference draft context K/V view missing")
        });
        assert_eq!(
            ck.shape_at(2).unwrap(),
            expected_ring_rows,
            "Fix A Part 1 layer {layer_idx}: expected {expected_ring_rows} fused prefill K rows"
        );
        assert_eq!(
            cv_arr.shape_at(2).unwrap(),
            expected_ring_rows,
            "Fix A Part 1 layer {layer_idx}: expected {expected_ring_rows} fused prefill V rows"
        );
        assert!(
            ck.astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .any(|&v| v != 0.0),
            "Fix A Part 1 layer {layer_idx}: fused draft K rows must be non-zero"
        );
        assert!(
            cv_arr
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap()
                .iter()
                .any(|&v| v != 0.0),
            "Fix A Part 1 layer {layer_idx}: fused draft V rows must be non-zero"
        );
        assert_logits_bit_exact(
            ck,
            rk,
            &format!("Fix A Part 1 draft context K layer {layer_idx}"),
        );
        assert_logits_bit_exact(
            cv_arr,
            rv_arr,
            &format!("Fix A Part 1 draft context V layer {layer_idx}"),
        );
    }

    // Part 2: Full end-to-end `ChatBackend::run_paged_turn` on a cold exclusive
    // SSD-KV speculative turn (`arm_exclusive_draft_turn` -> layer-grouped prefill
    // -> `run_paged_speculative_decode` -> `draft_stepper`).
    let mut cand_e2e = build_inner(
        dir,
        c,
        6,
        6,
        physical_window,
        Some(ssd_plan),
        virtual_window as usize,
    );
    cand_e2e.in_chat_barrier = true;
    cand_e2e.decoder.weights.plan.direct = true;
    cand_e2e.decoder.prefill_chunk_size = 128;
    cand_e2e.decoder.set_ssd_kv_prefetch_for_test(Some(false));
    cand_e2e.set_draft(Some(Arc::clone(&draft))).unwrap();
    cand_e2e.activate_paged_seq(1).unwrap();

    let mut ref_e2e = build_inner(
        dir,
        c,
        16,
        16,
        virtual_window,
        None,
        virtual_window as usize,
    );
    ref_e2e.in_chat_barrier = true;
    ref_e2e.decoder.weights.plan.direct = true;
    ref_e2e.decoder.prefill_chunk_size = 128;
    ref_e2e.set_draft(Some(Arc::clone(&draft))).unwrap();
    ref_e2e.activate_paged_seq(1).unwrap();

    let run_cold_spec_turn = |inner: &mut Inner| {
        let tok = Arc::clone(&inner.tokenizer);
        let chat_cfg = ChatConfig {
            cache_owner_id: Some("cold-ssd-owner".to_string()),
            max_new_tokens: Some(3),
            temperature: Some(0.0),
            reuse_cache: Some(true),
            enable_mtp: Some(true),
            report_performance: Some(true),
            ..Default::default()
        };
        let mut params = inner.resolve_params(&chat_cfg);
        params.cache_salt = salt + 1;
        params.reuse_cache = true;
        params.max_new_tokens = 3;
        let thinking = inner.thinking_setup(&chat_cfg);
        let plan = TurnPlan {
            is_delta: false,
            input_media: MediaCapabilities::NONE,
            context_media: MediaCapabilities::NONE,
            use_paged_attention: true,
            decoder: DecoderPlan::Speculative(SpeculativeKind::DraftModel),
        };
        let mut whole_args = WholeTurnArgs {
            tokens: &prompt,
            tokenizer: &tok,
            eos_id: 0,
            config: &chat_cfg,
            params: &params,
            thinking,
            plan,
            sink: None,
            cancelled: None,
            media: MediaInputs {
                images: &[],
                audio: &[],
            },
        };
        ChatBackend::run_paged_turn(inner, &mut whole_args)
    };

    let cand_out = run_cold_spec_turn(&mut cand_e2e)
        .expect("cold exclusive SSD-KV speculative turn must succeed");
    let ref_out =
        run_cold_spec_turn(&mut ref_e2e).expect("in-RAM reference speculative turn must succeed");
    let (TurnOutput::Complete(cand_res), TurnOutput::Complete(ref_res)) = (cand_out, ref_out)
    else {
        panic!("expected non-streaming TurnOutput::Complete");
    };

    assert!(
        cand_e2e
            .decoder
            .ssd_kv
            .as_ref()
            .expect("cand_e2e must activate SsdKvPool")
            .stats()
            .prefill_warm_read_blocks
            > 0,
        "Part 2 cold exclusive turn must execute layer-grouped SSD-KV prefill"
    );
    assert!(
        cand_res
            .performance
            .as_ref()
            .and_then(|p| p.mtp_cycles)
            .unwrap_or(0)
            > 0,
        "Part 2 cold exclusive turn must run DFlash2 speculative cycles"
    );
    assert!(cand_res.num_tokens > 0);
    assert_eq!(cand_res.num_tokens, ref_res.num_tokens);
    assert_eq!(cand_res.raw_text, ref_res.raw_text);
    assert_eq!(cand_e2e.decoder.history, ref_e2e.decoder.history);

    // With <= 3 decode tokens and a 7-row draft ring, the ring MUST still hold
    // all 7 rows (including >= 4 retained prefill rows matching reference bit-exact).
    let decoded_in_history = cand_e2e.decoder.history.len() - prompt.len();
    assert!(decoded_in_history <= 3);
    let prefill_rows_retained = expected_ring_rows - decoded_in_history as i64;
    assert!(prefill_rows_retained > 0);

    let cand_e2e_ctx = cand_e2e
        .draft_lane_context(1)
        .expect("Part 2 cand_e2e must have lane 1 draft context");
    let ref_e2e_ctx = ref_e2e
        .draft_lane_context(1)
        .expect("Part 2 ref_e2e must have lane 1 draft context");
    assert_eq!(
        cand_e2e_ctx.logical_len(),
        cand_e2e.decoder.history.len() as i32
    );
    assert_eq!(cand_e2e_ctx.kv_end, cand_e2e.decoder.history.len() as i32);
    for (layer_idx, (cv, rv)) in cand_e2e_ctx
        .window_views()
        .iter()
        .zip(ref_e2e_ctx.window_views().iter())
        .enumerate()
    {
        let (ck, cv_arr) = cv.as_ref().expect("Part 2 cand draft context view missing");
        let (rk, rv_arr) = rv.as_ref().expect("Part 2 ref draft context view missing");
        assert_eq!(
            ck.shape_at(2).unwrap(),
            expected_ring_rows,
            "Part 2 layer {layer_idx}: ring must retain all {expected_ring_rows} rows (prefill + decode), not only decode rows"
        );
        assert_logits_bit_exact(
            &ck.slice_axis(2, 0, prefill_rows_retained).unwrap(),
            &rk.slice_axis(2, 0, prefill_rows_retained).unwrap(),
            &format!("Fix A Part 2 retained prefill K layer {layer_idx}"),
        );
        assert_logits_bit_exact(
            &cv_arr.slice_axis(2, 0, prefill_rows_retained).unwrap(),
            &rv_arr.slice_axis(2, 0, prefill_rows_retained).unwrap(),
            &format!("Fix A Part 2 retained prefill V layer {layer_idx}"),
        );
    }
}

/// Regression test for Fix B: `confirm_submitted_gpu_completed_checked()` clears
/// `gpu_busy` only after a checked active-stream sync succeeds, every submitted
/// writer/reader is `is_available()`, and no abort-forced sync
/// (`discard_pending_gpu_writes`) is pending, avoiding redundant multi-stream
/// GPU syncs on `rollback_to_len` / `begin_async_prefetch_wave`; and
/// `DraftStepper::commit` skips `rollback_to_len` entirely on full accept
/// (`keep == total_written`).
#[test]
fn ssd_kv_submitted_gpu_completion_skips_redundant_syncs_and_full_accept_rollback() {
    use mlx_core::engine::backend::DsparkStepper;
    use mlx_core::models::qwen3_5::dflash2::DFlash2ContextCache;

    if !metal_ssd_kv_available() {
        return;
    }

    // Part 1: Pool-level submitted GPU completion, zero-sync rollback & prefetch
    // wave, and `discard_pending_gpu_writes()` abort-forced sync safety.
    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64;

    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    pool.set_evict_policy_lru_for_test(true);

    // Fill 10 blocks (40 tokens) so blocks 0 and 1 spill to swap on both layers.
    let init_tokens = vec![1u32; 10 * SSD_KV_PAGE_TOKENS];
    pool.record_tokens(&init_tokens).unwrap();
    for b in 0..10u32 {
        let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
        for layer in 0..NUM_LAYERS {
            let tok_slot = pool.prepare_write_single(layer, pos).unwrap();
            let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
            let rec = make_tagged_record(layer, b, 71);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .write_kv_slot(layer, slot, &rec)
                    .unwrap();
            }
        }
    }
    pool.drain_writer_for_test().unwrap();

    // Commit genuinely lazy (`!is_available()`) KV write handles on layer 0.
    let seed = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
    let lazy_k = seed.add(&seed).unwrap();
    let lazy_v = lazy_k.add(&seed).unwrap();
    let lazy_ks = lazy_v.add(&seed).unwrap();
    let lazy_vs = lazy_ks.add(&seed).unwrap();
    assert!(
        !lazy_k.is_available()
            && !lazy_v.is_available()
            && !lazy_ks.is_available()
            && !lazy_vs.is_available(),
        "lazy write handles must not report available before evaluation"
    );

    pool.commit_kv_write(
        0,
        lazy_k.clone(),
        lazy_v.clone(),
        lazy_ks.clone(),
        lazy_vs.clone(),
    );
    pool.mark_pending_gpu_writes_submitted();
    assert!(
        pool.layer_gpu_busy_for_test(0),
        "layer 0 must be gpu_busy while lazy submitted writers are still unevaluated"
    );

    // While lazy writers remain unevaluated, `confirm_submitted_gpu_completed_checked`
    // runs the counted active-stream sync (+1 `gpu_syncs`), returns `Ok(false)`,
    // and MUST NOT clear `gpu_busy`.
    let syncs_before_lazy = pool.stats().gpu_syncs;
    assert!(
        !pool
            .confirm_submitted_gpu_completed_checked("test")
            .unwrap(),
        "confirm_submitted_gpu_completed_checked must return Ok(false) before lazy writers finish"
    );
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before_lazy + 1,
        "confirm_submitted_gpu_completed_checked must count the active-stream sync when eligible busy layers exist"
    );
    assert!(
        pool.layer_gpu_busy_for_test(0),
        "confirm_submitted_gpu_completed_checked must keep gpu_busy == true before lazy writers finish"
    );

    // Once the lazy arrays evaluate and the stream synchronizes,
    // `confirm_submitted_gpu_completed_checked` must count its active-stream
    // sync, return `Ok(true)`, and clear `gpu_busy`.
    MxArray::eval_arrays(&[&lazy_k, &lazy_v, &lazy_ks, &lazy_vs]).unwrap();
    mlx_core::array::synchronize();
    assert!(
        lazy_k.is_available()
            && lazy_v.is_available()
            && lazy_ks.is_available()
            && lazy_vs.is_available()
    );
    let syncs_before_confirm = pool.stats().gpu_syncs;
    assert!(
        pool.confirm_submitted_gpu_completed_checked("test")
            .unwrap(),
        "confirm_submitted_gpu_completed_checked must return Ok(true) once all submitted writers are available"
    );
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before_confirm + 1,
        "confirm_submitted_gpu_completed_checked must count the active-stream sync that cleared gpu_busy"
    );
    assert!(
        !pool.layer_gpu_busy_for_test(0),
        "confirm_submitted_gpu_completed_checked must clear gpu_busy once all submitted writers are available"
    );

    // Re-calling `confirm_submitted_gpu_completed_checked` while already
    // quiescent must return `Ok(true)` with 0 additional `gpu_syncs`.
    let syncs_when_quiescent = pool.stats().gpu_syncs;
    assert!(
        pool.confirm_submitted_gpu_completed_checked("test")
            .unwrap(),
        "confirm_submitted_gpu_completed_checked must return Ok(true) when already quiescent"
    );
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_when_quiescent,
        "confirm_submitted_gpu_completed_checked must add 0 gpu_syncs when no layer is busy"
    );

    // Faulting cold blocks 0 and 1 via `begin_async_prefetch_wave` (eviction +
    // CPU plane write) must trigger 0 additional GPU syncs when `gpu_busy == false`.
    let syncs_before_wave = pool.stats().gpu_syncs;
    let reqs: [(usize, &[u32]); 1] = [(0, &[0, 1])];
    let mut wave = pool
        .begin_async_prefetch_wave(40, &reqs, 10, None, 0)
        .unwrap();
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before_wave,
        "begin_async_prefetch_wave must skip redundant GPU sync when layer 0 is already quiescent"
    );
    assert_eq!(
        pool.finish_async_prefetch_wave_layer(&mut wave, 0).unwrap(),
        Some(2)
    );
    pool.finish_async_prefetch_wave(wave).unwrap();

    // Commit another lazy write, complete it via `confirm_submitted_gpu_completed_checked`,
    // and verify `rollback_to_len` adds 0 additional GPU syncs.
    let lazy_rb = seed.add(&seed).unwrap();
    assert!(!lazy_rb.is_available());
    pool.commit_kv_write(
        0,
        lazy_rb.clone(),
        lazy_rb.clone(),
        lazy_rb.clone(),
        lazy_rb.clone(),
    );
    pool.mark_pending_gpu_writes_submitted();
    assert!(pool.layer_gpu_busy_for_test(0));
    lazy_rb.eval();
    mlx_core::array::synchronize();
    let syncs_before_rb_confirm = pool.stats().gpu_syncs;
    assert!(
        pool.confirm_submitted_gpu_completed_checked("test")
            .unwrap(),
        "confirm_submitted_gpu_completed_checked must return Ok(true) after lazy_rb evaluates"
    );
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before_rb_confirm + 1,
        "confirm_submitted_gpu_completed_checked must count its active-stream sync before rollback"
    );
    assert!(!pool.layer_gpu_busy_for_test(0) && !pool.layer_gpu_busy_for_test(1));

    let syncs_before_rb = pool.stats().gpu_syncs;
    pool.rollback_to_len(32).unwrap();
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before_rb,
        "rollback_to_len must add 0 additional GPU syncs when all layers cleared gpu_busy"
    );
    assert_eq!(pool.request_tokens().len(), 32);

    // Abort safety: `discard_pending_gpu_writes()` must arm `sync_forced`, preventing
    // `confirm_submitted_gpu_completed_checked()` from clearing `gpu_busy` even after external
    // evaluation until an explicit GPU sync completes.
    let abort_w = seed.add(&seed).unwrap();
    assert!(!abort_w.is_available());
    pool.commit_kv_write(
        0,
        abort_w.clone(),
        abort_w.clone(),
        abort_w.clone(),
        abort_w.clone(),
    );
    pool.discard_pending_gpu_writes();
    assert!(
        pool.layer_gpu_busy_for_test(0),
        "discard_pending_gpu_writes must preserve gpu_busy == true"
    );
    abort_w.eval();
    mlx_core::array::synchronize();
    let syncs_before_abort_confirm = pool.stats().gpu_syncs;
    assert!(
        !pool
            .confirm_submitted_gpu_completed_checked("test")
            .unwrap(),
        "sync_forced from discard_pending_gpu_writes must make confirm_submitted_gpu_completed_checked return Ok(false)"
    );
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before_abort_confirm,
        "ineligible sync_forced layer must not run or count an active-stream sync"
    );
    assert!(
        pool.layer_gpu_busy_for_test(0),
        "sync_forced from discard_pending_gpu_writes must prevent confirm_submitted_gpu_completed_checked from clearing gpu_busy"
    );
    let syncs_before_explicit = pool.stats().gpu_syncs;
    pool.sync_layer_before_cpu_touch(0).unwrap();
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before_explicit + 1,
        "explicit sync_layer_before_cpu_touch must perform the forced GPU sync"
    );
    assert!(
        !pool.layer_gpu_busy_for_test(0),
        "explicit GPU sync must clear sync_forced and gpu_busy"
    );
    drop(pool);

    // Part 2: Speculative `DraftStepper` full-accept (`keep == total_written`) skips
    // `rollback_to_len` with a single counted active-stream check (and 0 extra syncs
    // on a subsequent `begin_async_prefetch_wave`), partial-accept does 1 counted
    // active-stream check with 0 extra syncs inside `rollback_to_len`, and both match
    // the in-RAM reference bit-exact through post-commit AR decode.
    let (dir, c) = metal_qsa_int8_fixture();
    let draft = synthetic_ssd_kv_draft(c);
    let prompt = varied_tokens(192, 0xB1B2_C1C2_D1D2_E1E2, c.vocab_size);
    let verify_full = varied_tokens(4, 0x1111_AAAA_2222_BBBB, c.vocab_size);
    let verify_partial = varied_tokens(4, 0x3333_CCCC_4444_DDDD, c.vocab_size);
    let ar_tokens = varied_tokens(4, 0x5555_EEEE_6666_FFFF, c.vocab_size);

    let mut reference = new_in_ram_decoder(dir, c, 16);
    let mut candidate = new_ssd_kv_decoder(dir, c, 36, 1024);
    reference.draft_taps_on(&draft).unwrap();
    candidate.draft_taps_on(&draft).unwrap();

    for chunk in prompt.chunks(64) {
        reference.prefill_chunk(chunk, None, false).unwrap();
        candidate.prefill_chunk(chunk, None, false).unwrap();
    }

    let mut ref_ctx = DFlash2ContextCache::new(&draft.config);
    let mut cand_ctx = DFlash2ContextCache::new(&draft.config);
    let rollbacks_before = {
        let mut ref_stepper =
            decoder::DraftStepper::new(&mut reference, &draft, &mut ref_ctx, 4).unwrap();
        let mut cand_stepper =
            decoder::DraftStepper::new(&mut candidate, &draft, &mut cand_ctx, 4).unwrap();

        // Cycle 1: full accept (`keep == total_written == 4`) -> 0 `rollback_calls`,
        // exactly +1 counted active-stream `gpu_sync` inside
        // `ensure_all_layers_gpu_quiescent_checked` (NOT 2!), and `gpu_busy == false`
        // on every QSA layer.
        let ref_out1 = ref_stepper.verify(&verify_full).unwrap();
        let cand_out1 = cand_stepper.verify(&verify_full).unwrap();
        cand_out1.logits.eval();
        for row in 0..4i64 {
            assert_logits_bit_exact(
                &cand_out1.logits.slice_axis(1, row, row + 1).unwrap(),
                &ref_out1.logits.slice_axis(1, row, row + 1).unwrap(),
                &format!("Fix B full-accept verify row {row}"),
            );
        }

        let rollbacks_before = cand_stepper
            .decoder()
            .ssd_kv
            .as_ref()
            .unwrap()
            .stats()
            .rollback_calls;
        let syncs_before_full = cand_stepper
            .decoder()
            .ssd_kv
            .as_ref()
            .unwrap()
            .stats()
            .gpu_syncs;

        ref_stepper.commit(4, 4).unwrap();
        cand_stepper.commit(4, 4).unwrap();

        let ssd_after_full = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
        assert_eq!(
            ssd_after_full.stats().rollback_calls,
            rollbacks_before,
            "full-accept commit (keep == total_written) must not call rollback_to_len"
        );
        assert_eq!(
            ssd_after_full.stats().gpu_syncs,
            syncs_before_full + 1,
            "full-accept commit must perform exactly 1 counted active-stream check (no fallback sync)"
        );
        assert!(
            !ssd_after_full.layer_gpu_busy_for_test(0)
                && !ssd_after_full.layer_gpu_busy_for_test(1),
            "full-accept commit must clear gpu_busy on every QSA layer after verify eval"
        );
        assert_eq!(ssd_after_full.request_tokens().len(), prompt.len() + 4);
        rollbacks_before
    };

    // Subsequent `begin_async_prefetch_wave` faulting a cold spilled block after
    // full-accept commit must add 0 additional `gpu_syncs`.
    {
        let ssd = candidate.ssd_kv.as_mut().unwrap();
        ssd.drain_writer_for_test().unwrap();
        let total_tokens = ssd.request_tokens().len();
        let total_blocks = total_tokens.div_ceil(SSD_KV_PAGE_TOKENS);
        let cold_block = (0..total_blocks)
            .find(|&b| {
                ssd.layer_logical_to_slot_for_test(0)[b] < 0
                    && ssd.layer_on_disk_for_test(0)[b] != 0
            })
            .expect(
                "192+4 tokens with hot_slots=36 must leave at least one spilled cold block on layer 0",
            ) as u32;
        let syncs_before_wave = ssd.stats().gpu_syncs;
        let reqs: [(usize, &[u32]); 1] = [(0, &[cold_block])];
        let mut wave = ssd
            .begin_async_prefetch_wave(total_tokens, &reqs, total_blocks, None, 0)
            .unwrap();
        assert_eq!(
            ssd.stats().gpu_syncs,
            syncs_before_wave,
            "begin_async_prefetch_wave after full-accept commit must add 0 additional GPU syncs"
        );
        assert_eq!(
            ssd.finish_async_prefetch_wave_layer(&mut wave, 0).unwrap(),
            Some(1)
        );
        ssd.finish_async_prefetch_wave(wave).unwrap();
        ssd.unpin_layer(0);
    }

    {
        let mut ref_stepper =
            decoder::DraftStepper::new(&mut reference, &draft, &mut ref_ctx, 4).unwrap();
        let mut cand_stepper =
            decoder::DraftStepper::new(&mut candidate, &draft, &mut cand_ctx, 4).unwrap();

        // Cycle 2: partial accept (`keep = 2 < total_written = 4`) -> increments `rollback_calls`
        // by 1 and `gpu_syncs` by 1 (single counted active-stream check; `rollback_to_len` adds
        // 0 extra GPU syncs), leaving every QSA layer quiescent.
        let ref_out2 = ref_stepper.verify(&verify_partial).unwrap();
        let cand_out2 = cand_stepper.verify(&verify_partial).unwrap();
        cand_out2.logits.eval();
        for row in 0..4i64 {
            assert_logits_bit_exact(
                &cand_out2.logits.slice_axis(1, row, row + 1).unwrap(),
                &ref_out2.logits.slice_axis(1, row, row + 1).unwrap(),
                &format!("Fix B partial-accept verify row {row}"),
            );
        }

        let syncs_before_partial = cand_stepper
            .decoder()
            .ssd_kv
            .as_ref()
            .unwrap()
            .stats()
            .gpu_syncs;

        ref_stepper.commit(2, 4).unwrap();
        cand_stepper.commit(2, 4).unwrap();

        let ssd_after_partial = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
        assert_eq!(
            ssd_after_partial.stats().rollback_calls,
            rollbacks_before + 1,
            "partial-accept commit (keep < total_written) must call rollback_to_len"
        );
        assert_eq!(
            ssd_after_partial.stats().gpu_syncs,
            syncs_before_partial + 1,
            "partial-accept commit must perform exactly 1 counted active-stream check (0 extra syncs in rollback_to_len)"
        );
        assert!(
            !ssd_after_partial.layer_gpu_busy_for_test(0)
                && !ssd_after_partial.layer_gpu_busy_for_test(1),
            "partial-accept commit must clear gpu_busy on every QSA layer"
        );
        assert_eq!(ssd_after_partial.request_tokens().len(), prompt.len() + 6);
    }

    for (step_idx, &tok) in ar_tokens.iter().enumerate() {
        let rl = reference.step(tok).unwrap();
        let cl = candidate.step(tok).unwrap();
        assert_logits_bit_exact(&cl, &rl, &format!("Fix B post-commit AR step {step_idx}"));
    }
}

/// Regression test for Codex Round 1 Finding #1, Round 2 Finding #1, & Round 3 Finding #1:
/// 1) A failed async Metal write (whose event still signals `is_available() == true`
///    on `MTLCommandBufferStatusError`) must return `Err` from checked GPU completion
///    without incrementing `gpu_syncs` or clearing `gpu_busy`, latch a pool-level
///    `gpu_fault`, and fail closed on retries (even after Metal clears its stream
///    error on a subsequent `synchronize()`) so dirty slots with stale/unwritten KV
///    bytes are never evicted or spilled to swap until `pool.reset()` completes.
/// 2) A write submitted on a different GPU stream (`Stream::generation()`) or across
///    multiple GPU streams must return `Ok(false)` from single-stream
///    `confirm_submitted_gpu_completed_checked` on `Stream::default(Gpu)`, leave
///    `gpu_busy == true`, and fall back to full multi-stream `sync_all_layers_gpu`
///    on both `rollback_to_len` and `ensure_all_layers_gpu_quiescent_checked`.
/// 3) Full-accept `DraftStepper::commit(4, 4)` after a cross-stream verify on
///    `Stream::generation()` must STILL execute the checked multi-stream barrier
///    (via `ensure_all_layers_gpu_quiescent_checked`), skip `rollback_to_len`,
///    and clear `gpu_busy` on every QSA layer.
#[test]
fn ssd_kv_failed_async_write_and_cross_stream_preserve_gpu_busy() {
    use mlx_core::engine::backend::DsparkStepper;
    use mlx_core::models::qwen3_5::dflash2::DFlash2ContextCache;
    use mlx_core::stream::StreamContext;

    if !metal_ssd_kv_available() {
        return;
    }

    const NUM_LAYERS: usize = 2;
    const HOT_SLOTS: u32 = 8;
    const MAX_TOKENS: u32 = 64;

    // Sub-case 1: Failed asynchronous writer followed by eviction.
    let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    pool.set_evict_policy_lru_for_test(true);

    // Fill 10 blocks (40 tokens) so all 8 hot slots are occupied (0 free slots)
    // and blocks 0..2 have spilled cleanly to swap.
    let init_tokens = vec![1u32; 10 * SSD_KV_PAGE_TOKENS];
    pool.record_tokens(&init_tokens).unwrap();
    for b in 0..10u32 {
        let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
        for layer in 0..NUM_LAYERS {
            let tok_slot = pool.prepare_write_single(layer, pos).unwrap();
            let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
            let rec = make_tagged_record(layer, b, 73);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test()
                    .write_kv_slot(layer, slot, &rec)
                    .unwrap();
            }
        }
    }
    pool.drain_writer_for_test().unwrap();
    assert_eq!(pool.layer_free_slots_len_for_test(0), 0);
    assert!(
        pool.layer_dirty_for_test(0).iter().all(|&d| d == 1),
        "all 8 occupied hot slots on layer 0 should be dirty before the injected GPU sync error"
    );

    // Commit an async KV write (`commit_kv_write` + `async_eval_arrays` +
    // `mark_pending_gpu_writes_submitted`) and let Metal finish/signal so
    // `is_available() == true`.
    let seed = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
    let async_k = seed.add(&seed).unwrap();
    let async_v = async_k.add(&seed).unwrap();
    let async_ks = async_v.add(&seed).unwrap();
    let async_vs = async_ks.add(&seed).unwrap();
    assert!(
        !async_k.is_available()
            && !async_v.is_available()
            && !async_ks.is_available()
            && !async_vs.is_available()
    );
    pool.commit_kv_write(
        0,
        async_k.clone(),
        async_v.clone(),
        async_ks.clone(),
        async_vs.clone(),
    );
    MxArray::async_eval_arrays(&[&async_k, &async_v, &async_ks, &async_vs]);
    pool.mark_pending_gpu_writes_submitted();
    assert!(pool.layer_gpu_busy_for_test(0));

    mlx_core::array::synchronize();
    assert!(
        async_k.is_available()
            && async_v.is_available()
            && async_ks.is_available()
            && async_vs.is_available(),
        "signaled async KV write handles must report is_available() == true"
    );

    // Inject a checked stream-sync failure (simulating `MTLCommandBufferStatusError`):
    // must return `Err` without incrementing `gpu_syncs` or clearing `gpu_busy`.
    let syncs_before_injected = pool.stats().gpu_syncs;
    let err = pool
        .confirm_submitted_gpu_completed_with_injected_sync_error_for_test(
            "injected Metal CommandBufferStatusError",
        )
        .expect_err("injected checked stream sync error must fail completion check");
    assert!(
        err.to_string()
            .contains("injected Metal CommandBufferStatusError"),
        "unexpected error from injected sync failure: {err}"
    );
    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before_injected,
        "failed active-stream sync must not increment gpu_syncs"
    );
    assert!(
        pool.layer_gpu_busy_for_test(0),
        "failed checked completion must keep gpu_busy == true even when handles report is_available()"
    );
    assert!(
        pool.is_gpu_faulted_for_test(),
        "failed checked stream sync must latch pool-level gpu_fault"
    );

    // Simulate Metal having cleared its stream error after throwing on the first sync.
    mlx_core::array::synchronize();

    let evictions_before = pool.stats().evictions;
    let ssd_writes_before = pool.stats().ssd_writes;
    let ssd_write_blocks_before = pool.stats().ssd_write_blocks;
    let ssd_write_bytes_before = pool.stats().ssd_write_bytes;
    let syncs_before_retries = pool.stats().gpu_syncs;

    // Retrying completion, quiescence, write-prep/eviction, prefetch wave, or rollback
    // without resetting the pool MUST fail closed without evicting or spilling any dirty slot.
    let retry_confirm = pool
        .confirm_submitted_gpu_completed_checked("retry_after_gpu_fault")
        .expect_err(
            "retrying confirm_submitted_gpu_completed_checked must fail closed while poisoned",
        );
    assert!(
        retry_confirm
            .to_string()
            .contains("injected Metal CommandBufferStatusError"),
        "retry error must report latched GPU fault reason: {retry_confirm}"
    );
    assert!(
        pool.ensure_all_layers_gpu_quiescent_checked("retry_after_gpu_fault")
            .is_err(),
        "retrying ensure_all_layers_gpu_quiescent_checked must fail closed while poisoned"
    );
    assert!(
        pool.prepare_write_blocks(0, 40, SSD_KV_PAGE_TOKENS)
            .is_err(),
        "retrying prepare_write_blocks (which would evict dirty slots) must fail closed while poisoned"
    );
    assert!(
        pool.prepare_write_single(0, 40).is_err(),
        "retrying prepare_write_single must fail closed while poisoned"
    );
    let wave_blocks = [0u32, 1u32];
    let wave_reqs: [(usize, &[u32]); 1] = [(0, &wave_blocks)];
    assert!(
        pool.begin_async_prefetch_wave(40, &wave_reqs, 10, Some((40, SSD_KV_PAGE_TOKENS)), 0)
            .is_err(),
        "retrying begin_async_prefetch_wave must fail closed while poisoned"
    );
    assert!(
        pool.rollback_to_len(2 * SSD_KV_PAGE_TOKENS).is_err(),
        "retrying rollback_to_len must fail closed while poisoned"
    );

    assert_eq!(
        pool.stats().gpu_syncs,
        syncs_before_retries,
        "poisoned retries must fail closed before running additional GPU syncs"
    );
    assert_eq!(
        pool.stats().evictions,
        evictions_before,
        "poisoned retries must evict 0 dirty slots"
    );
    assert_eq!(
        pool.stats().ssd_writes,
        ssd_writes_before,
        "poisoned retries must issue 0 swap writes"
    );
    assert_eq!(
        pool.stats().ssd_write_blocks,
        ssd_write_blocks_before,
        "poisoned retries must spill 0 dirty blocks to swap"
    );
    assert_eq!(
        pool.stats().ssd_write_bytes,
        ssd_write_bytes_before,
        "poisoned retries must write 0 bytes to swap"
    );

    // Even if `reset_cancellable` is cancelled AFTER `quiesce_for_reset()`, the
    // pool was not zeroed/reset and must remain poisoned.
    let cancel_checks = AtomicUsize::new(0);
    let cancel_outcome = pool
        .reset_cancellable(|| {
            if cancel_checks.fetch_add(1, Ordering::Relaxed) >= 1 {
                Err(Error::from_reason("cancel after quiesce"))
            } else {
                Ok(())
            }
        })
        .expect("cancelled reset_cancellable must return Ok(Cancelled)");
    assert!(
        matches!(cancel_outcome, SsdKvResetOutcome::Cancelled(_)),
        "expected SsdKvResetOutcome::Cancelled"
    );
    assert!(
        pool.is_gpu_faulted_for_test(),
        "cancelled reset_cancellable must keep gpu_fault latched"
    );
    assert!(
        pool.prepare_write_blocks(0, 40, SSD_KV_PAGE_TOKENS)
            .is_err(),
        "prepare_write_blocks must still fail closed after a cancelled reset"
    );
    pool.drain_writer_for_test().unwrap();
    assert_eq!(
        pool.stats().evictions,
        evictions_before,
        "cancelled reset + retry must still evict 0 dirty slots"
    );
    assert_eq!(
        pool.stats().ssd_write_blocks,
        ssd_write_blocks_before,
        "cancelled reset + retry must still spill 0 dirty blocks to swap"
    );

    // A full `reset()` quiesces, zeroes all Metal planes, resets slot metadata,
    // clears the latched fault, and allows subsequent `prepare_write_blocks` to succeed.
    pool.reset()
        .expect("pool.reset() must recover a poisoned pool");
    assert!(
        !pool.is_gpu_faulted_for_test(),
        "pool.reset() must clear the latched gpu_fault"
    );
    assert!(
        !pool.layer_gpu_busy_for_test(0),
        "pool.reset() must leave layer 0 GPU-quiescent"
    );
    assert_eq!(
        pool.layer_free_slots_len_for_test(0),
        HOT_SLOTS as usize,
        "pool.reset() must restore all hot slots"
    );
    let (_bt, slots) = pool
        .prepare_write_blocks(0, 0, SSD_KV_PAGE_TOKENS)
        .expect("prepare_write_blocks must succeed cleanly after pool.reset()");
    assert_eq!(slots.len(), SSD_KV_PAGE_TOKENS);
    drop(pool);

    // Sub-case 2: Pool-level cross-stream fallback (`rollback_to_len` AND
    // `ensure_all_layers_gpu_quiescent_checked`).
    let mut cross_pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
    let cross_tokens = vec![2u32; 4 * SSD_KV_PAGE_TOKENS];
    cross_pool.record_tokens(&cross_tokens).unwrap();

    let default_gpu = Stream::default(DeviceType::Gpu);
    let gen_stream = Stream::generation();
    assert_ne!(
        default_gpu.inner.index, gen_stream.inner.index,
        "Metal host must provide a distinct Stream::generation() for cross-stream fallback test"
    );

    let gen_w = {
        let _ctx = StreamContext::new(gen_stream);
        let w = seed.add(&seed).unwrap();
        assert!(!w.is_available());
        cross_pool.commit_kv_write(0, w.clone(), w.clone(), w.clone(), w.clone());
        cross_pool.mark_pending_gpu_writes_submitted();
        w.eval();
        gen_stream.synchronize();
        w
    };
    assert!(gen_w.is_available());
    assert_eq!(
        Stream::default(DeviceType::Gpu).inner.index,
        default_gpu.inner.index
    );
    assert!(cross_pool.layer_gpu_busy_for_test(0));

    // Confirming on `Stream::default(Gpu)` when layer 0's submitted write ran on
    // `Stream::generation()` must return `Ok(false)` with 0 syncs and leave `gpu_busy == true`.
    let syncs_before_cross_confirm = cross_pool.stats().gpu_syncs;
    assert!(
        !cross_pool
            .confirm_submitted_gpu_completed_checked("test_cross_stream")
            .unwrap(),
        "stream mismatch must return Ok(false) on Stream::default(Gpu)"
    );
    assert_eq!(
        cross_pool.stats().gpu_syncs,
        syncs_before_cross_confirm,
        "ineligible cross-stream layer must skip active-stream sync"
    );
    assert!(
        cross_pool.layer_gpu_busy_for_test(0),
        "stream mismatch must refuse to clear gpu_busy on Stream::default(Gpu)"
    );

    // Subsequent `rollback_to_len` must fall back to full multi-stream `sync_all_layers_gpu`.
    let syncs_before_rb = cross_pool.stats().gpu_syncs;
    cross_pool.rollback_to_len(2 * SSD_KV_PAGE_TOKENS).unwrap();
    assert_eq!(
        cross_pool.stats().gpu_syncs,
        syncs_before_rb + 1,
        "rollback_to_len after cross-stream mismatch must run full multi-stream sync_all_layers_gpu"
    );
    assert!(
        !cross_pool.layer_gpu_busy_for_test(0),
        "full multi-stream sync_all_layers_gpu must clear gpu_busy"
    );

    // Multi-stream touch on the same layer (`default_gpu` then `gen_stream`) must
    // arm `sync_forced`, so even back on `default_gpu` checked single-stream
    // completion returns `Ok(false)`, leaves `gpu_busy == true`, and `rollback_to_len`
    // runs full multi-stream sync.
    let w_default = seed.add(&seed).unwrap();
    cross_pool.commit_kv_write(
        0,
        w_default.clone(),
        w_default.clone(),
        w_default.clone(),
        w_default.clone(),
    );
    let w_gen = {
        let _ctx = StreamContext::new(gen_stream);
        let w = seed.add(&seed).unwrap();
        cross_pool.commit_kv_write(0, w.clone(), w.clone(), w.clone(), w.clone());
        cross_pool.mark_pending_gpu_writes_submitted();
        w.eval();
        gen_stream.synchronize();
        w
    };
    w_default.eval();
    mlx_core::array::synchronize();
    assert!(w_default.is_available() && w_gen.is_available());

    let syncs_before_multi_confirm = cross_pool.stats().gpu_syncs;
    assert!(
        !cross_pool
            .confirm_submitted_gpu_completed_checked("test_multi_stream")
            .unwrap(),
        "multi-stream layer touches must return Ok(false)"
    );
    assert_eq!(
        cross_pool.stats().gpu_syncs,
        syncs_before_multi_confirm,
        "sync_forced multi-stream layer must skip active-stream sync"
    );
    assert!(
        cross_pool.layer_gpu_busy_for_test(0),
        "multi-stream layer touches must arm sync_forced and keep gpu_busy == true"
    );
    let syncs_before_multi_rb = cross_pool.stats().gpu_syncs;
    cross_pool.rollback_to_len(SSD_KV_PAGE_TOKENS).unwrap();
    assert_eq!(
        cross_pool.stats().gpu_syncs,
        syncs_before_multi_rb + 1,
        "rollback_to_len after multi-stream layer touches must run full multi-stream sync_all_layers_gpu"
    );
    assert!(!cross_pool.layer_gpu_busy_for_test(0));

    // Direct `ensure_all_layers_gpu_quiescent_checked` with cross-stream layer 0
    // on `Stream::generation()` (plus mixed-stream layer 1 on `Stream::default(Gpu)`):
    // single-stream check leaves layer 0 busy (`Ok(false)`), and
    // `ensure_all_layers_gpu_quiescent_checked` falls back to full multi-stream
    // `sync_all_layers_gpu` so EVERY layer ends quiescent.
    let gen_only = {
        let _ctx = StreamContext::new(gen_stream);
        let w = seed.add(&seed).unwrap();
        cross_pool.commit_kv_write(0, w.clone(), w.clone(), w.clone(), w.clone());
        cross_pool.mark_pending_gpu_writes_submitted();
        w.eval();
        gen_stream.synchronize();
        w
    };
    assert!(gen_only.is_available());
    assert!(cross_pool.layer_gpu_busy_for_test(0));
    assert!(
        !cross_pool
            .confirm_submitted_gpu_completed_checked("test_quiesce_precheck")
            .unwrap(),
        "cross-stream layer 0 must keep confirm_submitted_gpu_completed_checked == Ok(false)"
    );
    let syncs_before_quiesce = cross_pool.stats().gpu_syncs;
    cross_pool
        .ensure_all_layers_gpu_quiescent_checked("test_quiesce_cross_stream")
        .unwrap();
    assert_eq!(
        cross_pool.stats().gpu_syncs,
        syncs_before_quiesce + 1,
        "ensure_all_layers_gpu_quiescent_checked must fall back to sync_all_layers_gpu on cross-stream layer"
    );
    assert!(!cross_pool.layer_gpu_busy_for_test(0));

    // Mixed-stream layers: layer 0 on `Stream::generation()`, layer 1 on `Stream::default(Gpu)`.
    let mixed_l0 = {
        let _ctx = StreamContext::new(gen_stream);
        let w = seed.add(&seed).unwrap();
        cross_pool.commit_kv_write(0, w.clone(), w.clone(), w.clone(), w.clone());
        cross_pool.mark_pending_gpu_writes_submitted();
        w.eval();
        gen_stream.synchronize();
        w
    };
    let mixed_l1 = seed.add(&seed).unwrap();
    cross_pool.commit_kv_write(
        1,
        mixed_l1.clone(),
        mixed_l1.clone(),
        mixed_l1.clone(),
        mixed_l1.clone(),
    );
    cross_pool.mark_pending_gpu_writes_submitted();
    mixed_l1.eval();
    mlx_core::array::synchronize();
    assert!(mixed_l0.is_available() && mixed_l1.is_available());
    assert!(cross_pool.layer_gpu_busy_for_test(0) && cross_pool.layer_gpu_busy_for_test(1));
    let syncs_before_mixed_quiesce = cross_pool.stats().gpu_syncs;
    cross_pool
        .ensure_all_layers_gpu_quiescent_checked("test_quiesce_mixed_streams")
        .unwrap();
    assert_eq!(
        cross_pool.stats().gpu_syncs,
        syncs_before_mixed_quiesce + 2,
        "mixed-stream ensure_all_layers_gpu_quiescent_checked must run active-stream check for layer 1 then multi-stream fallback for layer 0"
    );
    assert!(
        !cross_pool.layer_gpu_busy_for_test(0) && !cross_pool.layer_gpu_busy_for_test(1),
        "mixed-stream ensure_all_layers_gpu_quiescent_checked must clear gpu_busy on every layer"
    );
    drop(cross_pool);

    // Sub-case 3: Full-accept `DraftStepper::commit(4, 4)` cross-stream safety.
    // Run `verify(&verify_full)` on `Stream::generation()` while committing full
    // accept (`keep == total_written == 4`) on `Stream::default(Gpu)`.
    // `commit_verified_states` must still run the checked multi-stream barrier via
    // `ensure_all_layers_gpu_quiescent_checked` without calling `rollback_to_len`,
    // clearing `gpu_busy` on every QSA layer and preserving bit-exact parity.
    let (dir, c) = metal_qsa_int8_fixture();
    let draft = synthetic_ssd_kv_draft(c);
    let prompt = varied_tokens(192, 0xC1C2_D1D2_E1E2_F1F2, c.vocab_size);
    let verify_full = varied_tokens(4, 0x2468_1357_AAAA_5555, c.vocab_size);
    let ar_tokens = varied_tokens(2, 0x9988_7766_5544_3322, c.vocab_size);

    let mut reference = new_in_ram_decoder(dir, c, 16);
    // Keep all 196 tokens resident (`64 * 4 = 256`) so neither QSA layer triggers
    // a mid-verify `eval_with_layer_sync` (which would clear earlier layers'
    // `gpu_busy`), ensuring both QSA layers remain `gpu_busy` on `gen_stream`
    // when entering full-accept `commit(4, 4)` on `default_gpu`.
    let mut candidate = new_ssd_kv_decoder(dir, c, 64, 1024);
    reference.draft_taps_on(&draft).unwrap();
    candidate.draft_taps_on(&draft).unwrap();

    for chunk in prompt.chunks(64) {
        reference.prefill_chunk(chunk, None, false).unwrap();
        candidate.prefill_chunk(chunk, None, false).unwrap();
    }

    let mut ref_ctx = DFlash2ContextCache::new(&draft.config);
    let mut cand_ctx = DFlash2ContextCache::new(&draft.config);
    {
        let mut ref_stepper =
            decoder::DraftStepper::new(&mut reference, &draft, &mut ref_ctx, 4).unwrap();
        let mut cand_stepper =
            decoder::DraftStepper::new(&mut candidate, &draft, &mut cand_ctx, 4).unwrap();

        let ref_out = ref_stepper.verify(&verify_full).unwrap();
        let cand_out = {
            let _ctx = StreamContext::new(gen_stream);
            let out = cand_stepper.verify(&verify_full).unwrap();
            out.logits.eval();
            gen_stream.synchronize();
            out
        };
        assert_eq!(
            Stream::default(DeviceType::Gpu).inner.index,
            default_gpu.inner.index
        );
        for row in 0..4i64 {
            assert_logits_bit_exact(
                &cand_out.logits.slice_axis(1, row, row + 1).unwrap(),
                &ref_out.logits.slice_axis(1, row, row + 1).unwrap(),
                &format!("Round 2 Finding #1 cross-stream full-accept verify row {row}"),
            );
        }

        let (rollbacks_before, syncs_before_commit) = {
            let ssd = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
            assert!(
                ssd.layer_gpu_busy_for_test(0) && ssd.layer_gpu_busy_for_test(1),
                "cross-stream verify on Stream::generation() must leave QSA layers gpu_busy"
            );
            (ssd.stats().rollback_calls, ssd.stats().gpu_syncs)
        };

        ref_stepper.commit(4, 4).unwrap();
        cand_stepper.commit(4, 4).unwrap();

        let ssd_after = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
        assert_eq!(
            ssd_after.stats().rollback_calls,
            rollbacks_before,
            "cross-stream full-accept commit(4, 4) must not call rollback_to_len"
        );
        assert_eq!(
            ssd_after.stats().gpu_syncs,
            syncs_before_commit + 1,
            "cross-stream full-accept commit(4, 4) must fall back to full multi-stream sync_all_layers_gpu"
        );
        assert!(
            !ssd_after.layer_gpu_busy_for_test(0) && !ssd_after.layer_gpu_busy_for_test(1),
            "cross-stream full-accept commit(4, 4) must clear gpu_busy on every QSA layer"
        );
        assert_eq!(ssd_after.request_tokens().len(), prompt.len() + 4);
    }

    for (step_idx, &tok) in ar_tokens.iter().enumerate() {
        let rl = reference.step(tok).unwrap();
        let cl = candidate.step(tok).unwrap();
        assert_logits_bit_exact(
            &cl,
            &rl,
            &format!("Round 2 Finding #1 post-cross-stream-commit AR step {step_idx}"),
        );
    }
}

/// Regression test for Codex Round 2 Finding #2: hot-cache Solo AR decode steps
/// via `PagedStepModel::paged_step`, `PagedStepModel::paged_step_greedy`, and
/// `DecodeStep::forward_with_token` must perform 0 `ssd_kv.stats().gpu_syncs`
/// (no blocking per-token Metal barrier on hot decode) while matching pure-RAM
/// `LayerKVPool` logits and tokens bit-for-bit.
#[test]
fn ssd_kv_hot_solo_ar_paged_step_performs_zero_gpu_syncs() {
    use mlx_core::engine::paged_stepper::PagedStepModel;

    if !metal_ssd_kv_available() {
        return;
    }

    let (dir, c) = metal_qsa_int8_fixture();
    let salt = 7701u64;
    let physical_window = 128u32;
    let virtual_window = 512u32;
    // 64 hot slots = 256 hot tokens; 140 prompt tokens (> physical_window=128)
    // activate `SsdKvPool` while fitting 100% in hot slots with ample headroom
    // for all subsequent Solo AR decode steps (0 cold blocks, 0 evictions).
    let ssd_plan = make_ssd_plan(c, virtual_window, physical_window, 64);
    let prompt = varied_tokens(140, 0x7A7B_8A8B_9A9B_AAAB, c.vocab_size);

    let mut cand = build_inner(
        dir,
        c,
        4,
        4,
        physical_window,
        Some(ssd_plan),
        virtual_window as usize,
    );
    cand.in_chat_barrier = true;
    cand.activate_paged_seq(1).unwrap();

    let mut reference = build_inner(
        dir,
        c,
        16,
        16,
        virtual_window,
        None,
        virtual_window as usize,
    );
    reference.in_chat_barrier = true;
    reference.activate_paged_seq(1).unwrap();

    let prefix_c = cand
        .prime_prefix_state(&prompt, true, 32, &[], salt)
        .unwrap();
    let prefix_r = reference
        .prime_prefix_state(&prompt, true, 32, &[], salt)
        .unwrap();
    assert_eq!(prefix_c.effective_cached_prefix_len(), 0);
    assert_eq!(prefix_r.effective_cached_prefix_len(), 0);
    assert!(
        cand.decoder.paged.is_none() && cand.decoder.ssd_kv.is_some(),
        "140-token prompt (> physical_window={physical_window}) must activate SsdKvPool"
    );

    let cand_prefill = cand
        .paged_prefill(&prompt, &prefix_c, gpu_stream())
        .unwrap();
    let ref_prefill = reference
        .paged_prefill(&prompt, &prefix_r, gpu_stream())
        .unwrap();
    assert_logits_bit_exact(
        &cand_prefill,
        &ref_prefill,
        "hot Solo AR paged_prefill logits",
    );

    let syncs_after_prefill = {
        let ssd = cand.decoder.ssd_kv.as_ref().unwrap();
        assert_eq!(
            ssd.stats().evictions,
            0,
            "140-token prompt must fit in 64 hot slots (256 tokens) with 0 evictions"
        );
        assert!(
            !ssd.has_cold_blocks(0) && !ssd.has_cold_blocks(1),
            "all prompt blocks must remain hot before Solo AR decode"
        );
        assert!(
            ssd.layer_free_slots_len_for_test(0) >= 16
                && ssd.layer_free_slots_len_for_test(1) >= 16,
            "hot cache must retain ample free headroom before Solo AR decode"
        );
        ssd.stats().gpu_syncs
    };

    let mut next_tok = greedy_token(&cand_prefill);
    assert_eq!(next_tok, greedy_token(&ref_prefill));
    let mut cand_tokens = Vec::with_capacity(10);
    let mut ref_tokens = Vec::with_capacity(10);

    // Phase 1: 4 consecutive Solo AR steps via `PagedStepModel::paged_step`.
    {
        let mut cand_stepper = cand.begin_paged_decode().unwrap();
        let mut ref_stepper = reference.begin_paged_decode().unwrap();
        for step_idx in 0..4 {
            let cand_logits = PagedStepModel::paged_step(&mut cand_stepper.0, next_tok).unwrap();
            let ref_logits = PagedStepModel::paged_step(&mut ref_stepper.0, next_tok).unwrap();
            assert_logits_bit_exact(
                &cand_logits,
                &ref_logits,
                &format!("hot Solo AR paged_step {step_idx}"),
            );
            let cand_next = greedy_token(&cand_logits);
            let ref_next = greedy_token(&ref_logits);
            assert_eq!(cand_next, ref_next);
            cand_tokens.push(cand_next);
            ref_tokens.push(ref_next);
            next_tok = cand_next;
        }
        cand_stepper.end_decode().unwrap();
        ref_stepper.end_decode().unwrap();
    }
    {
        let ssd = cand.decoder.ssd_kv.as_ref().unwrap();
        assert_eq!(
            ssd.stats().gpu_syncs,
            syncs_after_prefill,
            "hot Solo AR PagedStepModel::paged_step must perform 0 ssd_kv gpu_syncs"
        );
        assert!(
            ssd.layer_gpu_busy_for_test(0) && ssd.layer_gpu_busy_for_test(1),
            "hot Solo AR paged_step must leave layers busy without per-token GPU barrier"
        );
    }

    // Phase 2: 4 consecutive Solo AR steps via `PagedStepModel::paged_step_greedy`
    // (entering with `gpu_busy == true` on every QSA layer).
    {
        let mut cand_stepper = cand.begin_paged_decode().unwrap();
        let mut ref_stepper = reference.begin_paged_decode().unwrap();
        for step_idx in 0..4 {
            let cand_id = PagedStepModel::paged_step_greedy(&mut cand_stepper.0, next_tok).unwrap();
            let ref_id = PagedStepModel::paged_step_greedy(&mut ref_stepper.0, next_tok).unwrap();
            let cand_next = cand_id
                .astype(DType::Uint32)
                .unwrap()
                .item_at_uint32(0)
                .unwrap();
            let ref_next = ref_id
                .astype(DType::Uint32)
                .unwrap()
                .item_at_uint32(0)
                .unwrap();
            assert_eq!(
                cand_next, ref_next,
                "hot Solo AR paged_step_greedy {step_idx} token mismatch"
            );
            cand_tokens.push(cand_next);
            ref_tokens.push(ref_next);
            next_tok = cand_next;
        }
        cand_stepper.end_decode().unwrap();
        ref_stepper.end_decode().unwrap();
    }
    {
        let ssd = cand.decoder.ssd_kv.as_ref().unwrap();
        assert_eq!(
            ssd.stats().gpu_syncs,
            syncs_after_prefill,
            "hot Solo AR PagedStepModel::paged_step_greedy must perform 0 ssd_kv gpu_syncs"
        );
        assert!(
            ssd.layer_gpu_busy_for_test(0) && ssd.layer_gpu_busy_for_test(1),
            "hot Solo AR paged_step_greedy must leave layers busy without per-token GPU barrier"
        );
    }

    // Phase 3: 2 consecutive Solo AR steps via `DecodeStep::forward_with_token`
    // directly on `Step` (entering with `gpu_busy == true` on every QSA layer).
    {
        let mut cand_stepper = cand.begin_paged_decode().unwrap();
        let mut ref_stepper = reference.begin_paged_decode().unwrap();
        for step_idx in 0..2 {
            let tok_arr = MxArray::from_int32(&[next_tok as i32], &[1]).unwrap();
            let (cand_logits, _) =
                DecodeStep::forward_with_token(&mut cand_stepper.0, &tok_arr, next_tok).unwrap();
            let (ref_logits, _) =
                DecodeStep::forward_with_token(&mut ref_stepper.0, &tok_arr, next_tok).unwrap();
            assert_logits_bit_exact(
                &cand_logits,
                &ref_logits,
                &format!("hot Solo AR DecodeStep::forward_with_token {step_idx}"),
            );
            let cand_next = greedy_token(&cand_logits);
            let ref_next = greedy_token(&ref_logits);
            assert_eq!(cand_next, ref_next);
            cand_tokens.push(cand_next);
            ref_tokens.push(ref_next);
            next_tok = cand_next;
        }
        cand_stepper.end_decode().unwrap();
        ref_stepper.end_decode().unwrap();
    }

    let ssd_final = cand.decoder.ssd_kv.as_ref().unwrap();
    assert_eq!(
        ssd_final.stats().gpu_syncs,
        syncs_after_prefill,
        "hot Solo AR DecodeStep::forward_with_token must perform 0 ssd_kv gpu_syncs"
    );
    assert_eq!(
        ssd_final.stats().evictions,
        0,
        "hot Solo AR decode must incur 0 evictions"
    );
    assert_eq!(
        ssd_final.stats().ssd_reads,
        0,
        "hot Solo AR decode must incur 0 SSD reads"
    );
    assert_eq!(
        cand_tokens, ref_tokens,
        "hot Solo AR tokens must match pure-RAM LayerKVPool bit-for-bit"
    );
}

/// Regression test for Fix E: direct `write_plane = true` indexer store on
/// `SsdKvPool` (`block_indexer_k_pool_store[_tail]` + `commit_native_index_write`)
/// produces bit-exact `index_rows_ref` and logits across non-4-aligned chunks
/// (exercising `tail in 0..=3`, `blocks == 0` tail carry, and trailing tail
/// completion during AR decode) as well as layer-grouped SSD-KV prefill.
#[test]
fn ssd_kv_direct_write_plane_index_store_tail_carry_parity() {
    if !metal_ssd_kv_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let num_qsa_layers = full_attention_layers(c);
    assert_eq!(num_qsa_layers, 2);

    // 263 prompt tokens = 65 complete 4-token index blocks + trailing tail = 3.
    // 5 AR decode steps advance 263 -> 268 tokens = 67 complete index blocks.
    let prompt = varied_tokens(263, 0xE0E1_F0F1_1234_5678, c.vocab_size);
    let ar_tokens = varied_tokens(5, 0x9876_5432_10FE_DCBA, c.vocab_size);
    let prefill_blocks = (prompt.len() / SSD_KV_PAGE_TOKENS) as u32;
    let total_blocks = ((prompt.len() + ar_tokens.len()) / SSD_KV_PAGE_TOKENS) as u32;
    assert_eq!(prefill_blocks, 65);
    assert_eq!(total_blocks, 67);

    // Part 1: Chunked SSD-KV prefill with non-4-aligned chunks exercising every
    // `tail in 0..=3` carry (`tail_in = 0, 1, 2, 3` with `blocks > 0`, plus
    // `blocks == 0` sub-block accumulation `tail: 1 -> 3`, ending with `tail = 3`).
    let chunk_sizes = [17usize, 17, 17, 17, 19, 2, 2, 50, 61, 61];
    assert_eq!(chunk_sizes.iter().sum::<usize>(), prompt.len());

    let mut paged_ref = new_in_ram_decoder(dir, c, 16);
    let mut flat_ref = new_decoder(dir, c);
    let mut chunked_ssd = new_ssd_kv_decoder(dir, c, 36, 1024);

    let mut pos = 0usize;
    let mut ref_chunked_logits = None;
    let mut cand_chunked_logits = None;
    for &sz in &chunk_sizes {
        let slice = &prompt[pos..pos + sz];
        let is_last = pos + sz == prompt.len();
        let rl = paged_ref.prefill_chunk(slice, None, is_last).unwrap();
        let _ = flat_ref.prefill_chunk(slice, None, false).unwrap();
        let cl = chunked_ssd.prefill_chunk(slice, None, is_last).unwrap();
        if is_last {
            ref_chunked_logits = Some(rl);
            cand_chunked_logits = Some(cl);
        }
        pos += sz;
    }

    assert_logits_bit_exact(
        cand_chunked_logits.as_ref().unwrap(),
        ref_chunked_logits.as_ref().unwrap(),
        "Fix E Part 1 chunked tail-carry prefill logits",
    );
    for q in 0..num_qsa_layers {
        let ssd_idx = chunked_ssd
            .ssd_kv
            .as_ref()
            .unwrap()
            .index_rows_ref(q, prefill_blocks)
            .unwrap();
        let ref_idx = paged_ref
            .paged
            .as_ref()
            .unwrap()
            .index_rows(q as u32, prefill_blocks)
            .unwrap();
        assert_logits_bit_exact(
            &ssd_idx,
            &ref_idx,
            &format!("Fix E Part 1 chunked prefill index_rows_ref layer {q} vs paged"),
        );
    }
    // Layer 3 (QSA layer 0) precedes any Int8 KV attention, so its index rows
    // also match the non-`write_plane` flat RAM indexer path bit-exact!
    assert_logits_bit_exact(
        &chunked_ssd
            .ssd_kv
            .as_ref()
            .unwrap()
            .index_rows_ref(0, prefill_blocks)
            .unwrap(),
        &flat_ref.index_keys(3).unwrap(),
        "Fix E Part 1 chunked prefill index_rows_ref QSA layer 0 vs pure flat RAM",
    );

    for (step_idx, &tok) in ar_tokens.iter().enumerate() {
        let rl = paged_ref.step(tok).unwrap();
        let cl = chunked_ssd.step(tok).unwrap();
        assert_logits_bit_exact(
            &cl,
            &rl,
            &format!("Fix E Part 1 chunked post-prefill AR step {step_idx}"),
        );
    }
    for q in 0..num_qsa_layers {
        let ssd_idx = chunked_ssd
            .ssd_kv
            .as_ref()
            .unwrap()
            .index_rows_ref(q, total_blocks)
            .unwrap();
        let ref_idx = paged_ref
            .paged
            .as_ref()
            .unwrap()
            .index_rows(q as u32, total_blocks)
            .unwrap();
        assert_logits_bit_exact(
            &ssd_idx,
            &ref_idx,
            &format!("Fix E Part 1 post-AR index_rows_ref layer {q}"),
        );
    }
    assert!(
        chunked_ssd.ssd_kv.as_ref().unwrap().stats().evictions > 0,
        "Fix E Part 1 must exercise SSD spill alongside direct write_plane index store"
    );

    // Part 2: Layer-grouped SSD-KV prefill on the same non-4-aligned 263-token
    // prompt (`prefill_chunk_size = 64` -> chunks `[64, 64, 64, 64, 7]`, trailing
    // `tail = 3` carried into subsequent AR decode).
    let mut grouped_ref = new_in_ram_decoder(dir, c, 16);
    let mut grouped_flat = new_decoder(dir, c);
    let mut grouped_ssd = new_ssd_kv_decoder(dir, c, 48, 1024);
    grouped_ssd.prefill_chunk_size = 64;
    grouped_ssd.set_ssd_kv_prefetch_for_test(Some(false));

    let grouped_chunks = [64usize, 64, 64, 64, 7];
    assert_eq!(grouped_chunks.iter().sum::<usize>(), prompt.len());
    let mut gpos = 0usize;
    let mut ref_grouped_logits = None;
    for &sz in &grouped_chunks {
        let slice = &prompt[gpos..gpos + sz];
        let is_last = gpos + sz == prompt.len();
        let rl = grouped_ref.prefill_chunk(slice, None, is_last).unwrap();
        let _ = grouped_flat.prefill_chunk(slice, None, false).unwrap();
        if is_last {
            ref_grouped_logits = Some(rl);
        }
        gpos += sz;
    }
    let cand_grouped_logits = grouped_ssd
        .prefill_ssd_kv_layer_grouped(&prompt, true)
        .unwrap();
    {
        let stats = grouped_ssd.ssd_kv.as_ref().unwrap().stats();
        assert!(
            stats.prefill_warm_read_blocks > 0 && stats.prefill_sub_tiles == 0,
            "Fix E Part 2 must run layer-grouped prefill (got {stats:?})"
        );
    }
    assert_logits_bit_exact(
        &cand_grouped_logits,
        ref_grouped_logits.as_ref().unwrap(),
        "Fix E Part 2 layer-grouped prefill logits",
    );
    for q in 0..num_qsa_layers {
        let ssd_idx = grouped_ssd
            .ssd_kv
            .as_ref()
            .unwrap()
            .index_rows_ref(q, prefill_blocks)
            .unwrap();
        let ref_idx = grouped_ref
            .paged
            .as_ref()
            .unwrap()
            .index_rows(q as u32, prefill_blocks)
            .unwrap();
        assert_logits_bit_exact(
            &ssd_idx,
            &ref_idx,
            &format!("Fix E Part 2 layer-grouped prefill index_rows_ref layer {q}"),
        );
    }
    assert_logits_bit_exact(
        &grouped_ssd
            .ssd_kv
            .as_ref()
            .unwrap()
            .index_rows_ref(0, prefill_blocks)
            .unwrap(),
        &grouped_flat.index_keys(3).unwrap(),
        "Fix E Part 2 layer-grouped prefill index_rows_ref QSA layer 0 vs pure flat RAM",
    );

    for (step_idx, &tok) in ar_tokens.iter().enumerate() {
        let rl = grouped_ref.step(tok).unwrap();
        let cl = grouped_ssd.step(tok).unwrap();
        assert_logits_bit_exact(
            &cl,
            &rl,
            &format!("Fix E Part 2 layer-grouped post-prefill AR step {step_idx}"),
        );
    }
    for q in 0..num_qsa_layers {
        let ssd_idx = grouped_ssd
            .ssd_kv
            .as_ref()
            .unwrap()
            .index_rows_ref(q, total_blocks)
            .unwrap();
        let ref_idx = grouped_ref
            .paged
            .as_ref()
            .unwrap()
            .index_rows(q as u32, total_blocks)
            .unwrap();
        assert_logits_bit_exact(
            &ssd_idx,
            &ref_idx,
            &format!("Fix E Part 2 layer-grouped post-AR index_rows_ref layer {q}"),
        );
    }

    // Part 3: Direct `SsdKvPool::commit_native_index_write` geometry/dtype
    // validation, dirty/gpu_busy tracking, and `index_rows_ref` readback.
    let mut pool = SsdKvPool::new(1, 4, 64).unwrap();
    let num_idx_pages = pool.planes_for_test().num_idx_pages() as i64;
    assert!(!pool.layer_has_index_array_for_test(0));
    assert!(!pool.layer_gpu_busy_for_test(0));

    let bad_dtype = MxArray::zeros(
        &[
            num_idx_pages,
            SSD_KV_INDEX_ROWS_PER_PAGE as i64,
            SSD_KV_INDEX_DIM as i64,
        ],
        Some(DType::Float32),
    )
    .unwrap();
    assert!(
        pool.commit_native_index_write(0, bad_dtype).is_err(),
        "commit_native_index_write must reject non-BFloat16 plane"
    );
    let bad_shape = MxArray::zeros(
        &[
            num_idx_pages + 1,
            SSD_KV_INDEX_ROWS_PER_PAGE as i64,
            SSD_KV_INDEX_DIM as i64,
        ],
        Some(DType::BFloat16),
    )
    .unwrap();
    assert!(
        pool.commit_native_index_write(0, bad_shape).is_err(),
        "commit_native_index_write must reject mismatched plane shape"
    );
    assert!(!pool.layer_has_index_array_for_test(0));
    assert!(!pool.layer_gpu_busy_for_test(0));

    let total_elems = (num_idx_pages as usize) * SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_INDEX_DIM;
    let vals: Vec<f32> = (0..total_elems)
        .map(|i| ((i % 97) as f32 - 48.0) * 0.25)
        .collect();
    let written = MxArray::from_float32(
        &vals,
        &[
            num_idx_pages,
            SSD_KV_INDEX_ROWS_PER_PAGE as i64,
            SSD_KV_INDEX_DIM as i64,
        ],
    )
    .unwrap()
    .astype(DType::BFloat16)
    .unwrap();
    pool.commit_native_index_write(0, written.clone()).unwrap();
    assert!(pool.layer_has_index_array_for_test(0));
    assert!(pool.layer_gpu_busy_for_test(0));

    let expected = written
        .reshape(&[
            num_idx_pages * (SSD_KV_INDEX_ROWS_PER_PAGE as i64),
            SSD_KV_INDEX_DIM as i64,
        ])
        .unwrap()
        .slice_axis(0, 0, 11)
        .unwrap();
    let readback = pool.index_rows_ref(0, 11).unwrap();
    assert_logits_bit_exact(
        &readback,
        &expected,
        "Fix E Part 3 commit_native_index_write readback",
    );
}

/// Regression test for Fix F: `prefill_prompt` and `prefill_ssd_kv_layer_grouped`
/// automatically apply `skip_before_row = total_len - keep` when `draft_taps_on`
/// (`keep == Some(ring_rows)`) is active with `skip_before_row == None`, skipping
/// `stream_mean` work on early chunks while retaining bit-exact tail taps for
/// the draft ring (both straddling and non-straddling chunk boundaries).
#[test]
fn ssd_kv_prefill_prompt_auto_skip_before_row_preserves_draft_ring_tail() {
    use mlx_core::models::qwen3_5::dflash2::DFlash2ContextCache;

    if !metal_ssd_kv_available()
        || !mlx_core::engine::persistence::compiled_forward_backend_available()
    {
        return;
    }
    let (dir, c) = metal_qsa_int8_fixture();
    let draft = synthetic_ssd_kv_draft(c);
    let keep = draft.config.sliding_window - 1;
    let tap_layers = &draft.config.target_layers;
    assert_eq!(keep, 7);
    assert!(!tap_layers.is_empty());

    // Helper: slice the exact last `k` rows of `layer_idx` across consecutive
    // tap passes covering `[.., total_len)`.
    let slice_tail_rows =
        |passes: &[decoder::TappedRows], total_len: usize, k: usize, layer_idx: usize| -> MxArray {
            let floor = total_len - k;
            let mut parts: Vec<MxArray> = Vec::new();
            for pass in passes {
                let rows = pass.rows().unwrap();
                let end = pass.first + rows;
                if end <= floor {
                    continue;
                }
                let local_start = floor.saturating_sub(pass.first) as i64;
                let local_end = (end.min(total_len) - pass.first) as i64;
                parts.push(
                    pass.hidden[layer_idx]
                        .slice_axis(1, local_start, local_end)
                        .unwrap(),
                );
            }
            assert!(
                !parts.is_empty(),
                "expected tap passes covering [{floor}, {total_len})"
            );
            let mut out = parts[0].clone();
            for part in &parts[1..] {
                out = MxArray::concatenate(&out, part, 1).unwrap();
            }
            assert_eq!(out.shape_at(1).unwrap() as usize, k);
            out
        };

    // Part 1a: Multi-chunk `prefill_prompt` (chunked SSD-KV path, hot_slots=48
    // => 192 hot tokens >= 132) where the last `keep = 7` rows STRADDLE chunks
    // `[96..128]` and `[128..132]` (`cutoff = 125`; early chunks `[0..32, 32..64, 64..96]`
    // must be completely skipped!).
    let prompt_straddle = varied_tokens(132, 0xF1F2_A1A2_B1B2_C1C2, c.vocab_size);
    let mut auto_straddle = new_ssd_kv_decoder(dir, c, 48, 512);
    auto_straddle.prefill_chunk_size = 32;
    auto_straddle.draft_taps_on(&draft).unwrap();

    let mut full_straddle = new_ssd_kv_decoder(dir, c, 48, 512);
    full_straddle.prefill_chunk_size = 32;
    full_straddle
        .set_hidden_taps_with_mode(Some(tap_layers), decoder::hidden_taps::TapMode::StreamMean)
        .unwrap();

    let m0 = decoder::stream_means();
    let auto_logits = auto_straddle.prefill_prompt(&prompt_straddle).unwrap();
    let auto_means = decoder::stream_means() - m0;

    let m1 = decoder::stream_means();
    let full_logits = full_straddle.prefill_prompt(&prompt_straddle).unwrap();
    let full_means = decoder::stream_means() - m1;

    assert_logits_bit_exact(
        &auto_logits,
        &full_logits,
        "Fix F Part 1a straddling prefill_prompt logits",
    );
    assert_eq!(
        auto_means,
        2 * (tap_layers.len() as u64),
        "auto skip_before_row must tap ONLY the 2 chunks overlapping the last {keep} rows"
    );
    assert_eq!(
        full_means,
        5 * (tap_layers.len() as u64),
        "unbounded tap capture must tap all 5 chunks"
    );

    let auto_taps = auto_straddle.take_hidden_taps();
    let full_taps = full_straddle.take_hidden_taps();
    assert_eq!(auto_taps.len(), 2);
    assert_eq!(auto_taps[0].first, 96);
    assert_eq!(auto_taps[1].first, 128);
    assert_eq!(full_taps.len(), 5);
    for pass in &auto_taps {
        assert!(
            pass.first + pass.rows().unwrap() > prompt_straddle.len() - keep,
            "every retained tap pass must overlap the last {keep} rows"
        );
    }
    for (l_idx, &layer) in tap_layers.iter().enumerate() {
        let actual_tail = slice_tail_rows(&auto_taps, prompt_straddle.len(), keep, l_idx);
        let expected_tail = slice_tail_rows(&full_taps, prompt_straddle.len(), keep, l_idx);
        assert_logits_bit_exact(
            &actual_tail,
            &expected_tail,
            &format!("Fix F Part 1a straddling tail tap layer {layer}"),
        );
    }

    let mut ctx_auto_1 = DFlash2ContextCache::new(&draft.config);
    let mut ctx_full_1 = DFlash2ContextCache::new(&draft.config);
    decoder::follow_history(&draft, &mut ctx_auto_1, &auto_taps, &prompt_straddle).unwrap();
    decoder::follow_history(&draft, &mut ctx_full_1, &full_taps, &prompt_straddle).unwrap();
    for (idx, (av, fv)) in ctx_auto_1
        .window_views()
        .iter()
        .zip(ctx_full_1.window_views().iter())
        .enumerate()
    {
        let (ak, av_arr) = av.as_ref().expect("Fix F Part 1a auto context view");
        let (fk, fv_arr) = fv.as_ref().expect("Fix F Part 1a full context view");
        assert_logits_bit_exact(ak, fk, &format!("Fix F Part 1a context K layer {idx}"));
        assert_logits_bit_exact(
            av_arr,
            fv_arr,
            &format!("Fix F Part 1a context V layer {idx}"),
        );
    }

    // Confirm `prefill_prompt` restored `skip_before_row` cleanly: a follow-up
    // decode step still captures its tap pass at row 132.
    let next_tok = greedy_token(&auto_logits);
    let _ = auto_straddle.step(next_tok).unwrap();
    let step_taps = auto_straddle.take_hidden_taps();
    assert_eq!(step_taps.len(), 1);
    assert_eq!(step_taps[0].first, prompt_straddle.len());
    assert_eq!(step_taps[0].rows().unwrap(), 1);

    // Part 1b: Non-straddling `prefill_prompt` (`160` tokens, chunks of `32`,
    // `cutoff = 153`) must tap ONLY the single final chunk `[128..160]`.
    let prompt_aligned = varied_tokens(160, 0x1020_3040_5060_7080, c.vocab_size);
    let mut auto_aligned = new_ssd_kv_decoder(dir, c, 48, 512);
    auto_aligned.prefill_chunk_size = 32;
    auto_aligned.draft_taps_on(&draft).unwrap();

    let m2 = decoder::stream_means();
    let _ = auto_aligned.prefill_prompt(&prompt_aligned).unwrap();
    let aligned_means = decoder::stream_means() - m2;
    assert_eq!(
        aligned_means,
        tap_layers.len() as u64,
        "non-straddling 160-token prefill_prompt must tap ONLY the final chunk [128..160]"
    );
    let aligned_taps = auto_aligned.take_hidden_taps();
    assert_eq!(aligned_taps.len(), 1);
    assert_eq!(aligned_taps[0].first, 128);
    assert_eq!(aligned_taps[0].rows().unwrap(), 32);

    // Part 2: Multi-group `prefill_ssd_kv_layer_grouped` (`260` tokens > 48 * 4 = 192
    // hot tokens -> 2 layer groups; `prefill_chunk_size = 64` -> 5 chunks
    // `[0..64, 64..128, 128..192, 192..256, 256..260]`; `cutoff = 253` straddles
    // chunks 3 and 4 so early chunks 0, 1, 2 are skipped across BOTH layer groups!).
    let prompt_lg = varied_tokens(260, 0xCAFE_1234_BABE_5678, c.vocab_size);
    let mut lg_auto = new_ssd_kv_decoder(dir, c, 48, 1024);
    lg_auto.prefill_chunk_size = 64;
    lg_auto.set_ssd_kv_prefetch_for_test(Some(false));
    lg_auto.draft_taps_on(&draft).unwrap();

    let mut lg_full = new_ssd_kv_decoder(dir, c, 48, 1024);
    lg_full.prefill_chunk_size = 64;
    lg_full.set_ssd_kv_prefetch_for_test(Some(false));
    lg_full
        .set_hidden_taps_with_mode(Some(tap_layers), decoder::hidden_taps::TapMode::StreamMean)
        .unwrap();

    let m3 = decoder::stream_means();
    let lg_auto_logits = lg_auto
        .prefill_ssd_kv_layer_grouped(&prompt_lg, true)
        .unwrap();
    let lg_auto_means = decoder::stream_means() - m3;

    let m4 = decoder::stream_means();
    let lg_full_logits = lg_full
        .prefill_ssd_kv_layer_grouped(&prompt_lg, true)
        .unwrap();
    let lg_full_means = decoder::stream_means() - m4;

    assert_logits_bit_exact(
        &lg_auto_logits,
        &lg_full_logits,
        "Fix F Part 2 layer-grouped prefill logits",
    );
    assert_eq!(
        lg_auto_means,
        2 * (tap_layers.len() as u64),
        "layer-grouped prefill auto skip_before_row must tap ONLY the 2 tail chunks overlapping the last {keep} rows"
    );
    assert_eq!(
        lg_full_means,
        5 * (tap_layers.len() as u64),
        "unbounded layer-grouped prefill must tap all 5 chunks"
    );

    let lg_auto_taps = lg_auto.take_hidden_taps();
    let lg_full_taps = lg_full.take_hidden_taps();
    assert_eq!(lg_auto_taps.len(), 2);
    assert_eq!(lg_auto_taps[0].first, 192);
    assert_eq!(lg_auto_taps[1].first, 256);
    assert_eq!(lg_full_taps.len(), 5);
    for (l_idx, &layer) in tap_layers.iter().enumerate() {
        let actual_tail = slice_tail_rows(&lg_auto_taps, prompt_lg.len(), keep, l_idx);
        let expected_tail = slice_tail_rows(&lg_full_taps, prompt_lg.len(), keep, l_idx);
        assert_logits_bit_exact(
            &actual_tail,
            &expected_tail,
            &format!("Fix F Part 2 layer-grouped tail tap layer {layer}"),
        );
    }

    let mut ctx_lg_auto = DFlash2ContextCache::new(&draft.config);
    let mut ctx_lg_full = DFlash2ContextCache::new(&draft.config);
    decoder::follow_history(&draft, &mut ctx_lg_auto, &lg_auto_taps, &prompt_lg).unwrap();
    decoder::follow_history(&draft, &mut ctx_lg_full, &lg_full_taps, &prompt_lg).unwrap();
    for (idx, (av, fv)) in ctx_lg_auto
        .window_views()
        .iter()
        .zip(ctx_lg_full.window_views().iter())
        .enumerate()
    {
        let (ak, av_arr) = av.as_ref().expect("Fix F Part 2 auto context view");
        let (fk, fv_arr) = fv.as_ref().expect("Fix F Part 2 full context view");
        assert_logits_bit_exact(ak, fk, &format!("Fix F Part 2 context K layer {idx}"));
        assert_logits_bit_exact(
            av_arr,
            fv_arr,
            &format!("Fix F Part 2 context V layer {idx}"),
        );
    }
}

/// Regression test for Fix G: `pre_evict_headroom()` returns `0` for
/// `hot_slots < 2048`, `32` for `hot_slots == 2048`, and caps at `64` for
/// `hot_slots >= 4096` (observed via both `begin_async_prefetch_wave` headroom
/// top-up and `exit_layer_prefill_and_warm` post-warmup free slots).
#[test]
fn ssd_kv_pre_evict_headroom_bounds() {
    use mlx_core::models::qwen4_exp::ssd_kv::SSD_KV_MIN_HOT_SLOTS_PER_LAYER;

    if !mlx_core::accelerator::host_has_metal() {
        return;
    }
    const _: () = assert!(SSD_KV_MIN_HOT_SLOTS_PER_LAYER == 2_048);

    // Part 1: Observe exact `pre_evict_headroom()` across boundary regimes via
    // an all-hit `begin_async_prefetch_wave(..., min_write_headroom = 0)` on a
    // full 1-layer pool (`free_slots` rises from 0 -> `pre_evict_headroom()`).
    for (hot_slots, expected_headroom) in [
        (SSD_KV_MIN_HOT_SLOTS_PER_LAYER - 1, 0usize),
        (SSD_KV_MIN_HOT_SLOTS_PER_LAYER, 32),
        (4_096, 64),
        (6_144, 64),
    ] {
        let total_tokens = (hot_slots as usize) * SSD_KV_PAGE_TOKENS;
        let mut pool = SsdKvPool::new(1, hot_slots, total_tokens as u32).unwrap();
        pool.prepare_write_blocks(0, 0, total_tokens).unwrap();
        assert_eq!(
            pool.layer_free_slots_len_for_test(0),
            0,
            "hot_slots={hot_slots}: pool must start with 0 free slots before wave"
        );

        let reqs: [(usize, &[u32]); 1] = [(0, &[0])];
        let mut wave = pool
            .begin_async_prefetch_wave(total_tokens, &reqs, hot_slots as usize, None, 0)
            .unwrap();
        assert_eq!(
            pool.finish_async_prefetch_wave_layer(&mut wave, 0).unwrap(),
            Some(0)
        );
        pool.finish_async_prefetch_wave(wave).unwrap();
        assert_eq!(
            pool.layer_free_slots_len_for_test(0),
            expected_headroom,
            "hot_slots={hot_slots}: begin_async_prefetch_wave headroom top-up must leave {expected_headroom} free slots"
        );
        pool.drain_writer_for_test().unwrap();
    }

    // Part 2: Observe exact `pre_evict_headroom()` via `exit_layer_prefill_and_warm`
    // post-warmup free slots across `< 2048` (`0`), `== 2048` (`32`), and `>= 4096` (`64`).
    for (hot_slots, prompt_blocks, expected_headroom) in [
        (8u32, 12usize, 0usize),
        (SSD_KV_MIN_HOT_SLOTS_PER_LAYER, 2_049, 32),
        (4_096, 4_097, 64),
    ] {
        let prompt_tokens = prompt_blocks * SSD_KV_PAGE_TOKENS;
        let max_tokens = ((prompt_blocks + 8) * SSD_KV_PAGE_TOKENS) as u32;
        let mut pool = SsdKvPool::new(2, hot_slots, max_tokens).unwrap();
        assert_eq!(
            pool.enter_layer_prefill(prompt_tokens).unwrap(),
            Some(1),
            "hot_slots={hot_slots}: expected width=1 layer prefill for {prompt_blocks} blocks"
        );
        let prompt_toks = vec![1u32; prompt_tokens];
        pool.record_tokens(&prompt_toks).unwrap();
        pool.flush_layer_prefill_group(0, 1, prompt_blocks, None)
            .unwrap();
        pool.flush_layer_prefill_group(1, 2, prompt_blocks, None)
            .unwrap();
        pool.exit_layer_prefill_and_warm(prompt_blocks, None)
            .unwrap();

        for layer in 0..2 {
            assert_eq!(
                pool.layer_free_slots_len_for_test(layer),
                expected_headroom,
                "hot_slots={hot_slots} layer={layer}: exit_layer_prefill_and_warm must leave {expected_headroom} free slots"
            );
        }
    }
}

/// Regression test for Codex Round 4 Finding #1: after migrating a short prefix
/// from in-RAM `LayerKVPool` into an `SsdKvPool` with ample hot slots, the
/// migrated blocks start cold (`evicted_any == true`). Once a dense
/// `DraftStepper::verify` faults every prefix block into hot slots and commits
/// a full accept (`commit(4, 4)` without calling `rollback_to_len`),
/// `refresh_evicted_any_for_len` must clear `has_cold_blocks` on every QSA
/// layer so the next dense `DraftStepper::verify` stays on the zero-sync hot
/// path while matching the in-RAM reference bit-exact.
#[test]
fn ssd_kv_migrated_hot_prefix_full_accept_clears_cold_path() {
    use mlx_core::engine::backend::DsparkStepper;
    use mlx_core::models::qwen3_5::dflash2::DFlash2ContextCache;

    if !metal_ssd_kv_available() {
        return;
    }

    // Part 1: Direct unit check of all 3 branches of `refresh_evicted_any_for_len`
    // (O(1) fast-out when `mapped < keep_blocks`, exact scan preserving `true`
    // when `mapped >= keep_blocks` with a cold hole, and clearing `evicted_any`
    // once `0..keep_blocks` are all resident).
    {
        let mut pool = SsdKvPool::new(1, 4, 32).unwrap();
        pool.set_evict_policy_lru_for_test(true);
        let init_tokens = vec![1u32; 6 * SSD_KV_PAGE_TOKENS];
        pool.record_tokens(&init_tokens).unwrap();
        for b in 0..6u32 {
            let pos = (b as usize) * SSD_KV_PAGE_TOKENS;
            let tok_slot = pool.prepare_write_single(0, pos).unwrap();
            let slot = (tok_slot / (SSD_KV_PAGE_TOKENS as i32)) as u32;
            let rec = make_tagged_record(0, b, 91);
            // SAFETY: Single-threaded test with exclusive pool ownership and no GPU work in flight.
            unsafe {
                pool.planes_for_test().write_kv_slot(0, slot, &rec).unwrap();
            }
        }
        pool.drain_writer_for_test().unwrap();
        assert!(pool.has_cold_blocks(0));

        // 24 tokens => keep_blocks = 6 > mapped = 4 -> O(1) fast-out stays true.
        pool.refresh_evicted_any_for_len(6 * SSD_KV_PAGE_TOKENS);
        assert!(
            pool.has_cold_blocks(0),
            "O(1) fast-out must keep evicted_any == true when mapped < keep_blocks"
        );

        // 16 tokens => keep_blocks = 4 <= mapped = 4, but blocks 0..2 are cold -> exact scan stays true.
        pool.refresh_evicted_any_for_len(4 * SSD_KV_PAGE_TOKENS);
        assert!(
            pool.has_cold_blocks(0),
            "exact scan must keep evicted_any == true when any block in 0..keep_blocks is cold"
        );

        // Fault blocks 0..4 into all 4 hot slots; `evicted_any` is still latched until refreshed.
        pool.ensure_blocks_resident_and_build_table(0, &[0, 1, 2, 3], 6)
            .unwrap();
        assert!(pool.has_cold_blocks(0));
        pool.refresh_evicted_any_for_len(4 * SSD_KV_PAGE_TOKENS);
        assert!(
            !pool.has_cold_blocks(0),
            "refresh_evicted_any_for_len must clear evicted_any once 0..keep_blocks are all resident"
        );
    }

    // Part 2: End-to-end `LayerKVPool` -> `SsdKvPool` migration + dense `DraftStepper`
    // verify/full-accept cycle. On `metal_qsa_int8_fixture()`, `topk = 32 / 4 = 8` blocks
    // (32 tokens), so 24 prompt tokens (6 blocks) + Verify 1 (4 tokens -> 7 blocks)
    // + Verify 2 (4 tokens -> 8 blocks) both run dense QSA attention (`nb <= topk`).
    let (dir, c) = metal_qsa_int8_fixture();
    let draft = synthetic_ssd_kv_draft(c);
    let prompt = varied_tokens(24, 0x4142_5152_6162_7172, c.vocab_size);
    let verify1 = varied_tokens(4, 0x1357_2468_AAAA_BBBB, c.vocab_size);
    let verify2 = varied_tokens(4, 0x9BDF_0ACE_CCCC_DDDD, c.vocab_size);
    let ar_tokens = varied_tokens(4, 0x2468_1357_EEEE_FFFF, c.vocab_size);

    let mut reference = new_in_ram_decoder(dir, c, 16);
    let mut candidate = new_in_ram_decoder(dir, c, 16);
    reference.draft_taps_on(&draft).unwrap();
    candidate.draft_taps_on(&draft).unwrap();

    reference.prefill_chunk(&prompt, None, false).unwrap();
    candidate.prefill_chunk(&prompt, None, false).unwrap();

    // Migrate `candidate` from `LayerKVPool` to `SsdKvPool` with 64 hot slots
    // (256 hot tokens, easily holding the entire 24-token migrated prefix + verifies).
    {
        let adapter = candidate.paged.as_mut().unwrap();
        adapter.eval_pending_pool_writes().unwrap();
    }
    mlx_core::array::synchronize();
    let staging = {
        let adapter = candidate.paged.as_ref().unwrap();
        let page_ids = adapter.block_table_for(1).unwrap().block_ids();
        // SAFETY: All prior GPU writes to `candidate.paged` completed above and
        // no concurrent GPU or host thread accesses the pool during staging.
        unsafe {
            SsdKvStaging::extract_from_paged(
                adapter.layer_kv_pool(),
                &page_ids,
                candidate.history.len(),
                1024,
            )
        }
        .unwrap()
    };
    let preflight = SsdKvPreflight::from_staging(staging).unwrap();
    candidate.paged = None;
    mlx_core::array::clear_cache();
    let (mut ssd_kv, hydration) =
        SsdKvPool::allocate_from_preflight(preflight, 64, candidate.history.clone()).unwrap();
    if let Some(hydration) = hydration {
        ssd_kv.hydrate_from_staging(hydration).unwrap();
    }
    assert!(
        ssd_kv.has_cold_blocks(0) && ssd_kv.has_cold_blocks(1),
        "migrated prefix blocks must start cold before first verify"
    );
    candidate.ssd_kv = Some(ssd_kv);

    let mut ref_ctx = DFlash2ContextCache::new(&draft.config);
    let mut cand_ctx = DFlash2ContextCache::new(&draft.config);
    {
        let mut ref_stepper =
            decoder::DraftStepper::new(&mut reference, &draft, &mut ref_ctx, 4).unwrap();
        let mut cand_stepper =
            decoder::DraftStepper::new(&mut candidate, &draft, &mut cand_ctx, 4).unwrap();

        // Verify 1 (dense, pos 24..28): faults all 6 migrated cold blocks into hot slots.
        let (syncs_before_v1, reads_before_v1, rollbacks_before) = {
            let ssd = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
            (
                ssd.stats().gpu_syncs,
                ssd.stats().ssd_reads,
                ssd.stats().rollback_calls,
            )
        };
        let ref_out1 = ref_stepper.verify(&verify1).unwrap();
        let cand_out1 = cand_stepper.verify(&verify1).unwrap();
        cand_out1.logits.eval();
        for row in 0..4i64 {
            assert_logits_bit_exact(
                &cand_out1.logits.slice_axis(1, row, row + 1).unwrap(),
                &ref_out1.logits.slice_axis(1, row, row + 1).unwrap(),
                &format!("Round 4 Finding #1 Verify 1 row {row}"),
            );
        }
        {
            let ssd = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
            assert!(
                ssd.stats().ssd_reads > reads_before_v1,
                "Verify 1 must fault the migrated cold blocks from SSD"
            );
            assert!(
                ssd.stats().gpu_syncs > syncs_before_v1,
                "Verify 1 cold path must perform per-layer sync before faulting"
            );
            assert_eq!(ssd.stats().evictions, 0);
            assert!(
                ssd.has_cold_blocks(0) && ssd.has_cold_blocks(1),
                "evicted_any remains set before full-accept commit refreshes it"
            );
        }

        // Full accept `commit(4, 4)` skips `rollback_to_len` and refreshes `evicted_any`.
        ref_stepper.commit(4, 4).unwrap();
        cand_stepper.commit(4, 4).unwrap();
        {
            let ssd = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
            assert_eq!(
                ssd.stats().rollback_calls,
                rollbacks_before,
                "full-accept commit(4, 4) must not call rollback_to_len"
            );
            assert!(
                !ssd.has_cold_blocks(0) && !ssd.has_cold_blocks(1),
                "full-accept commit(4, 4) must clear has_cold_blocks on every QSA layer once all blocks are hot"
            );
        }

        // Verify 2 (dense, pos 28..32): every block is resident and `evicted_any == false`,
        // so the verify pass must incur 0 mid-verify `gpu_syncs` and 0 `ssd_reads`!
        let (syncs_before_v2, reads_before_v2) = {
            let ssd = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
            (ssd.stats().gpu_syncs, ssd.stats().ssd_reads)
        };
        let ref_out2 = ref_stepper.verify(&verify2).unwrap();
        let cand_out2 = cand_stepper.verify(&verify2).unwrap();
        cand_out2.logits.eval();
        {
            let ssd = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
            assert_eq!(
                ssd.stats().gpu_syncs,
                syncs_before_v2,
                "Verify 2 on fully resident hot KV must incur 0 mid-verify gpu_syncs"
            );
            assert_eq!(
                ssd.stats().ssd_reads,
                reads_before_v2,
                "Verify 2 on fully resident hot KV must incur 0 ssd_reads"
            );
            assert_eq!(ssd.stats().evictions, 0);
        }
        for row in 0..4i64 {
            assert_logits_bit_exact(
                &cand_out2.logits.slice_axis(1, row, row + 1).unwrap(),
                &ref_out2.logits.slice_axis(1, row, row + 1).unwrap(),
                &format!("Round 4 Finding #1 Verify 2 row {row}"),
            );
        }
        ref_stepper.commit(4, 4).unwrap();
        cand_stepper.commit(4, 4).unwrap();
        {
            let ssd = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
            assert_eq!(ssd.stats().rollback_calls, rollbacks_before);
            assert!(!ssd.has_cold_blocks(0) && !ssd.has_cold_blocks(1));
        }
    }

    for (step_idx, &tok) in ar_tokens.iter().enumerate() {
        let rl = reference.step(tok).unwrap();
        let cl = candidate.step(tok).unwrap();
        assert_logits_bit_exact(
            &cl,
            &rl,
            &format!("Round 4 Finding #1 post-commit AR step {step_idx}"),
        );
    }
}

/// Regression test for Codex Round 4 Finding #2: when `DraftStepper::commit`
/// enters `commit_verified_states` with unevaluated (`!is_available()`) verify
/// `logits`, the first commit GPU barrier must route through
/// `SsdKvPool::sync_all_layers_for_commit` so:
/// 1) On success, it performs ONE checked multi-stream sync and marks every
///    layer quiescent (0 redundant syncs in the later full-accept/rollback path).
/// 2) On failure, it latches `gpu_fault` on `SsdKvPool` (without incrementing
///    `gpu_syncs` or clearing `gpu_busy`) so subsequent `prepare_write_blocks`,
///    `begin_async_prefetch_wave`, and `rollback_to_len` all fail closed even
///    after Metal clears its stream error until `pool.reset()` completes.
#[test]
fn ssd_kv_first_commit_barrier_failure_on_lazy_logits_poisons_pool() {
    use mlx_core::engine::backend::DsparkStepper;
    use mlx_core::models::qwen3_5::dflash2::DFlash2ContextCache;

    if !metal_ssd_kv_available() {
        return;
    }

    let (dir, c) = metal_qsa_int8_fixture();
    let draft = synthetic_ssd_kv_draft(c);
    let prompt = varied_tokens(192, 0xD1D2_E1E2_F1F2_0102, c.vocab_size);
    let verify1 = varied_tokens(4, 0x1234_5678_9ABC_DEF0, c.vocab_size);
    let verify2 = varied_tokens(4, 0x0FED_CBA9_8765_4321, c.vocab_size);

    let mut reference = new_in_ram_decoder(dir, c, 16);
    let mut candidate = new_ssd_kv_decoder(dir, c, 36, 1024);
    reference.draft_taps_on(&draft).unwrap();
    candidate.draft_taps_on(&draft).unwrap();

    for chunk in prompt.chunks(64) {
        reference.prefill_chunk(chunk, None, false).unwrap();
        candidate.prefill_chunk(chunk, None, false).unwrap();
    }

    let lazy_seed = MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
    let mut ref_ctx = DFlash2ContextCache::new(&draft.config);
    let mut cand_ctx = DFlash2ContextCache::new(&draft.config);

    let (syncs_before_fault, evictions_before, ssd_writes_before, ssd_write_blocks_before) = {
        let mut ref_stepper =
            decoder::DraftStepper::new(&mut reference, &draft, &mut ref_ctx, 4).unwrap();
        let mut cand_stepper =
            decoder::DraftStepper::new(&mut candidate, &draft, &mut cand_ctx, 4).unwrap();

        // Part 1: Non-faulted lazy-logits full-accept commit runs exactly ONE
        // GPU sync inside `sync_all_layers_for_commit` and 0 redundant syncs in
        // `ensure_all_layers_gpu_quiescent_checked`.
        let ref_out1 = ref_stepper.verify(&verify1).unwrap();
        let cand_out1 = cand_stepper.verify(&verify1).unwrap();
        for row in 0..4i64 {
            assert_logits_bit_exact(
                &cand_out1.logits.slice_axis(1, row, row + 1).unwrap(),
                &ref_out1.logits.slice_axis(1, row, row + 1).unwrap(),
                &format!("Round 4 Finding #2 Verify 1 row {row}"),
            );
        }
        let lazy_logits1 = lazy_seed.add(&lazy_seed).unwrap();
        assert!(
            !lazy_logits1.is_available(),
            "lazy logits must be unevaluated to exercise the first commit barrier"
        );
        cand_stepper.set_verified_logits_lazy_for_test(lazy_logits1);

        let (syncs_before_ok, rollbacks_before_ok) = {
            let ssd = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
            assert!(
                ssd.layer_gpu_busy_for_test(1),
                "verify must leave final QSA layer gpu_busy before commit"
            );
            (ssd.stats().gpu_syncs, ssd.stats().rollback_calls)
        };
        ref_stepper.commit(4, 4).unwrap();
        cand_stepper.commit(4, 4).unwrap();
        {
            let ssd = cand_stepper.decoder().ssd_kv.as_ref().unwrap();
            assert_eq!(
                ssd.stats().gpu_syncs,
                syncs_before_ok + 1,
                "lazy-logits commit must run exactly 1 GPU sync via sync_all_layers_for_commit (0 redundant syncs later)"
            );
            assert_eq!(ssd.stats().rollback_calls, rollbacks_before_ok);
            assert!(
                !ssd.layer_gpu_busy_for_test(0) && !ssd.layer_gpu_busy_for_test(1),
                "sync_all_layers_for_commit must clear gpu_busy on every QSA layer"
            );
            assert!(!ssd.is_gpu_faulted_for_test());
        }

        // Part 2: Faulted first commit barrier on lazy logits must return Err
        // and latch `gpu_fault` on `SsdKvPool` without clearing `gpu_busy`.
        let _cand_out2 = cand_stepper.verify(&verify2).unwrap();
        let lazy_logits2 = lazy_seed.add(&lazy_seed).unwrap();
        assert!(
            !lazy_logits2.is_available(),
            "lazy logits must be unevaluated to exercise the faulted first commit barrier"
        );
        cand_stepper.set_verified_logits_lazy_for_test(lazy_logits2);

        let (syncs_before_fault, evictions_before, ssd_writes_before, ssd_write_blocks_before) = {
            let ssd = cand_stepper.decoder_mut().ssd_kv.as_mut().unwrap();
            assert!(
                ssd.layer_gpu_busy_for_test(1),
                "Verify 2 must leave final QSA layer gpu_busy before faulted commit"
            );
            ssd.inject_next_commit_sync_error_for_test("injected first commit barrier fault");
            (
                ssd.stats().gpu_syncs,
                ssd.stats().evictions,
                ssd.stats().ssd_writes,
                ssd.stats().ssd_write_blocks,
            )
        };

        let err = cand_stepper
            .commit(4, 4)
            .expect_err("injected first commit barrier fault must fail DraftStepper::commit");
        assert!(
            err.to_string()
                .contains("injected first commit barrier fault"),
            "unexpected commit error: {err}"
        );
        (
            syncs_before_fault,
            evictions_before,
            ssd_writes_before,
            ssd_write_blocks_before,
        )
    };

    let ssd = candidate.ssd_kv.as_mut().unwrap();
    assert!(
        ssd.is_gpu_faulted_for_test(),
        "failed first commit barrier on lazy logits must poison SsdKvPool"
    );
    assert_eq!(
        ssd.stats().gpu_syncs,
        syncs_before_fault,
        "failed first commit barrier must not increment gpu_syncs"
    );
    assert!(
        ssd.layer_gpu_busy_for_test(1),
        "failed first commit barrier must preserve gpu_busy == true on final QSA layer"
    );

    // Simulate Metal clearing its stream error after throwing on the first barrier.
    mlx_core::array::synchronize();

    let total_tokens = ssd.request_tokens().len();
    let total_blocks = total_tokens.div_ceil(SSD_KV_PAGE_TOKENS);

    let err_write = ssd
        .prepare_write_blocks(0, total_tokens, SSD_KV_PAGE_TOKENS)
        .err()
        .expect("prepare_write_blocks must fail closed while pool is poisoned");
    assert!(
        err_write
            .to_string()
            .contains("injected first commit barrier fault"),
        "prepare_write_blocks must report latched fault reason: {err_write}"
    );

    let wave_blocks = [0u32, 1u32];
    let wave_reqs: [(usize, &[u32]); 1] = [(0, &wave_blocks)];
    let err_wave = ssd
        .begin_async_prefetch_wave(
            total_tokens,
            &wave_reqs,
            total_blocks,
            Some((total_tokens, SSD_KV_PAGE_TOKENS)),
            0,
        )
        .err()
        .expect("begin_async_prefetch_wave must fail closed while pool is poisoned");
    assert!(
        err_wave
            .to_string()
            .contains("injected first commit barrier fault"),
        "begin_async_prefetch_wave must report latched fault reason: {err_wave}"
    );

    let err_rb = ssd
        .rollback_to_len(prompt.len())
        .expect_err("rollback_to_len must fail closed while pool is poisoned");
    assert!(
        err_rb
            .to_string()
            .contains("injected first commit barrier fault"),
        "rollback_to_len must report latched fault reason: {err_rb}"
    );

    assert_eq!(
        ssd.stats().gpu_syncs,
        syncs_before_fault,
        "poisoned retries must fail closed before running additional GPU syncs"
    );
    assert_eq!(
        ssd.stats().evictions,
        evictions_before,
        "poisoned retries must evict 0 dirty slots"
    );
    assert_eq!(
        ssd.stats().ssd_writes,
        ssd_writes_before,
        "poisoned retries must issue 0 swap writes"
    );
    assert_eq!(
        ssd.stats().ssd_write_blocks,
        ssd_write_blocks_before,
        "poisoned retries must spill 0 dirty blocks to swap"
    );

    // Full `reset()` clears the latched GPU fault and restores normal operation.
    ssd.reset()
        .expect("pool.reset() must recover from first commit barrier fault");
    assert!(!ssd.is_gpu_faulted_for_test());
    assert!(!ssd.layer_gpu_busy_for_test(0) && !ssd.layer_gpu_busy_for_test(1));
    let (_bt, slots) = ssd
        .prepare_write_blocks(0, 0, SSD_KV_PAGE_TOKENS)
        .expect("prepare_write_blocks must succeed cleanly after pool.reset()");
    assert_eq!(slots.len(), SSD_KV_PAGE_TOKENS);
}

/// Regression test for Codex Round 5 Finding #2: a successful `abort_layer_prefill`
/// drains GPU streams, restores and zeroes normal planes, and resets all layer
/// metadata, so it must clear any latched `gpu_fault` and allow a fresh
/// layer-grouped prefill on the same decoder without requiring an extra `reset()`.
#[cfg(target_os = "macos")]
#[test]
fn ssd_kv_layer_prefill_abort_clears_latched_gpu_fault_for_fresh_prefill() {
    let (dir, c) = metal_qsa_int8_fixture();
    let prompt = varied_tokens(128, 0xA1B2_C3D4_E5F6_0718, c.vocab_size);
    let mut reference = new_in_ram_decoder(dir, c, 16);
    let mut candidate = new_ssd_kv_decoder(dir, c, 24, 1024);

    // Enter layer-grouped prefill, latch a GPU sync fault, and confirm
    // layer-prefill operations fail closed while poisoned.
    {
        let ssd = candidate.ssd_kv.as_mut().unwrap();
        let width = ssd
            .enter_layer_prefill(prompt.len())
            .expect("enter_layer_prefill")
            .expect("enter_layer_prefill width");
        assert!(width >= 1);
        ssd.record_tokens(&prompt).expect("record_tokens");
        let (k, v, ks, vs) = ssd.kv_pool_arrays(0).expect("kv_pool_arrays");
        ssd.commit_kv_write(0, k, v, ks, vs);
        ssd.mark_pending_gpu_writes_submitted();
        let err = ssd
            .confirm_submitted_gpu_completed_with_injected_sync_error_for_test(
                "injected layer-prefill flush GPU fault",
            )
            .expect_err("injected GPU fault must fail closed");
        assert!(
            err.to_string()
                .contains("injected layer-prefill flush GPU fault")
        );
        assert!(ssd.is_gpu_faulted_for_test());
        assert!(
            ssd.flush_layer_prefill_group(
                0,
                width,
                prompt.len().div_ceil(SSD_KV_PAGE_TOKENS),
                None,
            )
            .is_err(),
            "flush_layer_prefill_group must fail closed while gpu_fault is latched"
        );

        // Clean abort drains GPU streams, restores & zeroes normal planes,
        // resets metadata, and must clear `gpu_fault`.
        ssd.abort_layer_prefill()
            .expect("abort_layer_prefill must recover cleanly");
        assert!(
            !ssd.is_gpu_faulted_for_test(),
            "successful abort_layer_prefill must clear latched gpu_fault"
        );
    }

    // Mirror `try_prefill_ssd_kv_layer_grouped`'s error cleanup (`abort_layer_prefill`
    // followed by `Decoder::reset()` without an extra `ssd_kv.reset()`), then run
    // a fresh layer-grouped prefill and verify bit-exact parity against pure RAM.
    candidate.reset();
    let ref_logits = reference.prefill_prompt(&prompt).unwrap();
    let cand_logits = candidate
        .prefill_ssd_kv_layer_grouped(&prompt, true)
        .expect("fresh layer-grouped prefill must run after successful abort_layer_prefill");
    assert_logits_bit_exact(
        &cand_logits,
        &ref_logits,
        "Round 5 Finding #2 fresh layer-grouped prefill after abort_layer_prefill",
    );
}

/// Regression test for reverse-direction cross-stream fallback (`base -> Stream::generation()`):
/// on a fresh thread where `BASE_GPU_STREAM` has never been cached, submitting
/// work on the base GPU stream without pre-synchronizing and then entering
/// `begin_async_prefetch_wave`, `ensure_all_layers_gpu_quiescent_checked` (even
/// after `discard_pending_gpu_writes`), or `flush_layer_prefill_group` from
/// `Stream::generation()` must explicitly synchronize and error-check the
/// recorded base stream before clearing `gpu_busy` or spilling dirty slots.
#[cfg(target_os = "macos")]
#[test]
fn ssd_kv_reverse_cross_stream_checks_recorded_base_stream_without_pre_sync() {
    use mlx_core::stream::StreamContext;

    if !metal_ssd_kv_available() {
        return;
    }

    // Run each sub-case on a fresh OS thread so thread-local `BASE_GPU_STREAM`
    // is guaranteed to be `None` when entering `StreamContext::new(Stream::generation())`.
    std::thread::spawn(|| {
        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 2;
        const MAX_TOKENS: u32 = 16;

        let base_stream = Stream::default(DeviceType::Gpu);
        let gen_stream = Stream::generation();
        assert_ne!(
            base_stream.inner.index, gen_stream.inner.index,
            "Metal host must provide a distinct Stream::generation()"
        );

        let seed = MxArray::from_float32(&[1.0f32, 2.0, 3.0, 4.0], &[4]).unwrap();
        seed.eval();

        // Sub-case A: Base-stream write (no pre-sync) -> switch to generation stream ->
        // `begin_async_prefetch_wave` eviction must check `base_stream`, latch `gpu_fault`,
        // leave `gpu_busy == true`, and spill zero dirty slots.
        let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
        let tokens = vec![1u32; 3 * SSD_KV_PAGE_TOKENS];
        pool.record_tokens(&tokens).unwrap();
        let (_bt, _sm) = pool
            .prepare_write_blocks(0, 0, 2 * SSD_KV_PAGE_TOKENS)
            .unwrap();
        let w = seed.add(&seed).unwrap();
        MxArray::async_eval_arrays(&[&w]);
        pool.commit_kv_write(0, w.clone(), w.clone(), w.clone(), w.clone());
        pool.mark_pending_gpu_writes_submitted();
        pool.inject_stream_sync_error_for_test(
            base_stream.inner.index,
            "simulated Metal base-stream fault during eviction",
        );

        {
            let _ctx = StreamContext::new(gen_stream);
            let err = match pool.begin_async_prefetch_wave(
                2 * SSD_KV_PAGE_TOKENS,
                &[(0, &[])],
                3,
                Some((2 * SSD_KV_PAGE_TOKENS, SSD_KV_PAGE_TOKENS)),
                0,
            ) {
                Ok(_) => panic!("reverse-stream fallback must check recorded base stream"),
                Err(err) => err,
            };
            assert!(
                err.reason
                    .contains("simulated Metal base-stream fault during eviction"),
                "unexpected error: {}",
                err.reason
            );
        }
        assert!(
            pool.is_gpu_faulted_for_test(),
            "base-stream fault must latch gpu_fault"
        );
        assert!(
            pool.layer_gpu_busy_for_test(0),
            "base-stream fault must preserve gpu_busy"
        );
        assert_eq!(
            pool.layer_on_disk_for_test(0)[0],
            0,
            "dirty slot 0 must not be spilled after failed base-stream check"
        );
        assert_eq!(
            pool.stats().ssd_writes,
            0,
            "no SSD writes may happen after failed base-stream check"
        );
    })
    .join()
    .expect("sub-case A thread panicked");

    // Sub-case B: `discard_pending_gpu_writes` must retain the recorded base stream
    // so a subsequent `ensure_all_layers_gpu_quiescent_checked` from `Stream::generation()`
    // still checks `base_stream` on a fresh thread (`BASE_GPU_STREAM == None`).
    std::thread::spawn(|| {
        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 2;
        const MAX_TOKENS: u32 = 16;

        let base_stream = Stream::default(DeviceType::Gpu);
        let gen_stream = Stream::generation();
        let seed = MxArray::from_float32(&[2.0f32, 3.0, 4.0, 5.0], &[4]).unwrap();
        seed.eval();

        let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
        let w = seed.add(&seed).unwrap();
        MxArray::async_eval_arrays(&[&w]);
        pool.commit_kv_write(0, w.clone(), w.clone(), w.clone(), w.clone());
        pool.discard_pending_gpu_writes();
        pool.inject_stream_sync_error_for_test(
            base_stream.inner.index,
            "simulated base-stream fault after discard",
        );

        {
            let _ctx = StreamContext::new(gen_stream);
            let err = pool
                .ensure_all_layers_gpu_quiescent_checked("test_reverse_after_discard")
                .expect_err("fallback after discard must still check recorded base stream");
            assert!(
                err.reason
                    .contains("simulated base-stream fault after discard"),
                "unexpected error: {}",
                err.reason
            );
        }
        assert!(pool.is_gpu_faulted_for_test());
        assert!(pool.layer_gpu_busy_for_test(0));
    })
    .join()
    .expect("sub-case B thread panicked");

    // Sub-case C: `flush_layer_prefill_group` invoked on `Stream::generation()` after
    // base-stream prefill writes (fresh thread, `BASE_GPU_STREAM == None`) must check
    // the recorded base stream before flushing blocks to swap.
    std::thread::spawn(|| {
        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 2;
        const MAX_TOKENS: u32 = 32;

        let base_stream = Stream::default(DeviceType::Gpu);
        let gen_stream = Stream::generation();
        let seed = MxArray::from_float32(&[3.0f32, 4.0, 5.0, 6.0], &[4]).unwrap();
        seed.eval();

        let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
        let prompt_tokens = 3 * SSD_KV_PAGE_TOKENS;
        let width = pool
            .enter_layer_prefill(prompt_tokens)
            .unwrap()
            .expect("3 blocks > 2 hot slots must enter layer prefill");
        assert!(width >= 1);

        let w = seed.add(&seed).unwrap();
        MxArray::async_eval_arrays(&[&w]);
        pool.commit_kv_write(0, w.clone(), w.clone(), w.clone(), w.clone());
        pool.mark_pending_gpu_writes_submitted();
        pool.inject_stream_sync_error_for_test(
            base_stream.inner.index,
            "simulated base-stream fault in layer prefill flush",
        );

        {
            let _ctx = StreamContext::new(gen_stream);
            let err = pool
                .flush_layer_prefill_group(0, 1, 3, None)
                .expect_err("layer prefill flush must check recorded base stream");
            assert!(
                err.reason
                    .contains("simulated base-stream fault in layer prefill flush"),
                "unexpected error: {}",
                err.reason
            );
        }
        assert!(pool.is_gpu_faulted_for_test());
        assert!(pool.layer_gpu_busy_for_test(0));
        assert_eq!(pool.layer_on_disk_for_test(0)[0], 0);
        assert_eq!(pool.stats().ssd_writes, 0);
    })
    .join()
    .expect("sub-case C thread panicked");

    // Sub-case D: Healthy reverse-stream path (`base` -> `Stream::generation()`,
    // fresh thread, `BASE_GPU_STREAM == None`, no pre-sync) synchronizes `base`
    // cleanly, clears `gpu_busy`, and spills the dirty slot.
    std::thread::spawn(|| {
        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 2;
        const MAX_TOKENS: u32 = 16;

        let gen_stream = Stream::generation();
        let seed = MxArray::from_float32(&[4.0f32, 5.0, 6.0, 7.0], &[4]).unwrap();
        seed.eval();

        let mut pool = SsdKvPool::new(NUM_LAYERS, HOT_SLOTS, MAX_TOKENS).unwrap();
        let tokens = vec![1u32; 3 * SSD_KV_PAGE_TOKENS];
        pool.record_tokens(&tokens).unwrap();
        let (_bt, _sm) = pool
            .prepare_write_blocks(0, 0, 2 * SSD_KV_PAGE_TOKENS)
            .unwrap();
        let w = seed.add(&seed).unwrap();
        MxArray::async_eval_arrays(&[&w]);
        pool.commit_kv_write(0, w.clone(), w.clone(), w.clone(), w.clone());
        pool.mark_pending_gpu_writes_submitted();

        let wave = {
            let _ctx = StreamContext::new(gen_stream);
            pool.begin_async_prefetch_wave(
                2 * SSD_KV_PAGE_TOKENS,
                &[(0, &[])],
                3,
                Some((2 * SSD_KV_PAGE_TOKENS, SSD_KV_PAGE_TOKENS)),
                0,
            )
            .expect("healthy reverse-stream wave must succeed")
        };
        assert!(!pool.is_gpu_faulted_for_test());
        assert!(!pool.layer_gpu_busy_for_test(0));
        pool.finish_async_prefetch_wave(wave).unwrap();
        pool.drain_writer_for_test().unwrap();
        assert!(
            pool.layer_on_disk_for_test(0)[0] != 0 || pool.layer_on_disk_for_test(0)[1] != 0,
            "eviction must spill a dirty slot once base stream sync succeeds"
        );
    })
    .join()
    .expect("sub-case D thread panicked");
}
