use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use half::bf16;
use mlx_core::array::{DType, MxArray};
use mlx_core::models::qwen4_exp::config::Config;
use mlx_core::models::qwen4_exp::decoder::{Decoder, SsdKvPrefetchMode};
use mlx_core::models::qwen4_exp::weights::{Encoding, QWEN4_INDEX_OVERLAY_QSA_LAYERS, Store};
use mlx_core::models::qwen4_exp::{
    Qwen4ExpLoadOptions, Qwen4ExpModel, attach_index_overlay_from_options,
    resolve_index_overlay_path_with_env,
};
use mlx_core::utils::gguf::{GgufMetaValue, GgufTensorType};
use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const QK_ROWS: usize = 640;
const QK_Q_ROWS: usize = 512;
const QK_K_ROWS: usize = 128;
const QK_COLS: usize = 2048;
const UP_ROWS: usize = 8192;
const UP_COLS: usize = 256;
const QK_BYTES: usize = QK_ROWS * QK_COLS * 2;
const UP_BYTES: usize = UP_ROWS * UP_COLS * 2;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{label}-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn join(&self, name: impl AsRef<Path>) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn qwen4_35b_config() -> Config {
    Config::parse(&json!({
        "model_type": "qwen4_exp",
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 1024,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 65536,
        "full_attention_interval": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 16,
        "ple_layer_ids": [1, 2],
        "ple_embed_dim": 256,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 1009,
        "split_ngram_parts": 1,
        "eos_token_id": 1,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25
        }
    }))
    .unwrap()
}

fn qk_q_sentinel(layer: usize) -> f32 {
    bf16::from_f32(layer as f32 + 0.25).to_f32()
}

fn qk_k_sentinel(layer: usize) -> f32 {
    bf16::from_f32(-(layer as f32) - 0.5).to_f32()
}

fn up_sentinel(layer: usize) -> f32 {
    bf16::from_f32(layer as f32 + 100.5).to_f32()
}

fn put_bf16_row(buf: &mut [u8], row: usize, cols: usize, val: f32) {
    let bits = bf16::from_f32(val).to_le_bytes();
    let base = row * cols * 2;
    for c in 0..cols {
        buf[base + c * 2] = bits[0];
        buf[base + c * 2 + 1] = bits[1];
    }
}

fn write_safetensors_raw(path: &Path, header_bytes: &[u8], payload: &[u8]) {
    let mut f = File::create(path).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(header_bytes).unwrap();
    f.write_all(payload).unwrap();
}

/// Build a valid full 65 MiB `qwen4-index.safetensors` file and return
/// `(data_base, per_layer_offsets: BTreeMap<usize, (u64, u64)>)`.
/// `leading_pad_bytes` optionally adds padding before the first tensor inside
/// the data section (e.g. `1` forces odd tensor offsets so 256 KiB streaming
/// chunk boundaries split 2-byte BF16 words across consecutive `read()` calls).
fn write_valid_overlay_with_pad(
    path: &Path,
    odd_header: bool,
    leading_pad_bytes: usize,
    extra_perturbation: Option<(usize, f32)>,
) -> (u64, BTreeMap<usize, (u64, u64)>) {
    let mut header = Map::new();
    header.insert(
        "__metadata__".to_owned(),
        json!({
            "scope": "qsa",
            "shared": "residual",
            "lead": "3"
        }),
    );

    let mut offset = leading_pad_bytes;
    let mut rel_offsets = BTreeMap::new();
    for layer in QWEN4_INDEX_OVERLAY_QSA_LAYERS {
        let qk_name = format!("layers.{layer}.self_attn.indexer.index_qk_proj.weight");
        let qk_start = offset;
        let qk_end = qk_start + QK_BYTES;
        header.insert(
            qk_name,
            json!({
                "dtype": "BF16",
                "shape": [QK_ROWS, QK_COLS],
                "data_offsets": [qk_start as u64, qk_end as u64]
            }),
        );
        offset = qk_end;

        let up_name = format!("layers.{layer}.attn_hyper_connection.input_mix_weight_up.weight");
        let up_start = offset;
        let up_end = up_start + UP_BYTES;
        header.insert(
            up_name,
            json!({
                "dtype": "BF16",
                "shape": [UP_ROWS, UP_COLS],
                "data_offsets": [up_start as u64, up_end as u64]
            }),
        );
        offset = up_end;

        rel_offsets.insert(layer, (qk_start as u64, up_start as u64));
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    if odd_header {
        if header_bytes.len().is_multiple_of(2) {
            header_bytes.push(b' ');
        }
    } else {
        while !header_bytes.len().is_multiple_of(8) {
            header_bytes.push(b' ');
        }
    }
    let data_base = 8 + header_bytes.len() as u64;

    let mut f = File::create(path).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&header_bytes).unwrap();
    if leading_pad_bytes > 0 {
        f.write_all(&vec![0u8; leading_pad_bytes]).unwrap();
    }

    let mut qk_buf = vec![0u8; QK_BYTES];
    let mut up_buf = vec![0u8; UP_BYTES];
    let mut abs_offsets = BTreeMap::new();
    for layer in QWEN4_INDEX_OVERLAY_QSA_LAYERS {
        qk_buf.fill(0);
        let q_val = match extra_perturbation {
            Some((target_layer, v)) if target_layer == layer => v,
            _ => qk_q_sentinel(layer),
        };
        put_bf16_row(&mut qk_buf, 0, QK_COLS, q_val);
        put_bf16_row(&mut qk_buf, QK_Q_ROWS - 1, QK_COLS, q_val + 0.5);
        put_bf16_row(&mut qk_buf, QK_Q_ROWS, QK_COLS, qk_k_sentinel(layer));
        f.write_all(&qk_buf).unwrap();

        up_buf.fill(0);
        put_bf16_row(&mut up_buf, 0, UP_COLS, up_sentinel(layer));
        put_bf16_row(&mut up_buf, UP_ROWS - 1, UP_COLS, up_sentinel(layer) + 1.0);
        f.write_all(&up_buf).unwrap();

        let (qk_rel, up_rel) = rel_offsets[&layer];
        abs_offsets.insert(layer, (data_base + qk_rel, data_base + up_rel));
    }

    (data_base, abs_offsets)
}

fn write_valid_overlay(
    path: &Path,
    odd_header: bool,
    extra_perturbation: Option<(usize, f32)>,
) -> (u64, BTreeMap<usize, (u64, u64)>) {
    write_valid_overlay_with_pad(path, odd_header, 0, extra_perturbation)
}

fn sha256_file_hex(path: &Path) -> String {
    let bytes = fs::read(path).unwrap();
    let digest = Sha256::digest(&bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn make_q8_0_matrix(rows: usize, cols: usize, scale: f32, code: i8) -> Vec<u8> {
    assert!(cols.is_multiple_of(32));
    let blocks_per_row = cols / 32;
    let total_blocks = rows * blocks_per_row;
    let d_bytes = half::f16::from_f32(scale).to_le_bytes();
    let mut block = [0u8; 34];
    block[0] = d_bytes[0];
    block[1] = d_bytes[1];
    block[2..].fill(code as u8);
    let mut out = Vec::with_capacity(total_blocks * 34);
    for _ in 0..total_blocks {
        out.extend_from_slice(&block);
    }
    out
}

fn write_gguf_qsa_checkpoint(path: &Path, omit_key: Option<&str>) {
    let mut owned: Vec<(String, Vec<u64>, GgufTensorType, Vec<u8>)> = Vec::new();
    let q_bytes = make_q8_0_matrix(QK_Q_ROWS, QK_COLS, 0.25, 2);
    let k_bytes = make_q8_0_matrix(QK_K_ROWS, QK_COLS, 0.5, 3);
    let up_bytes = make_q8_0_matrix(UP_ROWS, UP_COLS, 0.25, -2);

    for layer in QWEN4_INDEX_OVERLAY_QSA_LAYERS {
        let q_name = format!("blk.{layer}.indexer.q_proj.weight");
        if omit_key != Some(q_name.as_str()) {
            owned.push((
                q_name,
                vec![QK_COLS as u64, QK_Q_ROWS as u64],
                GgufTensorType::Q8_0,
                q_bytes.clone(),
            ));
        }
        let k_name = format!("blk.{layer}.indexer.k_proj.weight");
        if omit_key != Some(k_name.as_str()) {
            owned.push((
                k_name,
                vec![QK_COLS as u64, QK_K_ROWS as u64],
                GgufTensorType::Q8_0,
                k_bytes.clone(),
            ));
        }
        let up_name = format!("blk.{layer}.hc_attn_up.weight");
        if omit_key != Some(up_name.as_str()) {
            owned.push((
                up_name,
                vec![UP_COLS as u64, UP_ROWS as u64],
                GgufTensorType::Q8_0,
                up_bytes.clone(),
            ));
        }
    }

    let tensor_refs: Vec<(&str, &[u64], GgufTensorType, &[u8])> = owned
        .iter()
        .map(|(n, dims, ty, data)| (n.as_str(), dims.as_slice(), *ty, data.as_slice()))
        .collect();
    let gguf = build_minimal_gguf(
        &[(
            "general.architecture",
            GgufMetaValue::String("qwen4exp".into()),
        )],
        &tensor_refs,
    );
    fs::write(path, gguf).unwrap();
}

enum SafeIndexerLayout {
    Fused,
    Split,
    AmbiguousBoth,
}

fn write_safe_qsa_checkpoint(dir: &Path, with_model_prefix: bool, layout: SafeIndexerLayout) {
    fs::create_dir_all(dir).unwrap();
    let prefix = if with_model_prefix { "model." } else { "" };

    let mut header = Map::new();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    let mut offset = 0usize;

    let mut add_bf16 = |name: String, shape: [usize; 2], fill_val: f32| {
        let bytes = shape[0] * shape[1] * 2;
        let mut buf = vec![0u8; bytes];
        put_bf16_row(&mut buf, 0, shape[1], fill_val);
        header.insert(
            name,
            json!({
                "dtype": "BF16",
                "shape": [shape[0], shape[1]],
                "data_offsets": [offset as u64, (offset + bytes) as u64]
            }),
        );
        offset += bytes;
        payloads.push(buf);
    };

    for layer in QWEN4_INDEX_OVERLAY_QSA_LAYERS {
        match layout {
            SafeIndexerLayout::Fused => {
                add_bf16(
                    format!("{prefix}layers.{layer}.self_attn.indexer.index_qk_proj.weight"),
                    [QK_ROWS, QK_COLS],
                    -10.0,
                );
            }
            SafeIndexerLayout::Split => {
                add_bf16(
                    format!("{prefix}layers.{layer}.self_attn.indexer.q_proj.weight"),
                    [QK_Q_ROWS, QK_COLS],
                    -11.0,
                );
                add_bf16(
                    format!("{prefix}layers.{layer}.self_attn.indexer.k_proj.weight"),
                    [QK_K_ROWS, QK_COLS],
                    -12.5,
                );
            }
            SafeIndexerLayout::AmbiguousBoth => {
                add_bf16(
                    format!("{prefix}layers.{layer}.self_attn.indexer.index_qk_proj.weight"),
                    [QK_ROWS, QK_COLS],
                    -10.0,
                );
                if layer == 3 {
                    add_bf16(
                        format!("{prefix}layers.{layer}.self_attn.indexer.q_proj.weight"),
                        [QK_Q_ROWS, QK_COLS],
                        -11.0,
                    );
                }
            }
        }
        add_bf16(
            format!("{prefix}layers.{layer}.attn_hyper_connection.input_mix_weight_up.weight"),
            [UP_ROWS, UP_COLS],
            -20.0,
        );
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let shard_path = dir.join("model.safetensors");
    let mut f = File::create(&shard_path).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&header_bytes).unwrap();
    for p in payloads {
        f.write_all(&p).unwrap();
    }
}

#[derive(Debug, PartialEq, Eq)]
struct StoreSnapshot {
    has_overlay: bool,
    lead: Option<usize>,
    digest: Option<String>,
    checkpoint_identity: Option<String>,
    plan_hot_bytes: u64,
    tensors: BTreeMap<String, (PathBuf, Vec<usize>, u64, u64, String)>,
}

fn snapshot_store(store: &Store) -> StoreSnapshot {
    let tensors = store
        .tensors
        .iter()
        .map(|(k, t)| {
            let enc = match &t.encoding {
                Encoding::Safe(dt) => format!("safe:{dt}"),
                Encoding::SafeFp8E4M3(_) => "safe_fp8".to_owned(),
                Encoding::SafeMxfp8(sc) => format!("safe_mxfp8:{}:{}", sc.offset, sc.bytes),
                Encoding::Gguf(ty) => format!("gguf:{ty:?}"),
            };
            (
                k.clone(),
                (t.path.clone(), t.shape.clone(), t.offset, t.bytes, enc),
            )
        })
        .collect();
    StoreSnapshot {
        has_overlay: store.has_index_overlay(),
        lead: store.index_overlay_lead(),
        digest: store.index_overlay_digest().map(str::to_owned),
        checkpoint_identity: store.checkpoint_identity().map(str::to_owned),
        plan_hot_bytes: store.plan.hot_bytes,
        tensors,
    }
}

fn make_header_only_overlay_json(
    meta: Option<Value>,
    mutate: impl FnOnce(&mut Map<String, Value>),
) -> Vec<u8> {
    let mut header = Map::new();
    if let Some(m) = meta {
        header.insert("__metadata__".to_owned(), m);
    }
    let mut offset = 0u64;
    for layer in QWEN4_INDEX_OVERLAY_QSA_LAYERS {
        let qk_end = offset + QK_BYTES as u64;
        header.insert(
            format!("layers.{layer}.self_attn.indexer.index_qk_proj.weight"),
            json!({
                "dtype": "BF16",
                "shape": [QK_ROWS, QK_COLS],
                "data_offsets": [offset, qk_end]
            }),
        );
        offset = qk_end;
        let up_end = offset + UP_BYTES as u64;
        header.insert(
            format!("layers.{layer}.attn_hyper_connection.input_mix_weight_up.weight"),
            json!({
                "dtype": "BF16",
                "shape": [UP_ROWS, UP_COLS],
                "data_offsets": [offset, up_end]
            }),
        );
        offset = up_end;
    }
    mutate(&mut header);
    serde_json::to_vec(&Value::Object(header)).unwrap()
}

#[test]
fn gguf_attach_replaces_q_proj_and_hc_attn_up_keeps_k_proj_and_reads_bf16() {
    let dir = TempDir::new("qwen4-index-overlay-gguf");
    let gguf_path = dir.join("model.gguf");
    let overlay_path = dir.join("qwen4-index.safetensors");
    write_gguf_qsa_checkpoint(&gguf_path, None);
    let (_, abs_offsets) = write_valid_overlay(&overlay_path, false, None);
    let expected_digest = sha256_file_hex(&overlay_path);
    let canon_overlay = overlay_path.canonicalize().unwrap();
    let cfg = qwen4_35b_config();

    let mut store = Store::open_fixture(&gguf_path, Some(&dir.join("packs"))).unwrap();
    assert!(!store.has_index_overlay());
    assert_eq!(store.index_overlay_lead(), None);
    assert_eq!(store.index_overlay_digest(), None);
    let base_identity = store
        .checkpoint_identity()
        .expect("gguf store must have checkpoint_identity")
        .to_owned();
    let base_hot_bytes = store.hot_bytes().unwrap();
    assert_eq!(store.plan.hot_bytes, base_hot_bytes);

    let orig_k_descriptors: BTreeMap<usize, (PathBuf, u64, u64)> = QWEN4_INDEX_OVERLAY_QSA_LAYERS
        .into_iter()
        .map(|l| {
            let d = store
                .descriptor(&format!("blk.{l}.indexer.k_proj.weight"))
                .unwrap();
            (l, (d.path.clone(), d.offset, d.bytes))
        })
        .collect();

    // Attach via a non-canonical path (`dir/./qwen4-index.safetensors`) to verify canonicalization.
    let non_canon = dir.0.join(".").join("qwen4-index.safetensors");
    store.attach_qwen4_index_overlay(&non_canon, &cfg).unwrap();

    assert!(store.has_index_overlay());
    assert_eq!(store.index_overlay_lead(), Some(3));
    assert_eq!(store.index_overlay_digest(), Some(expected_digest.as_str()));
    let overlay_identity = store
        .checkpoint_identity()
        .expect("overlay store must keep checkpoint_identity")
        .to_owned();
    assert_ne!(overlay_identity, base_identity);

    let new_hot_bytes = store.hot_bytes().unwrap();
    assert_eq!(store.plan.hot_bytes, new_hot_bytes);
    assert!(
        new_hot_bytes > base_hot_bytes,
        "BF16 overlay weights ({new_hot_bytes}) must increase hot_bytes over Q8_0 base ({base_hot_bytes})"
    );

    for layer in QWEN4_INDEX_OVERLAY_QSA_LAYERS {
        let (qk_abs, up_abs) = abs_offsets[&layer];

        let q = store
            .descriptor(&format!("blk.{layer}.indexer.q_proj.weight"))
            .unwrap();
        assert_eq!(q.path, canon_overlay);
        assert_eq!(q.shape, vec![QK_Q_ROWS, QK_COLS]);
        assert_eq!(q.offset, qk_abs);
        assert_eq!(q.bytes, (QK_Q_ROWS * QK_COLS * 2) as u64);
        assert!(matches!(&q.encoding, Encoding::Safe(dt) if dt == "BF16"));

        let k = store
            .descriptor(&format!("blk.{layer}.indexer.k_proj.weight"))
            .unwrap();
        let (orig_path, orig_off, orig_bytes) = &orig_k_descriptors[&layer];
        assert_eq!(k.path, *orig_path);
        assert_eq!(k.offset, *orig_off);
        assert_eq!(k.bytes, *orig_bytes);
        assert_eq!(k.shape, vec![QK_K_ROWS, QK_COLS]);
        assert!(matches!(k.encoding, Encoding::Gguf(GgufTensorType::Q8_0)));

        let up = store
            .descriptor(&format!("blk.{layer}.hc_attn_up.weight"))
            .unwrap();
        assert_eq!(up.path, canon_overlay);
        assert_eq!(up.shape, vec![UP_ROWS, UP_COLS]);
        assert_eq!(up.offset, up_abs);
        assert_eq!(up.bytes, UP_BYTES as u64);
        assert!(matches!(&up.encoding, Encoding::Safe(dt) if dt == "BF16"));
    }

    // Double attach must fail closed and leave overlay state intact.
    let snap = snapshot_store(&store);
    let dup_err = store
        .attach_qwen4_index_overlay(&overlay_path, &cfg)
        .expect_err("second overlay attach must be rejected");
    assert!(
        dup_err.reason.contains("already attached"),
        "unexpected error: {}",
        dup_err.reason
    );
    assert_eq!(snapshot_store(&store), snap);

    // Prepare resident banks: verifies `prepare_banks_gguf_parallel` cleanly routes
    // non-shard `Encoding::Safe("BF16")` descriptors to the fallback loader while
    // keeping GGUF `k_proj` on the GGUF path.
    store.prepare_fixture_hot().unwrap();

    // Verify decoded BF16 values for replaced `q_proj` and `hc_attn_up` across first & last QSA layers.
    for layer in [3usize, 39usize] {
        let q_row0 = store
            .read(&format!("blk.{layer}.indexer.q_proj.weight"), 0, 1)
            .unwrap()
            .dense()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(q_row0.len(), QK_COLS);
        assert_eq!(q_row0[0], qk_q_sentinel(layer));
        assert_eq!(q_row0[QK_COLS - 1], qk_q_sentinel(layer));

        let q_last = store
            .read(
                &format!("blk.{layer}.indexer.q_proj.weight"),
                QK_Q_ROWS - 1,
                1,
            )
            .unwrap()
            .dense()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(
            q_last[0],
            bf16::from_f32(qk_q_sentinel(layer) + 0.5).to_f32()
        );

        let up_row0 = store
            .read(&format!("blk.{layer}.hc_attn_up.weight"), 0, 1)
            .unwrap()
            .dense()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(up_row0.len(), UP_COLS);
        assert_eq!(up_row0[0], up_sentinel(layer));

        // Untouched GGUF Q8_0 k_proj has scale=0.5, code=3 -> 1.5.
        let k_row0 = store
            .read(&format!("blk.{layer}.indexer.k_proj.weight"), 0, 1)
            .unwrap()
            .dense()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(k_row0.len(), QK_COLS);
        assert!((k_row0[0] - 1.5).abs() < 1e-2, "got {}", k_row0[0]);
    }

    // Verify `linear_pair` handles mixed BF16 `indexer.q_proj` + GGUF Q8_0 `indexer.k_proj`.
    let x_vals = vec![bf16::from_f32(1.0 / 256.0).to_bits(); 2 * QK_COLS];
    let x = MxArray::from_bfloat16(&x_vals, &[1, 2, QK_COLS as i64]).unwrap();
    let (pq, pk) = store
        .linear_pair(
            &x,
            "blk.3.indexer.q_proj.weight",
            "blk.3.indexer.k_proj.weight",
        )
        .unwrap();
    let ref_q = store.linear("blk.3.indexer.q_proj.weight", &x).unwrap();
    let ref_k = store.linear("blk.3.indexer.k_proj.weight", &x).unwrap();
    assert_eq!(
        pq.astype(DType::Float32).unwrap().to_float32_vec().unwrap(),
        ref_q
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap()
    );
    assert_eq!(
        pk.astype(DType::Float32).unwrap().to_float32_vec().unwrap(),
        ref_k
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap()
    );
}

#[test]
fn safetensors_fused_with_model_prefix_attach_and_read() {
    let dir = TempDir::new("qwen4-index-overlay-safe-fused");
    let model_dir = dir.join("ckpt");
    let overlay_path = dir.join("qwen4-index.safetensors");
    write_safe_qsa_checkpoint(&model_dir, true, SafeIndexerLayout::Fused);
    let (_, abs_offsets) = write_valid_overlay(&overlay_path, false, None);
    let canon_overlay = overlay_path.canonicalize().unwrap();
    let cfg = qwen4_35b_config();

    let mut store = Store::open_fixture(&model_dir, Some(&dir.join("packs"))).unwrap();
    assert!(!store.gguf);
    // `Store::index_safe` strips the `model.` prefix so `self.tensors` holds `layers.{L}...`.
    assert!(
        store
            .tensors
            .contains_key("layers.3.self_attn.indexer.index_qk_proj.weight")
    );
    assert!(
        !store
            .tensors
            .contains_key("model.layers.3.self_attn.indexer.index_qk_proj.weight")
    );
    let base_identity = store
        .checkpoint_identity()
        .expect("safetensors store must have checkpoint_identity")
        .to_owned();

    store
        .attach_qwen4_index_overlay(&overlay_path, &cfg)
        .unwrap();

    assert!(store.has_index_overlay());
    assert_eq!(store.index_overlay_lead(), Some(3));
    assert_ne!(store.checkpoint_identity().unwrap(), base_identity.as_str());

    for layer in QWEN4_INDEX_OVERLAY_QSA_LAYERS {
        let (qk_abs, up_abs) = abs_offsets[&layer];
        let qk = store
            .descriptor(&format!(
                "layers.{layer}.self_attn.indexer.index_qk_proj.weight"
            ))
            .unwrap();
        assert_eq!(qk.path, canon_overlay);
        assert_eq!(qk.shape, vec![QK_ROWS, QK_COLS]);
        assert_eq!(qk.offset, qk_abs);
        assert_eq!(qk.bytes, QK_BYTES as u64);
        assert!(matches!(&qk.encoding, Encoding::Safe(dt) if dt == "BF16"));

        let up = store
            .descriptor(&format!(
                "layers.{layer}.attn_hyper_connection.input_mix_weight_up.weight"
            ))
            .unwrap();
        assert_eq!(up.path, canon_overlay);
        assert_eq!(up.shape, vec![UP_ROWS, UP_COLS]);
        assert_eq!(up.offset, up_abs);
        assert_eq!(up.bytes, UP_BYTES as u64);
        assert!(matches!(&up.encoding, Encoding::Safe(dt) if dt == "BF16"));
    }

    store.prepare_fixture_hot().unwrap();
    let q_row = store
        .read("layers.19.self_attn.indexer.index_qk_proj.weight", 0, 1)
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(q_row[0], qk_q_sentinel(19));

    let k_row = store
        .read(
            "layers.19.self_attn.indexer.index_qk_proj.weight",
            QK_Q_ROWS,
            1,
        )
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(k_row[0], qk_k_sentinel(19));

    let up_row = store
        .read(
            "layers.19.attn_hyper_connection.input_mix_weight_up.weight",
            0,
            1,
        )
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(up_row[0], up_sentinel(19));
}

#[test]
fn safetensors_split_indexer_attach_replaces_q_only_keeps_k() {
    let dir = TempDir::new("qwen4-index-overlay-safe-split");
    let model_dir = dir.join("ckpt");
    let overlay_path = dir.join("qwen4-index.safetensors");
    write_safe_qsa_checkpoint(&model_dir, false, SafeIndexerLayout::Split);
    let (_, abs_offsets) = write_valid_overlay(&overlay_path, false, None);
    let canon_overlay = overlay_path.canonicalize().unwrap();
    let cfg = qwen4_35b_config();

    let mut store = Store::open_fixture(&model_dir, Some(&dir.join("packs"))).unwrap();
    let orig_k = store
        .descriptor("layers.7.self_attn.indexer.k_proj.weight")
        .unwrap()
        .clone();

    store
        .attach_qwen4_index_overlay(&overlay_path, &cfg)
        .unwrap();

    let (qk_abs, up_abs) = abs_offsets[&7];
    let q = store
        .descriptor("layers.7.self_attn.indexer.q_proj.weight")
        .unwrap();
    assert_eq!(q.path, canon_overlay);
    assert_eq!(q.shape, vec![QK_Q_ROWS, QK_COLS]);
    assert_eq!(q.offset, qk_abs);
    assert_eq!(q.bytes, (QK_Q_ROWS * QK_COLS * 2) as u64);

    let k = store
        .descriptor("layers.7.self_attn.indexer.k_proj.weight")
        .unwrap();
    assert_eq!(k.path, orig_k.path);
    assert_eq!(k.offset, orig_k.offset);
    assert_eq!(k.bytes, orig_k.bytes);

    let up = store
        .descriptor("layers.7.attn_hyper_connection.input_mix_weight_up.weight")
        .unwrap();
    assert_eq!(up.path, canon_overlay);
    assert_eq!(up.offset, up_abs);

    // Read q (from overlay) and k (still from base safetensors).
    let q_val = store
        .read("layers.7.self_attn.indexer.q_proj.weight", 0, 1)
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap()[0];
    let k_val = store
        .read("layers.7.self_attn.indexer.k_proj.weight", 0, 1)
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap()[0];
    assert_eq!(q_val, qk_q_sentinel(7));
    assert_eq!(k_val, bf16::from_f32(-12.5).to_f32());
}

#[test]
fn odd_header_length_streams_chunk_boundary_carry_cleanly() {
    let dir = TempDir::new("qwen4-index-overlay-odd-header");
    let gguf_path = dir.join("model.gguf");
    let overlay_path = dir.join("qwen4-index-odd.safetensors");
    write_gguf_qsa_checkpoint(&gguf_path, None);
    // Use both an odd header length AND 1-byte leading data padding so tensor 0
    // starts at `data_base + 1`: the first 256 KiB read chunk `[data_base .. data_base + 256 KiB)`
    // covers `256 KiB - 1` (odd) bytes of tensor 0, genuinely exercising the
    // 1-byte `carry` path across every 256 KiB chunk boundary.
    let (data_base, abs_offsets) = write_valid_overlay_with_pad(&overlay_path, true, 1, None);
    assert_eq!(data_base % 2, 1, "test requires odd data_base");
    assert_eq!(abs_offsets[&3].0, data_base + 1);
    let cfg = qwen4_35b_config();

    let mut ok_store = Store::open_fixture(&gguf_path, Some(&dir.join("packs-ok"))).unwrap();
    ok_store
        .attach_qwen4_index_overlay(&overlay_path, &cfg)
        .unwrap();
    assert!(ok_store.has_index_overlay());

    // Place a NaN BF16 word (`0x7fc0`, little-endian `[0xc0, 0x7f]`) straddling
    // the exact 256 KiB streaming chunk boundary:
    // - tensor 0 starts at `data_base + 1`, so BF16 element index `(256*1024 - 2) / 2`
    //   has its low byte at `data_base + 256*1024 - 1` (end of chunk 0, held in `carry`)
    //   and its high byte at `data_base + 256*1024` (start of chunk 1).
    let straddle_off = data_base + 256 * 1024 - 1;
    assert_eq!((straddle_off - abs_offsets[&3].0) % 2, 0);
    let mut f = OpenOptions::new().write(true).open(&overlay_path).unwrap();
    f.seek(SeekFrom::Start(straddle_off)).unwrap();
    f.write_all(&0x7fc0u16.to_le_bytes()).unwrap();
    drop(f);

    let mut bad_store = Store::open_fixture(&gguf_path, Some(&dir.join("packs-bad"))).unwrap();
    let before = snapshot_store(&bad_store);
    let err = bad_store
        .attach_qwen4_index_overlay(&overlay_path, &cfg)
        .expect_err("NaN BF16 weight straddling chunk boundary must be rejected");
    assert!(
        err.reason.contains("non-finite BF16"),
        "unexpected error: {}",
        err.reason
    );
    assert_eq!(snapshot_store(&bad_store), before);
}

#[test]
fn rejects_invalid_metadata_and_leaves_store_unmutated() {
    let dir = TempDir::new("qwen4-index-overlay-bad-meta");
    let gguf_path = dir.join("model.gguf");
    write_gguf_qsa_checkpoint(&gguf_path, None);
    let cfg = qwen4_35b_config();
    let mut store = Store::open_fixture(&gguf_path, Some(&dir.join("packs"))).unwrap();
    let before = snapshot_store(&store);

    let cases: Vec<(&str, Option<Value>, &str)> = vec![
        ("missing-meta", None, "__metadata__"),
        (
            "bad-lead-2",
            Some(json!({"scope": "qsa", "shared": "residual", "lead": "2"})),
            "lead",
        ),
        (
            "bad-lead-4",
            Some(json!({"scope": "qsa", "shared": "residual", "lead": "4"})),
            "lead",
        ),
        (
            "missing-lead",
            Some(json!({"scope": "qsa", "shared": "residual"})),
            "lead",
        ),
        (
            "bad-scope",
            Some(json!({"scope": "all", "shared": "residual", "lead": "3"})),
            "scope",
        ),
        (
            "bad-shared",
            Some(json!({"scope": "qsa", "shared": "none", "lead": "3"})),
            "shared",
        ),
    ];

    for (label, meta, expected_substr) in cases {
        let p = dir.join(format!("{label}.safetensors"));
        let header = make_header_only_overlay_json(meta, |_| {});
        write_safetensors_raw(&p, &header, &[]);
        let err = store.attach_qwen4_index_overlay(&p, &cfg).unwrap_err();
        assert!(
            err.reason.contains(expected_substr),
            "{label}: expected '{expected_substr}' in '{}'",
            err.reason
        );
        assert_eq!(snapshot_store(&store), before, "{label} mutated store");
    }

    // Duplicate metadata key inside raw JSON must also fail closed.
    let dup_meta_path = dir.join("dup-meta.safetensors");
    let raw_dup =
        br#"{"__metadata__":{"scope":"all","scope":"qsa","shared":"residual","lead":"3"}}"#;
    write_safetensors_raw(&dup_meta_path, raw_dup, &[]);
    let err = store
        .attach_qwen4_index_overlay(&dup_meta_path, &cfg)
        .unwrap_err();
    assert!(
        err.reason.contains("Duplicate __metadata__ key"),
        "unexpected error: {}",
        err.reason
    );
    assert_eq!(snapshot_store(&store), before);
}

#[test]
fn rejects_incompatible_model_geometry_and_leaves_store_unmutated() {
    let dir = TempDir::new("qwen4-index-overlay-bad-cfg");
    let gguf_path = dir.join("model.gguf");
    let overlay_path = dir.join("qwen4-index.safetensors");
    write_gguf_qsa_checkpoint(&gguf_path, None);
    let header = make_header_only_overlay_json(
        Some(json!({"scope": "qsa", "shared": "residual", "lead": "3"})),
        |_| {},
    );
    write_safetensors_raw(&overlay_path, &header, &[]);

    let mut store = Store::open_fixture(&gguf_path, Some(&dir.join("packs"))).unwrap();
    let before = snapshot_store(&store);

    let mut cfg_48l = qwen4_35b_config();
    cfg_48l.num_hidden_layers = 48;

    let mut cfg_hidden = qwen4_35b_config();
    cfg_hidden.hidden_size = 2560;

    let mut cfg_hc = qwen4_35b_config();
    cfg_hc.hc_count = 2;

    let mut cfg_lowrank = qwen4_35b_config();
    cfg_lowrank.hc_lowrank = 128;

    let mut cfg_iheads = qwen4_35b_config();
    cfg_iheads.indexer_n_heads = 8;

    let mut cfg_idim = qwen4_35b_config();
    cfg_idim.indexer_head_dim = 64;

    let mut cfg_shifted_qsa = qwen4_35b_config();
    cfg_shifted_qsa.layer_types = (0..40)
        .map(|l| {
            if l % 4 == 0 {
                "qwen_sparse_attention".to_owned()
            } else {
                "linear_attention".to_owned()
            }
        })
        .collect();

    for (label, bad_cfg) in [
        ("flash-next-48L", cfg_48l),
        ("hidden-2560", cfg_hidden),
        ("hc-count-2", cfg_hc),
        ("hc-lowrank-128", cfg_lowrank),
        ("indexer-heads-8", cfg_iheads),
        ("indexer-dim-64", cfg_idim),
        ("shifted-qsa-layers", cfg_shifted_qsa),
    ] {
        let err = store
            .attach_qwen4_index_overlay(&overlay_path, &bad_cfg)
            .expect_err(label);
        assert!(
            err.reason.contains("Qwen4 index overlay"),
            "{label}: unexpected error '{}'",
            err.reason
        );
        assert_eq!(snapshot_store(&store), before, "{label} mutated store");
    }
}

#[test]
fn rejects_corrupt_header_tensors_and_truncated_file_atomically() {
    let dir = TempDir::new("qwen4-index-overlay-corrupt");
    let gguf_path = dir.join("model.gguf");
    write_gguf_qsa_checkpoint(&gguf_path, None);
    let cfg = qwen4_35b_config();
    let mut store = Store::open_fixture(&gguf_path, Some(&dir.join("packs"))).unwrap();
    let before = snapshot_store(&store);
    let ok_meta = || Some(json!({"scope": "qsa", "shared": "residual", "lead": "3"}));

    // Missing file
    assert!(
        store
            .attach_qwen4_index_overlay(&dir.join("does-not-exist.safetensors"), &cfg)
            .is_err()
    );
    assert_eq!(snapshot_store(&store), before);

    // Directory instead of regular file
    assert!(store.attach_qwen4_index_overlay(&dir.0, &cfg).is_err());
    assert_eq!(snapshot_store(&store), before);

    // Missing tensor (19 instead of 20)
    let missing_path = dir.join("missing.safetensors");
    let hdr = make_header_only_overlay_json(ok_meta(), |m| {
        m.remove("layers.39.attn_hyper_connection.input_mix_weight_up.weight");
    });
    write_safetensors_raw(&missing_path, &hdr, &[]);
    let err = store
        .attach_qwen4_index_overlay(&missing_path, &cfg)
        .unwrap_err();
    assert!(err.reason.contains("exactly 20 tensors"), "{}", err.reason);
    assert_eq!(snapshot_store(&store), before);

    // Extra unexpected tensor (21 instead of 20)
    let extra_path = dir.join("extra.safetensors");
    let hdr = make_header_only_overlay_json(ok_meta(), |m| {
        m.insert(
            "layers.0.unexpected.weight".to_owned(),
            json!({"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}),
        );
    });
    write_safetensors_raw(&extra_path, &hdr, &[]);
    let err = store
        .attach_qwen4_index_overlay(&extra_path, &cfg)
        .unwrap_err();
    assert!(err.reason.contains("exactly 20 tensors"), "{}", err.reason);
    assert_eq!(snapshot_store(&store), before);

    // Wrong dtype ("F16" instead of "BF16")
    let dtype_path = dir.join("wrong-dtype.safetensors");
    let hdr = make_header_only_overlay_json(ok_meta(), |m| {
        m.get_mut("layers.3.self_attn.indexer.index_qk_proj.weight")
            .unwrap()["dtype"] = json!("F16");
    });
    write_safetensors_raw(&dtype_path, &hdr, &[]);
    let err = store
        .attach_qwen4_index_overlay(&dtype_path, &cfg)
        .unwrap_err();
    assert!(err.reason.contains("BF16"), "{}", err.reason);
    assert_eq!(snapshot_store(&store), before);

    // Wrong shape ([512, 2048] instead of [640, 2048])
    let shape_path = dir.join("wrong-shape.safetensors");
    let hdr = make_header_only_overlay_json(ok_meta(), |m| {
        let entry = m
            .get_mut("layers.3.self_attn.indexer.index_qk_proj.weight")
            .unwrap();
        entry["shape"] = json!([512, 2048]);
        entry["data_offsets"] = json!([0, 512 * 2048 * 2]);
    });
    write_safetensors_raw(&shape_path, &hdr, &[]);
    let err = store
        .attach_qwen4_index_overlay(&shape_path, &cfg)
        .unwrap_err();
    assert!(err.reason.contains("shape"), "{}", err.reason);
    assert_eq!(snapshot_store(&store), before);

    // Truncated file (valid header claiming 65 MiB, only 1024 bytes of payload)
    let trunc_path = dir.join("truncated.safetensors");
    let hdr = make_header_only_overlay_json(ok_meta(), |_| {});
    write_safetensors_raw(&trunc_path, &hdr, &[0u8; 1024]);
    let err = store
        .attach_qwen4_index_overlay(&trunc_path, &cfg)
        .unwrap_err();
    assert!(err.reason.contains("beyond file length"), "{}", err.reason);
    assert_eq!(snapshot_store(&store), before);

    // Overlapping byte spans inside a file large enough for the declared spans
    let overlap_path = dir.join("overlap.safetensors");
    let hdr = make_header_only_overlay_json(ok_meta(), |m| {
        // Point layer 7's index_qk_proj at offset 0 (same bytes as layer 3's index_qk_proj).
        m.get_mut("layers.7.self_attn.indexer.index_qk_proj.weight")
            .unwrap()["data_offsets"] = json!([0, QK_BYTES as u64]);
    });
    // Set file size via sparse set_len so bounds check passes and overlap check triggers.
    {
        let mut f = File::create(&overlap_path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr).unwrap();
        let total = 8 + hdr.len() as u64 + 10 * (QK_BYTES + UP_BYTES) as u64;
        f.set_len(total).unwrap();
    }
    let err = store
        .attach_qwen4_index_overlay(&overlap_path, &cfg)
        .unwrap_err();
    assert!(err.reason.contains("overlapping"), "{}", err.reason);
    assert_eq!(snapshot_store(&store), before);
}

#[test]
fn rejects_non_finite_bf16_weights_atomically() {
    let dir = TempDir::new("qwen4-index-overlay-nonfinite");
    let gguf_path = dir.join("model.gguf");
    let overlay_path = dir.join("qwen4-index.safetensors");
    write_gguf_qsa_checkpoint(&gguf_path, None);
    let (_, abs_offsets) = write_valid_overlay(&overlay_path, false, None);
    let cfg = qwen4_35b_config();
    let mut store = Store::open_fixture(&gguf_path, Some(&dir.join("packs"))).unwrap();
    let before = snapshot_store(&store);

    let (qk3_off, _) = abs_offsets[&3];
    let (_, up39_off) = abs_offsets[&39];
    let last_bf16_off = up39_off + (UP_BYTES as u64) - 2;

    for (label, target_off, bad_bits) in [
        ("qNaN-end-of-file", last_bf16_off, 0x7fc0u16),
        ("pos-inf-q3", qk3_off + 1024, 0x7f80u16),
        ("neg-inf-end-of-file", last_bf16_off, 0xff80u16),
        ("sNaN-q3", qk3_off + 2048, 0x7f81u16),
    ] {
        // Restore clean 0x0000 at previous test offsets before injecting the next bad word.
        let mut f = OpenOptions::new().write(true).open(&overlay_path).unwrap();
        for off in [last_bf16_off, qk3_off + 1024, qk3_off + 2048] {
            f.seek(SeekFrom::Start(off)).unwrap();
            f.write_all(&0x0000u16.to_le_bytes()).unwrap();
        }
        f.seek(SeekFrom::Start(target_off)).unwrap();
        f.write_all(&bad_bits.to_le_bytes()).unwrap();
        drop(f);

        let err = store
            .attach_qwen4_index_overlay(&overlay_path, &cfg)
            .expect_err(label);
        assert!(
            err.reason.contains("non-finite BF16"),
            "{label}: unexpected error '{}'",
            err.reason
        );
        assert_eq!(snapshot_store(&store), before, "{label} mutated store");
    }
}

#[test]
fn rejects_missing_target_tensor_ambiguous_safe_and_post_bank_attach() {
    let dir = TempDir::new("qwen4-index-overlay-target-checks");
    let overlay_path = dir.join("qwen4-index.safetensors");
    write_valid_overlay(&overlay_path, false, None);
    let cfg = qwen4_35b_config();

    // 1. GGUF missing a required QSA tensor (`blk.39.hc_attn_up.weight`)
    let incomplete_gguf = dir.join("incomplete.gguf");
    write_gguf_qsa_checkpoint(&incomplete_gguf, Some("blk.39.hc_attn_up.weight"));
    let mut store_missing =
        Store::open_fixture(&incomplete_gguf, Some(&dir.join("packs-1"))).unwrap();
    let before_missing = snapshot_store(&store_missing);
    let err = store_missing
        .attach_qwen4_index_overlay(&overlay_path, &cfg)
        .unwrap_err();
    assert!(
        err.reason.contains("blk.39.hc_attn_up.weight"),
        "{}",
        err.reason
    );
    assert_eq!(snapshot_store(&store_missing), before_missing);

    // 2. SafeTensors checkpoint with ambiguous fused + split indexer weights
    let ambig_dir = dir.join("ambig-safe");
    write_safe_qsa_checkpoint(&ambig_dir, false, SafeIndexerLayout::AmbiguousBoth);
    let mut store_ambig = Store::open_fixture(&ambig_dir, Some(&dir.join("packs-2"))).unwrap();
    let before_ambig = snapshot_store(&store_ambig);
    let err = store_ambig
        .attach_qwen4_index_overlay(&overlay_path, &cfg)
        .unwrap_err();
    assert!(err.reason.contains("ambiguous"), "{}", err.reason);
    assert_eq!(snapshot_store(&store_ambig), before_ambig);

    // 3. Attaching after banks are already loaded must fail closed
    let gguf_path = dir.join("full.gguf");
    write_gguf_qsa_checkpoint(&gguf_path, None);
    let mut store_loaded = Store::open_fixture(&gguf_path, Some(&dir.join("packs-3"))).unwrap();
    store_loaded.prepare_fixture_hot().unwrap();
    assert!(!store_loaded.banks.is_empty());
    let before_loaded = snapshot_store(&store_loaded);
    let err = store_loaded
        .attach_qwen4_index_overlay(&overlay_path, &cfg)
        .unwrap_err();
    assert!(
        err.reason.contains("before loading weights or banks"),
        "{}",
        err.reason
    );
    assert_eq!(snapshot_store(&store_loaded), before_loaded);
}

#[test]
fn different_overlay_content_produces_different_checkpoint_identity() {
    let dir = TempDir::new("qwen4-index-overlay-identity");
    let gguf_path = dir.join("model.gguf");
    let overlay_a = dir.join("overlay-a.safetensors");
    let overlay_b = dir.join("overlay-b.safetensors");
    write_gguf_qsa_checkpoint(&gguf_path, None);
    write_valid_overlay(&overlay_a, false, None);
    write_valid_overlay(&overlay_b, false, Some((39, 77.5)));
    let cfg = qwen4_35b_config();

    let mut s1 = Store::open_fixture(&gguf_path, Some(&dir.join("p1"))).unwrap();
    let mut s2 = Store::open_fixture(&gguf_path, Some(&dir.join("p2"))).unwrap();
    let mut s3 = Store::open_fixture(&gguf_path, Some(&dir.join("p3"))).unwrap();

    let base_id = s1.checkpoint_identity().unwrap().to_owned();
    s1.attach_qwen4_index_overlay(&overlay_a, &cfg).unwrap();
    s2.attach_qwen4_index_overlay(&overlay_a, &cfg).unwrap();
    s3.attach_qwen4_index_overlay(&overlay_b, &cfg).unwrap();

    assert_eq!(s1.checkpoint_identity(), s2.checkpoint_identity());
    assert_eq!(s1.index_overlay_digest(), s2.index_overlay_digest());
    assert_ne!(s1.checkpoint_identity(), Some(base_id.as_str()));
    assert_ne!(s1.checkpoint_identity(), s3.checkpoint_identity());
    assert_ne!(s1.index_overlay_digest(), s3.index_overlay_digest());
}

#[test]
fn prefetch_mode_parsing_and_overlay_path_resolution() {
    // 1. Plain case-insensitive trim parsing of `MLX_QWEN4_SSD_KV_PREFETCH`.
    assert_eq!(SsdKvPrefetchMode::parse(None), SsdKvPrefetchMode::Auto);
    assert_eq!(SsdKvPrefetchMode::parse(Some("")), SsdKvPrefetchMode::Auto);
    assert_eq!(
        SsdKvPrefetchMode::parse(Some("   ")),
        SsdKvPrefetchMode::Auto
    );
    assert_eq!(
        SsdKvPrefetchMode::parse(Some("auto")),
        SsdKvPrefetchMode::Auto
    );
    assert_eq!(
        SsdKvPrefetchMode::parse(Some("  AUTO  ")),
        SsdKvPrefetchMode::Auto
    );
    assert_eq!(
        SsdKvPrefetchMode::parse(Some("bogus")),
        SsdKvPrefetchMode::Auto
    );

    for off in ["0", "false", "FALSE", "no", " No ", "off", " OFF "] {
        assert_eq!(
            SsdKvPrefetchMode::parse(Some(off)),
            SsdKvPrefetchMode::Off,
            "input {off:?} must parse as Off"
        );
    }

    for on in [
        "1",
        "true",
        "TRUE",
        "yes",
        " YES ",
        "on",
        " ON ",
        "step_ahead",
    ] {
        assert_eq!(
            SsdKvPrefetchMode::parse(Some(on)),
            SsdKvPrefetchMode::On,
            "input {on:?} must parse as On"
        );
    }

    for la in ["lookahead", "LOOKAHEAD", "  LookAhead  "] {
        assert_eq!(
            SsdKvPrefetchMode::parse(Some(la)),
            SsdKvPrefetchMode::Lookahead,
            "input {la:?} must parse as Lookahead"
        );
    }

    // 2. Overlay path resolution precedence (`options.index_overlay_path` > env > None).
    let opts_explicit = Qwen4ExpLoadOptions {
        index_overlay_path: Some("/explicit/qwen4-index.safetensors".into()),
        ..Default::default()
    };
    assert_eq!(
        resolve_index_overlay_path_with_env(&opts_explicit, Some("/env/qwen4-index.safetensors")),
        Some("/explicit/qwen4-index.safetensors".to_owned())
    );

    let opts_blank = Qwen4ExpLoadOptions {
        index_overlay_path: Some("   ".into()),
        ..Default::default()
    };
    assert_eq!(
        resolve_index_overlay_path_with_env(&opts_blank, Some("/env/qwen4-index.safetensors")),
        Some("/env/qwen4-index.safetensors".to_owned())
    );

    let opts_default = Qwen4ExpLoadOptions::default();
    assert_eq!(
        resolve_index_overlay_path_with_env(&opts_default, Some("/env/qwen4-index.safetensors")),
        Some("/env/qwen4-index.safetensors".to_owned())
    );
    assert_eq!(
        resolve_index_overlay_path_with_env(&opts_default, Some("  ")),
        None
    );
    assert_eq!(
        resolve_index_overlay_path_with_env(&opts_default, None),
        None
    );
}

/// Write a compact, preflight-valid 40-layer Qwen4-35B-A3B SafeTensors
/// checkpoint (`hidden_size = 2048`, `hc_count = 4`, `hc_lowrank = 256`,
/// `indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`,
/// QSA at `[3, 7, ..., 39]`) plus `config.json` and valid `tokenizer.json`
/// suitable for both `Decoder::new` and `Qwen4ExpModel::load`.
///
/// Non-overlay tensors reuse a single zero-filled 4 MiB slab inside
/// `model.safetensors` so the entire 40-layer synthetic checkpoint takes <5 MiB
/// on disk and builds in milliseconds.
fn write_synthetic_40l_safe_checkpoint(dir: &Path) -> Config {
    fs::create_dir_all(dir).unwrap();
    let cfg_json = json!({
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 64,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 1024,
            "full_attention_interval": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 128,
            "indexer_compress_ratio": 16,
            "ple_layer_ids": [],
            "ple_embed_dim": 256,
            "ple_conv_kernel_size": 4,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 1009,
            "split_ngram_parts": 1,
            "eos_token_id": 1,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25
            }
        }
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg_json).unwrap(),
    )
    .unwrap();
    let cfg = Config::parse(&cfg_json).unwrap();

    // Minimal valid tokenizer passing `check_tokenizer_tags`.
    let mut vocab = Map::new();
    for id in 0..59usize {
        vocab.insert(format!("tok{id}"), json!(id));
    }
    let structural_tags = [
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|im_end|>",
    ];
    for (idx, tag) in structural_tags.iter().enumerate() {
        vocab.insert((*tag).to_owned(), json!(59 + idx));
    }
    let added_tokens: Vec<Value> = structural_tags
        .iter()
        .enumerate()
        .map(|(idx, tag)| {
            json!({
                "id": 59 + idx,
                "content": tag,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": *tag == "<|im_end|>"
            })
        })
        .collect();
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens,
            "normalizer": null,
            "pre_tokenizer": {"type": "WhitespaceSplit"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": vocab,
                "unk_token": "tok0"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let h = cfg.hidden_size;
    let hc = h * cfg.hc_count;
    let kd = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let vd = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let mut header = Map::new();
    let mut max_bytes = 0usize;
    let mut add = |name: String, dtype: &str, shape: Vec<usize>| {
        let elem_bytes = if dtype == "F32" { 4 } else { 2 };
        let bytes: usize = shape.iter().product::<usize>() * elem_bytes;
        max_bytes = max_bytes.max(bytes);
        header.insert(
            name,
            json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [0u64, bytes as u64]
            }),
        );
    };

    add(
        "model.embed_tokens.weight".into(),
        "BF16",
        vec![cfg.vocab_size, h],
    );
    add("lm_head.weight".into(), "BF16", vec![cfg.vocab_size, h]);
    add(
        "model.hyper_connection_mixer.hc_norm.weight".into(),
        "BF16",
        vec![hc],
    );
    add(
        "model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
        "BF16",
        vec![cfg.hc_lowrank, hc],
    );
    add(
        "model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
        "BF16",
        vec![hc, cfg.hc_lowrank],
    );

    for i in 0..cfg.num_hidden_layers {
        for sub in ["attn_hyper_connection", "mlp_hyper_connection"] {
            add(
                format!("model.layers.{i}.{sub}.input_mix_weight_down.weight"),
                "BF16",
                vec![cfg.hc_lowrank, hc],
            );
            add(
                format!("model.layers.{i}.{sub}.input_mix_weight_up.weight"),
                "BF16",
                vec![hc, cfg.hc_lowrank],
            );
            add(
                format!("model.layers.{i}.{sub}.hc_norm.weight"),
                "BF16",
                vec![hc],
            );
            add(
                format!("model.layers.{i}.{sub}.block_inject_weight.weight"),
                "BF16",
                vec![cfg.hc_count, hc],
            );
        }
        if cfg.linear(i) {
            add(
                format!("model.layers.{i}.linear_attn.in_proj_qkv.weight"),
                "BF16",
                vec![2 * kd + vd, h],
            );
            add(
                format!("model.layers.{i}.linear_attn.in_proj_z.weight"),
                "BF16",
                vec![vd, h],
            );
            add(
                format!("model.layers.{i}.linear_attn.in_proj_a.weight"),
                "BF16",
                vec![cfg.linear_num_value_heads, h],
            );
            add(
                format!("model.layers.{i}.linear_attn.in_proj_b.weight"),
                "BF16",
                vec![cfg.linear_num_value_heads, h],
            );
            add(
                format!("model.layers.{i}.linear_attn.out_proj.weight"),
                "BF16",
                vec![h, vd],
            );
            add(
                format!("model.layers.{i}.linear_attn.A_log"),
                "F32",
                vec![cfg.linear_num_value_heads],
            );
            add(
                format!("model.layers.{i}.linear_attn.dt_bias"),
                "F32",
                vec![cfg.linear_num_value_heads],
            );
            add(
                format!("model.layers.{i}.linear_attn.norm.weight"),
                "F32",
                vec![cfg.linear_value_head_dim],
            );
            add(
                format!("model.layers.{i}.linear_attn.conv1d.weight"),
                "F32",
                vec![2 * kd + vd, 1, cfg.linear_conv_kernel_dim],
            );
        } else {
            add(
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                "BF16",
                vec![2 * cfg.num_attention_heads * cfg.head_dim, h],
            );
            add(
                format!("model.layers.{i}.self_attn.k_proj.weight"),
                "BF16",
                vec![cfg.num_key_value_heads * cfg.head_dim, h],
            );
            add(
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                "BF16",
                vec![cfg.num_key_value_heads * cfg.head_dim, h],
            );
            add(
                format!("model.layers.{i}.self_attn.o_proj.weight"),
                "BF16",
                vec![h, cfg.num_attention_heads * cfg.head_dim],
            );
            add(
                format!("model.layers.{i}.self_attn.q_norm.weight"),
                "BF16",
                vec![cfg.head_dim],
            );
            add(
                format!("model.layers.{i}.self_attn.k_norm.weight"),
                "BF16",
                vec![cfg.head_dim],
            );
            add(
                format!("model.layers.{i}.self_attn.indexer.q_layernorm.weight"),
                "BF16",
                vec![cfg.indexer_head_dim],
            );
            add(
                format!("model.layers.{i}.self_attn.indexer.k_layernorm.weight"),
                "BF16",
                vec![cfg.indexer_head_dim],
            );
            add(
                format!("model.layers.{i}.self_attn.indexer.index_qk_proj.weight"),
                "BF16",
                vec![(cfg.indexer_n_heads + 1) * cfg.indexer_head_dim, h],
            );
        }
        add(
            format!("model.layers.{i}.mlp.shared_expert.gate_proj.weight"),
            "BF16",
            vec![cfg.shared_expert_intermediate_size, h],
        );
        add(
            format!("model.layers.{i}.mlp.shared_expert.up_proj.weight"),
            "BF16",
            vec![cfg.shared_expert_intermediate_size, h],
        );
        add(
            format!("model.layers.{i}.mlp.shared_expert.down_proj.weight"),
            "BF16",
            vec![h, cfg.shared_expert_intermediate_size],
        );
        add(
            format!("model.layers.{i}.mlp.shared_expert_gate.weight"),
            "BF16",
            vec![1, h],
        );
        add(
            format!("model.layers.{i}.mlp.gate.weight"),
            "BF16",
            vec![cfg.num_experts, h],
        );
        add(
            format!("model.layers.{i}.mlp.experts.gate_up_proj"),
            "BF16",
            vec![cfg.num_experts, 2 * cfg.moe_intermediate_size, h],
        );
        add(
            format!("model.layers.{i}.mlp.experts.down_proj"),
            "BF16",
            vec![cfg.num_experts, h, cfg.moe_intermediate_size],
        );
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    while !header_bytes.len().is_multiple_of(8) {
        header_bytes.push(b' ');
    }
    let payload = vec![0u8; max_bytes];
    write_safetensors_raw(&dir.join("model.safetensors"), &header_bytes, &payload);
    cfg
}

#[test]
fn load_options_index_overlay_path_wires_store_identity_and_decoder_lead() {
    let dir = TempDir::new("qwen4-index-overlay-load-options");
    let model_dir = dir.join("ckpt-40l");
    let overlay_path = dir.join("qwen4-index.safetensors");
    let cfg = write_synthetic_40l_safe_checkpoint(&model_dir);
    write_valid_overlay(&overlay_path, false, None);

    // 1. Base load without overlay: `has_index_overlay() == false`, `decoder.index_overlay_lead() == None`,
    //    and requesting `Lookahead` falls back cleanly to `Auto`.
    let base_store = Store::open_fixture(&model_dir, Some(&dir.join("packs-base"))).unwrap();
    assert!(!base_store.has_index_overlay());
    assert_eq!(base_store.index_overlay_lead(), None);
    let base_identity = base_store
        .checkpoint_identity()
        .expect("40L safetensors store must have checkpoint_identity")
        .to_owned();
    let mut base_decoder = Decoder::new(cfg.clone(), base_store).unwrap();
    assert_eq!(base_decoder.index_overlay_lead(), None);
    base_decoder.set_ssd_kv_prefetch_mode_for_test(SsdKvPrefetchMode::Lookahead);
    assert_eq!(
        base_decoder.effective_ssd_kv_prefetch_mode(),
        SsdKvPrefetchMode::Auto,
        "Lookahead without index_overlay_lead == Some(3) must fall back to Auto"
    );

    // 2. Load options with `index_overlay_path: Some(...)`: attaches overlay before
    //    `Decoder::new`, updates `checkpoint_identity`, and propagates `Some(3)` into `Decoder`.
    let opts = Qwen4ExpLoadOptions {
        index_overlay_path: Some(overlay_path.to_string_lossy().into_owned()),
        auto_load_draft: Some(false),
        cache_disk: Some("0".into()),
        kv_format: Some("bf16".into()),
        ..Default::default()
    };
    let mut overlay_store =
        Store::open_fixture(&model_dir, Some(&dir.join("packs-overlay"))).unwrap();
    assert!(attach_index_overlay_from_options(&mut overlay_store, &cfg, &opts).unwrap());
    assert!(overlay_store.has_index_overlay());
    assert_eq!(overlay_store.index_overlay_lead(), Some(3));
    let overlay_identity = overlay_store
        .checkpoint_identity()
        .expect("overlay store must expose combined checkpoint_identity")
        .to_owned();
    assert_ne!(overlay_identity, base_identity);

    let overlay_decoder = Decoder::new(cfg.clone(), overlay_store).unwrap();
    assert_eq!(overlay_decoder.index_overlay_lead(), Some(3));

    // 3. Full `Qwen4ExpModel::load` with `Qwen4ExpLoadOptions { index_overlay_path: Some(...), .. }`
    //    wires the overlay before `load_plan` and propagates `index_overlay_lead == Some(3)` and
    //    the updated `checkpoint_identity` onto the loaded model.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let model_path_str = model_dir.to_string_lossy().into_owned();
    rt.block_on(async move {
        let loaded = Qwen4ExpModel::load(model_path_str, Some(opts))
            .await
            .expect("Qwen4ExpModel::load with valid index_overlay_path must succeed");
        assert_eq!(loaded.index_overlay_lead, Some(3));
        assert_eq!(
            loaded.checkpoint_identity.as_deref(),
            Some(overlay_identity.as_str())
        );
        assert_ne!(
            loaded.checkpoint_identity.as_deref(),
            Some(base_identity.as_str())
        );
        loaded.dispose().await.unwrap();
    });
}

#[test]
fn overlay_loads_from_immutable_snapshot_after_disk_overwrite_or_delete() {
    let dir = TempDir::new("qwen4-index-overlay-toctou");
    let cfg = qwen4_35b_config();

    // 1. GGUF: attach overlay, then overwrite the entire overlay payload on disk
    //    with non-finite BF16 qNaN (0x7fc0) at the exact same file size before
    //    loading via `read`, `read_uncached`, `dense`, `prepare_fixture_hot`,
    //    and `linear_pair`. Every load must serve the exact original validated
    //    BF16 weights from the immutable snapshot.
    let gguf_path = dir.join("model.gguf");
    let overlay_corrupt = dir.join("qwen4-index-corrupt.safetensors");
    write_gguf_qsa_checkpoint(&gguf_path, None);
    let (data_base, _) = write_valid_overlay(&overlay_corrupt, false, None);
    let orig_len = fs::metadata(&overlay_corrupt).unwrap().len();
    let expected_digest = sha256_file_hex(&overlay_corrupt);

    let mut store_corrupt =
        Store::open_fixture(&gguf_path, Some(&dir.join("packs-corrupt"))).unwrap();
    store_corrupt
        .attach_qwen4_index_overlay(&overlay_corrupt, &cfg)
        .unwrap();
    assert_eq!(
        store_corrupt.index_overlay_digest(),
        Some(expected_digest.as_str())
    );

    // Overwrite every payload BF16 word on disk with qNaN (`0x7fc0`).
    {
        let payload_len = (orig_len - data_base) as usize;
        let mut nan_buf = vec![0u8; payload_len];
        for chunk in nan_buf.as_chunks_mut::<2>().0 {
            *chunk = 0x7fc0u16.to_le_bytes();
        }
        let mut f = OpenOptions::new()
            .write(true)
            .open(&overlay_corrupt)
            .unwrap();
        f.seek(SeekFrom::Start(data_base)).unwrap();
        f.write_all(&nan_buf).unwrap();
        f.sync_all().unwrap();
    }

    // Cold `read_uncached` and `read` BEFORE `prepare_fixture_hot`.
    let cold_q3 = store_corrupt
        .read_uncached("blk.3.indexer.q_proj.weight", 0, 1)
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(cold_q3[0], qk_q_sentinel(3));
    assert!(cold_q3.iter().all(|v| v.is_finite()));

    let cold_up39 = store_corrupt
        .read("blk.39.hc_attn_up.weight", 0, 1)
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(cold_up39[0], up_sentinel(39));
    assert!(cold_up39.iter().all(|v| v.is_finite()));

    // Bank preparation + `dense` + `linear_pair` must also stay immune to disk tampering.
    store_corrupt.prepare_fixture_hot().unwrap();
    for layer in [3usize, 39usize] {
        let q_dense = store_corrupt
            .dense(&format!("blk.{layer}.indexer.q_proj.weight"))
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(q_dense[0], qk_q_sentinel(layer));
        assert!(q_dense.iter().all(|v| v.is_finite()));

        let up_row0 = store_corrupt
            .read(&format!("blk.{layer}.hc_attn_up.weight"), 0, 1)
            .unwrap()
            .dense()
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        assert_eq!(up_row0[0], up_sentinel(layer));
    }

    // 2. GGUF: delete the overlay file completely before `prepare_fixture_hot` & reads.
    let overlay_del = dir.join("qwen4-index-delete.safetensors");
    write_valid_overlay(&overlay_del, false, None);
    let mut store_del = Store::open_fixture(&gguf_path, Some(&dir.join("packs-del"))).unwrap();
    store_del
        .attach_qwen4_index_overlay(&overlay_del, &cfg)
        .unwrap();
    fs::remove_file(&overlay_del).unwrap();
    assert!(!overlay_del.exists());

    store_del.prepare_fixture_hot().unwrap();
    let del_q3 = store_del
        .read("blk.3.indexer.q_proj.weight", 0, 1)
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(del_q3[0], qk_q_sentinel(3));
    let del_up39 = store_del
        .read_uncached("blk.39.hc_attn_up.weight", 0, 1)
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(del_up39[0], up_sentinel(39));

    let x_vals = vec![bf16::from_f32(1.0 / 256.0).to_bits(); 2 * QK_COLS];
    let x = MxArray::from_bfloat16(&x_vals, &[1, 2, QK_COLS as i64]).unwrap();
    let (pq, pk) = store_del
        .linear_pair(
            &x,
            "blk.3.indexer.q_proj.weight",
            "blk.3.indexer.k_proj.weight",
        )
        .unwrap();
    assert!(
        pq.astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
    assert!(
        pk.astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    // 3. SafeTensors (fused): delete overlay file before `prepare_fixture_hot` & reads.
    let safe_dir = dir.join("safe-toctou");
    write_safe_qsa_checkpoint(&safe_dir, true, SafeIndexerLayout::Fused);
    let overlay_safe_del = dir.join("qwen4-index-safe-del.safetensors");
    write_valid_overlay(&overlay_safe_del, false, None);
    let mut store_safe = Store::open_fixture(&safe_dir, Some(&dir.join("packs-safe-del"))).unwrap();
    store_safe
        .attach_qwen4_index_overlay(&overlay_safe_del, &cfg)
        .unwrap();
    fs::remove_file(&overlay_safe_del).unwrap();
    assert!(!overlay_safe_del.exists());

    store_safe.prepare_fixture_hot().unwrap();
    let safe_q19 = store_safe
        .read("layers.19.self_attn.indexer.index_qk_proj.weight", 0, 1)
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(safe_q19[0], qk_q_sentinel(19));
    let safe_k19 = store_safe
        .read_uncached(
            "layers.19.self_attn.indexer.index_qk_proj.weight",
            QK_Q_ROWS,
            1,
        )
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(safe_k19[0], qk_k_sentinel(19));
    let safe_up19 = store_safe
        .read(
            "layers.19.attn_hyper_connection.input_mix_weight_up.weight",
            0,
            1,
        )
        .unwrap()
        .dense()
        .unwrap()
        .astype(DType::Float32)
        .unwrap()
        .to_float32_vec()
        .unwrap();
    assert_eq!(safe_up19[0], up_sentinel(19));
}
