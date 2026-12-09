//! Helpers shared by test modules in different parts of the tree.

use mlx_core::array::DType;
use mlx_core::array::MxArray;
use mlx_core::models::qwen4_exp::config::Config;
use mlx_core::models::qwen4_exp::memory::flash_next_config;
use mlx_core::models::qwen4_exp::weights::Weight;
use mlx_core::utils::gguf::GgufMetaValue;
use mlx_core::utils::gguf::GgufTensorType;
use mlx_core::utils::gguf_test_fixtures::build_minimal_gguf;
use std::ops::Range;
use std::path::Path;
use std::path::PathBuf;

/// The Qwen4-35B-A3B geometry on the Flash Next config.
pub(crate) fn compact_35b_config() -> Config {
    let mut c = flash_next_config();
    c.hidden_size = 2048;
    c.num_hidden_layers = 40;
    c.num_attention_heads = 16;
    c.num_experts = 256;
    c.num_experts_per_tok = 8;
    c.moe_intermediate_size = 512;
    c.shared_expert_intermediate_size = 512;
    c.linear_num_value_heads = 32;
    c.ple_embed_dim = 2048;
    c
}

/// A fresh `temp_dir()/{label}-{uuid}` directory, removed on drop.
pub(crate) struct TempDir(PathBuf);

impl TempDir {
    pub(crate) fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{label}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl std::ops::Deref for TempDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A `qwen4exp` GGUF of `tensors`, with `metadata` after its
/// `general.architecture`.
pub(crate) fn qwen4_gguf(
    metadata: &[(&str, GgufMetaValue)],
    tensors: &[(&str, &[u64], GgufTensorType, &[u8])],
) -> Vec<u8> {
    let mut all = vec![(
        "general.architecture",
        GgufMetaValue::String("qwen4exp".into()),
    )];
    all.extend(metadata.iter().cloned());
    build_minimal_gguf(&all, tensors)
}

/// Q5_1 rows of width 32, 24 bytes each: f16 scale 0.015625, f16 min -0.25,
/// high bits `row * 7919` and every nibble byte `row as u8`.
pub(crate) fn q5_1_rows(rows: Range<u32>) -> Vec<u8> {
    rows.flat_map(|row| {
        let [d, m] = [0.015625, -0.25].map(|v| half::f16::from_f32(v).to_le_bytes());
        d.into_iter()
            .chain(m)
            .chain(row.wrapping_mul(7919).to_le_bytes())
            .chain([row as u8; 16])
    })
    .collect()
}

/// A GGUF of one Q5_1 `name` of `rows` [`q5_1_rows`] of width 32.
pub(crate) fn q5_1_gguf(name: &str, rows: u32) -> Vec<u8> {
    qwen4_gguf(
        &[],
        &[(
            name,
            &[32, u64::from(rows)],
            GgufTensorType::Q5_1,
            &q5_1_rows(0..rows),
        )],
    )
}

/// `dir/rows.gguf`: a Q5_1 `token_embd.weight` of `rows` rows, and its bytes.
pub(crate) fn rows_gguf(dir: &Path, rows: u32) -> (PathBuf, Vec<u8>) {
    let path = dir.join("rows.gguf");
    let bytes = q5_1_gguf("token_embd.weight", rows);
    std::fs::write(&path, &bytes).unwrap();
    (path, bytes)
}

/// A symmetric affine Q8 `[n, k]` weight (group 32, biases `-128 * scales`)
/// of LCG words, its f16 scales in `scale_lo..scale_lo + scale_span`.
pub(crate) fn q8_sym(seed: u64, n: usize, k: usize, scale_lo: f32, scale_span: f32) -> Weight {
    let mut s = seed;
    let mut next_u32 = || -> u32 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 32) as u32
    };
    let words: Vec<u32> = (0..(n * (k / 4))).map(|_| next_u32()).collect();
    let sc_f32: Vec<f32> = (0..(n * (k / 32)))
        .map(|_| scale_lo + ((next_u32() & 0xff) as f32) * (scale_span / 255.0))
        .collect();
    let values = MxArray::from_uint32(&words, &[n as i64, (k / 4) as i64]).unwrap();
    let scales = MxArray::from_float32(&sc_f32, &[n as i64, (k / 32) as i64])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let biases = scales
        .mul_scalar(-128.0)
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    Weight {
        values,
        dense_bf16: None,
        scales: Some(scales),
        biases: Some(biases),
        group: 32,
        bits: 8,
        mode: "affine".into(),
        q8_symmetric_128: true,
        qlinear: None,
    }
}

/// Serializes tests that mutate or assert exact process-wide
/// `PINNED_PLE_TOTAL_BYTES` / `Store::active_limit` values so parallel test
/// threads cannot observe each other's temporary `PinnedPleTable` allocations.
pub(crate) static PINNED_PLE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The largest `|a - b|`; panics on a non-finite value in either.
pub(crate) fn max_abs_diff(a: &MxArray, b: &MxArray) -> f32 {
    let af = a.astype(DType::Float32).unwrap().to_float32().unwrap();
    let bf = b.astype(DType::Float32).unwrap().to_float32().unwrap();
    assert_eq!(af.len(), bf.len());
    af.iter()
        .zip(bf.iter())
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite(), "non-finite: {x} vs {y}");
            (x - y).abs()
        })
        .fold(0.0f32, f32::max)
}
