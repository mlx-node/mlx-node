use std::collections::HashMap;

use mlx_core::array::{DType, MxArray};
use mlx_core::utils::safetensors::safetensors_test_hooks::{
    array_to_bytes, bytes_to_f32, bytes_to_i32, checkpoint_safetensors_files, data_offset,
    load_bf16_tensor_sharded, read_passthrough_bytes, record_passthrough_sources_with,
};
use mlx_core::utils::safetensors::{
    PassthroughSource, SafeTensorDType, SafeTensorsFile, save_safetensors,
};

#[test]
fn test_dtype_byte_sizes() {
    assert_eq!(SafeTensorDType::F32.byte_size(), 4);
    assert_eq!(SafeTensorDType::F16.byte_size(), 2);
    assert_eq!(SafeTensorDType::BF16.byte_size(), 2);
    assert_eq!(SafeTensorDType::I32.byte_size(), 4);
}

#[test]
fn test_bytes_to_f32() {
    let bytes = vec![0x00, 0x00, 0x80, 0x3f]; // 1.0 in little-endian f32
    let floats = bytes_to_f32(&bytes);
    assert_eq!(floats.len(), 1);
    assert_eq!(floats[0], 1.0);
}

#[test]
fn test_bytes_to_i32() {
    let bytes = vec![0x0a, 0x00, 0x00, 0x00]; // 10 in little-endian i32
    let ints = bytes_to_i32(&bytes);
    assert_eq!(ints.len(), 1);
    assert_eq!(ints[0], 10);
}

// sym8 contract: an Int8 tensor written by save_safetensors must round-trip
// bit-exactly through the eager SafeTensorsFile reader (I8 arm). Negative
// values prove the bit-reinterpret path (from_uint8+astype would map
// 0xFF -> 255, not -1).
#[test]
fn test_int8_save_load_round_trip() {
    let dir = std::env::temp_dir().join(format!("st_i8_rt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("i8.safetensors");

    let vals: Vec<i8> = vec![-127, -1, 0, 1, 64, 127];
    let arr = MxArray::from_int8(&vals, &[2, 3]).unwrap();
    assert_eq!(arr.dtype().unwrap(), DType::Int8);
    let mut tensors = HashMap::new();
    tensors.insert("w".to_string(), arr);
    save_safetensors(&path, &mut tensors, None).unwrap();

    let f = SafeTensorsFile::load(&path).unwrap();
    let loaded = f.load_tensors(&path).unwrap();
    let w = loaded.get("w").unwrap();
    assert_eq!(w.dtype().unwrap(), DType::Int8);
    assert_eq!(w.shape().unwrap().to_vec(), vec![2i64, 3]);
    assert_eq!(w.to_int8().unwrap(), vals);

    std::fs::remove_dir_all(&dir).ok();
}

// Byte-identity lock: a bf16 tensor's on-disk bytes read by the raw
// source-file path (`mlx_safetensor_read_raw` via `read_passthrough_bytes`)
// must be byte-identical to the bytes the MLX writer produces
// (`array_to_bytes`). This is the invariant the convert OOM fix relies on —
// routing an oversized passthrough tensor through the file read instead of
// an MLX `eval()` must not change a single byte. Uses raw u16 bit patterns
// (incl. NaN/Inf/denormal/sign-bit) to prove a pure bit-reinterpret, not a
// numeric round-trip.
#[test]
fn test_passthrough_raw_read_matches_array_to_bytes_bf16() {
    let dir = std::env::temp_dir().join(format!("st_raw_rt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bf16.safetensors");

    // bf16 bit patterns: 0, +1.0, -1.0, +Inf, NaN, denormal, sign-only, max.
    let bits: Vec<u16> = vec![
        0x0000, 0x3F80, 0xBF80, 0x7F80, 0x7FC0, 0x0001, 0x8000, 0x7F7F, 0x4049, 0xC2F7, 0x1234,
        0xABCD,
    ];
    let arr = MxArray::from_bfloat16(&bits, &[3, 4]).unwrap();
    assert_eq!(arr.dtype().unwrap(), DType::BFloat16);
    let mut tensors = HashMap::new();
    tensors.insert("emb".to_string(), arr);
    save_safetensors(&path, &mut tensors, None).unwrap();

    // Parse the saved file header to locate the tensor's on-disk bytes.
    let st = SafeTensorsFile::load(&path).unwrap();
    let info = st.tensors.get("emb").unwrap();
    let byte_len = info.data_offsets[1] - info.data_offsets[0];
    let file_offset = (data_offset(&st) + info.data_offsets[0]) as u64;
    assert_eq!(byte_len, bits.len() * 2);

    // Path 1: MLX writer bytes via array_to_bytes on the reloaded array.
    let loaded = st.load_tensors(&path).unwrap();
    let mlx_bytes = array_to_bytes(loaded.get("emb").unwrap()).unwrap();

    // Path 2: raw source-file read via the new FFI.
    let raw_bytes = read_passthrough_bytes(&PassthroughSource {
        file_path: path.clone(),
        file_offset,
        byte_len,
        dtype: DType::BFloat16,
    })
    .unwrap();

    assert_eq!(
        raw_bytes, mlx_bytes,
        "raw source-file bytes must be byte-identical to the MLX writer bytes"
    );
    // And both must equal the original little-endian u16 input.
    let expected: Vec<u8> = bits.iter().flat_map(|&x| x.to_le_bytes()).collect();
    assert_eq!(raw_bytes, expected);

    std::fs::remove_dir_all(&dir).ok();
}

/// Provenance is only recorded for tensors the writer's raw path can
/// actually use: below the threshold the writer never consults the entry.
#[test]
fn passthrough_provenance_skips_tensors_below_the_raw_threshold() {
    let dir = std::env::temp_dir().join(format!("st_prov_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");

    // Two bf16 tensors: "small" at 32 B, "big" at 512 B.
    let small = MxArray::from_bfloat16(&[0x3F80u16; 16], &[4, 4]).unwrap();
    let big = MxArray::from_bfloat16(&[0x4000u16; 256], &[16, 16]).unwrap();
    let mut tensors = HashMap::new();
    tensors.insert("small".to_string(), small);
    tensors.insert("big".to_string(), big);
    save_safetensors(&path, &mut tensors, None).unwrap();

    let loaded = SafeTensorsFile::load(&path)
        .unwrap()
        .load_tensors(&path)
        .unwrap();
    let small_ptr = loaded.get("small").unwrap().as_raw_ptr() as usize;
    let big_ptr = loaded.get("big").unwrap().as_raw_ptr() as usize;

    // Threshold between the two: 512 B >= 100 > 32 B.
    let mut out = HashMap::new();
    record_passthrough_sources_with(&path, &loaded, &mut out, 100).unwrap();

    assert!(
        out.contains_key(&big_ptr),
        "a tensor at or above the raw threshold must keep its provenance"
    );
    assert!(
        !out.contains_key(&small_ptr),
        "a sub-threshold tensor must NOT be recorded: the writer could never \
         use the entry"
    );
    assert_eq!(
        out.len(),
        1,
        "exactly one entry expected, got {}",
        out.len()
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Writes one bf16 tensor of `rows × cols` to a fresh temp dir and returns
/// the dir plus the file path. Caller removes the dir.
fn write_one_bf16_tensor(
    tag: &str,
    name: &str,
    rows: i64,
    cols: i64,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("st_prov_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");
    let arr =
        MxArray::from_bfloat16(&vec![0x3F80u16; (rows * cols) as usize], &[rows, cols]).unwrap();
    let mut tensors = HashMap::new();
    tensors.insert(name.to_string(), arr);
    save_safetensors(&path, &mut tensors, None).unwrap();
    (dir, path)
}

/// The recorded entry must not own its source. Convert holds this map until
/// immediately before the save, so a strong clone would keep every recorded
/// tensor's dense bytes resident for the whole run.
#[test]
fn provenance_does_not_keep_its_source_resident() {
    use mlx_core::array::memory::{get_active_memory, synchronize_and_clear_cache};

    // [4096, 8192] bf16 = 64 MiB. `get_active_memory` is process-wide, so
    // this measurement depends on `RUST_TEST_THREADS = "1"` in
    // `.cargo/config.toml`.
    const ROWS: i64 = 4096;
    const COLS: i64 = 8192;
    let dense = (ROWS * COLS) as f64 * 2.0;
    let (dir, path) = write_one_bf16_tensor("resident", "big", ROWS, COLS);

    synchronize_and_clear_cache();
    let baseline = get_active_memory();

    let loaded = SafeTensorsFile::load(&path)
        .unwrap()
        .load_tensors(&path)
        .unwrap();
    loaded.get("big").unwrap().eval();

    let mut out = HashMap::new();
    record_passthrough_sources_with(&path, &loaded, &mut out, 1).unwrap();
    // A recording that dropped the tensor would also free it, and would pass
    // the assertion below for the wrong reason.
    assert_eq!(out.len(), 1, "the tensor must have been recorded");

    synchronize_and_clear_cache();
    let with_dense = get_active_memory();

    // Instrument the control first: if the source never became resident,
    // the drop below would prove nothing.
    assert!(
        with_dense - baseline > dense * 0.5,
        "the source is not resident, so this test cannot measure a release: \
         baseline={baseline}, with_dense={with_dense}, dense={dense}"
    );

    // `out` is still alive: it is now the only thing that could hold the
    // source.
    drop(loaded);
    synchronize_and_clear_cache();
    let after = get_active_memory();

    assert!(
        after - baseline < dense * 0.25,
        "provenance kept the dense source resident: \
         baseline={baseline}, with_dense={with_dense}, after={after}, dense={dense}"
    );
    assert_eq!(out.len(), 1, "the entry must still be present");

    std::fs::remove_dir_all(&dir).ok();
}

/// Once the source is gone its handle address may be recycled by a later
/// allocation, so a dead entry must never match.
#[test]
fn provenance_entry_stops_matching_when_its_source_dies() {
    let (dir, path) = write_one_bf16_tensor("dead", "big", 16, 16);

    let loaded = SafeTensorsFile::load(&path)
        .unwrap()
        .load_tensors(&path)
        .unwrap();
    let mut out = HashMap::new();
    record_passthrough_sources_with(&path, &loaded, &mut out, 1).unwrap();
    assert_eq!(out.len(), 1);

    drop(loaded);

    let other = MxArray::from_bfloat16(&[0x4000u16; 256], &[16, 16]).unwrap();
    let prov = out.values().next().unwrap();
    assert!(
        !prov.matches(&other),
        "an entry whose source is gone must never match"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn provenance_matches_only_the_array_it_recorded() {
    let (dir, path) = write_one_bf16_tensor("identity", "big", 16, 16);

    let loaded = SafeTensorsFile::load(&path)
        .unwrap()
        .load_tensors(&path)
        .unwrap();
    let recorded = loaded.get("big").unwrap();
    let mut out = HashMap::new();
    record_passthrough_sources_with(&path, &loaded, &mut out, 1).unwrap();

    let prov = out.get(&(recorded.as_raw_ptr() as usize)).unwrap();
    assert!(prov.matches(recorded), "the recorded array must match");

    let other = MxArray::from_bfloat16(&[0x4000u16; 256], &[16, 16]).unwrap();
    assert!(
        !prov.matches(&other),
        "a different live array must not match"
    );

    std::fs::remove_dir_all(&dir).ok();
}

// Streaming a bf16 table into axis-0 row shards must reconstruct the source
// rows exactly — exercises the file discovery + per-shard offset math
// (tensor_base + base*row_bytes) and the short final shard.
#[test]
fn load_bf16_tensor_sharded_matches_source_rows() {
    let dir = std::env::temp_dir().join(format!("st_shard_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");

    // [7, 4] bf16 with every element distinct, so a wrong offset is obvious.
    const V: usize = 7;
    const C: usize = 4;
    let bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();
    let arr = MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap();
    let mut tensors = HashMap::new();
    tensors.insert("embed_tokens_per_layer.weight".to_string(), arr);
    save_safetensors(&path, &mut tensors, None).unwrap();

    // Budget = 2 rows (2*C*2 bytes) → rows_per_shard 2 → shards [2,2,2,1].
    let budget = 2 * C * 2;
    let (shards, rows_per_shard) =
        load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget).unwrap();
    assert_eq!(rows_per_shard, 2);
    assert_eq!(shards.len(), 4);

    // Concatenated shard rows (in order) must equal the source, byte-exact.
    let mut got: Vec<u16> = Vec::new();
    for (s, shard) in shards.iter().enumerate() {
        let rows_s = if s < 3 { 2 } else { 1 };
        assert_eq!(shard.shape_at(0).unwrap(), rows_s as i64);
        assert_eq!(shard.shape_at(1).unwrap(), C as i64);
        got.extend(shard.to_uint16_native().unwrap());
    }
    assert_eq!(
        got, bits,
        "sharded load must reconstruct the source tensor rows exactly"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Checkpoints store tensors under their raw, prefixed names (gemma-4 wraps
/// everything in `model.language_model.`), but callers pass the sanitized
/// bare key. The loader must resolve the bare key against the unique
/// `*.{key}` suffix in the file — without this, the gemma-4-E2B PLE shard
/// load fails with "tensor not found".
#[test]
fn load_bf16_tensor_sharded_resolves_prefixed_key() {
    let dir = std::env::temp_dir().join(format!("st_shard_prefixed_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.safetensors");

    const V: usize = 5;
    const C: usize = 3;
    let bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();
    let arr = MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap();
    let mut tensors = HashMap::new();
    // Stored under the raw prefixed name, exactly as gemma-4 ships it.
    tensors.insert(
        "model.language_model.embed_tokens_per_layer.weight".to_string(),
        arr,
    );
    save_safetensors(&path, &mut tensors, None).unwrap();

    // Requested by the sanitized bare key — must resolve via the suffix.
    let budget = 2 * C * 2;
    let (shards, rows_per_shard) =
        load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget).unwrap();
    assert_eq!(rows_per_shard, 2);
    assert_eq!(shards.len(), 3); // [2, 2, 1]

    let mut got: Vec<u16> = Vec::new();
    for shard in &shards {
        got.extend(shard.to_uint16_native().unwrap());
    }
    assert_eq!(
        got, bits,
        "prefixed-key resolution must reconstruct the source tensor exactly"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Resolution is global, not per-file: when one shard file holds the exact
/// bare key and another holds a `*.{key}` suffix, the exact key must win
/// regardless of `read_dir` order — a per-file break could otherwise pick
/// the suffix from whichever file the OS happened to list first.
#[test]
fn load_bf16_tensor_sharded_exact_key_wins_across_files() {
    let dir = std::env::temp_dir().join(format!("st_shard_exact_wins_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    const V: usize = 4;
    const C: usize = 2;
    // Two distinct tensors in two separate files: a prefixed suffix-match
    // and the exact bare key. The loader must return the exact one.
    let suffix_bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x5000 + i).collect();
    let exact_bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();

    // Canonical shard names so both files are in the checkpoint's file set.
    let mut a = HashMap::new();
    a.insert(
        "model.language_model.embed_tokens_per_layer.weight".to_string(),
        MxArray::from_bfloat16(&suffix_bits, &[V as i64, C as i64]).unwrap(),
    );
    save_safetensors(dir.join("model-00001-of-00002.safetensors"), &mut a, None).unwrap();

    let mut b = HashMap::new();
    b.insert(
        "embed_tokens_per_layer.weight".to_string(),
        MxArray::from_bfloat16(&exact_bits, &[V as i64, C as i64]).unwrap(),
    );
    save_safetensors(dir.join("model-00002-of-00002.safetensors"), &mut b, None).unwrap();

    let budget = V * C * 2; // single shard
    let (shards, _) =
        load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget).unwrap();
    let mut got: Vec<u16> = Vec::new();
    for shard in &shards {
        got.extend(shard.to_uint16_native().unwrap());
    }
    assert_eq!(
        got, exact_bits,
        "an exact key in any shard must win over a `*.{{key}}` suffix in another"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A `*.{key}` suffix that matches different tensors in different shard
/// files (with no exact key anywhere) is ambiguous and must be a loud Err,
/// never a silent pick of whichever file was listed first.
#[test]
fn load_bf16_tensor_sharded_ambiguous_suffix_across_files_errors() {
    let dir = std::env::temp_dir().join(format!("st_shard_ambig_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    const V: usize = 4;
    const C: usize = 2;
    let bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();

    // Canonical shard names so both files are in the checkpoint's file set.
    let mut a = HashMap::new();
    a.insert(
        "model.language_model.embed_tokens_per_layer.weight".to_string(),
        MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap(),
    );
    save_safetensors(dir.join("model-00001-of-00002.safetensors"), &mut a, None).unwrap();

    let mut b = HashMap::new();
    b.insert(
        "vision_model.embed_tokens_per_layer.weight".to_string(),
        MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap(),
    );
    save_safetensors(dir.join("model-00002-of-00002.safetensors"), &mut b, None).unwrap();

    let budget = V * C * 2;
    match load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget) {
        Ok(_) => panic!("cross-file suffix ambiguity must fail loudly, not pick one"),
        Err(e) => assert!(
            e.reason.contains("ambiguous"),
            "error must name the ambiguity, got: {}",
            e.reason
        ),
    }

    std::fs::remove_dir_all(&dir).ok();
}

/// Resolution is scoped to the canonical checkpoint files only. A stray,
/// non-canonically-named `.safetensors` that happens to hold the exact bare
/// key must NOT win over (or abort) the real prefixed tensor in
/// `model.safetensors` — it is invisible to the main loader, so it must be
/// invisible here too.
#[test]
fn load_bf16_tensor_sharded_ignores_stray_non_checkpoint_file() {
    let dir = std::env::temp_dir().join(format!("st_shard_stray_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    const V: usize = 4;
    const C: usize = 2;
    let real_bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();
    let stray_bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x5000 + i).collect();

    // The real tensor lives prefixed in the canonical model.safetensors.
    let mut real = HashMap::new();
    real.insert(
        "model.language_model.embed_tokens_per_layer.weight".to_string(),
        MxArray::from_bfloat16(&real_bits, &[V as i64, C as i64]).unwrap(),
    );
    save_safetensors(dir.join("model.safetensors"), &mut real, None).unwrap();

    // A stray file holds the exact bare key with different values; it is not
    // a canonical checkpoint file and must be ignored entirely.
    let mut stray = HashMap::new();
    stray.insert(
        "embed_tokens_per_layer.weight".to_string(),
        MxArray::from_bfloat16(&stray_bits, &[V as i64, C as i64]).unwrap(),
    );
    save_safetensors(dir.join("extra.safetensors"), &mut stray, None).unwrap();

    let budget = V * C * 2;
    let (shards, _) =
        load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget).unwrap();
    let mut got: Vec<u16> = Vec::new();
    for shard in &shards {
        got.extend(shard.to_uint16_native().unwrap());
    }
    assert_eq!(
        got, real_bits,
        "must resolve the real prefixed tensor, not the stray exact-key file"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The same exact bare key in two canonical shard files is a malformed
/// checkpoint (a single tensor lives in exactly one shard), so it must fail
/// loudly rather than silently picking one.
#[test]
fn load_bf16_tensor_sharded_duplicate_exact_key_across_files_errors() {
    let dir = std::env::temp_dir().join(format!("st_shard_dupexact_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    const V: usize = 4;
    const C: usize = 2;
    let bits: Vec<u16> = (0..(V * C) as u16).map(|i| 0x4000 + i).collect();

    for shard in [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ] {
        let mut t = HashMap::new();
        t.insert(
            "embed_tokens_per_layer.weight".to_string(),
            MxArray::from_bfloat16(&bits, &[V as i64, C as i64]).unwrap(),
        );
        save_safetensors(dir.join(shard), &mut t, None).unwrap();
    }

    let budget = V * C * 2;
    match load_bf16_tensor_sharded(&dir, "embed_tokens_per_layer.weight", budget) {
        Ok(_) => panic!("duplicate exact key across shards must fail loudly, not pick one"),
        Err(e) => assert!(
            e.reason.contains("exact key"),
            "error must name the duplicate exact key, got: {}",
            e.reason
        ),
    }

    std::fs::remove_dir_all(&dir).ok();
}

// Out-of-range / mismatch requests must fail (return Err) rather than read
// garbage — the writer guard relies on this to fall back to array_to_bytes.
#[test]
fn test_passthrough_raw_read_rejects_out_of_range() {
    let dir = std::env::temp_dir().join(format!("st_raw_oob_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("bf16.safetensors");

    let bits: Vec<u16> = vec![0x3F80, 0xBF80];
    let arr = MxArray::from_bfloat16(&bits, &[2]).unwrap();
    let mut tensors = HashMap::new();
    tensors.insert("emb".to_string(), arr);
    save_safetensors(&path, &mut tensors, None).unwrap();

    let st = SafeTensorsFile::load(&path).unwrap();
    let info = st.tensors.get("emb").unwrap();
    let file_offset = (data_offset(&st) + info.data_offsets[0]) as u64;

    // Ask for far more bytes than the file holds → must fail, not over-read.
    let res = read_passthrough_bytes(&PassthroughSource {
        file_path: path.clone(),
        file_offset,
        byte_len: 1 << 30,
        dtype: DType::BFloat16,
    });
    assert!(res.is_err(), "out-of-range read must return Err");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn checkpoint_safetensors_files_propagates_read_dir_errors() {
    let base =
        std::env::temp_dir().join(format!("st_checkpoint_read_dir_err_{}", std::process::id()));
    let missing = base.join("does_not_exist");
    assert!(
        checkpoint_safetensors_files(&missing).is_err(),
        "missing directory must return Err rather than empty Ok(vec![])"
    );

    std::fs::create_dir_all(&base).unwrap();
    let file_path = base.join("not_a_dir");
    std::fs::write(&file_path, b"x").unwrap();
    assert!(
        checkpoint_safetensors_files(&file_path).is_err(),
        "non-directory path must return Err rather than empty Ok(vec![])"
    );
    std::fs::remove_dir_all(&base).ok();
}
