use std::collections::HashMap;

use mlx_core::array::{DType, MxArray};
#[cfg(target_os = "macos")]
use mlx_core::utils::safetensors::safetensors_test_hooks::load_safetensors_lazy_mode;
use mlx_core::utils::safetensors::safetensors_test_hooks::{
    array_to_bytes, bytes_to_f32, bytes_to_i32, checkpoint_safetensors_files, data_offset,
    load_bf16_tensor_sharded, read_passthrough_bytes, record_passthrough_sources_with,
};
use mlx_core::utils::safetensors::{
    FileIdentity, PassthroughSource, SafeTensorDType, SafeTensorsFile, load_safetensors_lazy,
    record_passthrough_sources, record_passthrough_sources_verified, save_safetensors,
    save_safetensors_sharded,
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
        file: None,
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
        file: None,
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

#[cfg(target_os = "macos")]
fn count_resident_pages(path: &std::path::Path) -> (usize, usize) {
    use std::os::unix::io::AsRawFd;
    let file = std::fs::File::open(path).expect("open for mincore");
    let file_len = file.metadata().expect("metadata").len() as usize;
    assert!(file_len > 0, "mincore requires non-empty file");
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let n_pages = file_len.div_ceil(page_size);
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            file_len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    assert_ne!(ptr, libc::MAP_FAILED, "mmap failed");
    let mut vec = vec![0u8; n_pages];
    let rc = unsafe { libc::mincore(ptr, file_len, vec.as_mut_ptr() as *mut libc::c_char) };
    assert_eq!(rc, 0, "mincore failed");
    unsafe {
        libc::munmap(ptr, file_len);
    }
    let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
    (resident, n_pages)
}

#[cfg(target_os = "macos")]
fn write_clean_nocache_file(path: &std::path::Path, data: &[u8]) {
    use std::os::unix::io::AsRawFd;
    const ALIGN: usize = 16 * 1024;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(path)
        .expect("create clean nocache fixture");
    let fd = file.as_raw_fd();
    unsafe {
        assert_eq!(libc::fcntl(fd, libc::F_NOCACHE, 1), 0, "F_NOCACHE failed");
        let _ = libc::fcntl(fd, libc::F_RDAHEAD, 0);
    }
    let aligned_len = data.len().next_multiple_of(ALIGN);
    let layout = std::alloc::Layout::from_size_align(aligned_len, ALIGN).unwrap();
    let raw = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!raw.is_null());
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), raw, data.len());
        let mut written = 0usize;
        while written < aligned_len {
            let n = libc::pwrite(
                fd,
                raw.add(written) as *const libc::c_void,
                aligned_len - written,
                written as libc::off_t,
            );
            assert!(n > 0, "pwrite failed");
            written += n as usize;
        }
        if data.len() != aligned_len {
            assert_eq!(libc::ftruncate(fd, data.len() as libc::off_t), 0);
        }
        std::alloc::dealloc(raw, layout);
    }
    file.sync_all().expect("fsync fixture");
}

#[cfg(target_os = "macos")]
fn build_safetensors_bytes(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
    let mut header_map = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, dtype, shape, bytes) in entries {
        let start = offset;
        let end = start + bytes.len();
        offset = end;
        header_map.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for (_, _, _, bytes) in entries {
        out.extend_from_slice(bytes);
    }
    out
}

#[cfg(target_os = "macos")]
#[test]
fn nocache_safetensors_reader_zero_ubc_and_bit_exact() {
    let dir = std::env::temp_dir().join(format!(
        "st_nocache_mincore_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    // Build a >5 MiB safetensors blob with:
    // 1. small unaligned-offset tensor (< 16 KiB)
    // 2. > 4 MiB tensor crossing the 4 MiB bounce buffer boundary
    // 3. zero-byte tensor
    // 4. tail tensor reaching exact EOF (aligned to 16 KiB total file length)
    let small: Vec<u32> = (0..137u32).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
    let small_bytes: Vec<u8> = small.iter().flat_map(|v| v.to_le_bytes()).collect();

    let big_elems = (5 * 1024 * 1024) / 4; // 5 MiB (crosses 4 MiB bounce buffer)
    let big: Vec<u32> = (0..big_elems as u32)
        .map(|i| i.wrapping_mul(0x85EB_CA6B) ^ 0xA5A5_5A5A)
        .collect();
    let big_bytes: Vec<u8> = big.iter().flat_map(|v| v.to_le_bytes()).collect();

    let empty_bytes: Vec<u8> = Vec::new();

    // Choose tail length so the full file is an exact 16 KiB multiple
    // (avoids an ftruncate partial-tail page during clean fixture setup).
    let probe = build_safetensors_bytes(&[
        ("small", "U32", &[small.len()], &small_bytes),
        ("big", "U32", &[big.len()], &big_bytes),
        ("empty", "U32", &[0], &empty_bytes),
        ("tail", "U8", &[16384], &[0u8; 16384]),
    ]);
    let remainder = probe.len() % 16384;
    let tail_len = if remainder == 0 {
        16384
    } else {
        16384 + (16384 - remainder)
    };
    let tail_bytes: Vec<u8> = (0..tail_len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
    let blob = build_safetensors_bytes(&[
        ("small", "U32", &[small.len()], &small_bytes),
        ("big", "U32", &[big.len()], &big_bytes),
        ("empty", "U32", &[0], &empty_bytes),
        ("tail", "U8", &[tail_len], &tail_bytes),
    ]);
    assert!(blob.len() > 5 * 1024 * 1024);

    let nocache_path = dir.join("nocache.safetensors");
    let cached_path = dir.join("cached.safetensors");
    write_clean_nocache_file(&nocache_path, &blob);
    write_clean_nocache_file(&cached_path, &blob);

    // Pre-check: neither fixture starts resident in macOS UBC.
    let (pre_nc, n_pages) = count_resident_pages(&nocache_path);
    assert_eq!(pre_nc, 0, "fixture must start with 0 resident pages");
    let (pre_cached, _) = count_resident_pages(&cached_path);
    assert_eq!(
        pre_cached, 0,
        "control fixture must start with 0 resident pages"
    );

    // Target: load with forced F_NOCACHE reader (mode = 1) + eval every tensor.
    let tensors = load_safetensors_lazy_mode(&nocache_path, 1).expect("nocache load");
    assert_eq!(tensors.len(), 4);
    assert_eq!(
        tensors["small"].to_uint32().unwrap().as_ref(),
        small.as_slice()
    );
    assert_eq!(tensors["big"].to_uint32().unwrap().as_ref(), big.as_slice());
    assert_eq!(tensors["empty"].size().unwrap(), 0);
    assert_eq!(tensors["tail"].to_uint8().unwrap(), tail_bytes);
    drop(tensors);

    let (post_nc, _) = count_resident_pages(&nocache_path);
    assert_eq!(
        post_nc, 0,
        "F_NOCACHE SafeTensors reader must leave 0/{n_pages} pages in UBC (got {post_nc})"
    );

    // Verify mlx_safetensor_read_raw also stays 0-UBC on the >1 MiB fixture.
    let header_len = u64::from_le_bytes(blob[0..8].try_into().unwrap()) as usize;
    let big_file_offset = (8 + header_len + small_bytes.len()) as u64;
    let raw_got = read_passthrough_bytes(&PassthroughSource {
        file_path: nocache_path.clone(),
        file_offset: big_file_offset,
        byte_len: big_bytes.len(),
        dtype: DType::Uint32,
        file: None,
    })
    .expect("raw nocache read");
    assert_eq!(raw_got, big_bytes);
    let (post_raw, _) = count_resident_pages(&nocache_path);
    assert_eq!(
        post_raw, 0,
        "mlx_safetensor_read_raw must leave 0/{n_pages} pages in UBC (got {post_raw})"
    );

    // Positive control: forced cached reader (mode = -1) MUST populate UBC.
    let ctrl_tensors = load_safetensors_lazy_mode(&cached_path, -1).expect("cached load");
    assert_eq!(
        ctrl_tensors["big"].to_uint32().unwrap().as_ref(),
        big.as_slice()
    );
    drop(ctrl_tensors);
    let (post_ctrl, _) = count_resident_pages(&cached_path);
    assert!(
        post_ctrl > 0,
        "positive control cached load must populate UBC (got 0/{n_pages})"
    );

    // Also verify unaligned non-16 KiB-multiple EOF safetensors files load bit-exactly
    // through NocacheFdReader (checks short pread at partial EOF page).
    let unaligned_tail: Vec<u8> = (0..1234usize)
        .map(|i| ((i * 17 + 3) & 0xFF) as u8)
        .collect();
    let unaligned_blob = build_safetensors_bytes(&[
        ("small", "U32", &[small.len()], &small_bytes),
        (
            "unaligned_tail",
            "U8",
            &[unaligned_tail.len()],
            &unaligned_tail,
        ),
    ]);
    assert_ne!(unaligned_blob.len() % 16384, 0);
    let unaligned_path = dir.join("unaligned_eof.safetensors");
    std::fs::write(&unaligned_path, &unaligned_blob).unwrap();
    let unaligned_loaded =
        load_safetensors_lazy_mode(&unaligned_path, 1).expect("unaligned eof nocache load");
    assert_eq!(
        unaligned_loaded["small"].to_uint32().unwrap().as_ref(),
        small.as_slice()
    );
    assert_eq!(
        unaligned_loaded["unaligned_tail"].to_uint8().unwrap(),
        unaligned_tail
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Pinned passthrough file handles must survive atomic replacement of the source
/// shard on disk: once provenance is recorded, both `read_passthrough_bytes` and
/// `save_safetensors_sharded` must emit v1 bytes (never v2), AND
/// `record_passthrough_sources_verified` must reject a pre-load identity that no
/// longer matches the replaced file.
#[test]
fn passthrough_pinned_handle_survives_atomic_source_replacement() {
    let base = std::env::temp_dir().join(format!(
        "st_passthrough_replace_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let src_dir = base.join("src");
    let out_dir = base.join("out");
    std::fs::create_dir_all(&src_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    // > 1 MiB BF16 tensor so the default raw-passthrough threshold (1 MiB) fires.
    const ROWS: i64 = 1024;
    const COLS: i64 = 520;
    const NUMEL: usize = (ROWS * COLS) as usize;
    let v1_bits: Vec<u16> = (0..NUMEL)
        .map(|i| 0x3F80u16 ^ ((i & 0x007F) as u16))
        .collect();
    let v2_bits: Vec<u16> = (0..NUMEL)
        .map(|i| 0x4100u16 ^ ((i & 0x007F) as u16))
        .collect();
    let sentinel_bits: Vec<u16> = vec![0xBF80u16; NUMEL];
    assert_ne!(v1_bits, v2_bits);
    assert_ne!(v1_bits, sentinel_bits);

    let src_path = src_dir.join("model.safetensors");
    {
        let mut t = HashMap::new();
        t.insert(
            "w".to_string(),
            MxArray::from_bfloat16(&v1_bits, &[ROWS, COLS]).unwrap(),
        );
        save_safetensors(&src_path, &mut t, None).unwrap();
    }

    // Capture pre-load identity, lazy-load v1, and record pinned passthrough.
    let pre_id = FileIdentity::from_path(&src_path).unwrap();
    let loaded_v1 = load_safetensors_lazy(&src_path).unwrap();
    let mut prov = HashMap::new();
    record_passthrough_sources_verified(&src_path, &pre_id, &loaded_v1, &mut prov).unwrap();
    assert_eq!(prov.len(), 1);

    let arr_v1 = loaded_v1.get("w").unwrap();
    let entry = prov.get(&(arr_v1.as_raw_ptr() as usize)).unwrap();
    assert!(entry.matches(arr_v1));
    assert!(
        entry.source.file.is_some(),
        "recorded passthrough source must pin an open File handle"
    );

    let mut dest_passthrough = HashMap::new();
    dest_passthrough.insert("w".to_string(), entry.source.clone());

    // Atomically replace `src_path` on disk with same-sized shard v2.
    let v2_tmp = src_dir.join("model.safetensors.v2.tmp");
    {
        let mut t = HashMap::new();
        t.insert(
            "w".to_string(),
            MxArray::from_bfloat16(&v2_bits, &[ROWS, COLS]).unwrap(),
        );
        save_safetensors(&v2_tmp, &mut t, None).unwrap();
    }
    assert_eq!(
        std::fs::metadata(&v2_tmp).unwrap().len(),
        std::fs::metadata(&src_path).unwrap().len(),
        "v1 and v2 shards must have identical byte length"
    );
    std::fs::rename(&v2_tmp, &src_path).unwrap();

    // Confirm on-disk path now serves v2.
    let disk_after = SafeTensorsFile::load(&src_path)
        .unwrap()
        .load_tensors(&src_path)
        .unwrap();
    assert_eq!(
        disk_after["w"].to_uint16_native().unwrap(),
        v2_bits,
        "on-disk path must now contain v2"
    );

    // On Unix, verifying the stale pre-load identity against the replaced path
    // must detect the concurrent replacement and reject passthrough recording.
    #[cfg(unix)]
    {
        let mut rejected = HashMap::new();
        let verify_res =
            record_passthrough_sources_verified(&src_path, &pre_id, &loaded_v1, &mut rejected);
        assert!(
            verify_res.is_err(),
            "record_passthrough_sources_verified must reject a concurrently replaced shard"
        );
        assert!(rejected.is_empty());
    }

    // Direct raw read from pinned PassthroughSource must return exact v1 bytes.
    let expected_v1_bytes: Vec<u8> = v1_bits.iter().flat_map(|&x| x.to_le_bytes()).collect();
    let pinned_bytes = read_passthrough_bytes(&dest_passthrough["w"]).unwrap();
    assert_eq!(
        pinned_bytes, expected_v1_bytes,
        "pinned passthrough read must return v1 bytes, not replaced v2"
    );

    // Save through `save_safetensors_sharded` using a sentinel array in `tensors`
    // (same shape/dtype, different bits) so we prove the writer actually took the
    // raw-passthrough path AND read the pinned v1 inode (not v2, not sentinel).
    let mut tensors_for_save = HashMap::new();
    tensors_for_save.insert(
        "w".to_string(),
        MxArray::from_bfloat16(&sentinel_bits, &[ROWS, COLS]).unwrap(),
    );
    save_safetensors_sharded(&out_dir, &mut tensors_for_save, Some(&dest_passthrough)).unwrap();

    let saved_path = out_dir.join("model.safetensors");
    let saved = SafeTensorsFile::load(&saved_path)
        .unwrap()
        .load_tensors(&saved_path)
        .unwrap();
    assert_eq!(
        saved["w"].to_uint16_native().unwrap(),
        v1_bits,
        "saved passthrough output must match v1 byte-for-byte, not replaced v2 or fallback sentinel"
    );

    std::fs::remove_dir_all(&base).ok();
}

/// Saving with passthrough directly over the source file path (or a symlink
/// aliasing the source inode) must fail BEFORE `File::create` can truncate the
/// source file on disk.
#[test]
fn save_safetensors_rejects_passthrough_source_dest_alias_without_truncating() {
    let base = std::env::temp_dir().join(format!(
        "st_passthrough_alias_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let src_dir = base.join("src");
    std::fs::create_dir_all(&src_dir).unwrap();

    const ROWS: i64 = 1024;
    const COLS: i64 = 520;
    const NUMEL: usize = (ROWS * COLS) as usize;
    let v1_bits: Vec<u16> = (0..NUMEL)
        .map(|i| 0x3F80u16 ^ ((i & 0x00FF) as u16))
        .collect();

    let src_path = src_dir.join("model.safetensors");
    {
        let mut t = HashMap::new();
        t.insert(
            "w".to_string(),
            MxArray::from_bfloat16(&v1_bits, &[ROWS, COLS]).unwrap(),
        );
        save_safetensors(&src_path, &mut t, None).unwrap();
    }
    let original_bytes = std::fs::read(&src_path).unwrap();

    let mut loaded = load_safetensors_lazy(&src_path).unwrap();
    let mut prov = HashMap::new();
    record_passthrough_sources(&src_path, &loaded, &mut prov).unwrap();
    assert_eq!(prov.len(), 1);

    let mut dest_passthrough = HashMap::new();
    let arr = loaded.get("w").unwrap();
    let entry = prov.get(&(arr.as_raw_ptr() as usize)).unwrap();
    dest_passthrough.insert("w".to_string(), entry.source.clone());

    // Direct overwrite of the exact source path must fail and leave the file intact.
    let direct_res = save_safetensors_sharded(&src_dir, &mut loaded, Some(&dest_passthrough));
    assert!(
        direct_res.is_err(),
        "saving passthrough directly over its source file must return Err"
    );
    assert_eq!(
        std::fs::read(&src_path).unwrap(),
        original_bytes,
        "source file must remain completely intact (not truncated) after rejected alias save"
    );

    // Symlink pointing at the source file must also be rejected without truncating.
    #[cfg(unix)]
    {
        let link_dir = base.join("link_out");
        std::fs::create_dir_all(&link_dir).unwrap();
        let link_path = link_dir.join("model.safetensors");
        std::os::unix::fs::symlink(&src_path, &link_path).unwrap();

        let link_res = save_safetensors_sharded(&link_dir, &mut loaded, Some(&dest_passthrough));
        assert!(
            link_res.is_err(),
            "saving passthrough through a symlink aliasing its source inode must return Err"
        );
        assert_eq!(
            std::fs::read(&src_path).unwrap(),
            original_bytes,
            "source file must remain completely intact after rejected symlink alias save"
        );
    }

    std::fs::remove_dir_all(&base).ok();
}

/// Filtered SafeTensors loading from an already-open pinned `File` handle must
/// keep reading the original inode after the path on disk is atomically replaced.
#[test]
fn safetensors_filtered_load_from_pinned_file_survives_atomic_replacement() {
    let base = std::env::temp_dir().join(format!(
        "st_pinned_filtered_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&base).unwrap();

    let path = base.join("codec.safetensors");
    {
        let mut v1 = HashMap::new();
        v1.insert(
            "decoder.weight".to_string(),
            MxArray::from_float32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap(),
        );
        v1.insert(
            "encoder.weight".to_string(),
            MxArray::from_float32(&[10.0, 20.0, 30.0, 40.0], &[2, 2]).unwrap(),
        );
        save_safetensors(&path, &mut v1, None).unwrap();
    }

    // Open once, read decoder keys from the pinned handle.
    let pinned = std::fs::File::open(&path).unwrap();
    let mut dec_file = pinned.try_clone().unwrap();
    let st_dec = SafeTensorsFile::load_from_file(&mut dec_file).unwrap();
    let dec = st_dec
        .load_tensors_filtered_from_file(&mut dec_file, |k| k.starts_with("decoder."))
        .unwrap();
    assert_eq!(dec.len(), 1);
    assert_eq!(
        dec["decoder.weight"].to_float32_vec().unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    // Atomically replace `codec.safetensors` with v2 holding different encoder weights.
    let v2_tmp = base.join("codec.safetensors.v2.tmp");
    {
        let mut v2 = HashMap::new();
        v2.insert(
            "decoder.weight".to_string(),
            MxArray::from_float32(&[9.0, 9.0, 9.0, 9.0], &[2, 2]).unwrap(),
        );
        v2.insert(
            "encoder.weight".to_string(),
            MxArray::from_float32(&[90.0, 90.0, 90.0, 90.0], &[2, 2]).unwrap(),
        );
        save_safetensors(&v2_tmp, &mut v2, None).unwrap();
    }
    std::fs::rename(&v2_tmp, &path).unwrap();

    // Later lazy encoder load from the same pinned handle must still read v1.
    let mut enc_file = pinned.try_clone().unwrap();
    let st_enc = SafeTensorsFile::load_from_file(&mut enc_file).unwrap();
    let enc = st_enc
        .load_tensors_filtered_from_file(&mut enc_file, |k| k.starts_with("encoder."))
        .unwrap();
    assert_eq!(enc.len(), 1);
    assert_eq!(
        enc["encoder.weight"].to_float32_vec().unwrap(),
        vec![10.0, 20.0, 30.0, 40.0],
        "pinned filtered SafeTensors read must see v1 encoder weights, not replaced v2"
    );

    std::fs::remove_dir_all(&base).ok();
}

#[test]
fn checkpoint_safetensors_files_supports_official_indexed_shards_and_rejects_sidecars() {
    let base = std::env::temp_dir().join(format!(
        "st_indexed_shards_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let official_dir = base.join("official");
    let sidecar_dir = base.join("sidecar_only");
    let missing_dir = base.join("missing_shard");
    std::fs::create_dir_all(&official_dir).unwrap();
    std::fs::create_dir_all(&sidecar_dir).unwrap();
    std::fs::create_dir_all(&missing_dir).unwrap();

    // Official HF Qwen/Qwen-Image-2.1-PE-{T2I,I2I} layout: model-00001.safetensors .. model-00004.safetensors + index
    for i in 1..=4 {
        std::fs::write(official_dir.join(format!("model-{i:05}.safetensors")), b"x").unwrap();
    }
    std::fs::write(
        official_dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"model-00001.safetensors","b":"model-00002.safetensors","c":"model-00003.safetensors","d":"model-00004.safetensors"}}"#,
    )
    .unwrap();

    let resolved =
        checkpoint_safetensors_files(&official_dir).expect("official indexed shards must resolve");
    let names: Vec<String> = resolved
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
        .collect();
    assert_eq!(
        names,
        vec![
            "model-00001.safetensors",
            "model-00002.safetensors",
            "model-00003.safetensors",
            "model-00004.safetensors",
        ]
    );

    // Sidecar-only index pointing to vision.safetensors must NOT be accepted.
    std::fs::write(sidecar_dir.join("vision.safetensors"), b"x").unwrap();
    std::fs::write(
        sidecar_dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"visual.patch":"vision.safetensors"}}"#,
    )
    .unwrap();
    let sidecar_resolved =
        checkpoint_safetensors_files(&sidecar_dir).expect("sidecar dir scan succeeds");
    assert!(
        sidecar_resolved.is_empty(),
        "sidecar-only index must return empty shard list"
    );

    // Canonical index referencing a missing shard must error clearly.
    std::fs::write(missing_dir.join("model-00001.safetensors"), b"x").unwrap();
    std::fs::write(
        missing_dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"model-00001.safetensors","b":"model-00002.safetensors"}}"#,
    )
    .unwrap();
    let missing_err =
        checkpoint_safetensors_files(&missing_dir).expect_err("missing shard in index must error");
    assert!(
        missing_err.to_string().contains("missing shard"),
        "unexpected error: {missing_err}"
    );

    std::fs::remove_dir_all(&base).ok();
}
