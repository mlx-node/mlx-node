//! Offline pure-Rust converter that quantizes selected dense BF16 projections
//! of a Qwen4 safetensors checkpoint (e.g. `Qwen4-35B-A3B-NVFP4`) to MXFP8
//! (`U32 [N, K/4]` packed E4M3 weights + `U8 [N, K/32]` ceiling-E8M0 scales).
//!
//! Usage:
//!   quantize_qwen4_mxfp8 <src_dir> <dst_dir> [--copy] [--quantize-hc] [--quantize-ple]
//!
//! Untouched shards are hard-linked by default (or copied with `--copy`).
//! Modified shards stream untouched tensors verbatim via an 8 MiB buffer and
//! emit contiguous, 8-byte-aligned safetensors files with updated
//! `model.safetensors.index.json` and `config.json`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_core::quant::mxfp8_weight::encode_bf16_rows_mxfp8;
use serde::Deserialize;
use serde_json::{Map, Value, json};

const COPY_BUF_BYTES: usize = 8 << 20; // 8 MiB streaming copy buffer
const MAX_HEADER_BYTES: u64 = 64 << 20;

#[derive(Deserialize)]
struct TensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct CliArgs {
    src_dir: PathBuf,
    dst_dir: PathBuf,
    copy_untouched: bool,
    quantize_hc: bool,
    quantize_ple: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut positional: Vec<String> = Vec::new();
    let mut copy_untouched = false;
    let mut quantize_hc = false;
    let mut quantize_ple = false;

    for arg in env::args().skip(1) {
        match arg.as_str() {
            "--copy" => copy_untouched = true,
            "--quantize-hc" => quantize_hc = true,
            "--quantize-ple" => quantize_ple = true,
            "-h" | "--help" => {
                return Err(
                    "Usage: quantize_qwen4_mxfp8 <src_dir> <dst_dir> [--copy] [--quantize-hc] [--quantize-ple]"
                        .to_string(),
                );
            }
            other if other.starts_with('-') => {
                return Err(format!("Unknown flag: {other}"));
            }
            _ => positional.push(arg),
        }
    }
    if positional.len() != 2 {
        return Err(
            "Usage: quantize_qwen4_mxfp8 <src_dir> <dst_dir> [--copy] [--quantize-hc] [--quantize-ple]"
                .to_string(),
        );
    }
    Ok(CliArgs {
        src_dir: PathBuf::from(&positional[0]),
        dst_dir: PathBuf::from(&positional[1]),
        copy_untouched,
        quantize_hc,
        quantize_ple,
    })
}

fn strip_prefix_key(raw: &str) -> &str {
    raw.strip_prefix("model.language_model.")
        .or_else(|| raw.strip_prefix("language_model.model."))
        .or_else(|| raw.strip_prefix("language_model."))
        .or_else(|| raw.strip_prefix("model."))
        .unwrap_or(raw)
}

fn should_quantize(
    raw_name: &str,
    dtype: &str,
    shape: &[usize],
    quantize_hc: bool,
    quantize_ple: bool,
) -> bool {
    if dtype != "BF16"
        || shape.len() != 2
        || shape[0] == 0
        || shape[1] < 32
        || !shape[1].is_multiple_of(32)
    {
        return false;
    }
    let stripped = strip_prefix_key(raw_name);
    // Explicitly keep untouched: vision, MTP, routed experts (NVFP4), PLE n-gram
    // embeddings (FP8), token embeddings, indexer, routers, a/b gates, conv1d, norms.
    if stripped.starts_with("visual.")
        || stripped.starts_with("vision_tower.")
        || stripped.starts_with("mtp.")
        || stripped.contains(".experts.")
        || stripped.contains(".ple_embedding.")
        || stripped == "embed_tokens.weight"
    {
        return false;
    }
    if stripped == "lm_head.weight" {
        return true;
    }
    if stripped.starts_with("layers.") {
        // Default target set (aligned with Unsloth Dynamic v3.1 + Official Qwen4 FP8):
        // - linear_attn.{in_proj_qkv,in_proj_z,out_proj}.weight
        // - self_attn.{q_proj,k_proj,v_proj,o_proj}.weight
        // - mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight
        if stripped.ends_with(".linear_attn.in_proj_qkv.weight")
            || stripped.ends_with(".linear_attn.in_proj_z.weight")
            || stripped.ends_with(".linear_attn.out_proj.weight")
            || stripped.ends_with(".self_attn.q_proj.weight")
            || stripped.ends_with(".self_attn.k_proj.weight")
            || stripped.ends_with(".self_attn.v_proj.weight")
            || stripped.ends_with(".self_attn.o_proj.weight")
            || stripped.ends_with(".mlp.shared_expert.gate_proj.weight")
            || stripped.ends_with(".mlp.shared_expert.up_proj.weight")
            || stripped.ends_with(".mlp.shared_expert.down_proj.weight")
        {
            return true;
        }
        if quantize_ple
            && (stripped.ends_with(".ple.key_proj.weight")
                || stripped.ends_with(".ple.value_proj.weight"))
        {
            return true;
        }
        if quantize_hc
            && (stripped.contains(".attn_hyper_connection.")
                || stripped.contains(".mlp_hyper_connection."))
            && stripped.ends_with(".weight")
        {
            return true;
        }
    }
    quantize_hc && stripped.starts_with("hyper_connection_mixer.") && stripped.ends_with(".weight")
}

enum OutItem {
    Verbatim {
        name: String,
        dtype: String,
        shape: Vec<usize>,
        src_offset: u64,
        bytes: u64,
    },
    QuantWeight {
        name: String,
        scales_name: String,
        shape: Vec<usize>,
        src_offset: u64,
        src_bytes: u64,
        k: usize,
        bytes: u64,
    },
    QuantScales {
        name: String,
        shape: Vec<usize>,
        bytes: u64,
    },
}

impl OutItem {
    fn name(&self) -> &str {
        match self {
            Self::Verbatim { name, .. }
            | Self::QuantWeight { name, .. }
            | Self::QuantScales { name, .. } => name,
        }
    }

    fn dtype(&self) -> &str {
        match self {
            Self::Verbatim { dtype, .. } => dtype,
            Self::QuantWeight { .. } => "U32",
            Self::QuantScales { .. } => "U8",
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Verbatim { shape, .. }
            | Self::QuantWeight { shape, .. }
            | Self::QuantScales { shape, .. } => shape,
        }
    }

    fn bytes(&self) -> u64 {
        match self {
            Self::Verbatim { bytes, .. }
            | Self::QuantWeight { bytes, .. }
            | Self::QuantScales { bytes, .. } => *bytes,
        }
    }
}

struct ShardSummary {
    quantized_tensors: usize,
    added_scales: Vec<String>,
    src_data_bytes: u64,
    dst_data_bytes: u64,
    rewritten: bool,
}

struct ParsedHeader {
    data_base: u64,
    metadata: Option<Value>,
    tensors: Vec<(String, TensorHeader)>,
}

fn read_header(path: &Path) -> Result<ParsedHeader, String> {
    let mut f = File::open(path).map_err(|e| format!("open '{}': {e}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len '{}': {e}", path.display()))?;
    let hdr_len = u64::from_le_bytes(len_buf);
    if hdr_len == 0 || hdr_len > MAX_HEADER_BYTES {
        return Err(format!(
            "invalid header length {hdr_len} in '{}'",
            path.display()
        ));
    }
    let mut hdr_bytes = vec![0u8; hdr_len as usize];
    f.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("read header '{}': {e}", path.display()))?;
    let obj: Map<String, Value> = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| format!("parse header JSON '{}': {e}", path.display()))?;

    let mut metadata: Option<Value> = None;
    let mut tensors = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        if k == "__metadata__" {
            metadata = Some(v);
            continue;
        }
        let th: TensorHeader = serde_json::from_value(v)
            .map_err(|e| format!("parse tensor '{k}' in '{}': {e}", path.display()))?;
        tensors.push((k, th));
    }
    tensors.sort_by_key(|(_, h)| h.data_offsets[0]);
    let data_base = 8u64
        .checked_add(hdr_len)
        .ok_or_else(|| format!("header offset overflow in '{}'", path.display()))?;
    Ok(ParsedHeader {
        data_base,
        metadata,
        tensors,
    })
}

fn link_or_copy(src: &Path, dst: &Path, force_copy: bool) -> Result<(), String> {
    if dst.exists() {
        fs::remove_file(dst).map_err(|e| format!("remove existing '{}': {e}", dst.display()))?;
    }
    if !force_copy && fs::hard_link(src, dst).is_ok() {
        return Ok(());
    }
    fs::copy(src, dst)
        .map(|_| ())
        .map_err(|e| format!("copy '{}' -> '{}': {e}", src.display(), dst.display()))
}

fn process_shard(
    src_path: &Path,
    dst_path: &Path,
    args: &CliArgs,
    copy_buf: &mut [u8],
) -> Result<ShardSummary, String> {
    let ParsedHeader {
        data_base,
        metadata,
        tensors,
    } = read_header(src_path)?;
    let src_data_bytes: u64 = tensors
        .iter()
        .map(|(_, h)| h.data_offsets[1].saturating_sub(h.data_offsets[0]))
        .sum();

    let mut has_target = false;
    for (name, h) in &tensors {
        if should_quantize(
            name,
            &h.dtype,
            &h.shape,
            args.quantize_hc,
            args.quantize_ple,
        ) {
            has_target = true;
            break;
        }
    }

    if !has_target {
        link_or_copy(src_path, dst_path, args.copy_untouched)?;
        return Ok(ShardSummary {
            quantized_tensors: 0,
            added_scales: Vec::new(),
            src_data_bytes,
            dst_data_bytes: src_data_bytes,
            rewritten: false,
        });
    }

    // Partition output entries into 8-byte-multiple entries first (preserving
    // original file order, keeping every large matrix & MXFP8 tensor strictly
    // 8-byte aligned with zero gaps) followed by any non-8-byte-multiple
    // entries (e.g. 4-byte F32 scalars) at the tail.
    let mut aligned_items: Vec<OutItem> = Vec::with_capacity(tensors.len() + 32);
    let mut tail_items: Vec<OutItem> = Vec::new();
    let mut added_scales: Vec<String> = Vec::new();
    let mut quantized_tensors = 0usize;

    for (name, h) in tensors {
        let orig_bytes = h.data_offsets[1]
            .checked_sub(h.data_offsets[0])
            .ok_or_else(|| format!("invalid data_offsets for '{name}'"))?;
        if should_quantize(
            &name,
            &h.dtype,
            &h.shape,
            args.quantize_hc,
            args.quantize_ple,
        ) {
            let n = h.shape[0];
            let k = h.shape[1];
            let expected_bf16 = (n as u64)
                .checked_mul(k as u64)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| format!("size overflow for '{name}'"))?;
            if orig_bytes != expected_bf16 {
                return Err(format!(
                    "BF16 tensor '{name}' byte length {orig_bytes} != expected {expected_bf16}"
                ));
            }
            let stem = name
                .strip_suffix(".weight")
                .ok_or_else(|| format!("target tensor '{name}' does not end with .weight"))?;
            let scales_name = format!("{stem}.scales");
            let w_bytes = (n as u64) * (k as u64);
            let s_bytes = (n as u64) * ((k / 32) as u64);
            quantized_tensors += 1;
            added_scales.push(scales_name.clone());

            aligned_items.push(OutItem::QuantWeight {
                name,
                scales_name: scales_name.clone(),
                shape: vec![n, k / 4],
                src_offset: h.data_offsets[0],
                src_bytes: orig_bytes,
                k,
                bytes: w_bytes,
            });
            let sc_item = OutItem::QuantScales {
                name: scales_name,
                shape: vec![n, k / 32],
                bytes: s_bytes,
            };
            if s_bytes.is_multiple_of(8) {
                aligned_items.push(sc_item);
            } else {
                tail_items.push(sc_item);
            }
        } else {
            let item = OutItem::Verbatim {
                name,
                dtype: h.dtype,
                shape: h.shape,
                src_offset: h.data_offsets[0],
                bytes: orig_bytes,
            };
            if orig_bytes.is_multiple_of(8) {
                aligned_items.push(item);
            } else {
                tail_items.push(item);
            }
        }
    }

    let mut out_items = aligned_items;
    out_items.extend(tail_items);

    // Build contiguous safetensors JSON header and pad with ASCII spaces so
    // `8 + header_len` is 8-byte aligned.
    let mut header_map = Map::with_capacity(out_items.len() + 1);
    if let Some(meta) = metadata {
        header_map.insert("__metadata__".to_string(), meta);
    }
    let mut cur_off = 0u64;
    for item in &out_items {
        let len = item.bytes();
        let end = cur_off
            .checked_add(len)
            .ok_or_else(|| format!("output offset overflow on '{}'", item.name()))?;
        header_map.insert(
            item.name().to_string(),
            json!({
                "dtype": item.dtype(),
                "shape": item.shape(),
                "data_offsets": [cur_off, end],
            }),
        );
        cur_off = end;
    }
    let dst_data_bytes = cur_off;

    let mut header_bytes =
        serde_json::to_vec(&header_map).map_err(|e| format!("serialize header JSON: {e}"))?;
    let pad = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.resize(header_bytes.len() + pad, b' ');
    let header_len = header_bytes.len() as u64;

    // Stream output shard into an exclusively created unique temp file in the
    // destination directory, then atomically replace `dst_path` with `fs::rename`
    // (which uses `MOVEFILE_REPLACE_EXISTING` on Windows and `rename(2)` on Unix),
    // preserving both any hard-linked source inode and any previous destination
    // shard if writing or replacement fails.
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let base_name = dst_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("shard");
    let mut tmp_path = dst_path.with_file_name(format!(".{base_name}.{pid}.{nanos}.tmp"));
    let mut dst_file = None;
    for attempt in 0u32..64 {
        let candidate = if attempt == 0 {
            tmp_path.clone()
        } else {
            dst_path.with_file_name(format!(".{base_name}.{pid}.{nanos}.{attempt}.tmp"))
        };
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                tmp_path = candidate;
                dst_file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create '{}': {e}", candidate.display())),
        }
    }
    let dst_file = dst_file.ok_or_else(|| {
        format!(
            "failed to allocate unique temp file for '{}'",
            dst_path.display()
        )
    })?;
    let write_result: Result<(), String> = (|| {
        let mut src_file =
            File::open(src_path).map_err(|e| format!("open '{}': {e}", src_path.display()))?;
        let mut writer = BufWriter::with_capacity(COPY_BUF_BYTES, dst_file);

        writer
            .write_all(&header_len.to_le_bytes())
            .map_err(|e| format!("write header len: {e}"))?;
        writer
            .write_all(&header_bytes)
            .map_err(|e| format!("write header: {e}"))?;

        let mut pending_scales: HashMap<String, Vec<u8>> = HashMap::new();
        let mut written_data = 0u64;

        for item in &out_items {
            match item {
                OutItem::Verbatim {
                    name,
                    src_offset,
                    bytes,
                    ..
                } => {
                    src_file
                        .seek(SeekFrom::Start(data_base + *src_offset))
                        .map_err(|e| format!("seek '{name}': {e}"))?;
                    let mut rem = *bytes;
                    while rem > 0 {
                        let take = rem.min(copy_buf.len() as u64) as usize;
                        src_file
                            .read_exact(&mut copy_buf[..take])
                            .map_err(|e| format!("read '{name}': {e}"))?;
                        writer
                            .write_all(&copy_buf[..take])
                            .map_err(|e| format!("write '{name}': {e}"))?;
                        rem -= take as u64;
                    }
                    written_data += *bytes;
                }
                OutItem::QuantWeight {
                    name,
                    scales_name,
                    src_offset,
                    src_bytes,
                    k,
                    bytes,
                    ..
                } => {
                    src_file
                        .seek(SeekFrom::Start(data_base + *src_offset))
                        .map_err(|e| format!("seek '{name}': {e}"))?;
                    let mut raw = vec![0u8; *src_bytes as usize];
                    src_file
                        .read_exact(&mut raw)
                        .map_err(|e| format!("read '{name}': {e}"))?;
                    let (packed, scales) = encode_bf16_rows_mxfp8(&raw, *k)
                        .map_err(|e| format!("encode '{name}': {}", e.reason))?;
                    drop(raw);
                    let packed_len_bytes = (packed.len() as u64) * 4;
                    if packed_len_bytes != *bytes {
                        return Err(format!(
                            "encoded '{name}' byte length {packed_len_bytes} != expected {bytes}"
                        ));
                    }
                    for word in &packed {
                        writer
                            .write_all(&word.to_le_bytes())
                            .map_err(|e| format!("write '{name}': {e}"))?;
                    }
                    pending_scales.insert(scales_name.clone(), scales);
                    written_data += *bytes;
                }
                OutItem::QuantScales { name, bytes, .. } => {
                    let scales = pending_scales.remove(name).ok_or_else(|| {
                        format!("internal error: missing encoded scales '{name}'")
                    })?;
                    if scales.len() as u64 != *bytes {
                        return Err(format!(
                            "encoded scales '{name}' byte length {} != expected {bytes}",
                            scales.len()
                        ));
                    }
                    writer
                        .write_all(&scales)
                        .map_err(|e| format!("write '{name}': {e}"))?;
                    written_data += *bytes;
                }
            }
        }

        if !pending_scales.is_empty() {
            return Err(format!(
                "internal error: {} unwritten MXFP8 scale tensors in '{}'",
                pending_scales.len(),
                dst_path.display()
            ));
        }
        if written_data != dst_data_bytes {
            return Err(format!(
                "written data {written_data} != planned {dst_data_bytes} in '{}'",
                dst_path.display()
            ));
        }
        writer
            .flush()
            .map_err(|e| format!("flush '{}': {e}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(e) = fs::rename(&tmp_path, dst_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "rename '{}' -> '{}': {e}",
            tmp_path.display(),
            dst_path.display()
        ));
    }

    Ok(ShardSummary {
        quantized_tensors,
        added_scales,
        src_data_bytes,
        dst_data_bytes,
        rewritten: true,
    })
}

fn ensure_safe_dst_subdir(dst_sub: &Path, dst_canon: &Path) -> Result<(), String> {
    let meta = match fs::symlink_metadata(dst_sub) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("inspect '{}': {e}", dst_sub.display())),
    };
    if meta.file_type().is_symlink() {
        return Err(format!(
            "refusing to write through symlink directory '{}'",
            dst_sub.display()
        ));
    }
    if !meta.file_type().is_dir() {
        return Err(format!(
            "destination path '{}' exists and is not a directory",
            dst_sub.display()
        ));
    }
    let sub_canon = fs::canonicalize(dst_sub)
        .map_err(|e| format!("canonicalize '{}': {e}", dst_sub.display()))?;
    if !sub_canon.starts_with(dst_canon) || sub_canon == dst_canon {
        return Err(format!(
            "destination directory '{}' resolves outside destination root '{}'",
            dst_sub.display(),
            dst_canon.display()
        ));
    }
    Ok(())
}

fn ensure_safe_dst_file(dst: &Path, dst_canon: &Path) -> Result<(), String> {
    let meta = match fs::symlink_metadata(dst) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("inspect '{}': {e}", dst.display())),
    };
    if meta.file_type().is_symlink() {
        return Err(format!(
            "refusing to write through symlink '{}'",
            dst.display()
        ));
    }
    if !meta.file_type().is_file() {
        return Err(format!(
            "destination path '{}' exists and is not a regular file",
            dst.display()
        ));
    }
    let file_canon =
        fs::canonicalize(dst).map_err(|e| format!("canonicalize '{}': {e}", dst.display()))?;
    if !file_canon.starts_with(dst_canon) {
        return Err(format!(
            "destination file '{}' resolves outside destination root '{}'",
            dst.display(),
            dst_canon.display()
        ));
    }
    Ok(())
}

fn run(args: CliArgs) -> Result<(), String> {
    let t0 = Instant::now();
    if !args.src_dir.is_dir() {
        return Err(format!(
            "source directory does not exist: '{}'",
            args.src_dir.display()
        ));
    }
    let src_canon = fs::canonicalize(&args.src_dir)
        .map_err(|e| format!("canonicalize src '{}': {e}", args.src_dir.display()))?;
    if args.dst_dir.exists() {
        let dst_canon = fs::canonicalize(&args.dst_dir)
            .map_err(|e| format!("canonicalize dst '{}': {e}", args.dst_dir.display()))?;
        if src_canon == dst_canon {
            return Err(format!(
                "source and destination directories resolve to the same path: '{}'",
                src_canon.display()
            ));
        }
    }
    fs::create_dir_all(&args.dst_dir)
        .map_err(|e| format!("create dst '{}': {e}", args.dst_dir.display()))?;
    let dst_canon = fs::canonicalize(&args.dst_dir)
        .map_err(|e| format!("canonicalize dst '{}': {e}", args.dst_dir.display()))?;
    if src_canon == dst_canon {
        return Err(format!(
            "source and destination directories resolve to the same path: '{}'",
            src_canon.display()
        ));
    }
    // Preflight `tokenizer-compat` before writing any weight shards so a
    // pre-existing symlink or Windows junction redirect fails fast.
    ensure_safe_dst_subdir(&args.dst_dir.join("tokenizer-compat"), &dst_canon)?;

    let index_path = args.src_dir.join("model.safetensors.index.json");
    let has_index = index_path.is_file();

    let (mut index_json, shard_names): (Option<Value>, Vec<String>) = if has_index {
        let raw =
            fs::read(&index_path).map_err(|e| format!("read '{}': {e}", index_path.display()))?;
        let val: Value = serde_json::from_slice(&raw)
            .map_err(|e| format!("parse '{}': {e}", index_path.display()))?;
        let wm = val
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| "model.safetensors.index.json missing weight_map".to_string())?;
        let mut names = BTreeSet::new();
        for v in wm.values() {
            let shard = v
                .as_str()
                .ok_or_else(|| "invalid non-string shard entry in weight_map".to_string())?;
            names.insert(shard.to_string());
        }
        (Some(val), names.into_iter().collect())
    } else {
        let single = args.src_dir.join("model.safetensors");
        if !single.is_file() {
            return Err(format!(
                "no model.safetensors.index.json or model.safetensors in '{}'",
                args.src_dir.display()
            ));
        }
        (None, vec!["model.safetensors".to_string()])
    };

    let mut copy_buf = vec![0u8; COPY_BUF_BYTES];
    let mut total_quantized = 0usize;
    let mut total_rewritten_shards = 0usize;
    let mut total_src_bytes = 0u64;
    let mut total_dst_bytes = 0u64;
    let mut new_scale_map: BTreeMap<String, String> = BTreeMap::new();

    for (idx, shard_name) in shard_names.iter().enumerate() {
        let src_shard = args.src_dir.join(shard_name);
        let dst_shard = args.dst_dir.join(shard_name);
        if dst_shard.exists() {
            let s_c = fs::canonicalize(&src_shard)
                .map_err(|e| format!("canonicalize src shard '{}': {e}", src_shard.display()))?;
            let d_c = fs::canonicalize(&dst_shard)
                .map_err(|e| format!("canonicalize dst shard '{}': {e}", dst_shard.display()))?;
            if s_c == d_c {
                return Err(format!(
                    "source and destination shard resolve to the same file: '{}'",
                    s_c.display()
                ));
            }
        }
        let summary = process_shard(&src_shard, &dst_shard, &args, &mut copy_buf)?;
        total_quantized += summary.quantized_tensors;
        if summary.rewritten {
            total_rewritten_shards += 1;
        }
        total_src_bytes += summary.src_data_bytes;
        total_dst_bytes += summary.dst_data_bytes;
        for sc in summary.added_scales {
            new_scale_map.insert(sc, shard_name.clone());
        }
        println!(
            "[{}/{}] {shard_name}: {} ({} tensors quantized, {:.2} MiB -> {:.2} MiB)",
            idx + 1,
            shard_names.len(),
            if summary.rewritten {
                "rewritten"
            } else if args.copy_untouched {
                "copied"
            } else {
                "hard-linked"
            },
            summary.quantized_tensors,
            summary.src_data_bytes as f64 / (1024.0 * 1024.0),
            summary.dst_data_bytes as f64 / (1024.0 * 1024.0),
        );
    }

    // Write updated model.safetensors.index.json if present.
    if let Some(ref mut idx_val) = index_json {
        if let Some(wm) = idx_val.get_mut("weight_map").and_then(Value::as_object_mut) {
            for (sc_name, shard_name) in new_scale_map {
                wm.insert(sc_name, Value::String(shard_name));
            }
        }
        if let Some(obj) = idx_val.as_object_mut() {
            let meta = obj
                .entry("metadata")
                .or_insert_with(|| Value::Object(Map::new()));
            if let Some(meta_obj) = meta.as_object_mut() {
                meta_obj.insert("total_size".to_string(), Value::from(total_dst_bytes));
            }
        }
        let formatted = serde_json::to_string_pretty(idx_val)
            .map_err(|e| format!("serialize updated index JSON: {e}"))?;
        let dst_index = args.dst_dir.join("model.safetensors.index.json");
        ensure_safe_dst_file(&dst_index, &dst_canon)?;
        fs::write(&dst_index, formatted)
            .map_err(|e| format!("write model.safetensors.index.json: {e}"))?;
    }

    // Copy config.json with `"mxfp8_dense": {"bits": 8, "group_size": 32}` added.
    let src_config = args.src_dir.join("config.json");
    if src_config.is_file() {
        let raw =
            fs::read(&src_config).map_err(|e| format!("read '{}': {e}", src_config.display()))?;
        let mut cfg: Value = serde_json::from_slice(&raw)
            .map_err(|e| format!("parse '{}': {e}", src_config.display()))?;
        if let Some(obj) = cfg.as_object_mut() {
            obj.insert(
                "mxfp8_dense".to_string(),
                json!({
                    "bits": 8,
                    "group_size": 32,
                }),
            );
        }
        let formatted = serde_json::to_string_pretty(&cfg)
            .map_err(|e| format!("serialize config.json: {e}"))?;
        let dst_config = args.dst_dir.join("config.json");
        ensure_safe_dst_file(&dst_config, &dst_canon)?;
        fs::write(&dst_config, formatted).map_err(|e| format!("write config.json: {e}"))?;
    }

    // Copy all remaining non-safetensors metadata / tokenizer files and `tokenizer-compat/`.
    let entries = fs::read_dir(&args.src_dir)
        .map_err(|e| format!("read_dir '{}': {e}", args.src_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_dir() && name == "tokenizer-compat" {
            let dst_sub = args.dst_dir.join(name);
            ensure_safe_dst_subdir(&dst_sub, &dst_canon)?;
            fs::create_dir_all(&dst_sub)
                .map_err(|e| format!("create_dir_all '{}': {e}", dst_sub.display()))?;
            ensure_safe_dst_subdir(&dst_sub, &dst_canon)?;
            let sub_entries =
                fs::read_dir(&path).map_err(|e| format!("read_dir '{}': {e}", path.display()))?;
            for sub in sub_entries {
                let sub = sub.map_err(|e| format!("dir entry: {e}"))?;
                let sub_path = sub.path();
                if !sub_path.is_file() {
                    continue;
                }
                let Some(sub_name) = sub_path.file_name() else {
                    continue;
                };
                let sub_dst = dst_sub.join(sub_name);
                ensure_safe_dst_file(&sub_dst, &dst_canon)?;
                fs::copy(&sub_path, &sub_dst).map_err(|e| {
                    format!(
                        "copy '{}' -> '{}': {e}",
                        sub_path.display(),
                        sub_dst.display()
                    )
                })?;
            }
            continue;
        }
        if !path.is_file() {
            continue;
        }
        if name.ends_with(".safetensors")
            || name == "model.safetensors.index.json"
            || name == "config.json"
        {
            continue;
        }
        let dst = args.dst_dir.join(name);
        ensure_safe_dst_file(&dst, &dst_canon)?;
        fs::copy(&path, &dst)
            .map_err(|e| format!("copy '{}' -> '{}': {e}", path.display(), dst.display()))?;
    }

    let saved = total_src_bytes.saturating_sub(total_dst_bytes);
    println!(
        "Done in {:.2}s: {total_quantized} dense tensors quantized across {total_rewritten_shards}/{} shards; saved {:.2} MiB ({:.2} GiB -> {:.2} GiB).",
        t0.elapsed().as_secs_f64(),
        shard_names.len(),
        saved as f64 / (1024.0 * 1024.0),
        total_src_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        total_dst_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(())
}

fn main() {
    match parse_args().and_then(run) {
        Ok(()) => {}
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    }
}
