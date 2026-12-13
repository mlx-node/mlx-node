//! Clef-2 uses only the Qwen4 trunk. The vocabulary table supplies lexical
//! features for the joint head and is never projected over the prompt.
use super::{config, decoder::Decoder, load_plan, media, memory, weights::Store};
use crate::{
    array::MxArray,
    model_thread::{ModelThread, ResponseTx},
    models::clef::{check_cancel, encoding, head::JointHead, tokenizer},
    stream::{Stream, StreamContext},
};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits, RgbImage, metadata::Orientation};
use napi::{Error, Result};
use serde_json::Value;
use std::{
    collections::HashSet,
    io::Cursor,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

/// Cache trim threshold after a Clef-2 decision, matching Clef-1 (`qwen3_5`).
const CLEF_CLEAR_CACHE_THRESHOLD_BYTES: u64 = 512 * 1024 * 1024;
/// Desired upfront BF16 paged KV pool blocks for Clef-2 (~82 MiB for 16K ctx).
const CLEF2_POOL_DESIRED_INITIAL_BLOCKS: u32 = 128;
/// Minimum useful BF16 paged KV pool runway (~10 MiB); below this headroom,
/// Clef-2 falls back cleanly to flat KV.
const CLEF2_POOL_MIN_RUNWAY_BLOCKS: u32 = 16;
/// Conservative per-pixel transient scratch memory during image decode:
/// RGBA16 (8) + RGBA8 (4) + rotate/work buffer (4).
const CLEF2_DECODE_TRANSIENT_BYTES_PER_PIXEL: u64 = 16;
/// Cap on concurrent image decode scratch across parallel workers (128 MiB).
const CLEF2_PARALLEL_DECODE_SCRATCH_CAP_BYTES: u64 = 128 << 20;

/// Whether Clef-2 should attach a BF16 paged KV pool for `config`.
///
/// Attaches on either Metal native tiled QSA or CUDA SM 8.0+ paged QSA when
/// exact BF16 precision and supported 32-token pool / QSA geometry hold:
/// - Metal host without CUDA with native Metal tiled QSA kernel support, OR
///   CUDA SM 8.0+ with CUDA fast ops, paged CUDA enabled, and a CUDA-supported
///   paged config
/// - BF16 KV format, BF16 activations, and BF16 token embedding (so FP16 and
///   FP32 checkpoints stay on flat KV and are never silently rounded to BF16)
/// - Supported 32-token pool and tiled QSA head/indexer geometry
pub fn clef2_paged_pool_eligible(config: &config::Config, embedding_is_bf16: bool) -> bool {
    let metal_ok = crate::accelerator::host_has_metal()
        && !crate::accelerator::cuda_ops_available()
        && super::memory::metal_tiled_qsa_native_supported(config);
    let cuda_ok = super::cuda_paged_qsa_sm_supported()
        && super::cuda_qwen4_fast_enabled()
        && super::paged_cuda_enabled()
        && super::paged_config_supported(config);
    (metal_ok || cuda_ok)
        && config.kv_format == crate::transformer::KvFormat::Bf16
        && config.activation_bf16
        && embedding_is_bf16
        && matches!(config.num_attention_heads, 16 | 24)
        && config.num_key_value_heads == 2
        && config.head_dim == 256
        && config.indexer_compress_ratio == 4
        && config.indexer_n_heads == 4
        && config.indexer_head_dim == 128
        && super::paged::supports_pool_config(config)
}

/// Size Clef-2's upfront BF16 paged KV pool blocks against available device
/// headroom after accounting for [`mlx_paged_attn::RESTORE_STAGING_BYTES`]
/// (the full coordinator charge on `register_pool`). Returns `None` when
/// remaining headroom cannot cover the minimum runway so `State::open` falls
/// back cleanly to flat KV.
pub fn plan_clef2_pool_initial_blocks(
    max_blocks: u32,
    bytes_per_block: u64,
    available_headroom_bytes: u64,
) -> Option<u32> {
    if max_blocks == 0 || bytes_per_block == 0 {
        return None;
    }
    let desired = max_blocks.min(CLEF2_POOL_DESIRED_INITIAL_BLOCKS);
    let min_runway = max_blocks.min(CLEF2_POOL_MIN_RUNWAY_BLOCKS);
    let pool_budget =
        available_headroom_bytes.saturating_sub(mlx_paged_attn::RESTORE_STAGING_BYTES);
    let affordable = pool_budget / bytes_per_block;
    if affordable < u64::from(min_runway) {
        return None;
    }
    Some(affordable.clamp(u64::from(min_runway), u64::from(desired)) as u32)
}

/// Bound parallel image decode worker concurrency by probed image dimensions
/// and available memory headroom so large multi-image requests do not spike
/// transient decode scratch memory.
pub fn plan_clef2_decode_workers(
    miss_dims: &[(u32, u32)],
    cpu_parallelism: usize,
    available_headroom_bytes: Option<u64>,
) -> usize {
    if miss_dims.len() <= 1 || cpu_parallelism <= 1 {
        return 1;
    }
    let max_workers = miss_dims.len().min(cpu_parallelism.clamp(1, 8));
    let max_scratch_per_worker = miss_dims
        .iter()
        .map(|&(w, h)| {
            u64::from(w)
                .saturating_mul(u64::from(h))
                .saturating_mul(CLEF2_DECODE_TRANSIENT_BYTES_PER_PIXEL)
        })
        .max()
        .unwrap_or(0);
    if max_scratch_per_worker == 0 {
        return 1;
    }
    let budget = match available_headroom_bytes {
        Some(headroom) => (headroom / 2).min(CLEF2_PARALLEL_DECODE_SCRATCH_CAP_BYTES),
        None => CLEF2_PARALLEL_DECODE_SCRATCH_CAP_BYTES,
    };
    let mem_workers =
        usize::try_from((budget / max_scratch_per_worker).max(1)).unwrap_or(max_workers);
    max_workers.min(mem_workers).max(1)
}

fn decode_image_misses(
    miss_indices: &[usize],
    raw: &[Vec<u8>],
    rotations: &[u16],
    dims: &[(u32, u32)],
    max_pixels: usize,
    available_headroom_bytes: Option<u64>,
    cancelled: &AtomicBool,
    decoded: &mut [Option<DynamicImage>],
) -> Result<()> {
    let worker_count = if miss_indices.len() <= 1 {
        1
    } else {
        let miss_dims: Vec<(u32, u32)> = miss_indices.iter().map(|&idx| dims[idx]).collect();
        let cpu_parallelism = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4);
        plan_clef2_decode_workers(&miss_dims, cpu_parallelism, available_headroom_bytes)
    };
    if worker_count <= 1 {
        for &idx in miss_indices {
            check_cancel(cancelled)?;
            let rgb = decode_image_to_rgb(&raw[idx], rotations[idx], max_pixels)?;
            if rgb.dimensions() != dims[idx] {
                return Err(encoding::invalid("image dimensions do not match header"));
            }
            decoded[idx] = Some(DynamicImage::ImageRgb8(rgb));
        }
        return Ok(());
    }

    check_cancel(cancelled)?;
    let next_slot = std::sync::atomic::AtomicUsize::new(0);
    let mut slot_results: Vec<Option<Result<DynamicImage>>> =
        (0..miss_indices.len()).map(|_| None).collect();
    let mut worker_panicked = false;

    let worker = || -> Vec<(usize, Result<DynamicImage>)> {
        let mut local = Vec::new();
        loop {
            let slot = next_slot.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if slot >= miss_indices.len() {
                break;
            }
            if let Err(err) = check_cancel(cancelled) {
                local.push((slot, Err(err)));
                break;
            }
            let idx = miss_indices[slot];
            let res = decode_image_to_rgb(&raw[idx], rotations[idx], max_pixels).and_then(|rgb| {
                if rgb.dimensions() != dims[idx] {
                    Err(encoding::invalid("image dimensions do not match header"))
                } else {
                    Ok(DynamicImage::ImageRgb8(rgb))
                }
            });
            local.push((slot, res));
        }
        local
    };

    std::thread::scope(|scope| {
        let helper_count = worker_count.saturating_sub(1);
        let mut handles = Vec::with_capacity(helper_count);
        for _ in 0..helper_count {
            match std::thread::Builder::new()
                .name("clef2-img-dec".into())
                .spawn_scoped(scope, worker)
            {
                Ok(handle) => handles.push(handle),
                Err(err) => {
                    tracing::debug!(
                        "clef2 image decode worker spawn failed ({err}); draining on calling thread"
                    );
                    break;
                }
            }
        }
        for (slot, res) in worker() {
            slot_results[slot] = Some(res);
        }
        for handle in handles {
            match handle.join() {
                Ok(local) => {
                    for (slot, res) in local {
                        slot_results[slot] = Some(res);
                    }
                }
                Err(_) => {
                    worker_panicked = true;
                }
            }
        }
    });

    for (slot, maybe_res) in slot_results.into_iter().enumerate() {
        let res = maybe_res.ok_or_else(|| {
            check_cancel(cancelled).err().unwrap_or_else(|| {
                if worker_panicked {
                    Error::from_reason("clef2 image decode worker thread panicked")
                } else {
                    encoding::invalid("image payload is invalid")
                }
            })
        })?;
        decoded[miss_indices[slot]] = Some(res?);
    }
    if worker_panicked {
        return Err(Error::from_reason(
            "clef2 image decode worker thread panicked",
        ));
    }
    check_cancel(cancelled)?;
    Ok(())
}

pub(crate) struct Decide {
    pub request: encoding::Request,
    pub cancelled: Arc<AtomicBool>,
    pub reply: ResponseTx<String>,
}

struct State {
    decoder: Decoder,
    tokenizer: tokenizer::ClefTokenizer,
    head: JointHead,
    vision: media::Vision,
    ceiling: u64,
    next_seq_id: u32,
    pool_guard: Option<crate::cache_limit::PoolCacheLimitGuard>,
}

impl Drop for State {
    fn drop(&mut self) {
        if let Some(adapter) = self.decoder.paged.as_mut() {
            super::paged::drain_paged_writes_before_release(adapter);
            let _ = adapter.release_request();
        }
    }
}

fn is_gguf_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
}

fn directory(path: &Path) -> &Path {
    if is_gguf_path(path) {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    } else {
        path
    }
}

fn is_qwen4_model_type(raw: &Value) -> bool {
    matches!(
        raw["model_type"].as_str(),
        Some("qwen4_moe" | "qwen4_exp" | "qwen4_moe_text" | "qwen4_exp_text")
    )
}

fn has_sidecars(dir: &Path) -> bool {
    if dir.join("joint_head_config.json").is_file() || dir.join("joint_head.safetensors").is_file()
    {
        return true;
    }
    let config = dir.join("config.json");
    if !config.is_file() {
        return false;
    }
    let Ok(bytes) = std::fs::read(config) else {
        return false;
    };
    serde_json::from_slice::<Value>(&bytes)
        .ok()
        .is_some_and(|raw| is_qwen4_model_type(&raw))
}

fn logical_parent_dir(dir: &Path) -> Option<PathBuf> {
    dir.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .or_else(|| {
            let abs = if dir.is_absolute() {
                dir.to_path_buf()
            } else {
                std::env::current_dir().ok()?.join(dir)
            };
            abs.canonicalize()
                .ok()
                .unwrap_or(abs)
                .parent()
                .map(Path::to_path_buf)
        })
}

/// Directory containing Clef-2 sidecars (`config.json`, `joint_head*`,
/// `tiktoken.model`). Checks logical sibling, logical parent, canonical
/// sibling, then canonical parent (deduplicated by canonical path) when
/// `path` is a `.gguf` file — covering both cross-volume Locate managed
/// bundles (sidecars in logical managed folder) and bare symlinks pointing
/// to a complete external Clef-2 checkpoint.
fn sidecar_dir(path: &Path) -> PathBuf {
    let dir = directory(path);
    if !is_gguf_path(path) {
        return dir.to_path_buf();
    }
    let logical_parent = logical_parent_dir(dir);
    let canonical = path.canonicalize().ok();
    let canonical_sibling = canonical
        .as_deref()
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);
    let canonical_parent = canonical_sibling
        .as_deref()
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);

    let mut seen: HashSet<PathBuf> = HashSet::with_capacity(4);
    for candidate in [
        Some(dir.to_path_buf()),
        logical_parent,
        canonical_sibling,
        canonical_parent,
    ]
    .into_iter()
    .flatten()
    {
        let key = candidate
            .canonicalize()
            .unwrap_or_else(|_| candidate.clone());
        if !seen.insert(key) {
            continue;
        }
        if has_sidecars(&candidate) {
            return candidate;
        }
    }
    dir.to_path_buf()
}

/// Parse a `*-NNNNN-of-MMMMM.gguf` split suffix into `(part, count)`.
fn gguf_split_part(path: &Path) -> Option<(u32, u32)> {
    let stem = path.file_stem()?.to_str()?;
    let suffix_len = 1 + 5 + 4 + 5; // "-00001-of-00002"
    if stem.len() <= suffix_len {
        return None;
    }
    let suffix = stem.get(stem.len() - suffix_len..)?;
    let bytes = suffix.as_bytes();
    if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
        return None;
    }
    let part_str = &suffix[1..6];
    let count_str = &suffix[10..15];
    if !part_str.bytes().all(|b| b.is_ascii_digit())
        || !count_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let part: u32 = part_str.parse().ok()?;
    let count: u32 = count_str.parse().ok()?;
    (count >= 2 && (1..=count).contains(&part)).then_some((part, count))
}

fn split_shard2_stem(path: &Path) -> Option<String> {
    let (1, count) = gguf_split_part(path)? else {
        return None;
    };
    let stem = path.file_stem()?.to_str()?;
    let prefix = stem.strip_suffix(&format!("-00001-of-{count:05}"))?;
    Some(format!("{prefix}-00002-of-{count:05}"))
}

fn has_gguf_stem_in_dir(dir: &Path, expected_stem: &str) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_file()
            && is_gguf_path(&path)
            && path.file_stem().and_then(|s| s.to_str()) == Some(expected_stem)
    })
}

fn has_engram_dir(dir: &Path) -> bool {
    dir.join("engram").is_dir()
        || logical_parent_dir(dir).is_some_and(|parent| parent.join("engram").is_dir())
}

/// Resolve the path passed to `Store::open` / `Store::open_descriptors`.
///
/// Handles both bare symlinks preserving the `-00001-of-MMMMM` split suffix
/// (when neither shard 2 nor a local `engram/` sidecar sits beside the
/// symlink) and renamed symlinks pointing to a canonical split shard 1 whose
/// sibling shard 2 or `engram/` sidecar lives beside the canonical target.
fn resolve_weight_target(target: &Path) -> PathBuf {
    if !is_gguf_path(target) {
        return target.to_path_buf();
    }
    let dir = directory(target);
    if let Some(local_shard2_stem) = split_shard2_stem(target)
        && (has_gguf_stem_in_dir(dir, &local_shard2_stem) || has_engram_dir(dir))
    {
        return target.to_path_buf();
    }
    let Ok(canonical) = target.canonicalize() else {
        return target.to_path_buf();
    };
    if canonical == target || !is_gguf_path(&canonical) {
        return target.to_path_buf();
    }
    if let Some(canon_shard2_stem) = split_shard2_stem(&canonical) {
        let canon_dir = directory(&canonical);
        if has_gguf_stem_in_dir(canon_dir, &canon_shard2_stem) || has_engram_dir(canon_dir) {
            return canonical;
        }
    }
    target.to_path_buf()
}

fn is_mmproj_name(path: &Path) -> bool {
    path.file_name().is_some_and(|name| {
        let s = name.to_string_lossy();
        s.get(..6)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("mmproj"))
    })
}

fn collect_primary_ggufs(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if !path.is_file() || !is_gguf_path(&path) || is_mmproj_name(&path) {
            continue;
        }
        if let Some((part, _)) = gguf_split_part(&path)
            && part > 1
        {
            continue;
        }
        found.push(path);
    }
    found.sort();
    Ok(found)
}

/// Resolve the checkpoint backbone target from either an explicit `.gguf` file
/// or a checkpoint directory (safetensors, root single/split GGUF, or a single
/// quant subdirectory such as `UD-Q6_K/` beside `engram/`).
fn discover_target(path: &Path) -> Result<PathBuf> {
    if !path.is_dir()
        || path.join("model.safetensors.index.json").exists()
        || path.join("model.safetensors").exists()
    {
        return Ok(path.to_path_buf());
    }
    let mut primary = collect_primary_ggufs(path)?;
    if primary.is_empty() {
        let mut subdirs = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let Ok(entry) = entry else {
                continue;
            };
            let sub = entry.path();
            if !sub.is_dir() {
                continue;
            }
            let Some(name) = sub.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.') || name.eq_ignore_ascii_case("engram") {
                continue;
            }
            subdirs.push(sub);
        }
        subdirs.sort();
        for sub in subdirs {
            if let Ok(mut found) = collect_primary_ggufs(&sub) {
                primary.append(&mut found);
            }
        }
    }
    match primary.len() {
        0 => Err(Error::from_reason(
            "Clef-2 backbone is missing or incomplete",
        )),
        1 => Ok(primary.remove(0)),
        _ => Err(Error::from_reason(
            "Specify the Clef-2 GGUF file explicitly",
        )),
    }
}

fn is_qwen4_gguf_file(path: &Path) -> bool {
    let Ok(gguf) = crate::utils::gguf::parse_gguf(path) else {
        return false;
    };
    gguf.metadata
        .get("general.architecture")
        .and_then(crate::utils::gguf::GgufMetaValue::as_str)
        == Some("qwen4exp")
}

pub fn is_checkpoint(path: &Path) -> Result<bool> {
    let dir = sidecar_dir(path);
    let config = dir.join("config.json");
    if !config.is_file() {
        return Ok(false);
    }
    let Ok(bytes) = std::fs::read(config) else {
        return Ok(false);
    };
    let Ok(raw) = serde_json::from_slice::<Value>(&bytes) else {
        return Ok(false);
    };
    if !is_qwen4_model_type(&raw) {
        return Ok(false);
    }
    if is_gguf_path(path) && path.is_file() && !is_qwen4_gguf_file(path) {
        return Ok(false);
    }
    if !dir.join("joint_head_config.json").is_file()
        || !dir.join("joint_head.safetensors").is_file()
    {
        return Err(Error::from_reason("Clef-2 requires both joint head assets"));
    }
    if dir.join("clair_head_config.json").exists() || dir.join("clair_head.safetensors").exists() {
        return Err(Error::from_reason("Ambiguous CLEF and Clairic checkpoint"));
    }
    Ok(true)
}

fn trim_clef_cache() {
    if crate::accelerator::cuda_ops_available() {
        let cache_bytes = crate::array::get_cache_memory();
        let caps = crate::accelerator::caps();
        let should_clear = if caps.is_unified_memory && caps.total_device_bytes > 0 {
            let active_plus_cache = crate::array::get_active_memory() + cache_bytes;
            let threshold = (caps.total_device_bytes.saturating_mul(3) / 4) as f64;
            active_plus_cache > threshold
        } else {
            cache_bytes > CLEF_CLEAR_CACHE_THRESHOLD_BYTES as f64
        };
        if should_clear {
            crate::array::clear_cache();
        }
    } else {
        let _ = crate::array::trim_cache_if_above(
            CLEF_CLEAR_CACHE_THRESHOLD_BYTES,
            CLEF_CLEAR_CACHE_THRESHOLD_BYTES / 2,
        );
    }
}

/// Parse an ASCII case-insensitive `data:<content_type>;base64,<payload>` URI.
fn parse_data_uri(uri: &str) -> std::result::Result<(&str, &str), &'static str> {
    let rest = uri
        .get(..5)
        .filter(|prefix| prefix.eq_ignore_ascii_case("data:"))
        .and_then(|_| uri.get(5..))
        .ok_or("image must be an embedded base64 data URL")?;
    let semi = rest
        .find(';')
        .ok_or("image must be an embedded base64 data URL")?;
    let content_type = &rest[..semi];
    if content_type.is_empty() || content_type.contains(',') {
        return Err("image must be an embedded base64 data URL");
    }
    let after_semi = &rest[semi + 1..];
    let payload = after_semi
        .get(..7)
        .filter(|prefix| prefix.eq_ignore_ascii_case("base64,"))
        .and_then(|_| after_semi.get(7..))
        .ok_or("image must be an embedded base64 data URL")?;
    Ok((content_type, payload))
}

fn canonical_content_type(raw: &str) -> std::result::Result<&'static str, &'static str> {
    let lower = raw.to_ascii_lowercase();
    match lower.as_str() {
        "image/png" => Ok("image/png"),
        "image/jpeg" | "image/jpg" => Ok("image/jpeg"),
        "image/webp" => Ok("image/webp"),
        _ => Err("image content type is not supported"),
    }
}

/// Single-pass SIMD flexible base64 decode (handles standard, whitespace-wrapped,
/// unpadded, and URL-safe base64 while rejecting malformed inputs and enforcing
/// `max_bytes` before allocation).
fn decode_base64_once(encoded: &str, max_bytes: usize) -> Result<Vec<u8>> {
    let malformed = || encoding::invalid("image base64 is malformed");
    let too_large = || encoding::invalid("image exceeds the decoded byte limit");

    if mlx_clairic::embedded::decoded_base64_size(encoded) > max_bytes {
        return Err(too_large());
    }

    let raw = encoded.as_bytes();
    let needs_normalize = !raw.len().is_multiple_of(4)
        || raw
            .iter()
            .any(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | b'-' | b'_'));

    let bytes = if !needs_normalize {
        if raw.is_empty() {
            Vec::new()
        } else {
            base64_simd::STANDARD
                .decode_to_vec(raw)
                .map_err(|_| malformed())?
        }
    } else {
        let mut normalized = Vec::with_capacity(raw.len() + 2);
        for &b in raw {
            match b {
                b' ' | b'\t' | b'\n' | b'\r' => continue,
                b'-' => normalized.push(b'+'),
                b'_' => normalized.push(b'/'),
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' | b'=' => normalized.push(b),
                _ => return Err(malformed()),
            }
        }
        if normalized.is_empty() {
            Vec::new()
        } else {
            if let Some(eq_pos) = normalized.iter().position(|&b| b == b'=') {
                let pad_len = normalized.len() - eq_pos;
                if pad_len > 2
                    || !normalized.len().is_multiple_of(4)
                    || !normalized[eq_pos..].iter().all(|&b| b == b'=')
                {
                    return Err(malformed());
                }
            } else {
                match normalized.len() % 4 {
                    0 => {}
                    1 => return Err(malformed()),
                    rem => normalized.resize(normalized.len() + (4 - rem), b'='),
                }
            }
            base64_simd::STANDARD
                .decode_to_vec(&normalized)
                .map_err(|_| malformed())?
        }
    };

    if bytes.is_empty() {
        return Err(encoding::invalid("image payload is empty"));
    }
    if bytes.len() > max_bytes {
        return Err(too_large());
    }
    Ok(bytes)
}

/// Parse one Clef-2 image entry (case-insensitive data URI or `{content_type,
/// base64, rotation?}` object), decoding base64 exactly once and validating
/// magic bytes and size limits.
fn parse_image_once(value: &Value, max_image_bytes: usize) -> Result<(Vec<u8>, u16)> {
    let (content_type, encoded, rotation) =
        match value {
            Value::String(s) => {
                let (ct, b64) = parse_data_uri(s).map_err(encoding::invalid)?;
                (ct, b64, 0u16)
            }
            Value::Object(map) => {
                let mut content_type: Option<&str> = None;
                let mut encoded: Option<&str> = None;
                let mut rotation: u16 = 0;
                for (key, val) in map {
                    match key.as_str() {
                        "content_type" => {
                            content_type = Some(val.as_str().ok_or_else(|| {
                                encoding::invalid("image fields must be strings")
                            })?);
                        }
                        "base64" => {
                            encoded = Some(val.as_str().ok_or_else(|| {
                                encoding::invalid("image fields must be strings")
                            })?);
                        }
                        "rotation" => {
                            let deg = val
                                .as_i64()
                                .filter(|_| !val.is_f64())
                                .and_then(|v| u16::try_from(v).ok())
                                .filter(|&d| matches!(d, 0 | 90 | 180 | 270))
                                .ok_or_else(|| {
                                    encoding::invalid(
                                        "rotation must be 0, 90, 180 or 270 clockwise degrees",
                                    )
                                })?;
                            rotation = deg;
                        }
                        _ => return Err(encoding::invalid("image object has invalid fields")),
                    }
                }
                let (Some(ct), Some(b64)) = (content_type, encoded) else {
                    return Err(encoding::invalid("image object has invalid fields"));
                };
                (ct, b64, rotation)
            }
            _ => return Err(encoding::invalid("image object has invalid fields")),
        };
    let canonical_type = canonical_content_type(content_type).map_err(encoding::invalid)?;
    let bytes = decode_base64_once(encoded, max_image_bytes)?;
    if !mlx_clairic::embedded::has_image_signature(canonical_type, &bytes) {
        return Err(encoding::invalid(
            "image payload does not match its content type",
        ));
    }
    Ok((bytes, rotation))
}

fn image_limits(max_pixels: usize) -> Limits {
    let mut limits = Limits::default();
    limits.max_alloc = Some((max_pixels as u64).saturating_mul(16).max(64 * 1024 * 1024));
    limits
}

/// Probe header-only dimensions adjusted for EXIF orientation and explicit
/// clockwise rotation without decoding pixel data (used on vision cache hits
/// and for fast upfront prompt sizing).
fn probe_oriented_dimensions(data: &[u8], rotation: u16, max_pixels: usize) -> Result<(u32, u32)> {
    let mut reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|_| encoding::invalid("image payload is invalid"))?;
    reader.limits(image_limits(max_pixels));
    let mut decoder = reader
        .into_decoder()
        .map_err(|_| encoding::invalid("image payload is invalid"))?;
    let (raw_w, raw_h) = decoder.dimensions();
    if raw_w == 0
        || raw_h == 0
        || u64::from(raw_w).saturating_mul(u64::from(raw_h)) > max_pixels as u64
    {
        return Err(encoding::invalid("image dimensions are too large"));
    }
    let exif = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let (exif_w, exif_h) = if matches!(
        exif,
        Orientation::Rotate90
            | Orientation::Rotate270
            | Orientation::Rotate90FlipH
            | Orientation::Rotate270FlipH
    ) {
        (raw_h, raw_w)
    } else {
        (raw_w, raw_h)
    };
    Ok(match rotation {
        90 | 270 => (exif_h, exif_w),
        _ => (exif_w, exif_h),
    })
}

/// Unified pixel decoder for Clef-2 cache misses (for BOTH `rotation == 0` and
/// `rotation != 0`): applies EXIF orientation, composites any alpha channel
/// over solid white `(255, 255, 255)`, applies explicit clockwise rotation, and
/// maps every decode failure to `encoding::invalid(...)` (HTTP 400).
fn decode_image_to_rgb(data: &[u8], rotation: u16, max_pixels: usize) -> Result<RgbImage> {
    let mut reader = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|_| encoding::invalid("image payload is invalid"))?;
    reader.limits(image_limits(max_pixels));
    let mut decoder = reader
        .into_decoder()
        .map_err(|_| encoding::invalid("image payload is invalid"))?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w).saturating_mul(u64::from(h)) > max_pixels as u64 {
        return Err(encoding::invalid("image dimensions are too large"));
    }
    let exif = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|_| encoding::invalid("image payload is invalid"))?;
    dyn_img.apply_orientation(exif);
    let rgb = if dyn_img.color().has_alpha() {
        mlx_clairic::embedded::composite_rgba_over_white(&dyn_img.to_rgba8())
    } else {
        dyn_img.to_rgb8()
    };
    Ok(if rotation == 0 {
        rgb
    } else {
        mlx_clairic::orientation::rotate_cw(&rgb, rotation)
    })
}

pub(crate) async fn load(path: String) -> Result<ModelThread<Decide>> {
    let (thread, ready) = ModelThread::spawn_with_init(
        move || Ok((State::open(PathBuf::from(path))?, ())),
        |state,
         Decide {
             request,
             cancelled,
             reply,
         }| {
            if reply.is_closed() {
                return;
            }
            let result = state.decide(&request, cancelled);
            // `decide` releases any paged sequence and resets `decoder` once on
            // every exit path; clear cancellation defensively and trim cache.
            state.decoder.cancelled = None;
            trim_clef_cache();
            let _ = reply.send(result);
        },
    );
    ready
        .await
        .map_err(|_| Error::from_reason("Clef-2 model thread exited during load"))??;
    Ok(thread)
}

impl State {
    fn open(path: PathBuf) -> Result<Self> {
        let _ = super::precision::Plan::current();
        let dir = sidecar_dir(&path);
        let raw: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
        let target = discover_target(&path)?;
        let weights_target = resolve_weight_target(&target);
        // CPU-only builds use the bounded on-demand store directly. GPU
        // builds also plan hot projections and resident expert banks.
        let gpu = crate::accelerator::host_has_metal() || crate::accelerator::host_has_cuda();
        let mut weights = if gpu {
            Store::open(&weights_target)?
        } else {
            Store::open_descriptors(&weights_target)?
        };
        let mut config = load_plan::checkpoint_config(&weights, &weights_target)?;
        // Keep exact BF16 KV precision on Clef-2 (zero quantization calibration drift).
        config.kv_format = crate::transformer::KvFormat::Bf16;
        let limit = config.max_position_embeddings.min(16384) as u32;
        load_plan::serve_context("Clef-2", &mut config, Some(limit))?;
        weights.set_mtp_disabled(true);
        weights.decision_only = true;
        // Support inline-vision GGUFs, split/single GGUFs with companion
        // `mmproj-*.gguf`, text-only GGUFs, and safetensors checkpoints.
        let vision_raw = if weights.gguf {
            if weights.tensors.keys().any(|k| k.starts_with("visual.")) {
                raw
            } else {
                super::gguf::attach_mmproj(&mut weights, &config, &target)?
            }
        } else {
            raw
        };
        weights.plan.hot_bytes = weights.hot_bytes()?;
        // A Metal build can report backend support without an accessible
        // device. Check the fallible probe before the first MLX allocation
        // in the joint head, which otherwise aborts the inference server.
        if gpu && memory::live_memory().is_none() {
            return Err(Error::from_reason(
                "Clef-2 cannot determine the device memory budget. Check GPU access.",
            ));
        }
        let tokenizer = tokenizer::load(&dir, config.vocab_size)?;
        let head = JointHead::load(&dir, config.hidden_size as i64)?;
        let vision = media::Vision::metadata(&vision_raw, &weights, &config)?;
        // Sample `live_memory()` AFTER `JointHead::load` so `live.active_bytes`
        // accounts for `head.nbytes()` once (never double-counted in
        // `inventory.store_fixed_bytes`, while `Store::load_inventory` reserves
        // explicit LRU budget for on-demand `output.weight` row lookups).
        let live = if gpu {
            Some(memory::live_memory().ok_or_else(|| {
                Error::from_reason(
                    "Clef-2 cannot determine the device memory budget. Check GPU access.",
                )
            })?)
        } else {
            None
        };
        let Some(live) = live else {
            let mut decoder = Decoder::new(config, weights)?;
            decoder.context_window = limit as usize;
            return Ok(Self {
                decoder,
                tokenizer,
                head,
                vision,
                ceiling: 0,
                next_seq_id: 1,
                pool_guard: None,
            });
        };
        let inventory = weights.load_inventory(&config, vision.available())?;
        let margin = load_plan::host_margin();
        let ceiling =
            crate::engine::memory_plan::hard_budget_bytes(live.working_set_bytes, None, margin);
        // No published prefix states. Retain the prompt's mixed hidden rows
        // and their concatenated copy while the joint head consumes them.
        let hidden_bytes = u64::from(limit) * config.hidden_size as u64 * 4 * 2;
        let plan = load_plan::plan_lanes_with_margin(
            "Clef-2",
            &config,
            &inventory,
            live,
            None,
            Some(limit),
            false,
            false,
            Default::default(),
            hidden_bytes,
            margin,
        )?;
        weights.set_active_ceiling(ceiling);
        weights.set_store_plan(plan.store, inventory.store_fixed_bytes);
        let mut decoder = Decoder::new(config, weights)?;
        decoder.register_cache_limit();
        // On hosts where `direct_gate_beside` ignores `host.non_reclaimable()`
        // (macOS Metal), include `head.nbytes()` in `anonymous_need`; on hosts
        // that subtract `host.non_reclaimable()`, `JointHead` is already counted.
        let extra_head_bytes = if memory::ignores_other_apps_host_memory() {
            head.nbytes()
        } else {
            0
        };
        decoder.weights.select_residency(
            inventory
                .store_fixed_bytes
                .saturating_add(extra_head_bytes)
                .saturating_add(plan.store.row_cache_bytes)
                .saturating_add(plan.allowance),
        )?;
        decoder.weights.prepare_hot()?;
        decoder.weights.prepare_post_hot_banks()?;
        // Attach a single-sequence BF16 paged KV pool on Metal (native Metal 4
        // MPP Tiled QSA) or CUDA SM 8.0+ (paged BF16 QSA with M-RoPE table
        // support) so multi-chunk multimodal prefill gets exact BF16 KV
        // precision and full chunk sizes, while FP16/FP32 or non-tiled
        // checkpoints stay on flat KV.
        let pool_guard = if clef2_paged_pool_eligible(
            &decoder.config,
            decoder.weights.embedding_is_bf16(),
        ) {
            let max_blocks = limit.div_ceil(32).max(1);
            let layout = load_plan::flash_next_layout(&decoder.config);
            let bytes_per_block = layout.page_bytes();
            let transient = |window: u32| load_plan::transient(&decoder.config, window);
            let state = load_plan::lane_state(&decoder.config, false, Default::default());
            let pool_in = load_plan::pool_input(&decoder.config, &transient, &state);
            let base_plan = pool_in.plan_at(0);
            let growth_guard = crate::cache_limit::pool_growth_lock()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let active_bytes = crate::array::memory::active_memory_bytes();
            let registered_pool_bytes = crate::cache_limit::coordinator().registered_pool_bytes();
            let headroom_bytes =
                ceiling.saturating_sub(active_bytes.saturating_add(registered_pool_bytes));
            let initial_blocks =
                plan_clef2_pool_initial_blocks(max_blocks, bytes_per_block, headroom_bytes)
                    .and_then(|planned| {
                        let projected = load_plan::projected_initial_pool_resident_bytes(
                            &decoder.config,
                            planned,
                            max_blocks,
                        );
                        if projected.saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES)
                            <= headroom_bytes
                        {
                            Some(planned)
                        } else {
                            let min_runway = max_blocks.min(CLEF2_POOL_MIN_RUNWAY_BLOCKS);
                            let min_projected = load_plan::projected_initial_pool_resident_bytes(
                                &decoder.config,
                                min_runway,
                                max_blocks,
                            );
                            (min_projected.saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES)
                                <= headroom_bytes)
                                .then_some(min_runway)
                        }
                    });
            if let Some(initial_blocks) = initial_blocks {
                let pool_plan = crate::engine::memory_plan::PoolPlan {
                    max_blocks,
                    runway_blocks: initial_blocks,
                    initial_blocks,
                    bytes_per_block,
                    lane: base_plan.lane,
                    lanes: 1,
                };
                let init_pool = (|| -> Result<(
                    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
                    u64,
                    u64,
                )> {
                    let adapter = super::paged::create(&decoder.config, &pool_plan, ceiling)?;
                    let bpb = adapter.bytes_per_block().map_err(Error::from_reason)?;
                    let pool_resident_bytes = adapter.pool_resident_bytes();
                    let total_charge =
                        pool_resident_bytes.saturating_add(mlx_paged_attn::RESTORE_STAGING_BYTES);
                    if total_charge > headroom_bytes {
                        return Err(Error::from_reason(format!(
                            "initial pool total charge ({total_charge} bytes: resident {pool_resident_bytes} + staging {}) exceeds available headroom ({headroom_bytes})",
                            mlx_paged_attn::RESTORE_STAGING_BYTES
                        )));
                    }
                    adapter
                        .layer_kv_pool()
                        .hold_resident()
                        .map_err(Error::from_reason)?;
                    Ok((adapter, bpb, pool_resident_bytes))
                })();
                match init_pool {
                    Ok((adapter, bpb, pool_resident_bytes)) => {
                        let guard =
                            crate::cache_limit::coordinator().register_pool(pool_resident_bytes);
                        decoder.paged = Some(adapter);
                        drop(growth_guard);
                        if let Some(adapter) = decoder.paged.as_mut() {
                            crate::engine::persistence::attach_pool_growth_notifier(
                                adapter, &guard,
                            );
                        }
                        tracing::info!(
                            "Clef-2 pool: kv_format={}, initial_blocks={}, max_blocks={}, {} B/block",
                            decoder.config.kv_format.as_str(),
                            initial_blocks,
                            max_blocks,
                            bpb,
                        );
                        Some(guard)
                    }
                    Err(err) => {
                        drop(growth_guard);
                        tracing::warn!(
                            "Clef-2 paged KV pool init failed ({err}); falling back to flat KV"
                        );
                        decoder.paged = None;
                        None
                    }
                }
            } else {
                drop(growth_guard);
                tracing::warn!(
                    "Clef-2 paged KV pool skipped: insufficient headroom ({:.1} MiB available, ceiling {:.1} MiB, active {:.1} MiB, registered pools {:.1} MiB); falling back to flat KV",
                    headroom_bytes as f64 / (1024.0 * 1024.0),
                    ceiling as f64 / (1024.0 * 1024.0),
                    active_bytes as f64 / (1024.0 * 1024.0),
                    registered_pool_bytes as f64 / (1024.0 * 1024.0),
                );
                decoder.paged = None;
                None
            }
        } else {
            None
        };
        decoder.weights.publish_live();
        decoder.adopt_plan(limit as usize, plan.allowance_tokens);
        // Do not synchronously pin the 11–22 GB GGUF PLE table on Clef-2:
        // decisions do a single batched Layer-1 PLE lookup per request (no
        // autoregressive 1-tok decode), where mmap + MADV_WILLNEED matches
        // pinned steady-state latency (~90–104 ms on M5 Max) while avoiding
        // 20–33s cold-load stalls, page-cache eviction of Shard 1, and
        // 11–22 GB of extra anonymous RAM footprint.
        decoder.weights.start_direct_fill()?;
        Ok(Self {
            decoder,
            tokenizer,
            head,
            vision,
            ceiling,
            next_seq_id: 1,
            pool_guard,
        })
    }

    fn decide(
        &mut self,
        request: &encoding::Request,
        cancelled: Arc<AtomicBool>,
    ) -> Result<String> {
        let _stream = StreamContext::new(Stream::generation());
        let prepared = (|| -> Result<(encoding::EncodedRecord, Option<media::Prepared>)> {
            check_cancel(&cancelled)?;
            self.decoder.cancelled = Some(cancelled.clone());
            if let Err(error) = self.decoder.weights.begin_turn() {
                tracing::warn!("clef2 residency: direct fill not resumed: {error}");
            }
            self.decoder.refresh_prefill_window();
            let has_images = !request.images.is_empty();
            let limit = self.decoder.context_window;
            let frag_cap = limit.saturating_add(1).max(256);
            let tokenize_fixed = |frags: &[String]| -> Result<Vec<Vec<u32>>> {
                let mut batch = Vec::with_capacity(frags.len());
                for frag in frags {
                    // Prevent literal `<|image_pad|>` in questions from emitting
                    // reserved `IMAGE_TOKEN_ID` and corrupting image runs.
                    let literal = has_images && frag.contains("<|image_pad|>");
                    batch.push(self.tokenizer.encode_text_bounded(
                        frag,
                        literal,
                        Some(frag_cap),
                        Some(&cancelled),
                    )?);
                }
                Ok(batch)
            };
            let tokenize_state = |state_text: &str, state_budget: usize| -> Result<Vec<u32>> {
                // Prevent literal `<|image_pad|>` in user state from emitting
                // reserved `IMAGE_TOKEN_ID` and corrupting image runs while
                // bounding tokenization to the remaining `state_budget`.
                self.tokenizer.encode_text_bounded(
                    state_text,
                    has_images && state_text.contains("<|image_pad|>"),
                    Some(state_budget),
                    Some(&cancelled),
                )
            };
            let (record, media) = if !has_images {
                let rec = encoding::encode_with_images_budgeted(
                    request,
                    tokenize_fixed,
                    tokenize_state,
                    limit,
                    &[],
                )?;
                (rec, None)
            } else {
                use mlx_clairic::{
                    embedded::{validate_image_count, validate_total_image_bytes},
                    settings::{MAX_IMAGE_BYTES, MAX_IMAGES, MAX_IMAGES_BYTES, MAX_PIXELS},
                };
                if !self.vision.available() {
                    return Err(encoding::invalid("Clef-2 vision weights are missing"));
                }
                validate_image_count(request.images.len(), MAX_IMAGES)
                    .map_err(|e| encoding::invalid(e.message))?;
                let mut raw = Vec::with_capacity(request.images.len());
                let mut rotations = Vec::with_capacity(request.images.len());
                for value in &request.images {
                    check_cancel(&cancelled)?;
                    let (bytes, rotation) = parse_image_once(value, MAX_IMAGE_BYTES)?;
                    raw.push(bytes);
                    rotations.push(rotation);
                }
                validate_total_image_bytes(raw.iter().map(Vec::len), MAX_IMAGES_BYTES)
                    .map_err(|e| encoding::invalid(e.message))?;

                // Compute cache digests from `(raw_bytes, rotation)` before any
                // pixel decoding so cache hits bypass full decode + rotation.
                for (bytes, &rot) in raw.iter_mut().zip(&rotations) {
                    bytes.extend(rot.to_le_bytes());
                }
                let digests = crate::engine::cache::compute_image_cache_keys(&raw).1;
                for bytes in &mut raw {
                    bytes.truncate(bytes.len().saturating_sub(2));
                }

                // Header-only dimension + EXIF probe (cheap on cache hits).
                let mut dims = Vec::with_capacity(raw.len());
                let mut total_pixels: u64 = 0;
                for (bytes, &rot) in raw.iter().zip(&rotations) {
                    check_cancel(&cancelled)?;
                    let dim = probe_oriented_dimensions(bytes, rot, MAX_PIXELS)?;
                    total_pixels = total_pixels
                        .saturating_add(u64::from(dim.0).saturating_mul(u64::from(dim.1)));
                    if total_pixels > media::IMAGE_LIMITS.max_total_pixels {
                        return Err(encoding::invalid("image dimensions are too large"));
                    }
                    dims.push(dim);
                }
                let (grids, counts) = media::image_processor()
                    .plan_grids_and_token_counts_from_dimensions(&dims, 2)?;
                let record = encoding::encode_with_images_budgeted(
                    request,
                    tokenize_fixed,
                    tokenize_state,
                    limit,
                    &counts,
                )?;

                // Decode only unique cache misses through one unified EXIF +
                // RGBA-over-white + rotation pipeline so rotation == 0 and
                // rotation != 0 match and corrupt pixels always return HTTP 400.
                let mut decoded: Vec<Option<DynamicImage>> = vec![None; raw.len()];
                let mut seen_misses: HashSet<(crate::engine::cache::ImageCacheDigest, [i32; 3])> =
                    HashSet::new();
                let mut miss_indices: Vec<usize> = Vec::new();
                for idx in 0..raw.len() {
                    check_cancel(&cancelled)?;
                    if self.vision.has_cached(&(0, digests[idx], grids[idx])) {
                        continue;
                    }
                    if !seen_misses.insert((digests[idx], grids[idx])) {
                        continue;
                    }
                    miss_indices.push(idx);
                }
                let decode_headroom = (self.ceiling > 0).then(|| {
                    let active = crate::array::memory::active_memory_bytes();
                    let pools = crate::cache_limit::coordinator().registered_pool_bytes();
                    self.ceiling.saturating_sub(active.saturating_add(pools))
                });
                decode_image_misses(
                    &miss_indices,
                    &raw,
                    &rotations,
                    &dims,
                    MAX_PIXELS,
                    decode_headroom,
                    &cancelled,
                    &mut decoded,
                )?;

                let mut media = media::Prepared::new(
                    &record.input_ids,
                    raw,
                    decoded,
                    grids,
                    counts,
                    digests,
                    0,
                )
                .map_err(|e| encoding::invalid(e.reason))?;
                self.vision.encode_suffix(
                    &mut self.decoder,
                    &mut media,
                    0,
                    &record.input_ids,
                    0,
                    self.ceiling,
                )?;
                self.decoder.positions = std::mem::take(&mut media.positions);
                self.decoder.rope_delta = media.delta;
                (record, Some(media))
            };
            check_cancel(&cancelled)?;
            // Poll background direct fill again after tokenization/vision so
            // `DirectIdentity` activates immediately once expert fill settles.
            if self.decoder.weights.refresh_direct_fill_ready() {
                self.decoder.refresh_prefill_window();
            }
            Ok((record, media))
        })();
        let (record, media) = match prepared {
            Ok(ok) => ok,
            Err(err) => {
                self.decoder.cancelled = None;
                self.decoder.reset();
                return Err(err);
            }
        };

        let seq_id = self.next_seq_id;
        self.next_seq_id = self.next_seq_id.wrapping_add(1);
        if self.next_seq_id == 0 {
            self.next_seq_id = 1;
        }
        // `run_decision_with_paged_fallback` resets `decoder` right after
        // `prefill_decision` (freeing flat KV / indexer / GDN state before
        // `head.forward_with_rows` loads `output.weight` rows on demand);
        // `head.forward_with_rows` evaluates `probabilities.to_float32()`,
        // draining `Stream::generation()` before the paged sequence is released.
        let probabilities = run_decision_with_paged_fallback(
            &mut self.decoder,
            &mut self.pool_guard,
            seq_id,
            &record.input_ids,
            media.as_ref(),
            |decoder, _pool_guard, hidden| {
                check_cancel(&cancelled)?;
                let key = decoder.key("lm_head.weight", "output.weight");
                self.head.forward_with_rows(&hidden, &record, |ids| {
                    let ids: Vec<_> = ids.iter().map(|&id| id as usize).collect();
                    decoder.weights.lookup_rows(&key, &ids)
                })
            },
        )?;
        check_cancel(&cancelled)?;
        encoding::response(&record, probabilities)
    }
}

/// Run a Clef-2 decision prefill + caller continuation against `decoder`,
/// pre-reserving the full prompt's paged blocks before `prefill_decision` when
/// a paged KV pool is attached.
///
/// If reserving or growing capacity for `input_ids.len()` is refused, drains
/// GPU streams, releases the sequence, drops the physical paged pool and its
/// coordinator reservation (`pool_guard`), flushes MLX's allocator cache, logs
/// a warning, and falls back to flat KV without parking/restoring the failed
/// pool.
///
/// Immediately after `prefill_decision`, resets `decoder` (freeing flat KV,
/// indexer keys, GDN state, and `last_chunk_hidden`) BEFORE invoking
/// `on_hidden`, while keeping any active paged sequence live until `on_hidden`
/// finishes evaluating `hidden`.
fn run_decision_with_paged_fallback<T, F>(
    decoder: &mut Decoder,
    pool_guard: &mut Option<crate::cache_limit::PoolCacheLimitGuard>,
    seq_id: u32,
    input_ids: &[u32],
    media: Option<&media::Prepared>,
    on_hidden: F,
) -> Result<T>
where
    F: FnOnce(&mut Decoder, Option<&crate::cache_limit::PoolCacheLimitGuard>, MxArray) -> Result<T>,
{
    if let Some(adapter) = decoder.paged.as_mut() {
        let reserve_res = adapter.reset_for_new_request(seq_id).and_then(|()| {
            let total_tokens = u32::try_from(input_ids.len()).map_err(|_| {
                format!(
                    "prompt length {} exceeds paged cache token limit",
                    input_ids.len()
                )
            })?;
            adapter.allocate_suffix_blocks(total_tokens)?;
            Ok(())
        });
        if let Err(err) = reserve_res {
            super::paged::drain_paged_writes_before_release(adapter);
            let _ = adapter.release_request();
            // Drop the physical pool BEFORE dropping `pool_guard` so the
            // growth notifier closure cannot fire after unregister, then
            // release the coordinator reservation and flush MLX's allocator
            // free cache so flat KV prefill gets the freed headroom.
            decoder.paged = None;
            *pool_guard = None;
            crate::array::clear_cache();
            tracing::warn!(
                "Clef-2 paged pool growth refused for {} tokens ({err}); released paged pool and falling back to flat KV",
                input_ids.len()
            );
        }
    }

    let outcome = (|| -> Result<T> {
        let hidden = decoder.prefill_decision(input_ids, media)?;
        decoder.reset();
        on_hidden(decoder, pool_guard.as_ref(), hidden)
    })();

    let release_res = match &outcome {
        Ok(_) => {
            if let Some(adapter) = decoder.paged.as_mut() {
                if !adapter.pending_pool_write_arrays_for_eval().is_empty() {
                    super::paged::drain_paged_writes_before_release(adapter);
                }
                adapter.release_request()
            } else {
                Ok(0)
            }
        }
        Err(_) => {
            if let Some(adapter) = decoder.paged.as_mut() {
                super::paged::drain_paged_writes_before_release(adapter);
                let _ = adapter.release_request();
            }
            Ok(0)
        }
    };
    decoder.cancelled = None;
    decoder.reset();

    let value = outcome?;
    release_res.map_err(Error::from_reason)?;
    Ok(value)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn prefill_decision_with_paged_fallback_for_test<T, F>(
    decoder: &mut Decoder,
    pool_guard: &mut Option<crate::cache_limit::PoolCacheLimitGuard>,
    seq_id: u32,
    input_ids: &[u32],
    on_hidden: F,
) -> Result<T>
where
    F: FnOnce(&mut Decoder, Option<&crate::cache_limit::PoolCacheLimitGuard>, MxArray) -> Result<T>,
{
    run_decision_with_paged_fallback(decoder, pool_guard, seq_id, input_ids, None, on_hidden)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn directory_for_test(path: &Path) -> PathBuf {
    directory(path).to_path_buf()
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn sidecar_dir_for_test(path: &Path) -> PathBuf {
    sidecar_dir(path)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn discover_target_for_test(path: &Path) -> Result<PathBuf> {
    discover_target(path)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn resolve_weight_target_for_test(path: &Path) -> PathBuf {
    resolve_weight_target(path)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn gguf_split_part_for_test(path: &Path) -> Option<(u32, u32)> {
    gguf_split_part(path)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn parse_and_decode_image_for_test(value: &Value) -> Result<RgbImage> {
    use mlx_clairic::settings::{MAX_IMAGE_BYTES, MAX_PIXELS};
    let (bytes, rotation) = parse_image_once(value, MAX_IMAGE_BYTES)?;
    let probed = probe_oriented_dimensions(&bytes, rotation, MAX_PIXELS)?;
    let rgb = decode_image_to_rgb(&bytes, rotation, MAX_PIXELS)?;
    if rgb.dimensions() != probed {
        return Err(encoding::invalid("image dimensions do not match header"));
    }
    Ok(rgb)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn decode_image_misses_for_test(
    values: &[Value],
    cancelled: &AtomicBool,
) -> Result<Vec<RgbImage>> {
    use mlx_clairic::settings::{MAX_IMAGE_BYTES, MAX_PIXELS};
    let mut raw = Vec::with_capacity(values.len());
    let mut rotations = Vec::with_capacity(values.len());
    let mut dims = Vec::with_capacity(values.len());
    for value in values {
        let (bytes, rotation) = parse_image_once(value, MAX_IMAGE_BYTES)?;
        let dim = probe_oriented_dimensions(&bytes, rotation, MAX_PIXELS)?;
        raw.push(bytes);
        rotations.push(rotation);
        dims.push(dim);
    }
    let miss_indices: Vec<usize> = (0..values.len()).collect();
    let mut decoded: Vec<Option<DynamicImage>> = vec![None; values.len()];
    decode_image_misses(
        &miss_indices,
        &raw,
        &rotations,
        &dims,
        MAX_PIXELS,
        None,
        cancelled,
        &mut decoded,
    )?;
    decoded
        .into_iter()
        .map(|slot| match slot {
            Some(DynamicImage::ImageRgb8(rgb)) => Ok(rgb),
            _ => Err(encoding::invalid("image payload is invalid")),
        })
        .collect()
}
