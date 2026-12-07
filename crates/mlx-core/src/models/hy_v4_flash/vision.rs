//! Hy4-flash vision tower: SigLIP2-So400m ViT + `rmsnorm_mlp_adapter`
//! projector loaded from a companion `mmproj-*.gguf` (`clip.projector_type = "hy_v4_flash"`).
//!
//! ```text
//! RGB image -> smart_resize (factor=patch*merge, round_half_even) -> bicubic -> (x/255 - mean)/std
//!           -> v.patch_embd (Conv2d k=16, s=16) + bilinear pos_embd ((ph+0.1)/G, (pw+0.1)/G)
//!           -> 27x Pre-LN ViT blocks (LayerNorm, full bidirectional MHA, exact erf GELU MLP)
//!           -> mm.pre_norm (RMSNorm) -> mm.0 (Conv2d k=2, s=2) -> exact erf GELU -> mm.2 (1x1)
//!           -> append v.image_newline to every row -> flatten [oh * (ow + 1), projection_dim]
//! ```
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use image::imageops::FilterType;
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use napi::{Error, Result, Status};
use sha2::{Digest, Sha256};

use super::ops::rms_norm;
use crate::array::{DType, MxArray};
use crate::nn::Activations;
use crate::utils::gguf::{
    GgufFile, GgufMetaValue, GgufTensorInfo, GgufTensorType, parse_gguf_reader,
    source_file_identity_digest,
};
use crate::vision::conv2d::conv2d_forward;
use crate::vision::validate::{IMAGE_PROCESSING_ERROR_MESSAGE, MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS};

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod test_hooks {
    use std::cell::RefCell;
    use std::path::Path;

    type AfterLoadHook = Box<dyn FnMut(&Path)>;

    thread_local! {
        static AFTER_LOAD_READS: RefCell<Option<AfterLoadHook>> = RefCell::new(None);
    }

    pub struct HookGuard;

    impl Drop for HookGuard {
        fn drop(&mut self) {
            AFTER_LOAD_READS.with(|slot| *slot.borrow_mut() = None);
        }
    }

    /// Install a one-shot hook that runs inside `Hy4VisionEncoder::load` right
    /// after all tensor payloads have been read and BEFORE the post-read
    /// fingerprint recheck (for deterministic in-place rewrite tests).
    pub fn on_after_load_reads(f: impl FnMut(&Path) + 'static) -> HookGuard {
        AFTER_LOAD_READS.with(|slot| *slot.borrow_mut() = Some(Box::new(f)));
        HookGuard
    }

    pub(super) fn maybe_run_after_load_reads(path: &Path) {
        AFTER_LOAD_READS.with(|slot| {
            if let Some(f) = slot.borrow_mut().as_mut() {
                f(path);
            }
        });
    }
}

/// Maximum ViT patch sequence length (`config.json` `max_vit_seq_len = 16384` = `128 * 128`).
pub const MAX_VIT_SEQ_LEN: usize = 16_384;
/// Maximum aspect ratio accepted by `smart_resize` (matches upstream `transformers` / `llama.cpp`).
const MAX_ASPECT_RATIO: f64 = 200.0;
/// Maximum dense vision weight budget (4 GiB guard against hostile headers).
const MAX_VISION_BYTES: u64 = 4 << 30;
/// Projector identifier in `mmproj-*.gguf` (`clip.projector_type`).
pub const PROJECTOR_TYPE: &str = "hy_v4_flash";

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 vision: {msg}"))
}

/// Banker's rounding (round half to even), matching Python `round()` / `transformers` / `llama.cpp`.
pub fn round_half_even(x: f64) -> f64 {
    let floor = x.floor();
    let frac = x - floor;
    if frac < 0.5 {
        floor
    } else if frac > 0.5 {
        floor + 1.0
    } else if floor.rem_euclid(2.0) == 0.0 {
        floor
    } else {
        floor + 1.0
    }
}

/// Resize `(height, width)` to multiples of `factor` (`patch_size * spatial_merge_size`)
/// within `[min_pixels, max_pixels]`, matching `processing_hy_v4_flash.py` and `llama_hy_v4.cpp`.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        return Err(bad(format!("invalid image dimensions {width}x{height}")));
    }
    if factor == 0 {
        return Err(bad("smart_resize factor must be > 0"));
    }
    let ratio = (height.max(width) as f64) / (height.min(width) as f64);
    if ratio > MAX_ASPECT_RATIO {
        return Err(bad(format!(
            "image aspect ratio {ratio:.1} exceeds maximum {MAX_ASPECT_RATIO}"
        )));
    }
    let f = factor as f64;
    let mut h_bar = (round_half_even(height as f64 / f) as usize).max(1) * factor;
    let mut w_bar = (round_half_even(width as f64 / f) as usize).max(1) * factor;
    if h_bar.saturating_mul(w_bar) > max_pixels {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / f).floor() as usize).max(1) * factor;
        w_bar = ((width as f64 / beta / f).floor() as usize).max(1) * factor;
    } else if h_bar.saturating_mul(w_bar) < min_pixels {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        h_bar = ((height as f64 * beta / f).ceil() as usize).max(1) * factor;
        w_bar = ((width as f64 * beta / f).ceil() as usize).max(1) * factor;
    }
    Ok((h_bar, w_bar))
}

/// Parsed configuration of a validated `mmproj-Hy4-flash-*.gguf`.
#[derive(Debug, Clone, PartialEq)]
pub struct Hy4VisionConfig {
    pub image_size: usize,
    pub patch_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub layer_norm_eps: f32,
    pub projection_dim: usize,
    pub spatial_merge_size: usize,
    pub image_min_pixels: usize,
    pub image_max_pixels: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    /// `clip.use_gelu = true` => exact erf GELU (`F.gelu(..., approximate="none")`).
    pub use_gelu: bool,
    /// Side length of the square 2D position embedding grid (e.g. `128` for `16384` entries).
    pub pos_grid_size: usize,
    /// Hidden channels between `mm.0` and `mm.2` (e.g. `4608`).
    pub projector_hidden_size: usize,
}

impl Hy4VisionConfig {
    pub fn factor(&self) -> usize {
        self.patch_size * self.spatial_merge_size
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Maximum pixel count capped so `(ph * pw) <= MAX_VIT_SEQ_LEN`.
    pub fn effective_max_pixels(&self) -> usize {
        let vit_cap = MAX_VIT_SEQ_LEN
            .saturating_mul(self.patch_size)
            .saturating_mul(self.patch_size);
        self.image_max_pixels.min(vit_cap)
    }

    /// Compute `(resized_h, resized_w, ph, pw, oh, ow, token_count)` from raw `(height, width)`.
    pub fn plan_grid(
        &self,
        height: usize,
        width: usize,
    ) -> Result<(usize, usize, usize, usize, usize, usize, usize)> {
        let factor = self.factor();
        let max_pixels = self.effective_max_pixels();
        let min_pixels = self.image_min_pixels.min(max_pixels);
        let (rh, rw) = smart_resize(height, width, factor, min_pixels, max_pixels)?;
        let ph = rh / self.patch_size;
        let pw = rw / self.patch_size;
        if ph.saturating_mul(pw) > MAX_VIT_SEQ_LEN {
            return Err(bad(format!(
                "resized patch grid {ph}x{pw} exceeds max_vit_seq_len {MAX_VIT_SEQ_LEN}"
            )));
        }
        let oh = ph / self.spatial_merge_size;
        let ow = pw / self.spatial_merge_size;
        if oh == 0 || ow == 0 {
            return Err(bad(format!("empty merged grid {oh}x{ow} from {rh}x{rw}")));
        }
        let token_count = oh
            .checked_mul(ow + 1)
            .ok_or_else(|| bad("image token count overflow"))?;
        Ok((rh, rw, ph, pw, oh, ow, token_count))
    }
}

/// Header-validated specification of a companion `mmproj-*.gguf` file.
#[derive(Debug, Clone)]
pub struct Hy4MmprojSpec {
    pub path: PathBuf,
    pub config: Hy4VisionConfig,
    /// SHA-256 fingerprint of file identity + vision config + tensor table.
    pub fingerprint: [u8; 32],
    /// Resident bytes estimated from the tensor payloads.
    pub estimated_bytes: u64,
}

fn meta_str<'a>(md: &'a HashMap<String, GgufMetaValue>, key: &str) -> Option<&'a str> {
    md.get(key).and_then(GgufMetaValue::as_str)
}

fn meta_bool(md: &HashMap<String, GgufMetaValue>, key: &str) -> Option<bool> {
    match md.get(key) {
        Some(GgufMetaValue::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn meta_usize(md: &HashMap<String, GgufMetaValue>, key: &str) -> Result<usize> {
    let v = md
        .get(key)
        .and_then(GgufMetaValue::as_u64)
        .ok_or_else(|| bad(format!("missing integer metadata '{key}'")))?;
    usize::try_from(v).map_err(|_| bad(format!("metadata '{key}' overflows usize")))
}

fn meta_f32(md: &HashMap<String, GgufMetaValue>, key: &str) -> Result<f32> {
    md.get(key)
        .and_then(GgufMetaValue::as_f32)
        .ok_or_else(|| bad(format!("missing float metadata '{key}'")))
}

fn meta_rgb(md: &HashMap<String, GgufMetaValue>, key: &str, default: [f32; 3]) -> Result<[f32; 3]> {
    match md.get(key) {
        None => Ok(default),
        Some(GgufMetaValue::ArrayF32(v)) if v.len() == 3 => Ok([v[0], v[1], v[2]]),
        _ => Err(bad(format!(
            "metadata '{key}' must be a 3-element f32 array"
        ))),
    }
}

fn is_dense_type(ty: GgufTensorType) -> bool {
    matches!(
        ty,
        GgufTensorType::F32 | GgufTensorType::F16 | GgufTensorType::BF16
    )
}

impl Hy4MmprojSpec {
    /// Parse and validate a companion `mmproj-*.gguf` header against `expected_dim`.
    /// Does NOT read tensor payloads or allocate MLX arrays.
    pub fn open(path: &Path, expected_dim: usize) -> Result<Self> {
        let canonical = std::fs::canonicalize(path)
            .map_err(|e| bad(format!("canonicalize {}: {e}", path.display())))?;
        let (spec, _gguf, _reader) = open_and_validate_mmproj(&canonical, expected_dim)?;
        Ok(spec)
    }
}

/// Open `canonical` ONCE, stat the open `File` descriptor, parse its GGUF header
/// from that same descriptor, validate all metadata/tensors, and compute the
/// fingerprint. Reused by both discovery (`Hy4MmprojSpec::open`) and lazy loading
/// (`Hy4VisionEncoder::load`) so a file swap on disk cannot sneak past the
/// discovery-time `vision_fingerprint` via TOCTOU.
fn open_and_validate_mmproj(
    canonical: &Path,
    expected_dim: usize,
) -> Result<(Hy4MmprojSpec, GgufFile, BufReader<File>)> {
    let file =
        File::open(canonical).map_err(|e| bad(format!("open {}: {e}", canonical.display())))?;
    let file_meta = file
        .metadata()
        .map_err(|e| bad(format!("fstat {}: {e}", canonical.display())))?;
    let file_len = file_meta.len();
    let mut reader = BufReader::new(file);
    let gguf = parse_gguf_reader(&mut reader)?;
    let md = &gguf.metadata;

    if meta_str(md, "general.architecture") != Some("clip") {
        return Err(bad("general.architecture is not 'clip'"));
    }
    if meta_bool(md, "clip.has_vision_encoder") != Some(true) {
        return Err(bad("clip.has_vision_encoder is not true"));
    }
    let proj_type = meta_str(md, "clip.projector_type").unwrap_or("");
    if proj_type != PROJECTOR_TYPE {
        return Err(bad(format!(
            "clip.projector_type is '{proj_type}', expected '{PROJECTOR_TYPE}'"
        )));
    }

    let projection_dim = meta_usize(md, "clip.vision.projection_dim")?;
    if projection_dim != expected_dim {
        return Err(bad(format!(
            "clip.vision.projection_dim {projection_dim} != model dim {expected_dim}"
        )));
    }
    let image_size = meta_usize(md, "clip.vision.image_size").unwrap_or(2048);
    let patch_size = meta_usize(md, "clip.vision.patch_size")?;
    let hidden_size = meta_usize(md, "clip.vision.embedding_length")?;
    let intermediate_size = meta_usize(md, "clip.vision.feed_forward_length")?;
    let num_layers = meta_usize(md, "clip.vision.block_count")?;
    let num_heads = meta_usize(md, "clip.vision.attention.head_count")?;
    let layer_norm_eps = meta_f32(md, "clip.vision.attention.layer_norm_epsilon")?;
    let spatial_merge_size = meta_usize(md, "clip.vision.spatial_merge_size").unwrap_or(2);
    let image_min_pixels = meta_usize(md, "clip.vision.image_min_pixels").unwrap_or(4096);
    let image_max_pixels = meta_usize(md, "clip.vision.image_max_pixels").unwrap_or(4_194_304);
    let image_mean = meta_rgb(md, "clip.vision.image_mean", [0.5, 0.5, 0.5])?;
    let image_std = meta_rgb(md, "clip.vision.image_std", [0.5, 0.5, 0.5])?;
    let use_gelu = meta_bool(md, "clip.use_gelu").unwrap_or(true);

    if patch_size == 0
        || spatial_merge_size == 0
        || hidden_size == 0
        || intermediate_size == 0
        || num_layers == 0
        || num_heads == 0
        || !hidden_size.is_multiple_of(num_heads)
        || !layer_norm_eps.is_finite()
        || layer_norm_eps <= 0.0
        || image_min_pixels == 0
        || image_max_pixels < image_min_pixels
        || image_mean.iter().any(|v| !v.is_finite())
        || image_std.iter().any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(bad("invalid vision hyperparameters in mmproj metadata"));
    }

    let mut by_name: HashMap<&str, &GgufTensorInfo> = HashMap::with_capacity(gguf.tensors.len());
    for t in &gguf.tensors {
        if by_name.insert(t.name.as_str(), t).is_some() {
            return Err(bad(format!("duplicate mmproj tensor '{}'", t.name)));
        }
    }

    let mut estimated_bytes = 0u64;
    let mut checked_tensors: Vec<&GgufTensorInfo> = Vec::with_capacity(gguf.tensors.len());
    let mut require = |name: &str, expected_mlx: &[i64]| -> Result<&GgufTensorInfo> {
        let info = by_name
            .get(name)
            .copied()
            .ok_or_else(|| bad(format!("missing required tensor '{name}'")))?;
        if !is_dense_type(info.tensor_type) {
            return Err(bad(format!(
                "tensor '{name}' has unsupported type {} (only F32/F16/BF16 supported)",
                info.tensor_type.name()
            )));
        }
        let shape = info.mlx_shape();
        if shape.as_slice() != expected_mlx {
            return Err(bad(format!(
                "tensor '{name}' shape {shape:?} != expected {expected_mlx:?}"
            )));
        }
        let size = info.data_size()?;
        let end = gguf
            .data_offset
            .checked_add(info.offset)
            .and_then(|o| o.checked_add(size))
            .ok_or_else(|| bad(format!("tensor '{name}' offset overflow")))?;
        if end > file_len {
            return Err(bad(format!(
                "tensor '{name}' extends past EOF ({end} > {file_len})"
            )));
        }
        estimated_bytes = estimated_bytes
            .checked_add(size)
            .ok_or_else(|| bad("mmproj total size overflow"))?;
        checked_tensors.push(info);
        Ok(info)
    };

    let h = hidden_size as i64;
    let inter = intermediate_size as i64;
    let p = patch_size as i64;
    let m = spatial_merge_size as i64;
    let proj = projection_dim as i64;

    require("v.patch_embd.weight", &[h, 3, p, p])?;
    require("v.patch_embd.bias", &[h])?;

    let pos_info = by_name
        .get("v.position_embd.weight")
        .copied()
        .ok_or_else(|| bad("missing required tensor 'v.position_embd.weight'"))?;
    if !is_dense_type(pos_info.tensor_type) {
        return Err(bad("v.position_embd.weight must be F32/F16/BF16"));
    }
    let pos_shape = pos_info.mlx_shape();
    if pos_shape.len() != 2 || pos_shape[1] != h || pos_shape[0] <= 0 {
        return Err(bad(format!(
            "v.position_embd.weight invalid shape {pos_shape:?}"
        )));
    }
    let num_pos = pos_shape[0] as usize;
    let pos_grid_size = num_pos.isqrt();
    if pos_grid_size == 0 || pos_grid_size * pos_grid_size != num_pos {
        return Err(bad(format!(
            "v.position_embd.weight row count {num_pos} is not a perfect square"
        )));
    }
    require("v.position_embd.weight", &[pos_shape[0], h])?;

    for i in 0..num_layers {
        require(&format!("v.blk.{i}.ln1.weight"), &[h])?;
        require(&format!("v.blk.{i}.ln1.bias"), &[h])?;
        require(&format!("v.blk.{i}.ln2.weight"), &[h])?;
        require(&format!("v.blk.{i}.ln2.bias"), &[h])?;
        require(&format!("v.blk.{i}.attn_q.weight"), &[h, h])?;
        require(&format!("v.blk.{i}.attn_q.bias"), &[h])?;
        require(&format!("v.blk.{i}.attn_k.weight"), &[h, h])?;
        require(&format!("v.blk.{i}.attn_k.bias"), &[h])?;
        require(&format!("v.blk.{i}.attn_v.weight"), &[h, h])?;
        require(&format!("v.blk.{i}.attn_v.bias"), &[h])?;
        require(&format!("v.blk.{i}.attn_out.weight"), &[h, h])?;
        require(&format!("v.blk.{i}.attn_out.bias"), &[h])?;
        require(&format!("v.blk.{i}.ffn_up.weight"), &[inter, h])?;
        require(&format!("v.blk.{i}.ffn_up.bias"), &[inter])?;
        require(&format!("v.blk.{i}.ffn_down.weight"), &[h, inter])?;
        require(&format!("v.blk.{i}.ffn_down.bias"), &[h])?;
    }

    require("mm.pre_norm.weight", &[h])?;
    let mm0_info = by_name
        .get("mm.0.weight")
        .copied()
        .ok_or_else(|| bad("missing required tensor 'mm.0.weight'"))?;
    let mm0_shape = mm0_info.mlx_shape();
    if mm0_shape.len() != 4
        || mm0_shape[0] <= 0
        || mm0_shape[1] != h
        || mm0_shape[2] != m
        || mm0_shape[3] != m
    {
        return Err(bad(format!(
            "mm.0.weight shape {mm0_shape:?} != expected [proj_hidden, {h}, {m}, {m}]"
        )));
    }
    let projector_hidden_size = mm0_shape[0] as usize;
    let phid = projector_hidden_size as i64;
    require("mm.0.weight", &[phid, h, m, m])?;
    require("mm.0.bias", &[phid])?;

    let mm2_info = by_name
        .get("mm.2.weight")
        .copied()
        .ok_or_else(|| bad("missing required tensor 'mm.2.weight'"))?;
    let mm2_shape = mm2_info.mlx_shape();
    if mm2_shape.as_slice() == [proj, phid, 1, 1] {
        require("mm.2.weight", &[proj, phid, 1, 1])?;
    } else if mm2_shape.as_slice() == [proj, phid] {
        require("mm.2.weight", &[proj, phid])?;
    } else {
        return Err(bad(format!(
            "mm.2.weight shape {mm2_shape:?} != expected [{proj}, {phid}, 1, 1] or [{proj}, {phid}]"
        )));
    }
    require("mm.2.bias", &[proj])?;
    require("v.image_newline", &[proj])?;

    if estimated_bytes > MAX_VISION_BYTES {
        return Err(bad(format!(
            "mmproj tensor bytes ({estimated_bytes}) exceed 4 GiB safety limit"
        )));
    }

    let config = Hy4VisionConfig {
        image_size,
        patch_size,
        hidden_size,
        intermediate_size,
        num_layers,
        num_heads,
        layer_norm_eps,
        projection_dim,
        spatial_merge_size,
        image_min_pixels,
        image_max_pixels,
        image_mean,
        image_std,
        use_gelu,
        pos_grid_size,
        projector_hidden_size,
    };

    let fingerprint = compute_mmproj_fingerprint(canonical, &file_meta, &config, &gguf);
    let spec = Hy4MmprojSpec {
        path: canonical.to_path_buf(),
        config,
        fingerprint,
        estimated_bytes,
    };
    Ok((spec, gguf, reader))
}

fn compute_mmproj_fingerprint(
    canonical: &Path,
    meta: &std::fs::Metadata,
    cfg: &Hy4VisionConfig,
    gguf: &GgufFile,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"hy4-mmproj-v1\n");
    hasher.update(source_file_identity_digest(canonical, meta).as_bytes());
    hasher.update(b"\n");
    hasher.update(format!("{cfg:?}\n").as_bytes());
    let mut sorted: Vec<&GgufTensorInfo> = gguf.tensors.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    for t in sorted {
        hasher.update(t.name.as_bytes());
        hasher.update(b":");
        hasher.update((t.tensor_type as u32).to_le_bytes());
        hasher.update(t.offset.to_le_bytes());
        for &d in &t.dims {
            hasher.update(d.to_le_bytes());
        }
        hasher.update(b"\n");
    }
    hasher.finalize().into()
}

/// Convert a 32-byte fingerprint into 4 little-endian `u64` words.
pub fn fingerprint_words(fp: [u8; 32]) -> [u64; 4] {
    let mut words = [0u64; 4];
    for (i, chunk) in fp.as_chunks::<8>().0.iter().enumerate() {
        words[i] = u64::from_le_bytes(*chunk);
    }
    words
}

/// Format a 32-byte fingerprint as lowercase hex.
pub fn fingerprint_hex(fp: [u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in fp {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Zero-copy JPEG SOF header dimension parser directly over `&[u8]`.
/// Scans markers without copying the JPEG payload into a `Vec<u8>`, skipping
/// non-SOF segments (`APPn`, `DQT`, `DHT`, `DRI`, `COM`, etc.) and rejecting
/// malformed/truncated headers or zero dimensions.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn probe_jpeg_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    probe_jpeg_dimensions_inner(bytes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn probe_jpeg_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    probe_jpeg_dimensions_inner(bytes)
}

fn probe_jpeg_dimensions_inner(bytes: &[u8]) -> Result<(u32, u32)> {
    let err = || Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE);
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(err());
    }
    let mut pos = 2usize;
    while pos < bytes.len() {
        if bytes[pos] != 0xFF {
            return Err(err());
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(err());
        }
        let marker = bytes[pos];
        pos += 1;
        match marker {
            // Stuffed byte is invalid outside entropy scans.
            0x00 => return Err(err()),
            // Standalone markers with no payload length.
            0x01 | 0xD0..=0xD8 => continue,
            // EOI or SOS before any SOF means no frame header exists.
            0xD9 | 0xDA => return Err(err()),
            _ => {
                if pos + 2 > bytes.len() {
                    return Err(err());
                }
                let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if seg_len < 2 || pos.checked_add(seg_len).is_none_or(|end| end > bytes.len()) {
                    return Err(err());
                }
                let is_sof = matches!(
                    marker,
                    0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
                );
                if is_sof {
                    if seg_len < 8 {
                        return Err(err());
                    }
                    let h = u16::from_be_bytes([bytes[pos + 3], bytes[pos + 4]]) as u32;
                    let w = u16::from_be_bytes([bytes[pos + 5], bytes[pos + 6]]) as u32;
                    let comps = bytes[pos + 7] as usize;
                    if w == 0 || h == 0 || comps == 0 || seg_len != 8 + 3 * comps {
                        return Err(err());
                    }
                    return Ok((w, h));
                }
                pos += seg_len;
            }
        }
    }
    Err(err())
}

/// Zero-allocation structural JPEG framing check (`SOI`, `SOF`, `SOS`,
/// complete marker segments, and terminating `EOI`, skipping `0xFF 0x00`
/// byte-stuffing and `RST0..RST7` markers inside entropy scans).
///
/// Rejects truncated JPEG bodies missing `EOI` before handing off to
/// `image::ImageReader` + `DynamicImage::from_decoder` under `Limits`.
/// Note: full entropy-level premature-EOI tolerance is upstream in
/// `image 0.25.10`/`zune-jpeg` and shared crate-wide with
/// `crate::vision::validate::validate_image_bytes_slice`.
pub(crate) fn validate_jpeg_complete(bytes: &[u8]) -> Result<()> {
    let err = || Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE);
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(err());
    }
    let mut pos = 2usize;
    let mut saw_sof = false;
    let mut saw_sos = false;
    while pos < bytes.len() {
        if bytes[pos] != 0xFF {
            return Err(err());
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(err());
        }
        let marker = bytes[pos];
        pos += 1;
        match marker {
            0x00 => return Err(err()),
            0x01 | 0xD0..=0xD8 => continue,
            0xD9 => {
                return if saw_sof && saw_sos {
                    Ok(())
                } else {
                    Err(err())
                };
            }
            0xDA => {
                if !saw_sof || pos + 2 > bytes.len() {
                    return Err(err());
                }
                let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                let seg_end = pos.checked_add(seg_len).ok_or_else(err)?;
                if seg_len < 6 || seg_end > bytes.len() {
                    return Err(err());
                }
                let ns = usize::from(bytes[pos + 2]);
                if ns == 0 || seg_len != 6 + 2 * ns {
                    return Err(err());
                }
                pos = seg_end;
                saw_sos = true;

                // Scan entropy-coded payload using SIMD memchr for 0xFF.
                loop {
                    let Some(rel) = memchr::memchr(0xFF, &bytes[pos..]) else {
                        return Err(err());
                    };
                    let ff_start = pos + rel;
                    let mut p = ff_start + 1;
                    while p < bytes.len() && bytes[p] == 0xFF {
                        p += 1;
                    }
                    if p >= bytes.len() {
                        return Err(err());
                    }
                    match bytes[p] {
                        0x00 | 0xD0..=0xD7 => pos = p + 1,
                        0xD9 => return Ok(()),
                        _ => {
                            pos = ff_start;
                            break;
                        }
                    }
                }
            }
            _ => {
                if pos + 2 > bytes.len() {
                    return Err(err());
                }
                let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                let seg_end = pos.checked_add(seg_len).ok_or_else(err)?;
                if seg_len < 2 || seg_end > bytes.len() {
                    return Err(err());
                }
                if matches!(
                    marker,
                    0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
                ) {
                    if seg_len < 8 {
                        return Err(err());
                    }
                    let h = u16::from_be_bytes([bytes[pos + 3], bytes[pos + 4]]) as u32;
                    let w = u16::from_be_bytes([bytes[pos + 5], bytes[pos + 6]]) as u32;
                    let comps = usize::from(bytes[pos + 7]);
                    if w == 0 || h == 0 || comps == 0 || seg_len != 8 + 3 * comps {
                        return Err(err());
                    }
                    saw_sof = true;
                }
                pos = seg_end;
            }
        }
    }
    Err(err())
}

/// Zero-copy bounded header-only dimension probe for `{JPEG, PNG, GIF, WebP}`.
/// Checks byte limits first, avoids copying JPEG payloads into a `Vec<u8>`,
/// and enforces `w > 0`, `h > 0`, `w * h <= MAX_IMAGE_PIXELS`.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn probe_image_dimensions_header_only(bytes: &[u8]) -> Result<(u32, u32)> {
    probe_image_dimensions_header_only_inner(bytes)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn probe_image_dimensions_header_only(bytes: &[u8]) -> Result<(u32, u32)> {
    probe_image_dimensions_header_only_inner(bytes)
}

fn probe_image_dimensions_header_only_inner(bytes: &[u8]) -> Result<(u32, u32)> {
    let err = || Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE);
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err(err());
    }
    let fmt = image::guess_format(&bytes[..bytes.len().min(64)]).map_err(|_| err())?;
    let (w, h) = match fmt {
        ImageFormat::Jpeg => probe_jpeg_dimensions(bytes)?,
        ImageFormat::Png | ImageFormat::Gif | ImageFormat::WebP => {
            let mut reader = ImageReader::with_format(std::io::Cursor::new(bytes), fmt);
            let mut limits = Limits::default();
            limits.max_alloc = Some(MAX_IMAGE_PIXELS.saturating_mul(16).max(128 * 1024 * 1024));
            reader.limits(limits);
            reader.into_dimensions().map_err(|_| err())?
        }
        _ => return Err(err()),
    };
    if w == 0 || h == 0 || u64::from(w).saturating_mul(u64::from(h)) > MAX_IMAGE_PIXELS {
        return Err(err());
    }
    Ok((w, h))
}

/// Validate (single-pass bounded decode: non-empty, `<= 32 MiB`, strictly
/// `{JPEG, PNG, GIF, WebP}`, strict JPEG structural completeness check,
/// `w > 0`, `h > 0`, `w * h <= 32 MP`, bounded `image::Limits`), smart-resize
/// with bicubic (`CatmullRom`) filtering, and normalize RGB channels to
/// `(x / 255.0 - mean) / std` as NHWC `[1, H, W, 3]` f32.
///
/// Returns `(pixel_values, ph, pw, oh, ow)`.
pub fn decode_and_preprocess(
    bytes: &[u8],
    cfg: &Hy4VisionConfig,
) -> Result<(MxArray, usize, usize, usize, usize)> {
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err(Error::new(
            Status::InvalidArg,
            IMAGE_PROCESSING_ERROR_MESSAGE,
        ));
    }
    let mut reader = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE))?;
    match reader.format() {
        Some(ImageFormat::Jpeg) => {
            validate_jpeg_complete(bytes)?;
        }
        Some(ImageFormat::Png | ImageFormat::Gif | ImageFormat::WebP) => {}
        _ => {
            return Err(Error::new(
                Status::InvalidArg,
                IMAGE_PROCESSING_ERROR_MESSAGE,
            ));
        }
    }
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_IMAGE_PIXELS.saturating_mul(16).max(128 * 1024 * 1024));
    reader.limits(limits);
    let decoder = reader
        .into_decoder()
        .map_err(|_| Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE))?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || u64::from(w).saturating_mul(u64::from(h)) > MAX_IMAGE_PIXELS {
        return Err(Error::new(
            Status::InvalidArg,
            IMAGE_PROCESSING_ERROR_MESSAGE,
        ));
    }
    let (rh, rw, ph, pw, oh, ow, _) = cfg.plan_grid(h as usize, w as usize)?;
    let img = DynamicImage::from_decoder(decoder)
        .map_err(|_| Error::new(Status::InvalidArg, IMAGE_PROCESSING_ERROR_MESSAGE))?
        .to_rgb8();
    let resized = if (rw as u32, rh as u32) == (w, h) {
        img
    } else {
        image::imageops::resize(&img, rw as u32, rh as u32, FilterType::CatmullRom)
    };
    let raw = resized.as_raw();
    let mut pixels = Vec::with_capacity(raw.len());
    let inv_255 = 1.0f32 / 255.0f32;
    let inv_std = [
        1.0f32 / cfg.image_std[0],
        1.0f32 / cfg.image_std[1],
        1.0f32 / cfg.image_std[2],
    ];
    for rgb in raw.as_chunks::<3>().0 {
        pixels.push((f32::from(rgb[0]) * inv_255 - cfg.image_mean[0]) * inv_std[0]);
        pixels.push((f32::from(rgb[1]) * inv_255 - cfg.image_mean[1]) * inv_std[1]);
        pixels.push((f32::from(rgb[2]) * inv_255 - cfg.image_mean[2]) * inv_std[2]);
    }
    let arr = MxArray::from_float32(&pixels, &[1, rh as i64, rw as i64, 3])?;
    Ok((arr, ph, pw, oh, ow))
}

/// Bilinear position embedding interpolation (`align_corners = false`) with exact
/// upstream scale factor `((ph + 0.1) / pos_edge, (pw + 0.1) / pos_edge)` matching
/// `modeling_hy_v4_vl.py:800-807`.
///
/// `pos_embd` has shape `[pos_edge * pos_edge, hidden]`; returns `[ph * pw, hidden]` in `pos_embd`'s dtype.
pub fn interpolate_pos_embd(
    pos_embd: &MxArray,
    pos_edge: usize,
    ph: usize,
    pw: usize,
) -> Result<MxArray> {
    if pos_edge == 0 || ph == 0 || pw == 0 {
        return Err(bad(format!(
            "invalid position interpolation sizes: pos_edge={pos_edge}, grid={ph}x{pw}"
        )));
    }
    if ph == pos_edge && pw == pos_edge {
        return Ok(pos_embd.clone());
    }
    let scale_h = (ph as f64 + 0.1) / (pos_edge as f64);
    let scale_w = (pw as f64 + 0.1) / (pos_edge as f64);
    let max_coord = (pos_edge - 1) as f64;
    let total = ph * pw;

    let mut idx00 = Vec::with_capacity(total);
    let mut idx01 = Vec::with_capacity(total);
    let mut idx10 = Vec::with_capacity(total);
    let mut idx11 = Vec::with_capacity(total);
    let mut w00 = Vec::with_capacity(total);
    let mut w01 = Vec::with_capacity(total);
    let mut w10 = Vec::with_capacity(total);
    let mut w11 = Vec::with_capacity(total);

    for y in 0..ph {
        let src_y = ((y as f64 + 0.5) / scale_h - 0.5).clamp(0.0, max_coord);
        let y0 = src_y.floor() as usize;
        let y1 = (y0 + 1).min(pos_edge - 1);
        let wy = (src_y - y0 as f64) as f32;
        let wy0 = 1.0f32 - wy;
        for x in 0..pw {
            let src_x = ((x as f64 + 0.5) / scale_w - 0.5).clamp(0.0, max_coord);
            let x0 = src_x.floor() as usize;
            let x1 = (x0 + 1).min(pos_edge - 1);
            let wx = (src_x - x0 as f64) as f32;
            let wx0 = 1.0f32 - wx;

            idx00.push((y0 * pos_edge + x0) as i32);
            idx01.push((y0 * pos_edge + x1) as i32);
            idx10.push((y1 * pos_edge + x0) as i32);
            idx11.push((y1 * pos_edge + x1) as i32);
            w00.push(wy0 * wx0);
            w01.push(wy0 * wx);
            w10.push(wy * wx0);
            w11.push(wy * wx);
        }
    }

    let n = total as i64;
    let i00 = MxArray::from_int32(&idx00, &[n])?;
    let i01 = MxArray::from_int32(&idx01, &[n])?;
    let i10 = MxArray::from_int32(&idx10, &[n])?;
    let i11 = MxArray::from_int32(&idx11, &[n])?;

    let dt = pos_embd.dtype()?;
    let table_f32 = if dt == DType::Float32 {
        pos_embd.clone()
    } else {
        pos_embd.astype(DType::Float32)?
    };
    let a00 = MxArray::from_float32(&w00, &[n, 1])?;
    let a01 = MxArray::from_float32(&w01, &[n, 1])?;
    let a10 = MxArray::from_float32(&w10, &[n, 1])?;
    let a11 = MxArray::from_float32(&w11, &[n, 1])?;

    let p00 = table_f32.take(&i00, 0)?.mul(&a00)?;
    let p01 = table_f32.take(&i01, 0)?.mul(&a01)?;
    let p10 = table_f32.take(&i10, 0)?.mul(&a10)?;
    let p11 = table_f32.take(&i11, 0)?.mul(&a11)?;
    let out = p00.add(&p01)?.add(&p10)?.add(&p11)?;
    if dt == DType::Float32 {
        Ok(out)
    } else {
        out.astype(dt)
    }
}

fn layer_norm(x: &MxArray, weight: &MxArray, bias: &MxArray, eps: f32) -> Result<MxArray> {
    let dt = x.dtype()?;
    let xf = if dt == DType::Float32 {
        x.clone()
    } else {
        x.astype(DType::Float32)?
    };
    let wf = if weight.dtype()? == DType::Float32 {
        weight.clone()
    } else {
        weight.astype(DType::Float32)?
    };
    let bf = if bias.dtype()? == DType::Float32 {
        bias.clone()
    } else {
        bias.astype(DType::Float32)?
    };
    let handle =
        unsafe { mlx_sys::mlx_fast_layer_norm(xf.handle.0, wf.handle.0, bf.handle.0, eps) };
    let y = MxArray::from_handle(handle, "hy4_vision_layer_norm")?;
    if dt == DType::Float32 {
        Ok(y)
    } else {
        y.astype(dt)
    }
}

/// Linear projection `x @ weight.T + bias` (matching activation dtype).
fn linear_bias(x: &MxArray, weight: &MxArray, bias: &MxArray) -> Result<MxArray> {
    let dt = x.dtype()?;
    let w = if weight.dtype()? == dt {
        weight.clone()
    } else {
        weight.astype(dt)?
    };
    let b = if bias.dtype()? == dt {
        bias.clone()
    } else {
        bias.astype(dt)?
    };
    x.matmul(&w.transpose(None)?)?.add(&b)
}

fn read_dense_gguf_tensor(
    reader: &mut BufReader<File>,
    data_offset: u64,
    info: &GgufTensorInfo,
) -> Result<MxArray> {
    let size = info.data_size()? as usize;
    let abs_off = data_offset
        .checked_add(info.offset)
        .ok_or_else(|| bad(format!("tensor '{}' offset overflow", info.name)))?;
    reader
        .seek(SeekFrom::Start(abs_off))
        .map_err(|e| bad(format!("seek '{}': {e}", info.name)))?;
    let mut raw = vec![0u8; size];
    reader
        .read_exact(&mut raw)
        .map_err(|e| bad(format!("read '{}': {e}", info.name)))?;
    let shape = info.mlx_shape();
    match info.tensor_type {
        GgufTensorType::F32 => {
            let vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            MxArray::from_float32(&vals, &shape)
        }
        GgufTensorType::F16 => {
            let vals: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            MxArray::from_float16(&vals, &shape)
        }
        GgufTensorType::BF16 => {
            let vals: Vec<u16> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect();
            MxArray::from_bfloat16(&vals, &shape)
        }
        other => Err(bad(format!(
            "unsupported tensor type {} for '{}'",
            other.name(),
            info.name
        ))),
    }
}

pub struct Hy4VitBlock {
    pub ln1_w: MxArray,
    pub ln1_b: MxArray,
    pub attn_q_w: MxArray,
    pub attn_q_b: MxArray,
    pub attn_k_w: MxArray,
    pub attn_k_b: MxArray,
    pub attn_v_w: MxArray,
    pub attn_v_b: MxArray,
    pub attn_out_w: MxArray,
    pub attn_out_b: MxArray,
    pub ln2_w: MxArray,
    pub ln2_b: MxArray,
    pub ffn_up_w: MxArray,
    pub ffn_up_b: MxArray,
    pub ffn_down_w: MxArray,
    pub ffn_down_b: MxArray,
}

impl Hy4VitBlock {
    fn forward(
        &self,
        x: &MxArray,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        use_gelu: bool,
    ) -> Result<MxArray> {
        let seq = x.shape_at(0)?;
        let hidden = (num_heads * head_dim) as i64;
        let h_i64 = num_heads as i64;
        let d_i64 = head_dim as i64;

        let normed = layer_norm(x, &self.ln1_w, &self.ln1_b, eps)?;
        let q = linear_bias(&normed, &self.attn_q_w, &self.attn_q_b)?
            .reshape(&[1, seq, h_i64, d_i64])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let k = linear_bias(&normed, &self.attn_k_w, &self.attn_k_b)?
            .reshape(&[1, seq, h_i64, d_i64])?
            .transpose(Some(&[0, 2, 1, 3]))?;
        let v = linear_bias(&normed, &self.attn_v_w, &self.attn_v_b)?
            .reshape(&[1, seq, h_i64, d_i64])?
            .transpose(Some(&[0, 2, 1, 3]))?;

        let scale = (head_dim as f64).sqrt().recip();
        let attn = crate::array::attention::scaled_dot_product_attention(&q, &k, &v, scale, None)?
            .transpose(Some(&[0, 2, 1, 3]))?
            .reshape(&[seq, hidden])?;
        let attn_out = linear_bias(&attn, &self.attn_out_w, &self.attn_out_b)?;
        let x = x.add(&attn_out)?;

        let normed2 = layer_norm(&x, &self.ln2_w, &self.ln2_b, eps)?;
        let up = linear_bias(&normed2, &self.ffn_up_w, &self.ffn_up_b)?;
        let act = if use_gelu {
            Activations::gelu_exact(&up)?
        } else {
            Activations::gelu(&up)?
        };
        let down = linear_bias(&act, &self.ffn_down_w, &self.ffn_down_b)?;
        x.add(&down)
    }
}

/// Loaded Hy4-flash vision encoder (SigLIP2-So400m + `rmsnorm_mlp_adapter`).
pub struct Hy4VisionEncoder {
    pub config: Hy4VisionConfig,
    /// NHWC `[hidden, patch, patch, 3]`.
    pub patch_embd_w: MxArray,
    /// `[hidden]`.
    pub patch_embd_b: MxArray,
    /// `[pos_grid_size^2, hidden]`.
    pub position_embd: MxArray,
    pub blocks: Vec<Hy4VitBlock>,
    /// `[hidden]`.
    pub mm_pre_norm_w: MxArray,
    /// NHWC `[proj_hidden, merge, merge, hidden]`.
    pub mm_0_w: MxArray,
    /// `[proj_hidden]`.
    pub mm_0_b: MxArray,
    /// `[projection_dim, proj_hidden]` (flattened from `[projection_dim, proj_hidden, 1, 1]`).
    pub mm_2_w: MxArray,
    /// `[projection_dim]`.
    pub mm_2_b: MxArray,
    /// `[projection_dim]`.
    pub image_newline: MxArray,
}

impl Hy4VisionEncoder {
    /// Load all validated tensors from `spec.path` onto MLX, re-verifying the
    /// discovery-time `spec.fingerprint` and `spec.config` on the SAME open
    /// `File` handle before reading a single tensor payload.
    pub fn load(spec: &Hy4MmprojSpec) -> Result<Self> {
        let (live_spec, gguf, mut reader) =
            open_and_validate_mmproj(&spec.path, spec.config.projection_dim)?;
        if live_spec.fingerprint != spec.fingerprint || live_spec.config != spec.config {
            return Err(bad(format!(
                "companion mmproj {} changed on disk since model load (fingerprint mismatch; reload model to use the new projector)",
                spec.path.display()
            )));
        }
        let mut by_name: HashMap<&str, &GgufTensorInfo> =
            HashMap::with_capacity(gguf.tensors.len());
        for t in &gguf.tensors {
            by_name.insert(t.name.as_str(), t);
        }
        let read = |reader: &mut BufReader<File>, name: &str| -> Result<MxArray> {
            let info = by_name
                .get(name)
                .copied()
                .ok_or_else(|| bad(format!("missing tensor '{name}' during load")))?;
            read_dense_gguf_tensor(reader, gguf.data_offset, info)
        };

        let cfg = spec.config.clone();
        // GGUF 4D conv weight [OC, IC, KH, KW] -> MLX OHWI [OC, KH, KW, IC].
        let patch_embd_w = read(&mut reader, "v.patch_embd.weight")?
            .transpose(Some(&[0, 2, 3, 1]))?
            .astype(DType::Float32)?;
        let patch_embd_b = read(&mut reader, "v.patch_embd.bias")?.astype(DType::Float32)?;
        let position_embd = read(&mut reader, "v.position_embd.weight")?.astype(DType::Float32)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(Hy4VitBlock {
                ln1_w: read(&mut reader, &format!("v.blk.{i}.ln1.weight"))?,
                ln1_b: read(&mut reader, &format!("v.blk.{i}.ln1.bias"))?,
                attn_q_w: read(&mut reader, &format!("v.blk.{i}.attn_q.weight"))?,
                attn_q_b: read(&mut reader, &format!("v.blk.{i}.attn_q.bias"))?,
                attn_k_w: read(&mut reader, &format!("v.blk.{i}.attn_k.weight"))?,
                attn_k_b: read(&mut reader, &format!("v.blk.{i}.attn_k.bias"))?,
                attn_v_w: read(&mut reader, &format!("v.blk.{i}.attn_v.weight"))?,
                attn_v_b: read(&mut reader, &format!("v.blk.{i}.attn_v.bias"))?,
                attn_out_w: read(&mut reader, &format!("v.blk.{i}.attn_out.weight"))?,
                attn_out_b: read(&mut reader, &format!("v.blk.{i}.attn_out.bias"))?,
                ln2_w: read(&mut reader, &format!("v.blk.{i}.ln2.weight"))?,
                ln2_b: read(&mut reader, &format!("v.blk.{i}.ln2.bias"))?,
                ffn_up_w: read(&mut reader, &format!("v.blk.{i}.ffn_up.weight"))?,
                ffn_up_b: read(&mut reader, &format!("v.blk.{i}.ffn_up.bias"))?,
                ffn_down_w: read(&mut reader, &format!("v.blk.{i}.ffn_down.weight"))?,
                ffn_down_b: read(&mut reader, &format!("v.blk.{i}.ffn_down.bias"))?,
            });
        }

        let mm_pre_norm_w = read(&mut reader, "mm.pre_norm.weight")?;
        let mm_0_w = read(&mut reader, "mm.0.weight")?.transpose(Some(&[0, 2, 3, 1]))?;
        let mm_0_b = read(&mut reader, "mm.0.bias")?;
        let mm_2_raw = read(&mut reader, "mm.2.weight")?;
        let mm_2_w = if mm_2_raw.ndim()? == 4 {
            mm_2_raw.reshape(&[cfg.projection_dim as i64, cfg.projector_hidden_size as i64])?
        } else {
            mm_2_raw
        };
        let mm_2_b = read(&mut reader, "mm.2.bias")?;
        let image_newline = read(&mut reader, "v.image_newline")?;

        #[cfg(feature = "test-hooks")]
        test_hooks::maybe_run_after_load_reads(&spec.path);

        // Post-read fingerprint recheck on BOTH the open fd (`fstat`) and path (`stat`)
        // to reject same-inode in-place rewrites OR atomic swaps that occurred while
        // streaming tensor payloads.
        let post_fd_meta = reader
            .get_ref()
            .metadata()
            .map_err(|e| bad(format!("post-read fstat {}: {e}", spec.path.display())))?;
        let post_fd_fp = compute_mmproj_fingerprint(&spec.path, &post_fd_meta, &cfg, &gguf);
        let post_path_meta = std::fs::metadata(&spec.path)
            .map_err(|e| bad(format!("post-read stat {}: {e}", spec.path.display())))?;
        let post_path_fp = compute_mmproj_fingerprint(&spec.path, &post_path_meta, &cfg, &gguf);
        if post_fd_fp != spec.fingerprint || post_path_fp != spec.fingerprint {
            return Err(bad(format!(
                "companion mmproj {} was modified in place while loading (fingerprint changed during read; reload model)",
                spec.path.display()
            )));
        }

        let mut all_refs: Vec<&MxArray> = Vec::with_capacity(9 + blocks.len() * 16);
        all_refs.push(&patch_embd_w);
        all_refs.push(&patch_embd_b);
        all_refs.push(&position_embd);
        for blk in &blocks {
            all_refs.extend([
                &blk.ln1_w,
                &blk.ln1_b,
                &blk.attn_q_w,
                &blk.attn_q_b,
                &blk.attn_k_w,
                &blk.attn_k_b,
                &blk.attn_v_w,
                &blk.attn_v_b,
                &blk.attn_out_w,
                &blk.attn_out_b,
                &blk.ln2_w,
                &blk.ln2_b,
                &blk.ffn_up_w,
                &blk.ffn_up_b,
                &blk.ffn_down_w,
                &blk.ffn_down_b,
            ]);
        }
        all_refs.extend([
            &mm_pre_norm_w,
            &mm_0_w,
            &mm_0_b,
            &mm_2_w,
            &mm_2_b,
            &image_newline,
        ]);
        MxArray::eval_arrays_with_context(&all_refs, "hy_v4_flash::vision::load")?;

        Ok(Self {
            config: cfg,
            patch_embd_w,
            patch_embd_b,
            position_embd,
            blocks,
            mm_pre_norm_w,
            mm_0_w,
            mm_0_b,
            mm_2_w,
            mm_2_b,
            image_newline,
        })
    }

    /// Encode one preprocessed NHWC image `[1, H, W, 3]` with patch grid `(ph, pw)`
    /// into `[oh * (ow + 1), projection_dim]` BF16 embeddings (`oh = ph / merge`,
    /// `ow = pw / merge`, with `v.image_newline` appended at the end of every row).
    pub fn forward(&self, pixel_values: &MxArray, ph: usize, pw: usize) -> Result<MxArray> {
        let cfg = &self.config;
        let p = cfg.patch_size as u32;
        let merge = cfg.spatial_merge_size;
        if ph == 0
            || pw == 0
            || !ph.is_multiple_of(merge)
            || !pw.is_multiple_of(merge)
            || ph.saturating_mul(pw) > MAX_VIT_SEQ_LEN
        {
            return Err(bad(format!("invalid patch grid {ph}x{pw}")));
        }

        // 1. Patch Conv2d [1, H, W, 3] -> [1, ph, pw, hidden] -> [ph * pw, hidden]
        let patches = conv2d_forward(
            pixel_values,
            &self.patch_embd_w,
            Some(&self.patch_embd_b),
            (p, p),
            (0, 0),
            (1, 1),
            1,
        )?;
        let seq = (ph * pw) as i64;
        let hidden = cfg.hidden_size as i64;
        let patches = patches.reshape(&[seq, hidden])?;

        // 2. Interpolated 2D position embeddings
        let pos = interpolate_pos_embd(&self.position_embd, cfg.pos_grid_size, ph, pw)?;
        // Run ViT trunk in BF16 when weights are BF16 (matching upstream mmproj-bf16), else f32.
        let compute_dt = self
            .blocks
            .first()
            .and_then(|b| b.attn_q_w.dtype().ok())
            .filter(|dt| matches!(dt, DType::BFloat16 | DType::Float16 | DType::Float32))
            .unwrap_or(DType::Float32);
        let mut x = patches.add(&pos)?;
        if x.dtype()? != compute_dt {
            x = x.astype(compute_dt)?;
        }

        // 3. 27 Pre-LN ViT blocks
        let head_dim = cfg.head_dim();
        for blk in &self.blocks {
            x = blk.forward(
                &x,
                cfg.num_heads,
                head_dim,
                cfg.layer_norm_eps,
                cfg.use_gelu,
            )?;
        }

        // 4. rmsnorm_mlp_adapter projector
        let mut x = rms_norm(&x, &self.mm_pre_norm_w, cfg.layer_norm_eps)?;
        if x.dtype()? != compute_dt {
            x = x.astype(compute_dt)?;
        }
        let x_grid = x.reshape(&[1, ph as i64, pw as i64, hidden])?;
        let m_u32 = merge as u32;
        let mm0_w = if self.mm_0_w.dtype()? == compute_dt {
            self.mm_0_w.clone()
        } else {
            self.mm_0_w.astype(compute_dt)?
        };
        let mm0_b = if self.mm_0_b.dtype()? == compute_dt {
            self.mm_0_b.clone()
        } else {
            self.mm_0_b.astype(compute_dt)?
        };
        let merged = conv2d_forward(
            &x_grid,
            &mm0_w,
            Some(&mm0_b),
            (m_u32, m_u32),
            (0, 0),
            (1, 1),
            1,
        )?;
        let act = if cfg.use_gelu {
            Activations::gelu_exact(&merged)?
        } else {
            Activations::gelu(&merged)?
        };
        let oh = ph / merge;
        let ow = pw / merge;
        let flat = act.reshape(&[(oh * ow) as i64, cfg.projector_hidden_size as i64])?;
        let proj = linear_bias(&flat, &self.mm_2_w, &self.mm_2_b)?;
        let proj_grid = proj.reshape(&[oh as i64, ow as i64, cfg.projection_dim as i64])?;

        // 5. Append v.image_newline at the end of every row -> [oh, ow + 1, projection_dim]
        let newline = self
            .image_newline
            .astype(proj_grid.dtype()?)?
            .reshape(&[1, 1, cfg.projection_dim as i64])?
            .broadcast_to(&[oh as i64, 1, cfg.projection_dim as i64])?;
        let with_nl = MxArray::concatenate(&proj_grid, &newline, 1)?;
        let out = with_nl
            .reshape(&[(oh * (ow + 1)) as i64, cfg.projection_dim as i64])?
            .astype(DType::BFloat16)?;
        MxArray::eval_arrays_with_context(&[&out], "hy_v4_flash::vision::forward")?;
        Ok(out)
    }
}
