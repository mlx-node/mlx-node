//! Offline pure-Rust converter for Qwen4 / Clef-2 safetensors checkpoints.
//!
//! Capabilities:
//! - Default: quantizes selected dense BF16 projections to MXFP8
//!   (`U32 [N, K/4]` packed E4M3 weights + `U8 [N, K/32]` ceiling-E8M0 scales).
//! - `--quantize-experts-nvfp4`: splits fused 3D BF16 routed experts
//!   (`*.mlp.experts.gate_up_proj` `[E, 2*I, H]` and `*.mlp.experts.down_proj` `[E, H, I]`)
//!   into per-expert ModelOpt NVFP4 tensors
//!   (`*.mlp.experts.{e}.{gate_proj,up_proj,down_proj}.{weight,weight_scale,weight_scale_2}`).
//! - `--quantize-ple-fp8`: quantizes BF16 PLE n-gram embedding shards
//!   (`*.ple_embedding.ngram_embedding.shard_{S}.weight`) to `F8_E4M3` with
//!   companion scalar `F32` `weight_scale`.
//!
//! Usage:
//!   quantize_qwen4_mxfp8 <src_dir> <dst_dir> [--copy] [--quantize-hc] [--quantize-ple]
//!                        [--quantize-experts-nvfp4] [--quantize-ple-fp8]
//!
//! Untouched shards are hard-linked by default (or copied with `--copy`).
//! Modified shards stream untouched tensors verbatim via an 8 MiB buffer and
//! emit contiguous, 8-byte-aligned safetensors files with updated
//! `model.safetensors.index.json` and `config.json`. Non-shard sidecars
//! (including `joint_head.safetensors`, `clair_head.safetensors`, configs, and
//! tokenizer files) are copied verbatim.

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
const NVFP4_BATCH_MAX_SRC_BYTES: usize = 128 << 20; // Bound per-batch BF16 staging RAM to ~128 MiB

const FP4_E2M1_MAX: f32 = 6.0;
const FP8_E4M3_MAX: f32 = 448.0;
const FP8_E4M3_MAX_BITS: u32 = 543 << 21; // 448.0f32.to_bits() == 0x43E0_0000
const FP8_SUBNORMAL_OFFSET_BITS: u32 = 141 << 23; // 2^14, ULP = 2^-9
const FP8_MIN_NORMAL_BITS: u32 = 121 << 23; // 2^-6
const FP8_NORMAL_REBIAS: u32 = (((7i32 - 127) as u32) << 23).wrapping_add(0x7_FFFF);
const NVFP4_SCALE2_FLOOR: f32 = 1e-30;

const USAGE: &str = "Usage: quantize_qwen4_mxfp8 <src_dir> <dst_dir> [--copy] [--quantize-hc] [--quantize-ple] [--quantize-experts-nvfp4] [--quantize-ple-fp8]";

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
    quantize_experts_nvfp4: bool,
    quantize_ple_fp8: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut positional: Vec<String> = Vec::new();
    let mut copy_untouched = false;
    let mut quantize_hc = false;
    let mut quantize_ple = false;
    let mut quantize_experts_nvfp4 = false;
    let mut quantize_ple_fp8 = false;

    for arg in env::args().skip(1) {
        match arg.as_str() {
            "--copy" => copy_untouched = true,
            "--quantize-hc" => quantize_hc = true,
            "--quantize-ple" => quantize_ple = true,
            "--quantize-experts-nvfp4" => quantize_experts_nvfp4 = true,
            "--quantize-ple-fp8" => quantize_ple_fp8 = true,
            "-h" | "--help" => return Err(USAGE.to_string()),
            other if other.starts_with('-') => {
                return Err(format!("Unknown flag: {other}"));
            }
            _ => positional.push(arg),
        }
    }
    if positional.len() != 2 {
        return Err(USAGE.to_string());
    }
    Ok(CliArgs {
        src_dir: PathBuf::from(&positional[0]),
        dst_dir: PathBuf::from(&positional[1]),
        copy_untouched,
        quantize_hc,
        quantize_ple,
        quantize_experts_nvfp4,
        quantize_ple_fp8,
    })
}

#[inline]
fn bf16_le_to_f32(pair: [u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(pair) as u32) << 16)
}

/// Round `x` to OCP FP8 E4M3FN (`[s:1][e:4][m:3]`, bias=7, max finite `±448.0`),
/// round-half-to-even, saturating at `±448.0` (`0x7E`/`0xFE`). Maps NaN to `0x00`.
#[inline]
fn f32_to_fp8_e4m3fn(x: f32) -> u8 {
    if x.is_nan() {
        return 0;
    }
    let raw = x.to_bits();
    let sign = raw & 0x8000_0000;
    let f_bits = raw ^ sign;
    let magnitude: u8 = if f_bits >= FP8_E4M3_MAX_BITS {
        0x7E
    } else if f_bits < FP8_MIN_NORMAL_BITS {
        let offset = (f32::from_bits(f_bits) + f32::from_bits(FP8_SUBNORMAL_OFFSET_BITS)).to_bits();
        offset.wrapping_sub(FP8_SUBNORMAL_OFFSET_BITS) as u8
    } else {
        let mantissa_odd = (f_bits >> 20) & 1;
        let rounded = f_bits
            .wrapping_add(FP8_NORMAL_REBIAS)
            .wrapping_add(mantissa_odd);
        (rounded >> 20) as u8
    };
    magnitude | (sign >> 24) as u8
}

/// Round non-negative scale `x` to unsigned FP8 E4M3FN (`0x00..=0x7E`, `[0.0, 448.0]`).
#[inline]
fn f32_to_ue4m3fn(x: f32) -> u8 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    f32_to_fp8_e4m3fn(x.min(FP8_E4M3_MAX)) & 0x7F
}

/// Decode one OCP FP8 E4M3FN byte to `f32`, matching `qwen4_exp::weights::fp8_e4m3_to_f32`
/// and `qwen4_moe_nvfp4.cu.inc`.
#[inline]
fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return 0.0;
    }
    let mag = if exp == 0 {
        (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let e = (exp as i32) - 7;
        (1.0f32 + (mant as f32) * 0.125f32) * f32::from_bits(((127 + e) as u32) << 23)
    };
    sign * mag
}

/// Round `x` to OCP FP4 E2M1 nibble (`[s:1][e:2][m:1]`, bias=1, magnitudes
/// `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`), round-to-nearest-even,
/// matching `q4nv_f32_to_e2m1_sw` and PTX `cvt.rn.satfinite.e2m1x2.f32`.
#[inline]
fn f32_to_e2m1(x: f32) -> u8 {
    if x.is_nan() {
        return 0;
    }
    let sign = ((x.to_bits() >> 28) & 8) as u8;
    let a = x.abs();
    let code: u8 = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    sign | code
}

#[cfg(test)]
#[inline]
fn e2m1_to_f32(nib: u8) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = LUT[(nib & 0x07) as usize];
    if (nib & 0x08) != 0 { -mag } else { mag }
}

struct Nvfp4Encoded {
    /// Packed E2M1 nibbles `U8 [rows, cols / 2]`: low nibble = even col, high nibble = odd col.
    weight: Vec<u8>,
    /// Per-16 block scales `F8_E4M3 [rows, cols / 16]` (positive UE4M3FN in `0x00..=0x7E`).
    weight_scale: Vec<u8>,
    /// Multiplicative tensor outer scale `F32 []`.
    weight_scale_2: f32,
}

/// Encode one 2D little-endian BF16 matrix `[rows, cols]` into ModelOpt NVFP4.
///
/// Dequantization contract (matching `qwen4_moe_nvfp4.cu.inc`):
///   `w[r, c] ≈ e2m1(nibble[r, c]) * e4m3fn(weight_scale[r, c / 16]) * weight_scale_2`
fn encode_bf16_matrix_nvfp4(
    bf16_le_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Nvfp4Encoded, String> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
        return Err(format!(
            "encode_bf16_matrix_nvfp4: invalid shape [{rows}, {cols}] (cols must be positive multiple of 16)"
        ));
    }
    let expected_bytes = rows
        .checked_mul(cols)
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| "encode_bf16_matrix_nvfp4: input size overflow".to_string())?;
    if bf16_le_bytes.len() != expected_bytes {
        return Err(format!(
            "encode_bf16_matrix_nvfp4: byte length {} != expected {expected_bytes}",
            bf16_le_bytes.len()
        ));
    }

    let mut amax = 0.0f32;
    for pair in bf16_le_bytes.as_chunks::<2>().0 {
        let a = bf16_le_to_f32(*pair).abs();
        if a.is_finite() && a > amax {
            amax = a;
        }
    }

    let weight_scale_2 = if amax > 0.0 {
        (amax / (FP4_E2M1_MAX * FP8_E4M3_MAX)).max(NVFP4_SCALE2_FLOOR)
    } else {
        NVFP4_SCALE2_FLOOR
    };
    let scale2_x_max = FP4_E2M1_MAX * weight_scale_2;

    let mut weight = vec![0u8; rows * (cols / 2)];
    let mut weight_scale = vec![0u8; rows * (cols / 16)];

    let raw_blocks = bf16_le_bytes.as_chunks::<32>().0;
    let dst_weight_blocks = weight.as_chunks_mut::<8>().0;

    for ((raw_block, dst_w), dst_s) in raw_blocks
        .iter()
        .zip(dst_weight_blocks.iter_mut())
        .zip(weight_scale.iter_mut())
    {
        let mut vals = [0.0f32; 16];
        let mut block_amax = 0.0f32;
        for (dst, pair) in vals.iter_mut().zip(raw_block.as_chunks::<2>().0) {
            let v = bf16_le_to_f32(*pair);
            let clean = if v.is_finite() { v } else { 0.0 };
            *dst = clean;
            let a = clean.abs();
            if a > block_amax {
                block_amax = a;
            }
        }
        if block_amax == 0.0 {
            *dst_s = 0;
            continue;
        }
        let raw_scale = (block_amax / scale2_x_max).clamp(0.0, FP8_E4M3_MAX);
        let scale_u8 = f32_to_ue4m3fn(raw_scale);
        *dst_s = scale_u8;
        let eff_scale = fp8_e4m3fn_to_f32(scale_u8) * weight_scale_2;
        if eff_scale <= 0.0 || !eff_scale.is_finite() {
            continue;
        }
        for p in 0..8 {
            let lo = f32_to_e2m1(vals[2 * p] / eff_scale);
            let hi = f32_to_e2m1(vals[2 * p + 1] / eff_scale);
            dst_w[p] = lo | (hi << 4);
        }
    }

    Ok(Nvfp4Encoded {
        weight,
        weight_scale,
        weight_scale_2,
    })
}

/// Encode a little-endian BF16 PLE n-gram embedding shard to signed `F8_E4M3` + scalar `F32` scale.
///
/// Dequantization contract (matching `qwen4_exp::weights::build_fp8_bf16_lut`):
///   `w[i] ≈ fp8_e4m3fn_to_f32(q[i]) * weight_scale`
fn encode_bf16_ple_fp8(bf16_le_bytes: &[u8]) -> Result<(Vec<u8>, f32), String> {
    if !bf16_le_bytes.len().is_multiple_of(2) {
        return Err(format!(
            "encode_bf16_ple_fp8: odd byte length {}",
            bf16_le_bytes.len()
        ));
    }
    let num_elems = bf16_le_bytes.len() / 2;
    let mut out = vec![0u8; num_elems];
    if num_elems == 0 {
        return Ok((out, 1.0));
    }

    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(num_elems)
        .max(1);

    let amax = if threads == 1 || bf16_le_bytes.len() < 64 * 1024 {
        let mut m = 0.0f32;
        for pair in bf16_le_bytes.as_chunks::<2>().0 {
            let a = bf16_le_to_f32(*pair).abs();
            if a.is_finite() && a > m {
                m = a;
            }
        }
        m
    } else {
        let chunk_elems = num_elems.div_ceil(threads);
        let mut partial = vec![0.0f32; num_elems.div_ceil(chunk_elems)];
        std::thread::scope(|scope| {
            for (in_chunk, max_slot) in bf16_le_bytes
                .chunks(chunk_elems * 2)
                .zip(partial.iter_mut())
            {
                scope.spawn(move || {
                    let mut m = 0.0f32;
                    for pair in in_chunk.as_chunks::<2>().0 {
                        let a = bf16_le_to_f32(*pair).abs();
                        if a.is_finite() && a > m {
                            m = a;
                        }
                    }
                    *max_slot = m;
                });
            }
        });
        partial.into_iter().fold(0.0f32, f32::max)
    };

    if amax == 0.0 {
        return Ok((out, 1.0));
    }
    let scale = (amax / FP8_E4M3_MAX).max(NVFP4_SCALE2_FLOOR);

    if threads == 1 || bf16_le_bytes.len() < 64 * 1024 {
        for (dst, pair) in out.iter_mut().zip(bf16_le_bytes.as_chunks::<2>().0) {
            let v = bf16_le_to_f32(*pair);
            *dst = if v.is_finite() {
                f32_to_fp8_e4m3fn(v / scale)
            } else {
                0
            };
        }
    } else {
        let chunk_elems = num_elems.div_ceil(threads);
        std::thread::scope(|scope| {
            for (in_chunk, out_chunk) in bf16_le_bytes
                .chunks(chunk_elems * 2)
                .zip(out.chunks_mut(chunk_elems))
            {
                scope.spawn(move || {
                    for (dst, pair) in out_chunk.iter_mut().zip(in_chunk.as_chunks::<2>().0) {
                        let v = bf16_le_to_f32(*pair);
                        *dst = if v.is_finite() {
                            f32_to_fp8_e4m3fn(v / scale)
                        } else {
                            0
                        };
                    }
                });
            }
        });
    }

    Ok((out, scale))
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Nvfp4FusedKind {
    /// `[E, 2*I, H]` -> per-expert `gate_proj [I, H]` + `up_proj [I, H]`
    GateUp,
    /// `[E, H, I]` -> per-expert `down_proj [H, I]`
    Down,
}

impl Nvfp4FusedKind {
    fn proj_names(self) -> &'static [&'static str] {
        match self {
            Self::GateUp => &["gate_proj", "up_proj"],
            Self::Down => &["down_proj"],
        }
    }
}

/// Parse a trunk fused expert tensor name (`layers.{L}.mlp.experts.{gate_up_proj,down_proj}[.weight]`,
/// excluding `mtp.*`). Returns `(layer_idx, experts_prefix, kind)` where `experts_prefix`
/// preserves the checkpoint prefix (e.g. `model.language_model.layers.0.mlp.experts`).
fn parse_fused_expert_name(raw_name: &str) -> Option<(usize, String, Nvfp4FusedKind)> {
    let stripped = strip_prefix_key(raw_name);
    let rest = stripped.strip_prefix("layers.")?;
    let (layer_s, tail) = rest.split_once(".mlp.experts.")?;
    let layer = layer_s.parse::<usize>().ok()?;

    let (kind, suffix) = match tail {
        "gate_up_proj" => (Nvfp4FusedKind::GateUp, ".gate_up_proj"),
        "gate_up_proj.weight" => (Nvfp4FusedKind::GateUp, ".gate_up_proj.weight"),
        "down_proj" => (Nvfp4FusedKind::Down, ".down_proj"),
        "down_proj.weight" => (Nvfp4FusedKind::Down, ".down_proj.weight"),
        _ => return None,
    };

    let experts_prefix = raw_name.strip_suffix(suffix)?.to_string();
    Some((layer, experts_prefix, kind))
}

/// Match trunk fused 3D BF16 routed-expert tensors (`layers.{L}.mlp.experts.gate_up_proj`
/// and `layers.{L}.mlp.experts.down_proj`, excluding `mtp.*`). Returns `(experts_prefix, kind)`
/// where `experts_prefix` preserves the checkpoint prefix (e.g. `model.language_model.layers.0.mlp.experts`).
fn classify_nvfp4_fused(
    raw_name: &str,
    dtype: &str,
    shape: &[usize],
    quantize_experts_nvfp4: bool,
) -> Option<(String, Nvfp4FusedKind)> {
    if !quantize_experts_nvfp4 || dtype != "BF16" || shape.len() != 3 {
        return None;
    }
    let (_, experts_prefix, kind) = parse_fused_expert_name(raw_name)?;

    let (e, d1, d2) = (shape[0], shape[1], shape[2]);
    if e == 0 || d1 == 0 || d2 == 0 || !d2.is_multiple_of(16) {
        return None;
    }
    if kind == Nvfp4FusedKind::GateUp && !d1.is_multiple_of(2) {
        return None;
    }

    Some((experts_prefix, kind))
}

/// Preflight all source shard headers before creating or writing any destination
/// files:
/// 1. When `--quantize-experts-nvfp4` is enabled, verify every fused routed-expert
///    layer has both `gate_up_proj` and `down_proj` (no duplicates, matching prefix,
///    3D `BF16`, matching `E > 0`, `gate_up == [E, 2*I, H]`, `down == [E, H, I]`,
///    `I > 0`, `H > 0`, `I % 16 == 0`, `H % 16 == 0`).
/// 2. Verify no generated tensor name (`*.scales` for MXFP8, per-expert
///    `*.{gate_proj,up_proj,down_proj}.{weight,weight_scale,weight_scale_2}` for
///    NVFP4, `*.weight_scale` for FP8 PLE) collides with any surviving source
///    tensor name or another generated tensor name in the same or another shard.
fn preflight_shards(src_dir: &Path, shard_names: &[String], args: &CliArgs) -> Result<(), String> {
    struct FoundProj {
        raw_name: String,
        experts_prefix: String,
        shard_name: String,
        dtype: String,
        shape: Vec<usize>,
    }

    #[derive(Default)]
    struct LayerPair {
        gate_up: Option<FoundProj>,
        down: Option<FoundProj>,
    }

    let mut layers: BTreeMap<usize, LayerPair> = BTreeMap::new();
    let mut surviving_keys: HashMap<String, String> = HashMap::new();
    let mut generated_keys: HashMap<String, (String, String)> = HashMap::new();

    let mut register_generated = |gen_name: String,
                                  src_name: &str,
                                  shard_name: &str|
     -> Result<(), String> {
        if let Some((prev_src, prev_shard)) = generated_keys.insert(
            gen_name.clone(),
            (src_name.to_string(), shard_name.to_string()),
        ) {
            return Err(format!(
                "preflight failed: generated tensor '{gen_name}' (from '{src_name}' in '{shard_name}') collides with generated tensor from '{prev_src}' in '{prev_shard}'"
            ));
        }
        Ok(())
    };

    for shard_name in shard_names {
        let shard_path = src_dir.join(shard_name);
        let parsed = read_header(&shard_path)?;
        for (name, h) in parsed.tensors {
            if args.quantize_experts_nvfp4
                && let Some((layer, experts_prefix, kind)) = parse_fused_expert_name(&name)
            {
                let entry = layers.entry(layer).or_default();
                let slot = match kind {
                    Nvfp4FusedKind::GateUp => &mut entry.gate_up,
                    Nvfp4FusedKind::Down => &mut entry.down,
                };
                if let Some(prev) = slot {
                    return Err(format!(
                        "NVFP4 preflight failed for layer {layer}: duplicate {:?} tensor '{}' in '{}' (already seen '{}' in '{}')",
                        kind, name, shard_name, prev.raw_name, prev.shard_name
                    ));
                }
                *slot = Some(FoundProj {
                    raw_name: name,
                    experts_prefix,
                    shard_name: shard_name.clone(),
                    dtype: h.dtype,
                    shape: h.shape,
                });
                continue;
            }

            if let Some(prev_shard) = surviving_keys.insert(name.clone(), shard_name.clone()) {
                return Err(format!(
                    "preflight failed: duplicate source tensor '{name}' in '{prev_shard}' and '{shard_name}'"
                ));
            }

            if should_quantize(
                &name,
                &h.dtype,
                &h.shape,
                args.quantize_hc,
                args.quantize_ple,
            ) {
                let stem = name
                    .strip_suffix(".weight")
                    .ok_or_else(|| format!("target tensor '{name}' does not end with .weight"))?;
                let scales_name = format!("{stem}.scales");
                register_generated(scales_name, &name, shard_name)?;
            } else if let Some((scale_name, _)) =
                classify_ple_fp8(&name, &h.dtype, &h.shape, args.quantize_ple_fp8)
            {
                register_generated(scale_name, &name, shard_name)?;
            }
        }
    }

    for (layer, pair) in layers {
        let Some(gu) = pair.gate_up else {
            let down = pair
                .down
                .as_ref()
                .map_or("down_proj", |d| d.raw_name.as_str());
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: found '{down}' without matching gate_up_proj"
            ));
        };
        let Some(dn) = pair.down else {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: found '{}' without matching down_proj",
                gu.raw_name
            ));
        };
        if gu.experts_prefix != dn.experts_prefix {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: mismatched expert prefixes '{}' vs '{}'",
                gu.experts_prefix, dn.experts_prefix
            ));
        }
        if gu.dtype != "BF16" {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: '{}' in '{}' has dtype '{}' (expected BF16)",
                gu.raw_name, gu.shard_name, gu.dtype
            ));
        }
        if dn.dtype != "BF16" {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: '{}' in '{}' has dtype '{}' (expected BF16)",
                dn.raw_name, dn.shard_name, dn.dtype
            ));
        }
        if gu.shape.len() != 3 {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: '{}' in '{}' has shape {:?} (expected 3D [E, 2*I, H])",
                gu.raw_name, gu.shard_name, gu.shape
            ));
        }
        if dn.shape.len() != 3 {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: '{}' in '{}' has shape {:?} (expected 3D [E, H, I])",
                dn.raw_name, dn.shard_name, dn.shape
            ));
        }
        let (e_gu, two_i, h_gu) = (gu.shape[0], gu.shape[1], gu.shape[2]);
        let (e_dn, h_dn, i_dn) = (dn.shape[0], dn.shape[1], dn.shape[2]);
        if e_gu == 0 || e_gu != e_dn {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: expert count mismatch between '{}' ({:?}) and '{}' ({:?})",
                gu.raw_name, gu.shape, dn.raw_name, dn.shape
            ));
        }
        if two_i == 0 || !two_i.is_multiple_of(2) || two_i / 2 != i_dn || i_dn == 0 {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: intermediate dim mismatch between '{}' ({:?}) and '{}' ({:?})",
                gu.raw_name, gu.shape, dn.raw_name, dn.shape
            ));
        }
        if h_gu == 0 || h_gu != h_dn {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: hidden dim mismatch between '{}' ({:?}) and '{}' ({:?})",
                gu.raw_name, gu.shape, dn.raw_name, dn.shape
            ));
        }
        if !h_gu.is_multiple_of(16) {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: hidden dim H={h_gu} in '{}' is not divisible by 16",
                gu.raw_name
            ));
        }
        if !i_dn.is_multiple_of(16) {
            return Err(format!(
                "NVFP4 preflight failed for layer {layer}: intermediate dim I={i_dn} in '{}' is not divisible by 16",
                dn.raw_name
            ));
        }

        for e in 0..e_gu {
            for (proj_name, src_name, src_shard) in [
                ("gate_proj", gu.raw_name.as_str(), gu.shard_name.as_str()),
                ("up_proj", gu.raw_name.as_str(), gu.shard_name.as_str()),
                ("down_proj", dn.raw_name.as_str(), dn.shard_name.as_str()),
            ] {
                for suffix in ["weight", "weight_scale", "weight_scale_2"] {
                    let gen_name = format!("{}.{e}.{proj_name}.{suffix}", gu.experts_prefix);
                    register_generated(gen_name, src_name, src_shard)?;
                }
            }
        }
    }

    for (gen_name, (src_tensor, gen_shard)) in &generated_keys {
        if let Some(existing_shard) = surviving_keys.get(gen_name) {
            return Err(format!(
                "preflight failed: generated tensor '{gen_name}' (from '{src_tensor}' in '{gen_shard}') collides with existing tensor in '{existing_shard}'"
            ));
        }
    }

    Ok(())
}

/// Match 2D BF16 PLE n-gram embedding shards (`*.ple_embedding.ngram_embedding.*.weight`).
/// Returns `(scale_name, module_name)` where `scale_name` is `{stem}.weight_scale` and
/// `module_name` is the `*.ple_embedding.ngram_embedding` module key for `config.json`.
fn classify_ple_fp8(
    raw_name: &str,
    dtype: &str,
    shape: &[usize],
    quantize_ple_fp8: bool,
) -> Option<(String, String)> {
    if !quantize_ple_fp8 || dtype != "BF16" || shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
        return None;
    }
    let stripped = strip_prefix_key(raw_name);
    if !stripped.contains(".ple_embedding.ngram_embedding.") || !stripped.ends_with(".weight") {
        return None;
    }
    let stem = raw_name.strip_suffix(".weight")?;
    let scale_name = format!("{stem}.weight_scale");
    let module_name = raw_name
        .split_once(".shard_")
        .map_or(stem, |(prefix, _)| prefix)
        .to_string();
    Some((scale_name, module_name))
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
    PleFp8Weight {
        name: String,
        scale_name: String,
        shape: Vec<usize>,
        src_offset: u64,
        src_bytes: u64,
        bytes: u64,
    },
    Nvfp4Fused {
        src_name: String,
        experts_prefix: String,
        kind: Nvfp4FusedKind,
        num_experts: usize,
        proj_rows: usize,
        proj_cols: usize,
        src_offset: u64,
        w_bytes: u64,
        s_bytes: u64,
        s_aligned: bool,
    },
    Buffered {
        name: String,
        dtype: String,
        shape: Vec<usize>,
        bytes: u64,
    },
}

impl OutItem {
    fn emit_header_entries(
        &self,
        header_map: &mut Map<String, Value>,
        cur_off: &mut u64,
    ) -> Result<(), String> {
        let mut push_entry =
            |name: String, dtype: &str, shape: &[usize], len: u64| -> Result<(), String> {
                let end = cur_off
                    .checked_add(len)
                    .ok_or_else(|| format!("output offset overflow on '{name}'"))?;
                if header_map
                    .insert(
                        name.clone(),
                        json!({
                            "dtype": dtype,
                            "shape": shape,
                            "data_offsets": [*cur_off, end],
                        }),
                    )
                    .is_some()
                {
                    return Err(format!("duplicate output header tensor '{name}'"));
                }
                *cur_off = end;
                Ok(())
            };

        match self {
            Self::Verbatim {
                name,
                dtype,
                shape,
                bytes,
                ..
            } => push_entry(name.clone(), dtype, shape, *bytes),
            Self::QuantWeight {
                name, shape, bytes, ..
            } => push_entry(name.clone(), "U32", shape, *bytes),
            Self::PleFp8Weight {
                name, shape, bytes, ..
            } => push_entry(name.clone(), "F8_E4M3", shape, *bytes),
            Self::Buffered {
                name,
                dtype,
                shape,
                bytes,
            } => push_entry(name.clone(), dtype, shape, *bytes),
            Self::Nvfp4Fused {
                experts_prefix,
                kind,
                num_experts,
                proj_rows,
                proj_cols,
                w_bytes,
                s_bytes,
                s_aligned,
                ..
            } => {
                let w_shape = [*proj_rows, *proj_cols / 2];
                let s_shape = [*proj_rows, *proj_cols / 16];
                for e in 0..*num_experts {
                    for proj_name in kind.proj_names() {
                        push_entry(
                            format!("{experts_prefix}.{e}.{proj_name}.weight"),
                            "U8",
                            &w_shape,
                            *w_bytes,
                        )?;
                        if *s_aligned {
                            push_entry(
                                format!("{experts_prefix}.{e}.{proj_name}.weight_scale"),
                                "F8_E4M3",
                                &s_shape,
                                *s_bytes,
                            )?;
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

struct ShardSummary {
    quantized_dense_tensors: usize,
    quantized_nvfp4_experts: usize,
    quantized_ple_fp8_tensors: usize,
    added_tensors: Vec<String>,
    removed_tensors: Vec<String>,
    nvfp4_modules: BTreeSet<String>,
    ple_fp8_modules: BTreeSet<String>,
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

    let has_target = tensors.iter().any(|(name, h)| {
        should_quantize(
            name,
            &h.dtype,
            &h.shape,
            args.quantize_hc,
            args.quantize_ple,
        ) || classify_nvfp4_fused(name, &h.dtype, &h.shape, args.quantize_experts_nvfp4).is_some()
            || classify_ple_fp8(name, &h.dtype, &h.shape, args.quantize_ple_fp8).is_some()
    });

    if !has_target {
        link_or_copy(src_path, dst_path, args.copy_untouched)?;
        return Ok(ShardSummary {
            quantized_dense_tensors: 0,
            quantized_nvfp4_experts: 0,
            quantized_ple_fp8_tensors: 0,
            added_tensors: Vec::new(),
            removed_tensors: Vec::new(),
            nvfp4_modules: BTreeSet::new(),
            ple_fp8_modules: BTreeSet::new(),
            src_data_bytes,
            dst_data_bytes: src_data_bytes,
            rewritten: false,
        });
    }

    // Partition output entries into 8-byte-multiple entries first (preserving
    // original file order, keeping every large matrix, MXFP8 tensor, and NVFP4
    // expert weight/scale strictly 8-byte aligned with zero gaps) followed by
    // any non-8-byte-multiple entries (e.g. 4-byte F32 scalars) at the tail.
    let mut aligned_items: Vec<OutItem> = Vec::with_capacity(tensors.len() + 32);
    let mut tail_items: Vec<OutItem> = Vec::new();
    let mut added_tensors: Vec<String> = Vec::new();
    let mut removed_tensors: Vec<String> = Vec::new();
    let mut nvfp4_modules: BTreeSet<String> = BTreeSet::new();
    let mut ple_fp8_modules: BTreeSet<String> = BTreeSet::new();
    let mut quantized_dense_tensors = 0usize;
    let mut quantized_nvfp4_experts = 0usize;
    let mut quantized_ple_fp8_tensors = 0usize;
    let mut total_header_entries = 0usize;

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
            quantized_dense_tensors += 1;
            added_tensors.push(scales_name.clone());
            total_header_entries += 2;

            aligned_items.push(OutItem::QuantWeight {
                name,
                scales_name: scales_name.clone(),
                shape: vec![n, k / 4],
                src_offset: h.data_offsets[0],
                src_bytes: orig_bytes,
                k,
                bytes: w_bytes,
            });
            let sc_item = OutItem::Buffered {
                name: scales_name,
                dtype: "U8".to_string(),
                shape: vec![n, k / 32],
                bytes: s_bytes,
            };
            if s_bytes.is_multiple_of(8) {
                aligned_items.push(sc_item);
            } else {
                tail_items.push(sc_item);
            }
        } else if let Some((experts_prefix, kind)) =
            classify_nvfp4_fused(&name, &h.dtype, &h.shape, args.quantize_experts_nvfp4)
        {
            let num_experts = h.shape[0];
            let d1 = h.shape[1];
            let d2 = h.shape[2];
            let expected_bf16 = (num_experts as u64)
                .checked_mul(d1 as u64)
                .and_then(|v| v.checked_mul(d2 as u64))
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| format!("size overflow for '{name}'"))?;
            if orig_bytes != expected_bf16 {
                return Err(format!(
                    "BF16 expert tensor '{name}' byte length {orig_bytes} != expected {expected_bf16}"
                ));
            }
            let proj_rows = match kind {
                Nvfp4FusedKind::GateUp => d1 / 2,
                Nvfp4FusedKind::Down => d1,
            };
            let proj_cols = d2;
            let w_bytes = (proj_rows as u64) * ((proj_cols / 2) as u64);
            let s_bytes = (proj_rows as u64) * ((proj_cols / 16) as u64);
            let s_aligned = s_bytes.is_multiple_of(8);
            let projs = kind.proj_names();

            removed_tensors.push(name.clone());
            nvfp4_modules.insert(experts_prefix.clone());
            quantized_nvfp4_experts += num_experts * projs.len();
            total_header_entries += num_experts * projs.len() * 3;

            for e in 0..num_experts {
                for proj_name in projs {
                    let base = format!("{experts_prefix}.{e}.{proj_name}");
                    let w_name = format!("{base}.weight");
                    let s_name = format!("{base}.weight_scale");
                    let s2_name = format!("{base}.weight_scale_2");
                    added_tensors.push(w_name);
                    added_tensors.push(s_name.clone());
                    added_tensors.push(s2_name.clone());

                    if !s_aligned {
                        tail_items.push(OutItem::Buffered {
                            name: s_name,
                            dtype: "F8_E4M3".to_string(),
                            shape: vec![proj_rows, proj_cols / 16],
                            bytes: s_bytes,
                        });
                    }
                    tail_items.push(OutItem::Buffered {
                        name: s2_name,
                        dtype: "F32".to_string(),
                        shape: Vec::new(),
                        bytes: 4,
                    });
                }
            }

            // `proj_cols` is a multiple of 16, so `w_bytes = proj_rows * (proj_cols / 2)`
            // is always a multiple of 8.
            aligned_items.push(OutItem::Nvfp4Fused {
                src_name: name,
                experts_prefix,
                kind,
                num_experts,
                proj_rows,
                proj_cols,
                src_offset: h.data_offsets[0],
                w_bytes,
                s_bytes,
                s_aligned,
            });
        } else if let Some((scale_name, module_name)) =
            classify_ple_fp8(&name, &h.dtype, &h.shape, args.quantize_ple_fp8)
        {
            let rows = h.shape[0];
            let cols = h.shape[1];
            let expected_bf16 = (rows as u64)
                .checked_mul(cols as u64)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| format!("size overflow for '{name}'"))?;
            if orig_bytes != expected_bf16 {
                return Err(format!(
                    "BF16 PLE tensor '{name}' byte length {orig_bytes} != expected {expected_bf16}"
                ));
            }
            let fp8_bytes = (rows as u64) * (cols as u64);
            quantized_ple_fp8_tensors += 1;
            added_tensors.push(scale_name.clone());
            ple_fp8_modules.insert(module_name);
            total_header_entries += 2;

            let w_item = OutItem::PleFp8Weight {
                name,
                scale_name: scale_name.clone(),
                shape: vec![rows, cols],
                src_offset: h.data_offsets[0],
                src_bytes: orig_bytes,
                bytes: fp8_bytes,
            };
            if fp8_bytes.is_multiple_of(8) {
                aligned_items.push(w_item);
            } else {
                tail_items.push(w_item);
            }
            tail_items.push(OutItem::Buffered {
                name: scale_name,
                dtype: "F32".to_string(),
                shape: Vec::new(),
                bytes: 4,
            });
        } else {
            total_header_entries += 1;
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
    let mut header_map = Map::with_capacity(total_header_entries + 1);
    if let Some(meta) = metadata {
        header_map.insert("__metadata__".to_string(), meta);
    }
    let mut cur_off = 0u64;
    for item in &out_items {
        item.emit_header_entries(&mut header_map, &mut cur_off)?;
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
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .max(1);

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

        let mut pending_buffers: HashMap<String, Vec<u8>> = HashMap::new();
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
                    pending_buffers.insert(scales_name.clone(), scales);
                    written_data += *bytes;
                }
                OutItem::PleFp8Weight {
                    name,
                    scale_name,
                    src_offset,
                    src_bytes,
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
                    let (fp8, scale) =
                        encode_bf16_ple_fp8(&raw).map_err(|e| format!("encode '{name}': {e}"))?;
                    drop(raw);
                    if fp8.len() as u64 != *bytes {
                        return Err(format!(
                            "encoded FP8 PLE '{name}' byte length {} != expected {bytes}",
                            fp8.len()
                        ));
                    }
                    writer
                        .write_all(&fp8)
                        .map_err(|e| format!("write '{name}': {e}"))?;
                    pending_buffers.insert(scale_name.clone(), scale.to_le_bytes().to_vec());
                    written_data += *bytes;
                }
                OutItem::Nvfp4Fused {
                    src_name,
                    experts_prefix,
                    kind,
                    num_experts,
                    proj_rows,
                    proj_cols,
                    src_offset,
                    w_bytes,
                    s_bytes,
                    s_aligned,
                } => {
                    let projs = kind.proj_names();
                    let projs_per_expert = projs.len();
                    let proj_src_bytes = (*proj_rows)
                        .checked_mul(*proj_cols)
                        .and_then(|v| v.checked_mul(2))
                        .ok_or_else(|| format!("src byte size overflow for '{src_name}'"))?;
                    let expert_src_bytes = proj_src_bytes
                        .checked_mul(projs_per_expert)
                        .ok_or_else(|| format!("expert byte size overflow for '{src_name}'"))?;

                    // Process bounded batches of experts so RAM stays <= ~128 MiB
                    // while all CPU threads quantize matrices in parallel.
                    let max_by_mem = (NVFP4_BATCH_MAX_SRC_BYTES / expert_src_bytes.max(1)).max(1);
                    let batch_experts = (*num_experts).min(max_by_mem);

                    src_file
                        .seek(SeekFrom::Start(data_base + *src_offset))
                        .map_err(|e| format!("seek '{src_name}': {e}"))?;

                    let mut raw_buf = vec![0u8; batch_experts * expert_src_bytes];
                    let mut e_start = 0usize;
                    while e_start < *num_experts {
                        let count = (*num_experts - e_start).min(batch_experts);
                        let batch_bytes = count * expert_src_bytes;
                        let batch_slice = &mut raw_buf[..batch_bytes];
                        src_file.read_exact(batch_slice).map_err(|e| {
                            format!(
                                "read '{src_name}' experts {e_start}..{}: {e}",
                                e_start + count
                            )
                        })?;

                        let num_mats = count * projs_per_expert;
                        let mut encoded: Vec<Result<Nvfp4Encoded, String>> = (0..num_mats)
                            .map(|_| Err("uninitialized NVFP4 worker slot".to_string()))
                            .collect();
                        let worker_threads = threads.min(num_mats).max(1);
                        let raw_ref: &[u8] = batch_slice;
                        if worker_threads == 1 {
                            for (m, slot) in encoded.iter_mut().enumerate() {
                                let mat = &raw_ref[m * proj_src_bytes..(m + 1) * proj_src_bytes];
                                *slot = encode_bf16_matrix_nvfp4(mat, *proj_rows, *proj_cols);
                            }
                        } else {
                            let chunk_mats = num_mats.div_ceil(worker_threads);
                            std::thread::scope(|scope| {
                                for (chunk_idx, res_chunk) in
                                    encoded.chunks_mut(chunk_mats).enumerate()
                                {
                                    let base_m = chunk_idx * chunk_mats;
                                    let rows = *proj_rows;
                                    let cols = *proj_cols;
                                    scope.spawn(move || {
                                        for (off_m, slot) in res_chunk.iter_mut().enumerate() {
                                            let m = base_m + off_m;
                                            let mat = &raw_ref
                                                [m * proj_src_bytes..(m + 1) * proj_src_bytes];
                                            *slot = encode_bf16_matrix_nvfp4(mat, rows, cols);
                                        }
                                    });
                                }
                            });
                        }

                        for (m, res) in encoded.into_iter().enumerate() {
                            let e = e_start + m / projs_per_expert;
                            let proj_name = projs[m % projs_per_expert];
                            let enc = res.map_err(|err| {
                                format!("encode '{experts_prefix}.{e}.{proj_name}': {err}")
                            })?;
                            if enc.weight.len() as u64 != *w_bytes {
                                return Err(format!(
                                    "encoded NVFP4 weight '{experts_prefix}.{e}.{proj_name}' byte length {} != expected {w_bytes}",
                                    enc.weight.len()
                                ));
                            }
                            if enc.weight_scale.len() as u64 != *s_bytes {
                                return Err(format!(
                                    "encoded NVFP4 scale '{experts_prefix}.{e}.{proj_name}' byte length {} != expected {s_bytes}",
                                    enc.weight_scale.len()
                                ));
                            }
                            writer.write_all(&enc.weight).map_err(|err| {
                                format!("write '{experts_prefix}.{e}.{proj_name}.weight': {err}")
                            })?;
                            written_data += *w_bytes;
                            if *s_aligned {
                                writer.write_all(&enc.weight_scale).map_err(|err| {
                                    format!(
                                        "write '{experts_prefix}.{e}.{proj_name}.weight_scale': {err}"
                                    )
                                })?;
                                written_data += *s_bytes;
                            } else {
                                pending_buffers.insert(
                                    format!("{experts_prefix}.{e}.{proj_name}.weight_scale"),
                                    enc.weight_scale,
                                );
                            }
                            pending_buffers.insert(
                                format!("{experts_prefix}.{e}.{proj_name}.weight_scale_2"),
                                enc.weight_scale_2.to_le_bytes().to_vec(),
                            );
                        }
                        e_start += count;
                    }
                }
                OutItem::Buffered { name, bytes, .. } => {
                    let buf = pending_buffers.remove(name).ok_or_else(|| {
                        format!("internal error: missing encoded companion tensor '{name}'")
                    })?;
                    if buf.len() as u64 != *bytes {
                        return Err(format!(
                            "encoded tensor '{name}' byte length {} != expected {bytes}",
                            buf.len()
                        ));
                    }
                    writer
                        .write_all(&buf)
                        .map_err(|e| format!("write '{name}': {e}"))?;
                    written_data += *bytes;
                }
            }
        }

        if !pending_buffers.is_empty() {
            return Err(format!(
                "internal error: {} unwritten companion tensors in '{}'",
                pending_buffers.len(),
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
        quantized_dense_tensors,
        quantized_nvfp4_experts,
        quantized_ple_fp8_tensors,
        added_tensors,
        removed_tensors,
        nvfp4_modules,
        ple_fp8_modules,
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

fn update_config_json(
    cfg: &mut Value,
    quantize_experts_nvfp4: bool,
    quantize_ple_fp8: bool,
    nvfp4_modules: &BTreeSet<String>,
    ple_fp8_modules: &BTreeSet<String>,
) {
    let Some(obj) = cfg.as_object_mut() else {
        return;
    };
    obj.insert(
        "mxfp8_dense".to_string(),
        json!({
            "bits": 8,
            "group_size": 32,
        }),
    );
    if quantize_experts_nvfp4 && !nvfp4_modules.is_empty() {
        // Emit ModelOpt quantization_config and never emit MLX "quantization".
        obj.remove("quantization");

        let mut quantized_layers = Map::new();
        // Preserve any existing compatible ModelOpt quantized_layers entries
        // (e.g. pre-quantized FP8 PLE layers) before merging newly quantized layers.
        if let Some(existing_qcfg) = obj.get("quantization_config").and_then(Value::as_object)
            && existing_qcfg
                .get("quant_method")
                .and_then(Value::as_str)
                .is_some_and(|m| m.eq_ignore_ascii_case("modelopt"))
            && let Some(existing_ql) = existing_qcfg
                .get("quantized_layers")
                .and_then(Value::as_object)
        {
            for (k, v) in existing_ql {
                quantized_layers.insert(k.clone(), v.clone());
            }
        }
        for module in nvfp4_modules {
            quantized_layers.insert(
                module.clone(),
                json!({
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                }),
            );
        }
        if quantize_ple_fp8 {
            for module in ple_fp8_modules {
                quantized_layers.insert(
                    module.clone(),
                    json!({
                        "quant_algo": "FP8",
                    }),
                );
            }
        }
        let mut distinct_algos: BTreeSet<String> = BTreeSet::new();
        for layer_cfg in quantized_layers.values() {
            if let Some(algo) = layer_cfg
                .as_object()
                .and_then(|m| m.get("quant_algo"))
                .and_then(Value::as_str)
            {
                distinct_algos.insert(algo.to_ascii_uppercase());
            }
        }
        let quant_algo = if distinct_algos.len() > 1 {
            "MIXED_PRECISION"
        } else {
            "NVFP4"
        };
        obj.insert(
            "quantization_config".to_string(),
            json!({
                "quant_method": "modelopt",
                "quant_algo": quant_algo,
                "quantized_layers": quantized_layers,
            }),
        );
    } else if quantize_ple_fp8
        && !ple_fp8_modules.is_empty()
        && let Some(qcfg) = obj
            .get_mut("quantization_config")
            .and_then(Value::as_object_mut)
        && qcfg
            .get("quant_method")
            .and_then(Value::as_str)
            .is_some_and(|m| m.eq_ignore_ascii_case("modelopt"))
    {
        qcfg.insert(
            "quant_algo".to_string(),
            Value::String("MIXED_PRECISION".to_string()),
        );
        let ql = qcfg
            .entry("quantized_layers".to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(ql_obj) = ql.as_object_mut() {
            for module in ple_fp8_modules {
                ql_obj.insert(
                    module.clone(),
                    json!({
                        "quant_algo": "FP8",
                    }),
                );
            }
        }
    }
}

fn should_skip_sidecar_name(name: &str, skip_names_lower: &BTreeSet<String>) -> bool {
    skip_names_lower.contains(&name.to_ascii_lowercase())
}

/// Copy `src` to `dst` without overwriting an existing hard-linked file in place:
/// writes into an exclusively created temporary file in `dst`'s directory, flushes
/// and closes it, unlinks any pre-existing `dst` entry (leaving any hard-link
/// target untouched), and renames the temporary file into place.
fn copy_file_atomic(src: &Path, dst: &Path) -> Result<(), String> {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let base_name = dst
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sidecar");
    let mut tmp_path = dst.with_file_name(format!(".{base_name}.{pid}.{nanos}.tmp"));
    let mut tmp_file = None;
    for attempt in 0u32..64 {
        let candidate = if attempt == 0 {
            tmp_path.clone()
        } else {
            dst.with_file_name(format!(".{base_name}.{pid}.{nanos}.{attempt}.tmp"))
        };
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(f) => {
                tmp_path = candidate;
                tmp_file = Some(f);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create '{}': {e}", candidate.display())),
        }
    }
    let tmp_file = tmp_file.ok_or_else(|| {
        format!(
            "failed to allocate unique temp file for '{}'",
            dst.display()
        )
    })?;

    let copy_res: Result<(), String> = (|| {
        let mut reader = File::open(src).map_err(|e| format!("open '{}': {e}", src.display()))?;
        let mut writer = BufWriter::with_capacity(COPY_BUF_BYTES.min(1 << 20), tmp_file);
        std::io::copy(&mut reader, &mut writer)
            .map_err(|e| format!("copy '{}' -> '{}': {e}", src.display(), tmp_path.display()))?;
        writer
            .flush()
            .map_err(|e| format!("flush '{}': {e}", tmp_path.display()))?;
        Ok(())
    })();
    if let Err(err) = copy_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    match fs::symlink_metadata(dst) {
        Ok(_) => {
            if let Err(e) = fs::remove_file(dst) {
                let _ = fs::remove_file(&tmp_path);
                return Err(format!("remove existing '{}': {e}", dst.display()));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("inspect '{}': {e}", dst.display()));
        }
    }

    if let Err(e) = fs::rename(&tmp_path, dst) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "rename '{}' -> '{}': {e}",
            tmp_path.display(),
            dst.display()
        ));
    }
    Ok(())
}

/// Copy all non-shard sidecars (`joint_head.safetensors`, `clair_head.safetensors`,
/// `joint_head_config.json`, `tiktoken.model`, `tokenizer_config.json`,
/// `preprocessor_config.json`, `processor_config.json`,
/// `video_preprocessor_config.json`, `generation_config.json`, `LICENSE`,
/// `README.md`, `tokenizer-compat/`, etc.) verbatim via temp-file + unlink + rename.
///
/// Skips model shard safetensors, `model.safetensors.index.json`, and `config.json`
/// using both canonicalized source paths and case-insensitive filename matching so
/// case-mismatched names on Windows/macOS never overwrite converted shards, and
/// fails closed if any remaining sidecar destination aliases an emitted output file.
fn copy_sidecars(
    src_dir: &Path,
    dst_dir: &Path,
    dst_canon: &Path,
    model_shards: &BTreeSet<String>,
    emitted_dst_canon: &BTreeSet<PathBuf>,
) -> Result<(), String> {
    let mut skip_names_lower: BTreeSet<String> = BTreeSet::new();
    skip_names_lower.insert("model.safetensors.index.json".to_string());
    skip_names_lower.insert("config.json".to_string());

    let mut skip_src_canon: BTreeSet<PathBuf> = BTreeSet::new();
    for meta_name in ["model.safetensors.index.json", "config.json"] {
        if let Ok(c) = fs::canonicalize(src_dir.join(meta_name)) {
            skip_src_canon.insert(c);
        }
    }
    for shard in model_shards {
        skip_names_lower.insert(shard.to_ascii_lowercase());
        if let Some(base) = Path::new(shard).file_name().and_then(|n| n.to_str()) {
            skip_names_lower.insert(base.to_ascii_lowercase());
        }
        if let Ok(c) = fs::canonicalize(src_dir.join(shard)) {
            skip_src_canon.insert(c);
        }
    }

    let entries =
        fs::read_dir(src_dir).map_err(|e| format!("read_dir '{}': {e}", src_dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if path.is_dir() && name == "tokenizer-compat" {
            let dst_sub = dst_dir.join(name);
            ensure_safe_dst_subdir(&dst_sub, dst_canon)?;
            fs::create_dir_all(&dst_sub)
                .map_err(|e| format!("create_dir_all '{}': {e}", dst_sub.display()))?;
            ensure_safe_dst_subdir(&dst_sub, dst_canon)?;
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
                ensure_safe_dst_file(&sub_dst, dst_canon)?;
                copy_file_atomic(&sub_path, &sub_dst)?;
            }
            continue;
        }
        if !path.is_file() {
            continue;
        }
        if let Ok(path_canon) = fs::canonicalize(&path)
            && skip_src_canon.contains(&path_canon)
        {
            continue;
        }
        if should_skip_sidecar_name(name, &skip_names_lower) {
            continue;
        }
        let dst = dst_dir.join(name);
        ensure_safe_dst_file(&dst, dst_canon)?;
        if dst.exists() {
            let dst_file_canon = fs::canonicalize(&dst)
                .map_err(|e| format!("canonicalize '{}': {e}", dst.display()))?;
            if emitted_dst_canon.contains(&dst_file_canon) {
                return Err(format!(
                    "refusing to copy sidecar '{name}': destination '{}' aliases an emitted checkpoint file",
                    dst.display()
                ));
            }
        }
        copy_file_atomic(&path, &dst)?;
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

    // Preflight all source shard headers (NVFP4 expert pair completeness/shapes
    // and cross-shard generated tensor key collisions) BEFORE creating the
    // destination directory or writing any output file.
    preflight_shards(&args.src_dir, &shard_names, &args)?;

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

    let model_shards: BTreeSet<String> = shard_names.iter().cloned().collect();
    let mut emitted_dst_canon: BTreeSet<PathBuf> = BTreeSet::new();
    let mut copy_buf = vec![0u8; COPY_BUF_BYTES];
    let mut total_dense = 0usize;
    let mut total_nvfp4_experts = 0usize;
    let mut total_ple_fp8 = 0usize;
    let mut total_rewritten_shards = 0usize;
    let mut total_src_bytes = 0u64;
    let mut total_dst_bytes = 0u64;
    let mut added_tensor_map: BTreeMap<String, String> = BTreeMap::new();
    let mut removed_tensors: Vec<String> = Vec::new();
    let mut all_nvfp4_modules: BTreeSet<String> = BTreeSet::new();
    let mut all_ple_fp8_modules: BTreeSet<String> = BTreeSet::new();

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
        emitted_dst_canon.insert(
            fs::canonicalize(&dst_shard).map_err(|e| {
                format!("canonicalize emitted shard '{}': {e}", dst_shard.display())
            })?,
        );
        total_dense += summary.quantized_dense_tensors;
        total_nvfp4_experts += summary.quantized_nvfp4_experts;
        total_ple_fp8 += summary.quantized_ple_fp8_tensors;
        if summary.rewritten {
            total_rewritten_shards += 1;
        }
        total_src_bytes += summary.src_data_bytes;
        total_dst_bytes += summary.dst_data_bytes;
        for added in summary.added_tensors {
            added_tensor_map.insert(added, shard_name.clone());
        }
        removed_tensors.extend(summary.removed_tensors);
        all_nvfp4_modules.extend(summary.nvfp4_modules);
        all_ple_fp8_modules.extend(summary.ple_fp8_modules);

        let action = if summary.rewritten {
            "rewritten"
        } else if args.copy_untouched {
            "copied"
        } else {
            "hard-linked"
        };
        if args.quantize_experts_nvfp4 || args.quantize_ple_fp8 {
            println!(
                "[{}/{}] {shard_name}: {action} ({} dense MXFP8, {} NVFP4 experts, {} FP8 PLE; {:.2} MiB -> {:.2} MiB)",
                idx + 1,
                shard_names.len(),
                summary.quantized_dense_tensors,
                summary.quantized_nvfp4_experts,
                summary.quantized_ple_fp8_tensors,
                summary.src_data_bytes as f64 / (1024.0 * 1024.0),
                summary.dst_data_bytes as f64 / (1024.0 * 1024.0),
            );
        } else {
            println!(
                "[{}/{}] {shard_name}: {action} ({} tensors quantized, {:.2} MiB -> {:.2} MiB)",
                idx + 1,
                shard_names.len(),
                summary.quantized_dense_tensors,
                summary.src_data_bytes as f64 / (1024.0 * 1024.0),
                summary.dst_data_bytes as f64 / (1024.0 * 1024.0),
            );
        }
    }

    // Write updated model.safetensors.index.json if present.
    if let Some(ref mut idx_val) = index_json {
        if let Some(wm) = idx_val.get_mut("weight_map").and_then(Value::as_object_mut) {
            for old_name in removed_tensors {
                wm.remove(&old_name);
            }
            for (new_name, shard_name) in added_tensor_map {
                wm.insert(new_name, Value::String(shard_name));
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
        emitted_dst_canon.insert(
            fs::canonicalize(&dst_index)
                .map_err(|e| format!("canonicalize emitted '{}': {e}", dst_index.display()))?,
        );
    }

    // Update and write config.json.
    let src_config = args.src_dir.join("config.json");
    if src_config.is_file() {
        let raw =
            fs::read(&src_config).map_err(|e| format!("read '{}': {e}", src_config.display()))?;
        let mut cfg: Value = serde_json::from_slice(&raw)
            .map_err(|e| format!("parse '{}': {e}", src_config.display()))?;
        update_config_json(
            &mut cfg,
            args.quantize_experts_nvfp4,
            args.quantize_ple_fp8,
            &all_nvfp4_modules,
            &all_ple_fp8_modules,
        );
        let formatted = serde_json::to_string_pretty(&cfg)
            .map_err(|e| format!("serialize config.json: {e}"))?;
        let dst_config = args.dst_dir.join("config.json");
        ensure_safe_dst_file(&dst_config, &dst_canon)?;
        fs::write(&dst_config, formatted).map_err(|e| format!("write config.json: {e}"))?;
        emitted_dst_canon.insert(
            fs::canonicalize(&dst_config)
                .map_err(|e| format!("canonicalize emitted '{}': {e}", dst_config.display()))?,
        );
    }

    // Copy all non-shard sidecars (including joint_head.safetensors / clair_head.safetensors).
    copy_sidecars(
        &args.src_dir,
        &args.dst_dir,
        &dst_canon,
        &model_shards,
        &emitted_dst_canon,
    )?;

    let saved = total_src_bytes.saturating_sub(total_dst_bytes);
    if args.quantize_experts_nvfp4 || args.quantize_ple_fp8 {
        println!(
            "Done in {:.2}s: {total_dense} dense MXFP8, {total_nvfp4_experts} NVFP4 expert projections, {total_ple_fp8} FP8 PLE shards across {total_rewritten_shards}/{} shards; saved {:.2} MiB ({:.2} GiB -> {:.2} GiB).",
            t0.elapsed().as_secs_f64(),
            shard_names.len(),
            saved as f64 / (1024.0 * 1024.0),
            total_src_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            total_dst_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    } else {
        println!(
            "Done in {:.2}s: {total_dense} dense tensors quantized across {total_rewritten_shards}/{} shards; saved {:.2} MiB ({:.2} GiB -> {:.2} GiB).",
            t0.elapsed().as_secs_f64(),
            shard_names.len(),
            saved as f64 / (1024.0 * 1024.0),
            total_src_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            total_dst_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "mlx-quantize-qwen4-{label}-{}",
                uuid::Uuid::new_v4()
            ));
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn f32s_to_bf16_le(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = Map::new();
        let mut off = 0u64;
        for (name, dtype, shape, data) in tensors {
            let end = off + data.len() as u64;
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [off, end],
                }),
            );
            off = end;
        }
        let mut hdr_bytes = serde_json::to_vec(&header).expect("serialize test header");
        let pad = (8 - (hdr_bytes.len() % 8)) % 8;
        hdr_bytes.resize(hdr_bytes.len() + pad, b' ');
        let mut f = File::create(path).expect("create test safetensors");
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .expect("write hdr len");
        f.write_all(&hdr_bytes).expect("write hdr");
        for (_, _, _, data) in tensors {
            f.write_all(data).expect("write tensor payload");
        }
    }

    fn read_tensor_bytes(path: &Path, header: &ParsedHeader, name: &str) -> Vec<u8> {
        let (_, th) = header
            .tensors
            .iter()
            .find(|(k, _)| k == name)
            .unwrap_or_else(|| panic!("missing tensor '{name}'"));
        let len = (th.data_offsets[1] - th.data_offsets[0]) as usize;
        let mut f = File::open(path).expect("open shard");
        f.seek(SeekFrom::Start(header.data_base + th.data_offsets[0]))
            .expect("seek tensor");
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf).expect("read tensor");
        buf
    }

    fn dequantize_nvfp4(
        weight: &[u8],
        weight_scale: &[u8],
        weight_scale_2: f32,
        rows: usize,
        cols: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * cols];
        let blocks_per_row = cols / 16;
        for r in 0..rows {
            for b in 0..blocks_per_row {
                let s = fp8_e4m3fn_to_f32(weight_scale[r * blocks_per_row + b]) * weight_scale_2;
                for p in 0..8 {
                    let byte = weight[r * (cols / 2) + b * 8 + p];
                    out[r * cols + b * 16 + 2 * p] = e2m1_to_f32(byte & 0x0F) * s;
                    out[r * cols + b * 16 + 2 * p + 1] = e2m1_to_f32((byte >> 4) & 0x0F) * s;
                }
            }
        }
        out
    }

    #[test]
    fn e4m3fn_encode_decode_roundtrip() {
        // Exhaustive roundtrip across all 254 finite E4M3FN encodings.
        for b in 0u8..=255 {
            if b == 0x7F || b == 0xFF {
                assert_eq!(fp8_e4m3fn_to_f32(b), 0.0);
                continue;
            }
            let f = fp8_e4m3fn_to_f32(b);
            let re = f32_to_fp8_e4m3fn(f);
            assert_eq!(re, b, "roundtrip mismatch for byte 0x{b:02X} ({f})");
        }

        // Edge values, subnormals, ties-to-even, and clamping above 448.0.
        assert_eq!(f32_to_fp8_e4m3fn(0.0), 0x00);
        assert_eq!(f32_to_fp8_e4m3fn(-0.0), 0x80);
        assert_eq!(f32_to_ue4m3fn(0.0), 0x00);
        assert_eq!(f32_to_ue4m3fn(-0.0), 0x00);
        assert_eq!(f32_to_ue4m3fn(-10.0), 0x00);

        assert_eq!(f32_to_fp8_e4m3fn(1.0 / 512.0), 0x01);
        assert_eq!(fp8_e4m3fn_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(f32_to_fp8_e4m3fn(0.5 / 512.0), 0x00); // tie -> even (0x00)
        assert_eq!(f32_to_fp8_e4m3fn(1.5 / 512.0), 0x02); // tie -> even (0x02)
        assert_eq!(f32_to_fp8_e4m3fn(7.5 / 512.0), 0x08); // subnormal->normal carry (2^-6)
        assert_eq!(fp8_e4m3fn_to_f32(0x08), 1.0 / 64.0);

        assert_eq!(f32_to_fp8_e4m3fn(1.0), 0x38);
        assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0);
        assert_eq!(f32_to_fp8_e4m3fn(-1.0), 0xB8);
        assert_eq!(fp8_e4m3fn_to_f32(0xB8), -1.0);
        assert_eq!(f32_to_fp8_e4m3fn(448.0), 0x7E);
        assert_eq!(fp8_e4m3fn_to_f32(0x7E), 448.0);
        assert_eq!(f32_to_fp8_e4m3fn(-448.0), 0xFE);
        assert_eq!(fp8_e4m3fn_to_f32(0xFE), -448.0);

        // Clamp > 448 and special IEEE floats.
        assert_eq!(f32_to_fp8_e4m3fn(500.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3fn(-9999.0), 0xFE);
        assert_eq!(f32_to_fp8_e4m3fn(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_fp8_e4m3fn(f32::NEG_INFINITY), 0xFE);
        assert_eq!(f32_to_fp8_e4m3fn(f32::NAN), 0x00);
        assert_eq!(f32_to_ue4m3fn(500.0), 0x7E);
        assert_eq!(f32_to_ue4m3fn(f32::NAN), 0x00);
    }

    #[test]
    fn e2m1_encode_decode_roundtrip() {
        let expected_vals = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        for (nib, &val) in expected_vals.iter().enumerate() {
            let nib_u8 = nib as u8;
            let dec = e2m1_to_f32(nib_u8);
            assert_eq!(dec.to_bits(), val.to_bits(), "decode mismatch at {nib}");
            assert_eq!(f32_to_e2m1(dec), nib_u8, "roundtrip mismatch at {nib}");
        }

        // Ties-to-even at every positive and negative midpoint.
        assert_eq!(f32_to_e2m1(0.25), 0); // tie between 0 (even) & 0.5 (odd) -> 0
        assert_eq!(f32_to_e2m1(0.26), 1);
        assert_eq!(f32_to_e2m1(0.75), 2); // tie between 0.5 (odd) & 1.0 (even) -> 2
        assert_eq!(f32_to_e2m1(1.25), 2); // tie between 1.0 (even) & 1.5 (odd) -> 2
        assert_eq!(f32_to_e2m1(1.75), 4); // tie between 1.5 (odd) & 2.0 (even) -> 4
        assert_eq!(f32_to_e2m1(2.5), 4); // tie between 2.0 (even) & 3.0 (odd) -> 4
        assert_eq!(f32_to_e2m1(3.5), 6); // tie between 3.0 (odd) & 4.0 (even) -> 6
        assert_eq!(f32_to_e2m1(5.0), 6); // tie between 4.0 (even) & 6.0 (odd) -> 6
        assert_eq!(f32_to_e2m1(5.01), 7);
        assert_eq!(f32_to_e2m1(100.0), 7);

        assert_eq!(f32_to_e2m1(-0.25), 0x8);
        assert_eq!(f32_to_e2m1(-0.75), 0xA);
        assert_eq!(f32_to_e2m1(-3.5), 0xE);
        assert_eq!(f32_to_e2m1(-100.0), 0xF);
        assert_eq!(f32_to_e2m1(f32::NAN), 0x0);

        // Nibble packing: low nibble = even col, high nibble = odd col.
        let lo = f32_to_e2m1(-1.5); // 0xB
        let hi = f32_to_e2m1(4.0); // 0x6
        let packed = lo | (hi << 4);
        assert_eq!(e2m1_to_f32(packed & 0x0F), -1.5);
        assert_eq!(e2m1_to_f32((packed >> 4) & 0x0F), 4.0);
    }

    #[test]
    fn nvfp4_matrix_encode_dequantize_and_all_zero_safety() {
        let rows = 4;
        let cols = 32;
        let mut src = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                // Row 3, block 1 is intentionally all zeros.
                let v = if r == 3 && c >= 16 {
                    0.0
                } else {
                    let block_gain = if c < 16 { 0.25 } else { 3.0 };
                    let sign = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
                    let frac = ((c % 16) as f32 + 1.0) / 16.0;
                    sign * block_gain * frac * (1.0 + 0.2 * r as f32)
                };
                src.push(half::bf16::from_f32(v).to_f32());
            }
        }
        let bf16 = f32s_to_bf16_le(&src);
        let enc = encode_bf16_matrix_nvfp4(&bf16, rows, cols).expect("nvfp4 encode");
        assert_eq!(enc.weight.len(), rows * (cols / 2));
        assert_eq!(enc.weight_scale.len(), rows * (cols / 16));
        assert!(enc.weight_scale_2.is_finite() && enc.weight_scale_2 > 0.0);
        assert!(enc.weight_scale.iter().all(|&s| s <= 0x7E));

        let dec = dequantize_nvfp4(
            &enc.weight,
            &enc.weight_scale,
            enc.weight_scale_2,
            rows,
            cols,
        );
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (i, (&r, &d)) in src.iter().zip(dec.iter()).enumerate() {
            assert!(d.is_finite(), "non-finite dequantized value at {i}");
            let diff = (d - r) as f64;
            sq_err += diff * diff;
            sq_ref += (r as f64) * (r as f64);
        }
        let rel_rmse = (sq_err / sq_ref).sqrt();
        // Uniform ramps over [0, 6.0] have ~0.103 theoretical E2M1 FP4 relative RMSE
        // due to the [4.0, 6.0] quantization interval.
        assert!(
            rel_rmse < 0.12,
            "NVFP4 relative RMSE too high: {rel_rmse:.4}"
        );
        // All-zero block stays exact zero.
        for c in 16..32 {
            assert_eq!(dec[3 * cols + c], 0.0);
        }

        // All-zero matrix must never produce NaN/Inf or divide by zero.
        let zeros = vec![0u8; rows * cols * 2];
        let enc_zero = encode_bf16_matrix_nvfp4(&zeros, rows, cols).expect("nvfp4 zero encode");
        assert_eq!(enc_zero.weight_scale_2, NVFP4_SCALE2_FLOOR);
        assert!(enc_zero.weight_scale.iter().all(|&b| b == 0));
        assert!(enc_zero.weight.iter().all(|&b| b == 0));
        let dec_zero = dequantize_nvfp4(
            &enc_zero.weight,
            &enc_zero.weight_scale,
            enc_zero.weight_scale_2,
            rows,
            cols,
        );
        assert!(dec_zero.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn ple_fp8_shard_encode_dequantize() {
        let rows = 16;
        let cols = 32;
        let mut src = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
            let v = sign * (((i * 17) % 100) as f32 / 25.0);
            src.push(half::bf16::from_f32(v).to_f32());
        }
        let bf16 = f32s_to_bf16_le(&src);
        let (fp8, scale) = encode_bf16_ple_fp8(&bf16).expect("ple fp8 encode");
        assert_eq!(fp8.len(), rows * cols);
        assert!(scale.is_finite() && scale > 0.0);

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (&r, &q) in src.iter().zip(fp8.iter()) {
            let d = fp8_e4m3fn_to_f32(q) * scale;
            assert!(d.is_finite());
            let diff = (d - r) as f64;
            sq_err += diff * diff;
            sq_ref += (r as f64) * (r as f64);
        }
        let rel_rmse = (sq_err / sq_ref).sqrt();
        assert!(
            rel_rmse < 0.03,
            "FP8 PLE relative RMSE too high: {rel_rmse:.4}"
        );

        // All-zero PLE shard safety.
        let (fp8_z, scale_z) = encode_bf16_ple_fp8(&vec![0u8; 64]).expect("ple zero encode");
        assert_eq!(scale_z, 1.0);
        assert!(fp8_z.iter().all(|&b| b == 0));
    }

    #[test]
    fn gate_up_split_sidecars_and_modelopt_config() {
        let src_guard = TempDirGuard::new("src");
        let dst_mixed_guard = TempDirGuard::new("dst-mixed");
        let dst_nvfp4_only_guard = TempDirGuard::new("dst-nvfp4-only");

        let e_count = 2usize;
        let i_dim = 16usize;
        let h_dim = 32usize;

        // Distinct values per expert and per gate vs up half so split order is verified.
        let mut gate_up = Vec::with_capacity(e_count * 2 * i_dim * h_dim);
        for e in 0..e_count {
            // gate_proj rows [0..i_dim]: positive values scaled by (e + 1)
            for _ in 0..(i_dim * h_dim) {
                gate_up.push(1.0 * (e + 1) as f32);
            }
            // up_proj rows [i_dim..2*i_dim]: negative values scaled by (e + 1)
            for _ in 0..(i_dim * h_dim) {
                gate_up.push(-2.0 * (e + 1) as f32);
            }
        }
        let mut down = Vec::with_capacity(e_count * h_dim * i_dim);
        for e in 0..e_count {
            for idx in 0..(h_dim * i_dim) {
                down.push(if idx % 2 == 0 { 0.5 } else { -0.5 } * (e + 1) as f32);
            }
        }
        let q_proj = vec![0.25f32; 16 * 32];
        let ple_shard: Vec<f32> = (0..(8 * 16)).map(|i| (i as f32 - 64.0) * 0.05).collect();
        let mtp_gate_up = vec![0.75f32; e_count * 2 * i_dim * h_dim];
        // Layer 1 paired experts with E=1, I=16, H=16.
        let l1_gate_up = vec![1.5f32; 32 * 16];
        let l1_down = vec![-0.75f32; 16 * 16];

        let shard_name = "model-00001-of-00001.safetensors";
        write_test_safetensors(
            &src_guard.0.join(shard_name),
            &[
                (
                    "model.language_model.layers.0.mlp.experts.gate_up_proj",
                    "BF16",
                    vec![e_count, 2 * i_dim, h_dim],
                    f32s_to_bf16_le(&gate_up),
                ),
                (
                    "model.language_model.layers.0.mlp.experts.down_proj",
                    "BF16",
                    vec![e_count, h_dim, i_dim],
                    f32s_to_bf16_le(&down),
                ),
                (
                    "model.language_model.layers.1.mlp.experts.gate_up_proj",
                    "BF16",
                    vec![1, 32, 16],
                    f32s_to_bf16_le(&l1_gate_up),
                ),
                (
                    "model.language_model.layers.1.mlp.experts.down_proj",
                    "BF16",
                    vec![1, 16, 16],
                    f32s_to_bf16_le(&l1_down),
                ),
                (
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    "BF16",
                    vec![16, 32],
                    f32s_to_bf16_le(&q_proj),
                ),
                (
                    "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    "BF16",
                    vec![8, 16],
                    f32s_to_bf16_le(&ple_shard),
                ),
                (
                    "model.language_model.mtp.layers.0.mlp.experts.gate_up_proj",
                    "BF16",
                    vec![e_count, 2 * i_dim, h_dim],
                    f32s_to_bf16_le(&mtp_gate_up),
                ),
            ],
        );

        let index_json = json!({
            "metadata": { "total_size": 0 },
            "weight_map": {
                "model.language_model.layers.0.mlp.experts.gate_up_proj": shard_name,
                "model.language_model.layers.0.mlp.experts.down_proj": shard_name,
                "model.language_model.layers.1.mlp.experts.gate_up_proj": shard_name,
                "model.language_model.layers.1.mlp.experts.down_proj": shard_name,
                "model.language_model.layers.0.self_attn.q_proj.weight": shard_name,
                "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": shard_name,
                "model.language_model.mtp.layers.0.mlp.experts.gate_up_proj": shard_name,
            }
        });
        fs::write(
            src_guard.0.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json).unwrap(),
        )
        .unwrap();
        fs::write(
            src_guard.0.join("config.json"),
            serde_json::to_string_pretty(&json!({
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"]
            }))
            .unwrap(),
        )
        .unwrap();
        // Clef-2 sidecars, including non-shard safetensors files!
        fs::write(
            src_guard.0.join("joint_head.safetensors"),
            b"JOINT_HEAD_RAW",
        )
        .unwrap();
        fs::write(
            src_guard.0.join("clair_head.safetensors"),
            b"CLAIR_HEAD_RAW",
        )
        .unwrap();
        fs::write(src_guard.0.join("joint_head_config.json"), b"{}").unwrap();
        fs::write(src_guard.0.join("tiktoken.model"), b"TIKTOKEN").unwrap();
        fs::write(src_guard.0.join("tokenizer_config.json"), b"{}").unwrap();

        // 1. Mixed precision: --quantize-experts-nvfp4 + --quantize-ple-fp8
        run(CliArgs {
            src_dir: src_guard.0.clone(),
            dst_dir: dst_mixed_guard.0.clone(),
            copy_untouched: false,
            quantize_hc: false,
            quantize_ple: false,
            quantize_experts_nvfp4: true,
            quantize_ple_fp8: true,
        })
        .expect("mixed conversion");

        let dst_shard = dst_mixed_guard.0.join(shard_name);
        let hdr = read_header(&dst_shard).expect("read converted header");
        let hdr_map: HashMap<&str, &TensorHeader> =
            hdr.tensors.iter().map(|(k, h)| (k.as_str(), h)).collect();

        // Fused trunk expert tensors removed; MTP fused expert tensor kept verbatim BF16.
        assert!(!hdr_map.contains_key("model.language_model.layers.0.mlp.experts.gate_up_proj"));
        assert!(!hdr_map.contains_key("model.language_model.layers.0.mlp.experts.down_proj"));
        assert_eq!(
            hdr_map["model.language_model.mtp.layers.0.mlp.experts.gate_up_proj"].dtype,
            "BF16"
        );

        // Verify per-expert gate_proj / up_proj split values and down_proj shapes/dtypes.
        for e in 0..e_count {
            for (proj, expected_val) in [
                ("gate_proj", 1.0 * (e + 1) as f32),
                ("up_proj", -2.0 * (e + 1) as f32),
            ] {
                let w_key = format!("model.language_model.layers.0.mlp.experts.{e}.{proj}.weight");
                let s_key =
                    format!("model.language_model.layers.0.mlp.experts.{e}.{proj}.weight_scale");
                let s2_key =
                    format!("model.language_model.layers.0.mlp.experts.{e}.{proj}.weight_scale_2");
                assert_eq!(hdr_map[w_key.as_str()].dtype, "U8");
                assert_eq!(hdr_map[w_key.as_str()].shape, vec![i_dim, h_dim / 2]);
                assert_eq!(hdr_map[s_key.as_str()].dtype, "F8_E4M3");
                assert_eq!(hdr_map[s_key.as_str()].shape, vec![i_dim, h_dim / 16]);
                assert_eq!(hdr_map[s2_key.as_str()].dtype, "F32");
                assert!(hdr_map[s2_key.as_str()].shape.is_empty());

                let w = read_tensor_bytes(&dst_shard, &hdr, &w_key);
                let s = read_tensor_bytes(&dst_shard, &hdr, &s_key);
                let s2_bytes = read_tensor_bytes(&dst_shard, &hdr, &s2_key);
                let s2 = f32::from_le_bytes(s2_bytes.try_into().unwrap());
                let dec = dequantize_nvfp4(&w, &s, s2, i_dim, h_dim);
                for &v in &dec {
                    assert!(
                        (v - expected_val).abs() < 1e-3,
                        "expert {e} {proj}: got {v}, expected {expected_val}"
                    );
                }
            }
            let dw_key = format!("model.language_model.layers.0.mlp.experts.{e}.down_proj.weight");
            let ds_key =
                format!("model.language_model.layers.0.mlp.experts.{e}.down_proj.weight_scale");
            let ds2_key =
                format!("model.language_model.layers.0.mlp.experts.{e}.down_proj.weight_scale_2");
            assert_eq!(hdr_map[dw_key.as_str()].dtype, "U8");
            assert_eq!(hdr_map[dw_key.as_str()].shape, vec![h_dim, i_dim / 2]);
            assert_eq!(hdr_map[ds_key.as_str()].dtype, "F8_E4M3");
            assert_eq!(hdr_map[ds_key.as_str()].shape, vec![h_dim, i_dim / 16]);
            assert_eq!(hdr_map[ds2_key.as_str()].dtype, "F32");
            assert!(hdr_map[ds2_key.as_str()].shape.is_empty());
        }

        // Verify layer 1 paired expert scales & weights.
        assert_eq!(
            hdr_map["model.language_model.layers.1.mlp.experts.0.gate_proj.weight_scale"].shape,
            vec![16, 1]
        );
        assert_eq!(
            hdr_map["model.language_model.layers.1.mlp.experts.0.up_proj.weight_scale"].shape,
            vec![16, 1]
        );
        assert_eq!(
            hdr_map["model.language_model.layers.1.mlp.experts.0.down_proj.weight_scale"].shape,
            vec![16, 1]
        );

        // Verify MXFP8 dense and FP8 PLE shard outputs.
        assert_eq!(
            hdr_map["model.language_model.layers.0.self_attn.q_proj.weight"].dtype,
            "U32"
        );
        assert_eq!(
            hdr_map["model.language_model.layers.0.self_attn.q_proj.scales"].dtype,
            "U8"
        );
        assert_eq!(
            hdr_map["model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"].dtype,
            "F8_E4M3"
        );
        assert_eq!(
            hdr_map["model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight_scale"].dtype,
            "F32"
        );
        assert!(
            hdr_map["model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight_scale"]
                .shape
                .is_empty()
        );

        // Verify index.json removed fused keys and added split keys.
        let out_index: Value = serde_json::from_slice(
            &fs::read(dst_mixed_guard.0.join("model.safetensors.index.json")).unwrap(),
        )
        .unwrap();
        let wm = out_index["weight_map"].as_object().unwrap();
        assert!(!wm.contains_key("model.language_model.layers.0.mlp.experts.gate_up_proj"));
        assert!(!wm.contains_key("model.language_model.layers.0.mlp.experts.down_proj"));
        assert!(wm.contains_key("model.language_model.layers.0.mlp.experts.0.gate_proj.weight"));
        assert!(
            wm.contains_key("model.language_model.layers.0.mlp.experts.1.up_proj.weight_scale_2")
        );
        assert!(wm.contains_key(
            "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight_scale"
        ));
        assert!(wm.contains_key("model.language_model.layers.0.self_attn.q_proj.scales"));

        // Verify sidecar safetensors and configs were copied verbatim.
        assert_eq!(
            fs::read(dst_mixed_guard.0.join("joint_head.safetensors")).unwrap(),
            b"JOINT_HEAD_RAW"
        );
        assert_eq!(
            fs::read(dst_mixed_guard.0.join("clair_head.safetensors")).unwrap(),
            b"CLAIR_HEAD_RAW"
        );
        assert!(dst_mixed_guard.0.join("joint_head_config.json").is_file());
        assert!(dst_mixed_guard.0.join("tiktoken.model").is_file());
        assert!(dst_mixed_guard.0.join("tokenizer_config.json").is_file());

        // Verify config.json for MIXED_PRECISION.
        let cfg: Value =
            serde_json::from_slice(&fs::read(dst_mixed_guard.0.join("config.json")).unwrap())
                .unwrap();
        assert!(cfg.get("quantization").is_none());
        assert_eq!(cfg["mxfp8_dense"], json!({ "bits": 8, "group_size": 32 }));
        assert_eq!(cfg["quantization_config"]["quant_method"], "modelopt");
        assert_eq!(cfg["quantization_config"]["quant_algo"], "MIXED_PRECISION");
        assert_eq!(
            cfg["quantization_config"]["quantized_layers"]["model.language_model.layers.0.mlp.experts"],
            json!({ "quant_algo": "NVFP4", "group_size": 16 })
        );
        assert_eq!(
            cfg["quantization_config"]["quantized_layers"]["model.language_model.layers.0.ple.ple_embedding.ngram_embedding"],
            json!({ "quant_algo": "FP8" })
        );

        // 2. NVFP4-only (without --quantize-ple-fp8): quant_algo must be "NVFP4".
        run(CliArgs {
            src_dir: src_guard.0.clone(),
            dst_dir: dst_nvfp4_only_guard.0.clone(),
            copy_untouched: false,
            quantize_hc: false,
            quantize_ple: false,
            quantize_experts_nvfp4: true,
            quantize_ple_fp8: false,
        })
        .expect("nvfp4-only conversion");
        let cfg_only: Value =
            serde_json::from_slice(&fs::read(dst_nvfp4_only_guard.0.join("config.json")).unwrap())
                .unwrap();
        assert!(cfg_only.get("quantization").is_none());
        assert_eq!(cfg_only["quantization_config"]["quant_method"], "modelopt");
        assert_eq!(cfg_only["quantization_config"]["quant_algo"], "NVFP4");
        assert!(
            cfg_only["quantization_config"]["quantized_layers"]
                .get("model.language_model.layers.0.ple.ple_embedding.ngram_embedding")
                .is_none()
        );
    }

    #[test]
    fn nvfp4_preflight_rejects_incomplete_or_incompatible_expert_pairs_without_writing_output() {
        let root = TempDirGuard::new("preflight");

        // Case 1: cross-shard pair where gate_up_proj has H=32 (% 16 == 0) in shard 1,
        // but down_proj has I=12 (not divisible by 16) in shard 2.
        let src_bad_i = root.0.join("src-bad-i");
        fs::create_dir_all(&src_bad_i).unwrap();
        let s1 = "model-00001-of-00002.safetensors";
        let s2 = "model-00002-of-00002.safetensors";
        write_test_safetensors(
            &src_bad_i.join(s1),
            &[(
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                "BF16",
                vec![2, 24, 32],
                f32s_to_bf16_le(&vec![0.5f32; 2 * 24 * 32]),
            )],
        );
        write_test_safetensors(
            &src_bad_i.join(s2),
            &[(
                "model.language_model.layers.0.mlp.experts.down_proj",
                "BF16",
                vec![2, 32, 12],
                f32s_to_bf16_le(&vec![0.5f32; 2 * 32 * 12]),
            )],
        );
        fs::write(
            src_bad_i.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({
                "metadata": { "total_size": 0 },
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": s1,
                    "model.language_model.layers.0.mlp.experts.down_proj": s2,
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let dst_bad_i = root.0.join("dst-bad-i");
        let err = run(CliArgs {
            src_dir: src_bad_i,
            dst_dir: dst_bad_i.clone(),
            copy_untouched: false,
            quantize_hc: false,
            quantize_ple: false,
            quantize_experts_nvfp4: true,
            quantize_ple_fp8: false,
        })
        .expect_err("expected preflight error when I % 16 != 0");
        assert!(
            err.contains("not divisible by 16"),
            "unexpected preflight error: {err}"
        );
        assert!(
            !dst_bad_i.exists(),
            "failed preflight must not create destination checkpoint"
        );

        // Case 2: cross-shard checkpoint missing down_proj for layer 0.
        let src_missing = root.0.join("src-missing-down");
        fs::create_dir_all(&src_missing).unwrap();
        write_test_safetensors(
            &src_missing.join(s1),
            &[(
                "model.language_model.layers.0.mlp.experts.gate_up_proj",
                "BF16",
                vec![2, 32, 32],
                f32s_to_bf16_le(&vec![0.5f32; 2 * 32 * 32]),
            )],
        );
        write_test_safetensors(
            &src_missing.join(s2),
            &[(
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![16, 32],
                f32s_to_bf16_le(&vec![0.25f32; 16 * 32]),
            )],
        );
        fs::write(
            src_missing.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({
                "metadata": { "total_size": 0 },
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": s1,
                    "model.language_model.layers.0.self_attn.q_proj.weight": s2,
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let dst_missing = root.0.join("dst-missing-down");
        let err = run(CliArgs {
            src_dir: src_missing,
            dst_dir: dst_missing.clone(),
            copy_untouched: false,
            quantize_hc: false,
            quantize_ple: false,
            quantize_experts_nvfp4: true,
            quantize_ple_fp8: false,
        })
        .expect_err("expected preflight error when down_proj is missing");
        assert!(
            err.contains("without matching down_proj"),
            "unexpected preflight error: {err}"
        );
        assert!(
            !dst_missing.exists(),
            "failed preflight must not create destination checkpoint"
        );
    }

    #[test]
    fn copy_sidecars_skips_case_mismatched_shard_and_rejects_dst_alias() {
        // 1. Direct case-insensitive skip predicate check (platform-independent).
        let skip_lower: BTreeSet<String> = [
            "model.safetensors.index.json",
            "config.json",
            "model-00001-of-00001.safetensors",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        assert!(should_skip_sidecar_name(
            "Model-00001-of-00001.safetensors",
            &skip_lower
        ));
        assert!(should_skip_sidecar_name(
            "model-00001-of-00001.safetensors",
            &skip_lower
        ));
        assert!(should_skip_sidecar_name("CONFIG.JSON", &skip_lower));
        assert!(should_skip_sidecar_name(
            "Model.SafeTensors.Index.JSON",
            &skip_lower
        ));
        assert!(!should_skip_sidecar_name(
            "joint_head.safetensors",
            &skip_lower
        ));

        // 2. End-to-end case-mismatched shard name in model.safetensors.index.json
        //    on case-insensitive filesystems (Windows/macOS): original shard must
        //    NOT overwrite the converted shard.
        let root = TempDirGuard::new("case-sidecar");
        let src_dir = root.0.join("src");
        let dst_dir = root.0.join("dst");
        fs::create_dir_all(&src_dir).unwrap();

        let disk_shard_name = "model-00001-of-00001.safetensors";
        let index_shard_name = "Model-00001-of-00001.safetensors";
        write_test_safetensors(
            &src_dir.join(disk_shard_name),
            &[(
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "BF16",
                vec![16, 32],
                f32s_to_bf16_le(&vec![0.5f32; 16 * 32]),
            )],
        );
        fs::write(
            src_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({
                "metadata": { "total_size": 0 },
                "weight_map": {
                    "model.language_model.layers.0.self_attn.q_proj.weight": index_shard_name,
                }
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            src_dir.join("config.json"),
            serde_json::to_string_pretty(&json!({ "model_type": "qwen4_moe" })).unwrap(),
        )
        .unwrap();
        fs::write(src_dir.join("joint_head.safetensors"), b"JOINT_KEEP").unwrap();

        if src_dir.join(index_shard_name).is_file() {
            run(CliArgs {
                src_dir: src_dir.clone(),
                dst_dir: dst_dir.clone(),
                copy_untouched: false,
                quantize_hc: false,
                quantize_ple: false,
                quantize_experts_nvfp4: false,
                quantize_ple_fp8: false,
            })
            .expect("conversion with case-mismatched index shard name");

            let hdr = read_header(&dst_dir.join(index_shard_name)).expect("read dst shard header");
            let hdr_map: HashMap<&str, &TensorHeader> =
                hdr.tensors.iter().map(|(k, h)| (k.as_str(), h)).collect();
            assert_eq!(
                hdr_map["model.language_model.layers.0.self_attn.q_proj.weight"].dtype, "U32",
                "converted shard was overwritten by original BF16 source shard"
            );
            assert_eq!(
                hdr_map["model.language_model.layers.0.self_attn.q_proj.scales"].dtype,
                "U8"
            );
            assert_eq!(
                fs::read(dst_dir.join("joint_head.safetensors")).unwrap(),
                b"JOINT_KEEP"
            );
        }

        // 3. Direct destination-alias guard: refusing to copy a non-shard sidecar
        //    whose destination path aliases an emitted output file.
        let alias_src = root.0.join("alias-src");
        let alias_dst = root.0.join("alias-dst");
        fs::create_dir_all(&alias_src).unwrap();
        fs::create_dir_all(&alias_dst).unwrap();
        fs::write(alias_src.join("extra.safetensors"), b"RAW_SRC").unwrap();
        let emitted_path = alias_dst.join("extra.safetensors");
        fs::write(&emitted_path, b"CONVERTED_DST").unwrap();

        let alias_dst_canon = fs::canonicalize(&alias_dst).unwrap();
        let mut emitted = BTreeSet::new();
        emitted.insert(fs::canonicalize(&emitted_path).unwrap());
        let err = copy_sidecars(
            &alias_src,
            &alias_dst,
            &alias_dst_canon,
            &BTreeSet::new(),
            &emitted,
        )
        .expect_err("expected copy_sidecars to refuse overwriting emitted file");
        assert!(
            err.contains("aliases an emitted checkpoint file"),
            "unexpected alias error: {err}"
        );
        assert_eq!(fs::read(&emitted_path).unwrap(), b"CONVERTED_DST");
    }

    #[test]
    fn copy_sidecars_atomic_preserves_hard_link_target() {
        let root = TempDirGuard::new("hardlink-sidecar");
        let src_dir = root.0.join("src");
        let dst_dir = root.0.join("dst");
        let keep_dir = root.0.join("keep");
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&dst_dir).unwrap();
        fs::create_dir_all(&keep_dir).unwrap();

        fs::write(src_dir.join("joint_head.safetensors"), b"NEW_SIDECAR_DATA").unwrap();
        let twin = keep_dir.join("original_twin.safetensors");
        fs::write(&twin, b"ORIGINAL_TWIN_DATA").unwrap();
        let existing_dst = dst_dir.join("joint_head.safetensors");
        fs::hard_link(&twin, &existing_dst).unwrap();

        let dst_canon = fs::canonicalize(&dst_dir).unwrap();
        copy_sidecars(
            &src_dir,
            &dst_dir,
            &dst_canon,
            &BTreeSet::new(),
            &BTreeSet::new(),
        )
        .expect("atomic sidecar copy");

        assert_eq!(fs::read(&existing_dst).unwrap(), b"NEW_SIDECAR_DATA");
        assert_eq!(
            fs::read(&twin).unwrap(),
            b"ORIGINAL_TWIN_DATA",
            "copy_sidecars must not overwrite existing hard-link targets in place"
        );
    }

    #[test]
    fn preflight_rejects_generated_key_collisions_same_and_cross_shard() {
        let root = TempDirGuard::new("key-collision");
        let ple_w =
            "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight";
        let ple_s =
            "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight_scale";

        // Case 1: same-shard collision with existing `<stem>.weight_scale`.
        let src_same = root.0.join("src-same");
        fs::create_dir_all(&src_same).unwrap();
        let s1 = "model-00001-of-00001.safetensors";
        write_test_safetensors(
            &src_same.join(s1),
            &[
                (
                    ple_w,
                    "BF16",
                    vec![8, 16],
                    f32s_to_bf16_le(&vec![0.5f32; 8 * 16]),
                ),
                (ple_s, "F32", vec![], 1.0f32.to_le_bytes().to_vec()),
            ],
        );
        fs::write(
            src_same.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({
                "metadata": { "total_size": 0 },
                "weight_map": { ple_w: s1, ple_s: s1 }
            }))
            .unwrap(),
        )
        .unwrap();

        let dst_same = root.0.join("dst-same");
        let err = run(CliArgs {
            src_dir: src_same,
            dst_dir: dst_same.clone(),
            copy_untouched: false,
            quantize_hc: false,
            quantize_ple: false,
            quantize_experts_nvfp4: false,
            quantize_ple_fp8: true,
        })
        .expect_err("expected same-shard weight_scale collision error");
        assert!(
            err.contains(ple_s) && err.contains("collides"),
            "unexpected err: {err}"
        );
        assert!(!dst_same.exists());

        // Case 2: cross-shard collision with existing `<stem>.weight_scale`.
        let src_cross = root.0.join("src-cross");
        fs::create_dir_all(&src_cross).unwrap();
        let sh1 = "model-00001-of-00002.safetensors";
        let sh2 = "model-00002-of-00002.safetensors";
        write_test_safetensors(
            &src_cross.join(sh1),
            &[(
                ple_w,
                "BF16",
                vec![8, 16],
                f32s_to_bf16_le(&vec![0.5f32; 8 * 16]),
            )],
        );
        write_test_safetensors(
            &src_cross.join(sh2),
            &[(ple_s, "F32", vec![], 1.0f32.to_le_bytes().to_vec())],
        );
        fs::write(
            src_cross.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({
                "metadata": { "total_size": 0 },
                "weight_map": { ple_w: sh1, ple_s: sh2 }
            }))
            .unwrap(),
        )
        .unwrap();

        let dst_cross = root.0.join("dst-cross");
        let err = run(CliArgs {
            src_dir: src_cross,
            dst_dir: dst_cross.clone(),
            copy_untouched: false,
            quantize_hc: false,
            quantize_ple: false,
            quantize_experts_nvfp4: false,
            quantize_ple_fp8: true,
        })
        .expect_err("expected cross-shard weight_scale collision error");
        assert!(
            err.contains(ple_s) && err.contains(sh1) && err.contains(sh2),
            "unexpected err: {err}"
        );
        assert!(!dst_cross.exists());
    }

    #[test]
    fn update_config_json_merges_existing_modelopt_fp8_ple_with_nvfp4_experts() {
        let root = TempDirGuard::new("merge-modelopt");
        let src_dir = root.0.join("src");
        let dst_dir = root.0.join("dst");
        fs::create_dir_all(&src_dir).unwrap();

        let shard = "model-00001-of-00001.safetensors";
        write_test_safetensors(
            &src_dir.join(shard),
            &[
                (
                    "model.language_model.layers.0.mlp.experts.gate_up_proj",
                    "BF16",
                    vec![1, 32, 16],
                    f32s_to_bf16_le(&vec![0.5f32; 32 * 16]),
                ),
                (
                    "model.language_model.layers.0.mlp.experts.down_proj",
                    "BF16",
                    vec![1, 16, 16],
                    f32s_to_bf16_le(&vec![0.5f32; 16 * 16]),
                ),
            ],
        );
        fs::write(
            src_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&json!({
                "metadata": { "total_size": 0 },
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": shard,
                    "model.language_model.layers.0.mlp.experts.down_proj": shard,
                }
            }))
            .unwrap(),
        )
        .unwrap();
        // Existing checkpoint already has ModelOpt FP8 PLE in quantization_config.
        fs::write(
            src_dir.join("config.json"),
            serde_json::to_string_pretty(&json!({
                "model_type": "qwen4_moe",
                "quantization_config": {
                    "quant_method": "modelopt",
                    "quant_algo": "FP8",
                    "quantized_layers": {
                        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding": {
                            "quant_algo": "FP8"
                        }
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();

        run(CliArgs {
            src_dir,
            dst_dir: dst_dir.clone(),
            copy_untouched: false,
            quantize_hc: false,
            quantize_ple: false,
            quantize_experts_nvfp4: true,
            quantize_ple_fp8: false,
        })
        .expect("nvfp4 conversion preserving existing modelopt FP8 PLE");

        let cfg: Value =
            serde_json::from_slice(&fs::read(dst_dir.join("config.json")).unwrap()).unwrap();
        assert!(cfg.get("quantization").is_none());
        assert_eq!(cfg["mxfp8_dense"], json!({ "bits": 8, "group_size": 32 }));
        assert_eq!(cfg["quantization_config"]["quant_method"], "modelopt");
        assert_eq!(cfg["quantization_config"]["quant_algo"], "MIXED_PRECISION");
        assert_eq!(
            cfg["quantization_config"]["quantized_layers"]["model.language_model.layers.0.ple.ple_embedding.ngram_embedding"],
            json!({ "quant_algo": "FP8" })
        );
        assert_eq!(
            cfg["quantization_config"]["quantized_layers"]["model.language_model.layers.0.mlp.experts"],
            json!({ "quant_algo": "NVFP4", "group_size": 16 })
        );
    }
}
