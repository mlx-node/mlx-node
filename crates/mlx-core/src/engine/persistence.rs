//! Shared persistence utilities for Qwen3.5 Dense and MoE models.
//!
//! Contains functions that are identical between the two model variants:
//! safetensors loading, FP8 dequantization, and config parsing helpers.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use napi::bindgen_prelude::*;
use serde_json::Value;
use tracing::{info, warn};

use crate::array::{DType, MxArray};
use crate::engine::params::ModelGenerationDefaults;
use crate::models::quant_dispatch::{
    SYMMETRIC_ZERO_POINT_KEY, normalize_per_layer_key, parse_symmetric_zero_points,
    select_quantization_block,
};
use crate::utils::safetensors::{checkpoint_safetensors_files, load_safetensors_lazy};

/// Whether the Metal-only native paths can run on this host.
///
/// Delegates to [`crate::accelerator::host_has_metal`] (single process-wide
/// capability source of truth).
#[inline]
pub fn compiled_forward_backend_available() -> bool {
    crate::accelerator::host_has_metal()
}

/// Whether the GPU block-paged KV backend can run on this host (Metal or CUDA).
///
/// Used by generic paged KV pools, schedulers, and cold-tier caches that run on
/// both Metal and CUDA, while [`compiled_forward_backend_available`] remains
/// Metal-only for genuinely Metal-specific kernels and async-overlap paths.
#[inline]
pub(crate) fn paged_kv_backend_available() -> bool {
    crate::accelerator::host_has_metal() || crate::accelerator::cuda_ops_available()
}

/// Strip the known Qwen3.5 vision-tower wrappers from a checkpoint key.
///
/// Converted mlx-vlm artifacts commonly use `visual.*` or
/// `vision_tower.*`, while official Hugging Face Qwen3.5/3.6 checkpoints use
/// `model.visual.*`. Vision detection and splitting happen before the text
/// sanitizer removes `model.` wrappers, so all layouts must be recognized at
/// this boundary or an official multimodal checkpoint is silently loaded as
/// text-only.
pub(crate) fn strip_qwen35_vision_weight_prefix(name: &str) -> Option<&str> {
    name.strip_prefix("model.vision_tower.")
        .or_else(|| name.strip_prefix("model.visual."))
        .or_else(|| name.strip_prefix("vision_tower."))
        .or_else(|| name.strip_prefix("visual."))
}

#[cfg(test)]
mod qwen35_vision_weight_prefix_tests {
    use super::strip_qwen35_vision_weight_prefix;

    #[test]
    fn recognizes_official_and_converted_vision_layouts() {
        for (key, expected) in [
            (
                "model.visual.blocks.0.attn.qkv.weight",
                "blocks.0.attn.qkv.weight",
            ),
            (
                "model.vision_tower.blocks.0.attn.qkv.weight",
                "blocks.0.attn.qkv.weight",
            ),
            ("visual.patch_embed.proj.weight", "patch_embed.proj.weight"),
            ("vision_tower.pos_embed.weight", "pos_embed.weight"),
        ] {
            assert_eq!(strip_qwen35_vision_weight_prefix(key), Some(expected));
        }
    }

    #[test]
    fn rejects_language_model_and_substring_false_positives() {
        for key in [
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "some.model.visual.blocks.0.attn.qkv.weight",
            "visual_encoder.blocks.0.attn.qkv.weight",
        ] {
            assert_eq!(strip_qwen35_vision_weight_prefix(key), None);
        }
    }
}

/// Load all safetensors files from a directory (supports sharded checkpoints).
/// Uses MLX's native mmap-backed lazy loader — arrays are backed by deferred disk
/// reads and data is only materialized on eval. This makes loading near-instant
/// and memory is only allocated when weights are actually used.
///
/// When `load_vision` is true, also loads `vision.safetensors` if present (for VLM models),
/// regardless of whether the main checkpoint is a single file or sharded.
pub(crate) fn load_all_safetensors(
    dir: &Path,
    load_vision: bool,
) -> Result<HashMap<String, MxArray>> {
    let files = checkpoint_safetensors_files(dir)?;
    if files.is_empty() {
        return Err(Error::from_reason(format!(
            "No safetensors files found in {}",
            dir.display()
        )));
    }

    let mut all_params: HashMap<String, MxArray> = if files.len() == 1
        && matches!(
            files[0].file_name().and_then(|n| n.to_str()),
            Some("weights.safetensors" | "model.safetensors")
        ) {
        info!("Loading weights from: {} (mmap)", files[0].display());
        load_safetensors_lazy(&files[0])?
    } else {
        info!("Loading {} sharded safetensors files (mmap)", files.len());
        let mut params: HashMap<String, MxArray> = HashMap::new();
        for shard_path in &files {
            info!("  Loading shard: {} (mmap)", shard_path.display());
            let shard_params = load_safetensors_lazy(shard_path)?;
            params.extend(shard_params);
        }
        params
    };

    // Rebuild the derived biases BEFORE the media sidecar joins the map, and
    // keep it that way. `SymmetricZeroPoints::for_key` falls back to the
    // top-level default for any key it has no entry for, so a main model
    // imported from Q4_0 (zero point 8) paired with an mmproj imported from
    // Q8_0 (128) would derive every vision bias at the main model's offset.
    // Running afterwards turns a loud missing-`.biases` failure into silent
    // corruption; running first leaves the sidecar to its own guards.
    expand_symmetric_affine_biases(dir, &mut all_params)?;
    append_vision_safetensors(dir, load_vision, &mut all_params)?;

    Ok(all_params)
}

/// The weight map a family build starts from. `Some(preload)`: the GGUF main
/// map, then the derived symmetric biases (from `dir/config.json`), then the
/// companion when `load_vision` — the order `load_all_safetensors` keeps. With
/// `load_vision` false the companion stays in `preload` (Muse takes its draft
/// from there).
pub(crate) fn load_checkpoint(
    dir: &Path,
    load_vision: bool,
    preload: Option<&mut crate::utils::gguf_import::GgufPreload>,
) -> Result<HashMap<String, MxArray>> {
    let Some(preload) = preload else {
        return load_all_safetensors(dir, load_vision);
    };
    let mut params = std::mem::take(&mut preload.main);
    let preserve_host_backed = crate::accelerator::cuda_ops_available()
        && preload
            .cuda_budget
            .as_ref()
            .is_some_and(|b| !b.is_unlimited());
    expand_symmetric_affine_biases_with_host_policy(dir, &mut params, preserve_host_backed)?;
    if load_vision {
        let companion = std::mem::take(&mut preload.companion);
        info!("Appending {} GGUF companion tensors", companion.len());
        params.extend(companion);
    }
    Ok(params)
}

/// Append the optional media sidecar emitted by converted VLM checkpoints.
///
/// Keep this outside the single-vs-sharded branch so `load_vision=true` has
/// identical semantics for both checkpoint layouts. The sidecar is appended
/// after the language-model weights, matching the historical single-file
/// behavior when a key is present in both files.
fn append_vision_safetensors(
    dir: &Path,
    load_vision: bool,
    params: &mut HashMap<String, MxArray>,
) -> Result<()> {
    if !load_vision {
        return Ok(());
    }

    let vision_path = dir.join("vision.safetensors");
    if !vision_path.exists() {
        return Ok(());
    }

    info!(
        "Loading vision weights from: {} (mmap)",
        vision_path.display()
    );
    let vision_params = load_safetensors_lazy(&vision_path)?;
    info!("Loaded {} vision tensors", vision_params.len());
    params.extend(vision_params);
    Ok(())
}

/// Rebuild the `.biases` companions a symmetric affine checkpoint leaves off
/// disk, so everything downstream sees the historical
/// `(weight, scales, biases)` shape.
///
/// A ggml Q4_0 block is `w = d * (q - 8)` and a Q8_0 block is `w = d * (q - 128)`.
/// MLX affine is `w = scale * q + bias`, so the GGUF import used to write out an
/// array whose every entry was `-Z * scale` — 0.5 bpw of pure redundancy, 681 MB
/// on Gemma-4-12B-QAT, enough to push the import above the GGUF it came from.
/// The converter now records `Z` in `config.json` (see
/// [`SYMMETRIC_ZERO_POINT_KEY`](crate::models::quant_dispatch::SYMMETRIC_ZERO_POINT_KEY))
/// and this rebuilds the array here.
///
/// `scales * -Z` is a `mul_scalar`, which builds the scalar in the array's own
/// dtype and returns an unevaluated node, so a float16 scales array yields a
/// float16 bias array and nothing is materialized until the weight is first
/// used. The reconstruction is bitwise equal to what the converter used to
/// write: `Z` is a power of two, so the product is exact in float16 for every
/// scale short of overflow, and an overflowing scale reaches infinity on both
/// sides alike.
///
/// A checkpoint whose config declares no zero point is untouched — the map comes
/// back with zero insertions and behaves exactly as it did before the field
/// existed. Returns how many companions were rebuilt.
pub(crate) fn expand_symmetric_affine_biases(
    dir: &Path,
    params: &mut HashMap<String, MxArray>,
) -> Result<usize> {
    expand_symmetric_affine_biases_with_host_policy(dir, params, false)
}

/// Like [`expand_symmetric_affine_biases`], but when `preserve_host_backed` is
/// `true` and a tensor's `.scales` is already settled in CUDA host-backed
/// memory (`device < 0`), derives `.biases` on the CPU stream so discrete-GPU
/// overflow tensors are never silently re-promoted into VRAM.
pub(crate) fn expand_symmetric_affine_biases_with_host_policy(
    dir: &Path,
    params: &mut HashMap<String, MxArray>,
    preserve_host_backed: bool,
) -> Result<usize> {
    let Ok(raw_str) = fs::read_to_string(dir.join("config.json")) else {
        return Ok(0);
    };
    // Every checkpoint written before the field existed must take exactly the
    // path it always took, so the strict block parse below — which can reject a
    // malformed `quantization` block that a given family never read — only runs
    // for a file that literally spells the field out.
    if !raw_str.contains(SYMMETRIC_ZERO_POINT_KEY) {
        return Ok(0);
    }
    let Ok(raw) = serde_json::from_str::<Value>(&raw_str) else {
        return Ok(0);
    };
    let quant_cfg = select_quantization_block(&raw)?;
    // The fallback group size only matters for overrides that omit their own,
    // and an affine override that omits it inherits a value this function never
    // reads; 32 is the group every symmetric ggml block format uses.
    let zero_points = parse_symmetric_zero_points(quant_cfg, 32)?;
    if zero_points.is_empty() {
        return Ok(0);
    }

    let mut pending: Vec<(String, i32)> = Vec::new();
    for key in params.keys() {
        let Some(base) = key.strip_suffix(".scales") else {
            continue;
        };
        let Some(zero_point) = zero_points.for_key(&normalize_per_layer_key(base)) else {
            continue;
        };
        if params.contains_key(&format!("{base}.biases")) {
            return Err(Error::from_reason(format!(
                "'{base}' declares a symmetric zero point but the checkpoint also stores \
                 '{base}.biases' — the companion is either derived or stored, never both; \
                 refusing to load contradictory quantization metadata"
            )));
        }
        pending.push((base.to_string(), zero_point));
    }

    for (base, zero_point) in &pending {
        let scales = params
            .get(&format!("{base}.scales"))
            .ok_or_else(|| Error::from_reason("scales key was just observed"))?;
        let dtype = scales.dtype()?;
        if !matches!(dtype, DType::Float32 | DType::Float16 | DType::BFloat16) {
            return Err(Error::from_reason(format!(
                "'{base}' declares a symmetric zero point but '{base}.scales' is {dtype:?}; an \
                 affine scale must be floating for the derived bias to be its exact negative \
                 multiple"
            )));
        }
        let biases = if preserve_host_backed && scales.is_settled_cuda_host() {
            let derived = scales.mul_scalar_cpu(-f64::from(*zero_point))?;
            derived.eval();
            derived
        } else {
            scales.mul_scalar(-f64::from(*zero_point))?
        };
        params.insert(format!("{base}.biases"), biases);
    }

    if !pending.is_empty() {
        info!(
            "Rebuilt {} symmetric affine .biases companions from their scales",
            pending.len()
        );
    }
    Ok(pending.len())
}

#[cfg(test)]
mod safetensors_loading_tests {
    use super::*;
    use crate::utils::safetensors::save_safetensors;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_model_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "load_all_safetensors_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp model dir");
        dir
    }

    fn save_one(path: &Path, key: &str, value: f32) {
        let mut tensors = HashMap::from([(
            key.to_string(),
            MxArray::from_float32(&[value], &[1]).expect("create test tensor"),
        )]);
        save_safetensors(path, &mut tensors, None).expect("save test safetensors");
    }

    #[test]
    fn single_checkpoint_loads_vision_sidecar_only_when_requested() {
        let dir = temp_model_dir("single_vision");
        save_one(&dir.join("model.safetensors"), "text.weight", 1.0);
        save_one(&dir.join("vision.safetensors"), "vision.weight", 2.0);

        let text_only = load_all_safetensors(&dir, false).expect("load text-only checkpoint");
        assert!(text_only.contains_key("text.weight"));
        assert!(!text_only.contains_key("vision.weight"));

        let with_vision = load_all_safetensors(&dir, true).expect("load vision checkpoint");
        assert!(with_vision.contains_key("text.weight"));
        assert!(with_vision.contains_key("vision.weight"));

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn sharded_checkpoint_appends_vision_sidecar() {
        let dir = temp_model_dir("sharded_vision");
        save_one(
            &dir.join("model-00001-of-00002.safetensors"),
            "text.0.weight",
            1.0,
        );
        save_one(
            &dir.join("model-00002-of-00002.safetensors"),
            "text.1.weight",
            2.0,
        );
        save_one(&dir.join("vision.safetensors"), "vision.weight", 3.0);

        let text_only = load_all_safetensors(&dir, false).expect("load sharded text checkpoint");
        assert_eq!(text_only.len(), 2);
        assert!(!text_only.contains_key("vision.weight"));

        let with_vision = load_all_safetensors(&dir, true).expect("load sharded vision checkpoint");
        assert!(with_vision.contains_key("text.0.weight"));
        assert!(with_vision.contains_key("text.1.weight"));
        assert!(with_vision.contains_key("vision.weight"));

        fs::remove_dir_all(dir).ok();
    }
}

#[cfg(test)]
mod symmetric_bias_expansion_tests {
    use super::*;
    use crate::models::quant_dispatch::SYMMETRIC_ZERO_POINT_KEY;
    use crate::utils::gguf::derived_symmetric_bias_bits;
    use crate::utils::safetensors::save_safetensors;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// f16 scales spanning subnormal, normal and the largest magnitude whose
    /// `-8 *` product is still finite, so a reconstruction that only works in
    /// the easy middle of the range cannot pass.
    const SCALE_BITS: [u16; 6] = [0x0001, 0x0200, 0x0400, 0x25c0, 0x3c00, 0x6fff];

    fn temp_dir(label: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "symmetric_bias_{label}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&dir).expect("create temp model dir");
        dir
    }

    /// A checkpoint holding one affine group at `key`, plus whatever extra
    /// tensors the caller wants, and the given `quantization` config block.
    fn write_checkpoint(dir: &Path, key: &str, extra: &[(String, MxArray)], quant: Value) {
        let n = SCALE_BITS.len() as i64;
        let mut tensors: HashMap<String, MxArray> = HashMap::from([
            (
                format!("{key}.weight"),
                MxArray::from_uint32(&vec![0x1234_5678u32; SCALE_BITS.len() * 4], &[n, 4])
                    .expect("weight"),
            ),
            (
                format!("{key}.scales"),
                MxArray::from_float16(&SCALE_BITS, &[n, 1]).expect("scales"),
            ),
        ]);
        for (k, v) in extra {
            tensors.insert(k.clone(), v.clone());
        }
        save_safetensors(dir.join("model.safetensors"), &mut tensors, None).expect("save");
        fs::write(
            dir.join("config.json"),
            serde_json::to_string(&serde_json::json!({ "quantization": quant })).unwrap(),
        )
        .expect("write config.json");
    }

    fn q4_0_block() -> Value {
        serde_json::json!({
            "bits": 4,
            "group_size": 32,
            "mode": "affine",
            SYMMETRIC_ZERO_POINT_KEY: 8,
        })
    }

    /// The `.biases` companion the pre-symmetric converter would have written.
    fn historical_bias_bits(zero_point: i32) -> Vec<u16> {
        SCALE_BITS
            .iter()
            .map(|&s| derived_symmetric_bias_bits(s, zero_point))
            .collect()
    }

    /// `MxArray` has no `Debug`, so `expect_err` cannot be used directly.
    fn expect_load_error(dir: &Path, label: &str) -> Error {
        match load_all_safetensors(dir, false) {
            Ok(params) => panic!("{label}: loaded {} tensors instead", params.len()),
            Err(e) => e,
        }
    }

    fn bias_bits(params: &HashMap<String, MxArray>, key: &str) -> Vec<u16> {
        params
            .get(&format!("{key}.biases"))
            .unwrap_or_else(|| panic!("{key}.biases was not rebuilt"))
            .to_uint16_native()
            .expect("read f16 bits")
    }

    #[test]
    fn top_level_marker_rebuilds_the_historical_bias_bitwise() {
        let dir = temp_dir("top_level");
        let key = "model.layers.0.mlp.down_proj";
        write_checkpoint(&dir, key, &[], q4_0_block());

        let params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(bias_bits(&params, key), historical_bias_bits(8));

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn config_names_survive_the_wrapper_prefix_mismatch() {
        // config.json writes `language_model.model.layers.N...` while the
        // safetensors key is `model.layers.N...`; both normalize to the same
        // prefix, and a per-tensor entry has to be found across that gap.
        let dir = temp_dir("prefix");
        let key = "model.layers.3.self_attn.q_proj";
        write_checkpoint(
            &dir,
            key,
            &[],
            serde_json::json!({
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
                "language_model.model.layers.3.self_attn.q_proj": q4_0_block(),
            }),
        );

        let params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(bias_bits(&params, key), historical_bias_bits(8));

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn q8_0_marker_uses_its_own_zero_point() {
        let dir = temp_dir("q8");
        let key = "model.layers.0.mlp.up_proj";
        write_checkpoint(
            &dir,
            key,
            &[],
            serde_json::json!({
                "bits": 8,
                "group_size": 32,
                "mode": "affine",
                SYMMETRIC_ZERO_POINT_KEY: 128,
            }),
        );

        let params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(bias_bits(&params, key), historical_bias_bits(128));
        assert_ne!(
            historical_bias_bits(128),
            historical_bias_bits(8),
            "the two zero points must produce different arrays or this proves nothing"
        );

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn an_unmarked_checkpoint_is_untouched() {
        // Two shapes an unmarked file legitimately has, both of which a
        // "rebuild whenever a bias is missing" rule would corrupt: an affine
        // group that stores its own bias, and an mxfp4 group that has uint8
        // scales and no bias at all.
        let dir = temp_dir("unmarked");
        let key = "model.layers.0.mlp.down_proj";
        let stored = MxArray::from_float16(&[0x1234u16; 6], &[6, 1]).expect("biases");
        let mxfp_scales = MxArray::from_uint8(&[0x7fu8; 6], &[6, 1]).expect("mxfp scales");
        write_checkpoint(
            &dir,
            key,
            &[
                (format!("{key}.biases"), stored),
                (
                    "model.layers.1.mlp.down_proj.scales".to_string(),
                    mxfp_scales,
                ),
            ],
            serde_json::json!({
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
                "language_model.model.layers.1.mlp.down_proj": {
                    "bits": 4, "group_size": 32, "mode": "mxfp4",
                },
            }),
        );

        let mut params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(
            expand_symmetric_affine_biases(&dir, &mut params).expect("expand"),
            0,
            "a checkpoint with no zero point must have nothing rebuilt"
        );
        assert_eq!(bias_bits(&params, key), vec![0x1234u16; 6]);
        assert!(
            !params.contains_key("model.layers.1.mlp.down_proj.biases"),
            "an mxfp4 group must never be handed a synthesised bias"
        );

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_marked_group_that_also_stores_its_bias_is_rejected() {
        let dir = temp_dir("contradictory");
        let key = "model.layers.0.mlp.down_proj";
        let stored = MxArray::from_float16(&[0x1234u16; 6], &[6, 1]).expect("biases");
        write_checkpoint(
            &dir,
            key,
            &[(format!("{key}.biases"), stored)],
            q4_0_block(),
        );

        let err = expect_load_error(&dir, "must reject a contradictory checkpoint");
        assert!(
            err.reason.contains(key) && err.reason.contains("derived or stored"),
            "unexpected message: {}",
            err.reason
        );

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn a_non_symmetric_override_shadows_the_top_level_marker() {
        // A K-quant tensor in an otherwise-symmetric file stores its float16
        // super-block scale in `.biases`. Inheriting the top-level zero point
        // would both collide with that companion and misdescribe the tensor.
        let dir = temp_dir("shadow");
        let key = "model.layers.0.mlp.down_proj";
        let kq_scales = MxArray::from_float16(&SCALE_BITS, &[6, 1]).expect("scales");
        let mxfp_scales = MxArray::from_uint8(&[0x7fu8; 6], &[6, 1]).expect("mxfp scales");
        write_checkpoint(
            &dir,
            key,
            &[
                ("model.embed_tokens.scales".to_string(), kq_scales),
                (
                    "model.layers.1.mlp.down_proj.scales".to_string(),
                    mxfp_scales,
                ),
            ],
            serde_json::json!({
                "bits": 4,
                "group_size": 32,
                "mode": "affine",
                SYMMETRIC_ZERO_POINT_KEY: 8,
                "language_model.model.embed_tokens": {
                    "bits": 6, "group_size": 16, "mode": "q6k",
                },
                "language_model.model.layers.1.mlp.down_proj": {
                    "bits": 4, "group_size": 32, "mode": "mxfp4",
                },
            }),
        );

        let params = load_all_safetensors(&dir, false).expect("load");
        assert_eq!(bias_bits(&params, key), historical_bias_bits(8));
        assert!(
            !params.contains_key("model.embed_tokens.biases"),
            "a q6k override must not inherit the top-level zero point"
        );
        assert!(
            !params.contains_key("model.layers.1.mlp.down_proj.biases"),
            "an mxfp4 override must not inherit the top-level zero point"
        );

        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn an_illegal_zero_point_is_rejected() {
        for (label, quant) in [
            (
                "wrong value for the bit width",
                serde_json::json!({
                    "bits": 4, "group_size": 32, "mode": "affine",
                    SYMMETRIC_ZERO_POINT_KEY: 128,
                }),
            ),
            (
                "declared on a non-affine mode",
                serde_json::json!({
                    "bits": 6, "group_size": 16, "mode": "q6k",
                    SYMMETRIC_ZERO_POINT_KEY: 32,
                }),
            ),
        ] {
            let dir = temp_dir("illegal");
            write_checkpoint(&dir, "model.layers.0.mlp.down_proj", &[], quant);
            let err = expect_load_error(&dir, label);
            assert!(
                err.reason.contains(SYMMETRIC_ZERO_POINT_KEY),
                "{label}: unexpected message: {}",
                err.reason
            );
            fs::remove_dir_all(dir).ok();
        }
    }
}

/// The directories a model loader may mmap checkpoint shards from, scanned
/// (non-recursively) by the prewarm. Besides the model dir itself, MTP-capable
/// checkpoints keep the speculative-decode head in a `mtp-drafter/` or `mtp/`
/// subdir, or in a sibling `<name>-mtp/` directory — the layouts probed by
/// `detect_drafter_safetensors` and `mtp_sidecar_candidates`. Every entry is
/// best-effort and simply no-ops where absent, so this list is safe for every
/// family (only Qwen3.5 dense/MoE actually populate the MTP locations).
fn standard_checkpoint_dirs(dir: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![dir.to_path_buf(), dir.join("mtp-drafter"), dir.join("mtp")];
    if let (Some(parent), Some(name)) = (dir.parent(), dir.file_name()) {
        dirs.push(parent.join(format!("{}-mtp", name.to_string_lossy())));
    }
    dirs
}

/// Collect every `*.safetensors` directly under each of `dirs` (missing dirs
/// skipped), plus any `extra_files` that actually exist. Sorted and de-duped so
/// a file reachable via two layouts (e.g. `mtp.safetensors` both top-level and
/// as a sidecar candidate) is warmed once.
fn collect_safetensors(dirs: &[PathBuf], extra_files: &[PathBuf]) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = Vec::new();
    for d in dirs {
        let Ok(read_dir) = fs::read_dir(d) else {
            continue;
        };
        for entry in read_dir.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                files.push(p);
            }
        }
    }
    // `extra_files` may name not-yet-resolved sidecar candidates; keep only the
    // ones present so a non-existent custom path is silently skipped (no warn).
    for f in extra_files {
        if f.is_file() {
            files.push(f.clone());
        }
    }
    files.sort();
    files.dedup();
    files
}

/// Partition `files` into those to prewarm into the OS page cache versus those
/// skipped because `F_NOCACHE` SafeTensors loading will bypass the page cache
/// for them (`len >= threshold`).
fn partition_prewarm_files(files: &[PathBuf], nocache_threshold: u64) -> (Vec<PathBuf>, usize) {
    if nocache_threshold == u64::MAX {
        return (files.to_vec(), 0);
    }
    let mut to_warm = Vec::with_capacity(files.len());
    let mut skipped = 0usize;
    for p in files {
        match fs::metadata(p) {
            Ok(meta) if meta.len() >= nocache_threshold => skipped += 1,
            _ => to_warm.push(p.clone()),
        }
    }
    (to_warm, skipped)
}

/// Sequentially read each file on the CPU into a throwaway buffer. Best-effort:
/// open/read errors are logged and ignored.
///
/// Shards that will be loaded via `NocacheFdReader` (`F_NOCACHE=1`, i.e.
/// `file.len() >= safetensors_nocache_threshold_bytes()`) are skipped so we do
/// not double disk I/O or fill the unified buffer cache with pages that the
/// `F_NOCACHE` loader will never read from UBC.
fn prewarm_files(files: &[PathBuf]) {
    use std::io::Read;

    if files.is_empty() {
        return;
    }
    let nocache_threshold = crate::utils::safetensors::safetensors_nocache_threshold_bytes();
    let (to_warm, skipped) = partition_prewarm_files(files, nocache_threshold);
    if to_warm.is_empty() {
        if skipped > 0 {
            info!(
                "Skipped page-cache prewarm for {} checkpoint shard(s) (F_NOCACHE SafeTensors loader active, threshold={} B)",
                skipped, nocache_threshold,
            );
        }
        return;
    }
    let start = std::time::Instant::now();
    let mut buf = vec![0u8; 32 << 20];
    let mut total: u64 = 0;
    for p in &to_warm {
        match fs::File::open(p) {
            Ok(mut f) => loop {
                match f.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => total += n as u64,
                    Err(e) => {
                        warn!("prewarm read error for {}: {}", p.display(), e);
                        break;
                    }
                }
            },
            Err(e) => warn!("prewarm open error for {}: {}", p.display(), e),
        }
    }
    info!(
        "Pre-warmed {} checkpoint shard(s) ({:.1} GB) into the page cache in {:.1}s{}",
        to_warm.len(),
        total as f64 / (1u64 << 30) as f64,
        start.elapsed().as_secs_f64(),
        if skipped > 0 {
            format!(" (skipped {} F_NOCACHE shard(s))", skipped)
        } else {
            String::new()
        },
    );
}

/// Pre-warm the OS page cache for every checkpoint shard a loader may mmap by
/// reading each `*.safetensors` file sequentially on the CPU. Covers the model
/// dir plus the MTP head layouts ([`standard_checkpoint_dirs`]).
///
/// MLX loads weights as lazy mmap-backed arrays. The first GPU op to touch a
/// cold mmap region page-faults inside a Metal command buffer; on slow storage
/// (e.g. a model served off a USB SSD) that stall can exceed the macOS GPU
/// command-buffer watchdog (~5 s) and abort the process uncatchably with
/// `kIOGPUCommandBufferCallbackErrorTimeout`. A plain CPU read is immune to the
/// GPU watchdog and populates the unified buffer cache the mmap shares, so every
/// subsequent eval (FP8 dequant, weight finalize, materialize) hits resident
/// pages — the in-engine equivalent of a manual `cat model.safetensors >/dev/null`.
/// Routing GPU evals via the CPU *stream* does NOT help: the mmap arrays are
/// created GPU-bound during load, so their eval runs on the GPU regardless of
/// the current default stream. Warming the page cache avoids the stall.
///
/// Best-effort: open/read errors are logged and ignored, so load then proceeds
/// exactly as it would have without pre-warming. Shared across every model
/// family that loads via [`load_all_safetensors`].
pub(crate) fn prewarm_checkpoint_pages(dir: &Path) {
    prewarm_files(&collect_safetensors(&standard_checkpoint_dirs(dir), &[]));
}

/// Like [`prewarm_checkpoint_pages`] but also warms `extra_files` — explicit
/// sidecar paths a loader resolves from config (e.g. a non-standard
/// `mlx_lm_extra_tensors.mtp_file`) that the [`standard_checkpoint_dirs`] scan
/// would not reach. Non-existent entries are skipped.
pub(crate) fn prewarm_checkpoint_pages_with(dir: &Path, extra_files: &[PathBuf]) {
    prewarm_files(&collect_safetensors(
        &standard_checkpoint_dirs(dir),
        extra_files,
    ));
}

/// FP8 E4M3 block-wise dequantization: weight * scale_inv with block_size=128
///
/// Handles both 2D [out, in] and 1D [n] weights.
/// 1. from_fp8(weight) → target dtype
/// 2. Pad to 128-block alignment
/// 3. Reshape into blocks, multiply by scale_inv
/// 4. Unpad and return as target dtype
pub(crate) fn dequant_fp8(
    weight: &MxArray,
    scale_inv: &MxArray,
    target_dtype: DType,
) -> Result<MxArray> {
    let weight = weight.from_fp8(target_dtype)?;

    let shape = weight.shape()?;
    let shape_ref = shape.as_ref();

    if shape_ref.len() < 2 {
        // 1D weight (e.g. bias): just scale directly
        return weight.mul(scale_inv)?.astype(target_dtype);
    }

    let m = shape_ref[0] as usize;
    let n = shape_ref[1] as usize;
    let bs: usize = 128;

    let pad_bottom = (bs - (m % bs)) % bs;
    let pad_side = (bs - (n % bs)) % bs;

    let weight = if pad_bottom > 0 || pad_side > 0 {
        weight.pad(&[0, pad_bottom as i32, 0, pad_side as i32], 0.0)?
    } else {
        weight
    };

    let m_padded = m + pad_bottom;
    let n_padded = n + pad_side;
    let weight = weight.reshape(&[
        (m_padded / bs) as i64,
        bs as i64,
        (n_padded / bs) as i64,
        bs as i64,
    ])?;

    let scale = scale_inv.expand_dims(1)?.expand_dims(3)?;
    let weight = weight.mul(&scale)?;

    let weight = weight.reshape(&[m_padded as i64, n_padded as i64])?;
    let weight = if pad_bottom > 0 || pad_side > 0 {
        weight.slice(&[0, 0], &[m as i64, n as i64])?
    } else {
        weight
    };

    weight.astype(target_dtype)
}

/// Dequantize all FP8 weight pairs in-place.
/// Finds all `*weight_scale_inv` keys, dequantizes the corresponding weight,
/// removes scale_inv keys, and replaces weights with dequantized versions.
pub(crate) fn dequant_fp8_weights(
    params: &mut HashMap<String, MxArray>,
    target_dtype: DType,
) -> Result<()> {
    let scale_keys: Vec<String> = params
        .keys()
        .filter(|k| k.ends_with("weight_scale_inv"))
        .cloned()
        .collect();

    if scale_keys.is_empty() {
        return Ok(());
    }

    info!(
        "Dequantizing {} FP8 weight pairs to {:?}",
        scale_keys.len(),
        target_dtype
    );

    for scale_key in scale_keys {
        let weight_key = scale_key.replace("_scale_inv", "");
        let scale_inv = params
            .remove(&scale_key)
            .ok_or_else(|| Error::from_reason("scale_key must exist in params"))?;
        if let Some(weight) = params.remove(&weight_key) {
            let dequantized = dequant_fp8(&weight, &scale_inv, target_dtype)?;
            // Eval immediately to prevent lazy chain accumulation (OOM with ~31K FP8 pairs)
            dequantized.eval();
            params.insert(weight_key, dequantized);
        }
    }

    Ok(())
}

/// Dequantize compressed-tensors block-FP8 pairs in-place (`*.weight` in
/// F8E4M3 storage + `*.weight_scale` `[N/128, K/128]` block scales).
///
/// Sibling of [`dequant_fp8_weights`] under the compressed-tensors naming
/// (`weight_scale`, not DeepSeek's `weight_scale_inv`) — K2-Horizon and any
/// Neural Magic-style FP8 export use this convention. Two deliberate
/// differences: an orphaned scale key is an *error* (a truncated
/// compressed-tensors group would otherwise load a still-FP8 weight
/// silently), and the scale upcasts to f32 before the block multiply so
/// BF16 scale storage never double-rounds the product — HF's
/// compressed-tensors dequant runs in f32 for the same reason.
///
/// Runs BEFORE key sanitization: the suffix scan is prefix-agnostic.
pub(crate) fn dequant_fp8_block_scale(
    params: &mut HashMap<String, MxArray>,
    target_dtype: DType,
) -> Result<()> {
    let scale_keys: Vec<String> = params
        .keys()
        .filter(|k| k.ends_with(".weight_scale"))
        .cloned()
        .collect();
    if scale_keys.is_empty() {
        return Ok(());
    }
    info!(
        "Dequantizing {} compressed-tensors FP8 weight pairs to {:?}",
        scale_keys.len(),
        target_dtype
    );
    for scale_key in scale_keys {
        let weight_key = scale_key.replace(".weight_scale", ".weight");
        let scale = params
            .remove(&scale_key)
            .ok_or_else(|| Error::from_reason("scale_key must exist in params"))?;
        let Some(weight) = params.remove(&weight_key) else {
            return Err(Error::from_reason(format!(
                "'{scale_key}' has no matching '{weight_key}' — \
                 truncated compressed-tensors group, refusing to load"
            )));
        };
        let scale = scale.astype(DType::Float32)?;
        let dequantized = dequant_fp8(&weight, &scale, target_dtype)?;
        // Eval immediately to prevent lazy chain accumulation over ~400 pairs.
        dequantized.eval();
        params.insert(weight_key, dequantized);
    }
    Ok(())
}

// ===========================================================================
// Declarative weight-key rename specs
// ===========================================================================
//
// Every family's `sanitize_weights`-style load path does the same two things
// to each raw checkpoint key: an ordered KEY rewrite (strip a wrapper prefix,
// rename a handful of exact keys, drop runtime-computed or unsupported
// tensors) and a set of family-specific VALUE transforms (FP8 dequant, conv
// transposes, norm +1.0 shifts, expert stacking) no table can express.
// [`RenameSpec`] + [`apply_rename_spec`] are the shared declarative half; the
// value transforms stay in each family as named hooks running before/after
// the spec application.

/// The five HF/VLM wrapper prefixes stripped longest-first by the qwen3_5,
/// qwen3_5_moe, and gemma4 sanitize passes. The list + order mirror the
/// authoritative `models::mtp_drafter::strip_wrapper_prefix` chain — a
/// `rename_spec` test pins the equivalence so the two can never drift.
pub(crate) const WRAPPER_STRIP_PREFIXES: &[&str] = &[
    "model.language_model.model.",
    "model.language_model.",
    "language_model.model.",
    "language_model.",
    "model.",
];

/// Strip the longest matching HF/VLM wrapper prefix from `key`, or return
/// `key` unchanged when none matches.
pub(crate) fn strip_wrapper_prefix(key: &str) -> &str {
    WRAPPER_STRIP_PREFIXES
        .iter()
        .find_map(|prefix| key.strip_prefix(prefix))
        .unwrap_or(key)
}

/// One declarative key rule inside a [`RenameSpec`].
///
/// Inside [`RenameSpec::rules`] the rules run IN ORDER against the current
/// key; every matching rule rewrites the key and evaluation continues with
/// the NEXT rule — the same shape as the hand-written `if`/`str::replace`
/// chains it replaces — while the `Drop*` and `KeepIfPrefix` rules terminate
/// the chain for that key.
#[derive(Clone, Copy, Debug)]
pub(crate) enum KeyRule {
    /// `key == k` → drop the tensor.
    DropExact(&'static str),
    /// `key.starts_with(p)` → drop the tensor.
    DropPrefix(&'static str),
    /// `key.contains(s)` → drop the tensor.
    DropContains(&'static str),
    /// `key.ends_with(s)` → drop the tensor.
    DropSuffix(&'static str),
    /// `key == from` → emit under `to`.
    RenameExact {
        from: &'static str,
        to: &'static str,
    },
    /// `key.starts_with(from)` → `to` + the remainder (`to == ""` is a plain
    /// prefix strip).
    RenamePrefix {
        from: &'static str,
        to: &'static str,
    },
    /// `key.contains(scope)` → `key.replace(from, to)`.
    ///
    /// Replace-ALL, not prefix swap: the lfm2 `feed_forward` w1/w2/w3 renames
    /// and the qwen3_5_moe `experts.down_proj` fix were `str::replace` calls,
    /// so this preserves their every-occurrence semantics exactly.
    ReplaceIfContains {
        scope: &'static str,
        from: &'static str,
        to: &'static str,
    },
    /// `key.starts_with(scope)` → `key.replace(from, to)` (replace-all).
    ReplaceIfPrefixed {
        scope: &'static str,
        from: &'static str,
        to: &'static str,
    },
    /// `key.starts_with(p)` → keep the tensor under the CURRENT key and stop
    /// evaluating rules — the positive form of the `!key.starts_with(p)`
    /// guards on later drops (gemma4 keeps `vision_tower.*` clip params while
    /// dropping the text ones).
    KeepIfPrefix(&'static str),
}

/// Declarative key-remap table shared by the per-family `sanitize_weights`
/// skeletons.
///
/// Pipeline per input key:
///   1. [`Self::raw_rules`] are tried in order on the RAW key; the FIRST
///      match is terminal — the tensor is dropped or emitted under the
///      rewritten key, and neither `strip_prefixes` nor `rules` run. This is
///      for guards gated on the pre-strip key: `__metadata__` drops,
///      qwen3_5's `model.visual`/`visual_encoder` filters, muse_glimmer's
///      `language_model.model.*` namespace rewrites.
///   2. [`Self::strip_prefixes`] is an else-if chain: the FIRST matching
///      prefix is stripped exactly once. Order is load-bearing for
///      overlapping prefixes — longest first ([`WRAPPER_STRIP_PREFIXES`]).
///   3. [`Self::rules`] run in order on the post-strip key — but only when
///      `rules_require_strip` is false OR a prefix actually matched (qwen3
///      and harrier gate every rename inside the
///      `if let Some(stripped) = key.strip_prefix("model.")` arm, so an
///      unprefixed `embed_tokens.weight` passes through untouched).
///   4. Whatever key survives is inserted — or errors on collision when
///      [`Self::reject_duplicate_keys_as`] is set.
///
/// Unknown-key policy: anything unmatched passes through unchanged (every
/// load-path family is permissive). Fail-closed inventory validation stays in
/// the family hook — it needs the full map and config anyway.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RenameSpec<'a> {
    /// First-match-wins rules on the RAW key; a match is terminal.
    pub raw_rules: &'a [KeyRule],
    /// Else-if prefix strip tried in order; first match strips once.
    pub strip_prefixes: &'a [&'a str],
    /// Gate [`Self::rules`] on a prefix having been stripped.
    pub rules_require_strip: bool,
    /// Ordered rule chain on the post-strip key.
    pub rules: &'a [KeyRule],
    /// `Some(family)` makes a duplicate output key an error naming the family
    /// ("{family} checkpoint contains duplicate canonical tensor '{key}'");
    /// `None` keeps the default `HashMap::insert` last-write-wins behavior.
    pub reject_duplicate_keys_as: Option<&'a str>,
}

/// What one [`KeyRule`] does to a key it fires on.
enum RuleOutcome {
    /// Drop the tensor (skip the key entirely).
    Drop,
    /// Keep the tensor under the current key; stop evaluating rules.
    Keep,
    /// Emit the tensor under the rewritten key.
    Rename(String),
}

/// Evaluate one rule against `key`; `None` means the guard did not match.
fn eval_key_rule(rule: &KeyRule, key: &str) -> Option<RuleOutcome> {
    Some(match *rule {
        KeyRule::DropExact(k) if key == k => RuleOutcome::Drop,
        KeyRule::DropPrefix(p) if key.starts_with(p) => RuleOutcome::Drop,
        KeyRule::DropContains(s) if key.contains(s) => RuleOutcome::Drop,
        KeyRule::DropSuffix(s) if key.ends_with(s) => RuleOutcome::Drop,
        KeyRule::RenameExact { from, to } if key == from => RuleOutcome::Rename(to.to_string()),
        KeyRule::RenamePrefix { from, to } if key.starts_with(from) => {
            RuleOutcome::Rename(format!("{to}{}", &key[from.len()..]))
        }
        KeyRule::ReplaceIfContains { scope, from, to } if key.contains(scope) => {
            RuleOutcome::Rename(key.replace(from, to))
        }
        KeyRule::ReplaceIfPrefixed { scope, from, to } if key.starts_with(scope) => {
            RuleOutcome::Rename(key.replace(from, to))
        }
        KeyRule::KeepIfPrefix(p) if key.starts_with(p) => RuleOutcome::Keep,
        _ => return None,
    })
}

/// Insert `key`/`value` into `out`, honoring the spec's duplicate policy.
fn emit_renamed(
    out: &mut HashMap<String, MxArray>,
    reject_duplicate_keys_as: Option<&str>,
    key: String,
    value: MxArray,
) -> Result<()> {
    if let Some(family) = reject_duplicate_keys_as {
        if out.insert(key.clone(), value).is_some() {
            return Err(Error::from_reason(format!(
                "{family} checkpoint contains duplicate canonical tensor '{key}'"
            )));
        }
    } else {
        out.insert(key, value);
    }
    Ok(())
}

/// The key `spec` emits `key` under, `None` when it drops the tensor.
pub(crate) fn rename_key(key: &str, spec: &RenameSpec<'_>) -> Option<String> {
    // Phase 1 — raw-key rules: the FIRST match is terminal.
    if let Some(outcome) = spec
        .raw_rules
        .iter()
        .find_map(|rule| eval_key_rule(rule, key))
    {
        return match outcome {
            RuleOutcome::Drop => None,
            RuleOutcome::Keep => Some(key.to_string()),
            RuleOutcome::Rename(new_key) => Some(new_key),
        };
    }

    // Phase 2 — the else-if prefix strip (first match only).
    let (mut key, stripped) = match spec
        .strip_prefixes
        .iter()
        .find_map(|prefix| key.strip_prefix(prefix))
    {
        Some(rest) => (rest.to_string(), true),
        None => (key.to_string(), false),
    };

    // Phase 3 — the ordered post-strip rule chain.
    if stripped || !spec.rules_require_strip {
        for rule in spec.rules {
            match eval_key_rule(rule, &key) {
                Some(RuleOutcome::Drop) => return None,
                Some(RuleOutcome::Keep) => break,
                Some(RuleOutcome::Rename(new_key)) => key = new_key,
                None => {}
            }
        }
    }
    Some(key)
}

/// Apply a [`RenameSpec`] to `params`, returning the rewritten weight map.
///
/// Consumes the input map so `&mut`-style callers can hand over ownership via
/// `std::mem::take(params)` — which also preserves the "sanitizer empties the
/// input map" contract some family tests pin.
pub(crate) fn apply_rename_spec(
    params: HashMap<String, MxArray>,
    spec: &RenameSpec<'_>,
) -> Result<HashMap<String, MxArray>> {
    let mut out: HashMap<String, MxArray> = HashMap::with_capacity(params.len());
    for (key, value) in params {
        if let Some(key) = rename_key(&key, spec) {
            emit_renamed(&mut out, spec.reject_duplicate_keys_as, key, value)?;
        }
    }
    Ok(out)
}

/// Cast every Float32 tensor in `params` to BFloat16 in place, exempting the
/// mandatory-f32 sym8 `.scales` companions — an f32 `[N]` sidecar beside an
/// Int8 `.weight` sibling, identified content-based because quant settings
/// are read from config.json AFTER sanitize — plus any key where
/// `also_exempt` holds (lfm2's `.expert_bias`, gemma4's `vision_tower.*` /
/// `embed_vision.*`).
///
/// This is the shared tail of the k2_horizon / lfm2 / gemma4 sanitizers.
/// Affine `.scales` (packed-Uint32 sibling) keep the bf16 cast, and an
/// `astype` failure keeps the original f32 — the baselines' `let Ok(casted)`
/// fallthrough, unchanged.
pub(crate) fn cast_f32_tensors_to_bf16(
    params: &mut HashMap<String, MxArray>,
    also_exempt: impl Fn(&str) -> bool,
) {
    let sym8_scales: std::collections::HashSet<String> = params
        .keys()
        .filter_map(|k| {
            let prefix = k.strip_suffix(".scales")?;
            let w = params.get(&format!("{prefix}.weight"))?;
            (w.dtype().ok()? == DType::Int8).then(|| k.clone())
        })
        .collect();
    for (k, value) in params.iter_mut() {
        if sym8_scales.contains(k) || also_exempt(k) {
            continue;
        }
        if value.dtype().is_ok_and(|dt| dt == DType::Float32)
            && let Ok(casted) = value.astype(DType::BFloat16)
        {
            *value = casted;
        }
    }
}

/// Helper to read an i32 config value, checking `text_config` first, then root.
/// Tries each key in order, returning the first match or the default.
pub(crate) fn get_config_i32(
    raw: &Value,
    text_cfg: Option<&Value>,
    keys: &[&str],
    default: i32,
) -> i32 {
    for key in keys {
        if let Some(tc) = text_cfg
            && let Some(v) = tc[key].as_i64()
        {
            return v as i32;
        }
        if let Some(v) = raw[key].as_i64() {
            return v as i32;
        }
    }
    default
}

/// Helper to read an f64 config value, checking `text_config` first, then root.
pub(crate) fn get_config_f64(
    raw: &Value,
    text_cfg: Option<&Value>,
    keys: &[&str],
    default: f64,
) -> f64 {
    for key in keys {
        if let Some(tc) = text_cfg
            && let Some(v) = tc[key].as_f64()
        {
            return v;
        }
        if let Some(v) = raw[key].as_f64() {
            return v;
        }
    }
    default
}

/// Helper to read a bool config value, checking `text_config` first, then root.
pub(crate) fn get_config_bool(
    raw: &Value,
    text_cfg: Option<&Value>,
    keys: &[&str],
    default: bool,
) -> bool {
    for key in keys {
        if let Some(tc) = text_cfg
            && let Some(v) = tc[key].as_bool()
        {
            return v;
        }
        if let Some(v) = raw[key].as_bool() {
            return v;
        }
    }
    default
}

/// Read a model's `generation_config.json` into a
/// [`ModelGenerationDefaults`].
///
/// The file is optional: a missing or unparseable file yields
/// `ModelGenerationDefaults::default()` (all fields empty), so callers can
/// apply it unconditionally as a no-op. Sampling fields
/// (`temperature`/`top_k`/`top_p`/`min_p`/`repetition_penalty`) are read
/// only when present and well-typed; an absent field stays `None`.
///
/// `do_sample` is read as a boolean; `false` maps to greedy decoding
/// (`temperature = 0`) when a request omits `temperature`, applied in
/// [`crate::engine::params::apply_generation_defaults`].
///
/// `eos_token_id` is read as either a scalar integer (-> one id) or an
/// array of integers (-> each id). Negative values are dropped (a few
/// checkpoints use `-1` as a "no token" sentinel) and the rest are cast to
/// `u32`. Other keys (`bos_token_id`, `pad_token_id`,
/// `transformers_version`, …) are ignored.
///
/// Never panics on malformed input.
pub fn parse_generation_defaults(model_dir: &Path) -> ModelGenerationDefaults {
    let mut defaults = ModelGenerationDefaults::default();

    let gen_config_path = model_dir.join("generation_config.json");
    let Ok(text) = fs::read_to_string(&gen_config_path) else {
        return defaults;
    };
    let Ok(val) = serde_json::from_str::<Value>(&text) else {
        return defaults;
    };

    defaults.temperature = val.get("temperature").and_then(Value::as_f64);
    // `try_from` (not `as`) so a malformed out-of-`i32`-range value is dropped
    // rather than silently wrapping into a bogus negative top_k.
    defaults.top_k = val
        .get("top_k")
        .and_then(Value::as_i64)
        .and_then(|v| i32::try_from(v).ok());
    defaults.top_p = val.get("top_p").and_then(Value::as_f64);
    defaults.min_p = val.get("min_p").and_then(Value::as_f64);
    defaults.repetition_penalty = val.get("repetition_penalty").and_then(Value::as_f64);
    defaults.do_sample = val.get("do_sample").and_then(Value::as_bool);

    if let Some(eos) = val.get("eos_token_id") {
        let mut push_id = |id: i64| {
            // `try_from` drops both negatives (a few checkpoints use -1 as a
            // "no token" sentinel) AND ids above u32::MAX, instead of a lossy
            // `as u32` cast that could wrap into an unrelated stop token.
            if let Ok(id) = u32::try_from(id) {
                defaults.eos_token_ids.push(id);
            }
        };
        match eos {
            Value::Number(_) => {
                if let Some(id) = eos.as_i64() {
                    push_id(id);
                }
            }
            Value::Array(arr) => {
                for item in arr {
                    if let Some(id) = item.as_i64() {
                        push_id(id);
                    }
                }
            }
            _ => {}
        }
    }

    defaults
}

// ===========================================================================
// Shared load-runner, GGUF preload, weight-byte, and paged-pool helpers
// ===========================================================================

/// Deterministic byte total of every array in `params`, saturating on overflow
/// so a corrupted checkpoint cannot wrap the cache-limit coordinator.
pub(crate) fn params_weight_bytes(params: &HashMap<String, MxArray>) -> u64 {
    params
        .values()
        .map(|a| a.nbytes() as u64)
        .fold(0u64, |acc, v| acc.saturating_add(v))
}

/// Emit the standard GGUF preload summary log line.
pub(crate) fn log_gguf_preload_stats(stats: &crate::utils::gguf_import::LoadStats) {
    info!(
        "GGUF preload: {} bytes in {:.2} s (read wait {:.2} s, page cache {}), \
         {} GPU-repacked and {} other tensors",
        stats.bytes,
        stats.preload_secs,
        stats.read_secs,
        if stats.nocache { "off" } else { "on" },
        stats.gpu_tensors,
        stats.cpu_tensors,
    );
}

/// Load a GGUF checkpoint into memory and log the standard preload stats line.
pub(crate) fn load_gguf_preload(
    input: &crate::utils::gguf_import::PreloadInput,
) -> Result<crate::utils::gguf_import::GgufPreload> {
    let preload = crate::utils::gguf_import::GgufPreload::load(input)?;
    log_gguf_preload_stats(&preload.stats);
    Ok(preload)
}

/// RAII guard pairing [`crate::array::memory::FreeReleasedSources`] with an
/// optional [`crate::utils::gguf_import::GgufPreload`].
///
/// Both [`Self::load`] and [`Self::enter`] carry `#[track_caller]` so
/// `TEST_FREE_RELEASED_SITES` attributes the guard to each family's
/// `persistence.rs` (preserving `every_gguf_loader_enables_free_released_sources`).
pub(crate) struct GgufPreloadGuard {
    _free_released: crate::array::memory::FreeReleasedSources,
    pub(crate) preload: Option<crate::utils::gguf_import::GgufPreload>,
}

impl GgufPreloadGuard {
    /// Enable `FreeReleasedSources` when `input.is_some()` and load the GGUF
    /// preload with standard stats logging. Keep the returned guard alive
    /// through the entire weight-apply + materialization pass.
    #[track_caller]
    pub(crate) fn load(input: Option<&crate::utils::gguf_import::PreloadInput>) -> Result<Self> {
        let _free_released = crate::array::memory::FreeReleasedSources::enable(input.is_some());
        let preload = input.map(load_gguf_preload).transpose()?;
        Ok(Self {
            _free_released,
            preload,
        })
    }

    /// Enable `FreeReleasedSources` around a family-specific preload path
    /// (e.g. Gemma4 PLE sharding or Qwen3.5 CLEF streamed loading).
    #[track_caller]
    pub(crate) fn enter(from_gguf: bool) -> crate::array::memory::FreeReleasedSources {
        crate::array::memory::FreeReleasedSources::enable(from_gguf)
    }
}

/// RAII lease guard over a resolved [`crate::engine::checkpoint_source::CheckpointSource`].
///
/// Releases any acquired GGUF lease on drop unless [`Self::commit`] is called
/// after the model finishes loading (covering early `?` returns and async
/// cancellation automatically).
pub(crate) struct CheckpointLeaseGuard {
    source: crate::engine::checkpoint_source::CheckpointSource,
    committed: bool,
}

impl CheckpointLeaseGuard {
    pub(crate) async fn resolve(
        path: &Path,
        family: crate::utils::gguf::NativeGgufFamily,
    ) -> Result<Self> {
        let source =
            crate::engine::checkpoint_source::CheckpointSource::resolve(path, family).await?;
        Ok(Self {
            source,
            committed: false,
        })
    }

    pub(crate) fn source(&self) -> &crate::engine::checkpoint_source::CheckpointSource {
        &self.source
    }

    /// Commit the load so the GGUF lease stays pinned for the loaded model's
    /// lifetime.
    pub(crate) fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for CheckpointLeaseGuard {
    fn drop(&mut self) {
        if !self.committed {
            self.source.release_lease();
        }
    }
}

/// Inputs for adaptive post-weight-load paged KV pool sizing.
pub(crate) struct PagedPoolSizingSpec<'a> {
    pub family: &'a str,
    pub requested_blocks: u32,
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_size: u32,
    pub block_size: u32,
    pub cache_dtype: mlx_paged_attn::metal::MetalDtype,
    /// Extra non-KV fixed bytes (e.g. Mamba/ShortConv state) counted alongside
    /// sibling registered pools when probing live Metal headroom.
    pub extra_fixed_bytes: u64,
}

/// Outcome of [`size_paged_pool_after_weight_load`].
pub(crate) struct SizedPagedPool<T> {
    pub pool: T,
    pub selected_blocks: u32,
    pub selected_bytes: u64,
    pub guard: crate::cache_limit::PoolCacheLimitGuard,
}

/// Size, atomically reserve, and construct an uncapped paged KV pool after
/// model weights are resident.
///
/// Holds [`crate::cache_limit::pool_growth_lock`] across sizing → CAS
/// reservation (`try_register_pool_if_total_eq`) → `build_pool` allocation so
/// concurrent model loads or pool grows cannot probe stale sibling totals and
/// spend the same Metal headroom twice.
pub(crate) fn size_paged_pool_after_weight_load<T, F>(
    spec: &PagedPoolSizingSpec<'_>,
    build_pool: F,
) -> Result<SizedPagedPool<T>>
where
    F: FnOnce(u32, u64) -> Result<T>,
{
    let _growth_guard = crate::cache_limit::pool_growth_lock()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let coordinator = crate::cache_limit::coordinator();
    let hard_budget = crate::engine::memory_plan::automatic_hard_budget().map_err(|error| {
        Error::from_reason(format!(
            "{} paged cache sizing failed safely; refusing an uncapped pool request: {error}",
            spec.family
        ))
    })?;
    let (selected_blocks, selected_bytes, guard) = {
        let mut reserved = None;
        for _ in 0..8 {
            let sibling = coordinator.registered_pool_bytes();
            let reserved_bytes = sibling.saturating_add(spec.extra_fixed_bytes);
            let sizing = mlx_paged_attn::profile::load_time_pool_sizing(
                spec.requested_blocks,
                spec.num_layers,
                spec.num_kv_heads,
                spec.head_size,
                spec.block_size,
                spec.cache_dtype,
                hard_budget,
                reserved_bytes,
            )
            .map_err(|error| {
                Error::from_reason(format!(
                    "{} adaptive paged cache sizing failed safely; refusing an uncapped pool \
                     request: {error}",
                    spec.family
                ))
            })?;
            if let Some(guard) =
                coordinator.try_register_pool_if_total_eq(sibling, sizing.selected_bytes)
            {
                reserved = Some((sizing.selected_blocks, sizing.selected_bytes, guard));
                break;
            }
        }
        reserved.ok_or_else(|| {
            Error::from_reason(format!(
                "{} adaptive paged cache sizing failed safely; concurrent pool reservation kept \
                 racing",
                spec.family
            ))
        })?
    };
    let pool = build_pool(selected_blocks, selected_bytes)?;
    Ok(SizedPagedPool {
        pool,
        selected_blocks,
        selected_bytes,
        guard,
    })
}

/// Construct a fixed-capacity [`PagedKVCacheAdapter`] backed by a
/// [`mlx_paged_attn::BlockAllocator`] and [`mlx_paged_attn::LayerKVPool`].
pub(crate) fn build_paged_kv_adapter(
    pa_config: mlx_paged_attn::PagedAttentionConfig,
    num_blocks: u32,
    block_size: u32,
    cache_dtype: mlx_paged_attn::metal::MetalDtype,
    family: &str,
) -> Result<crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter> {
    let allocator = std::sync::Arc::new(std::sync::Mutex::new(
        mlx_paged_attn::BlockAllocator::new(num_blocks, num_blocks, block_size),
    ));
    let pool = mlx_paged_attn::LayerKVPool::new(pa_config, num_blocks, num_blocks, cache_dtype)
        .map_err(|error| {
            Error::from_reason(format!("Failed to construct {family} KV pool: {error}"))
        })?;
    crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter::new(
        allocator,
        std::sync::Arc::new(pool),
        block_size,
    )
    .map_err(|error| {
        Error::from_reason(format!(
            "Failed to construct {family} paged adapter: {error}"
        ))
    })
}

/// Process-wide cache-limit guards owned by a loaded model for its lifetime.
pub(crate) struct LoadedModelGuards {
    pub cache_limit: crate::cache_limit::CacheLimitGuard,
    pub pool_cache_limit: Option<crate::cache_limit::PoolCacheLimitGuard>,
}

/// Register deterministic `weight_bytes` with the cache-limit coordinator and
/// keep an already-reserved `existing_pool_guard` (or register `pool_bytes`
/// when non-zero).
pub(crate) fn register_loaded_weights_and_pool(
    weight_bytes: u64,
    pool_bytes: u64,
    existing_pool_guard: Option<crate::cache_limit::PoolCacheLimitGuard>,
) -> LoadedModelGuards {
    let coordinator = crate::cache_limit::coordinator();
    let cache_limit = coordinator.register(weight_bytes);
    let pool_cache_limit = existing_pool_guard
        .or_else(|| (pool_bytes != 0).then(|| coordinator.register_pool(pool_bytes)));
    LoadedModelGuards {
        cache_limit,
        pool_cache_limit,
    }
}

/// Wire a dynamic (grow-on-demand) paged KV adapter so every pool growth
/// updates its registered `PoolCacheLimitGuard` entry.
pub(crate) fn attach_pool_growth_notifier(
    adapter: &mut crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
    guard: &crate::cache_limit::PoolCacheLimitGuard,
) {
    let pool_id = guard.id();
    adapter.set_pool_growth_notifier(Some(std::sync::Arc::new(move |bytes| {
        crate::cache_limit::coordinator().update_pool(pool_id, bytes);
    })));
}

/// Register a dynamic pool's `initial_bytes` and immediately attach its growth
/// notifier to `adapter`.
pub(crate) fn register_dynamic_pool(
    adapter: &mut crate::transformer::paged_kv_cache_adapter::PagedKVCacheAdapter,
    initial_bytes: u64,
) -> crate::cache_limit::PoolCacheLimitGuard {
    let guard = crate::cache_limit::coordinator().register_pool(initial_bytes);
    attach_pool_growth_notifier(adapter, &guard);
    guard
}

/// Spawn a scheduler-driven model thread and await its initialization payload.
pub(crate) async fn spawn_loaded_model_thread<Cmd, State, Init, Meta, LoopBody>(
    exit_error: &str,
    init_fn: Init,
    loop_body: LoopBody,
) -> Result<(crate::model_thread::ModelThread<Cmd>, Meta)>
where
    Cmd: Send + 'static,
    Init: FnOnce() -> Result<(State, Meta)> + Send + 'static,
    Meta: Send + 'static,
    LoopBody: FnMut(
            &mut State,
            &mut tokio::sync::mpsc::UnboundedReceiver<Cmd>,
        ) -> crate::model_thread::LoopControl
        + Send
        + 'static,
{
    let (thread, init_rx) =
        crate::model_thread::ModelThread::spawn_with_scheduler(init_fn, loop_body);
    let meta = init_rx
        .await
        .map_err(|_| Error::from_reason(exit_error))??;
    Ok((thread, meta))
}

/// Register a memory-pressure waker on `thread` if its command sender is open.
pub(crate) fn register_thread_memory_waker<Ext: Send + 'static>(
    model_id: u64,
    thread: &crate::model_thread::ModelThread<crate::engine::model_command::ModelCommand<Ext>>,
) {
    if let Some(sender) = thread.cmd_sender() {
        crate::engine::model_command::register_memory_waker(model_id, &sender);
    }
}

#[cfg(test)]
mod prewarm_tests {
    use super::*;

    fn touch(p: &Path) {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).expect("mkdir");
        }
        fs::write(p, b"").expect("touch");
    }

    // The set of files we warm MUST cover every safetensors location a loader
    // can later mmap — the model dir AND the MTP head layouts (`mtp-drafter/`,
    // `mtp/`, sibling `<name>-mtp/`) plus an explicit non-standard sidecar
    // passed as an `extra_file`. Missing any of these re-opens the cold-mmap
    // GPU-watchdog hole the prewarm exists to close.
    #[test]
    fn collect_safetensors_covers_mtp_sidecar_and_drafter_layouts() {
        let root = std::env::temp_dir().join(format!("prewarm_cover_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model = root.join("my-model");

        let top = model.join("model.safetensors");
        let mtp_subdir = model.join("mtp").join("weights.safetensors");
        let drafter = model.join("mtp-drafter").join("model.safetensors");
        let sibling = root.join("my-model-mtp").join("model.safetensors");
        let custom = model.join("custom").join("mtp-sidecar.safetensors");
        for p in [&top, &mtp_subdir, &drafter, &sibling, &custom] {
            touch(p);
        }
        // A non-existent extra candidate (e.g. an unmatched sidecar name) and a
        // non-safetensors file must both be excluded.
        let absent = model.join("nope.safetensors");
        touch(&model.join("config.json"));

        let found = collect_safetensors(
            &standard_checkpoint_dirs(&model),
            &[custom.clone(), absent.clone()],
        );

        for p in [&top, &mtp_subdir, &drafter, &sibling, &custom] {
            assert!(found.contains(p), "prewarm set missing {}", p.display());
        }
        assert!(!found.contains(&absent), "non-existent extra leaked in");
        assert!(
            !found.iter().any(|p| p.ends_with("config.json")),
            "non-safetensors file leaked in"
        );

        // De-dup: a path reachable both via the dir scan and as an explicit
        // extra appears exactly once.
        let with_dup = collect_safetensors(
            &standard_checkpoint_dirs(&model),
            std::slice::from_ref(&top),
        );
        assert_eq!(
            with_dup.iter().filter(|p| **p == top).count(),
            1,
            "top-level shard duplicated"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn partition_prewarm_files_skips_nocache_shards_above_threshold() {
        let root =
            std::env::temp_dir().join(format!("prewarm_nocache_part_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let tiny = root.join("tiny.safetensors");
        let big = root.join("big.safetensors");
        fs::write(&tiny, vec![0u8; 512]).unwrap();
        fs::write(&big, vec![0u8; 4096]).unwrap();
        let all = vec![tiny.clone(), big.clone()];

        // Disabled (u64::MAX): all files warmed.
        let (warm, skipped) = partition_prewarm_files(&all, u64::MAX);
        assert_eq!(warm, all);
        assert_eq!(skipped, 0);

        // Threshold 1024: big skipped, tiny warmed.
        let (warm, skipped) = partition_prewarm_files(&all, 1024);
        assert_eq!(warm, vec![tiny.clone()]);
        assert_eq!(skipped, 1);

        // Forced (0): all files skipped.
        let (warm, skipped) = partition_prewarm_files(&all, 0);
        assert!(warm.is_empty());
        assert_eq!(skipped, 2);

        let _ = fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod generation_defaults_tests {
    use super::*;

    /// Write a `generation_config.json` with the given body into a fresh temp
    /// dir and return the dir (kept alive by the returned `PathBuf` root).
    fn write_gen_config(body: &str) -> PathBuf {
        let mut root = std::env::temp_dir();
        root.push(format!(
            "mlx_gen_defaults_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&root).expect("create temp dir");
        fs::write(root.join("generation_config.json"), body).expect("write gen config");
        root
    }

    #[test]
    fn missing_file_yields_default() {
        let mut root = std::env::temp_dir();
        root.push(format!("mlx_gen_defaults_missing_{}", std::process::id()));
        // Do NOT create the file.
        let d = parse_generation_defaults(&root);
        assert!(d.temperature.is_none());
        assert!(d.top_k.is_none());
        assert!(d.top_p.is_none());
        assert!(d.min_p.is_none());
        assert!(d.repetition_penalty.is_none());
        assert!(d.eos_token_ids.is_empty());
    }

    #[test]
    fn unparseable_file_yields_default() {
        let root = write_gen_config("{ this is not valid json ");
        let d = parse_generation_defaults(&root);
        assert!(d.temperature.is_none());
        assert!(d.eos_token_ids.is_empty());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn scalar_eos_token_id_becomes_single_vec() {
        let root = write_gen_config(r#"{"eos_token_id": 151645}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.eos_token_ids, vec![151645]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn array_eos_token_id_becomes_vec() {
        let root = write_gen_config(r#"{"eos_token_id": [151645, 151643, 7]}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.eos_token_ids, vec![151645, 151643, 7]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn out_of_range_ints_are_dropped() {
        // top_k above i32::MAX and an eos id above u32::MAX must be DROPPED
        // (try_from), never wrapped via a lossy cast. In-range values survive.
        let root = write_gen_config(r#"{"top_k": 5000000000, "eos_token_id": [5000000000, 42]}"#);
        let d = parse_generation_defaults(&root);
        assert!(
            d.top_k.is_none(),
            "out-of-i32-range top_k dropped, not wrapped"
        );
        assert_eq!(d.eos_token_ids, vec![42], "out-of-u32-range eos id dropped");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn negative_eos_ids_are_filtered() {
        let root = write_gen_config(r#"{"eos_token_id": [-1, 5, -42, 9]}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.eos_token_ids, vec![5, 9]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn sampling_fields_parsed_when_present() {
        let root = write_gen_config(
            r#"{"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.05,
                "repetition_penalty": 1.1, "do_sample": true, "bos_token_id": 1}"#,
        );
        let d = parse_generation_defaults(&root);
        assert_eq!(d.temperature, Some(0.6));
        assert_eq!(d.top_k, Some(20));
        assert_eq!(d.top_p, Some(0.95));
        assert_eq!(d.min_p, Some(0.05));
        assert_eq!(d.repetition_penalty, Some(1.1));
        assert_eq!(d.do_sample, Some(true));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn do_sample_false_is_parsed() {
        let root = write_gen_config(r#"{"do_sample": false, "temperature": 0.7}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.do_sample, Some(false));
        assert_eq!(d.temperature, Some(0.7));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn absent_sampling_field_stays_none() {
        // Only top_p present; the others must stay None.
        let root = write_gen_config(r#"{"top_p": 0.9}"#);
        let d = parse_generation_defaults(&root);
        assert_eq!(d.top_p, Some(0.9));
        assert!(d.temperature.is_none());
        assert!(d.top_k.is_none());
        assert!(d.min_p.is_none());
        assert!(d.repetition_penalty.is_none());
        assert!(d.do_sample.is_none());
        let _ = fs::remove_dir_all(&root);
    }

    /// Pins the Muse-Glimmer-30B checkpoint's declared stop set. Three files in
    /// that checkpoint disagree about eos and only `generation_config.json` is
    /// right, so the fixture below is its verbatim body.
    ///
    /// * `200001` (`<|end_of_text|>`) is the one id all three sources agree on.
    /// * `200008` (`<|eot|>`) is the token the chat template emits to end every
    ///   user-facing turn, yet it appears in NEITHER `tokenizer_config.json`'s
    ///   `eos_token` NOR `config.json`'s `text_config.eos_token_id` — both of
    ///   those give `200001` alone. A loader trusting either trap never stops,
    ///   so every turn runs to `max_tokens`.
    /// * `200007` (`<|eom|>`) ends a MESSAGE, not a turn: it closes the
    ///   reasoning block before the answer within one `generate()` call.
    ///   Admitting it to the stop set would truncate every
    ///   reasoning-then-answer turn down to just the reasoning.
    ///
    /// This pins the parser only. The stop-set WIRING lives in `ChatBackend`
    /// (`session_eos_id` / `extra_eos_ids`) and lands with M1.
    #[test]
    fn muse_glimmer_generation_defaults_declare_both_stops() {
        let root = write_gen_config(
            r#"{"bos_token_id":200000,"eos_token_id":[200001,200008],"pad_token_id":200018,"max_length":131072,"do_sample":false}"#,
        );
        let d = parse_generation_defaults(&root);
        assert!(
            d.eos_token_ids.contains(&200001),
            "<|end_of_text|> (200001) missing: {:?}",
            d.eos_token_ids
        );
        assert!(
            d.eos_token_ids.contains(&200008),
            "<|eot|> (200008) missing — tokenizer_config.json / text_config.eos_token_id trusted instead: {:?}",
            d.eos_token_ids
        );
        assert!(
            !d.eos_token_ids.contains(&200007),
            "<|eom|> (200007) must NOT be a stop — it ends a message, not a turn: {:?}",
            d.eos_token_ids
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn partition_prewarm_files_skips_nocache_shards_above_threshold() {
        let root =
            std::env::temp_dir().join(format!("prewarm_nocache_part_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();

        let tiny = root.join("tiny.safetensors");
        let big = root.join("big.safetensors");
        fs::write(&tiny, vec![0u8; 512]).unwrap();
        fs::write(&big, vec![0u8; 4096]).unwrap();
        let all = vec![tiny.clone(), big.clone()];

        // Disabled (u64::MAX): all files warmed.
        let (warm, skipped) = partition_prewarm_files(&all, u64::MAX);
        assert_eq!(warm, all);
        assert_eq!(skipped, 0);

        // Threshold 1024: big skipped, tiny warmed.
        let (warm, skipped) = partition_prewarm_files(&all, 1024);
        assert_eq!(warm, vec![tiny.clone()]);
        assert_eq!(skipped, 1);

        // Forced (0): all files skipped.
        let (warm, skipped) = partition_prewarm_files(&all, 0);
        assert!(warm.is_empty());
        assert_eq!(skipped, 2);

        let _ = fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod rename_spec_tests {
    use super::*;

    fn dummy() -> MxArray {
        MxArray::from_float32(&[0.0], &[1]).expect("dummy")
    }

    /// `WRAPPER_STRIP_PREFIXES` must strip exactly the same string as the
    /// authoritative `mtp_drafter::strip_wrapper_prefix` chain — the longest-
    /// first ordering exists to keep `model.language_model.model.` from being
    /// eaten by the bare `model.` arm.
    #[test]
    fn wrapper_strip_prefixes_match_mtp_drafter_chain() {
        for key in [
            "model.language_model.model.mtp.fc.weight",
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "language_model.model.embed_tokens.weight",
            "language_model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "lm_head.weight",
        ] {
            let expected = crate::models::mtp_drafter::strip_wrapper_prefix(key);
            let actual = WRAPPER_STRIP_PREFIXES
                .iter()
                .find_map(|p| key.strip_prefix(p))
                .unwrap_or(key);
            assert_eq!(actual, expected, "strip mismatch for '{key}'");
        }
    }

    #[test]
    fn spec_strips_renames_drops_and_preserves_tensor_identity() {
        let spec = RenameSpec {
            raw_rules: &[],
            strip_prefixes: &["model."],
            rules_require_strip: false,
            rules: &[
                KeyRule::DropContains("rotary_emb"),
                KeyRule::RenamePrefix {
                    from: "embed_tokens.",
                    to: "embedding.",
                },
                KeyRule::RenameExact {
                    from: "norm.weight",
                    to: "final_norm.weight",
                },
            ],
            reject_duplicate_keys_as: None,
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        let w = dummy();
        let w_ptr = w.as_raw_ptr();
        params.insert("model.embed_tokens.weight".into(), w);
        params.insert("model.norm.weight".into(), dummy());
        params.insert(
            "model.layers.0.self_attn.rotary_emb.inv_freq".into(),
            dummy(),
        );
        params.insert("untouched.key".into(), dummy());

        let out = apply_rename_spec(params, &spec).expect("apply");
        assert_eq!(out.len(), 3);
        // The spec moves VALUES verbatim — the same MxArray handle, not a copy.
        assert_eq!(out["embedding.weight"].as_raw_ptr(), w_ptr);
        assert!(out.contains_key("final_norm.weight"));
        assert!(out.contains_key("untouched.key"));
    }

    #[test]
    fn raw_rules_are_first_match_and_terminal() {
        let spec = RenameSpec {
            raw_rules: &[
                KeyRule::DropPrefix("model.visual"),
                KeyRule::RenamePrefix {
                    from: "language_model.model.",
                    to: "",
                },
            ],
            strip_prefixes: &["model."],
            rules_require_strip: false,
            rules: &[KeyRule::DropContains("must_not_be_seen")],
            reject_duplicate_keys_as: None,
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("model.visual.patch.weight".into(), dummy());
        params.insert(
            "language_model.model.layers.0.must_not_be_seen.weight".into(),
            dummy(),
        );
        let out = apply_rename_spec(params, &spec).expect("apply");
        // raw Rewrite is terminal: `rules` never saw the renamed key.
        assert!(out.contains_key("layers.0.must_not_be_seen.weight"));
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn rules_require_strip_gates_renames_on_matched_prefix() {
        let spec = RenameSpec {
            raw_rules: &[],
            strip_prefixes: &["model."],
            rules_require_strip: true,
            rules: &[KeyRule::ReplaceIfPrefixed {
                scope: "embed_tokens.",
                from: "embed_tokens",
                to: "embedding",
            }],
            reject_duplicate_keys_as: None,
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("model.embed_tokens.weight".into(), dummy());
        params.insert("embed_tokens.weight".into(), dummy());
        let out = apply_rename_spec(params, &spec).expect("apply");
        assert!(out.contains_key("embedding.weight"));
        // The unprefixed key skipped the rule chain entirely.
        assert!(out.contains_key("embed_tokens.weight"));
    }

    #[test]
    fn keep_if_prefix_short_circuits_later_drops() {
        let spec = RenameSpec {
            raw_rules: &[],
            strip_prefixes: &["model."],
            rules_require_strip: false,
            rules: &[
                KeyRule::KeepIfPrefix("vision_tower."),
                KeyRule::DropContains("input_min"),
            ],
            reject_duplicate_keys_as: None,
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("model.vision_tower.q_proj.input_min".into(), dummy());
        params.insert("model.layers.0.q_proj.input_min".into(), dummy());
        let out = apply_rename_spec(params, &spec).expect("apply");
        assert!(out.contains_key("vision_tower.q_proj.input_min"));
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn duplicate_output_key_errors_when_rejected() {
        let spec = RenameSpec {
            raw_rules: &[],
            strip_prefixes: &["model."],
            rules_require_strip: false,
            rules: &[],
            reject_duplicate_keys_as: Some("Test-Family"),
        };
        let mut params: HashMap<String, MxArray> = HashMap::new();
        params.insert("model.layers.0.weight".into(), dummy());
        params.insert("layers.0.weight".into(), dummy());
        let err = apply_rename_spec(params, &spec)
            .err()
            .expect("duplicate canonical key must error");
        assert!(
            format!("{err}").contains("duplicate canonical tensor 'layers.0.weight'"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn cast_f32_exempts_sym8_scales_and_named_extras() {
        let mut params: HashMap<String, MxArray> = HashMap::new();
        let f32_arr = |n: i64, shape: &[i64]| {
            MxArray::from_float32(&vec![0.5f32; n as usize], shape).unwrap()
        };
        params.insert(
            "layers.0.q_proj.weight".into(),
            f32_arr(8, &[2, 4]).astype(DType::Int8).unwrap(),
        );
        params.insert("layers.0.q_proj.scales".into(), f32_arr(2, &[2]));
        params.insert("layers.0.expert_bias".into(), f32_arr(2, &[2]));
        params.insert("norm.weight".into(), f32_arr(4, &[4]));

        cast_f32_tensors_to_bf16(&mut params, |k| k.ends_with(".expert_bias"));

        let dt = |k: &str| params[k].dtype().unwrap();
        assert_eq!(dt("layers.0.q_proj.scales"), DType::Float32);
        assert_eq!(dt("layers.0.expert_bias"), DType::Float32);
        assert_eq!(dt("norm.weight"), DType::BFloat16);
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use super::*;
    use crate::engine::checkpoint_source::CheckpointSource;
    use crate::utils::gguf::{GgufMetaValue, GgufTensorType, NativeGgufFamily};
    use crate::utils::gguf_import::{GgufPreload, gate::manifest};
    use crate::utils::gguf_test_fixtures::{
        ImportFixture, ImportFixtureFamily, build_minimal_gguf, convert_import_fixture,
        fixture_bytes, fixture_payload,
    };

    fn write_gguf(
        path: &Path,
        arch: &[(&str, GgufMetaValue)],
        tensors: &[(&str, &[u64], GgufTensorType)],
    ) {
        let data: Vec<Vec<u8>> = tensors
            .iter()
            .enumerate()
            .map(|(i, (_, dims, ty))| {
                let elements = dims.iter().product::<u64>() as usize;
                let seed = 700 + i as u64;
                if *ty != GgufTensorType::Q4_1 {
                    return fixture_payload(*ty, elements, seed);
                }
                let mut data = fixture_bytes(seed, elements / 32 * 20);
                for block in data.as_chunks_mut::<20>().0 {
                    block[..2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
                    block[2..4]
                        .copy_from_slice(&half::f16::from_f32(-0.05).to_bits().to_le_bytes());
                }
                data
            })
            .collect();
        let descriptors: Vec<(&str, &[u64], GgufTensorType, &[u8])> = tensors
            .iter()
            .zip(&data)
            .map(|((name, dims, ty), bytes)| (*name, *dims, *ty, bytes.as_slice()))
            .collect();
        fs::write(path, build_minimal_gguf(arch, &descriptors)).unwrap();
    }

    /// Gemma main imported from Q4_0 (zero point 8, the config's top-level
    /// default) beside an mmproj whose Q4_1 tensor stores its own biases. A
    /// secondary output cannot carry a symmetric type, so this is the pairing
    /// in which the derived-bias order is observable.
    fn q4_0_main_q4_1_mmproj(dir: &Path) -> ImportFixture {
        use GgufTensorType::*;
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"gemma4_unified","text_config":{"num_hidden_layers":0},"vision_config":{}}"#,
        )
        .unwrap();
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        let main = dir.join("gemma-q4_0.gguf");
        write_gguf(
            &main,
            &[(
                "general.architecture",
                GgufMetaValue::String("gemma4".into()),
            )],
            &[
                ("token_embd.weight", &[256, 64], Q6K),
                ("output.weight", &[256, 64], Q4_0),
                ("blk.0.attn_norm.weight", &[256], F32),
                ("blk.0.ffn_up.weight", &[256, 64], Q4_0),
                ("blk.0.ffn_down.weight", &[256, 64], Q4_0),
                ("blk.0.attn_q.weight", &[256, 32], Q4_0),
            ],
        );
        let companion = dir.join("mmproj-gemma.gguf");
        write_gguf(
            &companion,
            &[
                ("general.architecture", GgufMetaValue::String("clip".into())),
                (
                    "clip.vision.projector_type",
                    GgufMetaValue::String("gemma4uv".into()),
                ),
            ],
            &[("mm.input_projection.weight", &[64, 32], Q4_1)],
        );
        ImportFixture {
            name: "gemma-q4_0-q4_1-mmproj",
            family: ImportFixtureFamily::Gemma4,
            main,
            companion: Some(companion),
        }
    }

    #[tokio::test]
    async fn load_checkpoint_preload_equals_dir_load() {
        if !crate::test_support::in_own_process(
            "engine::persistence::checkpoint_tests::load_checkpoint_preload_equals_dir_load",
        ) {
            return;
        }
        let work = std::env::temp_dir().join(format!("mlx-load-ckpt-{}", uuid::Uuid::new_v4()));
        let fx = q4_0_main_q4_1_mmproj(&work.join("src"));

        let converted = convert_import_fixture(&fx, &work.join("converted")).await;
        let want = manifest(&load_all_safetensors(&converted, true).unwrap());

        let source = CheckpointSource::resolve_in(
            &fx.main,
            NativeGgufFamily::Gemma4,
            Some(&work.join("cache")),
        )
        .await
        .unwrap();
        let CheckpointSource::Gguf(ckpt) = &source else {
            panic!("the GGUF resolved to a plain directory");
        };
        ckpt.check_asset_config().unwrap();
        let mut preload = GgufPreload::load(&ckpt.preload_input(true)).unwrap();
        let loaded = load_checkpoint(&ckpt.asset_dir, true, Some(&mut preload));
        assert!(
            loaded.is_ok(),
            "load_checkpoint refused the pair: {}",
            loaded
                .as_ref()
                .err()
                .map(|e| e.reason.as_str())
                .unwrap_or_default()
        );
        let got = manifest(&loaded.unwrap());
        assert!(preload.companion.is_empty(), "companion left behind");

        for key in [
            "model.layers.0.mlp.up_proj.biases",
            "model.embed_vision.embedding_projection.biases",
        ] {
            assert!(
                want.contains_key(key),
                "dir load has no {key}: {:?}",
                want.keys()
            );
        }
        assert_eq!(
            got.keys().collect::<Vec<_>>(),
            want.keys().collect::<Vec<_>>(),
            "tensor names"
        );
        for (name, want) in &want {
            assert_eq!(&got[name], want, "tensor {name}");
        }
        source.release_lease();
        fs::remove_dir_all(&work).ok();
    }
}
