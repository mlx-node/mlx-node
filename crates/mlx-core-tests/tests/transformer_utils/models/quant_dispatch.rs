use std::collections::HashMap;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::quant_dispatch::test_hooks::{
    SYM8_GROUP_SIZE_SENTINEL, build_qsl, compute_moe_gate_default,
    load_embedding_quantized_or_bf16, mode_to_str, parse_bits,
};
use mlx_core::models::quant_dispatch::*;
use mlx_core::models::quantized_linear::{GATE_QUANT_BITS, GATE_QUANT_GROUP_SIZE};
use mlx_core::nn::Embedding;
use napi::bindgen_prelude::Result;
use serde_json::Value;

#[test]
fn plain_fp8_residency_counts_each_retained_array_once() {
    let reconstructed = MxArray::from_float32(&[0.0; 6], &[2, 3])
        .expect("fixture")
        .astype(DType::BFloat16)
        .expect("bf16 fixture");
    let alias = reconstructed.clone();
    let mut residency = PlainFp8Residency::default();

    residency.track(None);
    residency.track(Some(&reconstructed));
    residency.track(Some(&alias));

    assert_eq!(
        residency.arrays().count(),
        1,
        "aliases must be de-duplicated"
    );
    assert_eq!(residency.nbytes(), reconstructed.nbytes() as u64);
    assert_eq!(
        residency.arrays().next().unwrap().as_raw_ptr(),
        reconstructed.as_raw_ptr(),
        "the collector must retain the exact model-owned handle"
    );
}

/// `normalize_per_layer_key` delegates to the authoritative longest-first
/// `strip_wrapper_prefix`, so per-layer override keys collapse to the same
/// bare key at EVERY wrapper depth. The triple-wrap case is the regression:
/// a prior hand-rolled chain omitted the longest
/// `model.language_model.model.` variant → stripped only
/// `model.language_model.`, leaving `model.layers.*`.
#[test]
fn normalize_per_layer_key_strips_all_wrapper_depths() {
    let bare = "layers.0.self_attn.q_proj";
    // Triple-wrap regression: was `model.layers.0...` before the fix.
    assert_eq!(
        normalize_per_layer_key("model.language_model.model.layers.0.self_attn.q_proj"),
        bare
    );
    // Double-wrap.
    assert_eq!(
        normalize_per_layer_key("model.language_model.layers.0.self_attn.q_proj"),
        bare
    );
    // `model.`-only.
    assert_eq!(
        normalize_per_layer_key("model.layers.0.self_attn.q_proj"),
        bare
    );
    // Already-bare.
    assert_eq!(normalize_per_layer_key("layers.0.self_attn.q_proj"), bare);
}

/// The per-layer parse lifts an optional `"input_amax"` (the calibrated
/// FP8 activation scale) off each tensor's quantization override — present
/// → `Some`, absent → `None`. Keys are stored under the normalized bare
/// form, so we look them up through `normalize_per_layer_key`.
#[test]
fn parse_quant_block_reads_input_amax() {
    let cfg = serde_json::json!({
        "mode": "affine",
        "language_model.model.layers.0.self_attn.q_proj": {"bits":8,"group_size":32,"mode":"mxfp8","input_amax":37.5},
        "language_model.model.layers.0.self_attn.k_proj": {"bits":8,"group_size":32,"mode":"mxfp8"}
    });
    let (_mode, per_layer) = parse_quant_block(Some(&cfg), 64).unwrap();
    let q = normalize_per_layer_key("language_model.model.layers.0.self_attn.q_proj");
    let k = normalize_per_layer_key("language_model.model.layers.0.self_attn.k_proj");
    assert_eq!(per_layer[&q].input_amax, Some(37.5));
    assert_eq!(per_layer[&k].input_amax, None);
}

#[test]
fn parse_mode_str_recognises_nvfp4() {
    assert_eq!(parse_mode_str(Some("nvfp4")), Some(PerLayerMode::Nvfp4));
    assert_eq!(
        parse_mode_str(Some("fp8_e4m3")),
        Some(PerLayerMode::Fp8E4m3)
    );
    assert_eq!(parse_mode_str(Some("mxfp4")), Some(PerLayerMode::Mxfp4));
    assert_eq!(parse_mode_str(Some("mxfp8")), Some(PerLayerMode::Mxfp8));
    assert_eq!(parse_mode_str(Some("affine")), Some(PerLayerMode::Affine));
    assert_eq!(parse_mode_str(Some("sym8")), Some(PerLayerMode::Sym8));
    assert_eq!(parse_mode_str(Some("bogus")), None);
    assert_eq!(parse_mode_str(None), None);
}

/// `mode_to_str` is the exact inverse of `parse_mode_str`. Nothing else
/// pins the two tables together, so a mode added to one and not the other
/// (or spelled differently) would only surface as a checkpoint that writes
/// a string it cannot read back. Enumerating every variant also makes a new
/// `PerLayerMode` a compile error here rather than a silent gap.
#[test]
fn mode_to_str_round_trips_through_parse_mode_str() {
    for mode in [
        PerLayerMode::Affine,
        PerLayerMode::Mxfp8,
        PerLayerMode::Mxfp4,
        PerLayerMode::Nvfp4,
        PerLayerMode::Fp8E4m3,
        PerLayerMode::Sym8,
        PerLayerMode::Q6K,
        PerLayerMode::Q4K,
        PerLayerMode::Q5K,
        PerLayerMode::Q2K,
        PerLayerMode::Q3K,
        PerLayerMode::IQ4NL,
        PerLayerMode::IQ4XS,
        PerLayerMode::IQ3S,
        PerLayerMode::IQ2XXS,
        PerLayerMode::IQ2XS,
        PerLayerMode::IQ2S,
        PerLayerMode::IQ3XXS,
        PerLayerMode::IQ1S,
        PerLayerMode::IQ1M,
    ] {
        let encoded = mode_to_str(mode);
        assert_eq!(
            parse_mode_str(Some(encoded)),
            Some(mode),
            "mode {mode:?} encodes to '{encoded}' which parse_mode_str does not decode back"
        );
    }
}

/// The K-quant mode table is the single mirror of the MLX FFI contract
/// (`params_from_mode` / `validate_mode_with_type` in `mlx_kquant.cpp` and
/// the per-mode traits of `kquant_mode.h`), consumed by
/// `resolve_kquant_group`, the Tiled64 layout and gemma4's packed-embedding
/// arm. Pin every field, that it returns `None` for every non-K-quant
/// mode, and that its mode string agrees with `mode_to_str`.
#[test]
fn kquant_mode_params_pins_the_ffi_contract() {
    use KQuantKind::*;
    // (mode, bits, group_size, super_ratio, scale bytes per group, scales dtype, kind,
    //  scale_shift): kquant_mode.h's instantiation table (kquant.metal) and
    // kquant::scale_bytes_per_group / scale_shift in mlx_kquant.h.
    let table = [
        (
            PerLayerMode::Q6K,
            "q6k",
            6,
            16,
            16,
            1,
            DType::Int8,
            Linear,
            0,
        ),
        (
            PerLayerMode::Q4K,
            "q4k",
            4,
            32,
            8,
            2,
            DType::Uint8,
            Linear,
            0,
        ),
        (
            PerLayerMode::Q5K,
            "q5k",
            5,
            32,
            8,
            2,
            DType::Uint8,
            Linear,
            0,
        ),
        (
            PerLayerMode::Q2K,
            "q2k",
            2,
            16,
            16,
            2,
            DType::Uint8,
            Linear,
            0,
        ),
        (
            PerLayerMode::Q3K,
            "q3k",
            3,
            16,
            16,
            1,
            DType::Int8,
            Linear,
            0,
        ),
        (
            PerLayerMode::IQ4NL,
            "iq4nl",
            4,
            32,
            1,
            1,
            DType::Int8,
            Codebook,
            0,
        ),
        (
            PerLayerMode::IQ4XS,
            "iq4xs",
            4,
            32,
            8,
            1,
            DType::Int8,
            Codebook,
            0,
        ),
        (
            PerLayerMode::IQ3S,
            "iq3s",
            3,
            32,
            8,
            2,
            DType::Uint8,
            Grid,
            0,
        ),
        (
            PerLayerMode::IQ2XXS,
            "iq2xxs",
            1,
            32,
            8,
            4,
            DType::Uint8,
            Grid,
            -3,
        ),
        (
            PerLayerMode::IQ2XS,
            "iq2xs",
            2,
            32,
            8,
            1,
            DType::Uint8,
            Grid,
            -3,
        ),
        (
            PerLayerMode::IQ2S,
            "iq2s",
            2,
            32,
            8,
            2,
            DType::Uint8,
            Grid,
            -3,
        ),
        (
            PerLayerMode::IQ3XXS,
            "iq3xxs",
            2,
            32,
            8,
            4,
            DType::Uint8,
            Grid,
            -2,
        ),
        (
            PerLayerMode::IQ1S,
            "iq1s",
            1,
            32,
            8,
            2,
            DType::Uint8,
            Grid,
            -3,
        ),
        (
            PerLayerMode::IQ1M,
            "iq1m",
            1,
            32,
            8,
            3,
            DType::Uint8,
            Grid,
            -3,
        ),
    ];
    for (mode, mode_str, bits, group_size, super_ratio, per_group, scales_dtype, kind, shift) in
        table
    {
        let kq = kquant_mode_params(mode).unwrap_or_else(|| panic!("{mode:?} is a K-quant"));
        assert_eq!(kq.mode_str, mode_str);
        assert_eq!(
            kq.mode_str,
            mode_to_str(mode),
            "FFI mode string vs mode_to_str"
        );
        assert_eq!(kq.bits, bits, "{mode:?} bits");
        assert_eq!(kq.group_size, group_size, "{mode:?} group_size");
        assert_eq!(kq.super_ratio, super_ratio, "{mode:?} super_ratio");
        assert_eq!(
            kq.scale_bytes_per_group, per_group,
            "{mode:?} scale bytes per group"
        );
        assert_eq!(kq.scales_dtype, scales_dtype, "{mode:?} scales dtype");
        assert_eq!(kq.biases_dtype, DType::Float16, "{mode:?} biases dtype");
        assert_eq!(kq.kind, kind, "{mode:?} kind");
        assert_eq!(kq.scale_shift, shift, "{mode:?} scale shift");
        // `.biases`: (d, dmin) for the has_min modes, d alone otherwise.
        let has_min = per_group == 2 && kind == Linear;
        assert_eq!(
            kq.bias_entries_per_super_block,
            if has_min { 2 } else { 1 },
            "{mode:?} bias entries per super-block"
        );
        if kind == Grid {
            // The grid formats keep ggml's bytes per 256 values (IQ1_M +2
            // for the explicit f16 d, IQ3_S +4 for its whole-byte scale
            // nibbles), as gguf_kquant.rs lays them out.
            let bytes = kq.bits * 32 + 8 * kq.scale_bytes_per_group + 2;
            let ggml = match mode {
                PerLayerMode::IQ2XXS => 66,
                PerLayerMode::IQ2XS => 74,
                PerLayerMode::IQ2S => 82,
                PerLayerMode::IQ3XXS => 98,
                PerLayerMode::IQ1S => 50,
                // ggml's 110 + 4: the scale nibbles stored one per byte.
                PerLayerMode::IQ3S => 110 + 4,
                _ => 56 + 2,
            };
            assert_eq!(bytes, ggml, "{mode:?} bytes per super-block");
        }
        // A super-block is 256 values (IQ4_NL: its 32-value block).
        let block = if mode == PerLayerMode::IQ4NL { 32 } else { 256 };
        assert_eq!(
            kq.group_size * kq.super_ratio,
            block,
            "{mode:?} super-block"
        );
        assert_eq!(
            kq.scale_bytes_per_super_block(),
            super_ratio * per_group,
            "{mode:?} Tiled64 companion stride"
        );
        assert_eq!(
            kq.scale_entries_per_super_block(),
            kq.scale_bytes_per_super_block(),
            "{mode:?} byte companions"
        );
        assert!(is_kquant_mode(mode));
    }
    // The MLX affine contracts (mlx_kquant.h Mode::A4G64 / A8G64): bfloat16
    // scale and bias per group, so `.scales` is 2 bytes per group and
    // `.biases` super_ratio entries per super-block.
    for (bits, group_size) in KQUANT_AFFINE_MODES {
        let kq = kquant_affine_mode_params(bits, group_size).unwrap();
        assert_eq!(kq.mode_str, format!("a{bits}g{group_size}"));
        assert_eq!((kq.bits, kq.group_size), (bits, group_size));
        assert_eq!(kq.super_ratio * group_size, 256);
        assert_eq!(kq.scale_bytes_per_group, 2);
        assert_eq!(kq.bias_entries_per_super_block, kq.super_ratio);
        assert_eq!(kq.scales_dtype, DType::BFloat16);
        assert_eq!(kq.biases_dtype, DType::BFloat16);
        assert_eq!(kq.kind, Affine);
        assert_eq!(kq.scale_shift, 0);
        assert_eq!(kq.scale_entries_per_super_block(), kq.super_ratio);
    }
    assert!(kquant_affine_mode_params(4, 128).is_none());
    assert!(kquant_affine_mode_params(4, 32).is_none());
    assert!(kquant_affine_mode_params(8, 32).is_none());
    assert!(kquant_affine_mode_params(6, 64).is_none());
}

/// The generic loaders tile an affine linear only from `[6144, 1536]` up;
/// the shapes below are the Gemma-4-E2B and Qwen3.5-4B projections.
#[test]
fn affine_tiled_shape_rule() {
    for (n, k) in [
        (6144, 1536),
        (8960, 1536),
        (12288, 1536),
        (9216, 2560),
        (12288, 2560),
    ] {
        assert!(kquant_affine_tiled_shape(n, k), "[{n}, {k}] tiles");
    }
    for (n, k) in [
        (1536, 6144),
        (2048, 1536),
        (256, 1536),
        (1536, 256),
        (2560, 9216),
        (4096, 2560),
        (4096, 4096),
        (6144, 1280),
        (6144, 1500),
        (6143, 1536),
    ] {
        assert!(
            !kquant_affine_tiled_shape(n, k),
            "[{n}, {k}] stays row-major"
        );
    }
    assert!(
        kquant_tileable(4096, 2560),
        "below the rule but tileable: the draft still tiles it"
    );
    assert!(is_kquant_affine_mode_str("a4g64") && is_kquant_affine_mode_str("a8g64"));
    assert!(!is_kquant_affine_mode_str("affine") && !is_kquant_affine_mode_str("q4k"));
    assert!(
        !is_kquant_affine_mode_str("a4g64@t64"),
        "takes the base, not the tagged mode"
    );
    for mode in [
        PerLayerMode::Affine,
        PerLayerMode::Mxfp8,
        PerLayerMode::Mxfp4,
        PerLayerMode::Nvfp4,
        PerLayerMode::Fp8E4m3,
        PerLayerMode::Sym8,
    ] {
        assert!(
            kquant_mode_params(mode).is_none(),
            "non-K-quant mode {mode:?} must have no K-quant FFI parameters"
        );
        assert!(!is_kquant_mode(mode));
    }
}

#[test]
fn parse_plain_fp8_override_uses_no_group_sentinel() {
    let cfg = serde_json::json!({
        "mode": "nvfp4",
        "language_model.model.layers.0.self_attn.q_proj": {
            "bits": 8,
            "group_size": null,
            "mode": "fp8_e4m3"
        }
    });
    let (top, per_layer) = parse_quant_block(Some(&cfg), 16).unwrap();
    assert_eq!(top, Some(PerLayerMode::Nvfp4));
    let q = &per_layer["layers.0.self_attn.q_proj"];
    assert_eq!(q.mode, PerLayerMode::Fp8E4m3);
    assert_eq!(q.bits, mlx_core::quant::fp8_weight::FP8_E4M3_BITS);
    assert_eq!(
        q.group_size,
        mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE
    );
}

#[test]
fn plain_fp8_storage_guard_distinguishes_float_scales_from_mxfp8() {
    let weight = MxArray::from_uint8(&[0; 8], &[2, 4]).unwrap();
    let mx_scales = MxArray::from_uint8(&[127, 127], &[2, 1]).unwrap();
    let mx_params = HashMap::from([
        ("proj.weight".to_string(), weight.clone()),
        ("proj.scales".to_string(), mx_scales),
    ]);
    ensure_plain_fp8_storage_resolves_fp8_e4m3(&mx_params, "proj", PerLayerMode::Mxfp8, "test")
        .expect("Uint8 weight + Uint8 scales is MXFP storage, not plain FP8");

    let fp8_params = HashMap::from([
        ("proj.weight".to_string(), weight),
        (
            "proj.scales".to_string(),
            MxArray::from_float32(&[1.0, 1.0], &[2, 1])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap(),
        ),
    ]);
    assert!(
        ensure_plain_fp8_storage_resolves_fp8_e4m3(
            &fp8_params,
            "proj",
            PerLayerMode::Nvfp4,
            "test",
        )
        .is_err(),
        "plain FP8 storage with stale NVFP4 metadata must fail loud"
    );
    ensure_plain_fp8_storage_resolves_fp8_e4m3(&fp8_params, "proj", PerLayerMode::Fp8E4m3, "test")
        .expect("plain FP8 storage with fp8_e4m3 metadata must pass");
}

#[test]
fn absent_modes_keep_legacy_fallback_but_explicit_unknown_modes_reject() {
    let legacy = serde_json::json!({
        "bits": 8,
        "group_size": 32,
        "language_model.model.layers.0.self_attn.q_proj": {
            "bits": 4,
            "group_size": 64
        }
    });
    let (bits, group_size, top, per_layer) = parse_quant_settings(Some(&legacy), 4, 64).unwrap();
    assert_eq!((bits, group_size), (8, 32));
    assert_eq!(top, None, "missing top-level mode keeps legacy inference");
    assert_eq!(
        resolve_default_mode(top, /* is_mxfp8 */ true),
        PerLayerMode::Mxfp8,
        "legacy Uint8-scale heuristic remains available only when mode is absent"
    );
    assert_eq!(
        per_layer["layers.0.self_attn.q_proj"].mode,
        PerLayerMode::Affine,
        "legacy per-layer records without mode remain affine"
    );

    for typo in ["nvpf4", "fp8_e4m", "definitely_unknown"] {
        let top_typo = serde_json::json!({
            "bits": 4,
            "group_size": 16,
            "mode": typo
        });
        let err = parse_quant_settings(Some(&top_typo), 4, 64).unwrap_err();
        let message = err.reason.to_string();
        assert!(message.contains(typo), "error must name typo: {message}");
        assert!(
            message.contains("top-level"),
            "error must name scope: {message}"
        );

        let layer_typo = serde_json::json!({
            "bits": 4,
            "group_size": 16,
            "mode": "nvfp4",
            "language_model.model.layers.0.self_attn.q_proj": {
                "bits": 8,
                "group_size": null,
                "mode": typo
            }
        });
        let err = parse_quant_settings(Some(&layer_typo), 4, 64).unwrap_err();
        let message = err.reason.to_string();
        assert!(message.contains(typo), "error must name typo: {message}");
        assert!(
            message.contains("per-layer"),
            "error must name scope: {message}"
        );
    }

    let non_string = serde_json::json!({"bits": 4, "group_size": 16, "mode": 7});
    assert!(parse_quant_settings(Some(&non_string), 4, 64).is_err());
}

#[test]
fn malformed_mixed_quant_metadata_cannot_fall_through_to_mxfp8_heuristic() {
    let non_object = serde_json::json!("mxfp4");
    let err = parse_quant_settings(Some(&non_object), 4, 64).unwrap_err();
    assert!(
        err.reason
            .contains("expected quantization block to be an object")
    );

    let missing_bits = serde_json::json!({
        "bits": 8,
        "group_size": 32,
        "mode": "mxfp8",
        "language_model.model.layers.0.mlp.gate_proj": {
            "mode": "mxfp4",
            "group_size": 32
        }
    });
    let err = parse_quant_settings(Some(&missing_bits), 4, 64).unwrap_err();
    let message = err.reason.to_string();
    assert!(message.contains("gate_proj"), "{message}");
    assert!(message.contains("bits"), "{message}");

    let path_scalar = serde_json::json!({
        "bits": 8,
        "group_size": 32,
        "mode": "mxfp8",
        "language_model.model.layers.0.mlp.gate_proj": "mxfp4"
    });
    assert!(parse_quant_settings(Some(&path_scalar), 4, 64).is_err());

    // This is exactly the dangerous fallback malformed metadata used to
    // reach: Uint8 scales make the legacy heuristic choose MXFP8, which
    // would misdecode a skipped MXFP4 override. The parser errors above,
    // so callers never get this default.
    assert_eq!(
        resolve_default_mode(None, /* is_mxfp8_checkpoint */ true),
        PerLayerMode::Mxfp8
    );
}

#[test]
fn quantization_alias_selector_rejects_null_shadow_and_divergent_duplicates() {
    let valid = serde_json::json!({"mode":"mxfp4", "bits":4, "group_size":32});
    let null_shadow = serde_json::json!({
        "quantization": null,
        "quantization_config": valid.clone()
    });
    let err = select_quantization_block(&null_shadow).unwrap_err();
    assert!(err.reason.contains("quantization"), "{}", err.reason);
    assert!(err.reason.contains("expected an object"), "{}", err.reason);

    let divergent = serde_json::json!({
        "quantization": valid.clone(),
        "quantization_config": {"mode":"mxfp8", "bits":8, "group_size":32}
    });
    let err = select_quantization_block(&divergent).unwrap_err();
    assert!(err.reason.contains("Conflicting"), "{}", err.reason);

    let equal = serde_json::json!({
        "quantization": valid.clone(),
        "quantization_config": valid.clone()
    });
    assert_eq!(select_quantization_block(&equal).unwrap(), Some(&valid));

    let legacy_only = serde_json::json!({"quantization_config": valid.clone()});
    assert_eq!(
        select_quantization_block(&legacy_only).unwrap(),
        legacy_only.get("quantization_config")
    );
}

#[test]
fn present_numeric_fields_validate_types_ranges_and_mode_constants() {
    for malformed in [
        serde_json::json!({"mode":"affine", "bits":"4", "group_size":64}),
        serde_json::json!({"mode":"affine", "bits":7, "group_size":64}),
        serde_json::json!({"mode":"affine", "bits":4, "group_size":0}),
        serde_json::json!({"mode":"mxfp4", "bits":8, "group_size":32}),
        serde_json::json!({"mode":"mxfp8", "bits":8, "group_size":64}),
        serde_json::json!({"mode":"nvfp4", "bits":4, "group_size":32}),
        serde_json::json!({"mode":"fp8_e4m3", "bits":8, "group_size":32}),
        serde_json::json!({"mode":"sym8", "bits":8, "group_size":64}),
        serde_json::json!({"mode":"affine", "bits":2147483648_i64, "group_size":64}),
    ] {
        assert!(
            parse_quant_settings(Some(&malformed), 4, 64).is_err(),
            "malformed metadata must reject: {malformed}"
        );
    }

    let valid_ungrouped = serde_json::json!({
        "mode": "sym8",
        "bits": 8,
        "group_size": null,
        "layers.0.self_attn.q_proj": {
            "mode": "fp8_e4m3",
            "bits": 8,
            "group_size": null
        },
        "unrelated_metadata": {"producer": "legacy-tool"}
    });
    let (bits, group_size, mode, per_layer) =
        parse_quant_settings(Some(&valid_ungrouped), 4, 64).unwrap();
    assert_eq!(bits, 8);
    assert_eq!(group_size, SYM8_GROUP_SIZE_SENTINEL);
    assert_eq!(mode, Some(PerLayerMode::Sym8));
    assert_eq!(
        per_layer["layers.0.self_attn.q_proj"].group_size,
        mlx_core::quant::fp8_weight::FP8_E4M3_GROUP_SIZE
    );
    assert_eq!(per_layer.len(), 1, "unrelated nested metadata is ignored");
}

#[test]
fn affine_override_cannot_inherit_non_affine_group_or_ungrouped_sentinel() {
    for raw in [
        serde_json::json!({
            "mode": "nvfp4",
            "bits": 4,
            "group_size": 16,
            "layers.0.mlp.gate_proj": {"mode":"affine", "bits":4}
        }),
        serde_json::json!({
            "mode": "sym8",
            "bits": 8,
            "group_size": null,
            "layers.0.mlp.gate_proj": {"mode":"affine", "bits":4}
        }),
    ] {
        let err = parse_quant_settings(Some(&raw), 4, 64).unwrap_err();
        let message = err.reason.to_string();
        assert!(message.contains("gate_proj"), "{message}");
        assert!(message.contains("group_size"), "{message}");
    }

    let explicit = serde_json::json!({
        "mode": "nvfp4",
        "bits": 4,
        "group_size": 16,
        "layers.0.mlp.gate_proj": {
            "mode":"affine", "bits":4, "group_size":64
        }
    });
    let (_, _, _, overrides) = parse_quant_settings(Some(&explicit), 4, 64).unwrap();
    assert_eq!(overrides["layers.0.mlp.gate_proj"].group_size, 64);
}

/// `input_amax` is admitted on exactly mxfp8 8/32 and affine 8/32, rejected
/// everywhere else. The affine arm is load-bearing: nemotron_h's converter
/// emits it for the mamba `mixer.{in,out}_proj`.
#[test]
fn input_amax_requires_positive_finite_f32_on_a_static_fp8_override() {
    let valid = serde_json::json!({
        "mode": "mxfp8",
        "bits": 8,
        "group_size": 32,
        "layers.0.self_attn.q_proj": {
            "mode": "mxfp8",
            "bits": 8,
            "group_size": 32,
            "input_amax": 12.5
        }
    });
    let (_, _, _, overrides) = parse_quant_settings(Some(&valid), 4, 64).unwrap();
    assert_eq!(
        overrides["layers.0.self_attn.q_proj"].input_amax,
        Some(12.5)
    );

    for bad in [
        serde_json::json!(0.0),
        serde_json::json!(-1.0),
        serde_json::json!("12.5"),
        serde_json::json!(1.0e300),
    ] {
        let raw = serde_json::json!({
            "mode": "mxfp8",
            "bits": 8,
            "group_size": 32,
            "layers.0.self_attn.q_proj": {
                "mode": "mxfp8",
                "bits": 8,
                "group_size": 32,
                "input_amax": bad
            }
        });
        assert!(parse_quant_settings(Some(&raw), 4, 64).is_err());
    }

    // affine 8/32 — nemotron_h's mamba projections: admitted.
    let affine_8_32 = serde_json::json!({
        "mode": "affine",
        "bits": 8,
        "group_size": 32,
        "layers.0.mixer.in_proj": {
            "mode": "affine",
            "bits": 8,
            "group_size": 32,
            "input_amax": 6.25
        }
    });
    let (_, _, _, affine_overrides) = parse_quant_settings(Some(&affine_8_32), 4, 64).unwrap();
    assert_eq!(
        affine_overrides["layers.0.mixer.in_proj"].input_amax,
        Some(6.25),
        "affine 8/32 is a static-FP8 weight shape and must carry its amax"
    );

    // Right mode, wrong group size: 8/64 is still rejected.
    let affine_8_64 = serde_json::json!({
        "mode": "affine",
        "bits": 8,
        "group_size": 64,
        "layers.0.mixer.in_proj": {
            "mode": "affine",
            "bits": 8,
            "group_size": 64,
            "input_amax": 1.0
        }
    });
    assert!(parse_quant_settings(Some(&affine_8_64), 4, 64).is_err());

    let wrong_mode = serde_json::json!({
        "mode": "affine",
        "bits": 4,
        "group_size": 64,
        "layers.0.mlp.gate_proj": {
            "mode": "affine",
            "bits": 4,
            "group_size": 64,
            "input_amax": 1.0
        }
    });
    assert!(parse_quant_settings(Some(&wrong_mode), 4, 64).is_err());

    // nvfp4 is not a static-FP8 shape; reject it too.
    let nvfp4_amax = serde_json::json!({
        "mode": "nvfp4",
        "bits": 4,
        "group_size": 16,
        "layers.0.self_attn.q_proj": {
            "mode": "nvfp4",
            "bits": 4,
            "group_size": 16,
            "input_amax": 1.0
        }
    });
    assert!(parse_quant_settings(Some(&nvfp4_amax), 4, 64).is_err());

    let top_level = serde_json::json!({
        "mode": "mxfp8",
        "bits": 8,
        "group_size": 32,
        "input_amax": 1.0
    });
    assert!(parse_quant_settings(Some(&top_level), 4, 64).is_err());
}

/// Gemma4 and LFM2 both consume quantization metadata through the
/// disk-backed helper. Preserve the same fail-closed behavior there (for
/// both modern and legacy config aliases), instead of only exercising the
/// in-memory Qwen parser above.
#[test]
fn disk_backed_gemma_lfm_quant_settings_reject_explicit_unknown_modes() {
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    for (alias, typo) in [
        ("quantization", "nvpf4"),
        ("quantization_config", "fp8_e4m"),
    ] {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mlx_quant_dispatch_unknown_mode_{}_{}",
            std::process::id(),
            id
        ));
        std::fs::create_dir_all(&dir).expect("create quant settings temp directory");
        let raw = serde_json::json!({
            alias: {
                "bits": 4,
                "group_size": 16,
                "mode": typo
            }
        });
        std::fs::write(
            dir.join("config.json"),
            serde_json::to_vec(&raw).expect("serialize quantization config"),
        )
        .expect("write quantization config");

        let err = load_quant_settings_from_disk(&dir, 4, 64).unwrap_err();
        let message = err.reason.to_string();
        assert!(message.contains(typo), "error must name typo: {message}");
        assert!(
            message.contains("top-level"),
            "error must name scope: {message}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A sym8-default checkpoint carries complete affine override entries for
/// forced-affine tensors (routers/gates, 3-D experts, K%16!=0 linears,
/// affine-only keys like lm_head). The override must WIN over the sym8
/// default so those layers build through the affine path.
#[test]
fn sym8_top_level_with_affine_per_layer_override_dispatches_affine() {
    let quant_cfg = serde_json::json!({
        "group_size": null,
        "bits": 8,
        "mode": "sym8",
        "language_model.model.lm_head": {
            "bits": 8,
            "group_size": 64,
            "mode": "affine"
        }
    });
    let (top_level_mode, per_layer) = parse_quant_block(Some(&quant_cfg), 64).unwrap();
    assert_eq!(top_level_mode, Some(PerLayerMode::Sym8));
    assert!(has_sym8_mode(top_level_mode, &per_layer));

    let default_plq = default_per_layer_quant(
        8,
        64,
        resolve_default_mode(top_level_mode, /* is_mxfp8 */ false),
    );
    assert_eq!(default_plq.mode, PerLayerMode::Sym8);

    // The forced-affine override wins for its prefix (key normalized
    // from the `language_model.model.` wrapper)…
    let lm_head = effective_plq_for("lm_head", &per_layer, default_plq, None);
    assert_eq!(lm_head.mode, PerLayerMode::Affine);
    assert_eq!((lm_head.bits, lm_head.group_size), (8, 64));

    // …while un-overridden projections stay on the sym8 default.
    let proj = effective_plq_for("layers.0.mlp.up_proj", &per_layer, default_plq, None);
    assert_eq!(proj.mode, PerLayerMode::Sym8);
}

#[test]
fn has_sym8_mode_detects_top_level_and_per_layer() {
    let empty: HashMap<String, PerLayerQuant> = HashMap::new();
    // Top-level sym8.
    assert!(has_sym8_mode(Some(PerLayerMode::Sym8), &empty));
    // No sym8 anywhere.
    assert!(!has_sym8_mode(Some(PerLayerMode::Affine), &empty));
    assert!(!has_sym8_mode(None, &empty));
    // Per-layer sym8 override under a non-sym8 default.
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    overrides.insert(
        "layers.0.mlp.up_proj".into(),
        PerLayerQuant {
            bits: 8,
            group_size: 64,
            mode: PerLayerMode::Sym8,
            input_amax: None,
            layout: Default::default(),
        },
    );
    assert!(has_sym8_mode(None, &overrides));
    assert!(has_sym8_mode(Some(PerLayerMode::Affine), &overrides));
}

/// Minimal well-typed K-quant sidecar group: uint32 `.weight`, int8 (Q6_K)
/// or uint8 (Q4_K/Q5_K) `.scales`, and float16 `.biases` (the ggml `d`
/// super-block scale). Shapes are token-sized — the resolver only checks
/// dtypes and rank, not the packing arithmetic (that is the FFI's job).
fn kquant_group_params(prefix: &str, mode: PerLayerMode) -> HashMap<String, MxArray> {
    let scales = match mode {
        PerLayerMode::Q6K => MxArray::from_float32(&[1.0, -1.0], &[1, 2])
            .unwrap()
            .astype(DType::Int8)
            .unwrap(),
        _ => MxArray::from_float32(&[1.0, 2.0], &[1, 2])
            .unwrap()
            .astype(DType::Uint8)
            .unwrap(),
    };
    let biases = MxArray::from_float16(&[half::f16::from_f32(0.5).to_bits()], &[1, 1]).unwrap();
    let weight = MxArray::from_uint32(&[0u32; 4], &[1, 4]).unwrap();
    HashMap::from([
        (format!("{prefix}.weight"), weight),
        (format!("{prefix}.scales"), scales),
        (format!("{prefix}.biases"), biases),
    ])
}

#[test]
fn parse_mode_str_recognises_kquant() {
    assert_eq!(parse_mode_str(Some("q6k")), Some(PerLayerMode::Q6K));
    assert_eq!(parse_mode_str(Some("q4k")), Some(PerLayerMode::Q4K));
    assert_eq!(parse_mode_str(Some("q5k")), Some(PerLayerMode::Q5K));
    assert!(is_kquant_mode(PerLayerMode::Q6K));
    assert!(is_kquant_mode(PerLayerMode::Q4K));
    assert!(is_kquant_mode(PerLayerMode::Q5K));
    assert!(!is_kquant_mode(PerLayerMode::Affine));
}

/// The fail-closed `(bits, group_size)` tables accept exactly each K-quant's
/// width — the W4 gate: a naive `32 / bits` derivation is wrong for
/// `32/5` and `32/6`, so the parser MUST key on the mode, not arithmetic.
#[test]
fn kquant_bits_and_group_size_validate_per_mode() {
    for (m, bits, gs) in [("q6k", 6, 16), ("q4k", 4, 32), ("q5k", 5, 32)] {
        let cfg = serde_json::json!({"mode": m, "bits": bits, "group_size": gs});
        let (b, g, mode, _) = parse_quant_settings(Some(&cfg), 4, 64).unwrap();
        assert_eq!((b, g), (bits, gs), "{m} defaults");
        assert_eq!(mode, parse_mode_str(Some(m)));
    }
    for bad in [
        serde_json::json!({"mode":"q6k","bits":4,"group_size":16}),
        serde_json::json!({"mode":"q4k","bits":6,"group_size":32}),
        serde_json::json!({"mode":"q5k","bits":4,"group_size":32}),
        serde_json::json!({"mode":"q6k","bits":6,"group_size":32}),
        serde_json::json!({"mode":"q4k","bits":4,"group_size":16}),
        serde_json::json!({"mode":"q6k","bits":6,"group_size":null}),
    ] {
        assert!(
            parse_quant_settings(Some(&bad), 4, 64).is_err(),
            "must reject: {bad}"
        );
    }
}

#[test]
fn has_kquant_mode_detects_top_level_and_per_layer() {
    let empty: HashMap<String, PerLayerQuant> = HashMap::new();
    assert!(has_kquant_mode(Some(PerLayerMode::Q6K), &empty));
    assert!(!has_kquant_mode(Some(PerLayerMode::Affine), &empty));
    assert!(!has_kquant_mode(None, &empty));
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    overrides.insert(
        "layers.0.mlp.up_proj".into(),
        PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Q4K,
            input_amax: None,
            layout: Default::default(),
        },
    );
    assert!(has_kquant_mode(None, &overrides));
    assert!(has_kquant_mode(Some(PerLayerMode::Affine), &overrides));
    assert!(!has_sym8_mode(None, &overrides));
}

#[test]
fn resolve_kquant_group_fail_loud_contract() {
    // Absent .scales → Ok(None): a bf16 fallback tensor in a mixed GGUF.
    let mut p = kquant_group_params("l", PerLayerMode::Q6K);
    p.remove("l.scales");
    assert!(matches!(
        resolve_kquant_group(&p, "l", PerLayerMode::Q6K, KQuantLayout::RowMajor, 2, "t"),
        Ok(None)
    ));

    // Well-formed → Some carrying the mode's fixed bits/group/mode string.
    let p = kquant_group_params("l", PerLayerMode::Q4K);
    let g = resolve_kquant_group(&p, "l", PerLayerMode::Q4K, KQuantLayout::RowMajor, 2, "t")
        .unwrap()
        .unwrap();
    assert_eq!((g.bits, g.group_size, g.mode_str), (4, 32, "q4k"));

    // .scales present but .weight missing → Err.
    let mut p = kquant_group_params("l", PerLayerMode::Q6K);
    p.remove("l.weight");
    assert!(
        resolve_kquant_group(&p, "l", PerLayerMode::Q6K, KQuantLayout::RowMajor, 2, "t").is_err()
    );

    // Mandatory .biases missing → Err (K-quants always carry `d`).
    let mut p = kquant_group_params("l", PerLayerMode::Q6K);
    p.remove("l.biases");
    assert!(
        resolve_kquant_group(&p, "l", PerLayerMode::Q6K, KQuantLayout::RowMajor, 2, "t").is_err()
    );

    // Wrong scales dtype for the mode (q6k wants int8; hand it uint8) → Err.
    let p = kquant_group_params("l", PerLayerMode::Q4K);
    assert!(
        resolve_kquant_group(&p, "l", PerLayerMode::Q6K, KQuantLayout::RowMajor, 2, "t").is_err()
    );

    // Wrong rank (dense expects 2-D, ask for 3-D) → Err.
    let p = kquant_group_params("l", PerLayerMode::Q6K);
    assert!(
        resolve_kquant_group(&p, "l", PerLayerMode::Q6K, KQuantLayout::RowMajor, 3, "t").is_err()
    );

    // Non-K-quant mode into the K-quant resolver → Err.
    let p = kquant_group_params("l", PerLayerMode::Q6K);
    assert!(
        resolve_kquant_group(
            &p,
            "l",
            PerLayerMode::Affine,
            KQuantLayout::RowMajor,
            2,
            "t"
        )
        .is_err()
    );
}

/// `mode: "iq3s"` names two on-disk contracts: the packed grid form
/// (uint32 `[N, 3K/32]`, uint8 `[N, 2K/32]` companions, bits 3) and the
/// legacy expanded import (uint32 `[N, K/4]`, int8 `[N, K/32]`, bits 8)
/// of artifacts converted before it. The resolver tells them apart by the
/// `.scales` dtype and hands the legacy one on with bits 8 (which the
/// bridge resolves to its `iq3s8` mode), so old artifacts keep loading;
/// `parse_bits` admits both widths.
#[test]
fn legacy_expanded_iq3s_artifacts_resolve_to_iq3s8() {
    let k = 256i64;
    let biases = MxArray::from_float16(&[half::f16::from_f32(0.5).to_bits()], &[1, 1]).unwrap();
    let packed = HashMap::from([
        (
            "l.weight".to_string(),
            MxArray::from_uint32(&vec![0u32; (3 * k / 32) as usize], &[1, 3 * k / 32]).unwrap(),
        ),
        (
            "l.scales".to_string(),
            MxArray::from_uint8(&vec![0u8; (2 * k / 32) as usize], &[1, 2 * k / 32]).unwrap(),
        ),
        ("l.biases".to_string(), biases.clone()),
    ]);
    let g = resolve_kquant_group(
        &packed,
        "l",
        PerLayerMode::IQ3S,
        KQuantLayout::RowMajor,
        2,
        "t",
    )
    .unwrap()
    .unwrap();
    assert_eq!((g.bits, g.group_size, g.mode_str), (3, 32, "iq3s"));
    assert_eq!(g.scales.dtype().unwrap(), DType::Uint8);

    let legacy = HashMap::from([
        (
            "l.weight".to_string(),
            MxArray::from_uint32(&vec![0u32; (k / 4) as usize], &[1, k / 4]).unwrap(),
        ),
        (
            "l.scales".to_string(),
            MxArray::from_float32(&vec![1.0; (k / 32) as usize], &[1, k / 32])
                .unwrap()
                .astype(DType::Int8)
                .unwrap(),
        ),
        ("l.biases".to_string(), biases),
    ]);
    let g = resolve_kquant_group(
        &legacy,
        "l",
        PerLayerMode::IQ3S,
        KQuantLayout::RowMajor,
        2,
        "t",
    )
    .unwrap()
    .unwrap();
    assert_eq!((g.bits, g.group_size, g.mode_str), (8, 32, "iq3s"));
    assert_eq!(g.scales.dtype().unwrap(), DType::Int8);
    assert_eq!(
        kquant_mode_params_for_scales(PerLayerMode::IQ3S, DType::Int8),
        Some(KQUANT_IQ3S_LEGACY_PARAMS)
    );
    assert_eq!(
        kquant_mode_params_for_scales(PerLayerMode::IQ3S, DType::Uint8),
        kquant_mode_params(PerLayerMode::IQ3S)
    );
    // Only IQ3_S has a second contract.
    assert_eq!(
        kquant_mode_params_for_scales(PerLayerMode::Q4K, DType::Int8),
        kquant_mode_params(PerLayerMode::Q4K)
    );

    // The config entry of either artifact parses: bits 3 (packed) and 8
    // (legacy) are both admitted, anything else is not.
    for (bits, ok) in [(3, true), (8, true), (2, false), (4, false)] {
        let got = parse_bits(&serde_json::json!(bits), Some(PerLayerMode::IQ3S), "bits");
        assert_eq!(got.is_ok(), ok, "iq3s bits={bits}");
    }
    let cfg = serde_json::json!({
        "mode": "q4k",
        "layers.0.mlp.up_proj": { "bits": 8, "group_size": 32, "mode": "iq3s" },
        "layers.0.mlp.down_proj": { "bits": 3, "group_size": 32, "mode": "iq3s" }
    });
    let (_, per_layer) = parse_quant_block(Some(&cfg), 4).unwrap();
    assert_eq!(per_layer["layers.0.mlp.up_proj"].bits, 8);
    assert_eq!(per_layer["layers.0.mlp.up_proj"].mode, PerLayerMode::IQ3S);
    assert_eq!(per_layer["layers.0.mlp.down_proj"].bits, 3);
}

/// A tileable q4k group: 64 rows x 256 inputs (32 packed words, 16
/// `(sc, m)` bytes, 2 `(d, dmin)` halves per row).
fn tileable_q4k_group(prefix: &str) -> HashMap<String, MxArray> {
    let weight = MxArray::from_uint32(&vec![0u32; 64 * 32], &[64, 32]).unwrap();
    let scales = MxArray::from_float32(&vec![1.0; 64 * 16], &[64, 16])
        .unwrap()
        .astype(DType::Uint8)
        .unwrap();
    let biases =
        MxArray::from_float16(&vec![half::f16::from_f32(0.5).to_bits(); 64 * 2], &[64, 2]).unwrap();
    HashMap::from([
        (format!("{prefix}.weight"), weight),
        (format!("{prefix}.scales"), scales),
        (format!("{prefix}.biases"), biases),
    ])
}

#[test]
fn resolve_kquant_group_validates_the_tiled_marker_against_the_shape() {
    // Tileable shape under the marker: carried through as `q4k@t64`.
    let p = tileable_q4k_group("l");
    let g = resolve_kquant_group(&p, "l", PerLayerMode::Q4K, KQuantLayout::Tiled64, 2, "t")
        .unwrap()
        .unwrap();
    assert_eq!(g.layout, KQuantLayout::Tiled64);
    assert_eq!(g.mode_string(), format!("q4k{KQUANT_TILED_SUFFIX}"));
    // Same group without the marker: bare mode.
    let g = resolve_kquant_group(&p, "l", PerLayerMode::Q4K, KQuantLayout::RowMajor, 2, "t")
        .unwrap()
        .unwrap();
    assert_eq!(g.mode_string(), "q4k");

    // One row (N % 64 != 0) under the marker → Err naming the marker.
    let p = kquant_group_params("l", PerLayerMode::Q4K);
    let Err(err) = resolve_kquant_group(&p, "l", PerLayerMode::Q4K, KQuantLayout::Tiled64, 2, "t")
    else {
        panic!("one row under the marker must be refused");
    };
    assert!(err.reason.contains("layout=t64"), "{}", err.reason);
    assert!(err.reason.contains("N % 64"), "{}", err.reason);

    // A 3-D expert stack under the marker → Err (experts stay row-major).
    let weight = MxArray::from_uint32(&vec![0u32; 2 * 64 * 32], &[2, 64, 32]).unwrap();
    let scales = MxArray::from_float32(&vec![1.0; 2 * 64 * 16], &[2, 64, 16])
        .unwrap()
        .astype(DType::Uint8)
        .unwrap();
    let biases = MxArray::from_float16(
        &vec![half::f16::from_f32(0.5).to_bits(); 2 * 64 * 2],
        &[2, 64, 2],
    )
    .unwrap();
    let p = HashMap::from([
        ("e.weight".to_string(), weight),
        ("e.scales".to_string(), scales),
        ("e.biases".to_string(), biases),
    ]);
    let Err(err) = resolve_kquant_group(&p, "e", PerLayerMode::Q4K, KQuantLayout::Tiled64, 3, "t")
    else {
        panic!("a 3-D stack under the marker must be refused");
    };
    assert!(err.reason.contains("2-D linears"), "{}", err.reason);
    // ... and row-major experts are unaffected.
    assert!(
        resolve_kquant_group(&p, "e", PerLayerMode::Q4K, KQuantLayout::RowMajor, 3, "t")
            .unwrap()
            .is_some()
    );
}

#[test]
fn layout_marker_parses_per_tensor_only_on_kquant_modes() {
    // Round trip: `"layout": "t64"` on a K-quant entry → Tiled64; absent →
    // RowMajor; the two differ as `PerLayerQuant`s but agree on
    // `same_quantization`.
    let cfg = serde_json::json!({
        "bits": 4, "group_size": 32, "mode": "q4k",
        "model.layers.0.mlp.down_proj": {"bits": 4, "group_size": 32, "mode": "q4k", "layout": "t64"},
        "model.layers.0.mlp.up_proj": {"bits": 4, "group_size": 32, "mode": "q4k"},
        "model.layers.0.mlp.gate_proj": {"bits": 6, "group_size": 16, "mode": "q6k", "layout": "t64"},
    });
    let (top, per_layer) = parse_quant_block(Some(&cfg), 32).unwrap();
    assert_eq!(top, Some(PerLayerMode::Q4K));
    let down = per_layer["layers.0.mlp.down_proj"];
    let up = per_layer["layers.0.mlp.up_proj"];
    assert_eq!(down.layout, KQuantLayout::Tiled64);
    assert_eq!(up.layout, KQuantLayout::RowMajor);
    assert_ne!(down, up);
    assert!(down.same_quantization(&up));
    assert_eq!(
        per_layer["layers.0.mlp.gate_proj"].layout,
        KQuantLayout::Tiled64
    );
    assert_eq!(down.with_layout(KQuantLayout::RowMajor), up);
    assert_eq!(KQuantLayout::Tiled64.config_value(), Some("t64"));
    assert_eq!(KQuantLayout::RowMajor.config_value(), None);
    // `parse_quant_settings` (the disk-backed loaders) agrees.
    let (_, _, _, per_layer2) = parse_quant_settings(Some(&cfg), 4, 32).unwrap();
    assert_eq!(
        per_layer2["layers.0.mlp.down_proj"].layout,
        KQuantLayout::Tiled64
    );
    // The scan helper the row-wise readers refuse on.
    assert!(
        config_declares_tiled_kquant_layout(&serde_json::json!({ "quantization": cfg })).is_some()
    );
    assert!(
        config_declares_tiled_kquant_layout(&serde_json::json!({
            "quantization": {"bits": 4, "group_size": 32, "mode": "q4k",
                "model.layers.0.mlp.up_proj": {"bits": 4, "group_size": 32, "mode": "q4k"}}
        }))
        .is_none()
    );

    // Rejections: the marker on a non-K-quant mode, an unknown layout
    // string, a non-string value, and a block-level layout.
    for (bad, needle) in [
        (
            serde_json::json!({"model.layers.0.mlp.up_proj": {"bits": 4, "group_size": 64, "mode": "affine", "layout": "t64"}}),
            "got mode Affine",
        ),
        (
            serde_json::json!({"model.layers.0.mlp.up_proj": {"bits": 4, "group_size": 32, "mode": "q4k", "layout": "t32"}}),
            "only known K-quant byte order",
        ),
        (
            serde_json::json!({"model.layers.0.mlp.up_proj": {"bits": 4, "group_size": 32, "mode": "q4k", "layout": 64}}),
            "expected the string",
        ),
        (
            serde_json::json!({"bits": 4, "group_size": 32, "mode": "q4k", "layout": "t64"}),
            "declared per tensor",
        ),
    ] {
        let err = parse_quant_block(Some(&bad), 32).unwrap_err();
        assert!(err.reason.contains(needle), "{bad}: {}", err.reason);
        let err = parse_quant_settings(Some(&bad), 4, 32).unwrap_err();
        assert!(err.reason.contains(needle), "{bad}: {}", err.reason);
    }
    // A `layout`-only child still counts as a quantization entry (and then
    // fails for lacking bits), rather than being skipped as metadata.
    let err = parse_quant_block(
        Some(&serde_json::json!({"model.layers.0.mlp.up_proj": {"layout": "t64"}})),
        32,
    )
    .unwrap_err();
    assert!(err.reason.contains("integer bits"), "{}", err.reason);
}

#[test]
fn row_major_guard_refuses_the_marker_on_embeddings() {
    let plq = PerLayerQuant {
        bits: 4,
        group_size: 32,
        mode: PerLayerMode::Q4K,
        input_amax: None,
        layout: KQuantLayout::Tiled64,
    };
    let err = ensure_row_major_kquant_layout(plq, "embedding", "qwen3_5").unwrap_err();
    assert!(err.reason.contains("read row-wise"), "{}", err.reason);
    assert!(
        ensure_row_major_kquant_layout(plq.with_layout(KQuantLayout::RowMajor), "embedding", "x")
            .is_ok()
    );
}

#[test]
fn ensure_kquant_storage_guard_catches_skewed_metadata() {
    // Q6_K storage (int8 scales + f16 biases) under a resolved affine mode.
    let p = kquant_group_params("proj", PerLayerMode::Q6K);
    assert!(ensure_kquant_storage_resolves_kquant(&p, "proj", PerLayerMode::Affine, "t").is_err());
    // Same storage under the correct K mode passes.
    ensure_kquant_storage_resolves_kquant(&p, "proj", PerLayerMode::Q6K, "t").unwrap();

    // Q4_K storage (uint8 scales + f16 biases) under mxfp8 (which has no
    // biases companion) is skewed → Err.
    let p = kquant_group_params("proj", PerLayerMode::Q4K);
    assert!(ensure_kquant_storage_resolves_kquant(&p, "proj", PerLayerMode::Mxfp8, "t").is_err());
    // A genuine mxfp8 group (uint8 scales, NO biases) is NOT K storage → Ok.
    let mut mx = kquant_group_params("proj", PerLayerMode::Q4K);
    mx.remove("proj.biases");
    ensure_kquant_storage_resolves_kquant(&mx, "proj", PerLayerMode::Mxfp8, "t").unwrap();
}

/// An affine group in the shape a symmetric checkpoint has on disk:
/// float16 scales, no `.biases`.
fn affine_group_without_bias(prefix: &str) -> HashMap<String, MxArray> {
    let scales =
        MxArray::from_float16(&[half::f16::from_f32(0.125).to_bits(); 2], &[1, 2]).unwrap();
    HashMap::from([
        (
            format!("{prefix}.weight"),
            MxArray::from_uint32(&[0u32; 4], &[1, 4]).unwrap(),
        ),
        (format!("{prefix}.scales"), scales),
    ])
}

#[test]
fn ensure_affine_biases_present_names_the_truncated_tensor() {
    // The reachable cause: a checkpoint whose config declares a symmetric
    // zero point, read through a path that never rebuilt the companion.
    // Without this the `None` rides all the way to MLX's anonymous
    // "Biases must be provided for affine quantization" throw.
    let p = affine_group_without_bias("layers.0.mlp.down_proj");
    let err = ensure_affine_biases_present(&p, "layers.0.mlp.down_proj", PerLayerMode::Affine, "t")
        .expect_err("an affine group with no .biases must not load");
    assert!(
        err.reason.contains("layers.0.mlp.down_proj")
            && err.reason.contains(SYMMETRIC_ZERO_POINT_KEY),
        "the error must name the tensor and the field: {}",
        err.reason
    );

    // The same group once the companion is present → Ok.
    let mut ok = affine_group_without_bias("layers.0.mlp.down_proj");
    ok.insert(
        "layers.0.mlp.down_proj.biases".to_string(),
        MxArray::from_float16(&[half::f16::from_f32(-1.0).to_bits(); 2], &[1, 2]).unwrap(),
    );
    ensure_affine_biases_present(&ok, "layers.0.mlp.down_proj", PerLayerMode::Affine, "t").unwrap();
}

#[test]
fn ensure_affine_biases_present_leaves_the_biasless_modes_alone() {
    // Weakening this guard into "a missing bias means synthesise one" would
    // hand a fabricated companion to every one-companion mode, so it must
    // stay silent for all of them and for an unquantized prefix.
    let p = affine_group_without_bias("proj");
    for mode in [
        PerLayerMode::Mxfp4,
        PerLayerMode::Mxfp8,
        PerLayerMode::Nvfp4,
        PerLayerMode::Fp8E4m3,
        PerLayerMode::Sym8,
        PerLayerMode::Q4K,
        PerLayerMode::Q5K,
        PerLayerMode::Q6K,
    ] {
        ensure_affine_biases_present(&p, "proj", mode, "t")
            .unwrap_or_else(|e| panic!("{mode:?} must not be judged by the affine rule: {e}"));
    }
    // No `.scales` at all is a dense tensor, not a truncated affine group.
    let dense = HashMap::from([(
        "proj.weight".to_string(),
        MxArray::from_uint32(&[0u32; 4], &[1, 4]).unwrap(),
    )]);
    ensure_affine_biases_present(&dense, "proj", PerLayerMode::Affine, "t").unwrap();

    // A `.scales` with no `.weight` is an orphaned sidecar. The families
    // name those precisely (gemma4's MLP orphan scan, qwen3_5_moe's dense
    // fallback dtype guard); this guard must stay out of the way so the
    // better message is the one the user sees.
    let mut orphan = affine_group_without_bias("proj");
    orphan.remove("proj.weight");
    ensure_affine_biases_present(&orphan, "proj", PerLayerMode::Affine, "t").unwrap();
}

#[test]
fn symmetric_zero_point_is_rejected_outside_its_one_legal_shape() {
    let block = |v: Value| -> Result<()> { parse_quant_settings(Some(&v), 4, 32).map(|_| ()) };
    // The legal pair for each width.
    block(serde_json::json!({
        "bits": 4, "group_size": 32, "mode": "affine", SYMMETRIC_ZERO_POINT_KEY: 8,
    }))
    .expect("4-bit affine subtracts 8");
    block(serde_json::json!({
        "bits": 8, "group_size": 32, "mode": "affine", SYMMETRIC_ZERO_POINT_KEY: 128,
    }))
    .expect("8-bit affine subtracts 128");

    // Off-by-one, cross-width, and a non-affine mode all fail.
    for bad in [
        serde_json::json!({
            "bits": 4, "group_size": 32, "mode": "affine", SYMMETRIC_ZERO_POINT_KEY: 7,
        }),
        serde_json::json!({
            "bits": 4, "group_size": 32, "mode": "affine", SYMMETRIC_ZERO_POINT_KEY: 128,
        }),
        serde_json::json!({
            "bits": 8, "group_size": 32, "mode": "affine", SYMMETRIC_ZERO_POINT_KEY: 8,
        }),
        serde_json::json!({
            "bits": 4, "group_size": 32, "mode": "mxfp4", SYMMETRIC_ZERO_POINT_KEY: 8,
        }),
        serde_json::json!({
            "bits": 6, "group_size": 16, "mode": "q6k", SYMMETRIC_ZERO_POINT_KEY: 32,
        }),
        serde_json::json!({ "group_size": 32, "mode": "affine", SYMMETRIC_ZERO_POINT_KEY: 8 }),
    ] {
        let err = block(bad.clone()).expect_err(&format!("{bad} must be rejected"));
        assert!(
            err.reason.contains(SYMMETRIC_ZERO_POINT_KEY),
            "{bad}: unexpected message {}",
            err.reason
        );
    }

    // A per-tensor override is held to the same rule.
    let err = block(serde_json::json!({
        "bits": 4,
        "group_size": 32,
        "mode": "affine",
        "model.layers.0.mlp.down_proj": {
            "bits": 4, "group_size": 32, "mode": "affine", SYMMETRIC_ZERO_POINT_KEY: 4,
        },
    }))
    .expect_err("an override may not declare its own wrong zero point");
    assert!(
        err.reason.contains(SYMMETRIC_ZERO_POINT_KEY),
        "{}",
        err.reason
    );
}

#[test]
fn symmetric_zero_points_shadow_the_default_per_tensor() {
    let quant = serde_json::json!({
        "bits": 4,
        "group_size": 32,
        "mode": "affine",
        SYMMETRIC_ZERO_POINT_KEY: 8,
        "language_model.model.embed_tokens": { "bits": 6, "group_size": 16, "mode": "q6k" },
        "language_model.model.layers.1.mlp.down_proj": {
            "bits": 4, "group_size": 32, "mode": "affine",
        },
    });
    let z = parse_symmetric_zero_points(Some(&quant), 32).expect("parse");
    assert!(!z.is_empty());
    // Unlisted tensors inherit the block default.
    assert_eq!(z.for_key("layers.0.self_attn.q_proj"), Some(8));
    // A listed tensor takes its own answer, symmetric or not — inheriting
    // here would collide with the q6k super-block `d` stored in `.biases`.
    assert_eq!(z.for_key("embed_tokens"), None);
    assert_eq!(z.for_key("layers.1.mlp.down_proj"), None);

    // No marker anywhere → nothing to rebuild.
    let plain = serde_json::json!({ "bits": 4, "group_size": 32, "mode": "affine" });
    assert!(
        parse_symmetric_zero_points(Some(&plain), 32)
            .expect("parse")
            .is_empty()
    );
}

#[test]
fn default_per_layer_quant_for_nvfp4() {
    // Top-level mode nvfp4 with bits=4, group_size=16 should produce a
    // matching plq the loader can dispatch on directly.
    let plq = default_per_layer_quant(4, 16, PerLayerMode::Nvfp4);
    assert_eq!(plq.bits, 4);
    assert_eq!(plq.group_size, 16);
    assert_eq!(plq.mode, PerLayerMode::Nvfp4);
}

// ----- effective_plq_for ---------------------------------------------------
//
// Constructors below produce PLQs with distinct (bits, group_size, mode)
// tuples so each test asserts on the exact override that should win — no
// accidental collisions with the defaults defined by `effective_defaults()`.

fn affine_plq(bits: i32, group_size: i32) -> PerLayerQuant {
    PerLayerQuant {
        bits,
        group_size,
        mode: PerLayerMode::Affine,
        input_amax: None,
        layout: Default::default(),
    }
}

fn mxfp8_plq() -> PerLayerQuant {
    PerLayerQuant {
        bits: 8,
        group_size: 32,
        mode: PerLayerMode::Mxfp8,
        input_amax: None,
        layout: Default::default(),
    }
}

fn mxfp4_plq() -> PerLayerQuant {
    PerLayerQuant {
        bits: 4,
        group_size: 32,
        mode: PerLayerMode::Mxfp4,
        input_amax: None,
        layout: Default::default(),
    }
}

/// Distinct defaults so we can tell which fallback path was taken.
/// `default_plq` is Affine 4-bit / gs=64; `default_gate_plq` is Affine 8-bit / gs=64.
fn effective_defaults() -> (PerLayerQuant, PerLayerQuant) {
    (affine_plq(4, 64), affine_plq(8, 64))
}

#[test]
fn effective_plq_direct_override_hit() {
    let (default_plq, default_gate_plq) = effective_defaults();
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    overrides.insert("layers.3.mlp.up_proj".into(), mxfp4_plq());

    let got = effective_plq_for(
        "layers.3.mlp.up_proj",
        &overrides,
        default_plq,
        Some(default_gate_plq),
    );
    assert_eq!(got, mxfp4_plq());
}

#[test]
fn effective_plq_no_override_plain_projection_uses_default() {
    let (default_plq, default_gate_plq) = effective_defaults();
    let overrides: HashMap<String, PerLayerQuant> = HashMap::new();

    let got = effective_plq_for(
        "layers.0.mlp.up_proj",
        &overrides,
        default_plq,
        Some(default_gate_plq),
    );
    assert_eq!(got, default_plq);
    // Sanity: must NOT pick the gate default.
    assert_ne!(got, default_gate_plq);
}

#[test]
fn effective_plq_gate_prefix_with_override_returns_override() {
    let (default_plq, default_gate_plq) = effective_defaults();
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    overrides.insert("layers.0.mlp.gate".into(), mxfp8_plq());

    let got = effective_plq_for(
        "layers.0.mlp.gate",
        &overrides,
        default_plq,
        Some(default_gate_plq),
    );
    assert_eq!(got, mxfp8_plq());
    // It is NOT the gate default — the override wins.
    assert_ne!(got, default_gate_plq);
}

#[test]
fn effective_plq_gate_prefix_without_override_uses_gate_default() {
    let (default_plq, default_gate_plq) = effective_defaults();
    let overrides: HashMap<String, PerLayerQuant> = HashMap::new();

    let got_gate = effective_plq_for(
        "layers.0.mlp.gate",
        &overrides,
        default_plq,
        Some(default_gate_plq),
    );
    assert_eq!(got_gate, default_gate_plq);
    assert_ne!(got_gate, default_plq);

    let got_shared = effective_plq_for(
        "layers.7.mlp.shared_expert_gate",
        &overrides,
        default_plq,
        Some(default_gate_plq),
    );
    assert_eq!(got_shared, default_gate_plq);
    assert_ne!(got_shared, default_plq);
}

#[test]
fn effective_plq_gate_prefix_with_no_gate_default_falls_back_to_default_plq() {
    // Dense callers pass `None` for `gate_default`. Even if the prefix
    // looks like a gate, there is no MoE-specific default so we must
    // fall back to `default_plq`.
    let (default_plq, default_gate_plq) = effective_defaults();
    let overrides: HashMap<String, PerLayerQuant> = HashMap::new();

    let got = effective_plq_for("layers.0.mlp.gate", &overrides, default_plq, None);
    assert_eq!(got, default_plq);
    // Sanity: with `None`, the gate default is unreachable.
    assert_ne!(got, default_gate_plq);
}

#[test]
fn effective_plq_qkvz_merges_when_no_direct_override() {
    let (default_plq, default_gate_plq) = effective_defaults();
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    let qkv = mxfp8_plq();
    let z = mxfp4_plq();
    overrides.insert("layers.0.in_proj_qkv".into(), qkv);
    overrides.insert("layers.0.in_proj_z".into(), z);

    let got = effective_plq_for(
        "layers.0.in_proj_qkvz",
        &overrides,
        default_plq,
        Some(default_gate_plq),
    );
    let expected = merge_per_layer(Some(&qkv), Some(&z), "in_proj_qkvz", "qkv", "z")
        .expect("merge_per_layer must yield Some when both sides are present");
    assert_eq!(got, expected);
    // Sanity: must NOT have fallen back to the default.
    assert_ne!(got, default_plq);
}

#[test]
fn effective_plq_qkvz_merges_with_no_gate_default_for_dense_callers() {
    // Dense Qwen3.5 also has GDN merged projections but passes `None` for
    // `gate_default`. The merge logic must still run.
    let (default_plq, _) = effective_defaults();
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    let qkv = mxfp8_plq();
    let z = mxfp4_plq();
    overrides.insert("layers.0.in_proj_qkv".into(), qkv);
    overrides.insert("layers.0.in_proj_z".into(), z);

    let got = effective_plq_for("layers.0.in_proj_qkvz", &overrides, default_plq, None);
    let expected = merge_per_layer(Some(&qkv), Some(&z), "in_proj_qkvz", "qkv", "z")
        .expect("merge_per_layer must yield Some when both sides are present");
    assert_eq!(got, expected);
}

#[test]
fn effective_plq_qkvz_direct_override_beats_merge() {
    let (default_plq, default_gate_plq) = effective_defaults();
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    let direct = affine_plq(6, 128);
    overrides.insert("layers.0.in_proj_qkvz".into(), direct);
    // Splits exist but the direct override must win.
    overrides.insert("layers.0.in_proj_qkv".into(), mxfp8_plq());
    overrides.insert("layers.0.in_proj_z".into(), mxfp4_plq());

    let got = effective_plq_for(
        "layers.0.in_proj_qkvz",
        &overrides,
        default_plq,
        Some(default_gate_plq),
    );
    assert_eq!(got, direct);
}

#[test]
fn effective_plq_ba_merges_when_no_direct_override() {
    let (default_plq, default_gate_plq) = effective_defaults();
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    let b = mxfp8_plq();
    let a = mxfp4_plq();
    overrides.insert("layers.2.in_proj_b".into(), b);
    overrides.insert("layers.2.in_proj_a".into(), a);

    let got = effective_plq_for(
        "layers.2.in_proj_ba",
        &overrides,
        default_plq,
        Some(default_gate_plq),
    );
    let expected = merge_per_layer(Some(&b), Some(&a), "in_proj_ba", "b", "a")
        .expect("merge_per_layer must yield Some when both sides are present");
    assert_eq!(got, expected);
    assert_ne!(got, default_plq);
}

#[test]
fn effective_plq_embedding_aliases_embed_tokens_override() {
    // The Rust loaders' embedding branch resolves its PLQ via
    // `per_layer_quant.get("embed_tokens")`; the C++ registry must
    // see the same override under the sanitized prefix `embedding`.
    let (default_plq, default_gate_plq) = effective_defaults();
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    let override_plq = mxfp8_plq();
    overrides.insert("embed_tokens".into(), override_plq);

    let got = effective_plq_for("embedding", &overrides, default_plq, Some(default_gate_plq));
    assert_eq!(got, override_plq);
    // Sanity: must NOT have fallen back to the default.
    assert_ne!(got, default_plq);

    // Same expectation for dense callers (gate_default = None).
    let got_dense = effective_plq_for("embedding", &overrides, default_plq, None);
    assert_eq!(got_dense, override_plq);
}

#[test]
fn effective_plq_embedding_with_no_override_uses_default() {
    // With no `embed_tokens` (or `embedding`) override, the helper must
    // return `default_plq`, not the gate default and not silently None.
    let (default_plq, default_gate_plq) = effective_defaults();
    let overrides: HashMap<String, PerLayerQuant> = HashMap::new();

    let got = effective_plq_for("embedding", &overrides, default_plq, Some(default_gate_plq));
    assert_eq!(got, default_plq);
    assert_ne!(got, default_gate_plq);
}

#[test]
fn effective_plq_embedding_direct_key_also_honored() {
    // Defensive: if a future config emits the override under the
    // sanitized key directly, the helper must still pick it up.
    let (default_plq, default_gate_plq) = effective_defaults();
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    let override_plq = affine_plq(6, 128);
    overrides.insert("embedding".into(), override_plq);

    let got = effective_plq_for("embedding", &overrides, default_plq, Some(default_gate_plq));
    assert_eq!(got, override_plq);
}

#[test]
fn effective_plq_embedding_embed_tokens_wins_over_direct_when_both_present() {
    // The alias lookup is intentionally first (matches the loader's
    // historical lookup order). If both keys are present and conflict,
    // `embed_tokens` wins so the C++ side and Rust loader stay in sync.
    let (default_plq, default_gate_plq) = effective_defaults();
    let mut overrides: HashMap<String, PerLayerQuant> = HashMap::new();
    let embed_tokens_plq = mxfp4_plq();
    let embedding_plq = affine_plq(6, 128);
    overrides.insert("embed_tokens".into(), embed_tokens_plq);
    overrides.insert("embedding".into(), embedding_plq);

    let got = effective_plq_for("embedding", &overrides, default_plq, Some(default_gate_plq));
    assert_eq!(got, embed_tokens_plq);
}

#[test]
fn effective_plq_gate_proj_is_not_a_gate_prefix() {
    // `*.mlp.gate_proj` ends with `gate_proj`, NOT `gate`. The prefix must
    // be classified as a regular projection and fall back to `default_plq`
    // (not `default_gate_plq`).
    let (default_plq, default_gate_plq) = effective_defaults();
    let overrides: HashMap<String, PerLayerQuant> = HashMap::new();

    let got = effective_plq_for(
        "layers.0.mlp.gate_proj",
        &overrides,
        default_plq,
        Some(default_gate_plq),
    );
    assert_eq!(got, default_plq);
    assert_ne!(got, default_gate_plq);
}

#[test]
fn parse_per_layer_entries_skips_false_and_rejects_true_or_scalar() {
    let cfg = serde_json::json!({
        "bits": 4,
        "group_size": 64,
        "model.language_model.layers.0.self_attn.sink_proj": false,
        "lm_head": false,
        "model.layers.0.mlp.gate_proj": {"bits": 8, "group_size": 32}
    });
    let (bits, gs, mode, per_layer) = parse_quant_settings(Some(&cfg), 4, 64).unwrap();
    assert_eq!((bits, gs, mode), (4, 64, None));
    assert!(!per_layer.contains_key("layers.0.self_attn.sink_proj"));
    assert!(!per_layer.contains_key("lm_head"));
    assert_eq!(per_layer.get("layers.0.mlp.gate_proj").unwrap().bits, 8);

    // `true` on a tensor path must still fail closed.
    let bad_true = serde_json::json!({
        "bits": 4,
        "group_size": 64,
        "lm_head": true
    });
    assert!(parse_quant_settings(Some(&bad_true), 4, 64).is_err());

    // String / number / null on a tensor path must still fail closed.
    for bad_val in [
        serde_json::json!("mxfp4"),
        serde_json::json!(8),
        serde_json::Value::Null,
    ] {
        let bad = serde_json::json!({
            "bits": 4,
            "group_size": 64,
            "model.layers.0.mlp.gate_proj": bad_val
        });
        assert!(parse_quant_settings(Some(&bad), 4, 64).is_err());
    }
}

#[test]
fn select_quantization_block_prefers_mlx_over_upstream_modelopt_config() {
    // MLX converter writes `quantization` while leaving HF `quantization_config` (modelopt).
    let coexisting = serde_json::json!({
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine"
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "NVFP4"
        }
    });
    let selected = select_quantization_block(&coexisting).unwrap().unwrap();
    assert_eq!(selected["bits"], 4);
    assert_eq!(selected["group_size"], 64);

    // Divergent MLX-vs-MLX pair must still be rejected as conflicting.
    let conflicting_mlx = serde_json::json!({
        "quantization": { "bits": 4, "group_size": 64 },
        "quantization_config": { "bits": 8, "group_size": 32 }
    });
    let err = select_quantization_block(&conflicting_mlx).unwrap_err();
    assert!(err.reason.contains("Conflicting"), "{}", err.reason);
}

#[test]
fn build_qsl_attaches_optional_scale_on_all_3d_modes() {
    let e = 2i64;
    let n = 4i64;
    let k = 64i64;
    let scale_arr = MxArray::from_float32(&[1.5, 0.25], &[e, 1]).unwrap();

    // MXFP4 + .scale
    let mut p_mxfp4 = HashMap::new();
    p_mxfp4.insert(
        "exp.weight".to_string(),
        MxArray::from_uint32(
            &vec![0x2222_2222u32; (e * n * (k / 8)) as usize],
            &[e, n, k / 8],
        )
        .unwrap(),
    );
    p_mxfp4.insert(
        "exp.scales".to_string(),
        MxArray::from_uint8(&vec![127u8; (e * n * (k / 32)) as usize], &[e, n, k / 32]).unwrap(),
    );
    p_mxfp4.insert("exp.scale".to_string(), scale_arr.clone());
    let qsl_mxfp4 = build_qsl(
        &p_mxfp4,
        "exp",
        PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Mxfp4,
            layout: KQuantLayout::RowMajor,
            input_amax: None,
        },
        QslBuildSpec {
            family: "test",
            validate_storage: true,
            fp8: QslFp8Policy::RejectUnsupported,
            sym8: QslSym8Policy::RejectUnsupported,
            nvfp4_only: false,
            affine_optional_outer_scale: false,
            nvfp4_outer_scale: None,
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        qsl_mxfp4
            .outer_scale()
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref(),
        &[1.5f32, 0.25]
    );

    // MXFP8 + .scale
    let mut p_mxfp8 = HashMap::new();
    p_mxfp8.insert(
        "exp.weight".to_string(),
        MxArray::from_uint32(
            &vec![0x3838_3838u32; (e * n * (k / 4)) as usize],
            &[e, n, k / 4],
        )
        .unwrap(),
    );
    p_mxfp8.insert(
        "exp.scales".to_string(),
        MxArray::from_uint8(&vec![127u8; (e * n * (k / 32)) as usize], &[e, n, k / 32]).unwrap(),
    );
    p_mxfp8.insert("exp.scale".to_string(), scale_arr.clone());
    let qsl_mxfp8 = build_qsl(
        &p_mxfp8,
        "exp",
        PerLayerQuant {
            bits: 8,
            group_size: 32,
            mode: PerLayerMode::Mxfp8,
            layout: KQuantLayout::RowMajor,
            input_amax: None,
        },
        QslBuildSpec {
            family: "test",
            validate_storage: true,
            fp8: QslFp8Policy::RejectUnsupported,
            sym8: QslSym8Policy::RejectUnsupported,
            nvfp4_only: false,
            affine_optional_outer_scale: false,
            nvfp4_outer_scale: None,
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        qsl_mxfp8
            .outer_scale()
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref(),
        &[1.5f32, 0.25]
    );

    // Affine + .scale even when affine_optional_outer_scale == false
    let mut p_aff = HashMap::new();
    p_aff.insert(
        "exp.weight".to_string(),
        MxArray::from_uint32(&vec![0u32; (e * n * (k / 8)) as usize], &[e, n, k / 8]).unwrap(),
    );
    p_aff.insert(
        "exp.scales".to_string(),
        MxArray::ones(&[e, n, k / 32], Some(DType::Float16)).unwrap(),
    );
    p_aff.insert(
        "exp.biases".to_string(),
        MxArray::zeros(&[e, n, k / 32], Some(DType::Float16)).unwrap(),
    );
    p_aff.insert("exp.scale".to_string(), scale_arr);
    let qsl_aff = build_qsl(
        &p_aff,
        "exp",
        PerLayerQuant {
            bits: 4,
            group_size: 32,
            mode: PerLayerMode::Affine,
            layout: KQuantLayout::RowMajor,
            input_amax: None,
        },
        QslBuildSpec {
            family: "test",
            validate_storage: true,
            fp8: QslFp8Policy::RejectUnsupported,
            sym8: QslSym8Policy::RejectUnsupported,
            nvfp4_only: false,
            affine_optional_outer_scale: false,
            nvfp4_outer_scale: None,
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        qsl_aff
            .outer_scale()
            .unwrap()
            .to_float32()
            .unwrap()
            .as_ref(),
        &[1.5f32, 0.25]
    );
}

#[test]
fn compute_moe_gate_default_selects_mxfp8_or_affine() {
    let mxfp8 = compute_moe_gate_default(PerLayerMode::Mxfp8);
    assert_eq!(mxfp8.mode, PerLayerMode::Mxfp8);
    assert_eq!(mxfp8.bits, GATE_QUANT_BITS);
    assert_eq!(mxfp8.group_size, 32);

    for mode in [
        PerLayerMode::Affine,
        PerLayerMode::Mxfp4,
        PerLayerMode::Nvfp4,
        PerLayerMode::Q4K,
        PerLayerMode::Q6K,
    ] {
        let plq = compute_moe_gate_default(mode);
        assert_eq!(plq.mode, PerLayerMode::Affine);
        assert_eq!(plq.bits, GATE_QUANT_BITS);
        assert_eq!(plq.group_size, GATE_QUANT_GROUP_SIZE);
    }
}

#[test]
fn load_embedding_quantized_or_bf16_supports_kquant_affine_mxfp_and_dense() {
    let vocab = 8u32;
    let dim = 256u32;

    // 1. Packed Q4_K embedding (row-major) supports forward + as_linear.
    {
        let mut params = HashMap::new();
        params.insert(
            "embed_tokens.weight".to_string(),
            MxArray::from_uint32(
                &vec![0x1234_5678u32; (vocab * dim * 4 / 32) as usize],
                &[vocab as i64, (dim * 4 / 32) as i64],
            )
            .unwrap(),
        );
        params.insert(
            "embed_tokens.scales".to_string(),
            MxArray::zeros(&[vocab as i64, (dim / 256 * 16) as i64], Some(DType::Uint8)).unwrap(),
        );
        params.insert(
            "embed_tokens.biases".to_string(),
            MxArray::ones(
                &[vocab as i64, (dim / 256 * 2) as i64],
                Some(DType::Float16),
            )
            .unwrap(),
        );
        let mut per_layer = HashMap::new();
        per_layer.insert(
            "embed_tokens".to_string(),
            default_per_layer_quant(4, 32, PerLayerMode::Q4K),
        );
        let default_plq = default_per_layer_quant(4, 64, PerLayerMode::Affine);
        let mut emb = Embedding::new_uninitialized(vocab, dim).unwrap();
        load_embedding_quantized_or_bf16(
            &mut emb,
            &params,
            "embed_tokens",
            &per_layer,
            default_plq,
            "qwen3_moe",
        )
        .unwrap();
        assert!(emb.is_packed_quantized());

        let ids = MxArray::from_int32(&[0, 3], &[1, 2]).unwrap();
        let gathered = emb.forward(&ids).unwrap();
        assert_eq!(gathered.shape().unwrap().as_ref(), &[1, 2, dim as i64]);
        let x = MxArray::ones(&[1, 2, dim as i64], Some(DType::BFloat16)).unwrap();
        let logits = emb.as_linear(&x).unwrap();
        assert_eq!(logits.shape().unwrap().as_ref(), &[1, 2, vocab as i64]);
    }

    // 2. Packed Q6_K embedding with Int8 scales.
    {
        let mut params = HashMap::new();
        params.insert(
            "embed_tokens.weight".to_string(),
            MxArray::from_uint32(
                &vec![0x0102_0304u32; (vocab * dim * 6 / 32) as usize],
                &[vocab as i64, (dim * 6 / 32) as i64],
            )
            .unwrap(),
        );
        params.insert(
            "embed_tokens.scales".to_string(),
            MxArray::zeros(&[vocab as i64, (dim / 256 * 16) as i64], Some(DType::Int8)).unwrap(),
        );
        params.insert(
            "embed_tokens.biases".to_string(),
            MxArray::ones(&[vocab as i64, (dim / 256) as i64], Some(DType::Float16)).unwrap(),
        );
        let mut per_layer = HashMap::new();
        per_layer.insert(
            "embed_tokens".to_string(),
            default_per_layer_quant(6, 16, PerLayerMode::Q6K),
        );
        let mut emb = Embedding::new_uninitialized(vocab, dim).unwrap();
        load_embedding_quantized_or_bf16(
            &mut emb,
            &params,
            "embed_tokens",
            &per_layer,
            default_per_layer_quant(4, 64, PerLayerMode::Affine),
            "qwen3_moe",
        )
        .unwrap();
        assert!(emb.is_packed_quantized());
        let ids = MxArray::from_int32(&[1], &[1, 1]).unwrap();
        let gathered = emb.forward(&ids).unwrap();
        assert_eq!(gathered.shape().unwrap().as_ref(), &[1, 1, dim as i64]);
    }

    // 3. Packed affine embedding.
    {
        let mut params = HashMap::new();
        params.insert(
            "embed_tokens.weight".to_string(),
            MxArray::from_uint32(
                &vec![0u32; (vocab * dim / 8) as usize],
                &[vocab as i64, (dim / 8) as i64],
            )
            .unwrap(),
        );
        params.insert(
            "embed_tokens.scales".to_string(),
            MxArray::ones(&[vocab as i64, (dim / 64) as i64], Some(DType::BFloat16)).unwrap(),
        );
        params.insert(
            "embed_tokens.biases".to_string(),
            MxArray::zeros(&[vocab as i64, (dim / 64) as i64], Some(DType::BFloat16)).unwrap(),
        );
        let mut emb = Embedding::new_uninitialized(vocab, dim).unwrap();
        load_embedding_quantized_or_bf16(
            &mut emb,
            &params,
            "embed_tokens",
            &HashMap::new(),
            default_per_layer_quant(4, 64, PerLayerMode::Affine),
            "qwen3_moe",
        )
        .unwrap();
        assert!(emb.is_packed_quantized());
    }

    // 4. Dense BF16 embedding.
    {
        let mut params = HashMap::new();
        params.insert(
            "embed_tokens.weight".to_string(),
            MxArray::ones(&[vocab as i64, dim as i64], Some(DType::BFloat16)).unwrap(),
        );
        let mut emb = Embedding::new_uninitialized(vocab, dim).unwrap();
        load_embedding_quantized_or_bf16(
            &mut emb,
            &params,
            "embed_tokens",
            &HashMap::new(),
            default_per_layer_quant(4, 64, PerLayerMode::Affine),
            "qwen3_moe",
        )
        .unwrap();
        assert!(!emb.is_quantized());
    }
}

#[test]
fn load_embedding_quantized_or_bf16_enforces_safety_guards() {
    let vocab = 8u32;
    let dim = 256u32;

    // 1. K-quant storage with Affine metadata must fail loud.
    {
        let mut params = HashMap::new();
        params.insert(
            "embed_tokens.weight".to_string(),
            MxArray::from_uint32(
                &vec![0u32; (vocab * dim * 6 / 32) as usize],
                &[vocab as i64, (dim * 6 / 32) as i64],
            )
            .unwrap(),
        );
        params.insert(
            "embed_tokens.scales".to_string(),
            MxArray::zeros(&[vocab as i64, (dim / 256 * 16) as i64], Some(DType::Int8)).unwrap(),
        );
        params.insert(
            "embed_tokens.biases".to_string(),
            MxArray::ones(&[vocab as i64, (dim / 256) as i64], Some(DType::Float16)).unwrap(),
        );
        let mut emb = Embedding::new_uninitialized(vocab, dim).unwrap();
        let err = load_embedding_quantized_or_bf16(
            &mut emb,
            &params,
            "embed_tokens",
            &HashMap::new(),
            default_per_layer_quant(4, 64, PerLayerMode::Affine),
            "qwen3_moe",
        )
        .expect_err("K-quant storage with affine metadata must be rejected");
        assert!(err.to_string().contains("K-quant storage"));
    }

    // 2. Affine without .biases must fail loud.
    {
        let mut params = HashMap::new();
        params.insert(
            "embed_tokens.weight".to_string(),
            MxArray::from_uint32(
                &vec![0u32; (vocab * dim / 8) as usize],
                &[vocab as i64, (dim / 8) as i64],
            )
            .unwrap(),
        );
        params.insert(
            "embed_tokens.scales".to_string(),
            MxArray::ones(&[vocab as i64, (dim / 64) as i64], Some(DType::BFloat16)).unwrap(),
        );
        let mut emb = Embedding::new_uninitialized(vocab, dim).unwrap();
        let err = load_embedding_quantized_or_bf16(
            &mut emb,
            &params,
            "embed_tokens",
            &HashMap::new(),
            default_per_layer_quant(4, 64, PerLayerMode::Affine),
            "qwen3_moe",
        )
        .expect_err("affine embedding without .biases must be rejected");
        assert!(err.to_string().contains(".biases"));
    }

    // 3. Tiled64 layout marker on embedding must fail loud.
    {
        let mut params = HashMap::new();
        params.insert(
            "embed_tokens.weight".to_string(),
            MxArray::from_uint32(
                &vec![0u32; (vocab * dim * 4 / 32) as usize],
                &[vocab as i64, (dim * 4 / 32) as i64],
            )
            .unwrap(),
        );
        params.insert(
            "embed_tokens.scales".to_string(),
            MxArray::zeros(&[vocab as i64, (dim / 256 * 16) as i64], Some(DType::Uint8)).unwrap(),
        );
        params.insert(
            "embed_tokens.biases".to_string(),
            MxArray::ones(
                &[vocab as i64, (dim / 256 * 2) as i64],
                Some(DType::Float16),
            )
            .unwrap(),
        );
        let mut per_layer = HashMap::new();
        per_layer.insert(
            "embed_tokens".to_string(),
            PerLayerQuant {
                bits: 4,
                group_size: 32,
                mode: PerLayerMode::Q4K,
                input_amax: None,
                layout: KQuantLayout::Tiled64,
            },
        );
        let mut emb = Embedding::new_uninitialized(vocab, dim).unwrap();
        let err = load_embedding_quantized_or_bf16(
            &mut emb,
            &params,
            "embed_tokens",
            &per_layer,
            default_per_layer_quant(4, 32, PerLayerMode::Q4K),
            "qwen3_moe",
        )
        .expect_err("Tiled64 embedding must be rejected");
        assert!(err.to_string().contains("t64"));
    }

    // 4. Non-float dense weight (stripped scales) must fail loud.
    {
        let mut params = HashMap::new();
        params.insert(
            "embed_tokens.weight".to_string(),
            MxArray::from_uint32(
                &vec![0u32; (vocab * dim / 8) as usize],
                &[vocab as i64, (dim / 8) as i64],
            )
            .unwrap(),
        );
        let mut emb = Embedding::new_uninitialized(vocab, dim).unwrap();
        let err = load_embedding_quantized_or_bf16(
            &mut emb,
            &params,
            "embed_tokens",
            &HashMap::new(),
            default_per_layer_quant(4, 64, PerLayerMode::Affine),
            "qwen3_moe",
        )
        .expect_err("non-float dense embedding must be rejected");
        assert!(err.to_string().contains("non-float dtype"));
    }
}

#[test]
fn modelopt_nvfp4_requires_finite_positive_weight_scale_2() {
    let rows = 16i64;
    let cols = 32i64;
    let make_base_params = || -> HashMap<String, MxArray> {
        HashMap::from([
            (
                "proj.weight".to_string(),
                MxArray::zeros(&[rows, cols / 2], Some(DType::Uint8)).unwrap(),
            ),
            (
                "proj.weight_scale".to_string(),
                MxArray::from_uint8(
                    &vec![0x38u8; (rows * (cols / 16)) as usize],
                    &[rows, cols / 16],
                )
                .unwrap(),
            ),
        ])
    };

    // 1. Missing weight_scale_2 must fail loud on both linear and embedding.
    {
        let params = make_base_params();
        let err = build_modelopt_nvfp4_linear(&params, "proj")
            .err()
            .expect("missing weight_scale_2 must fail on linear");
        assert!(
            err.to_string().contains("weight_scale_2"),
            "unexpected error: {err}"
        );
        let mut emb = Embedding::new_uninitialized(rows as u32, cols as u32).unwrap();
        let err = load_modelopt_nvfp4_embedding(&mut emb, &params, "proj", DType::BFloat16)
            .expect_err("missing weight_scale_2 must fail on embedding");
        assert!(
            err.to_string().contains("weight_scale_2"),
            "unexpected error: {err}"
        );
    }

    // 2. Non-positive or non-finite weight_scale_2 must fail loud on both linear and embedding.
    for bad in [0.0f32, -0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut params = make_base_params();
        params.insert(
            "proj.weight_scale_2".to_string(),
            MxArray::from_float32(&[bad], &[1]).unwrap(),
        );
        let err = build_modelopt_nvfp4_linear(&params, "proj")
            .err()
            .unwrap_or_else(|| panic!("weight_scale_2={bad} must fail on linear"));
        assert!(
            err.to_string().contains("weight_scale_2"),
            "bad={bad} unexpected error: {err}"
        );
        let mut emb = Embedding::new_uninitialized(rows as u32, cols as u32).unwrap();
        let err = load_modelopt_nvfp4_embedding(&mut emb, &params, "proj", DType::BFloat16)
            .expect_err(&format!("weight_scale_2={bad} must fail on embedding"));
        assert!(
            err.to_string().contains("weight_scale_2"),
            "bad={bad} unexpected error: {err}"
        );
    }

    // 3. Non-scalar or non-floating weight_scale_2 must fail loud.
    {
        let mut params = make_base_params();
        params.insert(
            "proj.weight_scale_2".to_string(),
            MxArray::from_float32(&[0.25, 0.25], &[2]).unwrap(),
        );
        assert!(build_modelopt_nvfp4_linear(&params, "proj").is_err());

        params.insert(
            "proj.weight_scale_2".to_string(),
            MxArray::from_int32(&[1], &[1]).unwrap(),
        );
        assert!(build_modelopt_nvfp4_linear(&params, "proj").is_err());
    }

    // 4. Positive finite F32 / F16 / BF16 scalar weight_scale_2 succeeds and attaches outer_scale.
    for dt in [DType::Float32, DType::Float16, DType::BFloat16] {
        let mut params = make_base_params();
        let s2 = MxArray::from_float32(&[0.25], &[1])
            .unwrap()
            .astype(dt)
            .unwrap();
        params.insert("proj.weight_scale_2".to_string(), s2);
        let ql = build_modelopt_nvfp4_linear(&params, "proj")
            .unwrap()
            .expect("valid ModelOpt NVFP4 linear must build");
        let outer = ql.outer_scale().expect("outer_scale must be attached");
        assert!((outer.to_float32().unwrap()[0] - 0.25).abs() < 1e-3);

        let mut emb = Embedding::new_uninitialized(rows as u32, cols as u32).unwrap();
        assert!(load_modelopt_nvfp4_embedding(&mut emb, &params, "proj", DType::BFloat16).unwrap());
    }
}

#[test]
fn fractional_q4_preserves_sidecar_precision_for_small_residuals() {
    let n = 64i64;
    let k = 256i64;
    // All 4-bit codes = 8 (packed as 0x88 per byte: low nibble 8, high nibble 8).
    let packed = MxArray::from_uint8(&vec![0x88u8; (n * (k / 2)) as usize], &[n, k / 2]).unwrap();

    // 1. Float32 sidecars with Codex's residual case: offset = -7.99, scale = 1.0, code = 8
    //    -> exact weight = (8 + (-7.99)) * 1.0 = 0.01. Casting bias to BF16 would round
    //    -7.99 to -8.0 and zero out every weight!
    let scale_f32 = MxArray::from_float32(&vec![1.0f32; n as usize], &[n, 1]).unwrap();
    let offset_f32 = MxArray::from_float32(&vec![-7.99f32; n as usize], &[n, 1]).unwrap();

    let (_, scales_128, biases_128) =
        repack_fractional_q4_to_affine_128(&packed, &scale_f32, &offset_f32, DType::BFloat16)
            .unwrap();
    assert_eq!(scales_128.dtype().unwrap(), DType::Float32);
    assert_eq!(biases_128.dtype().unwrap(), DType::Float32);
    assert!((biases_128.to_float32().unwrap()[0] - (-7.99f32)).abs() < 1e-6);

    let (_, scales_64, biases_64) =
        repack_fractional_q4_to_affine_64(&packed, &scale_f32, &offset_f32, DType::BFloat16)
            .unwrap();
    assert_eq!(scales_64.dtype().unwrap(), DType::Float32);
    assert_eq!(biases_64.dtype().unwrap(), DType::Float32);
    assert!((biases_64.to_float32().unwrap()[0] - (-7.99f32)).abs() < 1e-6);

    // build_fractional_q4_linear_tiled64 must keep F32 sidecars un-tiled in row-major MLX affine
    // so forward(ones_bf16) yields 256 * 0.01 = 2.56 (never 0.0).
    let params_f32 = HashMap::from([
        ("proj.weight_packed".to_string(), packed.clone()),
        ("proj.weight_scale".to_string(), scale_f32.clone()),
        ("proj.weight_offset".to_string(), offset_f32.clone()),
    ]);
    let ql = build_fractional_q4_linear_tiled64(&params_f32, "proj")
        .unwrap()
        .expect("fractional_q4 linear must build");
    assert_eq!(ql.mode(), "affine");
    assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float32);
    assert_eq!(ql.get_biases().unwrap().dtype().unwrap(), DType::Float32);
    let x_bf16 = MxArray::ones(&[1, k], Some(DType::BFloat16)).unwrap();
    let y = ql.forward(&x_bf16).unwrap();
    assert_eq!(y.dtype().unwrap(), DType::BFloat16);
    let y_vals = y.to_float32().unwrap();
    assert!(
        (y_vals[0] - 2.56f32).abs() < 0.03,
        "expected ~2.56 (256 * 0.01), got {} (BF16 truncation would produce 0.0)",
        y_vals[0]
    );

    // load_fractional_q4_embedding must also preserve the 0.01 residual before casting to BF16.
    let mut emb = Embedding::new_uninitialized(n as u32, k as u32).unwrap();
    assert!(load_fractional_q4_embedding(&mut emb, &params_f32, "proj", DType::BFloat16).unwrap());
    let idx = MxArray::from_int32(&[0], &[1]).unwrap();
    let gathered = emb.forward(&idx).unwrap();
    assert_eq!(gathered.dtype().unwrap(), DType::BFloat16);
    let g_val = gathered.to_float32().unwrap()[0];
    assert!(
        (g_val - 0.01f32).abs() < 2e-4,
        "expected bf16(0.01) ~= 0.01, got {g_val}"
    );

    // 2. Float16 sidecars with Float16 target preserve exact Float16; with BFloat16 target
    //    promote to Float32 (matching MLX promote_types(F16, BF16) == F32) so small
    //    differences survive without BF16 rounding.
    let scale_f16 = MxArray::from_float32(&vec![1.0f32; n as usize], &[n, 1])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let offset_f16 = MxArray::from_float32(&vec![-7.99f32; n as usize], &[n, 1])
        .unwrap()
        .astype(DType::Float16)
        .unwrap();
    let expected_f16_bias = offset_f16.to_float32().unwrap()[0]; // -7.9921875 exact in F16
    let (_, s_f16, b_f16) =
        repack_fractional_q4_to_affine_128(&packed, &scale_f16, &offset_f16, DType::Float16)
            .unwrap();
    assert_eq!(s_f16.dtype().unwrap(), DType::Float16);
    assert_eq!(b_f16.dtype().unwrap(), DType::Float16);
    assert_eq!(b_f16.to_float32().unwrap()[0], expected_f16_bias);

    let (_, s_f16_to_bf16, b_f16_to_bf16) =
        repack_fractional_q4_to_affine_64(&packed, &scale_f16, &offset_f16, DType::BFloat16)
            .unwrap();
    assert_eq!(s_f16_to_bf16.dtype().unwrap(), DType::Float32);
    assert_eq!(b_f16_to_bf16.dtype().unwrap(), DType::Float32);
    assert_eq!(b_f16_to_bf16.to_float32().unwrap()[0], expected_f16_bias);

    // 3. Native BFloat16 sidecars with BFloat16 target stay BFloat16 and still tile to a4g64@t64
    //    on Metal hosts.
    let scale_bf16 = MxArray::from_float32(&vec![1.0f32; n as usize], &[n, 1])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let offset_bf16 = MxArray::from_float32(&vec![-7.9375f32; n as usize], &[n, 1])
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
    let params_bf16 = HashMap::from([
        ("proj.weight_packed".to_string(), packed),
        ("proj.weight_scale".to_string(), scale_bf16),
        ("proj.weight_offset".to_string(), offset_bf16),
    ]);
    let ql_bf16 = build_fractional_q4_linear_tiled64(&params_bf16, "proj")
        .unwrap()
        .expect("bf16 fractional_q4 linear must build");
    assert_eq!(ql_bf16.get_scales().dtype().unwrap(), DType::BFloat16);
    assert_eq!(
        ql_bf16.get_biases().unwrap().dtype().unwrap(),
        DType::BFloat16
    );
    if kquant_tiled_enabled() {
        assert_eq!(ql_bf16.mode(), "a4g64@t64");
    } else {
        assert_eq!(ql_bf16.mode(), "affine");
    }
    let y_bf16 = ql_bf16.forward(&x_bf16).unwrap().to_float32().unwrap()[0];
    assert!(
        (y_bf16 - 16.0f32).abs() < 0.05,
        "expected 256 * (8 - 7.9375) = 16.0, got {y_bf16}"
    );
}
