use std::collections::HashMap;
use std::fs;
use std::path::Path;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::mtp_drafter::test_hooks::{
    REQUIRED_PER_LAYER_COMMON, REQUIRED_PER_LAYER_DENSE_MLP, REQUIRED_PER_LAYER_MOE_MLP,
    REQUIRED_TOP_LEVEL, validate_drafter_text_config_variant,
};
use mlx_core::models::mtp_drafter::{
    DRAFTER_MODEL_TYPE, DrafterBodyVariant, MTP_MOE_LAYER_LINEAR_SUFFIXES,
    detect_drafter_safetensors, missing_required_mtp_keys, reprefix_drafter_key,
    strip_wrapper_prefix,
};

/// DRIFT GUARD: the convert-side quant-policy predicate
/// (`mlx_core::convert::is_mtp_layer_quantizable_prefix`) and the MoE
/// load-side augmentation both walk [`MTP_MOE_LAYER_LINEAR_SUFFIXES`], while
/// the load-completeness gate ([`missing_required_mtp_keys`]) walks
/// [`REQUIRED_PER_LAYER_MOE_MLP`]. If the two lists drift, a convert could
/// quantize a MoE MTP linear the loader never augments PLQ for (reload reads
/// the wrong bits/group_size → corrupt head) — or the gate could require a
/// `.scales` the convert never produced. Tie them at test time:
///   * every MoE-MLP suffix in `MTP_MOE_LAYER_LINEAR_SUFFIXES` (i.e. NOT a
///     shared `self_attn.*` projection), with `.weight` appended, is a member
///     of `REQUIRED_PER_LAYER_MOE_MLP`; and
///   * conversely every `REQUIRED_PER_LAYER_MOE_MLP` entry (minus `.weight`)
///     is present in `MTP_MOE_LAYER_LINEAR_SUFFIXES`.
///
/// Adding a quantizable MoE MTP linear in one place therefore forces it in
/// the other or this test fails.
#[test]
fn moe_mtp_linear_suffixes_match_required_moe_mlp() {
    // The four attention projections are shared with the dense set and are
    // NOT part of the MoE-MLP required set — strip them out.
    let moe_mlp_suffixes: Vec<&&str> = MTP_MOE_LAYER_LINEAR_SUFFIXES
        .iter()
        .filter(|s| !s.starts_with("self_attn."))
        .collect();

    // Forward direction: every MoE-MLP linear we QUANTIZE is REQUIRED at load.
    for suffix in &moe_mlp_suffixes {
        let weight_key = format!("{suffix}.weight");
        assert!(
            REQUIRED_PER_LAYER_MOE_MLP.contains(&weight_key.as_str()),
            "MoE MTP linear `{suffix}` (quantized by convert) is missing from \
             REQUIRED_PER_LAYER_MOE_MLP — the load gate would not require its \
             .scales, allowing a silently-garbage quantized reload",
        );
    }

    // Reverse direction: every REQUIRED MoE-MLP linear is QUANTIZED.
    for required in REQUIRED_PER_LAYER_MOE_MLP {
        let bare = required
            .strip_suffix(".weight")
            .expect("REQUIRED_PER_LAYER_MOE_MLP entries are `.weight` keys");
        assert!(
            MTP_MOE_LAYER_LINEAR_SUFFIXES.contains(&bare),
            "REQUIRED MoE MTP linear `{bare}` is absent from \
             MTP_MOE_LAYER_LINEAR_SUFFIXES — convert would leave it bf16 while \
             the load gate demands its .scales",
        );
    }

    // The attention prefixes must stay byte-identical to the dense set so a
    // dense-flavored MoE MTP layer (which uses the dense suffix list) and a
    // MoE-flavored one agree on attention quant.
    for attn in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    ] {
        assert!(
            MTP_MOE_LAYER_LINEAR_SUFFIXES.contains(&attn),
            "MoE MTP suffix set must include attention projection `{attn}`",
        );
        assert!(
            mlx_core::models::qwen3_5::persistence::MTP_LAYER_LINEAR_SUFFIXES.contains(&attn),
            "dense MTP suffix set must include attention projection `{attn}`",
        );
    }
}

#[test]
fn reprefix_bare_keys() {
    assert_eq!(reprefix_drafter_key("fc.weight"), "mtp.fc.weight");
    assert_eq!(reprefix_drafter_key("norm.weight"), "mtp.norm.weight");
    assert_eq!(
        reprefix_drafter_key("pre_fc_norm_embedding.weight"),
        "mtp.pre_fc_norm_embedding.weight"
    );
    assert_eq!(
        reprefix_drafter_key("layers.0.self_attn.q_proj.weight"),
        "mtp.layers.0.self_attn.q_proj.weight"
    );
    assert_eq!(
        reprefix_drafter_key("layers.0.mlp.gate_proj.weight"),
        "mtp.layers.0.mlp.gate_proj.weight"
    );
    // MoE drafter key (already-stacked switch_mlp + router gate).
    assert_eq!(
        reprefix_drafter_key("layers.0.mlp.switch_mlp.gate_proj.weight"),
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight"
    );
    assert_eq!(
        reprefix_drafter_key("layers.0.mlp.gate.weight"),
        "mtp.layers.0.mlp.gate.weight"
    );
}

#[test]
fn reprefix_is_idempotent_and_prefix_tolerant() {
    // Already canonical.
    assert_eq!(reprefix_drafter_key("mtp.fc.weight"), "mtp.fc.weight");
    // Wrapped + already mtp. inside.
    assert_eq!(
        reprefix_drafter_key("model.mtp.norm.weight"),
        "mtp.norm.weight"
    );
    assert_eq!(
        reprefix_drafter_key("language_model.mtp.fc.weight"),
        "mtp.fc.weight"
    );
    // Wrapped bare key gains the prefix after the wrapper strip.
    assert_eq!(
        reprefix_drafter_key("model.layers.0.input_layernorm.weight"),
        "mtp.layers.0.input_layernorm.weight"
    );
}

/// Regression: the longest wrapper `model.language_model.model.` must be
/// stripped BEFORE the shorter overlapping `model.language_model.`. Omitting
/// the longest variant lets the shorter strip fire first, leaving
/// `model.mtp.fc.weight` — which doesn't start with `mtp.` — wrongly
/// reprefixed to `mtp.model.mtp.fc.weight`. The wrapper set + longest-first
/// order mirror `normalize_mtp_prefix` in `convert.rs`.
#[test]
fn reprefix_strips_longest_wrapper_first() {
    // The exact reported bug case (already-mtp key under the longest wrapper).
    assert_eq!(
        reprefix_drafter_key("model.language_model.model.mtp.fc.weight"),
        "mtp.fc.weight"
    );
    // Bare key under the longest wrapper gains the prefix after the strip.
    assert_eq!(
        reprefix_drafter_key("model.language_model.model.layers.0.self_attn.q_proj.weight"),
        "mtp.layers.0.self_attn.q_proj.weight"
    );
    // Each wrapper variant `normalize_mtp_prefix` handles must normalize to
    // the canonical `mtp.<bare>` form here too (one regression case per
    // prefix, longest → shortest).
    assert_eq!(
        reprefix_drafter_key("model.language_model.norm.weight"),
        "mtp.norm.weight"
    );
    assert_eq!(
        reprefix_drafter_key("language_model.model.mtp.fc.weight"),
        "mtp.fc.weight"
    );
    assert_eq!(
        reprefix_drafter_key("language_model.model.norm.weight"),
        "mtp.norm.weight"
    );
    assert_eq!(
        reprefix_drafter_key("language_model.fc.weight"),
        "mtp.fc.weight"
    );
    assert_eq!(reprefix_drafter_key("model.fc.weight"), "mtp.fc.weight");
}

/// Direct coverage of the shared `strip_wrapper_prefix`: all five wrapper
/// prefixes (longest → shortest), the triple-wrap raw-VLM case, and the
/// no-prefix passthrough. This is the single authoritative chain delegated
/// to by `convert.rs::normalize_mtp_prefix`, `reprefix_drafter_key`, and the
/// dense/MoE persistence body + MTP strips.
#[test]
fn strip_wrapper_prefix_all_variants_longest_first() {
    // Triple-wrap (raw HF VLM checkpoint with inline MTP) — longest first.
    assert_eq!(
        strip_wrapper_prefix("model.language_model.model.mtp.fc.weight"),
        "mtp.fc.weight"
    );
    // The remaining four wrappers, longest → shortest.
    assert_eq!(
        strip_wrapper_prefix("model.language_model.mtp.fc.weight"),
        "mtp.fc.weight"
    );
    assert_eq!(
        strip_wrapper_prefix("language_model.model.mtp.fc.weight"),
        "mtp.fc.weight"
    );
    assert_eq!(
        strip_wrapper_prefix("language_model.mtp.fc.weight"),
        "mtp.fc.weight"
    );
    assert_eq!(strip_wrapper_prefix("model.mtp.fc.weight"), "mtp.fc.weight");
    // Generic (non-mtp) body key under the longest wrapper.
    assert_eq!(
        strip_wrapper_prefix("model.language_model.model.layers.0.self_attn.q_proj.weight"),
        "layers.0.self_attn.q_proj.weight"
    );
    // No wrapper → unchanged.
    assert_eq!(strip_wrapper_prefix("mtp.fc.weight"), "mtp.fc.weight");
    assert_eq!(strip_wrapper_prefix("fc.weight"), "fc.weight");
}

fn write_config(dir: &Path, model_type: &str) {
    fs::write(
        dir.join("config.json"),
        format!("{{\"model_type\": \"{model_type}\"}}"),
    )
    .expect("write config.json");
}

fn touch(path: &Path) {
    fs::write(path, b"").expect("touch file");
}

#[test]
fn detect_primary_mtp_drafter_dir() {
    let tmp =
        std::env::temp_dir().join(format!("mtp_drafter_detect_primary_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let model = tmp.join("qwen-split");
    let drafter = model.join("mtp-drafter");
    fs::create_dir_all(&drafter).expect("mkdir drafter");
    touch(&drafter.join("model.safetensors"));
    write_config(&drafter, DRAFTER_MODEL_TYPE);

    let found = detect_drafter_safetensors(&model).expect("primary drafter detected");
    assert_eq!(found, drafter.join("model.safetensors"));
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn detect_sibling_name_mtp_dir() {
    let tmp =
        std::env::temp_dir().join(format!("mtp_drafter_detect_sibling_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let model = tmp.join("qwen-body");
    fs::create_dir_all(&model).expect("mkdir model");
    let sibling = tmp.join("qwen-body-mtp");
    fs::create_dir_all(&sibling).expect("mkdir sibling");
    touch(&sibling.join("model.safetensors"));
    write_config(&sibling, DRAFTER_MODEL_TYPE);

    let found = detect_drafter_safetensors(&model).expect("sibling drafter detected");
    assert_eq!(found, sibling.join("model.safetensors"));
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn detect_returns_none_for_plain_checkpoint() {
    let tmp = std::env::temp_dir().join(format!("mtp_drafter_detect_none_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let model = tmp.join("qwen-inline");
    fs::create_dir_all(&model).expect("mkdir model");
    // No mtp-drafter subdir, no sibling -mtp dir.
    assert!(detect_drafter_safetensors(&model).is_none());
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn detect_skips_wrong_model_type() {
    let tmp = std::env::temp_dir().join(format!(
        "mtp_drafter_detect_wrongtype_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    let model = tmp.join("qwen-split");
    let drafter = model.join("mtp-drafter");
    fs::create_dir_all(&drafter).expect("mkdir drafter");
    touch(&drafter.join("model.safetensors"));
    // Wrong model_type → must be ignored.
    write_config(&drafter, "qwen3_5");
    assert!(detect_drafter_safetensors(&model).is_none());
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn detect_skips_dir_without_config() {
    let tmp = std::env::temp_dir().join(format!(
        "mtp_drafter_detect_noconfig_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    let model = tmp.join("qwen-split");
    let drafter = model.join("mtp-drafter");
    fs::create_dir_all(&drafter).expect("mkdir drafter");
    touch(&drafter.join("model.safetensors"));
    // No config.json → cannot confirm model_type → ignored.
    assert!(detect_drafter_safetensors(&model).is_none());
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn detect_skips_dir_without_weights() {
    let tmp = std::env::temp_dir().join(format!(
        "mtp_drafter_detect_noweights_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    let model = tmp.join("qwen-split");
    let drafter = model.join("mtp-drafter");
    fs::create_dir_all(&drafter).expect("mkdir drafter");
    write_config(&drafter, DRAFTER_MODEL_TYPE);
    // model.safetensors missing → ignored.
    assert!(detect_drafter_safetensors(&model).is_none());
    let _ = fs::remove_dir_all(&tmp);
}

// ── Shared drafter validation ─────────────────────────────────────────

fn scalar() -> MxArray {
    MxArray::scalar_float(1.0).expect("scalar array")
}

/// Build the COMPLETE canonical `mtp.*`-keyed param map for `body` with
/// `n_layers` MTP layers — the exact set `missing_required_mtp_keys`
/// requires. Tests then delete keys to simulate a partial / wrong-variant
/// drafter.
fn complete_mtp_keys(body: DrafterBodyVariant, n_layers: i32) -> HashMap<String, MxArray> {
    let mut m = HashMap::new();
    for key in REQUIRED_TOP_LEVEL {
        m.insert(key.to_string(), scalar());
    }
    let mlp: &[&str] = if matches!(body, DrafterBodyVariant::Moe) {
        &REQUIRED_PER_LAYER_MOE_MLP
    } else {
        &REQUIRED_PER_LAYER_DENSE_MLP
    };
    for i in 0..n_layers {
        let prefix = format!("mtp.layers.{i}");
        for suffix in REQUIRED_PER_LAYER_COMMON.iter().chain(mlp.iter()) {
            m.insert(format!("{prefix}.{suffix}"), scalar());
        }
    }
    m
}

#[test]
fn complete_dense_drafter_keys_pass() {
    let params = complete_mtp_keys(DrafterBodyVariant::Dense, 1);
    assert!(missing_required_mtp_keys(&params, DrafterBodyVariant::Dense, 1).is_empty());
}

#[test]
fn complete_moe_drafter_keys_pass() {
    let params = complete_mtp_keys(DrafterBodyVariant::Moe, 1);
    assert!(missing_required_mtp_keys(&params, DrafterBodyVariant::Moe, 1).is_empty());
}

#[test]
fn dense_drafter_keys_rejected_for_moe_body() {
    // A dense drafter (mlp.{gate,up,down}_proj) lacks the MoE switch_mlp +
    // router gate weights a MoE body's head reads → must be flagged missing.
    let dense_params = complete_mtp_keys(DrafterBodyVariant::Dense, 1);
    let missing = missing_required_mtp_keys(&dense_params, DrafterBodyVariant::Moe, 1);
    assert!(!missing.is_empty(), "dense keys must be incomplete for MoE");
    assert!(
        missing
            .iter()
            .any(|k| k == "mtp.layers.0.mlp.switch_mlp.gate_proj.weight")
    );
    assert!(missing.iter().any(|k| k == "mtp.layers.0.mlp.gate.weight"));
}

#[test]
fn partial_moe_drafter_missing_switch_mlp_rejected() {
    let mut params = complete_mtp_keys(DrafterBodyVariant::Moe, 1);
    params.remove("mtp.layers.0.mlp.switch_mlp.up_proj.weight");
    params.remove("mtp.layers.0.mlp.gate.weight");
    let missing = missing_required_mtp_keys(&params, DrafterBodyVariant::Moe, 1);
    assert_eq!(missing.len(), 2);
    assert!(missing.contains(&"mtp.layers.0.mlp.switch_mlp.up_proj.weight".to_string()));
    assert!(missing.contains(&"mtp.layers.0.mlp.gate.weight".to_string()));
}

/// The shared expert is UNCONDITIONAL, so a MoE checkpoint missing ONLY a
/// shared-expert tensor (switch_mlp + router gate all present) must still be
/// flagged incomplete — otherwise the head loads random shared-expert
/// weights and corrupts speculative decode.
#[test]
fn partial_moe_drafter_missing_shared_expert_rejected() {
    // (a) missing a shared_expert projection weight.
    let mut params = complete_mtp_keys(DrafterBodyVariant::Moe, 1);
    params.remove("mtp.layers.0.mlp.shared_expert.gate_proj.weight");
    let missing = missing_required_mtp_keys(&params, DrafterBodyVariant::Moe, 1);
    assert_eq!(missing.len(), 1, "got: {missing:?}");
    assert!(missing.contains(&"mtp.layers.0.mlp.shared_expert.gate_proj.weight".to_string()));

    // (b) missing the shared_expert_gate weight.
    let mut params = complete_mtp_keys(DrafterBodyVariant::Moe, 1);
    params.remove("mtp.layers.0.mlp.shared_expert_gate.weight");
    let missing = missing_required_mtp_keys(&params, DrafterBodyVariant::Moe, 1);
    assert_eq!(missing.len(), 1, "got: {missing:?}");
    assert!(missing.contains(&"mtp.layers.0.mlp.shared_expert_gate.weight".to_string()));
}

#[test]
fn missing_top_level_mtp_fc_rejected() {
    let mut params = complete_mtp_keys(DrafterBodyVariant::Dense, 1);
    params.remove("mtp.fc.weight");
    let missing = missing_required_mtp_keys(&params, DrafterBodyVariant::Dense, 1);
    assert_eq!(missing, vec!["mtp.fc.weight".to_string()]);
}

/// A packed `Uint32` required `.weight` with NO sibling `.scales` must be
/// flagged (the missing `.scales`). The MoE `SwitchLinear::set_weight` performs
/// no shape/dtype check, so a quantized `.weight` without scales would load
/// as silent garbage. Needs Metal to allocate the Uint32 array — skip when
/// MLX/Metal is unavailable (same pattern as the other allocating tests).
#[test]
fn quantized_weight_missing_scales_rejected() {
    // A complete bf16 set, then swap one switch_mlp `.weight` for a packed
    // Uint32 array and omit its `.scales`.
    let mut params = complete_mtp_keys(DrafterBodyVariant::Moe, 1);
    let packed = match MxArray::zeros(&[2, 2], Some(DType::Uint32)) {
        Ok(a) => a,
        Err(err) => {
            let msg = err.reason.to_string();
            if msg.contains("Metal") || msg.contains("device") {
                eprintln!(
                    "skipping quantized_weight_missing_scales_rejected (Metal unavailable): {msg}"
                );
                return;
            }
            panic!("unexpected Uint32 zeros failure: {msg}");
        }
    };
    params.insert(
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight".to_string(),
        packed,
    );
    // No `...switch_mlp.gate_proj.scales` inserted.
    let missing = missing_required_mtp_keys(&params, DrafterBodyVariant::Moe, 1);
    assert!(
        missing.contains(&"mtp.layers.0.mlp.switch_mlp.gate_proj.scales".to_string()),
        "a packed Uint32 .weight with no .scales must require the .scales companion; got: {missing:?}"
    );
    // The `.weight` itself is present, so it must NOT be flagged.
    assert!(
        !missing.contains(&"mtp.layers.0.mlp.switch_mlp.gate_proj.weight".to_string()),
        "the present Uint32 .weight must not be flagged missing; got: {missing:?}"
    );
}

#[test]
fn multi_layer_completeness_checks_every_layer() {
    // A 2-layer head that only ships layer 0 must flag every layer-1 key.
    let mut params = complete_mtp_keys(DrafterBodyVariant::Moe, 1);
    // Re-tag as if it were a 2-layer config: layer 1 keys are absent.
    for key in REQUIRED_TOP_LEVEL {
        params.entry(key.to_string()).or_insert_with(scalar);
    }
    let missing = missing_required_mtp_keys(&params, DrafterBodyVariant::Moe, 2);
    assert!(missing.iter().all(|k| k.starts_with("mtp.layers.1.")));
    // 8 common + 8 MoE MLP (switch_mlp.{gate,up,down} + gate + shared_expert.{gate,up,down}
    // + shared_expert_gate) = 16 per-layer keys for the missing layer.
    assert_eq!(missing.len(), 16);
}

fn write_text_config(dir: &Path, top_model_type: &str, text_model_type: &str) {
    fs::write(
        dir.join("config.json"),
        format!(
            "{{\"model_type\": \"{top_model_type}\", \
             \"text_config\": {{\"model_type\": \"{text_model_type}\"}}}}"
        ),
    )
    .expect("write config.json");
}

#[test]
fn variant_check_rejects_dense_drafter_for_moe_body() {
    let tmp = std::env::temp_dir().join(format!("mtp_drafter_variant_d2m_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir");
    touch(&tmp.join("model.safetensors"));
    write_text_config(&tmp, DRAFTER_MODEL_TYPE, "qwen3_5_text");
    let st = tmp.join("model.safetensors");
    let err = validate_drafter_text_config_variant(&st, DrafterBodyVariant::Moe)
        .expect_err("dense drafter must be rejected for a MoE body");
    assert!(err.reason.contains("dense backbone"));
    assert!(err.reason.contains("MoE backbone"));
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn variant_check_rejects_moe_drafter_for_dense_body() {
    let tmp = std::env::temp_dir().join(format!("mtp_drafter_variant_m2d_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir");
    touch(&tmp.join("model.safetensors"));
    write_text_config(&tmp, DRAFTER_MODEL_TYPE, "qwen3_5_moe_text");
    let st = tmp.join("model.safetensors");
    let err = validate_drafter_text_config_variant(&st, DrafterBodyVariant::Dense)
        .expect_err("MoE drafter must be rejected for a dense body");
    assert!(err.reason.contains("MoE backbone"));
    assert!(err.reason.contains("dense backbone"));
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn variant_check_accepts_matching_variants() {
    let tmp = std::env::temp_dir().join(format!("mtp_drafter_variant_ok_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir");
    touch(&tmp.join("model.safetensors"));
    let st = tmp.join("model.safetensors");

    write_text_config(&tmp, DRAFTER_MODEL_TYPE, "qwen3_5_text");
    assert!(validate_drafter_text_config_variant(&st, DrafterBodyVariant::Dense).is_ok());

    write_text_config(&tmp, DRAFTER_MODEL_TYPE, "qwen3_5_moe_text");
    assert!(validate_drafter_text_config_variant(&st, DrafterBodyVariant::Moe).is_ok());
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn variant_check_tolerates_missing_text_model_type() {
    // No text_config.model_type → unknown → not a mismatch (structural
    // completeness check is the authoritative gate in that case).
    let tmp = std::env::temp_dir().join(format!("mtp_drafter_variant_none_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).expect("mkdir");
    touch(&tmp.join("model.safetensors"));
    fs::write(
        tmp.join("config.json"),
        format!("{{\"model_type\": \"{DRAFTER_MODEL_TYPE}\"}}"),
    )
    .expect("write config.json");
    let st = tmp.join("model.safetensors");
    assert!(validate_drafter_text_config_variant(&st, DrafterBodyVariant::Dense).is_ok());
    assert!(validate_drafter_text_config_variant(&st, DrafterBodyVariant::Moe).is_ok());
    let _ = fs::remove_dir_all(&tmp);
}
