use std::collections::HashMap;

use mlx_core::array::MxArray;
use mlx_core::calibration::activation_amax::{
    ActivationAmaxCollector, CALIB_TEST_LOCK, is_activation_fp8_site, write_amax_into_config,
};

/// The collector folds `max|x|` per key across records, isolates keys, and
/// is a no-op once the thread is disarmed; `take()` drains the map.
#[test]
fn collector_running_max_over_records() {
    let _g = CALIB_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Start from a clean slate (any residue from a prior serialized test).
    ActivationAmaxCollector::disarm_current_thread();
    let _ = ActivationAmaxCollector::take();

    ActivationAmaxCollector::arm_current_thread();
    assert!(ActivationAmaxCollector::is_calibrating());

    let a1 = MxArray::from_float32(&[-3.0, 1.0], &[2]).unwrap();
    let a2 = MxArray::from_float32(&[2.0, -0.5], &[2]).unwrap();
    let b = MxArray::from_float32(&[0.25, -0.1, 0.2], &[3]).unwrap();
    ActivationAmaxCollector::record("a", &a1).unwrap();
    ActivationAmaxCollector::record("a", &a2).unwrap();
    ActivationAmaxCollector::record("b", &b).unwrap();

    // Disarmed => record is a no-op (must NOT bump "a" to 100).
    ActivationAmaxCollector::disarm_current_thread();
    assert!(!ActivationAmaxCollector::is_calibrating());
    let ignored = MxArray::from_float32(&[100.0], &[1]).unwrap();
    ActivationAmaxCollector::record("a", &ignored).unwrap();

    let m = ActivationAmaxCollector::take();
    assert_eq!(
        m.get("a").copied(),
        Some(3.0),
        "running max over |{{-3,1,2,-0.5}}|"
    );
    assert_eq!(m.get("b").copied(), Some(0.25));
    assert_eq!(m.len(), 2, "no other keys; map = {m:?}");
    // take() drained the map.
    assert!(ActivationAmaxCollector::take().is_empty());

    ActivationAmaxCollector::disarm_current_thread();
}

/// `record` is a no-op unless the CALLING thread is armed: without arming,
/// `record` then `take` is empty; after `arm_current_thread` the record is
/// captured; `disarm_current_thread` restores the no-op. (Same-thread —
/// arming is thread-local, and this whole test runs on one thread.)
#[test]
fn record_is_noop_unless_thread_armed() {
    let _g = CALIB_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    ActivationAmaxCollector::disarm_current_thread();
    let _ = ActivationAmaxCollector::take();

    let x = MxArray::from_float32(&[-4.0, 1.0, 2.0], &[3]).unwrap();

    // Not armed => record is a no-op.
    assert!(!ActivationAmaxCollector::is_calibrating());
    ActivationAmaxCollector::record("k", &x).unwrap();
    assert!(
        ActivationAmaxCollector::take().is_empty(),
        "record before arming must capture nothing"
    );

    // Armed => record is captured.
    ActivationAmaxCollector::arm_current_thread();
    ActivationAmaxCollector::record("k", &x).unwrap();
    let m = ActivationAmaxCollector::take();
    assert_eq!(
        m.get("k").copied(),
        Some(4.0),
        "armed record captures max|x|"
    );

    // Disarmed again => back to no-op.
    ActivationAmaxCollector::disarm_current_thread();
    ActivationAmaxCollector::record("k", &x).unwrap();
    assert!(
        ActivationAmaxCollector::take().is_empty(),
        "record after disarming must capture nothing"
    );
}

/// The fold is non-finite-preserving: a NaN sample must NOT be erased by a
/// finite sample for the same key, in EITHER order. Plain `f32::max` ignores
/// NaN, which would let a numerically degenerate run slip past the
/// persist-time non-finite guard.
#[test]
fn record_preserves_non_finite_max_in_both_orders() {
    let _g = CALIB_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    ActivationAmaxCollector::disarm_current_thread();
    let _ = ActivationAmaxCollector::take();
    ActivationAmaxCollector::arm_current_thread();

    let finite = MxArray::from_float32(&[-4.0, 1.0, 2.0], &[3]).unwrap();
    let nan = MxArray::from_float32(&[f32::NAN, 0.5], &[2]).unwrap();

    // NaN first, then finite: the finite `max` must not erase the NaN.
    ActivationAmaxCollector::record("nan_then_finite", &nan).unwrap();
    ActivationAmaxCollector::record("nan_then_finite", &finite).unwrap();
    // Finite first, then NaN: the NaN must overwrite to a degenerate marker.
    ActivationAmaxCollector::record("finite_then_nan", &finite).unwrap();
    ActivationAmaxCollector::record("finite_then_nan", &nan).unwrap();

    ActivationAmaxCollector::disarm_current_thread();
    let m = ActivationAmaxCollector::take();
    assert!(
        m.get("nan_then_finite")
            .copied()
            .is_some_and(|v| !v.is_finite()),
        "NaN-then-finite must stay non-finite, got {:?}",
        m.get("nan_then_finite")
    );
    assert!(
        m.get("finite_then_nan")
            .copied()
            .is_some_and(|v| !v.is_finite()),
        "finite-then-NaN must become non-finite, got {:?}",
        m.get("finite_then_nan")
    );
}

/// `write_amax_into_config` sets `input_amax` on the matching per-layer
/// quantization entries (every collected key homes here, so the completeness
/// guard writes), leaves non-collected config entries (mxfp4 FFN) untouched,
/// and preserves the rest of the config. (A collected key with NO homing entry
/// is a distinct failure exercised at the `persist_amax_if_any` layer.)
#[test]
fn write_amax_into_config_sets_input_amax() {
    let path = std::env::temp_dir().join(format!(
        "mlx_calib_cfg_{}_{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));

    let initial = serde_json::json!({
        "model_type": "qwen3_5",
        "hidden_size": 128,
        "quantization": {
            "mode": "mxfp8",
            "group_size": 32,
            "layers.0.self_attn.q_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
            "layers.0.self_attn.k_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
            "layers.0.mlp.gate_proj": {"bits": 4, "group_size": 32, "mode": "mxfp4"}
        }
    });
    std::fs::write(&path, serde_json::to_string_pretty(&initial).unwrap()).unwrap();

    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 12.5f32);
    amax.insert("layers.0.self_attn.k_proj".to_string(), 3.25f32);

    write_amax_into_config(&path, &amax).unwrap();

    let after: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let q = &after["quantization"];

    assert_eq!(
        q["layers.0.self_attn.q_proj"]["input_amax"]
            .as_f64()
            .unwrap() as f32,
        12.5
    );
    assert_eq!(
        q["layers.0.self_attn.k_proj"]["input_amax"]
            .as_f64()
            .unwrap() as f32,
        3.25
    );
    // Existing fields on a touched entry are intact.
    assert_eq!(q["layers.0.self_attn.q_proj"]["bits"], 8);
    assert_eq!(q["layers.0.self_attn.q_proj"]["mode"], "mxfp8");
    // Untouched entry keeps its fields and gains no input_amax.
    assert!(q["layers.0.mlp.gate_proj"].get("input_amax").is_none());
    assert_eq!(q["layers.0.mlp.gate_proj"]["mode"], "mxfp4");
    // Rest of the config preserved.
    assert_eq!(after["model_type"], "qwen3_5");
    assert_eq!(after["hidden_size"], 128);
    assert_eq!(q["mode"], "mxfp8");

    let _ = std::fs::remove_file(&path);
}

/// `write_amax_into_config` is config-entry-driven: it maps RAW/WRAPPED
/// config keys back to the STRIPPED collector keys, and fans the MERGED
/// GDN input-projection amax (`in_proj_qkvz`) out to BOTH split config
/// entries (`in_proj_qkv`, `in_proj_z`). Non-site / uncollected entries
/// (mxfp4 FFN, affine in_proj_a) gain no `input_amax`.
#[test]
fn write_amax_into_config_maps_wrapped_and_merged_keys() {
    let path = std::env::temp_dir().join(format!(
        "mlx_calib_wrapmerge_{}_{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));

    // Config entries are RAW/WRAPPED (as the nvidia config.json stores them)
    // and the GDN input projection is SPLIT into in_proj_qkv / in_proj_z.
    let initial = serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": {
            "mode": "mxfp8",
            "group_size": 32,
            "language_model.model.layers.0.self_attn.q_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
            "language_model.model.layers.0.linear_attn.in_proj_qkv": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
            "language_model.model.layers.0.linear_attn.in_proj_z": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
            "language_model.model.layers.0.linear_attn.out_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
            "language_model.model.layers.0.mlp.gate_proj": {"bits": 4, "group_size": 32, "mode": "mxfp4"},
            "language_model.model.layers.0.linear_attn.in_proj_a": {"bits": 8, "group_size": 64, "mode": "affine"}
        }
    });
    std::fs::write(&path, serde_json::to_string_pretty(&initial).unwrap()).unwrap();

    // Collected map uses STRIPPED keys, and the GDN input projection is
    // recorded under the MERGED key in_proj_qkvz.
    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 3.0f32);
    amax.insert("layers.0.linear_attn.in_proj_qkvz".to_string(), 5.0f32);
    amax.insert("layers.0.linear_attn.out_proj".to_string(), 2.0f32);

    write_amax_into_config(&path, &amax).unwrap();

    let after: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let q = &after["quantization"];

    let amax_of = |k: &str| -> Option<f32> { q[k]["input_amax"].as_f64().map(|v| v as f32) };

    // Wrapped attn q_proj -> stripped source -> 3.0.
    assert_eq!(
        amax_of("language_model.model.layers.0.self_attn.q_proj"),
        Some(3.0)
    );
    // Merged in_proj_qkvz amax fans out to BOTH split entries -> 5.0.
    assert_eq!(
        amax_of("language_model.model.layers.0.linear_attn.in_proj_qkv"),
        Some(5.0)
    );
    assert_eq!(
        amax_of("language_model.model.layers.0.linear_attn.in_proj_z"),
        Some(5.0)
    );
    // out_proj direct -> 2.0.
    assert_eq!(
        amax_of("language_model.model.layers.0.linear_attn.out_proj"),
        Some(2.0)
    );
    // mxfp4 FFN + affine in_proj_a have no collected amax -> untouched.
    assert_eq!(amax_of("language_model.model.layers.0.mlp.gate_proj"), None);
    assert_eq!(
        amax_of("language_model.model.layers.0.linear_attn.in_proj_a"),
        None
    );
    // Existing fields intact; top-level scalars untouched.
    assert_eq!(
        q["language_model.model.layers.0.self_attn.q_proj"]["bits"],
        8
    );
    assert_eq!(q["mode"], "mxfp8");
    assert_eq!(after["model_type"], "qwen3_5");

    let _ = std::fs::remove_file(&path);
}

/// An HF-sourced config can carry both aliases as equal clones, and the
/// loader rejects a config whose two disagree, so `write_amax_into_config`
/// must calibrate BOTH.
#[test]
fn write_amax_into_config_updates_both_aliases() {
    let path = std::env::temp_dir().join(format!(
        "mlx_calib_dualalias_{}_{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));

    let block = serde_json::json!({
        "mode": "mxfp8",
        "group_size": 32,
        "language_model.model.layers.0.self_attn.q_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
        "language_model.model.layers.0.linear_attn.in_proj_qkv": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
        "language_model.model.layers.0.linear_attn.in_proj_z": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
        "language_model.model.layers.0.mlp.gate_proj": {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    });
    let initial = serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": block,
        "quantization_config": block,
    });
    std::fs::write(&path, serde_json::to_string_pretty(&initial).unwrap()).unwrap();

    // Collected map: STRIPPED keys, GDN input projection under MERGED key.
    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 3.0f32);
    amax.insert("layers.0.linear_attn.in_proj_qkvz".to_string(), 5.0f32);

    write_amax_into_config(&path, &amax).unwrap();

    let after: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();

    // Assert the SAME calibration landed in BOTH aliases.
    for alias in ["quantization", "quantization_config"] {
        let q = &after[alias];
        let amax_of = |k: &str| -> Option<f32> { q[k]["input_amax"].as_f64().map(|v| v as f32) };

        assert_eq!(
            amax_of("language_model.model.layers.0.self_attn.q_proj"),
            Some(3.0),
            "{alias}: q_proj must be calibrated to 3.0"
        );
        // Merged in_proj_qkvz fans out to BOTH split entries -> 5.0.
        assert_eq!(
            amax_of("language_model.model.layers.0.linear_attn.in_proj_qkv"),
            Some(5.0),
            "{alias}: in_proj_qkv fanout -> 5.0"
        );
        assert_eq!(
            amax_of("language_model.model.layers.0.linear_attn.in_proj_z"),
            Some(5.0),
            "{alias}: in_proj_z fanout -> 5.0"
        );
        // mxfp4 FFN has no collected amax -> untouched.
        assert_eq!(
            amax_of("language_model.model.layers.0.mlp.gate_proj"),
            None,
            "{alias}: mxfp4 gate_proj must gain no input_amax"
        );
    }
    // Rest of the config preserved.
    assert_eq!(after["model_type"], "qwen3_5");

    let _ = std::fs::remove_file(&path);
}

/// `write_amax_into_config` writes ATOMICALLY: it replaces `config.json`
/// via a temp-file + `rename`, so on success the target holds the complete
/// calibrated JSON and NO temp file is left behind in the directory (a crash
/// mid-write could only ever leave the old file or the full new one, never a
/// truncated config).
#[test]
fn write_amax_into_config_is_atomic_leaves_no_temp_file() {
    // A dedicated dir so we can scan it for stray temp files afterwards.
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_atomic_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("config.json");

    let initial = serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": {
            "mode": "mxfp8",
            "layers.0.self_attn.q_proj": {"bits": 8, "mode": "mxfp8"}
        }
    });
    std::fs::write(&path, serde_json::to_string_pretty(&initial).unwrap()).unwrap();

    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 7.5f32);

    write_amax_into_config(&path, &amax).unwrap();

    // The target is the fully-written new config (in place, valid JSON).
    let after: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(
        after["quantization"]["layers.0.self_attn.q_proj"]["input_amax"]
            .as_f64()
            .unwrap() as f32,
        7.5
    );
    assert_eq!(after["model_type"], "qwen3_5");

    // No sibling temp file was left behind — exactly one file (config.json).
    let leftovers: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        leftovers,
        vec!["config.json".to_string()],
        "atomic write must leave only config.json, found: {leftovers:?}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// `is_activation_fp8_site` matches ONLY the 6 nvidia-recipe attn/GDN
/// activation-fp8 sites (incl. the merged `in_proj_qkvz`), and never the
/// mxfp4 FFN, tied lm_head, affine GDN a/b, or MoE gate projections.
#[test]
fn is_activation_fp8_site_matches_only_attn_gdn() {
    for k in [
        "layers.0.self_attn.q_proj",
        "layers.3.self_attn.k_proj",
        "layers.7.self_attn.v_proj",
        "layers.12.self_attn.o_proj",
        "layers.0.linear_attn.in_proj_qkvz",
        "layers.5.linear_attn.out_proj",
    ] {
        assert!(
            is_activation_fp8_site(k),
            "{k} must be an activation-fp8 site"
        );
    }
    for k in [
        "layers.0.mlp.gate_proj",
        "layers.0.mlp.down_proj",
        "lm_head",
        "layers.0.linear_attn.in_proj_ba",
        "layers.0.linear_attn.in_proj_a",
        "layers.0.mlp.gate",
    ] {
        assert!(!is_activation_fp8_site(k), "{k} must NOT be a site");
    }
}
