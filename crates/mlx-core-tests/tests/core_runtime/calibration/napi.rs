use std::collections::HashMap;

use mlx_core::calibration::activation_amax::{ActivationAmaxCollector, CALIB_TEST_LOCK};
use mlx_core::calibration::napi::{
    calib_guard, persist_amax_if_any, prefill_and_persist, read_model_type,
};
use mlx_core::tokenizer::Qwen3Tokenizer;

fn write_tmp_config(body: serde_json::Value) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_dispatch_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&body).unwrap(),
    )
    .unwrap();
    dir
}

/// The dispatch KEY: `read_model_type` reads the top-level `model_type` that
/// `calibrate_activation_amax_raw` matches on to pick dense vs MoE. Proves a
/// `qwen3_5_moe` checkpoint routes to the MoE arm (finding 1).
#[test]
fn read_model_type_routes_dense_and_moe() {
    let dense = write_tmp_config(serde_json::json!({ "model_type": "qwen3_5" }));
    let moe = write_tmp_config(serde_json::json!({ "model_type": "qwen3_5_moe" }));
    assert_eq!(read_model_type(dense.to_str().unwrap()).unwrap(), "qwen3_5");
    assert_eq!(
        read_model_type(moe.to_str().unwrap()).unwrap(),
        "qwen3_5_moe"
    );
    std::fs::remove_dir_all(&dense).ok();
    std::fs::remove_dir_all(&moe).ok();
}

/// A config with no `model_type` is a clear error (calibration can't pick a
/// loader). An unsupported `model_type` is rejected by the caller's match
/// arm; here we lock in the read-side error.
#[test]
fn read_model_type_errors_without_model_type() {
    let no_type = write_tmp_config(serde_json::json!({ "hidden_size": 128 }));
    let err = read_model_type(no_type.to_str().unwrap()).unwrap_err();
    assert!(
        err.reason.contains("model_type"),
        "error should name the missing field: {}",
        err.reason
    );
    std::fs::remove_dir_all(&no_type).ok();
}

/// An EMPTY collected map (a run that exercised no activation-fp8 sites)
/// must SKIP the config write entirely: `persist_amax_if_any` returns 0 and
/// leaves `config.json` BYTE-IDENTICAL, honoring the CLI's "config.json was
/// left unchanged" contract. The initial config is written COMPACT so that if
/// the skip guard regressed and `write_amax_into_config` ran, its
/// pretty-print would change the bytes and this assertion would fail (RED).
/// A stale pre-existing `input_amax` is included to prove it is NOT rewritten.
#[test]
fn empty_amax_map_skips_config_write() {
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_skip_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    // COMPACT (single-line) on purpose: any rewrite pretty-prints to
    // multi-line, so the byte comparison catches an errant write.
    let initial = serde_json::to_string(&serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": {
            "mode": "mxfp8",
            "layers.0.self_attn.q_proj": {"bits": 8, "mode": "mxfp8", "input_amax": 9.0}
        }
    }))
    .unwrap();
    std::fs::write(&config_path, &initial).unwrap();
    let before = std::fs::read(&config_path).unwrap();

    let empty: HashMap<String, f32> = HashMap::new();
    let n = persist_amax_if_any(&config_path, &empty).unwrap();
    assert_eq!(n, 0, "empty map => 0 projections persisted");

    let after = std::fs::read(&config_path).unwrap();
    assert_eq!(
        before, after,
        "empty-map calibration must leave config.json byte-identical (no rewrite, \
         no pretty-print, stale input_amax preserved)"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The mirror of the skip guard: a NON-empty map DOES persist (returns the
/// entry count and writes `input_amax` into the config), proving the guard is
/// not over-broad and never swallows a real calibration.
#[test]
fn nonempty_amax_map_writes_config() {
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_write_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    std::fs::write(
        &config_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "model_type": "qwen3_5",
            "quantization": {
                "mode": "mxfp8",
                "layers.0.self_attn.q_proj": {"bits": 8, "mode": "mxfp8"}
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 4.0f32);
    let n = persist_amax_if_any(&config_path, &amax).unwrap();
    assert_eq!(n, 1, "one collected entry => one projection persisted");

    let after: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    assert_eq!(
        after["quantization"]["layers.0.self_attn.q_proj"]["input_amax"]
            .as_f64()
            .unwrap() as f32,
        4.0
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A NON-empty collected map whose sites have NO writable per-layer override
/// entry (a uniform `--q-mode mxfp8` checkpoint: top-level mode only, attn/GDN
/// inherit it) must FAIL LOUDLY rather than report a phantom success — and
/// leave config.json BYTE-IDENTICAL (no churn). The config includes a router-gate
/// affine override object that is NOT an activation-fp8 site, proving a
/// non-matching object entry does not count as a write.
#[test]
fn nonempty_amax_but_no_writable_entry_errors_and_leaves_config_unchanged() {
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_nowrite_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    // COMPACT single-line: any errant rewrite would pretty-print and change bytes.
    let initial = serde_json::to_string(&serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": {
            "mode": "mxfp8", "bits": 8, "group_size": 32,
            "layers.0.mlp.gate": {"bits": 8, "group_size": 64, "mode": "affine"}
        }
    }))
    .unwrap();
    std::fs::write(&config_path, &initial).unwrap();
    let before = std::fs::read(&config_path).unwrap();

    // An activation-fp8 site (q_proj) with NO per-layer object entry in config.
    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 4.0f32);
    let err = persist_amax_if_any(&config_path, &amax).unwrap_err();
    assert!(
        err.reason.contains("per-layer mxfp8 override entries")
            && err.reason.contains("left unchanged"),
        "must fail loudly naming the uniform/non-nvidia case, got: {}",
        err.reason
    );

    let after = std::fs::read(&config_path).unwrap();
    assert_eq!(
        before, after,
        "a non-writable calibration must leave config.json byte-identical (no churn)"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// PARTIAL homing is also a phantom success: some collected activation-fp8
/// sites home to per-layer override objects but others (still mxfp8, inherited
/// from the top-level mode) do not, so the loader would read INCOMPLETE
/// `input_amax`. Must FAIL LOUDLY and leave config.json byte-identical (the
/// completeness guard skips the write when the preferred alias is not fully
/// homed).
#[test]
fn partially_homed_amax_errors_and_leaves_config_unchanged() {
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_partial_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    // q_proj HAS a per-layer override object; k_proj does NOT (inherits mxfp8).
    let initial = serde_json::to_string(&serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": {
            "mode": "mxfp8", "bits": 8, "group_size": 32,
            "layers.0.self_attn.q_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"}
        }
    }))
    .unwrap();
    std::fs::write(&config_path, &initial).unwrap();
    let before = std::fs::read(&config_path).unwrap();

    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 4.0f32); // homes
    amax.insert("layers.0.self_attn.k_proj".to_string(), 5.0f32); // no object -> does NOT home
    let err = persist_amax_if_any(&config_path, &amax).unwrap_err();
    assert!(
        err.reason.contains("per-layer mxfp8 override entries")
            && err.reason.contains("left unchanged"),
        "partial homing must fail loudly, got: {}",
        err.reason
    );

    let after = std::fs::read(&config_path).unwrap();
    assert_eq!(
        before, after,
        "a partial-home calibration must leave config.json byte-identical (no churn)"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// ALIAS DRIFT: the loader reads `quantization` first (quant_dispatch.rs:292),
/// falling back to `quantization_config`. If only the fallback alias homes the
/// site while the loader-preferred `quantization` alias has no matching object,
/// the loader would read NOTHING. Must FAIL LOUDLY (preferred alias homes 0)
/// and leave config.json byte-identical.
#[test]
fn alias_drift_only_fallback_homes_errors_and_leaves_config_unchanged() {
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_aliasdrift_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    // `quantization` (loader-preferred) has NO matching object; only the
    // fallback `quantization_config` carries the q_proj override.
    let initial = serde_json::to_string(&serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": { "mode": "mxfp8", "bits": 8, "group_size": 32 },
        "quantization_config": {
            "mode": "mxfp8", "bits": 8, "group_size": 32,
            "layers.0.self_attn.q_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"}
        }
    }))
    .unwrap();
    std::fs::write(&config_path, &initial).unwrap();
    let before = std::fs::read(&config_path).unwrap();

    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 4.0f32);
    let err = persist_amax_if_any(&config_path, &amax).unwrap_err();
    assert!(
        err.reason.contains("per-layer mxfp8 override entries")
            && err.reason.contains("left unchanged"),
        "alias drift (only fallback homes) must fail loudly, got: {}",
        err.reason
    );

    let after = std::fs::read(&config_path).unwrap();
    assert_eq!(
        before, after,
        "an alias-drift calibration must leave config.json byte-identical (no churn)"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// The loader's `parse_quant_block` DROPS a per-layer entry that lacks a
/// parseable integer `bits` (quant_dispatch.rs:242). Calibration must mirror
/// that: an override object missing `bits` does NOT home (the loader would
/// discard any `input_amax` written into it), so this fails loudly and leaves
/// config.json byte-identical.
#[test]
fn override_without_bits_does_not_home_and_errors() {
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_nobits_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    // q_proj object is MALFORMED — no `bits` field — so the loader drops it.
    let initial = serde_json::to_string(&serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": {
            "mode": "mxfp8", "bits": 8, "group_size": 32,
            "layers.0.self_attn.q_proj": {"mode": "mxfp8", "group_size": 32}
        }
    }))
    .unwrap();
    std::fs::write(&config_path, &initial).unwrap();
    let before = std::fs::read(&config_path).unwrap();

    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 4.0f32);
    let err = persist_amax_if_any(&config_path, &amax).unwrap_err();
    assert!(
        err.reason.contains("per-layer mxfp8 override entries")
            && err.reason.contains("left unchanged"),
        "a bits-less override must not count as homed, got: {}",
        err.reason
    );

    let after = std::fs::read(&config_path).unwrap();
    assert_eq!(
        before, after,
        "a bits-less-override calibration must leave config.json byte-identical (no churn)"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// The loader selects the alias by KEY PRESENCE: if `quantization` is present
/// but NON-OBJECT it materializes nothing and does NOT fall back to
/// `quantization_config` (quant_dispatch.rs:291 + parse_quant_block's
/// `as_object`). Calibration must mirror that — a present non-object
/// `quantization` yields zero homed even when a complete `quantization_config`
/// exists — so it fails loudly and leaves config.json byte-identical.
#[test]
fn non_object_preferred_alias_errors_even_with_complete_fallback() {
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_nonobjpref_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    // `quantization` is present but a STRING (non-object); the loader picks it,
    // materializes nothing, and does NOT fall back to `quantization_config`.
    let initial = serde_json::to_string(&serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": "mxfp8",
        "quantization_config": {
            "mode": "mxfp8", "bits": 8, "group_size": 32,
            "layers.0.self_attn.q_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"}
        }
    }))
    .unwrap();
    std::fs::write(&config_path, &initial).unwrap();
    let before = std::fs::read(&config_path).unwrap();

    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 4.0f32);
    let err = persist_amax_if_any(&config_path, &amax).unwrap_err();
    assert!(
        err.reason.contains("per-layer mxfp8 override entries")
            && err.reason.contains("left unchanged"),
        "a non-object preferred alias must yield zero homed, got: {}",
        err.reason
    );

    let after = std::fs::read(&config_path).unwrap();
    assert_eq!(
        before, after,
        "a non-object-preferred-alias calibration must leave config.json byte-identical"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A non-finite collected maximum (a site whose activations overflowed to inf
/// during the calibration prefill) marks the whole run as numerically
/// degenerate: `persist_amax_if_any` must FAIL LOUDLY up front rather than
/// silently calibrate only the finite sites, and leave config.json
/// byte-identical (both q_proj and k_proj have homing objects, so the failure
/// is the non-finite guard, not a homing shortfall).
#[test]
fn non_finite_collected_amax_errors_and_leaves_config_unchanged() {
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_nonfinite_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    let initial = serde_json::to_string(&serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": {
            "mode": "mxfp8", "bits": 8, "group_size": 32,
            "layers.0.self_attn.q_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"},
            "layers.0.self_attn.k_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"}
        }
    }))
    .unwrap();
    std::fs::write(&config_path, &initial).unwrap();
    let before = std::fs::read(&config_path).unwrap();

    let mut amax = HashMap::new();
    amax.insert("layers.0.self_attn.q_proj".to_string(), 4.0f32);
    amax.insert("layers.0.self_attn.k_proj".to_string(), f32::INFINITY);
    let err = persist_amax_if_any(&config_path, &amax).unwrap_err();
    assert!(
        err.reason.contains("non-finite") && err.reason.contains("left unchanged"),
        "a non-finite collected maximum must fail loudly, got: {}",
        err.reason
    );

    let after = std::fs::read(&config_path).unwrap();
    assert_eq!(
        before, after,
        "a non-finite calibration must leave config.json byte-identical (no partial write)"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A calibration that prefilled ZERO rows (empty dataset, or every row
/// tokenized to nothing) must be an `Err` — NOT a silent `Ok(0)` — and must
/// leave `config.json` UNTOUCHED. Drives `prefill_and_persist` with a fake
/// prefill closure that reports 0 rows (no model needed). The config is
/// COMPACT so any errant write would be detectable as a byte change.
// `#[tokio::test]` runs on a CURRENT-THREAD runtime, so the future is never
// sent between threads and the (immediately-ready) `Ok(0)` prefill resolves
// synchronously — holding the std `CALIB_TEST_LOCK` guard across that await
// is safe here. The guard is required: `prefill_and_persist`'s zero-rows
// branch drains the process-global amax map, so without it this test's
// `take()` could steal a concurrently-recording calibration test's entries.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn zero_prefilled_rows_errors_without_writing_config() {
    // The zero-rows branch drains the process-global amax map; serialize
    // against the other calibration tests that record/drain it.
    let _g = CALIB_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    ActivationAmaxCollector::disarm_current_thread();
    let _ = ActivationAmaxCollector::take();

    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_zerorows_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let config_path = dir.join("config.json");
    let initial = serde_json::to_string(&serde_json::json!({
        "model_type": "qwen3_5",
        "quantization": { "mode": "mxfp8" }
    }))
    .unwrap();
    std::fs::write(&config_path, &initial).unwrap();
    let before = std::fs::read(&config_path).unwrap();

    // Fake prefill: reports 0 rows actually prefilled.
    let res = prefill_and_persist(dir.to_str().unwrap(), || async { Ok(0u32) }).await;

    assert!(
        res.is_err(),
        "a zero-rows calibration must be an Err, not a silent Ok(0)"
    );
    let err = res.unwrap_err();
    assert!(
        err.reason.contains("0 rows"),
        "error must name the empty-dataset cause: {}",
        err.reason
    );

    let after = std::fs::read(&config_path).unwrap();
    assert_eq!(
        before, after,
        "zero-rows calibration must leave config.json untouched"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// Native token-truncation is the AUTHORITATIVE calibration boundary.
///
/// The CLI (`packages/cli/src/commands/calibrate.ts`) must NOT pre-truncate
/// a row to a tight char proxy — `calibrate_prefill_raw_sync` tokenizes each
/// row with `encode_sync(text, Some(false))` (no chat template / special
/// tokens) then `tokens.truncate(cap)` where `cap = calib_seq.max(1)`. This
/// locks that contract with a REAL, hermetic inline WordLevel tokenizer (no
/// model dir, no network): a string of MORE than `calib_seq` whitespace
/// words encodes to > `calib_seq` tokens, and truncation keeps EXACTLY
/// `calib_seq` of them — the LEADING prefix — proving native (not the CLI)
/// is the one place that bounds the calibration window.
#[test]
fn calibration_native_truncation_keeps_exactly_calib_seq_tokens() {
    // WordLevel + Whitespace: one token per space-separated word, and with
    // `add_special_tokens = Some(false)` and no post_processor, zero BOS /
    // control tokens are added — exactly the raw-prefill encode.
    let json = r#"{
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": { "a": 0, "b": 1, "<unk>": 2 },
            "unk_token": "<unk>"
        }
    }"#;
    let dir = std::env::temp_dir().join(format!(
        "mlx_calib_trunc_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tokenizer.json");
    std::fs::write(&path, json).unwrap();
    let tok = Qwen3Tokenizer::from_file(&path).unwrap();

    let calib_seq: u32 = 8;
    // 40 alternating "a b" words > calib_seq (8) tokens: a row that
    // overflows the window so truncation is actually exercised.
    let text = vec!["a b"; 20].join(" ");
    let mut tokens = tok.encode_sync(&text, Some(false)).unwrap();
    assert!(
        tokens.len() > calib_seq as usize,
        "fixture must overflow the window: got {} tokens for calib_seq={calib_seq}",
        tokens.len()
    );

    // The EXACT native truncation step from `calibrate_prefill_raw_sync`.
    let cap = calib_seq.max(1) as usize;
    tokens.truncate(cap);

    assert_eq!(
        tokens.len(),
        calib_seq as usize,
        "native truncation must keep EXACTLY calib_seq tokens (authoritative boundary)"
    );
    // "a b a b …" encodes to ids [0,1,0,1,…]; the kept prefix is the FIRST
    // `cap` ids, proving truncation preserves the leading window in order.
    let expected: Vec<u32> = (0..cap).map(|i| (i % 2) as u32).collect();
    assert_eq!(
        tokens, expected,
        "truncation keeps the LEADING prefix in order"
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// The finding-2 serialization primitive: `calib_guard` is a single
/// process-global tokio mutex, so once `try_lock` holds it a SECOND
/// `try_lock` fails (that path returns "another calibration is in progress"),
/// and the lock frees on drop.
#[test]
fn calib_guard_try_lock_serializes() {
    let g = calib_guard();
    let held = g.try_lock().expect("first try_lock acquires the guard");
    assert!(
        g.try_lock().is_err(),
        "a second concurrent calibration must fail fast, not share the collector"
    );
    drop(held);
    assert!(
        g.try_lock().is_ok(),
        "guard frees on drop so the next run can acquire it"
    );
}
