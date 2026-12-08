use mlx_core::array::MxArray;
use mlx_core::optimizers::AdamW;
use mlx_core::training_state::ModelThreadTrainingState;

#[test]
fn new_initializes_counters_to_zero_and_caches_to_none() {
    let state = ModelThreadTrainingState::new(1e-4, 1, None, None, 100, 5, false, true, None);
    assert_eq!(state.step, 0);
    assert_eq!(state.micro_step, 0);
    assert_eq!(state.nan_gradient_count, 0);
    assert_eq!(state.consecutive_nan_count, 0);
    assert!(state.accumulated_gradients.is_none());
    assert!(state.cached_prompt_tokens.is_none());
    assert!(state.cached_completion_tokens.is_none());
    assert!(state.cached_completion_logprobs.is_none());
    assert!(state.optimizer.is_none());
    assert_eq!(state.learning_rate, 1e-4);
    assert_eq!(state.grad_accumulation_steps, 1);
    assert_eq!(state.max_nan_gradients, 100);
    assert_eq!(state.emergency_save_threshold, 5);
    assert!(!state.verbose_nan_detection);
    assert!(state.gradient_checkpointing);
}

#[test]
fn clear_generation_cache_drops_all_three_caches() {
    let mut state = ModelThreadTrainingState::new(1e-4, 1, None, None, 100, 5, false, true, None);
    state.cached_prompt_tokens = Some(vec![]);
    state.cached_completion_tokens = Some(vec![]);
    state.cached_completion_logprobs = Some(vec![]);
    state.clear_generation_cache();
    assert!(state.cached_prompt_tokens.is_none());
    assert!(state.cached_completion_tokens.is_none());
    assert!(state.cached_completion_logprobs.is_none());
}

#[test]
fn bump_skipped_step_increments_step_and_clears_cache() {
    // Mirrors the BumpSkippedStep command handler logic.
    let mut state = ModelThreadTrainingState::new(1e-4, 1, None, None, 100, 5, false, true, None);
    state.step = 3;
    state.cached_prompt_tokens = Some(vec![]);
    state.cached_completion_tokens = Some(vec![]);
    state.cached_completion_logprobs = Some(vec![]);

    // BumpSkippedStep: clear_generation_cache + step += 1
    state.clear_generation_cache();
    state.step += 1;

    assert_eq!(state.step, 4);
    assert!(state.cached_prompt_tokens.is_none());
    assert!(state.cached_completion_tokens.is_none());
    assert!(state.cached_completion_logprobs.is_none());
}

#[test]
fn new_accepts_adamw_optimizer() {
    let adamw = AdamW::new(
        Some(1e-4),
        Some(0.9),
        Some(0.999),
        Some(1e-8),
        Some(0.01),
        Some(true),
    );
    let state =
        ModelThreadTrainingState::new(1e-4, 1, None, None, 100, 5, false, true, Some(adamw));
    assert!(state.optimizer.is_some());
    assert_eq!(state.optimizer.as_ref().unwrap().get_step(), 0);
}

// =========================================================================
// Helpers shared by save/load round-trip tests
// =========================================================================

fn make_adamw() -> AdamW {
    AdamW::new(
        Some(1e-4),
        Some(0.9),
        Some(0.999),
        Some(1e-8),
        Some(0.01),
        Some(false),
    )
}

fn make_training_state_with_adamw() -> ModelThreadTrainingState {
    let adamw = make_adamw();
    ModelThreadTrainingState::new(1e-4, 1, None, None, 100, 5, false, false, Some(adamw))
}

/// Create a unique temp path under /tmp for test files.
fn tmp_path(name: &str) -> String {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    format!("/tmp/mlx_test_{}_{}.safetensors", name, unique)
}

/// Write a minimal safetensors file for negative tests.
///
/// `metadata` is the JSON value for `__metadata__` (may be `None`).
/// `tensors` are written as F32 scalars keyed by name.
fn write_test_safetensors(
    path: &str,
    metadata: Option<serde_json::Value>,
    tensors: &[(&str, f32)],
) {
    let mut tensor_map = std::collections::HashMap::new();
    for (key, val) in tensors {
        let arr = MxArray::from_float32(&[*val], &[1]).unwrap();
        tensor_map.insert(key.to_string(), arr);
    }
    mlx_core::utils::safetensors::save_safetensors(path, &mut tensor_map, metadata).unwrap();
}

// =========================================================================
// Test 1: Happy path round-trip
// =========================================================================

#[test]
fn save_load_round_trip_restores_step_and_moments() {
    use std::collections::HashSet;

    let path_str = tmp_path("round_trip");
    let path_str = path_str.as_str();

    // Build a state with TWO updated parameters so the key set is
    // non-trivial and we can catch silent re-ordering / dropped keys.
    let mut ts = make_training_state_with_adamw();
    let param_w = MxArray::from_float32(&[1.0f32, 2.0, 3.0], &[3]).unwrap();
    let grad_w = MxArray::from_float32(&[0.1f32, 0.2, 0.3], &[3]).unwrap();
    let param_b = MxArray::from_float32(&[0.5f32, -0.5], &[2]).unwrap();
    let grad_b = MxArray::from_float32(&[0.4f32, -0.4], &[2]).unwrap();
    let opt = ts.optimizer.as_mut().unwrap();
    let _updated = opt
        .update_batch(
            vec!["weight".to_string(), "bias".to_string()],
            vec![&param_w, &param_b],
            vec![&grad_w, &grad_b],
        )
        .unwrap();
    let saved_step = opt.get_step();
    assert_eq!(saved_step, 1);

    // Capture the exact saved moment values so we can compare post-load.
    let saved_keys: HashSet<String> = opt.get_state_keys().into_iter().collect();
    assert_eq!(
        saved_keys,
        ["weight".to_string(), "bias".to_string()]
            .into_iter()
            .collect::<HashSet<_>>()
    );

    fn moment_values(arr: &MxArray, len: usize) -> Vec<f32> {
        arr.eval();
        (0..len).map(|i| arr.item_at_float32(i).unwrap()).collect()
    }
    let saved_m_w = moment_values(&opt.get_first_moment("weight".into()).unwrap(), 3);
    let saved_v_w = moment_values(&opt.get_second_moment("weight".into()).unwrap(), 3);
    let saved_m_b = moment_values(&opt.get_first_moment("bias".into()).unwrap(), 2);
    let saved_v_b = moment_values(&opt.get_second_moment("bias".into()).unwrap(), 2);

    // Sanity: first moment = (1-β1)*grad = 0.1 * grad, so should be non-zero
    // wherever grad is non-zero. Guards against a regression that silently
    // saves all-zero tensors.
    assert!(saved_m_w.iter().any(|x| x.abs() > 1e-6));
    assert!(saved_v_w.iter().any(|x| x.abs() > 1e-9));

    // Save.
    ts.save_optimizer_state_sync(path_str).unwrap();

    // Load into a fresh state.
    let mut ts2 = make_training_state_with_adamw();
    ts2.load_optimizer_state_sync(path_str).unwrap();

    let opt2 = ts2.optimizer.as_ref().unwrap();

    // (a) step matches exactly.
    assert_eq!(opt2.get_step(), saved_step);

    // (b) exact key-set equality — no extras, no drops.
    let loaded_keys: HashSet<String> = opt2.get_state_keys().into_iter().collect();
    assert_eq!(
        loaded_keys, saved_keys,
        "loaded optimizer key set must match saved set"
    );

    // (c) first moment `m` values match exactly (both params).
    let loaded_m_w = moment_values(&opt2.get_first_moment("weight".into()).unwrap(), 3);
    let loaded_m_b = moment_values(&opt2.get_first_moment("bias".into()).unwrap(), 2);
    assert_eq!(loaded_m_w, saved_m_w, "first moment `m` for weight");
    assert_eq!(loaded_m_b, saved_m_b, "first moment `m` for bias");

    // (d) second moment `v` values match exactly (both params).
    let loaded_v_w = moment_values(&opt2.get_second_moment("weight".into()).unwrap(), 3);
    let loaded_v_b = moment_values(&opt2.get_second_moment("bias".into()).unwrap(), 2);
    assert_eq!(loaded_v_w, saved_v_w, "second moment `v` for weight");
    assert_eq!(loaded_v_b, saved_v_b, "second moment `v` for bias");
}

// =========================================================================
// Test 2: Missing metadata rejected
// =========================================================================

#[test]
fn load_missing_metadata_returns_error() {
    let path_str = tmp_path("missing_meta");
    let path_str = path_str.as_str();

    write_test_safetensors(path_str, None, &[("weight.m", 1.0), ("weight.v", 1.0)]);

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    assert!(
        msg.contains("metadata") || msg.contains("not a recognized"),
        "expected 'metadata' in error, got: {msg}"
    );
}

// =========================================================================
// Test 3: Wrong format metadata rejected
// =========================================================================

#[test]
fn load_wrong_format_returns_error() {
    let path_str = tmp_path("wrong_format");
    let path_str = path_str.as_str();

    write_test_safetensors(
        path_str,
        Some(serde_json::json!({"format": "mlx", "step": "5"})),
        &[("weight.m", 1.0), ("weight.v", 1.0)],
    );

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    assert!(
        msg.contains("format"),
        "expected 'format' in error, got: {msg}"
    );
}

// =========================================================================
// Test 4: Missing `step` metadata rejected
// =========================================================================

#[test]
fn load_missing_step_returns_error() {
    let path_str = tmp_path("missing_step");
    let path_str = path_str.as_str();

    write_test_safetensors(
        path_str,
        Some(serde_json::json!({"format": "adamw_optimizer_state"})),
        &[("weight.m", 1.0), ("weight.v", 1.0)],
    );

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    assert!(msg.contains("step"), "expected 'step' in error, got: {msg}");
}

// =========================================================================
// Test 5: Unparseable `step` metadata rejected
// =========================================================================

#[test]
fn load_unparseable_step_returns_error() {
    let path_str = tmp_path("bad_step");
    let path_str = path_str.as_str();

    write_test_safetensors(
        path_str,
        Some(serde_json::json!({"format": "adamw_optimizer_state", "step": "not-an-integer"})),
        &[("weight.m", 1.0), ("weight.v", 1.0)],
    );

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    assert!(
        msg.contains("step") || msg.contains("integer") || msg.contains("valid"),
        "expected step parse error, got: {msg}"
    );
}

// =========================================================================
// Test 6: Orphan tensor (no .m/.v suffix) rejected
// =========================================================================

#[test]
fn load_orphan_tensor_key_returns_error() {
    let path_str = tmp_path("orphan_key");
    let path_str = path_str.as_str();

    write_test_safetensors(
        path_str,
        Some(serde_json::json!({"format": "adamw_optimizer_state", "step": "1"})),
        &[("weight.m", 1.0), ("weight.v", 1.0), ("foo.bar", 1.0)],
    );

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    assert!(
        msg.contains("foo.bar")
            || msg.contains("unexpected")
            || msg.contains(".m")
            || msg.contains(".v"),
        "expected orphan key error mentioning 'foo.bar', got: {msg}"
    );
}

// =========================================================================
// Test 7: Unpaired .m without .v rejected
// =========================================================================

#[test]
fn load_unpaired_m_without_v_returns_error() {
    let path_str = tmp_path("unpaired_m");
    let path_str = path_str.as_str();

    write_test_safetensors(
        path_str,
        Some(serde_json::json!({"format": "adamw_optimizer_state", "step": "1"})),
        &[("weight.m", 1.0)], // missing weight.v
    );

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    assert!(
        msg.contains("weight")
            || msg.contains(".v")
            || msg.contains("pair")
            || msg.contains("missing"),
        "expected unpaired moment error, got: {msg}"
    );
}

// =========================================================================
// Test 8: NaN in loaded moment rejected
// =========================================================================

#[test]
fn load_nan_moment_returns_error() {
    let path_str = tmp_path("nan_moment");
    let path_str = path_str.as_str();

    write_test_safetensors(
        path_str,
        Some(serde_json::json!({"format": "adamw_optimizer_state", "step": "1"})),
        &[("weight.m", f32::NAN), ("weight.v", 1.0)],
    );

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    assert!(
        msg.contains("nan") || msg.contains("inf") || msg.contains("corrupt"),
        "expected NaN/Inf error, got: {msg}"
    );
}

// =========================================================================
// Test 8b: Empty param name (literal ".m" key) rejected
// =========================================================================

#[test]
fn load_empty_param_name_returns_error() {
    // A tensor keyed literally ".m" strips to an empty param name. Even
    // though it has the right suffix, accepting it would create an
    // optimizer state entry with an empty name, which can never match
    // any real parameter.
    let path_str = tmp_path("empty_param");
    let path_str = path_str.as_str();

    write_test_safetensors(
        path_str,
        Some(serde_json::json!({"format": "adamw_optimizer_state", "step": "1"})),
        &[(".m", 1.0), (".v", 1.0)],
    );

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    assert!(
        msg.contains("empty") && msg.contains("param"),
        "expected empty-param-name error, got: {msg}"
    );
}

// =========================================================================
// Test 8c: Wrong JSON type for `format` / `step` metadata rejected
// =========================================================================

#[test]
fn load_non_string_format_returns_error() {
    // Metadata field `format` exists but is not a string. The error must
    // distinguish "wrong type" from "missing", or the user wastes time
    // debugging the wrong thing.
    let path_str = tmp_path("non_string_format");
    let path_str = path_str.as_str();

    write_test_safetensors(
        path_str,
        Some(serde_json::json!({"format": 42, "step": "1"})),
        &[("weight.m", 1.0), ("weight.v", 1.0)],
    );

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    // Must report wrong-type explicitly, not the old missing-field wording.
    assert!(
        msg.contains("must be a string") && msg.contains("format"),
        "expected wrong-type error for 'format' mentioning 'must be a string', got: {msg}"
    );
    assert!(
        !msg.contains("missing required"),
        "should not report 'missing required' for a present-but-wrong-type field, got: {msg}"
    );
}

#[test]
fn load_non_string_step_returns_error() {
    // Metadata field `step` exists but is a JSON number rather than the
    // string we serialize. Must report wrong-type, not "missing".
    let path_str = tmp_path("non_string_step");
    let path_str = path_str.as_str();

    write_test_safetensors(
        path_str,
        Some(serde_json::json!({"format": "adamw_optimizer_state", "step": 1})),
        &[("weight.m", 1.0), ("weight.v", 1.0)],
    );

    let mut ts = make_training_state_with_adamw();
    let err = ts.load_optimizer_state_sync(path_str).unwrap_err();
    let msg = err.reason.to_lowercase();
    // Must report wrong-type explicitly, not the old missing-field or
    // unparseable-integer wording.
    assert!(
        msg.contains("must be a string") && msg.contains("step"),
        "expected wrong-type error for 'step' mentioning 'must be a string', got: {msg}"
    );
    assert!(
        !msg.contains("missing required"),
        "should not report 'missing required' for a present-but-wrong-type field, got: {msg}"
    );
    assert!(
        !msg.contains("not a valid i64"),
        "should not report 'not a valid i64' before the type check rejects the field, got: {msg}"
    );
}

// =========================================================================
// Test 9: SGD (optimizer=None) is a no-op even if file doesn't exist
// =========================================================================

#[test]
fn load_sgd_no_op_returns_ok() {
    // ModelThreadTrainingState with no optimizer — load_optimizer_state_sync
    // must return Ok(()) without touching the (non-existent) file.
    let mut ts = ModelThreadTrainingState::new(1e-4, 1, None, None, 100, 5, false, false, None);
    let result = ts.load_optimizer_state_sync("/nonexistent/path/that/does_not_exist.safetensors");
    assert!(
        result.is_ok(),
        "SGD no-op should return Ok(()), got: {result:?}"
    );
}
