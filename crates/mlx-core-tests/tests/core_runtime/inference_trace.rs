use mlx_core::inference_trace::{env_flag_value_enabled, env_flag_value_or_default};

#[test]
fn env_flag_value_enabled_accepts_only_explicit_truthy_values() {
    for value in ["1", "true", "TRUE", " yes ", "On"] {
        assert!(env_flag_value_enabled(value), "{value:?} should enable");
    }

    for value in ["", "0", "false", "no", "off", "abc", "enabled", "2"] {
        assert!(
            !env_flag_value_enabled(value),
            "{value:?} should not enable"
        );
    }
}

#[test]
fn env_flag_value_or_default_uses_default_only_when_unset() {
    assert!(env_flag_value_or_default(None, true));
    assert!(!env_flag_value_or_default(None, false));
    assert!(env_flag_value_or_default(Some("on"), false));
    assert!(!env_flag_value_or_default(Some("abc"), true));
}
