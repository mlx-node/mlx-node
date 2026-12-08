use mlx_core::host_form_factor::host_form_factor;

#[test]
fn answers_one_allowed_value_and_keeps_it() {
    let first = host_form_factor();
    if cfg!(target_os = "macos") {
        assert!(matches!(first, Some("laptop" | "desktop")), "{first:?}");
    } else {
        assert_eq!(first, None);
    }
    assert_eq!(host_form_factor(), first);
}
