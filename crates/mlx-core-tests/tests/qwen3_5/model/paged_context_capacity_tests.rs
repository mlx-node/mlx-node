use super::*;
use mlx_core::engine::types::ChatConfig;

fn make_params(max_new_tokens: i32) -> engine::ChatParams {
    extract_chat_params(&ChatConfig {
        cache_salt: None,
        cache_owner_id: None,
        cache_root_owner_id: None,
        max_new_tokens: Some(max_new_tokens),
        ..ChatConfig::default()
    })
}

#[test]
fn rejects_a_prompt_larger_than_the_physical_pool() {
    let mut params = make_params(32);
    let err = constrain_paged_context_params("test", 65, 64, &mut params).unwrap_err();
    assert!(
        err.reason
            .starts_with("context_length_exceeded: rendered prompt has 65 tokens")
    );
}

/// Mutations in `context_output_budget`: return `capacity - prompt + 1` → red
/// (17 ≠ 16); reject only `prompt > capacity` → red (a 64-token prompt in a
/// 64-token window is accepted with a 0-token budget).
#[test]
fn clamps_output_to_window_minus_prompt() {
    let mut params = make_params(100);
    constrain_paged_context_params("test", 48, 64, &mut params).unwrap();
    assert_eq!(params.max_new_tokens, 16);

    let mut last_row = make_params(100);
    constrain_paged_context_params("test", 63, 64, &mut last_row).unwrap();
    assert_eq!(last_row.max_new_tokens, 1);

    let mut full_prompt = make_params(100);
    let err = constrain_paged_context_params("test", 64, 64, &mut full_prompt).unwrap_err();
    assert!(
        err.reason
            .starts_with("context_length_exceeded: rendered prompt has 64 tokens")
    );
}

#[test]
fn preserves_an_already_safe_output_budget() {
    let mut params = make_params(10);
    constrain_paged_context_params("test", 48, 64, &mut params).unwrap();
    assert_eq!(params.max_new_tokens, 10);
}
