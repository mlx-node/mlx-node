use mlx_core::engine::memory_plan::table_share_bytes;
use mlx_core::models::qwen4_exp::load_plan::*;
use mlx_core::models::qwen4_exp::memory::flash_next_config;
use mlx_core::models::qwen4_exp::weights::{Store, Tensor};
use mlx_core::utils::gguf::GgufTensorType;

#[test]
fn row_cache_share_drops_token_share_when_token_embd_is_resident() {
    let c = flash_next_config();
    let staging = 6 * (64 << 20);
    let cold = row_cache_share(&c, staging);
    let resident = row_cache_share_with_resident_token(&c, staging, true);
    let token_only = table_share_bytes(1, c.vocab_size as u64, c.hidden_size as u64 * 2);
    assert!(token_only > 0);
    assert_eq!(cold.all - resident.all, token_only);
    assert_eq!(cold.minimum, resident.minimum);
}

#[test]
fn load_inventory_budgets_quantized_token_embd_and_drops_token_row_share() {
    let c = flash_next_config();
    let mut store = Store::open_descriptors(&mlx_core_tests::fixture("qwen4-exp/bf16")).unwrap();
    store.tensors.clear();
    let base_inv = store.load_inventory(&c, false).unwrap();
    assert_eq!(base_inv.store_fixed_bytes, 0);
    assert_eq!(
        base_inv.rows,
        row_cache_share(&c, 6 * (64 << 20)),
        "without GGUF-quantized token_embd, row_cache_share keeps token share"
    );

    // Insert a GGUF-quantized IQ4_NL token_embd.weight (`248_320 x 2048` ~= 288 MiB <= 1 GiB).
    let token_desc = Tensor::gguf_descriptor(vec![248_320, 2048], GgufTensorType::IQ4NL);
    let expected_token_bytes = 248_320u64 * 2048 * 19 / 32;
    store.tensors.insert("token_embd.weight".into(), token_desc);
    let quant_inv = store.load_inventory(&c, false).unwrap();
    assert_eq!(quant_inv.store_fixed_bytes, expected_token_bytes);
    assert_eq!(
        quant_inv.rows,
        row_cache_share_with_resident_token(&c, 6 * (64 << 20), true)
    );
    // Net planned RAM (fixed + rows) drops compared to the 512 MiB BF16 token row share.
    assert!(
        quant_inv.store_fixed_bytes + quant_inv.rows.all
            < base_inv.store_fixed_bytes + base_inv.rows.all
    );

    // Unquantized F16/BF16 or >1 GiB token_embd stays out of resident budgeting.
    store.tensors.insert(
        "token_embd.weight".into(),
        Tensor::gguf_descriptor(vec![248_320, 2048], GgufTensorType::BF16),
    );
    let bf16_inv = store.load_inventory(&c, false).unwrap();
    assert_eq!(bf16_inv.store_fixed_bytes, 0);
    assert_eq!(bf16_inv.rows, base_inv.rows);
}

#[test]
fn estimated_draft_q4_head_bytes_supports_qwen4_35b_hidden_size() {
    let mut c = flash_next_config();
    c.vocab_size = 248_320;
    c.hidden_size = 2048;
    let expected = if mlx_core::accelerator::metal_ops_available() {
        248_320u64 * 2048 * 9 / 16
    } else {
        0
    };
    assert_eq!(estimated_draft_q4_head_bytes(&c), expected);
    c.hidden_size = 0;
    assert_eq!(estimated_draft_q4_head_bytes(&c), 0);
}

#[test]
fn q4_draft_head_preserves_window_policy() {
    // Tight windows (< 131_072) stay strict: any shrinkage is rejected.
    assert!(q4_draft_head_preserves_window(65_536, 65_536));
    assert!(q4_draft_head_preserves_window(65_536, 65_537));
    assert!(!q4_draft_head_preserves_window(65_536, 65_535));
    assert!(!q4_draft_head_preserves_window(131_072, 131_071));
    assert!(!q4_draft_head_preserves_window(131_071, 130_000));

    // Abundant windows (>= 262_144) pass (e.g. 839K -> 810K).
    assert!(q4_draft_head_preserves_window(839_000, 810_000));
    assert!(q4_draft_head_preserves_window(300_000, 262_144));

    // Large windows (>= 131_072) allow <= 10% shrinkage, reject > 10%.
    assert!(q4_draft_head_preserves_window(200_000, 185_000));
    assert!(q4_draft_head_preserves_window(200_000, 180_000));
    assert!(!q4_draft_head_preserves_window(200_000, 179_999));
    assert!(!q4_draft_head_preserves_window(200_000, 170_000));
}
