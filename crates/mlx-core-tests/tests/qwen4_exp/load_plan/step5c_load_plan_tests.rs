use mlx_core::engine::memory_plan::{StreamedPart, table_share_bytes};
use mlx_core::models::qwen4_exp::load_plan::*;
use mlx_core::models::qwen4_exp::memory::flash_next_config;
use mlx_core::models::qwen4_exp::weights::{Store, Tensor};
use mlx_core::utils::gguf::GgufTensorType;
#[cfg(unix)]
use std::path::PathBuf;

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
    let token_only = table_share_bytes(1, c.vocab_size as u64, c.hidden_size as u64 * 2);
    assert!(token_only > 0);
    assert_eq!(base_inv.rows.all - quant_inv.rows.all, token_only);
    assert_eq!(base_inv.rows.minimum, quant_inv.rows.minimum);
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

    // When BOTH inline Unix PLE (`per_layer_token_embd.weight` IQ4_NL) AND
    // resident quantized `token_embd.weight` are present, `load_inventory`
    // drops PLE share to 0 and reserves the exact `DirectFill` staging ring
    // (`2 * (64 MiB + 16 KiB)`).
    #[cfg(unix)]
    {
        store.tensors.insert(
            "token_embd.weight".into(),
            Tensor::gguf_descriptor(vec![248_320, 2048], GgufTensorType::IQ4NL),
        );
        let ple_rows = 1024usize;
        let ple_width = 128usize;
        let ple_bytes = (ple_rows * (ple_width / 32) * 18) as u64;
        store.tensors.insert(
            "per_layer_token_embd.weight".into(),
            Tensor::gguf_descriptor_with_path(
                PathBuf::from("/fake/model.gguf"),
                vec![ple_rows, ple_width],
                GgufTensorType::IQ4NL,
                ple_bytes,
            ),
        );
        let inline_inv = store.load_inventory(&c, false).unwrap();
        let expected_staging =
            mlx_core::models::qwen4_exp::weights::expert_slots::direct_staging_reserve_bytes();
        assert_eq!(expected_staging, 2 * ((64 << 20) + (16 << 10)));
        assert_eq!(
            inline_inv.rows,
            StreamedPart {
                all: expected_staging,
                minimum: expected_staging,
            }
        );
    }
}

#[test]
fn estimated_draft_q4_head_bytes_supports_qwen4_35b_hidden_size() {
    let mut c = flash_next_config();
    c.vocab_size = 248_320;
    c.hidden_size = 2048;
    let expected = if mlx_core::accelerator::metal_ops_available()
        || mlx_core::accelerator::cuda_ops_available()
    {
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

/// Regression test (Codex Round 5 Finding 1): Qwen4 initial load admission MUST
/// price CUDA VMM per-plane `gran_min` rounding overhead on the initial runway
/// pool before allocation — rejecting a budget strictly between logical runway
/// bytes and VMM-rounded runway bytes, and admitting once the budget covers the
/// actual VMM-rounded physical footprint.
#[cfg(not(target_os = "macos"))]
#[test]
fn cuda_vmm_initial_load_admission_prices_runway_rounding_overhead() {
    use mlx_core::engine::memory_plan::{
        LiveMemory, Margin, MemoryFootprint, MemoryPlan, PIPELINE_RESERVE_BYTES,
        RUNTIME_OVERHEAD_RESERVE_BYTES,
    };

    if !mlx_core::accelerator::cuda_ops_available()
        || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() }
    {
        return;
    }

    let c = flash_next_config();
    let transient_fn = |window: u32| transient(&c, window);
    let state_fn = lane_state(&c, false, DraftPrice::default());
    let input = pool_input(&c, &transient_fn, &state_fn);
    let layout = flash_next_layout(&c);
    let logical_runway = layout.runway_pages().saturating_mul(layout.page_bytes());
    let min_dynamic = input.plan_at(0).lane.minimum_bytes;

    // Pick a dynamic budget large enough for `extent_pages > 0` and the logical
    // runway, then compute the exact VMM rounding overhead at that pool plan.
    let active_bytes = 1u64 << 30;
    let fixed_bytes = active_bytes
        .saturating_add(PIPELINE_RESERVE_BYTES)
        .saturating_add(RUNTIME_OVERHEAD_RESERVE_BYTES);
    let working_set_bytes = 64u64 << 30;

    // Construct a budget strictly between logical runway minimum and VMM-rounded
    // runway minimum (`min_dynamic + 8 MiB`, well below the +24 MiB VMM rounding
    // of 12 layers x K/V 3 MiB -> 4 MiB).
    let tight_dynamic = min_dynamic.saturating_add(8u64 << 20);
    let tight_max_memory = fixed_bytes.saturating_add(tight_dynamic);
    let tight_footprint = MemoryFootprint {
        working_set_bytes,
        max_memory_bytes: Some(tight_max_memory),
        active_bytes,
        other_pool_bytes: 0,
        staging_bytes: 0,
        state_staging_bytes: 0,
        draft_weights_bytes: 0,
        held_back_bytes: 0,
        margin: Margin::Ledger,
    };
    let logical_only = MemoryPlan::evaluate(
        tight_footprint,
        Some(pool_input(&c, &transient_fn, &state_fn)),
    )
    .expect("logical-only MemoryPlan::evaluate passes between logical and VMM runway");
    let logical_pool = logical_only.pool.expect("planned pool");
    let projected_vmm = projected_initial_pool_resident_bytes(
        &c,
        logical_pool.runway_blocks,
        logical_pool.max_blocks,
    );
    let vmm_overhead = projected_vmm.saturating_sub(logical_runway);
    assert!(
        vmm_overhead > (8u64 << 20),
        "test geometry must have VMM rounding overhead ({vmm_overhead}) > 8 MiB slack \
         (logical_runway={logical_runway}, projected_vmm={projected_vmm}, \
          runway_blocks={}, max_blocks={})",
        logical_pool.runway_blocks,
        logical_pool.max_blocks
    );

    let live = LiveMemory {
        working_set_bytes,
        active_bytes,
        registered_pool_bytes: 0,
    };
    let rejected = plan_engine_with_margin(
        "Qwen4Exp",
        &c,
        live,
        0,
        Some(tight_max_memory),
        false,
        false,
        DraftPrice::default(),
        0,
        Margin::Ledger,
    );
    assert!(
        rejected.is_err(),
        "plan_engine_with_margin must reject a budget strictly between logical runway \
         and VMM-rounded runway"
    );

    // Raising the budget to cover the VMM-rounded runway overhead must succeed,
    // and the live allocated pool's `pool_resident_bytes()` must match the projection
    // and pass post-allocation verification.
    let adequate_dynamic = min_dynamic
        .saturating_add(vmm_overhead)
        .saturating_add(4u64 << 20);
    let adequate_max_memory = fixed_bytes.saturating_add(adequate_dynamic);
    let admitted = plan_engine_with_margin(
        "Qwen4Exp",
        &c,
        live,
        0,
        Some(adequate_max_memory),
        false,
        false,
        DraftPrice::default(),
        0,
        Margin::Ledger,
    )
    .expect("plan_engine_with_margin must admit once budget covers VMM-rounded runway");
    let admitted_pool = admitted.pool.expect("admitted pool");
    let expected_resident = projected_initial_pool_resident_bytes(
        &c,
        admitted_pool.runway_blocks,
        admitted_pool.max_blocks,
    );
    let adapter =
        mlx_core::models::qwen4_exp::paged::create(&c, &admitted_pool, admitted.ceiling_bytes())
            .expect("create VMM pool");
    assert_eq!(
        adapter.pool_resident_bytes(),
        expected_resident,
        "live CUDA VMM pool resident bytes must match pre-allocation projection"
    );
    check_initial_pool_resident_budget("Qwen4Exp", &c, &admitted, adapter.pool_resident_bytes())
        .expect("post-create resident budget check must accept admitted VMM pool");
    assert!(
        check_initial_pool_resident_budget(
            "Qwen4Exp",
            &c,
            &logical_only,
            adapter.pool_resident_bytes(),
        )
        .is_err(),
        "post-create resident budget check must reject an under-budgeted plan"
    );
}
