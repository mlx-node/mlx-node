#[allow(unused_imports)]
pub(crate) use mlx_core::array::DType;
#[allow(unused_imports)]
pub(crate) use mlx_core::disk_tier::CacheDisk;
#[allow(unused_imports)]
pub(crate) use mlx_core::engine::memory_plan::{
    KvLayout, LaneShape, LiveMemory, Margin, MemoryFootprint, MemoryPlan, PlanError, PoolInput,
    check_max_context, max_memory_option,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::config::Inkling2Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::kv_cache::{
    INKLING2_PAGED_BLOCK_SIZE, default_inkling2_paged_prefill_max_chunk, kv_format_metal_layout,
};
#[allow(unused_imports)]
pub(crate) use mlx_core::models::inkling2::memory::*;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::dflash2::DFlash2Config;
#[allow(unused_imports)]
pub(crate) use mlx_core::models::qwen3_5::draft_context::DraftContextWindow;
#[allow(unused_imports)]
pub(crate) use mlx_core::transformer::{Activations, KvFormat};
#[allow(unused_imports)]
pub(crate) use napi::bindgen_prelude::{Error, Result};

mod tests {
    use super::*;

    #[test]
    fn inkling2_memory_plan_sizes_global_swa_and_lanes() {
        let cfg = Inkling2Config::from_json_str(
            r#"{
                "model_type": "inkling2",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 1048576,
                "sliding_window": 1024,
                "sliding_window_pattern": [
                    true,true,true,true,true,false,
                    true,true,true,true,true,false,
                    true,true,true,true,true,false,
                    true,true,true,true,true,false
                ],
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}
            }"#,
            true,
        )
        .expect("mini config");
        assert_eq!(global_visit_count(&cfg), 8);
        assert_eq!(swa_visit_count(&cfg), 40);
        assert_eq!(swa_window_blocks(&cfg, 32), 32);

        // State blob in INT8 KTM should be ~84.3 MiB (82.5 MiB SWA + 1.83 MiB ShortConv).
        let blob = state_blob_bytes(&cfg, KvFormat::Int8, 32).expect("state blob bytes");
        let conv = short_conv_state_bytes(&cfg);
        assert!(conv > 1_800_000 && conv < 2_100_000, "conv={conv}");
        assert!(blob > 80_000_000 && blob < 92_000_000, "blob={blob}");

        // Lane ceiling: 4 on <256 GB, 8 on >=256 GB.
        assert_eq!(inkling2_lane_ceiling(Some(128u64 << 30)), 4);
        assert_eq!(inkling2_lane_ceiling(Some(192u64 << 30)), 4);
        assert_eq!(inkling2_lane_ceiling(Some(256u64 << 30)), 8);

        // Evaluate plan on a 96 GiB working set with ~18 GiB weights.
        let live = LiveMemory {
            working_set_bytes: 96u64 << 30,
            active_bytes: 18u64 << 30,
            registered_pool_bytes: 0,
        };
        let plan = evaluate_inkling2_plan(
            "Inkling2",
            &cfg,
            KvFormat::Int8,
            live,
            None,
            None,
            4,
            CacheDisk::Auto,
            None,
        )
        .expect("plan on 96 GiB");
        assert_eq!(plan.lanes, 4);
        assert!(plan.global_max_blocks > plan.global_runway_blocks);
        assert!(plan.swa_max_blocks >= plan.swa_runway_blocks);
        assert!(plan.effective_window_tokens >= 131_072);
        assert_eq!(plan.state_staging_bytes, blob);

        // With DFlash2 attached, `state_staging_bytes` includes the Span 2 draft window header + 4-bit ring.
        let dflash_cfg =
            mlx_core::models::qwen3_5::dflash2::dflash2_config_with_context(cfg.hidden_size, 2048);
        let dw_span = draft_window_span_bytes(Some(&dflash_cfg));
        assert_eq!(draft_window_span_bytes(None), 0);
        assert_eq!(
            dw_span,
            DRAFT_WINDOW_HEADER_BYTES + DraftContextWindow::bytes(cfg.hidden_size as u32, 2048)
        );
        let blob_with_draft =
            state_blob_bytes_with_draft(&cfg, KvFormat::Int8, 32, Some(&dflash_cfg))
                .expect("state blob bytes with draft");
        assert_eq!(blob_with_draft, blob + dw_span);
        let dflash_plan = evaluate_inkling2_plan(
            "Inkling2",
            &cfg,
            KvFormat::Int8,
            live,
            None,
            None,
            4,
            CacheDisk::Auto,
            Some(&dflash_cfg),
        )
        .expect("dflash2 plan on 96 GiB");
        assert_eq!(dflash_plan.state_staging_bytes, blob_with_draft);

        // BF16 fallback halves global block capacity vs INT8.
        let bf16_plan = evaluate_inkling2_plan(
            "Inkling2",
            &cfg,
            KvFormat::Bf16,
            live,
            None,
            None,
            4,
            CacheDisk::Off,
            Some(&dflash_cfg),
        )
        .expect("bf16 plan");
        assert!(bf16_plan.global_max_blocks < plan.global_max_blocks);
        assert_eq!(bf16_plan.state_staging_bytes, 0);
    }

    #[test]
    fn resolve_effective_kv_format_respects_backend_and_cuda_env_override() {
        use mlx_core::models::inkling2::cuda_kv::Inkling2CudaKvFormat;

        // 1. Legacy flat fallback (`!metal_paged && !cuda_fast`): explicit int8 is rejected.
        let err =
            resolve_effective_kv_format_with_env("Inkling2", Some("int8"), false, false, None)
                .expect_err("legacy flat fallback must reject explicit int8");
        assert!(
            err.to_string().contains("int8"),
            "unexpected error message: {err}"
        );

        // 2. Legacy flat fallback ignores CUDA env override and always reports BF16.
        assert_eq!(
            resolve_effective_kv_format_with_env("Inkling2", None, false, false, Some("int8"))
                .unwrap(),
            (KvFormat::Bf16, Inkling2CudaKvFormat::Bf16)
        );
        assert_eq!(
            resolve_effective_kv_format_with_env(
                "Inkling2",
                Some("bf16"),
                false,
                false,
                Some("int8")
            )
            .unwrap(),
            (KvFormat::Bf16, Inkling2CudaKvFormat::Bf16)
        );

        // 3. CUDA fast path: env override `int8` updates BOTH reported KvFormat and cuda_kv_format.
        assert_eq!(
            resolve_effective_kv_format_with_env("Inkling2", None, false, true, Some("int8"))
                .unwrap(),
            (KvFormat::Int8, Inkling2CudaKvFormat::Int8)
        );

        // 4. CUDA fast path: env override `bf16` overrides explicit `int8` for BOTH fields.
        assert_eq!(
            resolve_effective_kv_format_with_env(
                "Inkling2",
                Some("int8"),
                false,
                true,
                Some("bf16")
            )
            .unwrap(),
            (KvFormat::Bf16, Inkling2CudaKvFormat::Bf16)
        );
        assert_eq!(
            resolve_effective_kv_format_with_env("Inkling2", Some("int8"), false, true, None)
                .unwrap(),
            (KvFormat::Int8, Inkling2CudaKvFormat::Int8)
        );
        assert_eq!(
            resolve_effective_kv_format_with_env("Inkling2", None, false, true, None).unwrap(),
            (KvFormat::Bf16, Inkling2CudaKvFormat::Bf16)
        );

        // 5. Metal paged path: defaults to INT8 and ignores CUDA env overrides.
        assert_eq!(
            resolve_effective_kv_format_with_env("Inkling2", None, true, false, Some("bf16"))
                .unwrap(),
            (KvFormat::Int8, Inkling2CudaKvFormat::Bf16)
        );
        assert_eq!(
            resolve_effective_kv_format_with_env(
                "Inkling2",
                Some("bf16"),
                true,
                false,
                Some("int8")
            )
            .unwrap(),
            (KvFormat::Bf16, Inkling2CudaKvFormat::Bf16)
        );
    }

    #[test]
    fn inkling2_zero_copy_cuda_vmm_initial_blocks_scaling_and_alignment() {
        const GIB: u64 = 1u64 << 30;
        // Exact Inkling-2-Mini Global INT8 KTM bytes per block: 8 layers * 67,584 B = 540,672 B.
        const GLOBAL_BPB: u64 = 8 * 67_584;
        // Exact Inkling-2-Mini SWA INT8 KTM bytes per block: 40 layers * 67,584 B = 2,703,360 B.
        const SWA_BPB: u64 = 40 * 67_584;

        // 1. Global initial_blocks scaling on zero-copy CUDA VMM:
        //    >=16 GiB -> 4 GiB, >=8 GiB -> 2 GiB, >=4 GiB -> 1 GiB, <4 GiB -> runway,
        //    capped at dynamic_budget / 4 and max_blocks, aligned down to 256-block multiples.
        let b_high = clamp_global_initial_blocks_for_zero_copy_cuda_vmm(
            256,
            64,
            65_536,
            GLOBAL_BPB,
            48 * GIB,
            true,
        );
        assert_eq!(b_high % 256, 0, "must align down to 256-block multiple");
        assert_eq!(b_high, ((4 * GIB / GLOBAL_BPB) as u32) & !255u32);

        let b_mid = clamp_global_initial_blocks_for_zero_copy_cuda_vmm(
            256,
            64,
            65_536,
            GLOBAL_BPB,
            10 * GIB,
            true,
        );
        assert_eq!(b_mid % 256, 0);
        assert_eq!(b_mid, ((2 * GIB / GLOBAL_BPB) as u32) & !255u32);

        let b_low = clamp_global_initial_blocks_for_zero_copy_cuda_vmm(
            256,
            64,
            65_536,
            GLOBAL_BPB,
            6 * GIB,
            true,
        );
        assert_eq!(b_low % 256, 0);
        assert_eq!(b_low, ((GIB / GLOBAL_BPB) as u32) & !255u32);

        // dynamic_budget / 4 cap applies when 4 GiB target exceeds budget/4 (e.g. 16 GiB -> 4 GiB;
        // 8 GiB -> 2 GiB; 4 GiB -> 1 GiB). Tight <4 GiB stays at runway_blocks.
        assert_eq!(
            clamp_global_initial_blocks_for_zero_copy_cuda_vmm(
                2048,
                128,
                65_536,
                GLOBAL_BPB,
                3 * GIB,
                true,
            ),
            128
        );

        // Capped strictly at global_max_blocks even when headroom is huge.
        assert_eq!(
            clamp_global_initial_blocks_for_zero_copy_cuda_vmm(
                2048,
                64,
                512,
                GLOBAL_BPB,
                48 * GIB,
                true,
            ),
            512
        );

        // Non-VMM / Metal preserves `initial_blocks.max(runway_blocks).min(max_blocks)`.
        assert_eq!(
            clamp_global_initial_blocks_for_zero_copy_cuda_vmm(
                1024,
                64,
                65_536,
                GLOBAL_BPB,
                48 * GIB,
                false,
            ),
            1024
        );
        assert_eq!(
            clamp_global_initial_blocks_for_zero_copy_cuda_vmm(
                32,
                128,
                65_536,
                GLOBAL_BPB,
                48 * GIB,
                false,
            ),
            128
        );

        // 2. SWA initial_blocks: pre-size to swa_max_blocks on VMM with >=4 GiB headroom,
        //    stay at compact runway otherwise.
        assert_eq!(
            clamp_swa_initial_blocks_for_zero_copy_cuda_vmm(165, 273, 4 * GIB, true),
            273
        );
        assert_eq!(
            clamp_swa_initial_blocks_for_zero_copy_cuda_vmm(165, 273, 3 * GIB, true),
            165
        );
        assert_eq!(
            clamp_swa_initial_blocks_for_zero_copy_cuda_vmm(165, 273, 48 * GIB, false),
            165
        );
        assert_eq!(
            clamp_swa_initial_blocks_for_zero_copy_cuda_vmm(0, 0, 48 * GIB, true),
            0
        );

        // 3. Extent growth alignment: 64-block multiple for SWA / generic, 256-block for Global.
        let swa_ext = extent_growth_blocks(SWA_BPB);
        assert_eq!(swa_ext % 64, 0, "swa_ext={swa_ext} must be 64-aligned");
        assert_eq!(swa_ext, 64);

        let global_ext = extent_growth_blocks_aligned(GLOBAL_BPB, 256);
        assert_eq!(
            global_ext % 256,
            0,
            "global_ext={global_ext} must be 256-aligned"
        );
        assert_eq!(global_ext, 256);

        // 4. End-to-end `evaluate_inkling2_plan` populates aligned extents & valid initial_blocks.
        let cfg = Inkling2Config::from_json_str(
            r#"{
                "model_type": "inkling2",
                "hidden_size": 2304,
                "num_hidden_layers": 24,
                "num_attention_heads": 24,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 1048576,
                "sliding_window": 1024,
                "sliding_window_pattern": [
                    true,true,true,true,true,false,
                    true,true,true,true,true,false,
                    true,true,true,true,true,false,
                    true,true,true,true,true,false
                ],
                "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3}
            }"#,
            true,
        )
        .expect("mini config");
        let live = LiveMemory {
            working_set_bytes: 96u64 << 30,
            active_bytes: 18u64 << 30,
            registered_pool_bytes: 0,
        };
        let plan = evaluate_inkling2_plan(
            "Inkling2",
            &cfg,
            KvFormat::Int8,
            live,
            None,
            None,
            4,
            CacheDisk::Off,
            None,
        )
        .expect("plan on 96 GiB");
        assert!(plan.global_initial_blocks >= plan.global_runway_blocks);
        assert!(plan.global_initial_blocks <= plan.global_max_blocks);
        assert!(plan.swa_initial_blocks >= plan.swa_runway_blocks);
        assert!(plan.swa_initial_blocks <= plan.swa_max_blocks);
        assert_eq!(plan.global_extent_blocks % 256, 0);
        if plan.swa_max_blocks >= 64 {
            assert_eq!(plan.swa_extent_blocks % 64, 0);
        }
    }
}
