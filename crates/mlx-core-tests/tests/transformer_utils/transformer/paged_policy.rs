use mlx_core::transformer::paged_kv_cache_adapter::PagedPrefillMemorySnapshot;
use mlx_core::transformer::paged_policy::{
    live_headroom, mlx_sdpa_uses_fused_kernel, select_live_prefill_headroom,
};

#[test]
fn mlx_sdpa_fused_shape_gate_matches_metal_dispatcher() {
    assert!(mlx_sdpa_uses_fused_kernel(2_048, 24, 4, 128, false));
    assert!(!mlx_sdpa_uses_fused_kernel(2_048, 24, 4, 256, false));
    assert!(mlx_sdpa_uses_fused_kernel(2_048, 24, 4, 256, true));
    assert!(!mlx_sdpa_uses_fused_kernel(1_023, 24, 4, 256, true));
    assert!(mlx_sdpa_uses_fused_kernel(1_024, 24, 4, 256, true));
    assert!(mlx_sdpa_uses_fused_kernel(1, 24, 4, 256, false));
    assert!(!mlx_sdpa_uses_fused_kernel(8, 24, 4, 256, true));
    assert!(!mlx_sdpa_uses_fused_kernel(2_048, 24, 5, 128, true));
}

#[test]
fn allocator_and_metal_headroom_are_independent_bounds() {
    assert_eq!(
        select_live_prefill_headroom(None, Some(16 * 1024 * 1024 * 1024)),
        Some(16 * 1024 * 1024 * 1024)
    );
    assert_eq!(select_live_prefill_headroom(Some(12), Some(8)), Some(8));
    assert_eq!(select_live_prefill_headroom(Some(12), None), Some(12));
    assert_eq!(select_live_prefill_headroom(None, None), None);
}

#[test]
fn live_headroom_includes_external_metal_pool_and_reclaimable_cache() {
    let gib = 1024 * 1024 * 1024;
    let headroom = live_headroom(
        PagedPrefillMemorySnapshot {
            allocator_active_bytes: Some(20 * gib),
            allocator_cached_bytes: Some(4 * gib),
            allocator_limit_bytes: Some(120 * gib),
            metal_recommended_working_set_bytes: Some(100 * gib),
            metal_current_allocated_bytes: Some(40 * gib),
            paged_pool_allocated_bytes: Some(16 * gib),
        },
        None,
    );

    // MLX GC ceiling: min(120 GiB, 95% of 100 GiB) - 20 GiB active.
    assert_eq!(headroom.allocator_ceiling_bytes, Some(95 * gib));
    assert_eq!(headroom.allocator_available_bytes, Some(75 * gib));
    // Metal sees the external 16 GiB pool in currentAllocatedSize; only
    // the 4 GiB MLX cache is reclaimable.
    assert_eq!(headroom.metal_available_bytes, Some(64 * gib));
    assert_eq!(headroom.selected_bytes, Some(64 * gib));
}

/// A memory plan's ceiling replaces the 95% working-set rule on both
/// paths. Mutation: keep the recommended working set on the Metal path
/// in `live_headroom` → red (64 GiB).
#[test]
fn live_headroom_under_the_plan_ceiling() {
    let gib = 1024 * 1024 * 1024;
    let headroom = live_headroom(
        PagedPrefillMemorySnapshot {
            allocator_active_bytes: Some(20 * gib),
            allocator_cached_bytes: Some(4 * gib),
            allocator_limit_bytes: Some(120 * gib),
            metal_recommended_working_set_bytes: Some(100 * gib),
            metal_current_allocated_bytes: Some(40 * gib),
            paged_pool_allocated_bytes: Some(16 * gib),
        },
        Some(50 * gib),
    );
    assert_eq!(headroom.allocator_ceiling_bytes, Some(50 * gib));
    assert_eq!(headroom.allocator_available_bytes, Some(30 * gib));
    assert_eq!(headroom.metal_available_bytes, Some(14 * gib));
    assert_eq!(headroom.selected_bytes, Some(14 * gib));
}

#[test]
fn missing_metal_probe_subtracts_known_external_pool_from_allocator() {
    let gib = 1024 * 1024 * 1024;
    let headroom = live_headroom(
        PagedPrefillMemorySnapshot {
            allocator_active_bytes: Some(70 * gib),
            allocator_cached_bytes: Some(2 * gib),
            allocator_limit_bytes: Some(100 * gib),
            paged_pool_allocated_bytes: Some(16 * gib),
            ..PagedPrefillMemorySnapshot::default()
        },
        None,
    );
    assert_eq!(headroom.allocator_available_bytes, Some(14 * gib));
    assert_eq!(headroom.selected_bytes, Some(14 * gib));

    let exhausted = live_headroom(
        PagedPrefillMemorySnapshot {
            allocator_active_bytes: Some(95 * gib),
            allocator_limit_bytes: Some(100 * gib),
            paged_pool_allocated_bytes: Some(16 * gib),
            ..PagedPrefillMemorySnapshot::default()
        },
        None,
    );
    assert_eq!(exhausted.selected_bytes, Some(0));
}
