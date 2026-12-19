//! End-to-end verification of `mlx_paged_attn::live_kv_pool_bytes()` in an
//! isolated test binary so no unrelated parallel test mutates the process-wide
//! counter mid-assertion.

use std::sync::Mutex;

use mlx_paged_attn::metal::MetalDtype;
use mlx_paged_attn::{
    LayerKVPool, PageLayout, PagedAttentionConfig, RESTORE_STAGING_BYTES, SsdKvPlanes,
    live_kv_pool_bytes,
};

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn base_config(num_layers: u32) -> PagedAttentionConfig {
    PagedAttentionConfig {
        block_size: 16,
        gpu_memory_mb: 256,
        head_size: 64,
        num_kv_heads: 2,
        num_layers,
        max_seq_len: Some(256),
        max_batch_size: Some(2),
    }
}

fn gpu_unavailable_err(err: &str) -> bool {
    err.contains("No Metal device")
        || err.contains("no Metal device")
        || err.contains("unified memory")
        || err.contains("CUDA is unavailable")
}

#[test]
fn layer_kv_pool_create_grow_shrink_drop_updates_live_bytes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(live_kv_pool_bytes(), 0);

    let pool = match LayerKVPool::new(base_config(4), 4, 16, MetalDtype::Float16) {
        Ok(p) => p,
        Err(e) if gpu_unavailable_err(&e) => return,
        Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
    };

    let initial_bytes = pool.resident_bytes();
    assert!(initial_bytes > 0);
    assert_eq!(live_kv_pool_bytes(), initial_bytes);
    if RESTORE_STAGING_BYTES > 0 {
        assert!(
            live_kv_pool_bytes() < RESTORE_STAGING_BYTES,
            "live_kv_pool_bytes must not add synthetic RESTORE_STAGING_BYTES"
        );
    }

    // No-op grows leave the counter unchanged.
    assert!(!pool.grow_to(4).unwrap());
    assert!(!pool.grow_to(32).unwrap());
    assert_eq!(live_kv_pool_bytes(), initial_bytes);

    // Grow 4 -> 12 -> 16 blocks.
    assert!(pool.grow_to(12).unwrap());
    let grown_12 = pool.resident_bytes();
    assert!(grown_12 > initial_bytes);
    assert_eq!(live_kv_pool_bytes(), grown_12);

    assert!(pool.grow_to(16).unwrap());
    let grown_16 = pool.resident_bytes();
    assert!(grown_16 > grown_12);
    assert_eq!(live_kv_pool_bytes(), grown_16);

    // Shrink 16 -> 8 blocks.
    assert!(pool.shrink_to(8).unwrap());
    let shrunk_8 = pool.resident_bytes();
    assert!(shrunk_8 < grown_16);
    assert_eq!(live_kv_pool_bytes(), shrunk_8);

    // Invalid shrink returns Err and must not corrupt counter.
    assert!(pool.shrink_to(0).is_err());
    assert_eq!(live_kv_pool_bytes(), shrunk_8);

    // Drop releases every byte back to exact baseline.
    drop(pool);
    assert_eq!(live_kv_pool_bytes(), 0);
}

#[test]
fn failed_constructors_and_validation_only_pool_do_not_corrupt_live_bytes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(live_kv_pool_bytes(), 0);

    // LayerKVPool validation failures.
    assert!(LayerKVPool::new(base_config(2), 0, 0, MetalDtype::Float16).is_err());
    assert!(LayerKVPool::new(base_config(2), 8, 4, MetalDtype::Float16).is_err());
    assert!(LayerKVPool::new(base_config(2), 4, 4, MetalDtype::Float32).is_err());
    assert!(
        LayerKVPool::new(
            PagedAttentionConfig {
                block_size: 64,
                ..base_config(2)
            },
            4,
            4,
            MetalDtype::Float16,
        )
        .is_err()
    );
    assert_eq!(live_kv_pool_bytes(), 0);

    // Validation-only pool has zero GPU buffers.
    let val_pool =
        LayerKVPool::new_for_validation_only(base_config(2), 4, 2, MetalDtype::Float16).unwrap();
    assert_eq!(val_pool.resident_bytes(), 0);
    assert_eq!(live_kv_pool_bytes(), 0);
    drop(val_pool);
    assert_eq!(live_kv_pool_bytes(), 0);

    // SsdKvPlanes validation failures.
    assert!(SsdKvPlanes::new(0, 16, 4).is_err());
    assert!(SsdKvPlanes::new(2, 0, 4).is_err());
    assert!(SsdKvPlanes::new(2, 16, 0).is_err());
    assert_eq!(live_kv_pool_bytes(), 0);
}

#[cfg(target_os = "macos")]
#[test]
fn ssd_kv_planes_create_and_drop_updates_live_bytes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(live_kv_pool_bytes(), 0);

    let planes = match SsdKvPlanes::new(2, 16, 4) {
        Ok(p) => p,
        Err(e) if gpu_unavailable_err(&e) => return,
        Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
    };

    let bytes = planes.allocated_bytes();
    assert!(bytes > 0);
    assert_eq!(live_kv_pool_bytes(), bytes);

    drop(planes);
    assert_eq!(live_kv_pool_bytes(), 0);
}

#[test]
fn multiple_pools_and_ssd_planes_sum_and_drop_accurately() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(live_kv_pool_bytes(), 0);

    let pool_a = match LayerKVPool::new(base_config(2), 4, 12, MetalDtype::Float16) {
        Ok(p) => p,
        Err(e) if gpu_unavailable_err(&e) => return,
        Err(e) => panic!("unexpected pool_a failure: {e}"),
    };
    assert_eq!(live_kv_pool_bytes(), pool_a.resident_bytes());

    let layout_indexed = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 4,
        index_dimension: 64,
    };
    let pool_b =
        LayerKVPool::new_with_layout(base_config(3), 4, 8, MetalDtype::Int8, layout_indexed)
            .expect("create pool_b");
    assert_eq!(
        live_kv_pool_bytes(),
        pool_a.resident_bytes() + pool_b.resident_bytes()
    );

    #[cfg(target_os = "macos")]
    let ssd = match SsdKvPlanes::new(2, 8, 2) {
        Ok(p) => Some(p),
        Err(e) if gpu_unavailable_err(&e) => None,
        Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
    };
    #[cfg(not(target_os = "macos"))]
    let ssd: Option<SsdKvPlanes> = None;

    let ssd_bytes = ssd.as_ref().map_or(0, SsdKvPlanes::allocated_bytes);
    assert_eq!(
        live_kv_pool_bytes(),
        pool_a.resident_bytes() + pool_b.resident_bytes() + ssd_bytes
    );

    // Grow pool_a while pool_b and ssd are alive.
    assert!(pool_a.grow_to(12).unwrap());
    assert_eq!(
        live_kv_pool_bytes(),
        pool_a.resident_bytes() + pool_b.resident_bytes() + ssd_bytes
    );

    // Drop pool_b first.
    drop(pool_b);
    assert_eq!(live_kv_pool_bytes(), pool_a.resident_bytes() + ssd_bytes);

    // Shrink pool_a.
    assert!(pool_a.shrink_to(6).unwrap());
    assert_eq!(live_kv_pool_bytes(), pool_a.resident_bytes() + ssd_bytes);

    // Drop ssd, then pool_a.
    drop(ssd);
    assert_eq!(live_kv_pool_bytes(), pool_a.resident_bytes());

    drop(pool_a);
    assert_eq!(live_kv_pool_bytes(), 0);
}
