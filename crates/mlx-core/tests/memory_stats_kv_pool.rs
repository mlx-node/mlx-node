//! Isolated integration tests verifying `mlx_core::cache_limit::memory_stats().kv_pool`
//! tracks exact live `LayerKVPool` and `SsdKvPlanes` resident bytes without counting
//! synthetic `RESTORE_STAGING_BYTES` or host-pool reservations.

use std::sync::Mutex;

use mlx_core::cache_limit::{coordinator, memory_stats};
use mlx_paged_attn::metal::MetalDtype;
use mlx_paged_attn::{LayerKVPool, PagedAttentionConfig, SsdKvPlanes};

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
fn memory_stats_kv_pool_tracks_real_pools_and_excludes_synthetic_reservations() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(memory_stats().kv_pool, 0.0);

    // Coordinator synthetic pool registration (including RESTORE_STAGING_BYTES)
    // and host-pool registration must NOT affect `memory_stats().kv_pool`.
    let synthetic_pool_guard = coordinator().register_pool(256 << 20);
    let host_pool_guard = coordinator().register_host_pool(128 << 20);
    assert_eq!(memory_stats().kv_pool, 0.0);

    let pool = match LayerKVPool::new(base_config(2), 4, 12, MetalDtype::Float16) {
        Ok(p) => p,
        Err(e) if gpu_unavailable_err(&e) => {
            drop(host_pool_guard);
            drop(synthetic_pool_guard);
            return;
        }
        Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
    };

    let initial = pool.resident_bytes() as f64;
    assert!(initial > 0.0);
    assert_eq!(memory_stats().kv_pool, initial);

    assert!(pool.grow_to(12).unwrap());
    let grown = pool.resident_bytes() as f64;
    assert!(grown > initial);
    assert_eq!(memory_stats().kv_pool, grown);

    #[cfg(target_os = "macos")]
    let ssd = match SsdKvPlanes::new(2, 8, 2) {
        Ok(p) => Some(p),
        Err(e) if gpu_unavailable_err(&e) => None,
        Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
    };
    #[cfg(not(target_os = "macos"))]
    let ssd: Option<SsdKvPlanes> = None;

    let ssd_bytes = ssd.as_ref().map_or(0, SsdKvPlanes::allocated_bytes) as f64;
    assert_eq!(memory_stats().kv_pool, grown + ssd_bytes);

    assert!(pool.shrink_to(6).unwrap());
    let shrunk = pool.resident_bytes() as f64;
    assert!(shrunk < grown);
    assert_eq!(memory_stats().kv_pool, shrunk + ssd_bytes);

    drop(ssd);
    assert_eq!(memory_stats().kv_pool, shrunk);

    drop(pool);
    assert_eq!(memory_stats().kv_pool, 0.0);

    drop(host_pool_guard);
    drop(synthetic_pool_guard);
    assert_eq!(memory_stats().kv_pool, 0.0);
}
