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

#[cfg(target_os = "macos")]
#[test]
fn metal_layer_kv_pool_resize_with_retained_views_tracks_live_bytes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(live_kv_pool_bytes(), 0);

    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 4,
        index_dimension: 64,
    };
    let pool = match LayerKVPool::new_with_layout(base_config(2), 4, 12, MetalDtype::Int8, layout) {
        Ok(p) => p,
        Err(e) if gpu_unavailable_err(&e) => return,
        Err(e) => panic!("unexpected LayerKVPool::new_with_layout failure: {e}"),
    };

    let initial_bytes = pool.resident_bytes();
    assert!(initial_bytes > 0);
    assert_eq!(live_kv_pool_bytes(), initial_bytes);

    // Retain raw MLX views across every plane type (K, V, K scales, V scales,
    // index) on layer 0 before resizing.
    let k0 = pool.key_cache_array_raw(0).expect("k0 view");
    let v0 = pool.value_cache_array_raw(0).expect("v0 view");
    let ks0 = pool.key_scale_array_raw(0).expect("ks0 view");
    let vs0 = pool.value_scale_array_raw(0).expect("vs0 view");
    let idx0 = pool.index_array_raw(0).expect("idx0 view");

    // SAFETY: all five handles are valid non-null `mlx_array*` views returned above.
    let (k0_bytes, v0_bytes, ks0_bytes, vs0_bytes, idx0_bytes) = unsafe {
        (
            mlx_sys::mlx_array_nbytes(k0) as u64,
            mlx_sys::mlx_array_nbytes(v0) as u64,
            mlx_sys::mlx_array_nbytes(ks0) as u64,
            mlx_sys::mlx_array_nbytes(vs0) as u64,
            mlx_sys::mlx_array_nbytes(idx0) as u64,
        )
    };
    let old_layer0_bytes = k0_bytes + v0_bytes + ks0_bytes + vs0_bytes + idx0_bytes;
    assert_eq!(old_layer0_bytes, pool.layer_bytes()[0]);
    // Taking views must not double-count live bytes.
    assert_eq!(live_kv_pool_bytes(), initial_bytes);

    // Grow 4 -> 8 blocks while holding all five old layer-0 views.
    assert!(pool.grow_to(8).expect("grow_to(8)"));
    let grown_bytes = pool.resident_bytes();
    assert!(grown_bytes > initial_bytes);
    assert_eq!(
        live_kv_pool_bytes(),
        grown_bytes + old_layer0_bytes,
        "grow_to must not prematurely subtract retained old Metal plane bytes"
    );

    // Release each retained old view one by one and confirm immediate exact release.
    let mut remaining_old = old_layer0_bytes;
    for (view, bytes) in [
        (k0, k0_bytes),
        (v0, v0_bytes),
        (ks0, ks0_bytes),
        (vs0, vs0_bytes),
        (idx0, idx0_bytes),
    ] {
        // SAFETY: each handle is uniquely owned and deleted once.
        unsafe { mlx_sys::mlx_array_delete(view) };
        remaining_old -= bytes;
        assert_eq!(live_kv_pool_bytes(), grown_bytes + remaining_old);
    }
    assert_eq!(remaining_old, 0);
    assert_eq!(live_kv_pool_bytes(), grown_bytes);

    // Now retain views on layer 1 and shrink 8 -> 4 blocks.
    let k1 = pool.key_cache_array_raw(1).expect("k1 view");
    let v1 = pool.value_cache_array_raw(1).expect("v1 view");
    let idx1 = pool.index_array_raw(1).expect("idx1 view");
    // SAFETY: all three handles are valid non-null `mlx_array*` views returned above.
    let (k1_bytes, v1_bytes, idx1_bytes) = unsafe {
        (
            mlx_sys::mlx_array_nbytes(k1) as u64,
            mlx_sys::mlx_array_nbytes(v1) as u64,
            mlx_sys::mlx_array_nbytes(idx1) as u64,
        )
    };
    let retained_shrink_bytes = k1_bytes + v1_bytes + idx1_bytes;

    assert!(pool.shrink_to(4).expect("shrink_to(4)"));
    let shrunk_bytes = pool.resident_bytes();
    assert!(shrunk_bytes < grown_bytes);
    assert_eq!(
        live_kv_pool_bytes(),
        shrunk_bytes + retained_shrink_bytes,
        "shrink_to must not prematurely subtract retained old Metal plane bytes"
    );

    // SAFETY: each handle is uniquely owned and deleted once.
    unsafe {
        mlx_sys::mlx_array_delete(k1);
        mlx_sys::mlx_array_delete(v1);
        mlx_sys::mlx_array_delete(idx1);
    }
    assert_eq!(live_kv_pool_bytes(), shrunk_bytes);

    drop(pool);
    assert_eq!(live_kv_pool_bytes(), 0);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_layer_kv_pool_drop_with_surviving_views_and_aliases_tracks_live_bytes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(live_kv_pool_bytes(), 0);

    let layout = PageLayout {
        values_token_major: true,
        keys_token_major: false,
        index_rows: 4,
        index_dimension: 64,
    };
    let pool = match LayerKVPool::new_with_layout(base_config(2), 4, 8, MetalDtype::Int8, layout) {
        Ok(p) => p,
        Err(e) if gpu_unavailable_err(&e) => return,
        Err(e) => panic!("unexpected LayerKVPool::new_with_layout failure: {e}"),
    };

    let initial_bytes = pool.resident_bytes();
    assert_eq!(live_kv_pool_bytes(), initial_bytes);

    // Two independent views of the same K buffer, one V view + shared-buffer
    // MLX handle clone, and one index view on layer 1.
    let k0_a = pool.key_cache_array_raw(0).expect("k0_a view");
    let k0_b = pool.key_cache_array_raw(0).expect("k0_b view");
    let v0 = pool.value_cache_array_raw(0).expect("v0 view");
    // SAFETY: `v0` is a valid `mlx_array*`; clone shares the same `allocator::Data`.
    let v0_alias = unsafe { mlx_sys::mlx_array_clone_handle(v0) };
    assert!(!v0_alias.is_null());
    let idx1 = pool.index_array_raw(1).expect("idx1 view");

    // SAFETY: handles are valid non-null `mlx_array*` views.
    let (k0_bytes, v0_bytes, idx1_bytes) = unsafe {
        (
            mlx_sys::mlx_array_nbytes(k0_a) as u64,
            mlx_sys::mlx_array_nbytes(v0) as u64,
            mlx_sys::mlx_array_nbytes(idx1) as u64,
        )
    };
    assert_eq!(live_kv_pool_bytes(), initial_bytes);

    // Drop the pool while views survive: all unretained planes drop
    // immediately, while retained planes stay counted until their final views
    // are deleted.
    drop(pool);
    assert_eq!(
        live_kv_pool_bytes(),
        k0_bytes + v0_bytes + idx1_bytes,
        "dropping pool must keep counting surviving view buffers"
    );

    // Deleting one of two K views leaves K counted.
    unsafe { mlx_sys::mlx_array_delete(k0_a) };
    assert_eq!(live_kv_pool_bytes(), k0_bytes + v0_bytes + idx1_bytes);

    // Deleting the second (final) K view subtracts K's exact bytes.
    unsafe { mlx_sys::mlx_array_delete(k0_b) };
    assert_eq!(live_kv_pool_bytes(), v0_bytes + idx1_bytes);

    // Deleting original V handle leaves the cloned alias holding V counted.
    unsafe { mlx_sys::mlx_array_delete(v0) };
    assert_eq!(live_kv_pool_bytes(), v0_bytes + idx1_bytes);

    // Deleting the final V alias subtracts V's exact bytes.
    unsafe { mlx_sys::mlx_array_delete(v0_alias) };
    assert_eq!(live_kv_pool_bytes(), idx1_bytes);

    // Deleting the final index view returns live bytes to exact baseline (0).
    unsafe { mlx_sys::mlx_array_delete(idx1) };
    assert_eq!(live_kv_pool_bytes(), 0);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_ssd_kv_planes_drop_with_surviving_views_tracks_live_bytes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(live_kv_pool_bytes(), 0);

    let planes = match SsdKvPlanes::new(2, 8, 2) {
        Ok(p) => p,
        Err(e) if gpu_unavailable_err(&e) => return,
        Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
    };

    let total_bytes = planes.allocated_bytes();
    assert!(total_bytes > 0);
    assert_eq!(live_kv_pool_bytes(), total_bytes);

    let k0 = planes.key_array_raw(0).expect("ssd k0 view");
    let v0 = planes.value_array_raw(0).expect("ssd v0 view");
    let (ks0, vs0) = planes.scale_arrays_raw(0).expect("ssd scale views");
    let idx0 = planes.index_array_raw(0).expect("ssd idx0 view");

    // SAFETY: all five handles are valid non-null `mlx_array*` views.
    let (k0_bytes, v0_bytes, ks0_bytes, vs0_bytes, idx0_bytes) = unsafe {
        (
            mlx_sys::mlx_array_nbytes(k0) as u64,
            mlx_sys::mlx_array_nbytes(v0) as u64,
            mlx_sys::mlx_array_nbytes(ks0) as u64,
            mlx_sys::mlx_array_nbytes(vs0) as u64,
            mlx_sys::mlx_array_nbytes(idx0) as u64,
        )
    };
    let mut remaining = k0_bytes + v0_bytes + ks0_bytes + vs0_bytes + idx0_bytes;
    assert_eq!(remaining * 2, total_bytes);
    assert_eq!(live_kv_pool_bytes(), total_bytes);

    // Dropping `SsdKvPlanes` frees layer 1 immediately while keeping layer 0's
    // retained buffers accounted until each surviving view is deleted.
    drop(planes);
    assert_eq!(live_kv_pool_bytes(), remaining);

    for (view, bytes) in [
        (k0, k0_bytes),
        (v0, v0_bytes),
        (ks0, ks0_bytes),
        (vs0, vs0_bytes),
        (idx0, idx0_bytes),
    ] {
        // SAFETY: each handle is uniquely owned and deleted once.
        unsafe { mlx_sys::mlx_array_delete(view) };
        remaining -= bytes;
        assert_eq!(live_kv_pool_bytes(), remaining);
    }
    assert_eq!(live_kv_pool_bytes(), 0);
}
