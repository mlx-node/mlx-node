use mlx_core::array::{MxArray, fail_native_call_at, fail_next_native_call, memory, synchronize};
use mlx_core::engine::governor::is_gpu_out_of_memory;
use napi::bindgen_prelude::Result;

const OOM: &str = "[malloc] Unable to allocate 1073741824 bytes.";

fn lazy_six() -> MxArray {
    let three = MxArray::from_int32(&[3], &[1]).expect("array");
    three.add(&three).expect("add")
}

/// Splash `NativeRuntime::executionFailed`: a native failure while a host
/// read evaluates its array reaches the Rust error with its text, so the
/// GPU OOM classifier matches; the failure is thrown once.
/// Mutation F1_ITEM (a failed read drops the native text) → red.
#[test]
fn a_failed_read_carries_the_native_error() {
    let lazy = lazy_six();
    type Read = fn(&MxArray) -> Result<String>;
    let reads: [(&str, Read); 3] = [
        ("array_item_at_int32", |a| {
            a.item_at_int32(0).map(|v| v.to_string())
        }),
        ("array_item_at_uint32", |a| {
            a.item_at_uint32(0).map(|v| v.to_string())
        }),
        ("array_item_at_float32", |a| {
            a.item_at_float32(0).map(|v| v.to_string())
        }),
    ];
    for (context, read) in reads {
        let _armed = fail_next_native_call(OOM);
        let error = read(&lazy).expect_err("the read fails");
        assert_eq!(error.reason, format!("MLX eval failed in {context}: {OOM}"));
        assert!(is_gpu_out_of_memory(&error.reason), "{}", error.reason);
    }
    assert_eq!(
        lazy.item_at_int32(0).expect("the failure was thrown once"),
        6
    );
}

/// A native error no caller took never attaches to a later read's failure.
/// Mutation F1_STALE (an item read keeps the previous native error) → red.
#[test]
fn a_stale_native_error_never_attaches() {
    let lazy = lazy_six();
    {
        let _armed = fail_next_native_call(OOM);
        synchronize();
    }
    let error = lazy
        .item_at_int32(1)
        .expect_err("index 1 of a 1-element array");
    assert_eq!(
        error.reason,
        "Failed to extract int32 scalar (array must have size=1)"
    );
}

/// A native failure thrown at synchronize fails the checked synchronize
/// with its text, once.
/// Mutation F1_SYNC (the checked synchronize ignores the native status)
/// → red.
#[test]
fn a_failed_synchronize_returns_the_native_error() {
    let _armed = fail_native_call_at("probe_sync", OOM);
    let error = memory::synchronize_and_clear_cache_checked("probe_sync")
        .expect_err("the synchronize fails");
    assert_eq!(
        error.reason,
        format!("MLX synchronize failed in probe_sync: {OOM}")
    );
    assert!(is_gpu_out_of_memory(&error.reason), "{}", error.reason);
    assert!(memory::synchronize_and_clear_cache_checked("probe_sync").is_ok());
}

/// A native failure thrown at async_eval fails the checked helper with its
/// text, once; an unarmed submission succeeds and materializes the array.
#[test]
fn a_failed_async_eval_returns_the_native_error() {
    let lazy = lazy_six();
    assert!(!lazy.is_available(), "lazy_six must start unevaluated");
    {
        let _armed = fail_native_call_at("probe_async_eval", OOM);
        let error = MxArray::async_eval_arrays_with_context(&[&lazy], "probe_async_eval")
            .expect_err("the async_eval fails");
        assert_eq!(
            error.reason,
            format!("MLX async_eval failed in probe_async_eval while submitting 1 arrays: {OOM}")
        );
        assert!(is_gpu_out_of_memory(&error.reason), "{}", error.reason);
    }
    MxArray::async_eval_arrays_with_context(&[&lazy], "probe_async_eval")
        .expect("unarmed async_eval succeeds");
    assert_eq!(lazy.item_at_int32(0).expect("async_eval materialized"), 6);
    MxArray::async_eval_arrays_with_context(&[&lazy], "probe_async_eval")
        .expect("already available array is a clean no-op");
}

#[test]
fn a_failed_synchronize_checked_returns_the_native_error_without_clearing_cache() {
    let sync_before = memory::TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    let clear_before = memory::TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    {
        let _armed = fail_native_call_at("probe_sync_only", OOM);
        let error =
            memory::synchronize_checked("probe_sync_only").expect_err("synchronize_checked fails");
        assert_eq!(
            error.reason,
            format!("MLX synchronize failed in probe_sync_only: {OOM}")
        );
        assert!(is_gpu_out_of_memory(&error.reason), "{}", error.reason);
    }
    assert!(memory::synchronize_checked("probe_sync_only").is_ok());
    let sync_after = memory::TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
    let clear_after = memory::TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
    assert_eq!(sync_after - sync_before, 2);
    assert_eq!(
        clear_after, clear_before,
        "synchronize_checked must not wipe the allocator cache"
    );
}

#[test]
fn a_failed_flush_graph_barrier_returns_the_native_error() {
    let lazy = lazy_six();
    assert!(!lazy.is_available(), "lazy_six must start unevaluated");
    {
        let _armed = fail_native_call_at("probe_flush_barrier", OOM);
        let error = MxArray::flush_graph_barrier_with_context(&[&lazy], "probe_flush_barrier")
            .expect_err("flush_graph_barrier_with_context fails");
        assert!(is_gpu_out_of_memory(&error.reason), "{}", error.reason);
        assert!(
            error.reason.contains("probe_flush_barrier"),
            "{}",
            error.reason
        );
    }
    MxArray::flush_graph_barrier_with_context(&[&lazy], "probe_flush_barrier")
        .expect("unarmed flush_graph_barrier_with_context succeeds");
    assert_eq!(lazy.item_at_int32(0).expect("barrier materialized"), 6);
    MxArray::flush_graph_barrier_with_context(&[], "probe_flush_barrier")
        .expect("empty slice is a clean no-op");
}
