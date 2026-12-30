//! Process-wide atomic byte accounting for live paged KV-cache pools.
//!
//! Paged KV pools (`LayerKVPool`, `SsdKvPlanes`) allocate GPU buffers directly
//! through Metal / CUDA outside MLX's own allocator, so MLX's `active` and
//! `cache` counters cannot observe them. On macOS Metal, each individual KV
//! plane buffer is wrapped in a refcounted [`TrackedMetalBuffer`] pairing its
//! `metal::Buffer` with a [`KvPoolBytesGuard`]; every MLX cache view retains a
//! clone of that handle and drops it in `allocator::Data`'s final C++ deleter
//! after `MTL::Buffer::release()`, so bytes remain accounted from allocation
//! through pool resizes, staged batches, pool drops, and surviving MLX views
//! until the underlying Metal buffer is finally released. On CUDA, VMM planes
//! are tracked atomically at physical `cuMemMap` / `cuMemUnmap` time via
//! `mlx_cuda_kv_vmm_live_bytes()` and legacy external planes are tracked
//! atomically at allocation / final-deleter time via
//! `mlx_cuda_kv_legacy_live_bytes()`, guaranteeing zero drift across concurrent
//! pools and zero leaks even on retained views, deferred unmaps, early return,
//! or panic.

use std::sync::atomic::{AtomicU64, Ordering};

static LIVE_KV_POOL_BYTES: AtomicU64 = AtomicU64::new(0);

/// Exact sum of physically resident GPU KV-cache pool bytes currently alive
/// across all [`crate::LayerKVPool`] and [`crate::SsdKvPlanes`] buffers in
/// this process — including any Metal buffers, CUDA VMM tail chunks, or legacy
/// CUDA planes still retained by surviving external MLX views after a resize or
/// pool drop.
///
/// Counts only actually allocated/resident KV pool buffers — excludes
/// synthetic headroom/staging allowances (such as
/// [`crate::RESTORE_STAGING_BYTES`]) and host-resident model weights.
pub fn live_kv_pool_bytes() -> u64 {
    let tracked = LIVE_KV_POOL_BYTES.load(Ordering::Acquire);
    // SAFETY: both FFI helpers are lock-free `noexcept` atomic loads returning
    // 0 on non-CUDA builds.
    let vmm = unsafe { mlx_sys::mlx_cuda_kv_vmm_live_bytes() };
    let legacy = unsafe { mlx_sys::mlx_cuda_kv_legacy_live_bytes() };
    tracked.saturating_add(vmm).saturating_add(legacy)
}

/// RAII guard tracking one live KV buffer's (or test allocation's) exact
/// contribution to [`LIVE_KV_POOL_BYTES`].
///
/// Not `Clone` or `Copy` so a single allocation's bytes can never be
/// double-counted or double-subtracted.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug)]
pub(crate) struct KvPoolBytesGuard {
    tracked: u64,
    #[cfg(target_os = "macos")]
    extra_counter: Option<std::sync::Arc<AtomicU64>>,
    #[cfg(test)]
    counter: &'static AtomicU64,
}

#[cfg(any(target_os = "macos", test))]
impl KvPoolBytesGuard {
    #[cfg(not(test))]
    fn counter(&self) -> &'static AtomicU64 {
        &LIVE_KV_POOL_BYTES
    }

    #[cfg(test)]
    fn counter(&self) -> &'static AtomicU64 {
        self.counter
    }

    /// Create a new guard recording `bytes` into [`LIVE_KV_POOL_BYTES`] and,
    /// when `extra_counter` is `Some`, also mirroring the exact buffer lifetime
    /// into that per-pool atomic byte counter.
    #[cfg(target_os = "macos")]
    pub(crate) fn new_with_extra(
        bytes: u64,
        extra_counter: Option<std::sync::Arc<AtomicU64>>,
    ) -> Self {
        if bytes > 0 {
            LIVE_KV_POOL_BYTES.fetch_add(bytes, Ordering::AcqRel);
            if let Some(ref extra) = extra_counter {
                extra.fetch_add(bytes, Ordering::AcqRel);
            }
        }
        Self {
            tracked: bytes,
            extra_counter,
            #[cfg(test)]
            counter: &LIVE_KV_POOL_BYTES,
        }
    }

    #[cfg(test)]
    fn new_with_counter(counter: &'static AtomicU64, bytes: u64) -> Self {
        if bytes > 0 {
            counter.fetch_add(bytes, Ordering::AcqRel);
        }
        Self {
            tracked: bytes,
            #[cfg(target_os = "macos")]
            extra_counter: None,
            counter,
        }
    }

    /// Update this guard's tracked byte count to `new_bytes`, applying only
    /// the exact unsigned delta against `self.tracked`.
    #[cfg(test)]
    pub(crate) fn update(&mut self, new_bytes: u64) {
        let prev = std::mem::replace(&mut self.tracked, new_bytes);
        if new_bytes > prev {
            self.counter().fetch_add(new_bytes - prev, Ordering::AcqRel);
        } else if prev > new_bytes {
            self.counter().fetch_sub(prev - new_bytes, Ordering::AcqRel);
        }
    }

    /// Bytes currently recorded by this guard.
    #[cfg(test)]
    pub(crate) fn tracked(&self) -> u64 {
        self.tracked
    }
}

#[cfg(any(target_os = "macos", test))]
impl Drop for KvPoolBytesGuard {
    fn drop(&mut self) {
        let bytes = std::mem::replace(&mut self.tracked, 0);
        if bytes > 0 {
            self.counter().fetch_sub(bytes, Ordering::AcqRel);
            #[cfg(target_os = "macos")]
            if let Some(ref extra) = self.extra_counter {
                extra.fetch_sub(bytes, Ordering::AcqRel);
            }
        }
    }
}

#[cfg(target_os = "macos")]
struct TrackedMetalBufferInner {
    // Field drop order is load-bearing: Rust drops fields in declaration
    // order, so `buffer` releases its final `MTLBuffer` retain BEFORE
    // `_live_bytes` subtracts those bytes from `LIVE_KV_POOL_BYTES`.
    buffer: metal::Buffer,
    _live_bytes: KvPoolBytesGuard,
}

#[cfg(target_os = "macos")]
unsafe extern "C" fn release_tracked_metal_buffer(ctx: *mut std::ffi::c_void) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` was produced by `Arc::into_raw` on a cloned
    // `Arc<TrackedMetalBufferInner>` and is passed here exactly once by
    // `mlx_array_from_metal_buffer_view_with_deleter`. Catch any panic so it
    // can never unwind across the `extern "C"` boundary.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: unique ownership of one strong reference was transferred.
        unsafe {
            drop(std::sync::Arc::from_raw(
                ctx.cast::<TrackedMetalBufferInner>().cast_const(),
            ));
        }
    }));
}

/// Refcounted Metal KV plane buffer whose [`LIVE_KV_POOL_BYTES`] accounting is
/// attached to the buffer's true lifetime across pool resizes, staged batches,
/// pool drops, Rust clones, and external MLX array views.
///
/// Dereferences only to `&metal::BufferRef` (never directly to `metal::Buffer`)
/// so callers cannot accidentally clone an untracked raw `metal::Buffer` that
/// outlives its byte accounting.
#[cfg(target_os = "macos")]
#[derive(Clone)]
pub(crate) struct TrackedMetalBuffer {
    inner: std::sync::Arc<TrackedMetalBufferInner>,
}

#[cfg(target_os = "macos")]
impl TrackedMetalBuffer {
    /// Wrap a freshly allocated Metal KV buffer and immediately record its
    /// exact `buffer.length()` into [`LIVE_KV_POOL_BYTES`].
    pub(crate) fn new(buffer: metal::Buffer) -> Self {
        Self::new_with_extra_counter(buffer, None)
    }

    /// Wrap a freshly allocated Metal KV buffer and record its exact
    /// `buffer.length()` into [`LIVE_KV_POOL_BYTES`] plus an optional per-pool
    /// live-bytes counter that stays charged across pool reset/drop until the
    /// final external MLX view releases the underlying `MTLBuffer`.
    pub(crate) fn new_with_extra_counter(
        buffer: metal::Buffer,
        extra_counter: Option<std::sync::Arc<AtomicU64>>,
    ) -> Self {
        let bytes = buffer.length();
        let _live_bytes = KvPoolBytesGuard::new_with_extra(bytes, extra_counter);
        Self {
            inner: std::sync::Arc::new(TrackedMetalBufferInner {
                buffer,
                _live_bytes,
            }),
        }
    }

    /// Raw `MTLBuffer*` pointer for test assertions.
    #[cfg(test)]
    pub(crate) fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.inner.buffer.as_ptr().cast()
    }

    /// Bytes currently tracked by this buffer's [`KvPoolBytesGuard`].
    #[cfg(test)]
    pub(crate) fn tracked_bytes(&self) -> u64 {
        self.inner._live_bytes.tracked()
    }

    /// Returns `true` iff this handle is the sole remaining strong reference to
    /// the underlying Metal buffer (i.e., no external `MxArray` views or
    /// unevaluated MLX graph nodes still retain it). Uses `Arc::get_mut` for
    /// proper acquire-synchronized uniqueness checking.
    pub(crate) fn is_uniquely_owned(&mut self) -> bool {
        std::sync::Arc::get_mut(&mut self.inner).is_some()
    }

    /// Wrap this buffer as a zero-copy MLX `array` view whose final C++
    /// deleter holds a strong reference to this [`TrackedMetalBuffer`].
    ///
    /// Caller owns the returned handle and must free it with
    /// `mlx_sys::mlx_array_delete`. Even if the owning pool resizes or drops
    /// while this view (or any MLX shared-buffer alias derived from it) stays
    /// alive, [`LIVE_KV_POOL_BYTES`] keeps counting the buffer until the final
    /// view releases it.
    pub(crate) fn wrap_mlx_array_view(
        &self,
        dims: &[i64],
        dtype_code: i32,
        context: &str,
    ) -> Result<*mut mlx_sys::mlx_array, String> {
        if !crate::metal::is_metal_extraction_supported() {
            return Err(format!("{context}: Metal GPU not available"));
        }
        let retained = std::sync::Arc::clone(&self.inner);
        let ctx = std::sync::Arc::into_raw(retained)
            .cast_mut()
            .cast::<std::ffi::c_void>();
        // SAFETY: `self.inner.buffer` is a valid retained `MTLBuffer` for the
        // duration of this call; `dims` is valid for `dims.len()` elements;
        // `mlx_array_from_metal_buffer_view_with_deleter` unconditionally
        // invokes `release_tracked_metal_buffer(ctx)` exactly once on every
        // path (immediately before returning null on error, or inside the
        // returned array's final `allocator::Data` deleter strictly after
        // `MTL::Buffer::release()`).
        let arr = unsafe {
            mlx_sys::mlx_array_from_metal_buffer_view_with_deleter(
                self.inner.buffer.as_ptr().cast(),
                dims.as_ptr(),
                dims.len(),
                dtype_code,
                Some(release_tracked_metal_buffer),
                ctx,
            )
        };
        if arr.is_null() {
            return Err(format!(
                "{context}: mlx_array_from_metal_buffer_view_with_deleter returned null"
            ));
        }
        Ok(arr)
    }
}

#[cfg(target_os = "macos")]
impl std::ops::Deref for TrackedMetalBuffer {
    type Target = metal::BufferRef;

    fn deref(&self) -> &Self::Target {
        &self.inner.buffer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn guard_create_grow_shrink_zero_and_drop() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let read = || COUNTER.load(Ordering::Acquire);

        assert_eq!(read(), 0);
        {
            let mut g = KvPoolBytesGuard::new_with_counter(&COUNTER, 4096);
            assert_eq!(g.tracked(), 4096);
            assert_eq!(read(), 4096);

            // No-op update must not alter the counter.
            g.update(4096);
            assert_eq!(g.tracked(), 4096);
            assert_eq!(read(), 4096);

            // Grow.
            g.update(16_384);
            assert_eq!(g.tracked(), 16_384);
            assert_eq!(read(), 16_384);

            // Shrink.
            g.update(2048);
            assert_eq!(g.tracked(), 2048);
            assert_eq!(read(), 2048);

            // Update to zero, then back up, then back to zero.
            g.update(0);
            assert_eq!(g.tracked(), 0);
            assert_eq!(read(), 0);

            g.update(8192);
            assert_eq!(g.tracked(), 8192);
            assert_eq!(read(), 8192);
        }
        assert_eq!(read(), 0);

        // Zero-initialized guard adds and subtracts nothing.
        {
            let mut g = KvPoolBytesGuard::new_with_counter(&COUNTER, 0);
            assert_eq!(g.tracked(), 0);
            assert_eq!(read(), 0);
            g.update(0);
            assert_eq!(read(), 0);
        }
        assert_eq!(read(), 0);
    }

    #[test]
    fn guard_multi_guard_concurrent_updates_never_drift() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        const THREADS: usize = 8;
        const ITERS: u64 = 500;

        let barrier = std::sync::Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::with_capacity(THREADS);

        for tid in 0..THREADS {
            let b = std::sync::Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                let base = ((tid as u64) + 1) * 1024;
                let mut g = KvPoolBytesGuard::new_with_counter(&COUNTER, base);
                for i in 0..ITERS {
                    let next = if i % 3 == 0 {
                        base * (1 + (i % 17))
                    } else if i % 3 == 1 {
                        base / 2
                    } else {
                        0
                    };
                    g.update(next);
                }
                // Drop `g` here; all bytes must be returned cleanly.
            }));
        }

        for h in handles {
            h.join().expect("worker thread must not panic");
        }
        assert_eq!(
            COUNTER.load(Ordering::Acquire),
            0,
            "concurrent guards must return counter to exact zero"
        );
    }

    #[test]
    fn guard_drop_on_panic_and_rollback_leaves_no_leak() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let read = || COUNTER.load(Ordering::Acquire);

        let baseline = KvPoolBytesGuard::new_with_counter(&COUNTER, 10_000);
        assert_eq!(read(), 10_000);

        // Simulated failed operation that unwinds after growing its guard.
        let panicked = std::panic::catch_unwind(|| {
            let mut temp = KvPoolBytesGuard::new_with_counter(&COUNTER, 25_000);
            assert_eq!(read(), 35_000);
            temp.update(50_000);
            assert_eq!(read(), 60_000);
            panic!("simulated failure");
        });
        assert!(panicked.is_err());
        assert_eq!(
            read(),
            10_000,
            "panic unwind must drop temporary guard without affecting surviving baseline"
        );

        // Simulated rollback via explicit update back to prior size on error.
        let mut rolling = KvPoolBytesGuard::new_with_counter(&COUNTER, 5_000);
        assert_eq!(read(), 15_000);
        let rollback_err: Result<(), &str> = {
            rolling.update(20_000);
            assert_eq!(read(), 30_000);
            Err("allocation failed")
        };
        if rollback_err.is_err() {
            rolling.update(5_000);
        }
        assert_eq!(read(), 15_000);

        drop(rolling);
        assert_eq!(read(), 10_000);
        drop(baseline);
        assert_eq!(read(), 0);
    }

    #[test]
    fn cuda_kv_live_bytes_ffi_symbols_link_and_read_cleanly() {
        // On non-CUDA builds these always return 0; on CUDA builds with no KV
        // planes created by this test, reading them exercises both atomic FFI paths.
        let vmm = unsafe { mlx_sys::mlx_cuda_kv_vmm_live_bytes() };
        let legacy = unsafe { mlx_sys::mlx_cuda_kv_legacy_live_bytes() };
        #[cfg(target_os = "macos")]
        {
            assert_eq!(vmm, 0);
            assert_eq!(legacy, 0);
        }
        let _ = (vmm, legacy);
    }

    #[test]
    fn metal_view_with_deleter_invokes_release_cb_once_on_null_return() {
        use std::sync::atomic::AtomicUsize;

        unsafe extern "C" fn count_release(ctx: *mut std::ffi::c_void) {
            if !ctx.is_null() {
                // SAFETY: `ctx` points to the stack-pinned `AtomicUsize` for the
                // synchronous duration of the FFI call.
                unsafe {
                    (*ctx.cast::<AtomicUsize>()).fetch_add(1, Ordering::AcqRel);
                }
            }
        }

        let releases = AtomicUsize::new(0);
        let dims = [4i64, 4i64];

        // 1. Null Metal buffer pointer -> returns null and calls release_cb once.
        let arr = unsafe {
            mlx_sys::mlx_array_from_metal_buffer_view_with_deleter(
                std::ptr::null_mut(),
                dims.as_ptr(),
                dims.len(),
                2,
                Some(count_release),
                std::ptr::addr_of!(releases).cast_mut().cast(),
            )
        };
        assert!(arr.is_null());
        assert_eq!(releases.load(Ordering::Acquire), 1);

        // 2. Empty dims (`ndim == 0`) with non-null sentinel pointer -> returns
        //    null before touching `metal_buffer_ptr` and calls release_cb once.
        let mut sentinel: u8 = 0;
        let arr2 = unsafe {
            mlx_sys::mlx_array_from_metal_buffer_view_with_deleter(
                std::ptr::addr_of_mut!(sentinel).cast(),
                std::ptr::null(),
                0,
                2,
                Some(count_release),
                std::ptr::addr_of!(releases).cast_mut().cast(),
            )
        };
        assert!(arr2.is_null());
        assert_eq!(releases.load(Ordering::Acquire), 2);
    }
}
