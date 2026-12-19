//! Process-wide atomic byte accounting for live paged KV-cache pools.
//!
//! Paged KV pools (`LayerKVPool`, `SsdKvPlanes`) allocate GPU buffers directly
//! through Metal / CUDA outside MLX's own allocator, so MLX's `active` and
//! `cache` counters cannot observe them. On macOS Metal (`PoolInner` and
//! `SsdKvPlanes`), each live pool owns a [`KvPoolBytesGuard`] that applies
//! exact deltas to [`LIVE_KV_POOL_BYTES`] on allocation, resize, and drop. On
//! CUDA, VMM planes are tracked atomically at physical `cuMemMap` /
//! `cuMemUnmap` time via `mlx_cuda_kv_vmm_live_bytes()` and legacy external
//! planes are tracked atomically at allocation / final-deleter time via
//! `mlx_cuda_kv_legacy_live_bytes()`, guaranteeing zero drift across concurrent
//! pools and zero leaks even on retained views, deferred unmaps, early return,
//! or panic.

use std::sync::atomic::{AtomicU64, Ordering};

static LIVE_KV_POOL_BYTES: AtomicU64 = AtomicU64::new(0);

/// Exact sum of physically resident GPU KV-cache pool bytes currently owned by
/// live [`crate::LayerKVPool`] (including any CUDA VMM tail chunks or legacy
/// CUDA planes retained by surviving external views) and [`crate::SsdKvPlanes`]
/// instances in this process.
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

/// RAII guard tracking one live KV pool's exact contribution to
/// [`LIVE_KV_POOL_BYTES`].
///
/// Not `Clone` or `Copy` so a single pool's bytes can never be double-counted
/// or double-subtracted.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug)]
pub(crate) struct KvPoolBytesGuard {
    tracked: u64,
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

    /// Create a new guard and immediately record `bytes` into
    /// [`LIVE_KV_POOL_BYTES`].
    #[cfg(target_os = "macos")]
    pub(crate) fn new(bytes: u64) -> Self {
        #[cfg(not(test))]
        {
            if bytes > 0 {
                LIVE_KV_POOL_BYTES.fetch_add(bytes, Ordering::AcqRel);
            }
            Self { tracked: bytes }
        }
        #[cfg(test)]
        {
            Self::new_with_counter(&LIVE_KV_POOL_BYTES, bytes)
        }
    }

    #[cfg(test)]
    fn new_with_counter(counter: &'static AtomicU64, bytes: u64) -> Self {
        if bytes > 0 {
            counter.fetch_add(bytes, Ordering::AcqRel);
        }
        Self {
            tracked: bytes,
            counter,
        }
    }

    /// Update this guard's tracked byte count to `new_bytes`, applying only
    /// the exact unsigned delta against `self.tracked`.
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
        }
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
}
