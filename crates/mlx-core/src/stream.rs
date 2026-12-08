#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

/**
 * MLX Stream Support
 *
 * Provides stream management for asynchronous GPU operations.
 * Streams allow overlapping computation and memory transfers.
 */
use mlx_sys as sys;

/// Device type for MLX streams
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    Cpu = 0,
    Gpu = 1,
}

/// MLX Stream wrapper
#[derive(Debug, Clone, Copy)]
pub struct Stream {
    pub inner: sys::mlx_stream,
}

impl Stream {
    /// Get the default stream for the given device
    pub fn default(device: DeviceType) -> Self {
        let inner = unsafe { sys::mlx_default_stream(device as i32) };
        Stream { inner }
    }

    /// This thread's GPU generation stream, created on first use and reused
    /// for every later turn on the thread.
    ///
    /// MLX keeps a stream's command queue (and every compile-cache entry
    /// keyed by it) in thread-local storage that is freed only at thread
    /// exit, so a stream per turn grows without bound and re-traces every
    /// compiled graph on each turn's first call. The stream is valid only on
    /// the thread that created it.
    pub fn generation() -> Self {
        // MLX-CUDA: a secondary GPU stream made the default makes the eval graph
        // span streams, and the resulting cross-stream synchronization in
        // `cu::AtomicEvent::wait` segfaults. Single-stream eval is correct on
        // CUDA, and CPU-only builds must stay on the CPU default stream.
        if !crate::accelerator::supports_secondary_gpu_streams() {
            return Stream::default(crate::accelerator::default_stream_device());
        }
        thread_local! {
            static GENERATION: std::cell::Cell<Option<Stream>> = const { std::cell::Cell::new(None) };
        }
        GENERATION
            .try_with(|slot| {
                slot.get().unwrap_or_else(|| {
                    let stream = Stream {
                        inner: unsafe { sys::mlx_new_stream(DeviceType::Gpu as i32) },
                    };
                    slot.set(Some(stream));
                    stream
                })
            })
            .unwrap_or_else(|_| Stream::default(DeviceType::Gpu))
    }

    /// Get the device type of this stream
    pub fn device(&self) -> DeviceType {
        match self.inner.device_type {
            0 => DeviceType::Cpu,
            _ => DeviceType::Gpu,
        }
    }

    /// Synchronize with this stream (wait for all operations to complete)
    pub fn synchronize(&self) {
        unsafe { sys::mlx_stream_synchronize(self.inner) }
    }

    /// Make this stream the default for its device
    pub fn make_default(&self) {
        unsafe { sys::mlx_set_default_stream(self.inner) }
    }
}

/// Stream context manager (RAII pattern)
///
/// When created, sets the given stream as default.
/// When dropped, restores the previous default stream.
///
/// # Example
/// ```no_run
/// # use mlx_core::stream::{Stream, StreamContext};
/// let generation_stream = Stream::generation();
/// {
///     let _ctx = StreamContext::new(generation_stream);
///     // All operations here use generation_stream
/// }
/// // Original default stream restored
/// ```
pub struct StreamContext {
    original_stream: Stream,
}

impl StreamContext {
    /// Create a new stream context, setting the given stream as default
    pub fn new(stream: Stream) -> Self {
        // Save current default stream
        let original_stream = Stream::default(stream.device());

        // Set new stream as default
        stream.make_default();

        StreamContext { original_stream }
    }
}

impl Drop for StreamContext {
    fn drop(&mut self) {
        // Restore original stream
        self.original_stream.make_default();
    }
}

/// Wired Limit Context Manager (RAII pattern)
///
/// Temporarily requests wired memory for Metal GPU operations, following
/// mlx-lm's `wired_limit` policy or an independently admitted working-set bound.
///
/// When created:
/// - Checks if Metal is available
/// - Calculates model size and compares to max_recommended_working_set_size
/// - Requests the selected limit, capped at max_recommended_working_set_size
/// - Keeps the largest request while overlapping contexts are active
/// - Stores streams to synchronize on exit
///
/// When dropped:
/// - Synchronizes all provided streams (waits for GPU operations to complete)
/// - Restores the original wired limit after the last overlapping context exits
///
/// # Why this matters
/// - Metal GPU has finite "wired" memory (cannot be paged out)
/// - Setting appropriate limits prevents thrashing and out-of-memory errors
/// - Synchronization before changing limits prevents race conditions
///
/// # Example
/// ```no_run
/// # use mlx_core::stream::{Stream, WiredLimitContext};
/// # let model_size_bytes = 1024;
/// let generation_stream = Stream::generation();
/// {
///     let _ctx = WiredLimitContext::new(model_size_bytes, vec![generation_stream]);
///     // All operations here benefit from proper wired memory limit
///     // generation runs...
/// }
/// // Streams synchronized, original limit restored
/// ```
pub struct WiredLimitContext {
    /// Process-wide lease. Overlapping turns may finish in any order.
    lease: Option<u64>,
    streams: Vec<Stream>,
}

impl WiredLimitContext {
    /// Create a new wired limit context
    ///
    /// # Arguments
    /// * `model_size_bytes` - Total size of model parameters in bytes
    /// * `streams` - Streams to synchronize before restoring limit (usually `vec![generation_stream]`)
    pub fn new(model_size_bytes: usize, streams: Vec<Stream>) -> Self {
        Self::with_limit(model_size_bytes, usize::MAX, streams)
    }

    /// Request residency only up to an independently admitted working set.
    /// This changes pinning, not the allocator's allocation or cache limits.
    pub(crate) fn bounded(bytes: usize, streams: Vec<Stream>) -> Self {
        Self::with_limit(bytes, bytes, streams)
    }

    fn with_limit(model_size_bytes: usize, limit: usize, streams: Vec<Stream>) -> Self {
        let max_rec_size = Self::get_max_working_set_size();
        if max_rec_size == 0 {
            // Metal unavailable or device_info missing the entry —
            // never set a wired limit, so Drop has nothing to restore.
            return Self {
                lease: None,
                streams: Vec::new(),
            };
        }

        // Check if model is close to memory limit (> 90%)
        if model_size_bytes > (max_rec_size * 9 / 10) {
            let model_mb = model_size_bytes / (1024 * 1024);
            let max_rec_mb = max_rec_size / (1024 * 1024);
            tracing::warn!(
                "[wired_limit] Generating with a model that requires {} MB \
                 which is close to the maximum recommended size of {} MB. \
                 This can be slow. Consider using a smaller model or increasing system memory.",
                model_mb,
                max_rec_mb
            );
        }

        let requested = limit.min(max_rec_size);
        let lease = wired_leases()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire(requested, set_wired_limit);
        Self {
            lease,
            streams: if lease.is_some() { streams } else { Vec::new() },
        }
    }

    /// Query GPU's `max_recommended_working_set_size` in bytes.
    /// Returns 0 if Metal is unavailable or device info can't be read.
    pub(crate) fn get_max_working_set_size() -> usize {
        let mut value = 0u64;
        // Use the typed bridge instead of reparsing the diagnostic device-info
        // JSON. The emitter intentionally includes whitespace after `:`, and
        // the former digit-only parser treated that valid representation as
        // zero, silently disabling both the wired limit and memory budgets
        // derived from Metal's recommended working set.
        if unsafe { sys::mlx_max_recommended_working_set_size(&mut value) } != 0 {
            return 0;
        }
        usize::try_from(value).unwrap_or(usize::MAX)
    }
}

mod wired_leases_impl {
    /// MLX's wired limit is process-global. Keep the largest admitted request
    /// until the last overlapping lease finishes; lowering it between active
    /// turns would churn residency while their GPU streams are still running.
    /// Failed final restores retain the baseline so a later lease can retry it.
    #[derive(Default)]
    pub struct WiredLeases {
        pub baseline: Option<usize>,
        pub current: usize,
        next_id: u64,
        pub active: std::collections::HashSet<u64>,
    }

    impl WiredLeases {
        pub fn acquire(
            &mut self,
            requested: usize,
            mut set: impl FnMut(usize) -> Option<usize>,
        ) -> Option<u64> {
            let id = self.next_id.checked_add(1)?;
            if self.baseline.is_none() || requested > self.current {
                let previous = set(requested)?;
                self.baseline.get_or_insert(previous);
                self.current = requested;
            }
            self.next_id = id;
            self.active.insert(id);
            Some(id)
        }

        pub fn release(&mut self, id: u64, mut set: impl FnMut(usize) -> Option<usize>) {
            if !self.active.remove(&id) || !self.active.is_empty() {
                return;
            }
            if let Some(baseline) = self.baseline
                && set(baseline).is_some()
            {
                self.current = baseline;
                self.baseline = None;
            }
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
use wired_leases_impl::WiredLeases;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use wired_leases_impl::WiredLeases;

fn wired_leases() -> &'static std::sync::Arc<std::sync::Mutex<WiredLeases>> {
    static LEASES: std::sync::OnceLock<std::sync::Arc<std::sync::Mutex<WiredLeases>>> =
        std::sync::OnceLock::new();
    LEASES.get_or_init(Default::default)
}

/// A model's MLX wired lease for its life (Splash `metal::Residency` holds
/// every buffer of the backend). It lapses with the process residency clock
/// and is taken again by the next command; it never synchronizes a stream.
pub struct WiredResidency {
    clock: std::sync::Arc<mlx_paged_attn::residency::Clock>,
    leases: std::sync::Arc<std::sync::Mutex<WiredLeases>>,
    set: fn(usize) -> Option<usize>,
    max_rec: usize,
    bytes: Box<dyn Fn() -> usize + Send + Sync>,
    lease: std::sync::Mutex<Option<u64>>,
}

impl WiredResidency {
    /// `bytes` is read at every acquisition and capped at the recommended
    /// working set; no Metal working set means no lease.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn new(bytes: impl Fn() -> usize + Send + Sync + 'static) -> std::sync::Arc<Self> {
        Self::new_inner(bytes)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn new(bytes: impl Fn() -> usize + Send + Sync + 'static) -> std::sync::Arc<Self> {
        Self::new_inner(bytes)
    }

    fn new_inner(bytes: impl Fn() -> usize + Send + Sync + 'static) -> std::sync::Arc<Self> {
        let residency = Self::with_parts(
            std::sync::Arc::clone(mlx_paged_attn::residency::clock()),
            std::sync::Arc::clone(wired_leases()),
            set_wired_limit,
            WiredLimitContext::get_max_working_set_size(),
            Box::new(bytes),
        );
        let resident: std::sync::Arc<dyn mlx_paged_attn::residency::Resident> = residency.clone();
        mlx_paged_attn::residency::register(std::sync::Arc::downgrade(&resident));
        residency
    }

    /// `max_rec` minus the paged pools' own residency sets.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn working_set_minus_pools() -> usize {
        Self::working_set_minus_pools_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn working_set_minus_pools() -> usize {
        Self::working_set_minus_pools_inner()
    }

    fn working_set_minus_pools_inner() -> usize {
        let pools =
            usize::try_from(mlx_paged_attn::residency::pool_set_bytes()).unwrap_or(usize::MAX);
        WiredLimitContext::get_max_working_set_size().saturating_sub(pools)
    }

    #[cfg(not(feature = "test-hooks"))]
    fn with_parts(
        clock: std::sync::Arc<mlx_paged_attn::residency::Clock>,
        leases: std::sync::Arc<std::sync::Mutex<WiredLeases>>,
        set: fn(usize) -> Option<usize>,
        max_rec: usize,
        bytes: Box<dyn Fn() -> usize + Send + Sync>,
    ) -> std::sync::Arc<Self> {
        Self::with_parts_impl(clock, leases, set, max_rec, bytes)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn with_parts(
        clock: std::sync::Arc<mlx_paged_attn::residency::Clock>,
        leases: std::sync::Arc<std::sync::Mutex<WiredLeases>>,
        set: fn(usize) -> Option<usize>,
        max_rec: usize,
        bytes: Box<dyn Fn() -> usize + Send + Sync>,
    ) -> std::sync::Arc<Self> {
        Self::with_parts_impl(clock, leases, set, max_rec, bytes)
    }

    fn with_parts_impl(
        clock: std::sync::Arc<mlx_paged_attn::residency::Clock>,
        leases: std::sync::Arc<std::sync::Mutex<WiredLeases>>,
        set: fn(usize) -> Option<usize>,
        max_rec: usize,
        bytes: Box<dyn Fn() -> usize + Send + Sync>,
    ) -> std::sync::Arc<Self> {
        let residency = std::sync::Arc::new(Self {
            clock,
            leases,
            set,
            max_rec,
            bytes,
            lease: std::sync::Mutex::new(None),
        });
        residency.acquire();
        mlx_paged_attn::residency::mark(&residency.clock, std::time::Instant::now());
        residency
    }

    fn acquire(&self) {
        let mut lease = self.lease.lock().unwrap_or_else(|e| e.into_inner());
        if lease.is_some() || self.max_rec == 0 {
            return;
        }
        let requested = (self.bytes)().min(self.max_rec);
        if requested == 0 {
            return;
        }
        *lease = self
            .leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire(requested, self.set);
    }

    fn release(&self) {
        let Some(id) = self.lease.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        self.leases
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(id, self.set);
    }

    /// One drive iteration: the clock cannot lapse until the guard drops.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn begin(self: &std::sync::Arc<Self>) -> WiredUse {
        self.begin_impl()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn begin(self: &std::sync::Arc<Self>) -> WiredUse {
        self.begin_impl()
    }

    fn begin_impl(self: &std::sync::Arc<Self>) -> WiredUse {
        self.clock.open();
        WiredUse {
            residency: std::sync::Arc::clone(self),
            used: false,
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn for_test(
        clock: std::sync::Arc<mlx_paged_attn::residency::Clock>,
    ) -> std::sync::Arc<Self> {
        Self::with_parts(
            clock,
            std::sync::Arc::default(),
            |_| Some(0),
            1,
            Box::new(|| 1),
        )
    }

    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn leased(&self) -> bool {
        self.lease
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
}

impl mlx_paged_attn::residency::Resident for WiredResidency {
    fn hold(&self) {
        self.acquire();
    }

    fn lapse(&self) {
        self.release();
    }
}

impl Drop for WiredResidency {
    fn drop(&mut self) {
        self.release();
    }
}

mod wired_use_impl {
    use super::WiredResidency;

    /// A drive iteration of a model holding a [`WiredResidency`].
    pub struct WiredUse {
        pub(super) residency: std::sync::Arc<WiredResidency>,
        pub(super) used: bool,
    }

    impl WiredUse {
        /// Splash `Residency::use` before GPU work: the lease is taken again if
        /// it lapsed, and the clock is stamped.
        pub fn mark(&mut self) {
            self.residency.acquire();
            mlx_paged_attn::residency::mark(&self.residency.clock, std::time::Instant::now());
            self.used = true;
        }

        /// The iteration submitted GPU work: stamp the clock when it ends.
        pub fn used(&mut self) {
            self.used = true;
        }
    }

    impl Drop for WiredUse {
        fn drop(&mut self) {
            self.residency
                .clock
                .close(self.used.then(std::time::Instant::now));
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use wired_use_impl::WiredUse;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use wired_use_impl::WiredUse;

fn set_wired_limit(requested: usize) -> Option<usize> {
    let mut previous = 0u64;
    if unsafe { sys::mlx_set_wired_limit(requested as u64, &mut previous) } != 0 {
        return None;
    }
    tracing::debug!(previous, requested, "Updated Metal wired memory limit");
    Some(previous as usize)
}

impl Drop for WiredLimitContext {
    fn drop(&mut self) {
        let Some(lease) = self.lease else { return };
        // Synchronize without holding the process-wide lock. Only the final
        // lease restores the baseline, after every owner's stream has drained.
        for stream in &self.streams {
            stream.synchronize();
        }
        wired_leases()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .release(lease, set_wired_limit);
    }
}
