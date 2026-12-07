//! CPU-visible native Metal banks used without a copy. Volatile and empty
//! banks remain in MLX's active-allocation count until their arrays die;
//! `reclaimable_purgeable_bytes` separates their reclaimable storage for memory
//! admission.

// Expert-slot ownership is added separately from this allocation primitive.
#![allow(dead_code)]

#[cfg(target_os = "macos")]
use crate::array::alloc::SendPtr;
#[cfg(target_os = "macos")]
use napi::bindgen_prelude::*;
#[cfg(target_os = "macos")]
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};

static RECLAIMABLE_PURGEABLE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Bytes held by live arrays whose banks are currently volatile or empty.
pub fn reclaimable_purgeable_bytes() -> u64 {
    RECLAIMABLE_PURGEABLE_BYTES.load(Ordering::Acquire)
}

#[cfg(target_os = "macos")]
fn mincore_pages(
    ptr: SendPtr<u8>,
    nbytes: usize,
    page: usize,
    status: &mut Vec<u8>,
) -> Result<usize> {
    if nbytes == 0 {
        return Ok(0);
    }
    let pages = nbytes.div_ceil(page);
    status.resize(pages, 0);
    // SAFETY: caller guarantees `[ptr, ptr + nbytes)` is a live, page-aligned
    // mapping for the duration of the call; `mincore` writes one byte per page.
    let rc = unsafe { libc::mincore(ptr.0.cast::<c_void>(), nbytes, status.as_mut_ptr().cast()) };
    if rc != 0 {
        return Err(Error::from_reason(format!(
            "purgeable bank: mincore failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(status.iter().filter(|&&v| v & 1 != 0).count())
}

#[cfg(all(target_os = "macos", not(feature = "test-hooks")))]
fn run_chunk_workers<'a, F, S>(workers: usize, spawn_helper: S, drain: &'a F)
where
    F: Fn() + Sync + 'a,
    S: FnMut(&'a F) -> std::io::Result<()>,
{
    run_chunk_workers_inner(workers, spawn_helper, drain);
}

#[cfg(all(target_os = "macos", feature = "test-hooks"))]
#[doc(hidden)]
pub fn run_chunk_workers<'a, F, S>(workers: usize, spawn_helper: S, drain: &'a F)
where
    F: Fn() + Sync + 'a,
    S: FnMut(&'a F) -> std::io::Result<()>,
{
    run_chunk_workers_inner(workers, spawn_helper, drain);
}

#[cfg(target_os = "macos")]
fn run_chunk_workers_inner<'a, F, S>(workers: usize, mut spawn_helper: S, drain: &'a F)
where
    F: Fn() + Sync + 'a,
    S: FnMut(&'a F) -> std::io::Result<()>,
{
    for _ in 0..workers.saturating_sub(1) {
        if spawn_helper(drain).is_err() {
            break;
        }
    }
    drain();
}

mod bank_vis {
    use super::RECLAIMABLE_PURGEABLE_BYTES;
    #[cfg(target_os = "macos")]
    use super::{mincore_pages, run_chunk_workers};
    use crate::array::alloc::SendPtr;
    use crate::array::{DType, MxArray};
    use mlx_sys as sys;
    use napi::bindgen_prelude::*;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::{Arc, Mutex};

    /// Metal's three explicit purgeability levels. `KeepCurrent` is a query, not a
    /// level a bank can transition to.
    #[repr(i32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PurgeableState {
        NonVolatile = 2,
        Volatile = 3,
        Empty = 4,
    }

    impl PurgeableState {
        fn from_code(code: i32) -> Result<Self> {
            match code {
                2 => Ok(Self::NonVolatile),
                3 => Ok(Self::Volatile),
                4 => Ok(Self::Empty),
                _ => Err(Error::from_reason(format!(
                    "Metal returned unknown purgeable state {code}"
                ))),
            }
        }

        fn is_reclaimable(self) -> bool {
            self != Self::NonVolatile
        }
    }

    struct BankShared {
        nbytes: usize,
        state: AtomicI32,
        transition: Mutex<()>,
    }

    impl Drop for BankShared {
        fn drop(&mut self) {
            if self.state.load(Ordering::Acquire) != PurgeableState::NonVolatile as i32 {
                RECLAIMABLE_PURGEABLE_BYTES.fetch_sub(self.nbytes as u64, Ordering::AcqRel);
            }
        }
    }

    unsafe extern "C" fn release_bank(ctx: *mut c_void) {
        if ctx.is_null() {
            return;
        }
        // SAFETY: ctx is one `Arc<BankShared>` reference leaked by
        // `PurgeableBank::new`; MLX calls this once after releasing its buffer.
        unsafe { Arc::decrement_strong_count(ctx.cast::<BankShared>()) };
    }

    /// Whether any array still shares a dropped bank's buffer.
    pub struct BankWatch(std::sync::Weak<BankShared>);

    impl BankWatch {
        pub fn alive(&self) -> bool {
            self.0.strong_count() > 0
        }
    }

    /// One anonymous no-copy Metal allocation and its MLX array.
    ///
    /// Complete GPU reads before making a bank volatile. Before any subsequent CPU
    /// or GPU access, transition it to `NonVolatile` and inspect the returned prior
    /// state: `Empty` means the contents were discarded and every byte must be
    /// refilled. `Volatile` means the contents remain valid.
    pub struct PurgeableBank {
        array: MxArray,
        data: SendPtr<u8>,
        shared: Arc<BankShared>,
    }

    impl PurgeableBank {
        /// Allocate an uninitialized native Metal buffer and expose its shared
        /// CPU contents directly in the non-volatile state.
        pub fn new(shape: &[i64], dtype: DType) -> Result<Self> {
            let mut numel = 1usize;
            for (axis, &dim) in shape.iter().enumerate() {
                let dim = usize::try_from(dim).map_err(|_| {
                    Error::from_reason(format!(
                        "purgeable bank: negative dimension {dim} at axis {axis}"
                    ))
                })?;
                if dim == 0 {
                    return Err(Error::from_reason(
                        "purgeable bank: an empty array cannot be allocated",
                    ));
                }
                numel = numel.checked_mul(dim).ok_or_else(|| {
                    Error::from_reason(format!(
                        "purgeable bank: shape {shape:?} overflows usize at axis {axis}"
                    ))
                })?;
            }
            let nbytes = numel
                .checked_mul(dtype.byte_size())
                .ok_or_else(|| Error::from_reason("purgeable bank: byte size overflows usize"))?;
            let shared = Arc::new(BankShared {
                nbytes,
                state: AtomicI32::new(PurgeableState::NonVolatile as i32),
                transition: Mutex::new(()),
            });
            let ctx = Arc::into_raw(Arc::clone(&shared));
            let mut data = std::ptr::null_mut();
            // SAFETY: `shape` and `data` are valid for the call; one Arc reference
            // stays in the MLX deleter until the last array sharing the buffer dies.
            let handle = unsafe {
                sys::mlx_array_alloc_purgeable(
                    shape.as_ptr(),
                    shape.len(),
                    dtype.code(),
                    &mut data,
                    Some(release_bank),
                    ctx.cast_mut().cast::<c_void>(),
                )
            };
            if handle.is_null() || data.is_null() {
                // SAFETY: the bridge did not adopt this reference on failure.
                unsafe { Arc::decrement_strong_count(ctx) };
                return Err(Error::from_reason(format!(
                    "purgeable bank: Metal allocation of {nbytes} bytes failed"
                )));
            }
            let bank = Self {
                array: MxArray::from_handle(handle, "purgeable_bank")?,
                data: SendPtr(data.cast::<u8>()),
                shared,
            };
            bank.set_purgeable(PurgeableState::NonVolatile)?;
            Ok(bank)
        }

        pub fn array(&self) -> &MxArray {
            &self.array
        }

        /// CPU storage for direct reads or repack output. The caller keeps the
        /// bank non-volatile and excludes GPU access while writing through it.
        pub fn data_ptr(&self) -> SendPtr<u8> {
            self.data
        }

        pub fn nbytes(&self) -> usize {
            self.shared.nbytes
        }

        /// Bytes of the bank's pages resident in RAM now (`mincore`; every byte
        /// where `mincore` is not available).
        pub fn resident_bytes(&self) -> Result<u64> {
            #[cfg(target_os = "macos")]
            {
                let page = crate::array::page_size();
                let mut status = Vec::new();
                let pages = mincore_pages(self.data, self.shared.nbytes, page, &mut status)?;
                Ok((pages * page).min(self.shared.nbytes) as u64)
            }
            #[cfg(not(target_os = "macos"))]
            {
                Ok(self.shared.nbytes as u64)
            }
        }

        /// Bytes of each bank's pages resident in RAM now. On macOS, scans large
        /// bank sets in page-aligned chunks across worker threads so multi-dozen-GiB
        /// banks don't stall single-threaded `mincore` probes.
        pub fn resident_bytes_batch(banks: &[&PurgeableBank]) -> Result<Vec<u64>> {
            #[cfg(target_os = "macos")]
            {
                const PARALLEL_MIN_BYTES: usize = 64 << 20;
                const CHUNK_BYTES: usize = 256 << 20;

                if banks.is_empty() {
                    return Ok(Vec::new());
                }
                let page = crate::array::page_size();
                let total_bytes: usize = banks.iter().map(|b| b.shared.nbytes).sum();
                if total_bytes < PARALLEL_MIN_BYTES {
                    let mut status = Vec::new();
                    let mut out = Vec::with_capacity(banks.len());
                    for b in banks {
                        let pages = mincore_pages(b.data, b.shared.nbytes, page, &mut status)?;
                        out.push((pages * page).min(b.shared.nbytes) as u64);
                    }
                    return Ok(out);
                }

                let chunk_size = (CHUNK_BYTES / page).max(1) * page;
                let mut chunks: Vec<(usize, SendPtr<u8>, usize)> = Vec::new();
                for (idx, b) in banks.iter().enumerate() {
                    let nbytes = b.shared.nbytes;
                    let mut offset = 0usize;
                    while offset < nbytes {
                        let len = chunk_size.min(nbytes - offset);
                        // SAFETY: `offset < nbytes`, staying within the single live
                        // allocation borrowed for the duration of `thread::scope`.
                        let ptr = SendPtr(unsafe { b.data.0.add(offset) });
                        chunks.push((idx, ptr, len));
                        offset += len;
                    }
                }

                let workers = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .clamp(1, 8)
                    .min(chunks.len().max(1));
                let next = std::sync::atomic::AtomicUsize::new(0);
                let page_counts: Vec<std::sync::atomic::AtomicUsize> = (0..banks.len())
                    .map(|_| std::sync::atomic::AtomicUsize::new(0))
                    .collect();
                let first_err: Mutex<Option<Error>> = Mutex::new(None);
                let failed = std::sync::atomic::AtomicBool::new(false);

                let drain = || {
                    let mut status = Vec::new();
                    loop {
                        if failed.load(Ordering::Relaxed) {
                            break;
                        }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(bank_idx, ptr, len)) = chunks.get(i) else {
                            break;
                        };
                        match mincore_pages(ptr, len, page, &mut status) {
                            Ok(pages) => {
                                page_counts[bank_idx].fetch_add(pages, Ordering::Relaxed);
                            }
                            Err(err) => {
                                failed.store(true, Ordering::Relaxed);
                                let mut slot = first_err
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if slot.is_none() {
                                    *slot = Some(err);
                                }
                                break;
                            }
                        }
                    }
                };

                std::thread::scope(|scope| {
                    run_chunk_workers(
                        workers,
                        |work| {
                            std::thread::Builder::new()
                                .name("mlx-mincore".into())
                                .spawn_scoped(scope, work)
                                .map(|_| ())
                        },
                        &drain,
                    );
                });

                if let Some(err) = first_err
                    .into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                {
                    return Err(err);
                }
                Ok(banks
                    .iter()
                    .zip(page_counts)
                    .map(|(b, count)| (count.into_inner() * page).min(b.shared.nbytes) as u64)
                    .collect())
            }
            #[cfg(not(target_os = "macos"))]
            {
                Ok(banks.iter().map(|b| b.shared.nbytes as u64).collect())
            }
        }

        /// Outlives the bank: alive until the last array on its buffer dies.
        pub fn watch(&self) -> BankWatch {
            BankWatch(Arc::downgrade(&self.shared))
        }

        /// Synchronously change Metal's purgeability and return the previous (or,
        /// after an asynchronous reclaim, empty) state.
        pub fn set_purgeable(&self, state: PurgeableState) -> Result<PurgeableState> {
            let _transition = self
                .shared
                .transition
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let tracked = PurgeableState::from_code(self.shared.state.load(Ordering::Acquire))?;
            // SAFETY: this is the live available array returned by the no-copy
            // allocation above; the caller has drained GPU work before reclaiming.
            let previous_code =
                unsafe { sys::mlx_array_set_purgeable_state(self.array.handle.0, state as i32) };
            if previous_code < 0 {
                return Err(Error::from_reason(format!(
                    "purgeable bank: failed to set purgeable state {state:?}"
                )));
            }
            let previous = if previous_code == 1 {
                tracked
            } else {
                PurgeableState::from_code(previous_code)?
            };
            if tracked.is_reclaimable() != state.is_reclaimable() {
                if state.is_reclaimable() {
                    RECLAIMABLE_PURGEABLE_BYTES
                        .fetch_add(self.shared.nbytes as u64, Ordering::AcqRel);
                } else {
                    RECLAIMABLE_PURGEABLE_BYTES
                        .fetch_sub(self.shared.nbytes as u64, Ordering::AcqRel);
                }
            }
            self.shared.state.store(state as i32, Ordering::Release);
            Ok(previous)
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use bank_vis::{BankWatch, PurgeableBank, PurgeableState};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use bank_vis::{BankWatch, PurgeableBank, PurgeableState};
