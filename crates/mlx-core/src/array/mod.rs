// Existing submodules
pub mod alloc;
pub mod attention;
pub mod banded_attention;
mod handle;
pub mod kv_int8;
pub mod mask;
mod packed_u32;
pub mod padding;
pub mod purgeable;
pub mod state_codec;

// New submodules (decomposed from this file)
mod comparison;
mod creation;
mod data;
pub mod memory;
mod ops;
mod random;
mod reduction;
mod shape;

// Re-exports from existing submodules
pub use attention::{
    scaled_dot_product_attention, scaled_dot_product_attention_causal,
    scaled_dot_product_attention_windowed,
};
pub use banded_attention::banded_attention;
#[cfg(not(feature = "test-hooks"))]
pub(crate) use handle::MxHandle;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use handle::MxHandle;
pub(crate) use handle::check_handle;
#[cfg(not(feature = "test-hooks"))]
pub(crate) use packed_u32::{PackedU32Builder, PackedU32Slot};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use packed_u32::{PackedU32Builder, PackedU32Slot};
pub use padding::{PaddedSequences, pad_float_sequences, pad_sequences};

#[cfg(unix)]
pub fn page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(size).unwrap_or(16384)
}

#[cfg(windows)]
pub fn page_size() -> usize {
    use std::mem::MaybeUninit;
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

    let mut info = MaybeUninit::<SYSTEM_INFO>::uninit();
    // SAFETY: GetSystemInfo initializes the writable SYSTEM_INFO.
    unsafe {
        GetSystemInfo(info.as_mut_ptr());
        info.assume_init().dwPageSize as usize
    }
}

// Re-exports from memory submodule (used across the crate)
pub use memory::{
    CUDA_AUTO_CACHE_LIMIT_BYTES, CUDA_IDLE_CACHE_TARGET_BYTES,
    PAGED_DECODE_CACHE_CLEAR_INTERVAL_DEFAULT, PAGED_PREFILL_CHUNK_SIZE_DEFAULT,
    PAGED_PREFILL_EVAL_INTERVAL_DEFAULT, SoftTrimPhase, clear_cache, compile_clear_cache,
    cuda_idle_cache_target_bytes, cuda_memory_pressure_is_tight, cuda_memory_pressure_is_tight_now,
    cuda_soft_trim_effective_cap, enable_tf32, get_active_memory, get_cache_memory,
    get_peak_memory, heavy_cleanup, maybe_clear_cache_for_paged_step,
    maybe_eval_clear_for_paged_prefill_layer, metal_soft_trim_target,
    paged_decode_cache_clear_interval, paged_prefill_chunk_size, paged_prefill_eval_interval,
    reset_peak_memory, set_cache_limit, set_memory_limit, set_thread_tf32, soft_trim_bounds,
    soft_trim_cache, synchronize, synchronize_and_clear_cache, thread_tf32_override, trim_cache,
    trim_cache_if_above, trim_cuda_cache_on_idle, trim_cuda_cache_on_reset,
    trim_metal_cache_on_idle,
};

#[cfg(any(test, feature = "test-hooks"))]
pub use data::fail_native_call_at;
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub use data::fail_native_calls_at;
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub use data::fail_next_native_call;
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub use data::host_waits;
#[cfg(any(test, feature = "test-hooks"))]
pub use data::take_waited_evals;
#[cfg(any(test, feature = "test-hooks"))]
pub use data::unready_id_reads;

use mlx_sys as sys;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::sync::Arc;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[napi]
pub enum DType {
    Float32 = 0,
    Int32 = 1,
    Float16 = 2,
    BFloat16 = 3,
    Uint32 = 4,
    Uint8 = 5,
    /// Signed int8 — sym8 per-output-channel symmetric quantized weights.
    Int8 = 6,
}

impl DType {
    fn code(self) -> i32 {
        self as i32
    }

    /// Byte size per element for this dtype.
    /// Used to pre-compute SafeTensors data offsets without materializing tensors.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn byte_size(self) -> usize {
        self.byte_size_inner()
    }

    /// Byte size per element for this dtype.
    /// Used to pre-compute SafeTensors data offsets without materializing tensors.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn byte_size(self) -> usize {
        self.byte_size_inner()
    }

    fn byte_size_inner(self) -> usize {
        match self {
            DType::Float32 | DType::Int32 | DType::Uint32 => 4,
            DType::Float16 | DType::BFloat16 => 2,
            DType::Uint8 | DType::Int8 => 1,
        }
    }

    /// MLX floating-point type promotion (`result_type(a, b)` for floating dtypes).
    /// Returns `None` if either dtype is non-floating.
    pub(crate) fn promote_float(self, other: Self) -> Option<Self> {
        match (self, other) {
            (DType::Float32, DType::Float32 | DType::BFloat16 | DType::Float16)
            | (DType::BFloat16 | DType::Float16, DType::Float32) => Some(DType::Float32),
            (DType::BFloat16, DType::BFloat16) => Some(DType::BFloat16),
            (DType::Float16, DType::Float16) => Some(DType::Float16),
            (DType::BFloat16, DType::Float16) | (DType::Float16, DType::BFloat16) => {
                Some(DType::Float32)
            }
            _ => None,
        }
    }
}

impl TryFrom<i32> for DType {
    type Error = Error;

    fn try_from(value: i32) -> Result<Self> {
        match value {
            0 => Ok(DType::Float32),
            1 => Ok(DType::Int32),
            2 => Ok(DType::Float16),
            3 => Ok(DType::BFloat16),
            4 => Ok(DType::Uint32),
            5 => Ok(DType::Uint8),
            6 => Ok(DType::Int8),
            other => Err(Error::from_reason(format!(
                "Unsupported dtype code {other}"
            ))),
        }
    }
}

#[napi]
pub struct MxArray {
    pub(crate) handle: Arc<MxHandle>,
}

impl MxArray {
    /// Takes ownership of `handle`. Crate-private in shipping builds: with
    /// the public `as_raw_ptr`, a public safe constructor would let safe code
    /// make two owners of one native array and double-free it.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn from_handle(handle: *mut sys::mlx_array, context: &str) -> Result<Self> {
        Self::from_owned_handle(handle, context)
    }

    #[cfg(feature = "test-hooks")]
    pub fn from_handle(handle: *mut sys::mlx_array, context: &str) -> Result<Self> {
        Self::from_owned_handle(handle, context)
    }

    fn from_owned_handle(handle: *mut sys::mlx_array, context: &str) -> Result<Self> {
        #[cfg(all(any(test, feature = "test-hooks"), windows))]
        windows_test_thread_cleanup::arm();
        Ok(Self {
            handle: Arc::new(MxHandle(check_handle(handle, context)?)),
        })
    }

    /// Get the raw MLX array pointer for FFI operations
    ///
    /// This is primarily used for Metal buffer extraction to enable
    /// GPU kernel dispatch with external Metal infrastructure.
    ///
    /// # Safety
    /// The returned pointer is only valid as long as this MxArray exists.
    /// Do not use the pointer after the MxArray is dropped.
    pub fn as_raw_ptr(&self) -> *mut sys::mlx_array {
        self.handle.0
    }
}

impl Clone for MxArray {
    fn clone(&self) -> Self {
        Self {
            handle: Arc::clone(&self.handle),
        }
    }
}

/// On Windows CUDA, MLX caches thread-local cuDNN handles and graphs whose C++
/// TLS destructors run under the Windows Loader Lock (`DllMain` / PE TLS
/// callbacks), where `cudnnDestroy` fails with `cudaErrorDevicesUnavailable`
/// and aborts (`0xc0000409`). Production `ModelThread`s call
/// `mlx_clear_streams()` before exit; libtest worker threads do not.
///
/// Windows invokes FLS (`FlsAlloc`) callbacks from `RtlExitUserThread` *before*
/// `LdrShutdownThread` acquires the Loader Lock, so arming a test-only FLS slot
/// releases per-thread cuDNN/CUDA stream state cleanly for every `#[test]`.
#[cfg(all(any(test, feature = "test-hooks"), windows))]
mod windows_test_thread_cleanup {
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::sync::OnceLock;

    const FLS_OUT_OF_INDEXES: u32 = 0xFFFF_FFFF;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn FlsAlloc(lp_callback: Option<unsafe extern "system" fn(*mut c_void)>) -> u32;
        fn FlsSetValue(dw_fls_index: u32, lp_fls_data: *const c_void) -> i32;
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlDllShutdownInProgress() -> u8;
    }

    unsafe extern "system" fn on_thread_exit(data: *mut c_void) {
        if data.is_null() {
            return;
        }
        // Skip during ExitProcess (LdrShutdownProcess holds the Loader Lock).
        if unsafe { RtlDllShutdownInProgress() } != 0 {
            return;
        }
        unsafe {
            mlx_sys::mlx_clear_streams();
        }
    }

    static FLS_INDEX: OnceLock<u32> = OnceLock::new();

    thread_local! {
        static ARMED: Cell<bool> = const { Cell::new(false) };
    }

    #[inline]
    pub(super) fn arm() {
        ARMED.with(|armed| {
            if armed.get() {
                return;
            }
            armed.set(true);
            let idx = *FLS_INDEX.get_or_init(|| unsafe { FlsAlloc(Some(on_thread_exit)) });
            if idx != FLS_OUT_OF_INDEXES {
                unsafe {
                    FlsSetValue(idx, std::ptr::dangling::<c_void>());
                }
            }
        });
    }
}
