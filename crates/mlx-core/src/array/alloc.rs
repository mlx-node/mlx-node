//! Uninitialized MLX-owned destination buffers written through raw pointers,
//! and numeric ops pinned to the CPU device per call. The CPU ops never touch
//! MLX's process-wide default device (unlike `CpuConvertGuard`), so they are
//! safe on a model thread while other threads run GPU work.

use super::{DType, MxArray};
use mlx_sys as sys;
use napi::bindgen_prelude::*;
use std::ffi::CString;

mod raw_ptrs {
    use super::OutLayout;

    /// A raw pointer that may cross threads. Whoever creates one guarantees the
    /// pointee outlives every use and that no two users write the same bytes.
    #[derive(Clone, Copy, Debug)]
    pub struct SendPtr<T>(pub *mut T);
    unsafe impl<T> Send for SendPtr<T> {}
    unsafe impl<T> Sync for SendPtr<T> {}

    /// CPU-visible storage of one tensor's destination arrays.
    #[derive(Clone, Copy, Debug)]
    pub struct DstPtrs {
        pub weight: SendPtr<u8>,
        pub scales: Option<SendPtr<u8>>,
        pub biases: Option<SendPtr<u8>>,
        pub rows: usize,
        pub k: usize,
        pub layout: OutLayout,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use raw_ptrs::{DstPtrs, SendPtr};
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use raw_ptrs::{DstPtrs, SendPtr};

/// Row order of a packed tensor's destination arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutLayout {
    RowMajor,
    /// `[N/64][cols/unit][64][unit]` (`kquant_tile_rows`).
    Tiled64,
}

mod residency_vis {
    #[cfg(unix)]
    use super::MxArray;
    use mlx_sys as sys;

    /// Standing Metal residency set keeping backing buffers' GPU page tables
    /// resident across command buffers. Must be dropped before the arrays it tracks.
    pub struct MetalResidencySet {
        handle: *mut std::ffi::c_void,
    }

    // SAFETY: `MTL::ResidencySet` is reference-counted and thread-safe for
    // `requestResidency()` and final teardown when uniquely owned here.
    unsafe impl Send for MetalResidencySet {}
    unsafe impl Sync for MetalResidencySet {}

    impl MetalResidencySet {
        #[cfg(unix)]
        pub fn create(arrays: &[&MxArray]) -> Option<Self> {
            if arrays.is_empty() {
                return None;
            }
            let ptrs: Vec<*mut sys::mlx_array> = arrays.iter().map(|a| a.handle.0).collect();
            // SAFETY: every handle in `ptrs` points to a live `MxArray` for the call.
            let handle = unsafe { sys::mlx_metal_residency_set_create(ptrs.as_ptr(), ptrs.len()) };
            (!handle.is_null()).then_some(Self { handle })
        }

        pub fn request(&self) {
            // SAFETY: `self.handle` is a live residency set owned by `self`.
            unsafe { sys::mlx_metal_residency_set_request(self.handle) };
        }
    }

    impl Drop for MetalResidencySet {
        fn drop(&mut self) {
            // SAFETY: `self.handle` is uniquely owned and destroyed once on drop.
            unsafe { sys::mlx_metal_residency_set_destroy(self.handle) };
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use residency_vis::MetalResidencySet;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use residency_vis::MetalResidencySet;

impl MxArray {
    /// A row-contiguous `shape` / `dtype` array over a fresh, uninitialized
    /// buffer, its storage pointer and its byte length. Model thread only. The
    /// pointer is valid while the array lives and before any GPU op writes
    /// it; every byte is garbage until the caller writes it.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn alloc_uninit(
        shape: &[i64],
        dtype: DType,
    ) -> Result<(MxArray, SendPtr<u8>, usize)> {
        Self::alloc_uninit_inner(shape, dtype)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn alloc_uninit(shape: &[i64], dtype: DType) -> Result<(MxArray, SendPtr<u8>, usize)> {
        Self::alloc_uninit_inner(shape, dtype)
    }

    fn alloc_uninit_inner(shape: &[i64], dtype: DType) -> Result<(MxArray, SendPtr<u8>, usize)> {
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `shape` is valid for `shape.len()` elements and `data` is a
        // writable out-pointer.
        let handle = unsafe {
            sys::mlx_array_alloc_uninit(shape.as_ptr(), shape.len(), dtype.code(), &mut data)
        };
        if handle.is_null() || data.is_null() {
            return Err(Error::from_reason(format!(
                "alloc_uninit failed for shape {shape:?} dtype {dtype:?}"
            )));
        }
        let array = MxArray::from_handle(handle, "array_alloc_uninit")?;
        let bytes = array.nbytes();
        Ok((array, SendPtr(data.cast::<u8>()), bytes))
    }

    /// Allocate a row-contiguous uninitialized leaf array directly in CUDA
    /// device memory (`device == 0`, `cudaMallocAsync`) so GPU repack and
    /// inference kernels get full L2 cache and unified-memory bandwidth on
    /// Windows WDDM. Returns `Ok(None)` on non-CUDA builds or when CUDA is
    /// unavailable so callers fall back cleanly to `alloc_uninit`.
    #[cfg(not(feature = "test-hooks"))]
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    pub(crate) fn alloc_gpu_uninit(shape: &[i64], dtype: DType) -> Result<Option<MxArray>> {
        Self::alloc_gpu_uninit_inner(shape, dtype)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn alloc_gpu_uninit(shape: &[i64], dtype: DType) -> Result<Option<MxArray>> {
        Self::alloc_gpu_uninit_inner(shape, dtype)
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    fn alloc_gpu_uninit_inner(shape: &[i64], dtype: DType) -> Result<Option<MxArray>> {
        // SAFETY: `shape` is valid for `shape.len()` elements.
        let handle =
            unsafe { sys::mlx_array_alloc_gpu_uninit(shape.as_ptr(), shape.len(), dtype.code()) };
        if handle.is_null() {
            return Ok(None);
        }
        Ok(Some(MxArray::from_handle(
            handle,
            "array_alloc_gpu_uninit",
        )?))
    }

    /// If this settled row-contiguous array resides in CUDA pinned-host memory
    /// (`device == -1`), copy it into CUDA device memory (`device >= 0`) and
    /// return the new GPU-resident array. Returns `Ok(None)` when already on
    /// GPU device or on non-CUDA builds (caller keeps the original array).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn ensure_cuda_device(&self) -> Result<Option<MxArray>> {
        self.ensure_cuda_device_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn ensure_cuda_device(&self) -> Result<Option<MxArray>> {
        self.ensure_cuda_device_inner()
    }

    fn ensure_cuda_device_inner(&self) -> Result<Option<MxArray>> {
        // SAFETY: `self.handle.0` is a live `mlx_array` handle.
        let handle = unsafe { sys::mlx_array_ensure_cuda_device(self.handle.0) };
        if handle.is_null() {
            return Ok(None);
        }
        Ok(Some(MxArray::from_handle(
            handle,
            "array_ensure_cuda_device",
        )?))
    }

    /// Returns this array's byte size iff it is a CUDA host-backed (`device < 0`)
    /// array eligible for `ensure_cuda_device()`, else `0`.
    pub fn cuda_host_bytes(&self) -> usize {
        // SAFETY: `self.handle.0` is a live `mlx_array` handle.
        unsafe { sys::mlx_array_cuda_host_bytes(self.handle.0) }
    }

    /// Whether this array is already evaluated and backed by CUDA host memory
    /// (`device < 0`), without triggering evaluation of lazy arrays.
    pub(crate) fn is_settled_cuda_host(&self) -> bool {
        self.is_available() && self.cuda_host_bytes() > 0
    }

    /// Evaluate if lazy, and if settled in CUDA pinned-host memory (`device < 0`),
    /// copy into CUDA device memory (`device >= 0`), replacing `self` in place and
    /// returning the promoted byte count (`0` if already on device or non-CUDA).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn promote_cuda_device(&mut self) -> Result<usize> {
        self.promote_cuda_device_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn promote_cuda_device(&mut self) -> Result<usize> {
        self.promote_cuda_device_inner()
    }

    fn promote_cuda_device_inner(&mut self) -> Result<usize> {
        if !crate::accelerator::cuda_ops_available() {
            return Ok(0);
        }
        if !self.is_available() {
            self.eval();
        }
        let bytes = self.cuda_host_bytes();
        if bytes == 0 {
            return Ok(0);
        }
        if let Some(dev) = self.ensure_cuda_device()? {
            *self = dev;
            Ok(bytes)
        } else {
            Ok(0)
        }
    }

    /// Wrap a page-aligned read-only mmap slice as a zero-copy `uint8`
    /// `[n_pages, page_size]` Metal array without charging MLX active memory.
    /// `release_fn(ctx)` is invoked once after the last array and in-flight
    /// GPU command buffer finish using the buffer, and never on `Err`.
    ///
    /// # Safety
    /// `aligned_ptr..aligned_ptr + aligned_len` must remain a valid readable
    /// mapping until `release_fn(ctx)` runs (possibly on a Metal completion
    /// thread), and `release_fn(ctx)` must be safe to call from any thread.
    #[cfg(not(feature = "test-hooks"))]
    #[allow(dead_code)]
    pub(crate) unsafe fn from_mmap_readonly(
        aligned_ptr: *const std::ffi::c_void,
        aligned_len: usize,
        release_fn: unsafe extern "C" fn(*mut std::ffi::c_void),
        ctx: *mut std::ffi::c_void,
    ) -> Result<MxArray> {
        // SAFETY: caller upholds `from_mmap_readonly_inner` invariants.
        unsafe { Self::from_mmap_readonly_inner(aligned_ptr, aligned_len, release_fn, ctx) }
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(dead_code)]
    pub unsafe fn from_mmap_readonly(
        aligned_ptr: *const std::ffi::c_void,
        aligned_len: usize,
        release_fn: unsafe extern "C" fn(*mut std::ffi::c_void),
        ctx: *mut std::ffi::c_void,
    ) -> Result<MxArray> {
        // SAFETY: caller upholds `from_mmap_readonly_inner` invariants.
        unsafe { Self::from_mmap_readonly_inner(aligned_ptr, aligned_len, release_fn, ctx) }
    }

    #[allow(dead_code)]
    unsafe fn from_mmap_readonly_inner(
        aligned_ptr: *const std::ffi::c_void,
        aligned_len: usize,
        release_fn: unsafe extern "C" fn(*mut std::ffi::c_void),
        ctx: *mut std::ffi::c_void,
    ) -> Result<MxArray> {
        // SAFETY: caller upholds pointer lifetime and cross-thread release
        // invariants; the C++ bridge never invokes `release_fn` on null return.
        let handle = unsafe {
            sys::mlx_array_from_mmap_readonly(
                aligned_ptr.cast_mut(),
                aligned_len,
                Some(release_fn),
                ctx,
            )
        };
        if handle.is_null() {
            return Err(Error::from_reason(format!(
                "from_mmap_readonly failed for ptr {aligned_ptr:p} len {aligned_len}"
            )));
        }
        MxArray::from_handle(handle, "array_from_mmap_readonly")
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn astype_cpu(&self, dtype: DType) -> Result<MxArray> {
        self.astype_cpu_inner(dtype)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn astype_cpu(&self, dtype: DType) -> Result<MxArray> {
        self.astype_cpu_inner(dtype)
    }

    fn astype_cpu_inner(&self, dtype: DType) -> Result<MxArray> {
        // SAFETY: the handle is a live array.
        let handle = unsafe { sys::mlx_array_astype_cpu(self.handle.0, dtype.code()) };
        MxArray::from_handle(handle, "array_astype_cpu")
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn log_cpu(&self) -> Result<MxArray> {
        self.log_cpu_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn log_cpu(&self) -> Result<MxArray> {
        self.log_cpu_inner()
    }

    fn log_cpu_inner(&self) -> Result<MxArray> {
        // SAFETY: the handle is a live array.
        let handle = unsafe { sys::mlx_array_log_cpu(self.handle.0) };
        MxArray::from_handle(handle, "array_log_cpu")
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn negative_cpu(&self) -> Result<MxArray> {
        self.negative_cpu_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn negative_cpu(&self) -> Result<MxArray> {
        self.negative_cpu_inner()
    }

    fn negative_cpu_inner(&self) -> Result<MxArray> {
        // SAFETY: the handle is a live array.
        let handle = unsafe { sys::mlx_array_negative_cpu(self.handle.0) };
        MxArray::from_handle(handle, "array_negative_cpu")
    }

    /// The scalar takes `mul_scalar`'s dtype rule, so the bytes equal that op.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn mul_scalar_cpu(&self, s: f64) -> Result<MxArray> {
        self.mul_scalar_cpu_inner(s)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn mul_scalar_cpu(&self, s: f64) -> Result<MxArray> {
        self.mul_scalar_cpu_inner(s)
    }

    fn mul_scalar_cpu_inner(&self, s: f64) -> Result<MxArray> {
        // SAFETY: the handle is a live array.
        let handle = unsafe { sys::mlx_array_mul_scalar_cpu(self.handle.0, s) };
        MxArray::from_handle(handle, "array_mul_scalar_cpu")
    }

    /// MLX `dequantize` (affine / mxfp* modes, not the K-quant modes) on the
    /// CPU device; the output dtype follows `scales`.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn dequantize_cpu(
        w: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<MxArray> {
        Self::dequantize_cpu_inner(w, scales, biases, group_size, bits, mode)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn dequantize_cpu(
        w: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<MxArray> {
        Self::dequantize_cpu_inner(w, scales, biases, group_size, bits, mode)
    }

    fn dequantize_cpu_inner(
        w: &MxArray,
        scales: &MxArray,
        biases: Option<&MxArray>,
        group_size: i32,
        bits: i32,
        mode: &str,
    ) -> Result<MxArray> {
        let mode = CString::new(mode)
            .map_err(|_| Error::from_reason("dequantize_cpu: mode contains a NUL byte"))?;
        let biases = biases.map_or(std::ptr::null_mut(), |b| b.handle.0);
        // SAFETY: every handle is a live array or null where allowed; `mode`
        // is NUL-terminated and outlives the call.
        let handle = unsafe {
            sys::mlx_dequantize_cpu(
                w.handle.0,
                scales.handle.0,
                biases,
                group_size,
                bits,
                mode.as_ptr(),
            )
        };
        MxArray::from_handle(handle, "dequantize_cpu")
    }
}
