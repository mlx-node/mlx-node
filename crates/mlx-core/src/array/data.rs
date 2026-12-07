use super::{DType, MxArray};
use mlx_sys as sys;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::ffi::CStr;

const MLX_EVAL_ERROR_CAPACITY: usize = 4096;

fn eval_native(handles: &mut [*mut sys::mlx_array]) -> std::result::Result<(), String> {
    let mut error = [0_u8; MLX_EVAL_ERROR_CAPACITY];
    let ok = unsafe {
        sys::mlx_eval_with_error(
            handles.as_mut_ptr(),
            handles.len(),
            error.as_mut_ptr().cast(),
            error.len(),
        )
    };
    if ok {
        return Ok(());
    }

    let detail = unsafe { CStr::from_ptr(error.as_ptr().cast()) }
        .to_string_lossy()
        .trim()
        .to_owned();
    if detail.is_empty() {
        Err("unknown native MLX exception".to_owned())
    } else {
        Err(detail)
    }
}

fn async_eval_native(handles: &mut [*mut sys::mlx_array]) -> std::result::Result<(), String> {
    let mut error = [0_u8; MLX_EVAL_ERROR_CAPACITY];
    let ok = unsafe {
        sys::mlx_async_eval_with_error(
            handles.as_mut_ptr(),
            handles.len(),
            error.as_mut_ptr().cast(),
            error.len(),
        )
    };
    if ok {
        return Ok(());
    }

    let detail = unsafe { CStr::from_ptr(error.as_ptr().cast()) }
        .to_string_lossy()
        .trim()
        .to_owned();
    if detail.is_empty() {
        Err("unknown native MLX exception".to_owned())
    } else {
        Err(detail)
    }
}

/// The native exception the last `mlx_array_item_at_*` or `mlx_synchronize`
/// on this thread caught, cleared on read (Splash
/// `NativeRuntime::executionFailed`).
pub(crate) fn take_native_error() -> Option<String> {
    let mut text = [0_u8; MLX_EVAL_ERROR_CAPACITY];
    let length = unsafe { sys::mlx_take_native_error(text.as_mut_ptr().cast(), text.len()) };
    if length == 0 {
        return None;
    }
    let detail = unsafe { CStr::from_ptr(text.as_ptr().cast()) }
        .to_string_lossy()
        .trim()
        .to_owned();
    Some(if detail.is_empty() {
        "unknown native MLX exception".to_owned()
    } else {
        detail
    })
}

/// A failed host read: the native exception it caught, else `fallback`.
fn read_error(context: &str, fallback: String) -> Error {
    match take_native_error() {
        Some(detail) => Error::from_reason(format!("MLX eval failed in {context}: {detail}")),
        None => Error::from_reason(fallback),
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static NATIVE_FAILURE_AT: std::cell::RefCell<Option<(String, String)>> =
        const { std::cell::RefCell::new(None) };
}

/// Test-only: the next checked eval, async_eval or synchronize named `context`
/// on this thread throws `text` natively. Disarmed when the guard drops.
#[cfg(any(test, feature = "test-hooks"))]
pub fn fail_native_call_at(context: &str, text: &str) -> NativeFailureGuard {
    NATIVE_FAILURE_AT.with(|slot| *slot.borrow_mut() = Some((context.to_owned(), text.to_owned())));
    NativeFailureGuard
}

/// Test-only: the next native eval, read or synchronize on this thread throws
/// `text`. Disarmed when the guard drops.
#[cfg(test)]
pub(crate) fn fail_next_native_call(text: &str) -> NativeFailureGuard {
    let text = std::ffi::CString::new(text).expect("failure text has no NUL");
    unsafe { sys::mlx_test_fail_next_native_call(text.as_ptr()) };
    NativeFailureGuard
}

#[cfg(any(test, feature = "test-hooks"))]
pub struct NativeFailureGuard;

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for NativeFailureGuard {
    fn drop(&mut self) {
        NATIVE_FAILURE_AT.with(|slot| slot.borrow_mut().take());
        unsafe { sys::mlx_test_fail_next_native_call(std::ptr::null()) };
    }
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(clippy::expect_used)]
pub(crate) fn arm_native_failure_at(context: &str) {
    let armed = NATIVE_FAILURE_AT.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.as_ref().is_some_and(|(at, _)| at == context) {
            slot.take().map(|(_, text)| text)
        } else {
            None
        }
    });
    if let Some(text) = armed {
        let text = std::ffi::CString::new(text).expect("failure text has no NUL");
        unsafe { sys::mlx_test_fail_next_native_call(text.as_ptr()) };
    }
}

/// Test-only log of the synchronous evals, host reads and synchronizes on
/// this thread that had to wait for an array not yet on the host (MLX
/// `array::is_available` false at the call), with the scope a graph build
/// marks around itself.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub mod host_waits {
    use std::cell::{Cell, RefCell};
    use std::panic::Location;

    use mlx_sys as sys;

    #[derive(Clone, Debug)]
    pub struct HostWait {
        /// The graph-build scope open at the call, `""` outside any.
        pub scope: &'static str,
        pub what: &'static str,
        pub at: &'static Location<'static>,
    }

    thread_local! {
        static LOG: RefCell<Option<Vec<HostWait>>> = const { RefCell::new(None) };
        static SCOPE: Cell<&'static str> = const { Cell::new("") };
    }

    /// Starts a fresh log on this thread.
    pub fn start() {
        LOG.with(|log| *log.borrow_mut() = Some(Vec::new()));
    }

    /// Ends the log and returns it.
    pub fn take() -> Vec<HostWait> {
        LOG.with(|log| log.borrow_mut().take()).unwrap_or_default()
    }

    pub struct Scope(&'static str);

    impl Drop for Scope {
        fn drop(&mut self) {
            SCOPE.with(|scope| scope.set(self.0));
        }
    }

    /// Marks the calls until the guard drops as part of the `name` build.
    pub fn scope(name: &'static str) -> Scope {
        Scope(SCOPE.with(|scope| scope.replace(name)))
    }

    pub(crate) struct Pending {
        what: &'static str,
        at: &'static Location<'static>,
    }

    /// `Some` when the log is on and one of `handles` is not on the host.
    #[track_caller]
    pub(crate) fn begin(what: &'static str, handles: &[*mut sys::mlx_array]) -> Option<Pending> {
        let at = Location::caller();
        let armed = LOG.with(|log| log.borrow().is_some());
        let pending = armed
            && handles
                .iter()
                .any(|&handle| !unsafe { sys::mlx_array_is_available(handle) });
        pending.then_some(Pending { what, at })
    }

    /// [`begin`] for a call that always waits for the GPU (a synchronize).
    #[track_caller]
    pub(crate) fn begin_always(what: &'static str) -> Option<Pending> {
        let at = Location::caller();
        LOG.with(|log| log.borrow().is_some())
            .then_some(Pending { what, at })
    }

    pub(crate) fn end(pending: Option<Pending>) {
        let Some(pending) = pending else {
            return;
        };
        let wait = HostWait {
            scope: SCOPE.with(Cell::get),
            what: pending.what,
            at: pending.at,
        };
        LOG.with(|log| {
            if let Some(log) = log.borrow_mut().as_mut() {
                log.push(wait);
            }
        });
    }
}

impl MxArray {
    /// Materialize an independent copy whose storage does not alias this
    /// array. Unlike [`MxArray::copy`], this is suitable for retaining a small
    /// slice without keeping the source allocation alive.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn deep_copy(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_deep_copy(self.handle.0) };
        MxArray::from_handle(handle, "array_deep_copy")
    }

    /// Materialize an independent copy whose storage does not alias this
    /// array. Unlike [`MxArray::copy`], this is suitable for retaining a small
    /// slice without keeping the source allocation alive.
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn deep_copy(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_deep_copy(self.handle.0) };
        MxArray::from_handle(handle, "array_deep_copy")
    }
}

#[napi]
impl MxArray {
    #[napi]
    pub fn astype(&self, dtype: DType) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_astype(self.handle.0, dtype.code()) };
        MxArray::from_handle(handle, "array_astype")
    }

    /// Zero-copy bitcast view into another dtype along the last dimension
    /// (e.g. `Uint8 [..., N] -> Uint32 [..., N/4]` for packed NVFP4/MXFP8 weights).
    pub fn view(&self, dtype: DType) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_view(self.handle.0, dtype.code()) };
        MxArray::from_handle(handle, "array_view")
    }

    /// Create a copy of this array with a new handle.
    /// This is useful for parameter loading to avoid handle aliasing issues.
    #[napi]
    pub fn copy(&self) -> Result<MxArray> {
        let handle = unsafe { sys::mlx_array_copy(self.handle.0) };
        MxArray::from_handle(handle, "array_copy")
    }

    #[napi]
    pub fn eval(&self) {
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("eval", &[self.handle.0]);
        unsafe { sys::mlx_array_eval(self.handle.0) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
    }

    /// Fire-and-forget overlap hint for pipelining next-step GPU work with CPU
    /// bookkeeping. Runs `mlx_async_eval` on Metal; no-op off Metal so CUDA
    /// never injects a blocking sync at overlap-only boundaries.
    pub(crate) fn schedule_overlap(arrays: &[&MxArray]) {
        if arrays.is_empty() || !crate::accelerator::supports_async_overlap() {
            return;
        }
        let mut handles: Vec<*mut sys::mlx_array> = arrays.iter().map(|arr| arr.handle.0).collect();
        unsafe {
            sys::mlx_async_eval(handles.as_mut_ptr(), handles.len());
        }
    }

    /// Materialization barrier to break lazy graph growth between chunks/steps.
    /// Uses non-blocking `mlx_async_eval` on Metal and synchronous `eval_native`
    /// off Metal (where cross-stream async eval segfaults in `cu::AtomicEvent::wait`).
    pub(crate) fn flush_graph_barrier(arrays: &[&MxArray]) {
        if arrays.is_empty() {
            return;
        }
        let mut handles: Vec<*mut sys::mlx_array> = arrays.iter().map(|arr| arr.handle.0).collect();
        if !crate::accelerator::supports_async_overlap() {
            if let Err(detail) = eval_native(&mut handles) {
                tracing::error!(
                    target: "mlx_core::inference",
                    event = "mlx_eval_failed",
                    context = "flush_graph_barrier_sync_fallback",
                    array_count = handles.len(),
                    error = %detail,
                    "MLX array materialization failed"
                );
            }
            return;
        }
        unsafe {
            sys::mlx_async_eval(handles.as_mut_ptr(), handles.len());
        }
    }

    /// Asynchronously evaluate multiple arrays in parallel (non-blocking on
    /// Metal, synchronous barrier off Metal). Prefer [`Self::schedule_overlap`]
    /// or [`Self::flush_graph_barrier`] at new call sites to make intent explicit.
    pub fn async_eval_arrays(arrays: &[&MxArray]) {
        Self::flush_graph_barrier(arrays);
    }

    /// Asynchronously submit unevaluated arrays onto the active stream,
    /// propagating any native C++ exception with `context` attached to both the
    /// structured trace event and the returned [`Error`].
    ///
    /// Already-available arrays (`is_available() == true`) are skipped so
    /// callers do not pay FFI overhead or invoke `async_eval` when nothing is
    /// pending.
    pub(crate) fn async_eval_arrays_with_context(arrays: &[&MxArray], context: &str) -> Result<()> {
        if arrays.is_empty() {
            return Ok(());
        }
        let mut handles: Vec<*mut sys::mlx_array> = arrays
            .iter()
            .map(|arr| arr.handle.0)
            .filter(|&ptr| !ptr.is_null() && !unsafe { sys::mlx_array_is_available(ptr) })
            .collect();
        if handles.is_empty() {
            return Ok(());
        }
        #[cfg(any(test, feature = "test-hooks"))]
        arm_native_failure_at(context);
        match async_eval_native(&mut handles) {
            Ok(()) => Ok(()),
            Err(detail) => {
                tracing::error!(
                    target: "mlx_core::inference",
                    event = "mlx_async_eval_failed",
                    context,
                    array_count = handles.len(),
                    error = %detail,
                    "MLX async array submission failed"
                );
                Err(Error::from_reason(format!(
                    "MLX async_eval failed in {context} while submitting {} arrays: {detail}",
                    handles.len()
                )))
            }
        }
    }

    /// Materialization barrier to break lazy graph growth between chunks/steps
    /// while propagating any native C++ exception with `context` attached.
    /// Uses non-blocking [`Self::async_eval_arrays_with_context`] on Metal and
    /// synchronous [`Self::eval_arrays_with_context`] off Metal (where
    /// cross-stream async eval segfaults in `cu::AtomicEvent::wait`).
    pub(crate) fn flush_graph_barrier_with_context(
        arrays: &[&MxArray],
        context: &str,
    ) -> Result<()> {
        if arrays.is_empty() {
            return Ok(());
        }
        if crate::accelerator::supports_async_overlap() {
            Self::async_eval_arrays_with_context(arrays, context)
        } else {
            Self::eval_arrays_with_context(arrays, context)
        }
    }

    /// Synchronously evaluate multiple arrays (blocking).
    /// Used between prefill chunks to materialize KV caches and break lazy dependency chains.
    #[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
    pub fn eval_arrays(arrays: &[&MxArray]) -> Result<()> {
        Self::eval_arrays_with_context(arrays, "eval_arrays")
    }

    /// Synchronously evaluate multiple arrays and attach an operation name to
    /// both the structured trace event and any caller-visible error.
    #[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
    pub fn eval_arrays_with_context(arrays: &[&MxArray], context: &str) -> Result<()> {
        if arrays.is_empty() {
            return Ok(());
        }
        let mut handles: Vec<*mut sys::mlx_array> = arrays.iter().map(|arr| arr.handle.0).collect();
        #[cfg(any(test, feature = "test-hooks"))]
        arm_native_failure_at(context);
        #[cfg(any(test, feature = "test-hooks"))]
        if arrays.iter().any(|arr| !arr.is_available()) {
            WAITED_EVALS.with(|log| {
                if let Some(log) = log.borrow_mut().as_mut() {
                    log.push(context.to_owned());
                }
            });
        }
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("eval_arrays", &handles);
        let evaluated = eval_native(&mut handles);
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        match evaluated {
            Ok(()) => Ok(()),
            Err(detail) => {
                tracing::error!(
                    target: "mlx_core::inference",
                    event = "mlx_eval_failed",
                    context,
                    array_count = handles.len(),
                    error = %detail,
                    "MLX array materialization failed"
                );
                Err(Error::from_reason(format!(
                    "MLX eval failed in {context} while materializing {} arrays: {detail}",
                    handles.len()
                )))
            }
        }
    }

    #[napi]
    pub fn size(&self) -> Result<u64> {
        Ok(unsafe { sys::mlx_array_size(self.handle.0) as u64 })
    }

    /// Get the number of bytes in the array (size * dtype_size)
    /// This is fast and does NOT trigger evaluation of lazy arrays
    pub fn nbytes(&self) -> usize {
        unsafe { sys::mlx_array_nbytes(self.handle.0) }
    }

    /// Get the backing allocator buffer size in bytes for an already-available
    /// array, or `0` when the array is not yet available or holds no backing
    /// allocation. Never triggers evaluation.
    pub(crate) fn backing_buffer_bytes(&self) -> usize {
        // SAFETY: `self.handle.0` is a live `mlx_array` handle.
        unsafe { sys::mlx_array_get_buffer_size(self.handle.0) }
    }

    /// Returns `true` when an already-available array is a view that may pin a
    /// larger or non-owning backing allocation:
    /// - nonzero byte offset into a shared buffer (e.g. tail split/slice),
    /// - non-contiguous / strided / broadcast view (`data_size != size`), or
    /// - backing buffer materially larger than `nbytes()` (e.g. zero-offset
    ///   prefix slice `big.slice_axis(1, 0, 3)`), allowing margin for Metal/CUDA
    ///   allocator bucket rounding and `BufferCache` reuse slack.
    ///
    /// Returns `false` for unavailable (lazy) arrays without triggering eval.
    pub(crate) fn is_oversized_view(&self) -> bool {
        if !self.is_available() {
            return false;
        }
        // SAFETY: `self.handle.0` is a live, already-available `mlx_array` handle.
        let offset = unsafe { sys::mlx_array_get_buffer_offset(self.handle.0) };
        if offset > 0 {
            return true;
        }
        let size = unsafe { sys::mlx_array_size(self.handle.0) };
        let data_size = unsafe { sys::mlx_array_get_data_size(self.handle.0) };
        if data_size != size {
            return true;
        }
        let nbytes = self.nbytes();
        let buffer_size = self.backing_buffer_bytes();
        let allowed = nbytes
            .saturating_mul(2)
            .saturating_add(32_768)
            .max(nbytes.saturating_add(65_536));
        buffer_size > allowed
    }

    #[napi]
    pub fn ndim(&self) -> Result<u32> {
        Ok(unsafe { sys::mlx_array_ndim(self.handle.0) as u32 })
    }

    #[napi]
    pub fn shape(&self) -> Result<BigInt64Array> {
        let ndim = unsafe { sys::mlx_array_ndim(self.handle.0) };
        let mut shape = vec![0i64; ndim];
        unsafe { sys::mlx_array_shape(self.handle.0, shape.as_mut_ptr()) };
        Ok(shape.into())
    }

    /// Get a single dimension from the array shape without copying the entire shape
    /// This is more efficient when you only need one dimension
    ///
    /// Note: axis is u32 because NAPI doesn't support usize, but internally converted to usize
    #[napi]
    pub fn shape_at(&self, axis: u32) -> Result<i64> {
        let dim = unsafe { sys::mlx_array_shape_at(self.handle.0, axis as usize) };
        if dim < 0 {
            return Err(Error::from_reason(format!(
                "Invalid axis {} for array",
                axis
            )));
        }
        Ok(dim)
    }

    /// Extract scalar int32 value without allocating a Vec
    #[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
    pub fn item_at_int32(&self, index: usize) -> Result<i32> {
        let mut value: i32 = 0;
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("item_at_int32", &[self.handle.0]);
        let ok = unsafe { sys::mlx_array_item_at_int32(self.handle.0, index, &mut value) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        if ok {
            Ok(value)
        } else {
            Err(read_error(
                "array_item_at_int32",
                "Failed to extract int32 scalar (array must have size=1)".to_owned(),
            ))
        }
    }

    /// Extract scalar uint32 value without allocating a Vec
    #[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
    pub fn item_at_uint32(&self, index: usize) -> Result<u32> {
        let mut value: u32 = 0;
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("item_at_uint32", &[self.handle.0]);
        let ok = unsafe { sys::mlx_array_item_at_uint32(self.handle.0, index, &mut value) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        if ok {
            Ok(value)
        } else {
            Err(read_error(
                "array_item_at_uint32",
                "Failed to extract uint32 scalar (array must have size=1)".to_owned(),
            ))
        }
    }

    /// Extract float32 value at specific index without copying entire array
    /// More efficient than to_float32_noeval()[index] for large arrays
    #[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
    pub fn item_at_float32(&self, index: usize) -> Result<f32> {
        let mut value: f32 = 0.0;
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("item_at_float32", &[self.handle.0]);
        let ok = unsafe { sys::mlx_array_item_at_float32(self.handle.0, index, &mut value) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        if ok {
            Ok(value)
        } else {
            Err(read_error(
                "array_item_at_float32",
                format!(
                    "Failed to extract float32 at index {index} (check bounds and eval status)"
                ),
            ))
        }
    }

    #[napi]
    pub fn dtype(&self) -> Result<DType> {
        let code = unsafe { sys::mlx_array_dtype(self.handle.0) };
        DType::try_from(code)
    }

    /// Copy entire array from GPU to CPU as Float32Array
    ///
    /// **PERFORMANCE WARNING**: This triggers a FULL GPU->CPU memory transfer!
    ///
    /// **Performance impact**:
    /// - Forces evaluation of lazy operations
    /// - Copies entire array from GPU to CPU memory
    /// - Can be extremely slow for large arrays
    ///
    /// **Use sparingly**:
    /// - Prefer `item_float32()` for scalars
    /// - Prefer `item_at_float32(index)` for single elements
    /// - Only use when you truly need all array data on CPU
    ///
    /// **Acceptable use cases**:
    /// - Test validation and assertions
    /// - CPU-only operations (e.g., sorting for quantiles)
    /// - Final output extraction
    #[napi]
    pub fn to_float32(&self) -> Result<Float32Array> {
        Ok(self.to_float32_vec()?.into())
    }

    /// Copy entire array from GPU to CPU directly into a `Vec<f32>` in one copy
    /// (avoiding the extra `Float32Array::to_vec()` copy when NAPI is not needed).
    #[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
    pub fn to_float32_vec(&self) -> Result<Vec<f32>> {
        let len = unsafe { sys::mlx_array_size(self.handle.0) };
        let mut buffer = vec![0f32; len];
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("to_float32", &[self.handle.0]);
        let ok = unsafe { sys::mlx_array_to_float32(self.handle.0, buffer.as_mut_ptr(), len) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        if ok {
            Ok(buffer)
        } else {
            Err(Error::from_reason("Failed to copy array to float32 buffer"))
        }
    }

    /// Copy entire array from GPU to CPU as Int32Array
    ///
    /// **PERFORMANCE WARNING**: This triggers a FULL GPU->CPU memory transfer!
    ///
    /// See `to_float32()` documentation for performance implications and alternatives.
    /// Prefer `item_int32()` for scalars.
    #[napi]
    pub fn to_int32(&self) -> Result<Int32Array> {
        let len = unsafe { sys::mlx_array_size(self.handle.0) };
        let mut buffer = vec![0i32; len];
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("to_int32", &[self.handle.0]);
        let ok = unsafe { sys::mlx_array_to_int32(self.handle.0, buffer.as_mut_ptr(), len) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        if ok {
            Ok(buffer.into())
        } else {
            Err(Error::from_reason("Failed to copy array to int32 buffer"))
        }
    }

    /// Copy entire array from GPU to CPU as Uint32Array
    ///
    /// **PERFORMANCE WARNING**: This triggers a FULL GPU->CPU memory transfer!
    ///
    /// See `to_float32()` documentation for performance implications and alternatives.
    #[napi]
    pub fn to_uint32(&self) -> Result<Uint32Array> {
        let len = unsafe { sys::mlx_array_size(self.handle.0) };
        let mut buffer = vec![0u32; len];
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("to_uint32", &[self.handle.0]);
        let ok = unsafe { sys::mlx_array_to_uint32(self.handle.0, buffer.as_mut_ptr(), len) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        if ok {
            Ok(buffer.into())
        } else {
            Err(Error::from_reason("Failed to copy array to uint32 buffer"))
        }
    }
    /// Extract raw uint8 values from uint8 arrays.
    /// Used by SafeTensors writer for MXFP8 scales (E8M0 format).
    #[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
    pub fn to_uint8(&self) -> Result<Vec<u8>> {
        let len = unsafe { sys::mlx_array_size(self.handle.0) };
        let mut buffer = vec![0u8; len];
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("to_uint8", &[self.handle.0]);
        let ok = unsafe { sys::mlx_array_to_uint8(self.handle.0, buffer.as_mut_ptr(), len) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        if ok {
            Ok(buffer)
        } else {
            Err(Error::from_reason(
                "Failed to extract uint8 from array (must be uint8 dtype)",
            ))
        }
    }

    /// Extract raw int8 values from int8 arrays.
    /// Used by SafeTensors writer for sym8 per-channel symmetric weights.
    #[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
    pub fn to_int8(&self) -> Result<Vec<i8>> {
        let len = unsafe { sys::mlx_array_size(self.handle.0) };
        let mut buffer = vec![0i8; len];
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("to_int8", &[self.handle.0]);
        let ok = unsafe { sys::mlx_array_to_int8(self.handle.0, buffer.as_mut_ptr(), len) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        if ok {
            Ok(buffer)
        } else {
            Err(Error::from_reason(
                "Failed to extract int8 from array (must be int8 dtype)",
            ))
        }
    }

    /// Extract raw uint16 values from bf16/f16 arrays without f32 round-trip.
    /// Used by SafeTensors writer to avoid tripling memory for 16-bit tensors.
    #[cfg_attr(any(test, feature = "test-hooks"), track_caller)]
    pub fn to_uint16_native(&self) -> Result<Vec<u16>> {
        let len = unsafe { sys::mlx_array_size(self.handle.0) };
        let mut buffer = vec![0u16; len];
        #[cfg(any(test, feature = "test-hooks"))]
        let watch = host_waits::begin("to_uint16", &[self.handle.0]);
        let ok = unsafe { sys::mlx_array_to_uint16(self.handle.0, buffer.as_mut_ptr(), len) };
        #[cfg(any(test, feature = "test-hooks"))]
        host_waits::end(watch);
        if ok {
            Ok(buffer)
        } else {
            Err(Error::from_reason(
                "Failed to extract uint16 from array (must be bf16 or f16 dtype)",
            ))
        }
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static UNREADY_ID_READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Test-only: the `ready_ids` reads on this thread of an array whose
/// evaluation had not finished.
#[cfg(any(test, feature = "test-hooks"))]
pub fn unready_id_reads() -> u64 {
    UNREADY_ID_READS.with(std::cell::Cell::get)
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static WAITED_EVALS: std::cell::RefCell<Option<Vec<String>>> =
        const { std::cell::RefCell::new(None) };
}

/// Test-only: the contexts of the checked evals on this thread that found
/// an array not yet finished (so they waited), in order, since the last
/// call; the first call starts the log.
#[cfg(any(test, feature = "test-hooks"))]
pub fn take_waited_evals() -> Vec<String> {
    WAITED_EVALS.with(|log| log.borrow_mut().replace(Vec::new()).unwrap_or_default())
}

impl MxArray {
    /// Whether the array's evaluation has finished; never waits.
    pub fn is_available(&self) -> bool {
        unsafe { sys::mlx_array_is_available(self.handle.0) }
    }

    /// The values of a 1-D u32 array whose evaluation has finished, read
    /// without waiting; `None` while it is unscheduled or in flight, and for
    /// any other shape or type: reading those builds a reshape or a cast and
    /// waits for the whole GPU queue.
    pub fn ready_ids(&self) -> Result<Option<Vec<u32>>> {
        if !self.is_available() || self.ndim()? != 1 || self.dtype()? != DType::Uint32 {
            return Ok(None);
        }
        self.read_ids().map(Some)
    }

    fn read_ids(&self) -> Result<Vec<u32>> {
        #[cfg(any(test, feature = "test-hooks"))]
        if !self.is_available() {
            UNREADY_ID_READS.with(|reads| reads.set(reads.get() + 1));
        }
        Ok(self.to_uint32()?.to_vec())
    }
}

#[cfg(test)]
mod native_error_tests {
    use super::*;
    use crate::engine::governor::is_gpu_out_of_memory;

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
            crate::array::synchronize();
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
        let _armed = crate::array::fail_native_call_at("probe_sync", OOM);
        let error = crate::array::memory::synchronize_and_clear_cache_checked("probe_sync")
            .expect_err("the synchronize fails");
        assert_eq!(
            error.reason,
            format!("MLX synchronize failed in probe_sync: {OOM}")
        );
        assert!(is_gpu_out_of_memory(&error.reason), "{}", error.reason);
        assert!(crate::array::memory::synchronize_and_clear_cache_checked("probe_sync").is_ok());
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
                format!(
                    "MLX async_eval failed in probe_async_eval while submitting 1 arrays: {OOM}"
                )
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
        let sync_before = crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
        let clear_before = crate::array::memory::TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
        {
            let _armed = crate::array::fail_native_call_at("probe_sync_only", OOM);
            let error = crate::array::memory::synchronize_checked("probe_sync_only")
                .expect_err("synchronize_checked fails");
            assert_eq!(
                error.reason,
                format!("MLX synchronize failed in probe_sync_only: {OOM}")
            );
            assert!(is_gpu_out_of_memory(&error.reason), "{}", error.reason);
        }
        assert!(crate::array::memory::synchronize_checked("probe_sync_only").is_ok());
        let sync_after = crate::array::memory::TEST_SYNCHRONIZE_CALLS.with(std::cell::Cell::get);
        let clear_after = crate::array::memory::TEST_CLEAR_CACHE_CALLS.with(std::cell::Cell::get);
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
}
