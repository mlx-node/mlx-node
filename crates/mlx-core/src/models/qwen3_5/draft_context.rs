//! The DFlash2 draft context window (Splash `DFlashContextWindow`): the
//! draft's fused context rows of the newest `slots` positions in 4-bit
//! codes, from which a restore projects the draft K/V again.

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

/// Values per quantization group (Splash `SPLASH_DRAFT_CONTEXT_GROUP`).
pub const DRAFT_CONTEXT_GROUP: u32 = 64;

/// Whether the GPU draft-context kernels (Metal or CUDA) are ready on the
/// active default device.
#[inline]
pub fn draft_context_gpu_supported() -> bool {
    // SAFETY: `mlx_draft_context_supported` catches all C++ exceptions.
    unsafe { sys::mlx_draft_context_supported() }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Context windows allocated on this thread.
    #[doc(hidden)]
    pub static WINDOW_ALLOCATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Rows `[begin, end)` of `width` values in a ring of `slots` slots, row p
/// at slot p % slots: all slots' codes (`width / 2` bytes each, low nibble
/// first), then each slot's per-group fp16 `(scale, minimum)` (Splash
/// `draft_context_window_bytes`).
pub struct DraftContextWindow {
    #[cfg(not(feature = "test-hooks"))]
    buffer: MxArray,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub buffer: MxArray,
    #[cfg(not(feature = "test-hooks"))]
    width: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub width: u32,
    #[cfg(not(feature = "test-hooks"))]
    slots: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub slots: u32,
    #[cfg(not(feature = "test-hooks"))]
    begin: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub begin: u32,
    #[cfg(not(feature = "test-hooks"))]
    end: u32,
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub end: u32,
}

impl DraftContextWindow {
    /// Bytes of a window (Splash `DraftAttention::contextWindowBytes`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn bytes(width: u32, slots: u32) -> u64 {
        Self::bytes_inner(width, slots)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn bytes(width: u32, slots: u32) -> u64 {
        Self::bytes_inner(width, slots)
    }

    fn bytes_inner(width: u32, slots: u32) -> u64 {
        let groups = (width / DRAFT_CONTEXT_GROUP) as u64;
        slots as u64 * (width as u64 / 2) + slots as u64 * groups * 4
    }

    /// An empty window at row 0.
    pub fn new(width: u32, slots: u32) -> Result<Self> {
        if width == 0 || !width.is_multiple_of(DRAFT_CONTEXT_GROUP) || slots == 0 {
            return Err(Error::from_reason(format!(
                "a draft context window holds whole {DRAFT_CONTEXT_GROUP}-value groups in at least one slot (width {width}, slots {slots})"
            )));
        }
        let bytes = i64::try_from(Self::bytes(width, slots))
            .map_err(|_| Error::from_reason("draft context window size overflow"))?;
        #[cfg(any(test, feature = "test-hooks"))]
        WINDOW_ALLOCATIONS.with(|count| count.set(count.get() + 1));
        Ok(Self {
            buffer: MxArray::zeros(&[bytes], Some(DType::Uint8))?,
            width,
            slots,
            begin: 0,
            end: 0,
        })
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn begin(&self) -> u32 {
        self.begin
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn begin(&self) -> u32 {
        self.begin
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn end(&self) -> u32 {
        self.end
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn end(&self) -> u32 {
        self.end
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn width(&self) -> u32 {
        self.width
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The rows the window holds at most.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn slots(&self) -> u32 {
        self.slots
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn slots(&self) -> u32 {
        self.slots
    }

    /// Empties the window at `row` (a capture span with `reset`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn restart(&mut self, row: u32) {
        self.begin = row;
        self.end = row;
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn restart(&mut self, row: u32) {
        self.begin = row;
        self.end = row;
    }

    /// Stores bf16 `rows` (`[n, width]`, or `[1, n, width]`) as rows
    /// `first_row..`, which must continue the window. Only the newest
    /// `slots` rows stay.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn store_rows(&mut self, rows: &MxArray, first_row: u32) -> Result<()> {
        self.store_rows_inner(rows, first_row)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn store_rows(&mut self, rows: &MxArray, first_row: u32) -> Result<()> {
        self.store_rows_inner(rows, first_row)
    }

    fn store_rows_inner(&mut self, rows: &MxArray, first_row: u32) -> Result<()> {
        if first_row != self.end {
            return Err(Error::from_reason(format!(
                "draft context rows at {first_row} do not continue the window ending at {}",
                self.end
            )));
        }
        let ndim = rows.ndim()?;
        if ndim < 2 {
            return Err(Error::from_reason("draft context rows are [n, width]"));
        }
        let n = rows.shape_at(ndim - 2)?;
        let width = rows.shape_at(ndim - 1)?;
        if width != i64::from(self.width) || n <= 0 {
            return Err(Error::from_reason(format!(
                "draft context rows are [{n}, {width}], the window is {} wide",
                self.width
            )));
        }
        let mut rows = rows.reshape(&[n, width])?;
        let mut at = first_row;
        let n = u32::try_from(n).map_err(|_| Error::from_reason("draft context row overflow"))?;
        if n > self.slots {
            rows = rows.slice_axis(0, i64::from(n - self.slots), i64::from(n))?;
            at += n - self.slots;
        }
        if draft_context_gpu_supported() {
            // The kernel reads bf16 rows; an f16 or f32 draft's are cast.
            if rows.dtype()? != DType::BFloat16 {
                rows = rows.astype(DType::BFloat16)?;
            }
            let mut out = std::ptr::null_mut();
            // SAFETY: both handles are live for the call; `out` receives an
            // owned handle aliasing the window's buffer, or stays null.
            let ok = unsafe {
                sys::mlx_draft_context_store(
                    self.buffer.as_raw_ptr(),
                    rows.as_raw_ptr(),
                    at,
                    self.width,
                    self.slots,
                    &mut out,
                )
            };
            if !ok {
                return Err(Error::from_reason("draft context store contract failed"));
            }
            self.buffer = MxArray::from_handle(out, "draft_context_store")?;
        } else {
            let mut window = self.buffer.to_uint8()?;
            let values = rows.astype(DType::BFloat16)?.to_uint16_native()?;
            store_rows_host(&mut window, &values, self.width, at, self.slots);
            self.buffer = MxArray::from_uint8(&window, &[window.len() as i64])?;
        }
        self.end = first_row + n;
        self.begin = self.begin.max(self.end - self.end.min(self.slots));
        Ok(())
    }

    /// Rows `[first_row, first_row + n)` as bf16 `[n, width]`, dequantized
    /// (Splash `prefill_draft_context_load`).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn load_rows(&self, first_row: u32, n: u32) -> Result<MxArray> {
        self.load_rows_inner(first_row, n)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn load_rows(&self, first_row: u32, n: u32) -> Result<MxArray> {
        self.load_rows_inner(first_row, n)
    }

    fn load_rows_inner(&self, first_row: u32, n: u32) -> Result<MxArray> {
        if n == 0 || first_row < self.begin || first_row + n > self.end {
            return Err(Error::from_reason(format!(
                "draft context rows [{first_row}, {}) are not in the window [{}, {})",
                first_row + n,
                self.begin,
                self.end
            )));
        }
        if draft_context_gpu_supported() {
            let mut out = std::ptr::null_mut();
            // SAFETY: the window handle is live for the call; `out`
            // receives an owned handle or stays null.
            let ok = unsafe {
                sys::mlx_draft_context_load(
                    self.buffer.as_raw_ptr(),
                    first_row,
                    n,
                    self.width,
                    self.slots,
                    &mut out,
                )
            };
            if !ok {
                return Err(Error::from_reason("draft context load contract failed"));
            }
            return MxArray::from_handle(out, "draft_context_load");
        }
        let window = self.buffer.to_uint8()?;
        let values = load_rows_host(&window, self.width, first_row, n, self.slots);
        MxArray::from_bfloat16(&values, &[i64::from(n), i64::from(self.width)])
    }

    /// An evaluated copy: later stores to either never reach the other. A
    /// failed copy is an error, never a state (Splash
    /// `NativeRuntime::executionFailed` publishes nothing).
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn snapshot(&self) -> Result<Self> {
        self.snapshot_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn snapshot(&self) -> Result<Self> {
        self.snapshot_inner()
    }

    fn snapshot_inner(&self) -> Result<Self> {
        let buffer = self.buffer.deep_copy()?;
        MxArray::eval_arrays_with_context(&[&buffer], "draft_context_snapshot")?;
        Ok(Self {
            buffer,
            width: self.width,
            slots: self.slots,
            begin: self.begin,
            end: self.end,
        })
    }

    /// Detaches an immutable device-side snapshot of the current window without
    /// waiting on the GPU or copying bytes to host memory.
    ///
    /// Replaces `self.buffer` with a lazy [`MxArray::deep_copy`] reading from
    /// the frozen buffer, so subsequent in-place `store_rows` writes target the
    /// fresh buffer and MLX's DAG orders the copy after prior stores and before
    /// later stores (even across streams) with zero host synchronization stalls.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn detach_snapshot(&mut self) -> Result<Self> {
        self.detach_snapshot_inner()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn detach_snapshot(&mut self) -> Result<Self> {
        self.detach_snapshot_inner()
    }

    fn detach_snapshot_inner(&mut self) -> Result<Self> {
        let next = self.buffer.deep_copy()?;
        let frozen = std::mem::replace(&mut self.buffer, next);
        Ok(Self {
            buffer: frozen,
            width: self.width,
            slots: self.slots,
            begin: self.begin,
            end: self.end,
        })
    }

    /// Takes `other`'s rows by an in-place copy into this window's buffer
    /// (Splash's restore writes into the lane's window). The bounds move
    /// only after the copy ran.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn copy_from(&mut self, other: &Self) -> Result<()> {
        self.copy_from_inner(other)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn copy_from(&mut self, other: &Self) -> Result<()> {
        self.copy_from_inner(other)
    }

    fn copy_from_inner(&mut self, other: &Self) -> Result<()> {
        if other.width != self.width || other.slots != self.slots {
            return Err(Error::from_reason(
                "draft context windows of different geometry",
            ));
        }
        let copied = if draft_context_gpu_supported() {
            let mut out = std::ptr::null_mut();
            // SAFETY: both handles are live for the call; `out` receives an
            // owned handle aliasing this window's buffer, or stays null.
            let ok = unsafe {
                sys::mlx_draft_context_copy(
                    self.buffer.as_raw_ptr(),
                    other.buffer.as_raw_ptr(),
                    &mut out,
                )
            };
            if !ok {
                return Err(Error::from_reason("draft context copy contract failed"));
            }
            MxArray::from_handle(out, "draft_context_copy")?
        } else {
            other.buffer.deep_copy()?
        };
        MxArray::eval_arrays_with_context(&[&copied], "draft_context_copy")?;
        self.buffer = copied;
        self.begin = other.begin;
        self.end = other.end;
        Ok(())
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn nbytes(&self) -> u64 {
        Self::bytes(self.width, self.slots)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn nbytes(&self) -> u64 {
        Self::bytes(self.width, self.slots)
    }

    /// Materializes the buffer, so its bytes are real storage.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn eval(&self) -> Result<()> {
        MxArray::eval_arrays_with_context(&[&self.buffer], "draft_context_window")
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn eval(&self) -> Result<()> {
        MxArray::eval_arrays_with_context(&[&self.buffer], "draft_context_window")
    }

    /// Copies the window's bytes into `out`; false unless `out` is exactly
    /// [`Self::nbytes`] long.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn write_bytes(&self, out: &mut [u8]) -> Result<bool> {
        self.write_bytes_inner(out)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn write_bytes(&self, out: &mut [u8]) -> Result<bool> {
        self.write_bytes_inner(out)
    }

    fn write_bytes_inner(&self, out: &mut [u8]) -> Result<bool> {
        if out.len() as u64 != self.nbytes() {
            return Ok(false);
        }
        let bytes = self.buffer.to_uint8()?;
        if bytes.len() != out.len() {
            return Ok(false);
        }
        out.copy_from_slice(&bytes);
        Ok(true)
    }

    /// Takes the rows `[begin, end)` [`Self::write_bytes`] wrote into `bytes`
    /// (Splash `beginRestore` reads a disk state's window into the lane's);
    /// false unless `bytes` is exactly [`Self::nbytes`] long and the rows
    /// fit the slots.
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn read_bytes(&mut self, bytes: &[u8], begin: u32, end: u32) -> Result<bool> {
        self.read_bytes_inner(bytes, begin, end)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn read_bytes(&mut self, bytes: &[u8], begin: u32, end: u32) -> Result<bool> {
        self.read_bytes_inner(bytes, begin, end)
    }

    fn read_bytes_inner(&mut self, bytes: &[u8], begin: u32, end: u32) -> Result<bool> {
        if bytes.len() as u64 != self.nbytes() || begin > end || end - begin > self.slots {
            return Ok(false);
        }
        if crate::accelerator::host_has_metal() {
            self.eval()?;
            let ptr = self.buffer.storage_ptr() as *mut u8;
            if !ptr.is_null() && self.buffer.nbytes() == bytes.len() {
                // SAFETY: Splash `stateSpans` reads into the lane's own window:
                // the settled buffer holds exactly `nbytes` Metal unified-memory
                // bytes and no GPU work is in flight on it after the eval.
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
                self.begin = begin;
                self.end = end;
                return Ok(true);
            }
        }
        // Non-Metal (CUDA / CPU) or unavailable Metal backing storage: never
        // dereference `storage_ptr()` (on CUDA it can be a device pointer).
        // Release the prior buffer first to bound peak memory, then upload
        // through MLX's host copy path.
        self.buffer = MxArray::zeros(&[0], Some(DType::Uint8))?;
        let mut buffer = MxArray::from_uint8(bytes, &[bytes.len() as i64])?;
        if crate::accelerator::cuda_ops_available() {
            // Stage into device memory once on restore so subsequent GPU
            // `store_rows` / `load_rows` kernels never traverse host-pinned
            // memory over PCIe (e.g. Windows WDDM).
            buffer = buffer.deep_copy()?;
        }
        MxArray::eval_arrays_with_context(&[&buffer], "draft_context_read")?;
        self.buffer = buffer;
        self.begin = begin;
        self.end = end;
        Ok(true)
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.buffer);
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.buffer);
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn host_bytes(&self) -> Result<Vec<u8>> {
        self.buffer.to_uint8()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn host_bytes(&self) -> Result<Vec<u8>> {
        self.buffer.to_uint8()
    }
}

fn codes_bytes(width: u32, slots: u32) -> usize {
    slots as usize * (width as usize / 2)
}

/// Splash `prefill_draft_context_store` on host data: bf16 `values`
/// (`[n, width]` bits) as rows `first_row..`.
pub fn store_rows_host(window: &mut [u8], values: &[u16], width: u32, first_row: u32, slots: u32) {
    let width = width as usize;
    let group = DRAFT_CONTEXT_GROUP as usize;
    let groups = width / group;
    let scales_at = codes_bytes(width as u32, slots);
    for (row, row_values) in values.chunks_exact(width).enumerate() {
        let slot = (first_row as usize + row) % slots as usize;
        for g in 0..groups {
            let x: Vec<f32> = row_values[g * group..(g + 1) * group]
                .iter()
                .map(|&bits| half::bf16::from_bits(bits).to_f32())
                .collect();
            let low = x.iter().copied().fold(f32::INFINITY, f32::min);
            let high = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let scale = half::f16::from_f32((high - low) / 15.0);
            let minimum = half::f16::from_f32(low);
            let code = |value: f32| -> u8 {
                if scale > half::f16::ZERO {
                    ((value - minimum.to_f32()) / scale.to_f32())
                        .round_ties_even()
                        .clamp(0.0, 15.0) as u8
                } else {
                    0
                }
            };
            for lane in 0..group / 2 {
                window[slot * (width / 2) + g * (group / 2) + lane] =
                    code(x[2 * lane]) | (code(x[2 * lane + 1]) << 4);
            }
            let at = scales_at + (slot * groups + g) * 4;
            window[at..at + 2].copy_from_slice(&scale.to_bits().to_le_bytes());
            window[at + 2..at + 4].copy_from_slice(&minimum.to_bits().to_le_bytes());
        }
    }
}

/// Splash `prefill_draft_context_load` on host data: rows `first_row..` as
/// bf16 `[n, width]` bits.
pub fn load_rows_host(window: &[u8], width: u32, first_row: u32, n: u32, slots: u32) -> Vec<u16> {
    let width = width as usize;
    let group = DRAFT_CONTEXT_GROUP as usize;
    let groups = width / group;
    let scales_at = codes_bytes(width as u32, slots);
    let mut out = Vec::with_capacity(n as usize * width);
    for row in 0..n as usize {
        let slot = (first_row as usize + row) % slots as usize;
        for g in 0..groups {
            let at = scales_at + (slot * groups + g) * 4;
            let scale = half::f16::from_bits(u16::from_le_bytes([window[at], window[at + 1]]));
            let minimum =
                half::f16::from_bits(u16::from_le_bytes([window[at + 2], window[at + 3]]));
            for lane in 0..group / 2 {
                let byte = window[slot * (width / 2) + g * (group / 2) + lane];
                for code in [byte & 15, byte >> 4] {
                    let value = f32::from(code).mul_add(scale.to_f32(), minimum.to_f32());
                    out.push(half::bf16::from_f32(value).to_bits());
                }
            }
        }
    }
    out
}
