//! Metal `StorageModeShared` GPU plane backing for SSD-tiered 4-token KV blocks.
//!
//! Each transformer layer owns five `StorageModeShared` Metal buffers sized for
//! `hot_slots` 4-token KV slots and `num_idx_pages` 8-row BF16 index pages:
//!
//! - `key`:      `[hot_slots, 2, 4, 256]` Int8  (`hot_slots * 2,048` bytes)
//! - `value`:    `[hot_slots, 2, 4, 256]` Int8  (`hot_slots * 2,048` bytes)
//! - `k_scales`: `[hot_slots, 2, 4]`      F32   (`hot_slots * 32` bytes)
//! - `v_scales`: `[hot_slots, 2, 4]`      F32   (`hot_slots * 32` bytes)
//! - `index`:    `[num_idx_pages, 8, 128]` BF16 (`num_idx_pages * 2,048` bytes)
//!
//! Packed 4,160-byte host/SSD record layout (matching
//! `LayerKVPool::read_page_layer_split_4tok`):
//!
//! - `[0..2048)`:    K Int8 `[2, 4, 256]` (head 0 tokens `0..4`, then head 1 tokens `0..4`)
//! - `[2048..4096)`: V Int8 `[2, 4, 256]` (head 0 tokens `0..4`, then head 1 tokens `0..4`)
//! - `[4096..4128)`: K scales F32 `[2, 4]` (head 0 tokens `0..4` = 16 B, head 1 = 16 B)
//! - `[4128..4160)`: V scales F32 `[2, 4]` (head 0 tokens `0..4` = 16 B, head 1 = 16 B)

pub const SSD_KV_NUM_HEADS: usize = 2;
pub const SSD_KV_PAGE_TOKENS: usize = 4;
pub const SSD_KV_HEAD_DIM: usize = 256;
pub const SSD_KV_K_SLOT_BYTES: usize = SSD_KV_NUM_HEADS * SSD_KV_PAGE_TOKENS * SSD_KV_HEAD_DIM;
pub const SSD_KV_V_SLOT_BYTES: usize = SSD_KV_K_SLOT_BYTES;
pub const SSD_KV_SCALE_SLOT_BYTES: usize = SSD_KV_NUM_HEADS * SSD_KV_PAGE_TOKENS * 4;
pub const SSD_KV_RECORD_BYTES: usize =
    SSD_KV_K_SLOT_BYTES + SSD_KV_V_SLOT_BYTES + 2 * SSD_KV_SCALE_SLOT_BYTES;
pub const SSD_KV_INDEX_ROWS_PER_PAGE: usize = 8;
pub const SSD_KV_INDEX_DIM: usize = 128;
pub const SSD_KV_INDEX_PAGE_BYTES: usize = SSD_KV_INDEX_ROWS_PER_PAGE * SSD_KV_INDEX_DIM * 2;

const _: () = {
    assert!(SSD_KV_K_SLOT_BYTES == 2048);
    assert!(SSD_KV_V_SLOT_BYTES == 2048);
    assert!(SSD_KV_SCALE_SLOT_BYTES == 32);
    assert!(SSD_KV_RECORD_BYTES == 4160);
    assert!(SSD_KV_INDEX_PAGE_BYTES == 2048);
};

/// Returns `true` when this host supports [`SsdKvPlanes`] (macOS with a
/// unified-memory Metal device and MLX Metal buffer extraction available).
pub fn is_supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        metal::Device::system_default().is_some_and(|d| d.has_unified_memory())
            && crate::metal::is_metal_extraction_supported()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    static FAIL_EXIT_LAYER_PREFILL_AT_LAYER: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// RAII guard restoring the thread-local fault-injection layer index for
/// [`SsdKvPlanes::exit_layer_prefill`] on drop.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub struct ExitLayerPrefillFailGuard(Option<usize>);

#[cfg(any(test, feature = "test-hooks"))]
impl Drop for ExitLayerPrefillFailGuard {
    fn drop(&mut self) {
        FAIL_EXIT_LAYER_PREFILL_AT_LAYER.with(|cell| cell.set(self.0));
    }
}

/// Inject a deterministic allocation failure at `fail_layer` inside
/// [`SsdKvPlanes::exit_layer_prefill`] on the current thread until the
/// returned guard is dropped.
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub fn scoped_fail_exit_layer_prefill_at_layer(
    fail_layer: Option<usize>,
) -> ExitLayerPrefillFailGuard {
    let prev = FAIL_EXIT_LAYER_PREFILL_AT_LAYER.with(|cell| cell.replace(fail_layer));
    ExitLayerPrefillFailGuard(prev)
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{
        SSD_KV_HEAD_DIM, SSD_KV_INDEX_DIM, SSD_KV_INDEX_PAGE_BYTES, SSD_KV_INDEX_ROWS_PER_PAGE,
        SSD_KV_K_SLOT_BYTES, SSD_KV_NUM_HEADS, SSD_KV_PAGE_TOKENS, SSD_KV_RECORD_BYTES,
        SSD_KV_SCALE_SLOT_BYTES, SSD_KV_V_SLOT_BYTES,
    };
    use crate::live_pool_bytes::TrackedMetalBuffer;
    use metal::{BufferRef, Device, MTLResourceOptions};
    use std::sync::Arc;

    const RECORD_K_OFFSET: usize = 0;
    const RECORD_V_OFFSET: usize = SSD_KV_K_SLOT_BYTES;
    const RECORD_K_SCALE_OFFSET: usize = RECORD_V_OFFSET + SSD_KV_V_SLOT_BYTES;
    const RECORD_V_SCALE_OFFSET: usize = RECORD_K_SCALE_OFFSET + SSD_KV_SCALE_SLOT_BYTES;

    const _: () = assert!(RECORD_V_SCALE_OFFSET + SSD_KV_SCALE_SLOT_BYTES == SSD_KV_RECORD_BYTES);

    /// `BridgeDType` integer codes from `crates/mlx-sys/src/common/mlx_common.h`.
    const BRIDGE_DTYPE_FLOAT32: i32 = 0;
    const BRIDGE_DTYPE_BFLOAT16: i32 = 3;
    const BRIDGE_DTYPE_INT8: i32 = 6;

    struct SsdLayerKvBuffers {
        key: TrackedMetalBuffer,
        value: TrackedMetalBuffer,
        k_scales: TrackedMetalBuffer,
        v_scales: TrackedMetalBuffer,
    }

    impl SsdLayerKvBuffers {
        fn buffers(&self) -> [&BufferRef; 4] {
            [&*self.key, &*self.value, &*self.k_scales, &*self.v_scales]
        }
    }

    struct SsdLayerBuffers {
        kv: Option<SsdLayerKvBuffers>,
        index: TrackedMetalBuffer,
    }

    struct PrefillWindowBuffers {
        slots: Vec<SsdLayerKvBuffers>,
        window_slots: u32,
    }

    /// Unified-memory `StorageModeShared` GPU plane backing for SSD-tiered 4-token
    /// KV blocks and 8-row BF16 index pages across all transformer layers.
    pub struct SsdKvPlanes {
        // Declared before `layers` and `prefill_window` so residency ends before
        // the buffers' Rust retains are released on Drop.
        residency: Option<Arc<crate::residency::PoolResidency>>,
        layers: Vec<SsdLayerBuffers>,
        prefill_window: Option<PrefillWindowBuffers>,
        hot_slots: u32,
        num_idx_pages: u32,
    }

    // SAFETY: `metal::Buffer` and `PoolResidency` are thread-safe (`Send + Sync`);
    // callers synchronize GPU work and ensure concurrent CPU writers touch
    // strictly disjoint `(layer, slot)` / `(layer, page_idx)` regions.
    unsafe impl Send for SsdKvPlanes {}
    unsafe impl Sync for SsdKvPlanes {}

    fn alloc_zeroed_shared(
        device: &Device,
        layer: usize,
        name: &str,
        len_u64: u64,
        len_usize: usize,
    ) -> Result<TrackedMetalBuffer, String> {
        let buf = device
            .try_new_buffer(len_u64, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                format!(
                    "SsdKvPlanes::new: layer {layer}: Metal failed to allocate {name} buffer \
                     ({len_u64} bytes)"
                )
            })?;
        let tracked = TrackedMetalBuffer::new(buf);
        if tracked.length() < len_u64 {
            return Err(format!(
                "SsdKvPlanes::new: layer {layer}: {name} buffer length {} < requested {len_u64}",
                tracked.length()
            ));
        }
        let ptr = tracked.contents().cast::<u8>();
        if ptr.is_null() {
            return Err(format!(
                "SsdKvPlanes::new: layer {layer}: {name} buffer returned null contents pointer"
            ));
        }
        // SAFETY: `tracked` wraps a freshly allocated `StorageModeShared`
        // buffer exclusively owned here; `ptr` is non-null and
        // `tracked.length() >= len_u64 == len_usize`.
        unsafe {
            std::ptr::write_bytes(ptr, 0, len_usize);
        }
        Ok(tracked)
    }

    fn checked_slot_ptr(
        buffer: &BufferRef,
        index: u32,
        slot_bytes: usize,
        context: &str,
    ) -> Result<*mut u8, String> {
        let offset = (index as usize)
            .checked_mul(slot_bytes)
            .ok_or_else(|| format!("{context}: index {index} byte offset overflows usize"))?;
        let end = offset
            .checked_add(slot_bytes)
            .ok_or_else(|| format!("{context}: index {index} byte range overflows usize"))?;
        let allocated = usize::try_from(buffer.length()).map_err(|_| {
            format!(
                "{context}: buffer length {} overflows usize",
                buffer.length()
            )
        })?;
        if end > allocated {
            return Err(format!(
                "{context}: index {index} range {offset}..{end} exceeds buffer length {allocated}"
            ));
        }
        let base = buffer.contents().cast::<u8>();
        if base.is_null() {
            return Err(format!(
                "{context}: Metal buffer returned null contents pointer"
            ));
        }
        // SAFETY: `offset + slot_bytes <= allocated` within a valid Metal buffer allocation.
        Ok(unsafe { base.add(offset) })
    }

    fn wrap_metal_buffer_view(
        buffer: &TrackedMetalBuffer,
        dims: &[i64],
        dtype_code: i32,
        context: &str,
    ) -> Result<*mut mlx_sys::mlx_array, String> {
        buffer.wrap_mlx_array_view(dims, dtype_code, context)
    }

    fn kv_plane_byte_sizes(slots: u32, context: &str) -> Result<(u64, usize, u64, usize), String> {
        let kv_bytes_u64 = u64::from(slots)
            .checked_mul(SSD_KV_K_SLOT_BYTES as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: KV buffer size overflows u64 (slots={slots} x {SSD_KV_K_SLOT_BYTES})"
                )
            })?;
        let kv_bytes = usize::try_from(kv_bytes_u64)
            .map_err(|_| format!("{context}: KV buffer size {kv_bytes_u64} overflows usize"))?;
        let scale_bytes_u64 = u64::from(slots)
            .checked_mul(SSD_KV_SCALE_SLOT_BYTES as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: scale buffer size overflows u64 \
                     (slots={slots} x {SSD_KV_SCALE_SLOT_BYTES})"
                )
            })?;
        let scale_bytes = usize::try_from(scale_bytes_u64).map_err(|_| {
            format!("{context}: scale buffer size {scale_bytes_u64} overflows usize")
        })?;
        Ok((kv_bytes_u64, kv_bytes, scale_bytes_u64, scale_bytes))
    }

    fn alloc_kv_buffers(
        device: &Device,
        layer: usize,
        kv_bytes_u64: u64,
        kv_bytes: usize,
        scale_bytes_u64: u64,
        scale_bytes: usize,
    ) -> Result<SsdLayerKvBuffers, String> {
        let key = alloc_zeroed_shared(device, layer, "key", kv_bytes_u64, kv_bytes)?;
        let value = alloc_zeroed_shared(device, layer, "value", kv_bytes_u64, kv_bytes)?;
        let k_scales =
            alloc_zeroed_shared(device, layer, "k_scales", scale_bytes_u64, scale_bytes)?;
        let v_scales =
            alloc_zeroed_shared(device, layer, "v_scales", scale_bytes_u64, scale_bytes)?;
        Ok(SsdLayerKvBuffers {
            key,
            value,
            k_scales,
            v_scales,
        })
    }

    impl SsdKvPlanes {
        /// Allocate zero-initialized `StorageModeShared` KV, scale, and index
        /// buffers for every layer and wire them into `PoolResidency` on a
        /// best-effort basis.
        pub fn new(num_layers: usize, hot_slots: u32, num_idx_pages: u32) -> Result<Self, String> {
            if num_layers == 0 {
                return Err("SsdKvPlanes::new: num_layers must be > 0".to_string());
            }
            if hot_slots == 0 {
                return Err("SsdKvPlanes::new: hot_slots must be > 0".to_string());
            }
            if num_idx_pages == 0 {
                return Err("SsdKvPlanes::new: num_idx_pages must be > 0".to_string());
            }

            let (kv_bytes_u64, kv_bytes, scale_bytes_u64, scale_bytes) =
                kv_plane_byte_sizes(hot_slots, "SsdKvPlanes::new")?;

            let index_bytes_u64 = u64::from(num_idx_pages)
                .checked_mul(SSD_KV_INDEX_PAGE_BYTES as u64)
                .ok_or_else(|| {
                    format!(
                        "SsdKvPlanes::new: index buffer size overflows u64 \
                         (num_idx_pages={num_idx_pages} x {SSD_KV_INDEX_PAGE_BYTES})"
                    )
                })?;
            let index_bytes = usize::try_from(index_bytes_u64).map_err(|_| {
                format!("SsdKvPlanes::new: index buffer size {index_bytes_u64} overflows usize")
            })?;

            let per_layer_bytes = kv_bytes_u64
                .checked_mul(2)
                .and_then(|v| v.checked_add(scale_bytes_u64.checked_mul(2)?))
                .and_then(|v| v.checked_add(index_bytes_u64))
                .ok_or_else(|| "SsdKvPlanes::new: per-layer byte size overflows u64".to_string())?;
            let _total_bytes = per_layer_bytes
                .checked_mul(num_layers as u64)
                .ok_or_else(|| {
                    format!(
                        "SsdKvPlanes::new: total byte size overflows u64 \
                         ({per_layer_bytes} bytes x {num_layers} layers)"
                    )
                })?;

            let device = Device::system_default()
                .ok_or_else(|| "SsdKvPlanes::new: no Metal device found".to_string())?;
            if !device.has_unified_memory() {
                return Err(
                    "SsdKvPlanes::new: Metal device does not have unified memory".to_string(),
                );
            }

            let mut layers = Vec::new();
            layers.try_reserve_exact(num_layers).map_err(|_| {
                format!("SsdKvPlanes::new: failed to reserve layer table for {num_layers} layers")
            })?;

            for layer in 0..num_layers {
                let kv = alloc_kv_buffers(
                    &device,
                    layer,
                    kv_bytes_u64,
                    kv_bytes,
                    scale_bytes_u64,
                    scale_bytes,
                )?;
                let index =
                    alloc_zeroed_shared(&device, layer, "index", index_bytes_u64, index_bytes)?;
                layers.push(SsdLayerBuffers {
                    kv: Some(kv),
                    index,
                });
            }

            let clock = Arc::clone(crate::residency::clock());
            let residency = match crate::residency::PoolResidency::new(&device, clock) {
                Ok(residency) => {
                    let mut buffers: Vec<&BufferRef> = Vec::with_capacity(num_layers * 5);
                    for layer in &layers {
                        if let Some(ref kv) = layer.kv {
                            buffers.extend(kv.buffers());
                        }
                        buffers.push(&*layer.index);
                    }
                    residency.add_all(&buffers);
                    let resident: Arc<dyn crate::residency::Resident> =
                        Arc::<crate::residency::PoolResidency>::clone(&residency);
                    crate::residency::register(Arc::downgrade(&resident));
                    Some(residency)
                }
                Err(error) => {
                    tracing::warn!("SsdKvPlanes stays unwired: {error}");
                    None
                }
            };

            Ok(Self {
                residency,
                layers,
                prefill_window: None,
                hot_slots,
                num_idx_pages,
            })
        }

        fn layer(&self, layer: usize, context: &str) -> Result<&SsdLayerBuffers, String> {
            self.layers.get(layer).ok_or_else(|| {
                format!(
                    "{context}: layer {layer} out of range (num_layers = {})",
                    self.layers.len()
                )
            })
        }

        fn kv_buffers_and_slots(
            &self,
            layer: usize,
            context: &str,
        ) -> Result<(&SsdLayerKvBuffers, u32), String> {
            let layer_bufs = self.layer(layer, context)?;
            if let Some(ref win) = self.prefill_window {
                let idx = layer % win.slots.len();
                return Ok((&win.slots[idx], win.window_slots));
            }
            let kv = layer_bufs
                .kv
                .as_ref()
                .ok_or_else(|| format!("{context}: layer {layer} KV buffers are not allocated"))?;
            Ok((kv, self.hot_slots))
        }

        /// Enter zero-extra-RAM layer-grouped prefill mode by releasing all
        /// per-layer KV+scale buffers FIRST (keeping index buffers intact) and
        /// allocating `width` shared window KV+scale buffers of `window_slots`
        /// slots each (`width * window_slots <= num_layers * hot_slots`).
        ///
        /// Callers MUST ensure no GPU command buffer or external MLX view still
        /// references the per-layer KV buffers before calling this method.
        pub fn enter_layer_prefill(
            &mut self,
            width: usize,
            window_slots: u32,
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::enter_layer_prefill";
            if self.prefill_window.is_some() {
                return Err(format!("{CTX}: already in layer prefill mode"));
            }
            let num_layers = self.layers.len();
            if width == 0 || width > num_layers {
                return Err(format!("{CTX}: width {width} must be in 1..={num_layers}"));
            }
            if window_slots == 0 {
                return Err(format!("{CTX}: window_slots must be > 0"));
            }
            let requested_slots = (width as u64)
                .checked_mul(u64::from(window_slots))
                .ok_or_else(|| format!("{CTX}: width * window_slots overflows u64"))?;
            let max_total_slots = (num_layers as u64)
                .checked_mul(u64::from(self.hot_slots))
                .ok_or_else(|| format!("{CTX}: num_layers * hot_slots overflows u64"))?;
            if requested_slots > max_total_slots {
                return Err(format!(
                    "{CTX}: width * window_slots ({requested_slots}) exceeds \
                     num_layers * hot_slots ({max_total_slots})"
                ));
            }

            let (kv_bytes_u64, kv_bytes, scale_bytes_u64, scale_bytes) =
                kv_plane_byte_sizes(window_slots, CTX)?;
            let device =
                Device::system_default().ok_or_else(|| format!("{CTX}: no Metal device found"))?;
            if !device.has_unified_memory() {
                return Err(format!("{CTX}: Metal device does not have unified memory"));
            }

            // 1. Remove per-layer KV buffers from `PoolResidency` BEFORE dropping
            //    them so `MTLResidencySet` releases its retains immediately.
            if let Some(ref residency) = self.residency {
                let old_bufs: Vec<&BufferRef> = self
                    .layers
                    .iter()
                    .filter_map(|l| l.kv.as_ref())
                    .flat_map(SsdLayerKvBuffers::buffers)
                    .collect();
                if !old_bufs.is_empty() {
                    residency.swap(&old_bufs, &[]);
                }
            }
            for layer in &mut self.layers {
                layer.kv = None;
            }

            // 2. Allocate `width` window KV+scale buffers of `window_slots` each.
            let mut slots = Vec::new();
            let alloc_res = (|| -> Result<(), String> {
                slots.try_reserve_exact(width).map_err(|_| {
                    format!("{CTX}: failed to reserve prefill window table for width {width}")
                })?;
                for slot_idx in 0..width {
                    slots.push(alloc_kv_buffers(
                        &device,
                        slot_idx,
                        kv_bytes_u64,
                        kv_bytes,
                        scale_bytes_u64,
                        scale_bytes,
                    )?);
                }
                Ok(())
            })();

            if let Err(err) = alloc_res {
                drop(slots);
                // Best-effort restore of normal per-layer buffers on allocation failure.
                let _ = self.exit_layer_prefill();
                return Err(err);
            }

            if let Some(ref residency) = self.residency {
                let new_bufs: Vec<&BufferRef> =
                    slots.iter().flat_map(SsdLayerKvBuffers::buffers).collect();
                residency.add_all(&new_bufs);
            }

            self.prefill_window = Some(PrefillWindowBuffers {
                slots,
                window_slots,
            });
            Ok(())
        }

        /// Exit layer-grouped prefill mode by dropping the shared prefill window
        /// buffers FIRST and reallocating all `num_layers` per-layer KV+scale
        /// buffers of `hot_slots` each (preserving all index buffers).
        ///
        /// Allocation is atomic with respect to `self.layers`: all missing
        /// per-layer buffers are allocated into a local `Vec` before any are
        /// installed into `self.layers` or registered with `PoolResidency`.
        /// On mid-loop allocation failure, partial allocations are dropped
        /// cleanly and `live_kv_pool_bytes()` stays exact.
        ///
        /// Idempotent when already in normal per-layer mode. Callers MUST ensure
        /// no GPU command buffer or external MLX view still references the
        /// prefill window buffers before calling this method.
        pub fn exit_layer_prefill(&mut self) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::exit_layer_prefill";
            if self.has_all_normal_kv_planes() {
                return Ok(());
            }

            let (kv_bytes_u64, kv_bytes, scale_bytes_u64, scale_bytes) =
                kv_plane_byte_sizes(self.hot_slots, CTX)?;
            let device =
                Device::system_default().ok_or_else(|| format!("{CTX}: no Metal device found"))?;
            if !device.has_unified_memory() {
                return Err(format!("{CTX}: Metal device does not have unified memory"));
            }

            // 1. Remove prefill window buffers from `PoolResidency` and drop FIRST.
            if let Some(ref win) = self.prefill_window
                && let Some(ref residency) = self.residency
            {
                let old_bufs: Vec<&BufferRef> = win
                    .slots
                    .iter()
                    .flat_map(SsdLayerKvBuffers::buffers)
                    .collect();
                if !old_bufs.is_empty() {
                    residency.swap(&old_bufs, &[]);
                }
            }
            self.prefill_window = None;

            // 2. Allocate ALL missing per-layer KV+scale buffers into a local
            //    Vec FIRST so any allocation error drops partial buffers cleanly
            //    without leaving `self.layers` half-installed.
            let missing_count = self.layers.iter().filter(|l| l.kv.is_none()).count();
            let mut newly_allocated: Vec<(usize, SsdLayerKvBuffers)> =
                Vec::with_capacity(missing_count);
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if layer.kv.is_none() {
                    #[cfg(any(test, feature = "test-hooks"))]
                    if super::FAIL_EXIT_LAYER_PREFILL_AT_LAYER
                        .with(|cell| cell.get() == Some(layer_idx))
                    {
                        return Err(format!(
                            "{CTX}: injected Metal allocation failure at layer {layer_idx}"
                        ));
                    }
                    let kv = alloc_kv_buffers(
                        &device,
                        layer_idx,
                        kv_bytes_u64,
                        kv_bytes,
                        scale_bytes_u64,
                        scale_bytes,
                    )?;
                    newly_allocated.push((layer_idx, kv));
                }
            }

            // 3. Install all newly allocated buffers and register with `PoolResidency`.
            let mut installed_layers: Vec<usize> = Vec::with_capacity(newly_allocated.len());
            for (layer_idx, kv) in newly_allocated {
                self.layers[layer_idx].kv = Some(kv);
                installed_layers.push(layer_idx);
            }
            if let Some(ref residency) = self.residency
                && !installed_layers.is_empty()
            {
                let new_bufs: Vec<&BufferRef> = installed_layers
                    .iter()
                    .filter_map(|&idx| self.layers[idx].kv.as_ref())
                    .flat_map(SsdLayerKvBuffers::buffers)
                    .collect();
                residency.add_all(&new_bufs);
            }
            Ok(())
        }

        /// Whether this plane set is in normal mode with per-layer KV+scale
        /// buffers allocated for every layer.
        pub fn has_all_normal_kv_planes(&self) -> bool {
            self.prefill_window.is_none() && self.layers.iter().all(|l| l.kv.is_some())
        }

        /// Whether this plane set is currently in layer-grouped prefill mode.
        pub fn is_in_layer_prefill(&self) -> bool {
            self.prefill_window.is_some()
        }

        /// Active prefill window width when in layer-grouped prefill mode.
        pub fn prefill_window_width(&self) -> Option<usize> {
            self.prefill_window.as_ref().map(|w| w.slots.len())
        }

        /// Active KV slot capacity per routed layer (`window_slots` during layer
        /// prefill, `hot_slots` in normal mode).
        pub fn active_kv_slots(&self) -> u32 {
            self.prefill_window
                .as_ref()
                .map_or(self.hot_slots, |w| w.window_slots)
        }

        /// Number of transformer layers backed by this plane set.
        pub fn num_layers(&self) -> usize {
            self.layers.len()
        }

        /// Number of 4-token hot KV slots per layer.
        pub fn hot_slots(&self) -> u32 {
            self.hot_slots
        }

        /// Number of 8-row BF16 index pages per layer.
        pub fn num_idx_pages(&self) -> u32 {
            self.num_idx_pages
        }

        /// Exact sum of `MTLBuffer::length()` across all planes and layers.
        pub fn allocated_bytes(&self) -> u64 {
            let mut total = 0u64;
            for layer in &self.layers {
                total = total.saturating_add(layer.index.length());
                if let Some(ref kv) = layer.kv {
                    for buf in kv.buffers() {
                        total = total.saturating_add(buf.length());
                    }
                }
            }
            if let Some(ref win) = self.prefill_window {
                for kv in &win.slots {
                    for buf in kv.buffers() {
                        total = total.saturating_add(buf.length());
                    }
                }
            }
            total
        }

        /// Wrap layer `layer`'s K buffer as a zero-copy MLX array view of shape
        /// `[active_slots, 2, 4, 256]` and dtype `Int8`. Caller owns the returned
        /// handle and must free it with `mlx_sys::mlx_array_delete`.
        pub fn key_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let (kv, slots) = self.kv_buffers_and_slots(layer, "SsdKvPlanes::key_array_raw")?;
            let dims = [
                i64::from(slots),
                SSD_KV_NUM_HEADS as i64,
                SSD_KV_PAGE_TOKENS as i64,
                SSD_KV_HEAD_DIM as i64,
            ];
            wrap_metal_buffer_view(
                &kv.key,
                &dims,
                BRIDGE_DTYPE_INT8,
                "SsdKvPlanes::key_array_raw",
            )
        }

        /// Wrap layer `layer`'s V buffer as a zero-copy MLX array view of shape
        /// `[active_slots, 2, 4, 256]` and dtype `Int8`. Caller owns the returned
        /// handle and must free it with `mlx_sys::mlx_array_delete`.
        pub fn value_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let (kv, slots) = self.kv_buffers_and_slots(layer, "SsdKvPlanes::value_array_raw")?;
            let dims = [
                i64::from(slots),
                SSD_KV_NUM_HEADS as i64,
                SSD_KV_PAGE_TOKENS as i64,
                SSD_KV_HEAD_DIM as i64,
            ];
            wrap_metal_buffer_view(
                &kv.value,
                &dims,
                BRIDGE_DTYPE_INT8,
                "SsdKvPlanes::value_array_raw",
            )
        }

        /// Wrap layer `layer`'s `(k_scales, v_scales)` buffers as zero-copy MLX
        /// array views of shape `[active_slots, 2, 4]` and dtype `Float32`. Caller
        /// owns both returned handles and must free them with
        /// `mlx_sys::mlx_array_delete`.
        pub fn scale_arrays_raw(
            &self,
            layer: usize,
        ) -> Result<(*mut mlx_sys::mlx_array, *mut mlx_sys::mlx_array), String> {
            let (kv, slots) = self.kv_buffers_and_slots(layer, "SsdKvPlanes::scale_arrays_raw")?;
            let dims = [
                i64::from(slots),
                SSD_KV_NUM_HEADS as i64,
                SSD_KV_PAGE_TOKENS as i64,
            ];
            let k_arr = wrap_metal_buffer_view(
                &kv.k_scales,
                &dims,
                BRIDGE_DTYPE_FLOAT32,
                "SsdKvPlanes::scale_arrays_raw(k)",
            )?;
            match wrap_metal_buffer_view(
                &kv.v_scales,
                &dims,
                BRIDGE_DTYPE_FLOAT32,
                "SsdKvPlanes::scale_arrays_raw(v)",
            ) {
                Ok(v_arr) => Ok((k_arr, v_arr)),
                Err(err) => {
                    // SAFETY: `k_arr` is uniquely owned here and will not be returned.
                    unsafe {
                        mlx_sys::mlx_array_delete(k_arr);
                    }
                    Err(err)
                }
            }
        }

        /// Wrap layer `layer`'s index buffer as a zero-copy MLX array view of
        /// shape `[num_idx_pages, 8, 128]` and dtype `BFloat16`. Caller owns
        /// the returned handle and must free it with
        /// `mlx_sys::mlx_array_delete`.
        pub fn index_array_raw(&self, layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            let layer_bufs = self.layer(layer, "SsdKvPlanes::index_array_raw")?;
            let dims = [
                i64::from(self.num_idx_pages),
                SSD_KV_INDEX_ROWS_PER_PAGE as i64,
                SSD_KV_INDEX_DIM as i64,
            ];
            wrap_metal_buffer_view(
                &layer_bufs.index,
                &dims,
                BRIDGE_DTYPE_BFLOAT16,
                "SsdKvPlanes::index_array_raw",
            )
        }

        /// Read one packed 4,160-byte 4-token KV record (`K | V | K_scales | V_scales`)
        /// from `(layer, slot)` into `dst`.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing `layer` have completed
        ///    execution (unified-memory `StorageModeShared` buffers are only
        ///    coherent across command-buffer completion boundaries).
        /// 2. No other CPU thread concurrently writes the same `(layer, slot)`
        ///    while this read executes. Concurrent reads/writes to strictly
        ///    disjoint `(layer, slot)` pairs are sound.
        pub unsafe fn read_kv_slot(
            &self,
            layer: usize,
            slot: u32,
            dst: &mut [u8; SSD_KV_RECORD_BYTES],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_kv_slot";
            let (kv, slots) = self.kv_buffers_and_slots(layer, CTX)?;
            if slot >= slots {
                return Err(format!("{CTX}: slot {slot} >= active slots {slots}"));
            }
            let k_src = checked_slot_ptr(&kv.key, slot, SSD_KV_K_SLOT_BYTES, CTX)?;
            let v_src = checked_slot_ptr(&kv.value, slot, SSD_KV_V_SLOT_BYTES, CTX)?;
            let ks_src = checked_slot_ptr(&kv.k_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
            let vs_src = checked_slot_ptr(&kv.v_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;

            let dst_ptr = dst.as_mut_ptr();
            // SAFETY: All four source ranges were bounds-checked against their
            // retained `StorageModeShared` buffers above; `dst` is an exclusive
            // 4,160-byte stack/heap buffer disjoint from Metal memory, and the
            // caller guarantees GPU completion and no concurrent writer to this slot.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    k_src,
                    dst_ptr.add(RECORD_K_OFFSET),
                    SSD_KV_K_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    v_src,
                    dst_ptr.add(RECORD_V_OFFSET),
                    SSD_KV_V_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    ks_src,
                    dst_ptr.add(RECORD_K_SCALE_OFFSET),
                    SSD_KV_SCALE_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    vs_src,
                    dst_ptr.add(RECORD_V_SCALE_OFFSET),
                    SSD_KV_SCALE_SLOT_BYTES,
                );
            }
            Ok(())
        }

        /// Write one packed 4,160-byte 4-token KV record (`K | V | K_scales | V_scales`)
        /// from `src` into `(layer, slot)`.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing `layer` have completed
        ///    execution, and no new GPU work reading or writing `layer` is
        ///    submitted until after this call returns.
        /// 2. No other CPU thread concurrently reads or writes the same
        ///    `(layer, slot)`. Concurrent writes to strictly disjoint
        ///    `(layer, slot)` pairs are sound.
        pub unsafe fn write_kv_slot(
            &self,
            layer: usize,
            slot: u32,
            src: &[u8; SSD_KV_RECORD_BYTES],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_kv_slot";
            let (kv, slots) = self.kv_buffers_and_slots(layer, CTX)?;
            if slot >= slots {
                return Err(format!("{CTX}: slot {slot} >= active slots {slots}"));
            }
            let k_dst = checked_slot_ptr(&kv.key, slot, SSD_KV_K_SLOT_BYTES, CTX)?;
            let v_dst = checked_slot_ptr(&kv.value, slot, SSD_KV_V_SLOT_BYTES, CTX)?;
            let ks_dst = checked_slot_ptr(&kv.k_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;
            let vs_dst = checked_slot_ptr(&kv.v_scales, slot, SSD_KV_SCALE_SLOT_BYTES, CTX)?;

            let src_ptr = src.as_ptr();
            // SAFETY: All four destination ranges were bounds-checked against
            // their retained `StorageModeShared` buffers above; `src` is a valid
            // 4,160-byte slice disjoint from Metal memory, and the caller
            // guarantees GPU synchronization and strictly disjoint slots across
            // concurrent workers.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(RECORD_K_OFFSET),
                    k_dst,
                    SSD_KV_K_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(RECORD_V_OFFSET),
                    v_dst,
                    SSD_KV_V_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(RECORD_K_SCALE_OFFSET),
                    ks_dst,
                    SSD_KV_SCALE_SLOT_BYTES,
                );
                std::ptr::copy_nonoverlapping(
                    src_ptr.add(RECORD_V_SCALE_OFFSET),
                    vs_dst,
                    SSD_KV_SCALE_SLOT_BYTES,
                );
            }
            Ok(())
        }

        /// Write one 2,048-byte BF16 `[8, 128]` index page from `src` into
        /// `(layer, page_idx)`.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing `layer` have completed
        ///    execution, and no new GPU work reading or writing `layer` is
        ///    submitted until after this call returns.
        /// 2. No other CPU thread concurrently reads or writes the same
        ///    `(layer, page_idx)`.
        pub unsafe fn write_index_page(
            &self,
            layer: usize,
            page_idx: u32,
            src: &[u8; SSD_KV_INDEX_PAGE_BYTES],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::write_index_page";
            let layer_bufs = self.layer(layer, CTX)?;
            if page_idx >= self.num_idx_pages {
                return Err(format!(
                    "{CTX}: page_idx {page_idx} >= num_idx_pages {}",
                    self.num_idx_pages
                ));
            }
            let idx_dst =
                checked_slot_ptr(&layer_bufs.index, page_idx, SSD_KV_INDEX_PAGE_BYTES, CTX)?;
            // SAFETY: Destination range was bounds-checked against the retained
            // `StorageModeShared` buffer; `src` is disjoint and 2,048 bytes long;
            // caller guarantees GPU sync and disjoint `(layer, page_idx)`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), idx_dst, SSD_KV_INDEX_PAGE_BYTES);
            }
            Ok(())
        }

        /// Read one 2,048-byte BF16 `[8, 128]` index page from `(layer, page_idx)`
        /// into `dst`.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing `layer` have completed
        ///    execution.
        /// 2. No other CPU thread concurrently writes the same `(layer, page_idx)`.
        pub unsafe fn read_index_page(
            &self,
            layer: usize,
            page_idx: u32,
            dst: &mut [u8; SSD_KV_INDEX_PAGE_BYTES],
        ) -> Result<(), String> {
            const CTX: &str = "SsdKvPlanes::read_index_page";
            let layer_bufs = self.layer(layer, CTX)?;
            if page_idx >= self.num_idx_pages {
                return Err(format!(
                    "{CTX}: page_idx {page_idx} >= num_idx_pages {}",
                    self.num_idx_pages
                ));
            }
            let idx_src =
                checked_slot_ptr(&layer_bufs.index, page_idx, SSD_KV_INDEX_PAGE_BYTES, CTX)?;
            // SAFETY: Source range was bounds-checked against the retained
            // `StorageModeShared` buffer; `dst` is exclusively borrowed and
            // 2,048 bytes long; caller guarantees GPU sync and no concurrent writer.
            unsafe {
                std::ptr::copy_nonoverlapping(idx_src, dst.as_mut_ptr(), SSD_KV_INDEX_PAGE_BYTES);
            }
            Ok(())
        }

        /// Zero every K, V, scale, and index buffer across all layers.
        ///
        /// # Safety
        ///
        /// `SsdKvPlanes` is `Sync` and accesses `StorageModeShared` Metal buffers
        /// through raw pointers without interior locking. The caller MUST guarantee:
        ///
        /// 1. All GPU command buffers reading or writing any layer have completed
        ///    execution.
        /// 2. No other CPU thread concurrently reads or writes any byte of any
        ///    plane while this call executes.
        pub unsafe fn zero_all(&self) {
            let zero_buf = |buf: &BufferRef| {
                let ptr = buf.contents().cast::<u8>();
                if ptr.is_null() {
                    return;
                }
                if let Ok(len) = usize::try_from(buf.length()) {
                    // SAFETY: Caller has synced GPU work and excluded concurrent
                    // accesses; `ptr` is non-null for `len == buf.length()` bytes.
                    unsafe {
                        std::ptr::write_bytes(ptr, 0, len);
                    }
                }
            };
            for layer in &self.layers {
                if let Some(ref kv) = layer.kv {
                    for buf in kv.buffers() {
                        zero_buf(buf);
                    }
                }
                zero_buf(&layer.index);
            }
            if let Some(ref win) = self.prefill_window {
                for kv in &win.slots {
                    for buf in kv.buffers() {
                        zero_buf(buf);
                    }
                }
            }
        }
    }

    #[cfg(test)]
    impl SsdKvPlanes {
        pub(super) fn layer_buffer_ptrs(&self, layer: usize) -> [*mut std::ffi::c_void; 5] {
            let (kv, _) = self
                .kv_buffers_and_slots(layer, "SsdKvPlanes::layer_buffer_ptrs")
                .expect("layer KV buffers allocated");
            let l = &self.layers[layer];
            [
                kv.key.as_ptr().cast(),
                kv.value.as_ptr().cast(),
                kv.k_scales.as_ptr().cast(),
                kv.v_scales.as_ptr().cast(),
                l.index.as_ptr().cast(),
            ]
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::{SSD_KV_INDEX_PAGE_BYTES, SSD_KV_RECORD_BYTES};

    const UNSUPPORTED_MSG: &str = "SsdKvPlanes requires macOS Metal unified memory";

    /// Cross-platform stub for `SsdKvPlanes` on non-macOS hosts.
    pub struct SsdKvPlanes {
        _private: (),
    }

    impl SsdKvPlanes {
        pub fn new(
            _num_layers: usize,
            _hot_slots: u32,
            _num_idx_pages: u32,
        ) -> Result<Self, String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        pub fn enter_layer_prefill(
            &mut self,
            _width: usize,
            _window_slots: u32,
        ) -> Result<(), String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        pub fn exit_layer_prefill(&mut self) -> Result<(), String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        pub fn has_all_normal_kv_planes(&self) -> bool {
            true
        }

        pub fn is_in_layer_prefill(&self) -> bool {
            false
        }

        pub fn prefill_window_width(&self) -> Option<usize> {
            None
        }

        pub fn active_kv_slots(&self) -> u32 {
            0
        }

        pub fn num_layers(&self) -> usize {
            0
        }

        pub fn hot_slots(&self) -> u32 {
            0
        }

        pub fn num_idx_pages(&self) -> u32 {
            0
        }

        pub fn allocated_bytes(&self) -> u64 {
            0
        }

        pub fn key_array_raw(&self, _layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        pub fn value_array_raw(&self, _layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        pub fn scale_arrays_raw(
            &self,
            _layer: usize,
        ) -> Result<(*mut mlx_sys::mlx_array, *mut mlx_sys::mlx_array), String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        pub fn index_array_raw(&self, _layer: usize) -> Result<*mut mlx_sys::mlx_array, String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and no concurrent CPU writes to `(layer, slot)`.
        pub unsafe fn read_kv_slot(
            &self,
            _layer: usize,
            _slot: u32,
            _dst: &mut [u8; SSD_KV_RECORD_BYTES],
        ) -> Result<(), String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and exclusive CPU access to `(layer, slot)`.
        pub unsafe fn write_kv_slot(
            &self,
            _layer: usize,
            _slot: u32,
            _src: &[u8; SSD_KV_RECORD_BYTES],
        ) -> Result<(), String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and exclusive CPU access to `(layer, page_idx)`.
        pub unsafe fn write_index_page(
            &self,
            _layer: usize,
            _page_idx: u32,
            _src: &[u8; SSD_KV_INDEX_PAGE_BYTES],
        ) -> Result<(), String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// for `layer` and no concurrent CPU writes to `(layer, page_idx)`.
        pub unsafe fn read_index_page(
            &self,
            _layer: usize,
            _page_idx: u32,
            _dst: &mut [u8; SSD_KV_INDEX_PAGE_BYTES],
        ) -> Result<(), String> {
            Err(UNSUPPORTED_MSG.to_string())
        }

        /// # Safety
        ///
        /// See the macOS implementation: callers must guarantee GPU completion
        /// across all layers and no concurrent CPU access to any plane byte.
        pub unsafe fn zero_all(&self) {}
    }
}

pub use imp::SsdKvPlanes;

impl SsdKvPlanes {
    /// Returns `true` when this host supports [`SsdKvPlanes`] (macOS with a
    /// unified-memory Metal device and MLX Metal buffer extraction available).
    pub fn is_supported() -> bool {
        is_supported()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssd_kv_planes_is_supported_matches_top_level() {
        assert_eq!(SsdKvPlanes::is_supported(), is_supported());
        #[cfg(not(target_os = "macos"))]
        assert!(!is_supported());
    }

    #[test]
    fn ssd_kv_planes_rejects_zero_dimensions() {
        assert!(SsdKvPlanes::new(0, 16, 4).is_err());
        assert!(SsdKvPlanes::new(2, 0, 4).is_err());
        assert!(SsdKvPlanes::new(2, 16, 0).is_err());
    }

    #[cfg(target_os = "macos")]
    fn assert_array_meta(
        raw: *mut mlx_sys::mlx_array,
        expected_shape: &[i64],
        expected_dtype: i32,
        expected_nbytes: usize,
        expected_metal_ptr: *mut std::ffi::c_void,
    ) {
        assert!(!raw.is_null(), "mlx_array handle must be non-null");
        unsafe {
            let ndim = mlx_sys::mlx_array_ndim(raw);
            let mut shape = vec![0i64; ndim];
            mlx_sys::mlx_array_shape(raw, shape.as_mut_ptr());
            assert_eq!(shape, expected_shape, "unexpected array shape");
            assert_eq!(
                mlx_sys::mlx_array_dtype(raw),
                expected_dtype,
                "unexpected array dtype"
            );
            assert_eq!(
                mlx_sys::mlx_array_nbytes(raw),
                expected_nbytes,
                "unexpected array nbytes"
            );
            assert_eq!(
                mlx_sys::mlx_array_get_metal_buffer(raw),
                expected_metal_ptr,
                "array view must alias the exact MTLBuffer"
            );
            mlx_sys::mlx_array_delete(raw);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ssd_kv_planes_slot_and_index_roundtrip() {
        const NUM_LAYERS: usize = 2;
        const HOT_SLOTS: u32 = 16;
        const NUM_IDX_PAGES: u32 = 4;

        let planes = match SsdKvPlanes::new(NUM_LAYERS, HOT_SLOTS, NUM_IDX_PAGES) {
            Ok(p) => p,
            Err(e) if e.contains("no Metal device") || e.contains("unified memory") => {
                eprintln!("skipping ssd_kv_planes_slot_and_index_roundtrip: {e}");
                return;
            }
            Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
        };

        assert_eq!(planes.num_layers(), NUM_LAYERS);
        assert_eq!(planes.hot_slots(), HOT_SLOTS);
        assert_eq!(planes.num_idx_pages(), NUM_IDX_PAGES);

        let expected_per_layer = (HOT_SLOTS as u64)
            * ((SSD_KV_K_SLOT_BYTES + SSD_KV_V_SLOT_BYTES + 2 * SSD_KV_SCALE_SLOT_BYTES) as u64)
            + (NUM_IDX_PAGES as u64) * (SSD_KV_INDEX_PAGE_BYTES as u64);
        assert_eq!(
            planes.allocated_bytes(),
            (NUM_LAYERS as u64) * expected_per_layer
        );

        // Freshly allocated planes must be zero-initialized.
        let mut buf_kv = [0xAAu8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            planes.read_kv_slot(0, 0, &mut buf_kv).unwrap();
        }
        assert!(buf_kv.iter().all(|&b| b == 0));
        let mut buf_idx = [0xAAu8; SSD_KV_INDEX_PAGE_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            planes.read_index_page(1, 3, &mut buf_idx).unwrap();
        }
        assert!(buf_idx.iter().all(|&b| b == 0));

        // Write distinct patterns across layers and slots/pages.
        let make_kv = |layer: usize, slot: u32| -> [u8; SSD_KV_RECORD_BYTES] {
            let mut rec = [0u8; SSD_KV_RECORD_BYTES];
            for (i, b) in rec.iter_mut().enumerate() {
                *b = ((layer * 53 + (slot as usize) * 97 + i * 13 + 7) % 251) as u8;
            }
            rec
        };
        let make_idx = |layer: usize, page: u32| -> [u8; SSD_KV_INDEX_PAGE_BYTES] {
            let mut rec = [0u8; SSD_KV_INDEX_PAGE_BYTES];
            for (i, b) in rec.iter_mut().enumerate() {
                *b = ((layer * 71 + (page as usize) * 41 + i * 19 + 3) % 251) as u8;
            }
            rec
        };

        let kv_targets = [(0, 0u32), (0, 7), (0, 15), (1, 1), (1, 14)];
        for &(layer, slot) in &kv_targets {
            let expected = make_kv(layer, slot);
            // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
            unsafe {
                planes.write_kv_slot(layer, slot, &expected).unwrap();
            }
        }
        let idx_targets = [(0, 0u32), (0, 3), (1, 1), (1, 2)];
        for &(layer, page) in &idx_targets {
            let expected = make_idx(layer, page);
            // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
            unsafe {
                planes.write_index_page(layer, page, &expected).unwrap();
            }
        }

        // Read back and verify exact byte equality; untouched slots remain zero.
        for &(layer, slot) in &kv_targets {
            let expected = make_kv(layer, slot);
            let mut actual = [0u8; SSD_KV_RECORD_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
            unsafe {
                planes.read_kv_slot(layer, slot, &mut actual).unwrap();
            }
            assert_eq!(actual, expected, "KV mismatch at layer={layer} slot={slot}");
        }
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            planes.read_kv_slot(0, 8, &mut buf_kv).unwrap();
        }
        assert!(
            buf_kv.iter().all(|&b| b == 0),
            "untouched KV slot must stay zero"
        );

        for &(layer, page) in &idx_targets {
            let expected = make_idx(layer, page);
            let mut actual = [0u8; SSD_KV_INDEX_PAGE_BYTES];
            // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
            unsafe {
                planes.read_index_page(layer, page, &mut actual).unwrap();
            }
            assert_eq!(
                actual, expected,
                "index mismatch at layer={layer} page={page}"
            );
        }
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            planes.read_index_page(0, 1, &mut buf_idx).unwrap();
        }
        assert!(
            buf_idx.iter().all(|&b| b == 0),
            "untouched index page must stay zero"
        );

        // Verify zero-copy MLX array views for every layer.
        for layer in 0..NUM_LAYERS {
            let [k_ptr, v_ptr, ks_ptr, vs_ptr, idx_ptr] = planes.layer_buffer_ptrs(layer);
            let k = planes.key_array_raw(layer).unwrap();
            assert_array_meta(
                k,
                &[HOT_SLOTS as i64, 2, 4, 256],
                6,
                (HOT_SLOTS as usize) * SSD_KV_K_SLOT_BYTES,
                k_ptr,
            );
            let v = planes.value_array_raw(layer).unwrap();
            assert_array_meta(
                v,
                &[HOT_SLOTS as i64, 2, 4, 256],
                6,
                (HOT_SLOTS as usize) * SSD_KV_V_SLOT_BYTES,
                v_ptr,
            );
            let (ks, vs) = planes.scale_arrays_raw(layer).unwrap();
            assert_array_meta(
                ks,
                &[HOT_SLOTS as i64, 2, 4],
                0,
                (HOT_SLOTS as usize) * SSD_KV_SCALE_SLOT_BYTES,
                ks_ptr,
            );
            assert_array_meta(
                vs,
                &[HOT_SLOTS as i64, 2, 4],
                0,
                (HOT_SLOTS as usize) * SSD_KV_SCALE_SLOT_BYTES,
                vs_ptr,
            );
            let idx = planes.index_array_raw(layer).unwrap();
            assert_array_meta(
                idx,
                &[NUM_IDX_PAGES as i64, 8, 128],
                3,
                (NUM_IDX_PAGES as usize) * SSD_KV_INDEX_PAGE_BYTES,
                idx_ptr,
            );
        }

        // Verify out-of-bounds layer/slot/page return Err.
        assert!(planes.key_array_raw(NUM_LAYERS).is_err());
        assert!(planes.value_array_raw(NUM_LAYERS).is_err());
        assert!(planes.scale_arrays_raw(NUM_LAYERS).is_err());
        assert!(planes.index_array_raw(NUM_LAYERS).is_err());
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
        unsafe {
            assert!(planes.read_kv_slot(NUM_LAYERS, 0, &mut buf_kv).is_err());
            assert!(planes.read_kv_slot(0, HOT_SLOTS, &mut buf_kv).is_err());
            assert!(planes.write_kv_slot(NUM_LAYERS, 0, &buf_kv).is_err());
            assert!(planes.write_kv_slot(0, HOT_SLOTS, &buf_kv).is_err());
            assert!(planes.read_index_page(NUM_LAYERS, 0, &mut buf_idx).is_err());
            assert!(
                planes
                    .read_index_page(0, NUM_IDX_PAGES, &mut buf_idx)
                    .is_err()
            );
            assert!(planes.write_index_page(NUM_LAYERS, 0, &buf_idx).is_err());
            assert!(planes.write_index_page(0, NUM_IDX_PAGES, &buf_idx).is_err());

            // Verify zero_all clears every plane across all layers.
            planes.zero_all();
            for &(layer, slot) in &kv_targets {
                let mut actual = [0xFFu8; SSD_KV_RECORD_BYTES];
                planes.read_kv_slot(layer, slot, &mut actual).unwrap();
                assert!(
                    actual.iter().all(|&b| b == 0),
                    "zero_all did not clear KV layer={layer} slot={slot}"
                );
            }
            for &(layer, page) in &idx_targets {
                let mut actual = [0xFFu8; SSD_KV_INDEX_PAGE_BYTES];
                planes.read_index_page(layer, page, &mut actual).unwrap();
                assert!(
                    actual.iter().all(|&b| b == 0),
                    "zero_all did not clear index layer={layer} page={page}"
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn layer_kv_pool_read_page_layer_split_4tok_exact_mapping() {
        use crate::config::PagedAttentionConfig;
        use crate::layer_kv_pool::{LayerKVPool, PageLayout};
        use crate::metal::MetalDtype;

        const NUM_LAYERS: usize = 2;
        const NUM_BLOCKS: u32 = 4;

        let config = PagedAttentionConfig {
            block_size: 32,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads: 2,
            num_layers: NUM_LAYERS as u32,
            max_seq_len: Some(128),
            max_batch_size: Some(2),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let pool = match LayerKVPool::new_with_layout(
            config.clone(),
            NUM_BLOCKS,
            NUM_BLOCKS,
            MetalDtype::Int8,
            layout,
        ) {
            Ok(p) => p,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping layer_kv_pool_read_page_layer_split_4tok_exact_mapping: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new_with_layout failure: {e}"),
        };

        // 32-token Qwen4 Int8 page per layer:
        //   K = [2, 32, 256] Int8 = 16,384 B; K scales = [2, 32] F32 = 256 B -> key_blob = 16,640 B
        //   V = [2, 32, 256] Int8 = 16,384 B; V scales = [2, 32] F32 = 256 B;
        //   Index = [8, 128] BF16 = 2,048 B -> value_blob = 18,688 B
        const KV_PAGE_BYTES: usize = 2 * 32 * 256;
        const SCALE_PAGE_BYTES: usize = 2 * 32 * 4;
        const IDX_PAGE_BYTES: usize = 8 * 128 * 2;
        assert_eq!(
            pool.block_blob_bytes().unwrap(),
            (
                (KV_PAGE_BYTES + SCALE_PAGE_BYTES) as u64,
                (KV_PAGE_BYTES + SCALE_PAGE_BYTES + IDX_PAGE_BYTES) as u64,
            )
        );

        let tag_kv = |layer: usize, block: u32, is_v: usize, h: usize, t: usize, d: usize| -> u8 {
            let x = (layer as u64)
                .wrapping_mul(0x9E37)
                .wrapping_add((block as u64).wrapping_mul(0x7F4A))
                .wrapping_add((is_v as u64).wrapping_mul(0x517C))
                .wrapping_add((h as u64).wrapping_mul(0x3C6E))
                .wrapping_add((t as u64).wrapping_mul(0x1B87))
                .wrapping_add((d as u64).wrapping_mul(0x0101))
                .wrapping_add(17);
            ((x ^ (x >> 8)) & 0xFF) as u8
        };
        let tag_scale = |layer: usize, block: u32, is_v: usize, h: usize, t: usize| -> [u8; 4] {
            let val: u32 = ((layer as u32) << 24)
                | ((block & 0xF) << 20)
                | ((is_v as u32) << 16)
                | ((h as u32) << 8)
                | (t as u32)
                | 0x0000_8000;
            val.to_le_bytes()
        };
        let tag_index = |layer: usize, block: u32, idx: usize| -> u8 {
            let x = (layer as u64)
                .wrapping_mul(0x45D9)
                .wrapping_add((block as u64).wrapping_mul(0x27D4))
                .wrapping_add((idx as u64).wrapping_mul(0x0131))
                .wrapping_add(0xA5);
            ((x ^ (x >> 8)) & 0xFF) as u8
        };

        // Write distinct payloads to blocks 0 and 2 across all layers.
        for block_id in [0u32, 2u32] {
            let mut owned: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(NUM_LAYERS);
            for layer in 0..NUM_LAYERS {
                let mut key_blob = vec![0u8; KV_PAGE_BYTES + SCALE_PAGE_BYTES];
                let mut val_blob = vec![0u8; KV_PAGE_BYTES + SCALE_PAGE_BYTES + IDX_PAGE_BYTES];
                for h in 0..2 {
                    for t in 0..32 {
                        let kv_base = (h * 32 + t) * 256;
                        for d in 0..256 {
                            key_blob[kv_base + d] = tag_kv(layer, block_id, 0, h, t, d);
                            val_blob[kv_base + d] = tag_kv(layer, block_id, 1, h, t, d);
                        }
                        let s_base = KV_PAGE_BYTES + (h * 32 + t) * 4;
                        key_blob[s_base..s_base + 4]
                            .copy_from_slice(&tag_scale(layer, block_id, 0, h, t));
                        val_blob[s_base..s_base + 4]
                            .copy_from_slice(&tag_scale(layer, block_id, 1, h, t));
                    }
                }
                let idx_base = KV_PAGE_BYTES + SCALE_PAGE_BYTES;
                for i in 0..IDX_PAGE_BYTES {
                    val_blob[idx_base + i] = tag_index(layer, block_id, i);
                }
                owned.push((key_blob, val_blob));
            }
            let refs: Vec<(&[u8], &[u8])> = owned
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            pool.write_block_all_layers(block_id, &refs).unwrap();
        }

        let planes = SsdKvPlanes::new(NUM_LAYERS, 16, NUM_BLOCKS).unwrap();

        for block_id in [0u32, 2u32] {
            for layer in 0..NUM_LAYERS {
                let mut out_kv = [[0u8; SSD_KV_RECORD_BYTES]; 8];
                let mut out_index = [0u8; SSD_KV_INDEX_PAGE_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `pool`; all
                // writes via `write_block_all_layers` have completed and no GPU work is in flight.
                unsafe {
                    pool.read_page_layer_split_4tok(layer, block_id, &mut out_kv, &mut out_index)
                        .unwrap();
                }

                for (sub, rec) in out_kv.iter().enumerate() {
                    for h in 0..2 {
                        for lt in 0..4 {
                            let t = sub * 4 + lt;
                            for d in 0..256 {
                                let k_off = h * 1024 + lt * 256 + d;
                                assert_eq!(
                                    rec[k_off],
                                    tag_kv(layer, block_id, 0, h, t, d),
                                    "K mismatch layer={layer} block={block_id} sub={sub} h={h} t={t} d={d}"
                                );
                                let v_off = 2048 + h * 1024 + lt * 256 + d;
                                assert_eq!(
                                    rec[v_off],
                                    tag_kv(layer, block_id, 1, h, t, d),
                                    "V mismatch layer={layer} block={block_id} sub={sub} h={h} t={t} d={d}"
                                );
                            }
                            let ks_off = 4096 + h * 16 + lt * 4;
                            assert_eq!(
                                &rec[ks_off..ks_off + 4],
                                &tag_scale(layer, block_id, 0, h, t),
                                "K scale mismatch layer={layer} block={block_id} sub={sub} h={h} t={t}"
                            );
                            let vs_off = 4128 + h * 16 + lt * 4;
                            assert_eq!(
                                &rec[vs_off..vs_off + 4],
                                &tag_scale(layer, block_id, 1, h, t),
                                "V scale mismatch layer={layer} block={block_id} sub={sub} h={h} t={t}"
                            );
                        }
                    }

                    // Also round-trip the split 4-token record through SsdKvPlanes.
                    let slot = (block_id / 2) * 8 + (sub as u32);
                    let mut readback = [0u8; SSD_KV_RECORD_BYTES];
                    // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
                    unsafe {
                        planes.write_kv_slot(layer, slot, rec).unwrap();
                        planes.read_kv_slot(layer, slot, &mut readback).unwrap();
                    }
                    assert_eq!(&readback, rec);
                }

                for (i, &byte) in out_index.iter().enumerate() {
                    assert_eq!(
                        byte,
                        tag_index(layer, block_id, i),
                        "index mismatch layer={layer} block={block_id} i={i}"
                    );
                }
                let mut idx_readback = [0u8; SSD_KV_INDEX_PAGE_BYTES];
                // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work in flight.
                unsafe {
                    planes
                        .write_index_page(layer, block_id, &out_index)
                        .unwrap();
                    planes
                        .read_index_page(layer, block_id, &mut idx_readback)
                        .unwrap();
                }
                assert_eq!(idx_readback, out_index);
            }
        }

        // Validation error paths.
        let mut out_kv = [[0u8; SSD_KV_RECORD_BYTES]; 8];
        let mut out_index = [0u8; SSD_KV_INDEX_PAGE_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of each pool and no GPU work in flight.
        unsafe {
            assert!(
                pool.read_page_layer_split_4tok(NUM_LAYERS, 0, &mut out_kv, &mut out_index)
                    .is_err()
            );
            assert!(
                pool.read_page_layer_split_4tok(0, NUM_BLOCKS, &mut out_kv, &mut out_index)
                    .is_err()
            );
        }

        // Non-Int8 pool must be rejected.
        let bf16_pool =
            LayerKVPool::new_with_layout(config.clone(), 2, 2, MetalDtype::BFloat16, layout)
                .unwrap();
        // SAFETY: Freshly created single-threaded test pool with no GPU work in flight.
        unsafe {
            assert!(
                bf16_pool
                    .read_page_layer_split_4tok(0, 0, &mut out_kv, &mut out_index)
                    .is_err()
            );
        }

        // Wrong layout (vLLM default, no index plane / not values_token_major) must be rejected.
        let vllm_pool = LayerKVPool::new(config.clone(), 2, 2, MetalDtype::Int8).unwrap();
        // SAFETY: Freshly created single-threaded test pool with no GPU work in flight.
        unsafe {
            assert!(
                vllm_pool
                    .read_page_layer_split_4tok(0, 0, &mut out_kv, &mut out_index)
                    .is_err()
            );
        }

        // Non-shared (private) pool must be rejected.
        let private_pool = LayerKVPool::new_for_test(config, 2, 2, MetalDtype::Int8).unwrap();
        // SAFETY: Freshly created single-threaded test pool with no GPU work in flight.
        unsafe {
            assert!(
                private_pool
                    .read_page_layer_split_4tok(0, 0, &mut out_kv, &mut out_index)
                    .is_err()
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ssd_kv_planes_enter_and_exit_layer_prefill_zero_extra_ram() {
        const NUM_LAYERS: usize = 6;
        const HOT_SLOTS: u32 = 10;
        const NUM_IDX_PAGES: u32 = 8;

        let mut planes = match SsdKvPlanes::new(NUM_LAYERS, HOT_SLOTS, NUM_IDX_PAGES) {
            Ok(p) => p,
            Err(e) if e.contains("no Metal device") || e.contains("unified memory") => {
                eprintln!(
                    "skipping ssd_kv_planes_enter_and_exit_layer_prefill_zero_extra_ram: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
        };

        let normal_bytes = planes.allocated_bytes();
        assert!(!planes.is_in_layer_prefill());
        assert_eq!(planes.active_kv_slots(), HOT_SLOTS);

        // Write sentinel index page on layer 4; it must survive enter/exit untouched.
        let idx_sentinel = [0x5Au8; SSD_KV_INDEX_PAGE_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work.
        unsafe {
            planes.write_index_page(4, 3, &idx_sentinel).unwrap();
        }

        // Reject invalid geometries without disturbing normal buffers.
        assert!(planes.enter_layer_prefill(0, 10).is_err());
        assert!(planes.enter_layer_prefill(NUM_LAYERS + 1, 5).is_err());
        assert!(planes.enter_layer_prefill(2, 0).is_err());
        assert!(planes.enter_layer_prefill(3, 21).is_err()); // 3*21 = 63 > 6*10 = 60
        assert!(!planes.is_in_layer_prefill());
        assert_eq!(planes.allocated_bytes(), normal_bytes);

        // Enter layer prefill with width=2, window_slots=28 (56 <= 60).
        planes.enter_layer_prefill(2, 28).unwrap();
        assert!(planes.is_in_layer_prefill());
        assert_eq!(planes.prefill_window_width(), Some(2));
        assert_eq!(planes.active_kv_slots(), 28);
        assert!(
            planes.allocated_bytes() <= normal_bytes,
            "prefill window allocated_bytes ({}) must not exceed normal ({normal_bytes})",
            planes.allocated_bytes()
        );
        // Re-entering while active must fail.
        assert!(planes.enter_layer_prefill(2, 28).is_err());

        // Verify layer routing `layer % width` and expanded slot bounds `0..28`.
        let rec_a = [0x11u8; SSD_KV_RECORD_BYTES];
        let rec_b = [0x22u8; SSD_KV_RECORD_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work.
        unsafe {
            planes.write_kv_slot(0, 27, &rec_a).unwrap();
            planes.write_kv_slot(1, 27, &rec_b).unwrap();
            let mut out = [0u8; SSD_KV_RECORD_BYTES];
            // Layer 2 aliases slot `2 % 2 = 0`; layer 3 aliases slot `3 % 2 = 1`.
            planes.read_kv_slot(2, 27, &mut out).unwrap();
            assert_eq!(out, rec_a);
            planes.read_kv_slot(3, 27, &mut out).unwrap();
            assert_eq!(out, rec_b);
            assert!(planes.read_kv_slot(0, 28, &mut out).is_err());
        }

        // Verify MLX views have shape `[28, 2, 4, 256]` and `[28, 2, 4]`.
        let [k_ptr, v_ptr, ks_ptr, vs_ptr, idx_ptr] = planes.layer_buffer_ptrs(2);
        let [k0_ptr, _, _, _, _] = planes.layer_buffer_ptrs(0);
        assert_eq!(
            k_ptr, k0_ptr,
            "layer 2 must share window buffer 0 with layer 0"
        );
        assert_array_meta(
            planes.key_array_raw(2).unwrap(),
            &[28, 2, 4, 256],
            6,
            28 * SSD_KV_K_SLOT_BYTES,
            k_ptr,
        );
        assert_array_meta(
            planes.value_array_raw(2).unwrap(),
            &[28, 2, 4, 256],
            6,
            28 * SSD_KV_V_SLOT_BYTES,
            v_ptr,
        );
        let (ks, vs) = planes.scale_arrays_raw(2).unwrap();
        assert_array_meta(ks, &[28, 2, 4], 0, 28 * SSD_KV_SCALE_SLOT_BYTES, ks_ptr);
        assert_array_meta(vs, &[28, 2, 4], 0, 28 * SSD_KV_SCALE_SLOT_BYTES, vs_ptr);
        assert_array_meta(
            planes.index_array_raw(2).unwrap(),
            &[NUM_IDX_PAGES as i64, 8, 128],
            3,
            (NUM_IDX_PAGES as usize) * SSD_KV_INDEX_PAGE_BYTES,
            idx_ptr,
        );

        // Exit layer prefill and confirm normal buffers + untouched index page.
        planes.exit_layer_prefill().unwrap();
        assert!(planes.has_all_normal_kv_planes());
        assert!(!planes.is_in_layer_prefill());
        assert_eq!(planes.prefill_window_width(), None);
        assert_eq!(planes.active_kv_slots(), HOT_SLOTS);
        assert_eq!(planes.allocated_bytes(), normal_bytes);
        // Idempotent second exit.
        planes.exit_layer_prefill().unwrap();

        let mut idx_readback = [0u8; SSD_KV_INDEX_PAGE_BYTES];
        // SAFETY: Single-threaded test with exclusive ownership of `planes` and no GPU work.
        unsafe {
            planes.read_index_page(4, 3, &mut idx_readback).unwrap();
        }
        assert_eq!(idx_readback, idx_sentinel);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn ssd_kv_planes_exit_layer_prefill_atomic_rollback_and_recovery() {
        const NUM_LAYERS: usize = 3;
        const HOT_SLOTS: u32 = 8;
        const NUM_IDX_PAGES: u32 = 4;

        let mut planes = match SsdKvPlanes::new(NUM_LAYERS, HOT_SLOTS, NUM_IDX_PAGES) {
            Ok(p) => p,
            Err(e) if e.contains("no Metal device") || e.contains("unified memory") => {
                eprintln!(
                    "skipping ssd_kv_planes_exit_layer_prefill_atomic_rollback_and_recovery: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected SsdKvPlanes::new failure: {e}"),
        };

        let normal_bytes = planes.allocated_bytes();
        assert!(planes.has_all_normal_kv_planes());

        planes.enter_layer_prefill(1, 20).unwrap();
        assert!(planes.is_in_layer_prefill());
        assert!(!planes.has_all_normal_kv_planes());

        // Inject an allocation failure on layer 1: layer 0's newly allocated
        // buffers MUST be dropped cleanly and NOT installed into `self.layers`.
        {
            let _guard = scoped_fail_exit_layer_prefill_at_layer(Some(1));
            let err = planes
                .exit_layer_prefill()
                .expect_err("layer 1 allocation failure must propagate");
            assert!(err.contains("layer 1"), "unexpected error: {err}");
        }

        assert!(!planes.is_in_layer_prefill());
        assert!(!planes.has_all_normal_kv_planes());
        for layer in 0..NUM_LAYERS {
            assert!(
                planes.key_array_raw(layer).is_err(),
                "layer {layer} must not be partially installed after failed exit_layer_prefill"
            );
        }
        let expected_index_bytes =
            (NUM_LAYERS * (NUM_IDX_PAGES as usize) * SSD_KV_INDEX_PAGE_BYTES) as u64;
        assert!(
            planes.allocated_bytes() < normal_bytes
                && planes.allocated_bytes() >= expected_index_bytes,
            "allocated_bytes ({}) after failed exit must reflect index buffers only (normal={normal_bytes})",
            planes.allocated_bytes()
        );

        // Once pressure subsides, retrying `exit_layer_prefill()` restores all layers cleanly.
        planes.exit_layer_prefill().unwrap();
        assert!(planes.has_all_normal_kv_planes());
        assert_eq!(planes.allocated_bytes(), normal_bytes);
        for layer in 0..NUM_LAYERS {
            let raw = planes.key_array_raw(layer).unwrap();
            unsafe {
                mlx_sys::mlx_array_delete(raw);
            }
        }
    }
}
