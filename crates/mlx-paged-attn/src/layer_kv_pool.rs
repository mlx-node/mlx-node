//! `LayerKVPool` — shared per-layer Metal KV-cache buffer storage.
//!
//! This is the GPU-storage counterpart to `BlockAllocator`. They form a
//! deliberate split:
//!
//! - `BlockAllocator` owns the *logical* lifecycle: refcounts, the
//!   prefix cache and its recency clock, hashing, and the free pool.
//! - `LayerKVPool` owns the *physical* storage: per transformer layer a
//!   key and a value `metal::Buffer` (plus two f32 scale planes for an int8
//!   pool), sized for `num_blocks` block slots.
//!
//! Both are `Arc`'d and shared by every `PagedKVCacheAdapter` on the same
//! model. They agree on `num_blocks` (validated when the adapter is
//! constructed) and `block_size` (validated against the
//! `PagedAttentionConfig` here).
//!
//! ## Why a new type rather than reusing `CacheEngineManager`?
//!
//! `CacheEngineManager` already owns its own `BlockAllocator`. The session
//! adapter takes its allocator from outside (so multiple adapters share
//! one allocator with shared recency/prefix state). Using `CacheEngineManager`
//! would force us to drop the external allocator and route through
//! `manager.allocator()`, which conflicts with the adapter's design.
//!
//! `LayerKVPool` is the minimal piece of `CacheEngineManager` we need:
//! the per-layer Metal buffers and the kernel dispatch path. The legacy
//! continuous-batching scheduler keeps using `CacheEngineManager`
//! unchanged.
//!
//! The buffer-init code below mirrors `CacheEngine::initialize` exactly
//! (vLLM cache layout, x = 16/sizeof(dtype)).

use crate::config::PagedAttentionConfig;
use crate::metal::MetalDtype;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[cfg(target_os = "macos")]
use crate::live_pool_bytes::TrackedMetalBuffer;
#[cfg(target_os = "macos")]
use metal::Buffer;
use std::sync::RwLock;

#[cfg(target_os = "macos")]
fn pool_storage_options(device: &metal::Device, cpu_access: bool) -> metal::MTLResourceOptions {
    if cpu_access && device.has_unified_memory() {
        metal::MTLResourceOptions::StorageModeShared
    } else {
        metal::MTLResourceOptions::StorageModePrivate
    }
}

/// Convert a `MetalDtype` to the matching `BridgeDType` code understood by
/// `mlx_array_from_metal_buffer_view` and `mlx_array_alloc_cuda_kv_plane`.
/// Mirrors the enum in `crates/mlx-sys/src/common/mlx_common.h`:
/// - `FLOAT32 = 0`
/// - `FLOAT16 = 2`
/// - `BFLOAT16 = 3`
/// - `UINT8 = 5`
/// - `INT8 = 6`
///
/// Float32 is rejected here too — `LayerKVPool::new` already rejects it
/// at construction, but having this match defends against any future
/// caller that bypasses the pool.
fn bridge_dtype_code(dtype: MetalDtype) -> Result<i32, String> {
    Ok(match dtype {
        MetalDtype::Float16 => 2,
        MetalDtype::BFloat16 => 3,
        MetalDtype::Nvfp4 | MetalDtype::Fp8E4M3 | MetalDtype::Fp8E4M3Ue8m0 => 5,
        MetalDtype::Int8 => 6,
        MetalDtype::Float32 => {
            return Err(
                "bridge_dtype_code: Float32 cache dtype is not supported (no kernel \
                 instantiation)"
                    .to_string(),
            );
        }
    })
}

/// One physical block's host-side bytes for a single layer, as
/// `(keys, values)` in the pool's native packed K/V layouts (vLLM K
/// `[num_kv_heads, head_size/x, block_size, x]`, V
/// `[num_kv_heads, head_size, block_size]`). An int8 pool appends each
/// side's f32 `[num_kv_heads, block_size]` scale slot to that side's data
/// (Splash `PageStorage::layerSpans` order K, K scales, V, V scales), and a
/// page with an index plane appends its index slot to the value side.
pub type BlockLayerBytes = (Vec<u8>, Vec<u8>);

/// How a pool's pages are laid out (Splash `kv::Layout`). The default is
/// the vLLM page every paged-attention kernel reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageLayout {
    /// K and V rows token-major, `[num_kv_heads, block_size, head_size]`
    /// per block (Splash `splash_kv_key_element`, and
    /// `splash_kv_value_index` under `valuesTokenMajor`, which a
    /// `SelectedBlocks` layout requires). Else vLLM K
    /// `[num_kv_heads, head_size/x, block_size, x]`, V
    /// `[num_kv_heads, head_size, block_size]`.
    pub values_token_major: bool,
    /// K rows token-major `[num_kv_heads, block_size, head_size]` with V
    /// dimension-major `[num_kv_heads, head_size, block_size]` (the Splash
    /// dense page: `splash_kv_key_element`, `splash_kv_value_element`). An
    /// int8 page of 32 tokens only; never set with `values_token_major`,
    /// whose K is token-major already.
    pub keys_token_major: bool,
    /// Pooled index keys per block and layer, `[index_rows,
    /// index_dimension]` 2-byte elements of the pool's index dtype (Splash
    /// `Layout::indexDimension`, the index plane of
    /// `PageStorage::indexOffset`). 0: no index plane.
    pub index_rows: u32,
    pub index_dimension: u32,
}

impl PageLayout {
    /// Bytes of one block's index slot in one layer for a specific `index_dtype`
    /// (1 byte/elem for `Fp8E4M3` / `Fp8E4M3Ue8m0`, 2 bytes/elem for
    /// `BFloat16` / `Float16`).
    pub fn index_bytes_for(&self, index_dtype: MetalDtype) -> u64 {
        let elem_bytes = match index_dtype {
            MetalDtype::Fp8E4M3 | MetalDtype::Fp8E4M3Ue8m0 => 1u64,
            _ => 2u64,
        };
        u64::from(self.index_rows) * u64::from(self.index_dimension) * elem_bytes
    }

    /// Bytes of one block's index scale slot in one layer (`0` unless
    /// `index_dtype == MetalDtype::Fp8E4M3Ue8m0 && self.index_rows > 0`, where
    /// each index row holds `index_dimension / 128` UE8M0 scale bytes).
    pub fn index_scale_bytes_for(&self, index_dtype: MetalDtype) -> Result<u64, String> {
        if index_dtype == MetalDtype::Fp8E4M3Ue8m0 && self.index_rows > 0 {
            let row_scales = index_dtype.row_scale_bytes(self.index_dimension)?;
            u64::from(self.index_rows)
                .checked_mul(row_scales)
                .ok_or_else(|| {
                    format!(
                        "PageLayout::index_scale_bytes_for: {} x {row_scales} overflows u64",
                        self.index_rows
                    )
                })
        } else {
            Ok(0)
        }
    }

    /// Bytes of one block's index slot in one layer (default 2-byte BF16/F16).
    pub fn index_bytes(&self) -> u64 {
        self.index_bytes_for(MetalDtype::BFloat16)
    }

    /// The vLLM page every raw kernel and host blob reads.
    pub fn is_vllm(&self) -> bool {
        *self == PageLayout::default()
    }
}

/// One block's byte size in each plane of one layer. `scale` is 0 for a pool
/// without scale planes (Splash BF16 pages carry no scale bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneBytes {
    pub key: u64,
    pub value: u64,
    pub scale: u64,
    pub index: u64,
    pub index_scale: u64,
}

impl PlaneBytes {
    /// Host-transfer bytes per side: K then K scales; V, V scales, the index
    /// slot, then the index scale slot (Splash `PageStorage::layerSpans` order).
    pub fn blob(&self) -> (u64, u64) {
        (
            self.key + self.scale,
            self.value + self.scale + self.index + self.index_scale,
        )
    }

    fn of(&self, plane: Plane) -> u64 {
        match plane {
            Plane::Key => self.key,
            Plane::Value => self.value,
            Plane::KeyScale | Plane::ValueScale => self.scale,
            Plane::Index => self.index,
            Plane::IndexScale => self.index_scale,
        }
    }

    /// Bytes of one block in one layer, every plane included.
    pub fn total(&self) -> u64 {
        self.key + self.value + 2 * self.scale + self.index + self.index_scale
    }

    /// Where `plane`'s slot sits inside its side's blob.
    fn blob_offset(&self, plane: Plane) -> u64 {
        match plane {
            Plane::Key | Plane::Value => 0,
            Plane::KeyScale => self.key,
            Plane::ValueScale => self.value,
            Plane::Index => self.value + self.scale,
            Plane::IndexScale => self.value + self.scale + self.index,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plane {
    Key,
    KeyScale,
    Value,
    ValueScale,
    Index,
    IndexScale,
}

impl Plane {
    fn is_key_side(self) -> bool {
        matches!(self, Plane::Key | Plane::KeyScale)
    }
}

/// One layer's buffers. `scales` holds an int8 pool's f32
/// `[num_blocks, num_kv_heads, block_size]` key and value scale planes
/// (Splash `SPLASH_KV_KEY_SCALES` / `SPLASH_KV_VALUE_SCALES`); each plane is
/// its own buffer because an MLX buffer view has no byte offset.
#[cfg(target_os = "macos")]
#[derive(Clone)]
struct LayerPlanes {
    key: TrackedMetalBuffer,
    value: TrackedMetalBuffer,
    scales: Option<(TrackedMetalBuffer, TrackedMetalBuffer)>,
    /// `[num_blocks, index_rows, index_dimension]` pooled index keys of a
    /// [`PageLayout`] with an index plane, in the pool's index dtype.
    index: Option<TrackedMetalBuffer>,
    /// `[num_blocks, index_rows, index_dimension / 128]` UE8M0 index scale
    /// plane when `index_dtype == MetalDtype::Fp8E4M3Ue8m0`.
    index_scales: Option<TrackedMetalBuffer>,
}

#[cfg(target_os = "macos")]
impl LayerPlanes {
    /// Splash `PageStorage::layerSpans` order.
    fn planes(&self) -> impl Iterator<Item = (Plane, &TrackedMetalBuffer)> {
        let (key_scale, value_scale) = match &self.scales {
            Some((key, value)) => (Some(key), Some(value)),
            None => (None, None),
        };
        [
            (Plane::Key, Some(&self.key)),
            (Plane::KeyScale, key_scale),
            (Plane::Value, Some(&self.value)),
            (Plane::ValueScale, value_scale),
            (Plane::Index, self.index.as_ref()),
            (Plane::IndexScale, self.index_scales.as_ref()),
        ]
        .into_iter()
        .filter_map(|(plane, buffer)| buffer.map(|buffer| (plane, buffer)))
    }

    /// Zero every plane from block `from_blocks` on. Splash's KV extents
    /// are fresh zero-filled buffers: the in-place prefill attention runs PV
    /// over a visible block's never-written V slots with probability 0, and
    /// 0 x NaN would poison the row.
    fn zero_from(&self, blit: &metal::BlitCommandEncoder, bytes: &PlaneBytes, from_blocks: u32) {
        for (plane, buffer) in self.planes() {
            let offset = bytes
                .of(plane)
                .saturating_mul(u64::from(from_blocks))
                .min(buffer.length());
            let size = buffer.length() - offset;
            if size > 0 {
                blit.fill_buffer(buffer, offset, size, 0);
            }
        }
    }

    /// Zero every plane of `layers`, waiting for the blit.
    fn zero_all(
        state: &crate::metal::MetalState,
        layers: &[LayerPlanes],
        bytes: &PlaneBytes,
        context: &'static str,
    ) -> Result<(), String> {
        let command_buffer = state
            .command_queue
            .try_new_command_buffer()
            .ok_or_else(|| "Metal command queue returned no command buffer".to_string())?;
        let blit = command_buffer
            .try_new_blit_command_encoder()
            .ok_or_else(|| "Metal command buffer returned no blit encoder".to_string())?;
        for layer in layers {
            layer.zero_from(&blit, bytes, 0);
        }
        blit.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();
        crate::metal::command_buffer::observe(&command_buffer, context)
    }

    fn all_shared(&self) -> bool {
        self.planes()
            .all(|(_, buffer)| buffer.storage_mode() == metal::MTLStorageMode::Shared)
    }

    fn length(&self) -> u64 {
        self.planes().fold(0u64, |total, (_, buffer)| {
            total.saturating_add(buffer.length())
        })
    }

    /// Allocate every plane for `num_blocks` slots. `None` names the plane
    /// Metal could not back.
    fn allocate(
        device: &metal::Device,
        bytes: &PlaneBytes,
        num_blocks: u32,
        options: metal::MTLResourceOptions,
    ) -> Result<Self, String> {
        let size = |per_block: u64| {
            per_block.checked_mul(u64::from(num_blocks)).ok_or_else(|| {
                format!("{per_block} bytes per block x {num_blocks} blocks overflows u64")
            })
        };
        let allocate = |plane: Plane, per_block: u64| -> Result<TrackedMetalBuffer, String> {
            let buffer = device
                .try_new_buffer(size(per_block)?, options)
                .ok_or_else(|| format!("Metal returned a nil {plane:?} buffer"))?;
            Ok(TrackedMetalBuffer::new(buffer))
        };
        let scales = if bytes.scale > 0 {
            Some((
                allocate(Plane::KeyScale, bytes.scale)?,
                allocate(Plane::ValueScale, bytes.scale)?,
            ))
        } else {
            None
        };
        let index = if bytes.index > 0 {
            Some(allocate(Plane::Index, bytes.index)?)
        } else {
            None
        };
        let index_scales = if bytes.index_scale > 0 {
            Some(allocate(Plane::IndexScale, bytes.index_scale)?)
        } else {
            None
        };
        Ok(Self {
            key: allocate(Plane::Key, bytes.key)?,
            value: allocate(Plane::Value, bytes.value)?,
            scales,
            index,
            index_scales,
        })
    }
}

fn align_up_u64(n: u64, align: u64) -> u64 {
    if n == 0 || align <= 1 {
        return n;
    }
    let rem = n % align;
    if rem == 0 {
        n
    } else {
        n.saturating_add(align - rem)
    }
}

/// Backing storage for a single external CUDA KV plane:
/// - `Vmm`: CUDA Virtual Memory Management plane whose virtual address range is
///   reserved for `max_num_blocks` up front and grown/shrunk in-place with zero
///   D2D data copy.
/// - `Legacy`: `cudaMallocAsync`/`cudaMalloc` allocation outside MLX's
///   allocator (used for fixed-capacity pools where
///   `max_num_blocks == num_blocks`, or when VMM is unsupported, disabled via
///   `MLX_CUDA_KV_VMM=0`, or `max_plane_bytes < gran_min`).
#[cfg(not(target_os = "macos"))]
enum CudaPlaneStorage {
    Vmm {
        plane: *mut mlx_sys::mlx_cuda_vmm_plane,
        view: *mut mlx_sys::mlx_array,
    },
    Legacy {
        ptr: *mut mlx_sys::mlx_array,
    },
}

/// Owning handle to an external CUDA KV plane (`*mut mlx_sys::mlx_array`)
/// allocated outside MLX's allocator (either CUDA VMM or legacy
/// `mlx_array_alloc_cuda_kv_plane`).
#[cfg(not(target_os = "macos"))]
struct CudaPlaneArray {
    storage: CudaPlaneStorage,
    nbytes: u64,
}

// SAFETY: `mlx::core::array` manages its underlying `ArrayDesc` and
// `allocator::Data` with thread-safe `std::shared_ptr` refcounting, and
// `mlx_cuda_vmm_plane` synchronizes all internal state with a mutex. Each
// `CudaPlaneArray` owns a unique view handle (and VMM plane handle when
// VMM-backed) destroyed on Drop. Swaps and mutations are synchronized through
// `LayerKVPool`'s `RwLock<CudaPoolInner>` / `io_lock` and the C++ locks.
#[cfg(not(target_os = "macos"))]
unsafe impl Send for CudaPlaneArray {}
#[cfg(not(target_os = "macos"))]
unsafe impl Sync for CudaPlaneArray {}

#[cfg(not(target_os = "macos"))]
impl CudaPlaneArray {
    fn alloc_zero(
        shape: &[i64],
        dtype_code: i32,
        expected_nbytes: u64,
        plane: Plane,
    ) -> Result<Self, String> {
        Self::alloc_zero_from(shape, dtype_code, expected_nbytes, 0, plane)
    }

    /// Allocate a CUDA KV plane, using CUDA VMM when supported and
    /// `max_plane_bytes >= gran_min`, falling back cleanly to legacy
    /// `cudaMallocAsync` otherwise.
    fn alloc_maybe_vmm(
        shape: &[i64],
        dtype_code: i32,
        expected_nbytes: u64,
        max_plane_bytes: u64,
        plane: Plane,
    ) -> Result<Self, String> {
        // SAFETY: `mlx_cuda_kv_vmm_is_supported` and `mlx_cuda_kv_vmm_granularity`
        // are `noexcept` and handle CUDA context initialization internally.
        let vmm_supported = unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() };
        if vmm_supported {
            let gran_min = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
            if gran_min > 0
                && max_plane_bytes >= gran_min
                && let Ok(max_bytes_usize) = usize::try_from(max_plane_bytes)
            {
                let mut view: *mut mlx_sys::mlx_array = std::ptr::null_mut();
                // SAFETY: `shape` is a valid slice and `view` is a valid out-pointer;
                // returns null on failure without unwinding.
                let vmm_plane = unsafe {
                    mlx_sys::mlx_cuda_kv_vmm_plane_create(
                        shape.as_ptr(),
                        shape.len(),
                        dtype_code,
                        max_bytes_usize,
                        &mut view,
                    )
                };
                if !vmm_plane.is_null() && !view.is_null() {
                    // SAFETY: `view` is a valid owning `mlx_array*` just returned above.
                    let actual_nbytes = unsafe { mlx_sys::mlx_array_nbytes(view) } as u64;
                    if actual_nbytes != expected_nbytes {
                        unsafe {
                            mlx_sys::mlx_array_delete(view);
                            mlx_sys::mlx_cuda_kv_vmm_plane_destroy(vmm_plane);
                        }
                        return Err(format!(
                            "CUDA VMM allocated {actual_nbytes} bytes for {plane:?} plane, \
                             expected {expected_nbytes}"
                        ));
                    }
                    return Ok(Self {
                        storage: CudaPlaneStorage::Vmm {
                            plane: vmm_plane,
                            view,
                        },
                        nbytes: actual_nbytes,
                    });
                }
                if !view.is_null() {
                    unsafe { mlx_sys::mlx_array_delete(view) };
                }
                if !vmm_plane.is_null() {
                    unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_destroy(vmm_plane) };
                }
            }
        }
        Self::alloc_zero(shape, dtype_code, expected_nbytes, plane)
    }

    fn alloc_zero_from(
        shape: &[i64],
        dtype_code: i32,
        expected_nbytes: u64,
        zero_offset_bytes: u64,
        plane: Plane,
    ) -> Result<Self, String> {
        let zero_offset = usize::try_from(zero_offset_bytes).map_err(|_| {
            format!("CUDA {plane:?} plane zero offset {zero_offset_bytes} overflows usize")
        })?;
        // SAFETY: `shape` is a valid non-empty slice for the duration of the
        // call; `mlx_array_alloc_cuda_kv_plane_zero_from` returns null on
        // failure without unwinding across FFI.
        let ptr = unsafe {
            mlx_sys::mlx_array_alloc_cuda_kv_plane_zero_from(
                shape.as_ptr(),
                shape.len(),
                dtype_code,
                zero_offset,
            )
        };
        if ptr.is_null() {
            return Err(format!(
                "CUDA failed to allocate {plane:?} plane ({expected_nbytes} bytes, shape {shape:?})"
            ));
        }
        // SAFETY: `ptr` is a valid owning `mlx_array*` just returned above.
        let actual_nbytes = unsafe { mlx_sys::mlx_array_nbytes(ptr) } as u64;
        if actual_nbytes != expected_nbytes {
            // SAFETY: `ptr` is uniquely owned here; free before returning Err.
            unsafe { mlx_sys::mlx_array_delete(ptr) };
            return Err(format!(
                "CUDA allocated {actual_nbytes} bytes for {plane:?} plane, expected {expected_nbytes}"
            ));
        }
        Ok(Self {
            storage: CudaPlaneStorage::Legacy { ptr },
            nbytes: actual_nbytes,
        })
    }

    fn is_vmm(&self) -> bool {
        matches!(self.storage, CudaPlaneStorage::Vmm { .. })
    }

    /// Grow or shrink a VMM-backed plane in-place without copying existing
    /// blocks, swapping in the new view and immediately dropping the old view
    /// handle so deferred shrink unmaps run right away.
    fn resize_vmm_in_place(
        &mut self,
        new_shape: &[i64],
        dtype_code: i32,
        expected_nbytes: u64,
        preserved_bytes: u64,
        zero_new_bytes: bool,
        plane_kind: Plane,
    ) -> Result<u32, String> {
        let CudaPlaneStorage::Vmm { plane, view } = &mut self.storage else {
            return Err(format!("CUDA {plane_kind:?} plane is not VMM-backed"));
        };
        let preserved_usize = usize::try_from(preserved_bytes).map_err(|_| {
            format!("CUDA VMM {plane_kind:?} preserved_bytes {preserved_bytes} overflows usize")
        })?;
        let mut oom_retries: u32 = 0;
        // SAFETY: `*plane` is a valid VMM plane handle owned by `self` and
        // `new_shape` is a valid non-empty slice for the duration of the call.
        let new_view = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize_ex(
                *plane,
                new_shape.as_ptr(),
                new_shape.len(),
                dtype_code,
                preserved_usize,
                &mut oom_retries,
                zero_new_bytes,
            )
        };
        if new_view.is_null() {
            return Err(format!(
                "CUDA VMM failed to resize {plane_kind:?} plane ({expected_nbytes} bytes, \
                 shape {new_shape:?})"
            ));
        }
        // SAFETY: `new_view` is a valid owning `mlx_array*` just returned above.
        let actual_nbytes = unsafe { mlx_sys::mlx_array_nbytes(new_view) } as u64;
        if actual_nbytes != expected_nbytes {
            unsafe { mlx_sys::mlx_array_delete(new_view) };
            return Err(format!(
                "CUDA VMM resized {plane_kind:?} plane to {actual_nbytes} bytes, \
                 expected {expected_nbytes}"
            ));
        }
        let old_view = std::mem::replace(view, new_view);
        self.nbytes = actual_nbytes;
        if !old_view.is_null() {
            // SAFETY: `old_view` was uniquely owned by `self`; deleting it now
            // triggers its deleter to immediately unmap any shrink tail chunks
            // held only by the pool's prior view.
            unsafe { mlx_sys::mlx_array_delete(old_view) };
        }
        Ok(oom_retries)
    }

    fn length(&self) -> u64 {
        self.nbytes
    }

    /// Whether a CUDA VMM plane still holds at least one unpinned tail chunk
    /// beyond the `gran_min`-aligned mapping for `expected_bytes` (e.g. after a
    /// prior `cuMemUnmap` or pre-unmap alloc stream sync failed transiently).
    fn has_reclaimable_vmm_tail(&self, expected_bytes: u64) -> bool {
        let CudaPlaneStorage::Vmm { plane, .. } = self.storage else {
            return false;
        };
        // SAFETY: `plane` is a valid VMM plane handle owned by `self`, and
        // `mlx_cuda_kv_vmm_granularity` is a `noexcept` probe.
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() as u64 };
        if gran == 0 {
            return false;
        }
        let target_mapped = align_up_u64(expected_bytes, gran);
        // SAFETY: `plane` is a valid VMM plane handle owned by `self`.
        let mapped = unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) as u64 };
        if mapped <= target_mapped {
            return false;
        }
        // SAFETY: `plane` is a valid VMM plane handle owned by `self`.
        let cutoff =
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_reclaimable_cutoff_bytes(plane) as u64 };
        cutoff > 0 && cutoff >= target_mapped
    }

    fn resident_bytes(&self) -> u64 {
        match self.storage {
            CudaPlaneStorage::Vmm { plane, .. } => {
                // SAFETY: `plane` is a valid VMM plane handle owned by `self`.
                unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) as u64 }
            }
            CudaPlaneStorage::Legacy { .. } => self.nbytes,
        }
    }

    fn projected_grow_delta_bytes(&self, new_plane_bytes: u64, vmm_gran: u64) -> u64 {
        match self.storage {
            CudaPlaneStorage::Vmm { plane, .. } => {
                // SAFETY: `plane` is a valid VMM plane handle owned by `self`.
                let cur_mapped =
                    unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) as u64 };
                let target_mapped = if vmm_gran > 1 {
                    align_up_u64(new_plane_bytes, vmm_gran)
                } else {
                    new_plane_bytes
                };
                target_mapped.saturating_sub(cur_mapped)
            }
            CudaPlaneStorage::Legacy { .. } => new_plane_bytes.saturating_sub(self.nbytes),
        }
    }

    fn as_ptr(&self) -> *mut mlx_sys::mlx_array {
        match self.storage {
            CudaPlaneStorage::Vmm { view, .. } => view,
            CudaPlaneStorage::Legacy { ptr } => ptr,
        }
    }

    fn clone_raw(&self, context: &str) -> Result<*mut mlx_sys::mlx_array, String> {
        // SAFETY: `self.as_ptr()` is a valid non-null `mlx_array*` owned by `self`.
        // `mlx_array_clone_handle` returns a new owning handle sharing the same
        // `ArrayDesc` / `allocator::Data` refcount (no graph node).
        let cloned = unsafe { mlx_sys::mlx_array_clone_handle(self.as_ptr()) };
        if cloned.is_null() {
            return Err(format!("{context}: mlx_array_clone_handle returned null"));
        }
        Ok(cloned)
    }
}

#[cfg(not(target_os = "macos"))]
impl Drop for CudaPlaneArray {
    fn drop(&mut self) {
        match &mut self.storage {
            CudaPlaneStorage::Vmm { plane, view } => {
                // Drop the pool's view first so its deleter removes its
                // `active_view_bytes` entry before destroying the plane handle.
                if !view.is_null() {
                    // SAFETY: `*view` is uniquely owned by this `CudaPlaneArray`.
                    unsafe { mlx_sys::mlx_array_delete(*view) };
                    *view = std::ptr::null_mut();
                }
                if !plane.is_null() {
                    // SAFETY: `*plane` is uniquely owned by this `CudaPlaneArray`.
                    unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_destroy(*plane) };
                    *plane = std::ptr::null_mut();
                }
            }
            CudaPlaneStorage::Legacy { ptr } => {
                if !ptr.is_null() {
                    // SAFETY: `*ptr` is uniquely owned by this `CudaPlaneArray`.
                    unsafe { mlx_sys::mlx_array_delete(*ptr) };
                    *ptr = std::ptr::null_mut();
                }
            }
        }
    }
}

/// One layer's external CUDA KV planes, mirroring Metal's `LayerPlanes`.
#[cfg(not(target_os = "macos"))]
struct CudaLayerPlanes {
    key: CudaPlaneArray,
    value: CudaPlaneArray,
    scales: Option<(CudaPlaneArray, CudaPlaneArray)>,
    index: Option<CudaPlaneArray>,
    index_scales: Option<CudaPlaneArray>,
}

#[cfg(not(target_os = "macos"))]
impl CudaLayerPlanes {
    /// Splash `PageStorage::layerSpans` order.
    fn planes(&self) -> impl Iterator<Item = (Plane, &CudaPlaneArray)> {
        let (key_scale, value_scale) = match &self.scales {
            Some((key, value)) => (Some(key), Some(value)),
            None => (None, None),
        };
        [
            (Plane::Key, Some(&self.key)),
            (Plane::KeyScale, key_scale),
            (Plane::Value, Some(&self.value)),
            (Plane::ValueScale, value_scale),
            (Plane::Index, self.index.as_ref()),
            (Plane::IndexScale, self.index_scales.as_ref()),
        ]
        .into_iter()
        .filter_map(|(plane, arr)| arr.map(|arr| (plane, arr)))
    }

    fn length(&self) -> u64 {
        self.planes()
            .fold(0u64, |total, (_, arr)| total.saturating_add(arr.length()))
    }

    fn resident_bytes(&self) -> u64 {
        self.planes().fold(0u64, |total, (_, arr)| {
            total.saturating_add(arr.resident_bytes())
        })
    }

    fn all_vmm(&self) -> bool {
        self.planes().all(|(_, arr)| arr.is_vmm())
    }

    fn any_vmm(&self) -> bool {
        self.planes().any(|(_, arr)| arr.is_vmm())
    }

    fn plane_ref(&self, plane: Plane) -> Option<&CudaPlaneArray> {
        match plane {
            Plane::Key => Some(&self.key),
            Plane::Value => Some(&self.value),
            Plane::KeyScale => self.scales.as_ref().map(|(k, _)| k),
            Plane::ValueScale => self.scales.as_ref().map(|(_, v)| v),
            Plane::Index => self.index.as_ref(),
            Plane::IndexScale => self.index_scales.as_ref(),
        }
    }

    fn plane_mut(&mut self, plane: Plane) -> Option<&mut CudaPlaneArray> {
        match plane {
            Plane::Key => Some(&mut self.key),
            Plane::Value => Some(&mut self.value),
            Plane::KeyScale => self.scales.as_mut().map(|(k, _)| k),
            Plane::ValueScale => self.scales.as_mut().map(|(_, v)| v),
            Plane::Index => self.index.as_mut(),
            Plane::IndexScale => self.index_scales.as_mut(),
        }
    }

    fn present_planes(&self) -> Vec<Plane> {
        let mut out = Vec::with_capacity(6);
        out.push(Plane::Key);
        if self.scales.is_some() {
            out.push(Plane::KeyScale);
        }
        out.push(Plane::Value);
        if self.scales.is_some() {
            out.push(Plane::ValueScale);
        }
        if self.index.is_some() {
            out.push(Plane::Index);
        }
        if self.index_scales.is_some() {
            out.push(Plane::IndexScale);
        }
        out
    }

    fn plane_spec(
        config: &PagedAttentionConfig,
        cache_dtype: MetalDtype,
        layout: PageLayout,
        index_dtype: MetalDtype,
        bytes: &PlaneBytes,
        num_blocks: u32,
        plane: Plane,
    ) -> Result<(Vec<i64>, i32, u64), String> {
        let per_block = bytes.of(plane);
        let expected_bytes = per_block
            .checked_mul(u64::from(num_blocks))
            .ok_or_else(|| {
                format!("{per_block} bytes per block x {num_blocks} blocks overflows u64")
            })?;
        let (_, x) = LayerKVPool::cache_dtype_layout(cache_dtype)?;
        let nb = i64::from(num_blocks);
        let h = i64::from(config.num_kv_heads);
        let bs = i64::from(config.block_size);
        let d = i64::from(config.head_size);
        match plane {
            Plane::Key => {
                let shape = if cache_dtype == MetalDtype::Nvfp4 {
                    vec![nb, h, bs, d / 2]
                } else if layout.values_token_major || layout.keys_token_major {
                    vec![nb, h, bs, d]
                } else {
                    vec![nb, h, i64::from(config.head_size / x), bs, i64::from(x)]
                };
                Ok((shape, bridge_dtype_code(cache_dtype)?, expected_bytes))
            }
            Plane::Value => {
                let shape = if cache_dtype == MetalDtype::Nvfp4 {
                    vec![nb, h, bs, d / 2]
                } else if layout.values_token_major {
                    vec![nb, h, bs, d]
                } else {
                    vec![nb, h, d, bs]
                };
                Ok((shape, bridge_dtype_code(cache_dtype)?, expected_bytes))
            }
            Plane::KeyScale | Plane::ValueScale => {
                if cache_dtype == MetalDtype::Nvfp4 {
                    // Code 5 is `BridgeDType::UINT8` (one UE4M3 scale byte per 16 elems).
                    Ok((vec![nb, h, bs, d / 16], 5, expected_bytes))
                } else if cache_dtype == MetalDtype::Fp8E4M3Ue8m0 {
                    // Code 5 is `BridgeDType::UINT8` (one UE8M0 scale byte per 128 elems).
                    Ok((vec![nb, h, bs, d / 128], 5, expected_bytes))
                } else {
                    // Code 0 is `BridgeDType::FLOAT32`.
                    Ok((vec![nb, h, bs], 0, expected_bytes))
                }
            }
            Plane::Index => {
                let shape = vec![
                    nb,
                    i64::from(layout.index_rows),
                    i64::from(layout.index_dimension),
                ];
                Ok((shape, bridge_dtype_code(index_dtype)?, expected_bytes))
            }
            Plane::IndexScale => {
                let shape = vec![
                    nb,
                    i64::from(layout.index_rows),
                    i64::from(layout.index_dimension / 128),
                ];
                // Code 5 is `BridgeDType::UINT8` (one UE8M0 scale byte per 128 elems).
                Ok((shape, 5, expected_bytes))
            }
        }
    }

    /// Allocate all planes for `num_blocks`.
    ///
    /// CUDA VMM is only enabled for growable pools (`max_num_blocks > num_blocks`),
    /// where each plane whose max size meets `gran_min` reserves virtual address
    /// space up to `max_num_blocks`. Fixed-capacity pools
    /// (`max_num_blocks == num_blocks`) can never grow, so they allocate exact
    /// logical bytes via [`CudaPlaneArray::alloc_zero`] with zero VMM
    /// granularity rounding overhead.
    fn allocate_for_max(
        config: &PagedAttentionConfig,
        cache_dtype: MetalDtype,
        layout: PageLayout,
        index_dtype: MetalDtype,
        bytes: &PlaneBytes,
        num_blocks: u32,
        max_num_blocks: u32,
    ) -> Result<Self, String> {
        let max_size = |per_block: u64| {
            per_block
                .checked_mul(u64::from(max_num_blocks))
                .ok_or_else(|| {
                    format!(
                        "{per_block} bytes per block x {max_num_blocks} max blocks overflows u64"
                    )
                })
        };
        let growable = max_num_blocks > num_blocks;
        let alloc_plane = |plane: Plane| -> Result<CudaPlaneArray, String> {
            let (shape, dtype_code, expected) = Self::plane_spec(
                config,
                cache_dtype,
                layout,
                index_dtype,
                bytes,
                num_blocks,
                plane,
            )?;
            if growable {
                CudaPlaneArray::alloc_maybe_vmm(
                    &shape,
                    dtype_code,
                    expected,
                    max_size(bytes.of(plane))?,
                    plane,
                )
            } else {
                CudaPlaneArray::alloc_zero(&shape, dtype_code, expected, plane)
            }
        };
        let key = alloc_plane(Plane::Key)?;
        let value = alloc_plane(Plane::Value)?;
        let scales = if bytes.scale > 0 {
            Some((
                alloc_plane(Plane::KeyScale)?,
                alloc_plane(Plane::ValueScale)?,
            ))
        } else {
            None
        };
        let index = if bytes.index > 0 {
            Some(alloc_plane(Plane::Index)?)
        } else {
            None
        };
        let index_scales = if bytes.index_scale > 0 {
            Some(alloc_plane(Plane::IndexScale)?)
        } else {
            None
        };
        Ok(Self {
            key,
            value,
            scales,
            index,
            index_scales,
        })
    }

    fn allocate(
        config: &PagedAttentionConfig,
        cache_dtype: MetalDtype,
        layout: PageLayout,
        index_dtype: MetalDtype,
        bytes: &PlaneBytes,
        num_blocks: u32,
    ) -> Result<Self, String> {
        Self::allocate_with_zero_prefix(
            config,
            cache_dtype,
            layout,
            index_dtype,
            bytes,
            num_blocks,
            0,
        )
    }

    /// Allocate all planes for `num_blocks`, skipping `cudaMemsetAsync` on the
    /// prefix `[0 .. zero_prefix_blocks)` that the caller will immediately
    /// overwrite via D2D copy before exposing the replacement layer.
    fn allocate_with_zero_prefix(
        config: &PagedAttentionConfig,
        cache_dtype: MetalDtype,
        layout: PageLayout,
        index_dtype: MetalDtype,
        bytes: &PlaneBytes,
        num_blocks: u32,
        zero_prefix_blocks: u32,
    ) -> Result<Self, String> {
        let zero_prefix = zero_prefix_blocks.min(num_blocks);
        let zero_offset = |per_block: u64| {
            per_block
                .checked_mul(u64::from(zero_prefix))
                .ok_or_else(|| {
                    format!("{per_block} bytes per block x {zero_prefix} blocks overflows u64")
                })
        };
        let alloc_plane = |plane: Plane| -> Result<CudaPlaneArray, String> {
            let (shape, dtype_code, expected) = Self::plane_spec(
                config,
                cache_dtype,
                layout,
                index_dtype,
                bytes,
                num_blocks,
                plane,
            )?;
            CudaPlaneArray::alloc_zero_from(
                &shape,
                dtype_code,
                expected,
                zero_offset(bytes.of(plane))?,
                plane,
            )
        };

        let key = alloc_plane(Plane::Key)?;
        let value = alloc_plane(Plane::Value)?;
        let scales = if bytes.scale > 0 {
            Some((
                alloc_plane(Plane::KeyScale)?,
                alloc_plane(Plane::ValueScale)?,
            ))
        } else {
            None
        };
        let index = if bytes.index > 0 {
            Some(alloc_plane(Plane::Index)?)
        } else {
            None
        };
        let index_scales = if bytes.index_scale > 0 {
            Some(alloc_plane(Plane::IndexScale)?)
        } else {
            None
        };

        Ok(Self {
            key,
            value,
            scales,
            index,
            index_scales,
        })
    }
}

/// Ordered D2D copy step produced by [`plan_block_moves`] to execute arbitrary
/// simultaneous block moves (including overlapping chains, fan-outs, and
/// cycles) without corrupting unread source slots.
#[cfg(not(target_os = "macos"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MoveStep {
    Direct { from: u32, to: u32 },
    SaveToScratch { from: u32 },
    LoadFromScratch { to: u32 },
}

/// Plan simultaneous `(from, to)` block copies into an in-order sequence of
/// non-clobbering D2D copies, returning `(steps, needs_scratch)`.
#[cfg(not(target_os = "macos"))]
fn plan_block_moves(moves: &[(u32, u32)]) -> Result<(Vec<MoveStep>, bool), String> {
    use std::collections::{HashMap, HashSet};

    let mut seen_dsts = HashSet::with_capacity(moves.len());
    let mut to_to_from: HashMap<u32, u32> = HashMap::with_capacity(moves.len());
    for &(from, to) in moves {
        if !seen_dsts.insert(to) {
            return Err(format!(
                "LayerKVPool::move_blocks: duplicate destination block {to}"
            ));
        }
        if from != to {
            to_to_from.insert(to, from);
        }
    }
    if to_to_from.is_empty() {
        return Ok((Vec::new(), false));
    }

    let mut src_refcount: HashMap<u32, usize> = HashMap::with_capacity(to_to_from.len());
    for &from in to_to_from.values() {
        *src_refcount.entry(from).or_insert(0) += 1;
    }

    // Peel acyclic tails first: any move whose destination is not read by any
    // remaining move can execute directly in-place.
    let mut ready: Vec<u32> = to_to_from
        .keys()
        .copied()
        .filter(|to| src_refcount.get(to).copied().unwrap_or(0) == 0)
        .collect();
    let mut steps = Vec::with_capacity(to_to_from.len() + 4);
    while let Some(to) = ready.pop() {
        if let Some(from) = to_to_from.remove(&to) {
            steps.push(MoveStep::Direct { from, to });
            if let Some(count) = src_refcount.get_mut(&from) {
                *count = count.saturating_sub(1);
                if *count == 0 && to_to_from.contains_key(&from) {
                    ready.push(from);
                }
            }
        }
    }

    // Remaining edges form vertex-disjoint directed cycles (indeg == outdeg == 1).
    let needs_scratch = !to_to_from.is_empty();
    while let Some(start) = to_to_from.keys().next().copied() {
        steps.push(MoveStep::SaveToScratch { from: start });
        let mut curr = start;
        while let Some(prev) = to_to_from.remove(&curr) {
            if prev == start {
                steps.push(MoveStep::LoadFromScratch { to: curr });
                break;
            }
            steps.push(MoveStep::Direct {
                from: prev,
                to: curr,
            });
            curr = prev;
        }
    }

    Ok((steps, needs_scratch))
}

/// Borrowed native-layout bytes for one destination block, in layer order.
pub type BlockUpload<'a> = (u32, Vec<(&'a [u8], &'a [u8])>);

/// Maximum retained Metal staging allocation per pool, across both K and V
/// buffers. Zero off macOS: CUDA's batched KV copier (`mlx_cuda_kv_copy_d2h_batch`
/// / `mlx_cuda_kv_copy_h2d_batch`) uses a single process-shared bounded chunk
/// staging buffer (`<= 8 MiB` pinned host + `<= 8 MiB` device, `<= 16 MiB` total,
/// plus `<= 384 KiB` descriptors, released on `mlx_clear_cache()`), which is
/// covered by the runtime reserve rather than a per-pool staging allocation.
#[cfg(target_os = "macos")]
pub const RESTORE_STAGING_BYTES: u64 = 64 << 20;
#[cfg(not(target_os = "macos"))]
pub const RESTORE_STAGING_BYTES: u64 = 0;

/// Ceiling on what one `LayerKVPool::new_for_test` pool may allocate.
///
/// That constructor skips `config.validate()`, so nothing bounds the geometry
/// a test hands it. The largest pool any caller in this workspace builds is
/// 1 MiB (256 blocks x block_size 16 x 2 layers); this leaves three orders of
/// magnitude of headroom while still turning a typo'd `block_size` into an
/// `Err` instead of a silent multi-gigabyte allocation.
const TEST_POOL_MAX_BYTES: u64 = 256 << 20;

#[cfg(test)]
thread_local! {
    /// Layer at which `grow_to` fails on this thread, before allocating it.
    static GROW_FAIL_AT_LAYER: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };

    /// When true, `sync_cuda_kv_allocs` injects a failure on this thread
    /// (simulating a failed `cudaStreamSynchronize` on `cuda_alloc_stream`).
    #[cfg(not(target_os = "macos"))]
    static FAIL_CUDA_ALLOC_SYNC: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(any(test, all(feature = "test-hooks", target_os = "macos")))]
thread_local! {
    /// Layer at which `shrink_to` fails on this thread, before allocating it.
    static SHRINK_FAIL_AT_LAYER: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Optional test observer receiving `(live_plus_staged_bytes, batch_len)`
    /// right before each Metal / CUDA `grow_to` / `shrink_to` batch copy.
    static RESIZE_BATCH_OBSERVER: std::cell::RefCell<Option<Vec<(u64, usize)>>> =
        const { std::cell::RefCell::new(None) };

    /// Layer at which a Metal / CUDA `grow_to` / `shrink_to` allocation
    /// injects one transient OOM error (auto-cleared on trigger) to exercise
    /// mid-batch flush + single-layer retry recovery.
    static RESIZE_TRANSIENT_OOM_ONCE_AT_LAYER: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Peak total pool bytes reached when swapping changed layers one at a time in
/// ascending layer order.
///
/// For `grow_to` (`needs_replace[i] = old != target`), this is the exact peak
/// modeled by `pool_grow_reserved_bytes` (governor admission and headroom
/// probe): `new_total + pool_grow_reserved_bytes`. For `shrink_to`
/// (`needs_replace[i] = old > target`), every swapped layer strictly reduces
/// live bytes, so the peak is `initial_total + new_layer_bytes` whenever at
/// least one layer shrinks.
fn sequential_resize_peak_bytes(
    layer_bytes: &[u64],
    new_layer_bytes: u64,
    needs_replace: &[bool],
) -> u128 {
    debug_assert_eq!(layer_bytes.len(), needs_replace.len());
    let new_u128 = u128::from(new_layer_bytes);
    let mut live: u128 = layer_bytes.iter().map(|&b| u128::from(b)).sum();
    let mut peak = live;
    for (&old, &replace) in layer_bytes.iter().zip(needs_replace.iter()) {
        if !replace {
            continue;
        }
        let next = live + new_u128;
        if next > peak {
            peak = next;
        }
        live = next - u128::from(old);
    }
    peak
}

/// Partition changed layers (in ascending layer order) into sequential batches
/// whose simultaneous live bytes (`existing_layers + staged_replacements`)
/// never exceed [`sequential_resize_peak_bytes`].
///
/// Each batch commits its D2D copies and drops its replaced old layers before
/// the next batch allocates. Because `live` at the start of every batch equals
/// the single-layer sequential walk's `live` at that batch's first layer, at
/// least one layer always fits within `peak_budget`, guaranteeing forward
/// progress while still coalescing multiple layers per sync whenever headroom
/// within the admitted peak allows (e.g., O(log L) batches for 2x grows and
/// 2x shrinks, and only a few batches for large prefill jumps).
#[cfg(any(test, target_os = "macos"))]
fn plan_resize_batches(
    layer_bytes: &[u64],
    new_layer_bytes: u64,
    needs_replace: &[bool],
) -> Vec<Vec<usize>> {
    plan_resize_batches_with_cap(layer_bytes, new_layer_bytes, needs_replace, None)
}

fn plan_resize_batches_with_cap(
    layer_bytes: &[u64],
    new_layer_bytes: u64,
    needs_replace: &[bool],
    max_staged_bytes: Option<u128>,
) -> Vec<Vec<usize>> {
    debug_assert_eq!(layer_bytes.len(), needs_replace.len());
    let peak_budget = sequential_resize_peak_bytes(layer_bytes, new_layer_bytes, needs_replace);
    let new_u128 = u128::from(new_layer_bytes);
    let mut live: u128 = layer_bytes.iter().map(|&b| u128::from(b)).sum();
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut staged_bytes: u128 = 0;

    for (layer, &replace) in needs_replace.iter().enumerate() {
        if !replace {
            continue;
        }
        let next_staged = staged_bytes + new_u128;
        let over_peak = live + next_staged > peak_budget;
        let over_cap = max_staged_bytes.is_some_and(|cap| next_staged > cap);
        if !current.is_empty() && (over_peak || over_cap) {
            for &done_layer in &current {
                live = live + new_u128 - u128::from(layer_bytes[done_layer]);
            }
            batches.push(std::mem::take(&mut current));
            staged_bytes = 0;
        }
        current.push(layer);
        staged_bytes += new_u128;
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// Optional per-batch staged-byte cap for CUDA KV resizes.
///
/// On Windows WDDM unified-memory hosts (where the local carveout is small and
/// jumbo >64 MiB allocations trigger synchronous WDDM segment work), capping
/// simultaneous staged bytes to 256 MiB keeps small-layer pools coalesced while
/// ensuring large-layer grows (150-460 MiB/layer) commit and free each old
/// layer into the warm CUDA mempool immediately rather than staging 750-1370
/// MiB of new allocations up front.
#[cfg(not(target_os = "macos"))]
fn cuda_resize_batch_staged_cap() -> Option<u128> {
    #[cfg(target_os = "windows")]
    {
        Some(256u128 << 20)
    }
    #[cfg(not(target_os = "windows"))]
    {
        None
    }
}

/// RAII guard raising the default CUDA mempool's `ReleaseThreshold` for the
/// duration of `resize_cuda_layers`, then restoring the previous threshold on
/// drop (including early error or unwind) so idle VRAM is never hoarded.
#[cfg(not(target_os = "macos"))]
struct CudaResizeMempoolGuard(bool);

#[cfg(not(target_os = "macos"))]
impl CudaResizeMempoolGuard {
    fn enter() -> Self {
        // SAFETY: FFI helper is `noexcept` and internally synchronized.
        Self(unsafe { mlx_sys::mlx_cuda_kv_mempool_begin_resize() })
    }
}

#[cfg(not(target_os = "macos"))]
impl Drop for CudaResizeMempoolGuard {
    fn drop(&mut self) {
        if self.0 {
            self.0 = false;
            // SAFETY: paired 1:1 with `mlx_cuda_kv_mempool_begin_resize() == true`.
            unsafe { mlx_sys::mlx_cuda_kv_mempool_end_resize() };
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResizeOp {
    Grow,
    Shrink,
}

impl ResizeOp {
    fn name(self) -> &'static str {
        match self {
            Self::Grow => "LayerKVPool::grow_to",
            Self::Shrink => "LayerKVPool::shrink_to",
        }
    }

    #[cfg(any(test, all(feature = "test-hooks", target_os = "macos")))]
    fn injected_fail_layer(self) -> Option<usize> {
        match self {
            Self::Grow => {
                #[cfg(test)]
                {
                    GROW_FAIL_AT_LAYER.with(std::cell::Cell::get)
                }
                #[cfg(not(test))]
                {
                    None
                }
            }
            Self::Shrink => SHRINK_FAIL_AT_LAYER.with(std::cell::Cell::get),
        }
    }
}

/// Make `LayerKVPool::shrink_to` fail on this thread at `layer`, before
/// allocating it; `None` clears it.
#[cfg(all(feature = "test-hooks", target_os = "macos"))]
#[doc(hidden)]
pub fn set_shrink_fail_at_layer(layer: Option<usize>) {
    SHRINK_FAIL_AT_LAYER.with(|cell| cell.set(layer));
}

/// Shared per-layer GPU KV-cache buffer pool (Metal on macOS, external CUDA
/// device planes on CUDA hosts).
pub struct LayerKVPool {
    restore_identity: std::sync::Arc<()>,
    config: PagedAttentionConfig,

    /// Hard ceiling on the block count this pool can reach, fixed at
    /// construction. [`Self::new`] allocates for `num_blocks` immediately and
    /// permits [`Self::grow_to`] up to `max_num_blocks`. When the two are
    /// equal the pool is not growable and behaves exactly like the original
    /// fixed-size pool.
    max_num_blocks: u32,

    /// Element dtype of the on-GPU K/V cache. Threaded through to
    /// `reshape_and_cache` (write side) and `paged_attention` (gather side)
    /// so the kernel-name lookup picks the matching `(io_t, cache_t)`
    /// instantiation. Acceptable values:
    ///
    /// - `Float16` — half-precision storage.
    /// - `BFloat16` — bfloat16 storage. **Required** for BF16 models; the
    ///   gather path must not be hard-coded to `Float16`, which would
    ///   silently reinterpret BF16 cache bytes through the `(half, half)`
    ///   paged-attention kernel.
    /// - `Int8` — Splash `kv::Format::Int8`: int8 rows plus f32 scale planes.
    ///
    /// `Float32` is rejected at construction: no kernel stores an f32 cache.
    cache_dtype: MetalDtype,

    /// Page order and index plane, fixed at construction.
    layout: PageLayout,

    /// Element dtype of the index plane: `BFloat16` or `Float16`.
    index_dtype: MetalDtype,

    /// Bumped by every [`Self::grow_to`] or [`Self::shrink_to`] that swapped a layer. Consumers that cache
    /// per-layer MLX array views ([`Self::key_cache_array_raw`] /
    /// [`Self::value_cache_array_raw`]) compare against this to detect that
    /// the buffers their views wrap were swapped out and must be rebuilt.
    generation: AtomicU64,

    /// Whether CUDA VMM `grow_to` zero-initializes newly mapped tail pages via
    /// `cudaMemsetAsync` (default `true` for conservative callers / tests).
    /// Families whose CUDA paged readers strictly predicate every access on
    /// written token/block bounds may opt out via [`Self::set_zero_on_vmm_grow`]
    /// to eliminate the multi-hundred-millisecond WDDM memset sync on grow.
    zero_on_vmm_grow: AtomicBool,

    /// The swappable half of the pool, behind one lock so [`Self::grow_to`]
    /// can swap layers through `&self`.
    #[cfg(target_os = "macos")]
    inner: RwLock<PoolInner>,

    /// Serializes host transfers. The private fallback retains staging only
    /// after GPU completion; a block over the bound uses a temporary pair.
    #[cfg(target_os = "macos")]
    restore_staging: std::sync::Mutex<Option<(Buffer, Buffer)>>,

    /// The pool's own residency set, for the families that hold their KV
    /// wired between commands ([`Self::hold_resident`]).
    #[cfg(target_os = "macos")]
    residency: std::sync::OnceLock<std::sync::Arc<crate::residency::PoolResidency>>,

    /// The swappable half of the CUDA pool, behind one lock so `grow_to`,
    /// `shrink_to`, and `move_blocks` can swap/mutate layers through `&self`.
    #[cfg(not(target_os = "macos"))]
    inner: RwLock<CudaPoolInner>,

    /// Serializes host-to-device and device-to-host transfers on CUDA.
    #[cfg(not(target_os = "macos"))]
    io_lock: std::sync::Mutex<()>,
}

/// The swappable half of a [`LayerKVPool`]: the per-layer Metal buffers and
/// the block count every layer holds (a layer's buffer may be larger after a
/// grow that failed part way). `grow_to` replaces a layer's pair, never a
/// buffer's bytes in place, so a reader holding a cloned [`TrackedMetalBuffer`]
/// or MLX cache view keeps a consistent older buffer whose bytes remain
/// accounted in [`crate::live_kv_pool_bytes`] until its final release.
#[cfg(target_os = "macos")]
struct PoolInner {
    /// Indexed by `layer_idx`.
    layers: Vec<LayerPlanes>,
    /// Number of physical block slots the current buffers were sized for.
    num_blocks: u32,
    /// Diagnostic breakdown from the most recent `grow_to`:
    /// `(batches, alloc_ms, copy_ms, sync_ms, oom_retries)`.
    last_grow_stats: (u32, f64, f64, f64, u64),
}

#[cfg(target_os = "macos")]
impl PoolInner {
    fn new(layers: Vec<LayerPlanes>, num_blocks: u32) -> Self {
        Self {
            layers,
            num_blocks,
            last_grow_stats: (0, 0.0, 0.0, 0.0, 0),
        }
    }

    #[cfg(test)]
    fn tracked_live_bytes(&self) -> u64 {
        self.layers.iter().fold(0u64, |total, layer| {
            layer.planes().fold(total, |acc, (_, buf)| {
                acc.saturating_add(buf.tracked_bytes())
            })
        })
    }
}

/// The swappable half of a CUDA [`LayerKVPool`], mirroring [`PoolInner`].
///
/// Both CUDA VMM planes (`mlx_cuda_kv_vmm_live_bytes()`) and legacy CUDA planes
/// (`mlx_cuda_kv_legacy_live_bytes()`) are accounted directly in C++ at the
/// allocation / final-deleter boundary so retained external views stay counted
/// across resize and pool drop with zero duplicate Rust `KvPoolBytesGuard`.
#[cfg(not(target_os = "macos"))]
struct CudaPoolInner {
    /// Indexed by `layer_idx`.
    layers: Vec<CudaLayerPlanes>,
    /// Number of physical block slots the current planes were sized for.
    num_blocks: u32,
    /// True when one or more layers may hold unzeroed or unconfirmed tail
    /// bytes above `num_blocks` (after a partial `shrink_to` failure or a
    /// `grow_to` whose final allocation-stream sync failed), requiring any
    /// subsequent `grow_to` to re-zero `[num_blocks .. new_num_blocks)` and
    /// confirm the allocation sync before publishing `new_num_blocks`.
    dirty_tail_after_shrink: bool,
    /// Diagnostic breakdown from the most recent `grow_to`:
    /// `(batches, alloc_ms, copy_ms, sync_ms, oom_retries)`.
    last_grow_stats: (u32, f64, f64, f64, u64),
}

#[cfg(not(target_os = "macos"))]
impl CudaPoolInner {
    fn new(layers: Vec<CudaLayerPlanes>, num_blocks: u32) -> Self {
        Self {
            layers,
            num_blocks,
            dirty_tail_after_shrink: false,
            last_grow_stats: (0, 0.0, 0.0, 0.0, 0),
        }
    }
}

impl LayerKVPool {
    /// Read-lock the swappable pool state. Poisoning is recovered rather
    /// than propagated, matching `cold_cache`: the lock's only writer
    /// (`grow_to`) performs no panicking operation while holding it, so a
    /// poisoned lock still holds a complete, consistent generation.
    #[cfg(target_os = "macos")]
    fn inner_read(&self) -> std::sync::RwLockReadGuard<'_, PoolInner> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Write-lock the swappable pool state. See [`Self::inner_read`] for the
    /// poisoning policy.
    #[cfg(target_os = "macos")]
    fn inner_write(&self) -> std::sync::RwLockWriteGuard<'_, PoolInner> {
        self.inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Configure whether CUDA VMM `grow_to` zero-initializes newly mapped tail
    /// pages (default `true`). No-op on Metal.
    pub fn set_zero_on_vmm_grow(&self, zero: bool) {
        self.zero_on_vmm_grow.store(zero, Ordering::Relaxed);
    }

    /// Whether CUDA VMM `grow_to` zero-initializes newly mapped tail pages.
    pub fn zero_on_vmm_grow(&self) -> bool {
        self.zero_on_vmm_grow.load(Ordering::Relaxed)
    }

    /// Maximum physical chunk size in bytes mapped by a single CUDA VMM
    /// handle (`kVmmMaxChunkBytes`), or `0` on Metal / non-CUDA builds.
    pub fn vmm_max_chunk_bytes() -> u64 {
        #[cfg(not(target_os = "macos"))]
        {
            // SAFETY: `mlx_cuda_kv_vmm_max_chunk_bytes` is `noexcept`.
            unsafe { mlx_sys::mlx_cuda_kv_vmm_max_chunk_bytes() as u64 }
        }
        #[cfg(target_os = "macos")]
        {
            0
        }
    }

    /// Diagnostic breakdown from the most recent [`Self::grow_to`]:
    /// `(batches, alloc_ms, copy_ms, sync_ms, oom_retries)`.
    /// Returns all zeros before any grow has executed.
    pub fn last_grow_stats(&self) -> (u32, f64, f64, f64, u64) {
        self.inner_read().last_grow_stats
    }

    #[cfg(not(target_os = "macos"))]
    fn inner_read(&self) -> std::sync::RwLockReadGuard<'_, CudaPoolInner> {
        self.inner
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[cfg(not(target_os = "macos"))]
    fn inner_write(&self) -> std::sync::RwLockWriteGuard<'_, CudaPoolInner> {
        self.inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// `(element_size_bytes, x)` of a `cache_dtype` pool:
    ///
    /// - `Float16` / `BFloat16` — 2-byte cache, x = 8
    /// - `Int8` — 1-byte int8 cache plus f32 scale planes, x = 16
    ///
    /// `Float32` is rejected: allocating under the wrong size assumption
    /// would corrupt the cache or write OOB on the GPU.
    fn cache_dtype_layout(cache_dtype: MetalDtype) -> Result<(u64, u32), String> {
        match cache_dtype {
            MetalDtype::Float16 | MetalDtype::BFloat16 => Ok((2u64, 8u32)),
            MetalDtype::Int8 => Ok((1u64, 16u32)),
            MetalDtype::Nvfp4 | MetalDtype::Fp8E4M3Ue8m0 => {
                #[cfg(not(target_os = "macos"))]
                {
                    Ok((1u64, 16u32))
                }
                #[cfg(target_os = "macos")]
                {
                    Err(format!(
                        "LayerKVPool: {cache_dtype:?} cache_dtype is only supported on CUDA"
                    ))
                }
            }
            MetalDtype::Fp8E4M3 => Err(
                "LayerKVPool: Fp8E4M3 is only supported as an index_dtype, not a KV cache_dtype"
                    .to_string(),
            ),
            MetalDtype::Float32 => Err(
                "LayerKVPool: Float32 cache_dtype is not supported (kernels only instantiate \
                 (half, half), (bfloat16_t, bfloat16_t) and int8 (bfloat16_t, char) pairs)"
                    .to_string(),
            ),
        }
    }

    /// Bytes one physical block occupies in each plane of one layer.
    ///
    /// - K block: `[num_kv_heads, head_size/x, block_size, x]` elements (or
    ///   `[num_kv_heads, block_size, head_size/2]` uint8 for NVFP4 VT).
    /// - V block: `[num_kv_heads, head_size, block_size]` elements (or
    ///   `[num_kv_heads, block_size, head_size/2]` uint8 for NVFP4 VT).
    /// - scale block: `[num_kv_heads, block_size]` f32 (int8) or
    ///   `[num_kv_heads, block_size, head_size/16]` uint8 (nvfp4).
    /// - index block: `[index_rows, index_dimension]` in `index_dtype`.
    ///
    /// Buffer allocation, blit addressing, slot checks and host transfers all
    /// read their sizes off this one table.
    fn plane_bytes(&self) -> Result<PlaneBytes, String> {
        Self::plane_bytes_for(
            &self.config,
            self.cache_dtype,
            self.layout,
            self.index_dtype,
        )
    }

    /// Host-transfer bytes of one block in one layer, `(key, value)`, each
    /// side's scale slot included: the length of each half of a
    /// [`BlockLayerBytes`].
    pub fn block_blob_bytes(&self) -> Result<(u64, u64), String> {
        Self::plane_bytes_for(
            &self.config,
            self.cache_dtype,
            self.layout,
            self.index_dtype,
        )
        .map(|bytes| bytes.blob())
    }

    /// Bytes one physical block occupies over every layer and plane, the
    /// index plane included.
    pub fn bytes_per_block(&self) -> Result<u64, String> {
        let bytes = Self::plane_bytes_for(
            &self.config,
            self.cache_dtype,
            self.layout,
            self.index_dtype,
        )?;
        bytes
            .total()
            .checked_mul(u64::from(self.config.num_layers))
            .ok_or_else(|| "LayerKVPool: block size overflows u64".to_string())
    }

    /// Returns `true` when every layer buffer in this pool is backed by
    /// CPU-accessible `MTLStorageMode::Shared` unified memory (macOS), so a
    /// background thread can copy pinned blocks via
    /// [`Self::read_block_all_layers_into`] without Metal command-buffer blits.
    pub fn is_all_shared(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            let inner = self.inner_read();
            !inner.layers.is_empty() && inner.layers.iter().all(LayerPlanes::all_shared)
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// The pool's page layout.
    pub fn layout(&self) -> PageLayout {
        self.layout
    }

    /// Element dtype of the pool's index plane.
    pub fn index_dtype(&self) -> MetalDtype {
        self.index_dtype
    }

    /// An index plane holds bf16, f16, fp8_e4m3, or (on CUDA) fp8_e4m3_ue8m0
    /// elements ([`PageLayout::index_bytes_for`]).
    fn check_index_dtype(index_dtype: MetalDtype) -> Result<(), String> {
        match index_dtype {
            MetalDtype::BFloat16 | MetalDtype::Float16 | MetalDtype::Fp8E4M3 => Ok(()),
            #[cfg(not(target_os = "macos"))]
            MetalDtype::Fp8E4M3Ue8m0 => Ok(()),
            other => Err(format!(
                "LayerKVPool::new: a {other:?} index plane is not supported (bf16, f16, fp8_e4m3{})",
                if cfg!(target_os = "macos") {
                    ""
                } else {
                    ", or fp8_e4m3_ue8m0"
                }
            )),
        }
    }

    /// Refuse an entry point that reads or writes the vLLM page as host
    /// bytes or through the raw kernels: a token-major or indexed page has
    /// neither (Splash `SlotFormat` version 1 carries such a page).
    fn require_vllm_page(&self, context: &str) -> Result<(), String> {
        if !self.layout.is_vllm() {
            return Err(format!(
                "{context}: a {:?} page has no host blob or raw kernel",
                self.layout
            ));
        }
        Ok(())
    }

    /// [`Self::plane_bytes`] for a config that is not a pool yet.
    ///
    /// Every product is checked: [`Self::new_for_test`] skips
    /// `config.validate()`, so an unchecked product could wrap.
    fn plane_bytes_for(
        config: &PagedAttentionConfig,
        cache_dtype: MetalDtype,
        layout: PageLayout,
        index_dtype: MetalDtype,
    ) -> Result<PlaneBytes, String> {
        Self::check_index_dtype(index_dtype)?;
        let (element_size, x) = Self::cache_dtype_layout(cache_dtype)?;
        let x = x as u64;
        let block_size = config.block_size as u64;
        let num_kv_heads = config.num_kv_heads as u64;
        let head_size = config.head_size as u64;
        let overflow = || {
            format!(
                "LayerKVPool: block geometry overflows u64 (num_kv_heads {num_kv_heads}, \
                 head_size {head_size}, block_size {block_size}, x {x}, element_size \
                 {element_size})"
            )
        };
        let index_scale = layout.index_scale_bytes_for(index_dtype)?;
        if matches!(cache_dtype, MetalDtype::Nvfp4 | MetalDtype::Fp8E4M3Ue8m0) {
            if cfg!(target_os = "macos") {
                return Err(format!(
                    "LayerKVPool: {cache_dtype:?} cache_dtype is only supported on CUDA"
                ));
            }
            if !layout.values_token_major {
                return Err(format!(
                    "LayerKVPool: {cache_dtype:?} cache_dtype requires values_token_major layout"
                ));
            }
            let row_data = cache_dtype.row_data_bytes(config.head_size)?;
            let row_scale = cache_dtype.row_scale_bytes(config.head_size)?;
            let key = num_kv_heads
                .checked_mul(block_size)
                .and_then(|v| v.checked_mul(row_data))
                .ok_or_else(overflow)?;
            let value = key;
            let scale = num_kv_heads
                .checked_mul(block_size)
                .and_then(|v| v.checked_mul(row_scale))
                .ok_or_else(overflow)?;
            return Ok(PlaneBytes {
                key,
                value,
                scale,
                index: layout.index_bytes_for(index_dtype),
                index_scale,
            });
        }
        let key = num_kv_heads
            .checked_mul(head_size / x)
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(x))
            .and_then(|v| v.checked_mul(element_size))
            .ok_or_else(overflow)?;
        let value = num_kv_heads
            .checked_mul(head_size)
            .and_then(|v| v.checked_mul(block_size))
            .and_then(|v| v.checked_mul(element_size))
            .ok_or_else(overflow)?;
        let scale_bytes = cache_dtype.row_scale_bytes(config.head_size)?;
        let scale = num_kv_heads
            .checked_mul(block_size)
            .and_then(|v| v.checked_mul(scale_bytes))
            .ok_or_else(overflow)?;
        Ok(PlaneBytes {
            key,
            value,
            scale,
            index: layout.index_bytes_for(index_dtype),
            index_scale,
        })
    }

    /// The end offset (exclusive) of physical block `block_id`'s slot in a
    /// per-layer buffer laid out as `num_blocks` consecutive `block_bytes`
    /// slots. `None` on overflow.
    fn block_slot_end(block_id: u32, block_bytes: u64) -> Option<u64> {
        (block_id as u64)
            .checked_mul(block_bytes)?
            .checked_add(block_bytes)
    }

    /// Reject a transfer whose block slot does not fit inside a layer's real
    /// `MTLBuffer`, before any blit is encoded.
    ///
    /// `block_id < num_blocks` is not this check. That one says the id is a
    /// legal *index*; this one says the *buffer* is actually big enough to
    /// hold the slot that index names. [`Self::new`] sizes every buffer for
    /// `num_blocks` slots so the two agree and this never fires — but a
    /// `Buffer` is only a retained handle, and a pool can hold buffers `new`
    /// did not size.
    ///
    /// Metal will not report the mistake. An out-of-range blit was measured on
    /// this machine finishing with status `Completed` and a nil error, so
    /// `command_buffer::observe` is structurally blind to it (that module's
    /// own docs say so). Under `MTL_DEBUG_LAYER=1` the same blit instead
    /// aborts the process from
    /// `-[MTLDebugBlitCommandEncoder copyFromBuffer:…]`. Silent corruption on
    /// one machine and a crash on another is the worst pair of outcomes to
    /// choose between, so the range is checked here in ordinary Rust.
    #[cfg(target_os = "macos")]
    fn check_slot_fits_layer(
        context: &str,
        layer_idx: usize,
        layer: &LayerPlanes,
        block_id: u32,
        bytes: &PlaneBytes,
    ) -> Result<(), String> {
        for (plane, buffer) in layer.planes() {
            let block_bytes = bytes.of(plane);
            let slot_end = Self::block_slot_end(block_id, block_bytes).ok_or_else(|| {
                format!(
                    "{context}: layer {layer_idx} {plane:?} slot for block {block_id} overflows \
                     u64 ({block_bytes} bytes per block)"
                )
            })?;
            let allocated = buffer.length();
            if slot_end > allocated {
                return Err(format!(
                    "{context}: layer {layer_idx} {plane:?} buffer is {allocated} bytes but block \
                     {block_id} occupies bytes {}..{slot_end} ({block_bytes} bytes per block). \
                     The pool's buffers were not allocated for this geometry; blitting anyway \
                     reads or writes past the end of the buffer.",
                    slot_end - block_bytes
                ));
            }
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn check_slot_fits(
        &self,
        context: &str,
        layer_idx: usize,
        block_id: u32,
        bytes: &PlaneBytes,
    ) -> Result<(), String> {
        let layer = {
            let inner = self.inner_read();
            inner.layers.get(layer_idx).cloned().ok_or_else(|| {
                format!(
                    "{context}: layer_idx {layer_idx} out of range (num_layers = {})",
                    inner.layers.len()
                )
            })?
        };
        Self::check_slot_fits_layer(context, layer_idx, &layer, block_id, bytes)
    }

    /// [`Self::check_slot_fits`] for every layer, for the whole-block entry
    /// points. Checks all of them, not just layer 0 — the layers are separate
    /// allocations and only one of them has to be short.
    #[cfg(target_os = "macos")]
    fn check_slot_fits_all_layers(
        &self,
        context: &str,
        block_id: u32,
        bytes: &PlaneBytes,
    ) -> Result<(), String> {
        let num_layers = self.inner_read().layers.len();
        for layer_idx in 0..num_layers {
            self.check_slot_fits(context, layer_idx, block_id, bytes)?;
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    fn check_slot_fits_cuda_layer(
        context: &str,
        layer_idx: usize,
        layer: &CudaLayerPlanes,
        block_id: u32,
        bytes: &PlaneBytes,
    ) -> Result<(), String> {
        for (plane, arr) in layer.planes() {
            let block_bytes = bytes.of(plane);
            let slot_end = Self::block_slot_end(block_id, block_bytes).ok_or_else(|| {
                format!(
                    "{context}: layer {layer_idx} {plane:?} slot for block {block_id} overflows \
                     u64 ({block_bytes} bytes per block)"
                )
            })?;
            let allocated = arr.length();
            if slot_end > allocated {
                return Err(format!(
                    "{context}: layer {layer_idx} {plane:?} buffer is {allocated} bytes but block \
                     {block_id} occupies bytes {}..{slot_end} ({block_bytes} bytes per block).",
                    slot_end - block_bytes
                ));
            }
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    fn ensure_cuda_available() -> Result<(), String> {
        // SAFETY: `mlx_cuda_is_available` catches C++ exceptions internally.
        if !unsafe { mlx_sys::mlx_cuda_is_available() } {
            return Err("CUDA is unavailable".to_string());
        }
        Ok(())
    }

    /// Synchronize any pending async KV plane zero-initializations queued by
    /// `mlx_array_alloc_cuda_kv_plane` in one barrier (zero new FFI symbols:
    /// `mlx_cuda_kv_copy_d2d_batch(..., 0)` flushes `cuda_alloc_stream`).
    #[cfg(not(target_os = "macos"))]
    fn sync_cuda_kv_allocs(context: &str) -> Result<(), String> {
        #[cfg(test)]
        if FAIL_CUDA_ALLOC_SYNC.with(std::cell::Cell::get) {
            return Err(format!(
                "{context}: injected CUDA KV allocation sync failure"
            ));
        }
        // SAFETY: `count == 0` dereferences none of the pointer arguments and
        // synchronizes `cuda_alloc_stream` iff async KV plane zero-inits are pending.
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_d2d_batch(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
            )
        };
        if !ok {
            return Err(format!("{context}: CUDA KV allocation sync failed"));
        }
        Ok(())
    }

    /// Allocate one (K, V) `metal::Buffer` pair per layer.
    ///
    /// Unified-memory devices use shared storage so completed SSD capture and
    /// restore transfers can access the pool directly on the CPU. Other devices
    /// retain private storage and GPU staging. `MLX_PAGED_CPU_TRANSFER=0` selects
    /// the private fallback for comparison; it is read once per process.
    ///
    /// Buffer shapes mirror `CacheEngine::initialize` exactly (vLLM
    /// convention):
    /// - Key cache:   `[num_blocks, num_kv_heads, head_size/x, block_size, x]`
    /// - Value cache: `[num_blocks, num_kv_heads, head_size, block_size]`
    ///
    /// where `x = 16 / sizeof(dtype)` (8 for FP16/BF16, 16 for Int8).
    ///
    /// `cache_dtype` selects the on-GPU storage element type: `Float16`,
    /// `BFloat16` or `Int8`. `Float32` is rejected.
    ///
    /// The pool is allocated for `num_blocks` block slots immediately.
    /// `max_num_blocks` (must be `>= num_blocks`) is the ceiling
    /// [`Self::grow_to`] may later raise the pool to. When
    /// `max_num_blocks == num_blocks` the pool is not growable and behavior
    /// is byte-identical to the original fixed-size pool.
    ///
    /// Returns `Err` for invalid configurations:
    /// - `num_blocks == 0`
    /// - `max_num_blocks < num_blocks`
    /// - `config.num_layers == 0`
    /// - `config.validate()` fails
    /// - `cache_dtype` is `Float32`
    /// - allocator-side block size disagreement (caller validates that
    ///   separately)
    pub fn new(
        config: PagedAttentionConfig,
        num_blocks: u32,
        max_num_blocks: u32,
        cache_dtype: MetalDtype,
    ) -> Result<Self, String> {
        Self::new_with_layout(
            config,
            num_blocks,
            max_num_blocks,
            cache_dtype,
            PageLayout::default(),
        )
    }

    /// [`Self::new`] with `layout`'s page order and a bf16 index plane. Only
    /// the `PagedKVWrite` store and the readers that know the layout touch
    /// such a pool; host transfers and the raw kernels refuse it.
    pub fn new_with_layout(
        config: PagedAttentionConfig,
        num_blocks: u32,
        max_num_blocks: u32,
        cache_dtype: MetalDtype,
        layout: PageLayout,
    ) -> Result<Self, String> {
        Self::new_with_index_dtype(
            config,
            num_blocks,
            max_num_blocks,
            cache_dtype,
            layout,
            MetalDtype::BFloat16,
        )
    }

    /// [`Self::new_with_layout`] with an `index_dtype` index plane
    /// (`BFloat16` or `Float16`).
    pub fn new_with_index_dtype(
        config: PagedAttentionConfig,
        num_blocks: u32,
        max_num_blocks: u32,
        cache_dtype: MetalDtype,
        layout: PageLayout,
        index_dtype: MetalDtype,
    ) -> Result<Self, String> {
        static CPU_ACCESS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let cpu_access = *CPU_ACCESS
            .get_or_init(|| std::env::var("MLX_PAGED_CPU_TRANSFER").as_deref() != Ok("0"));
        Self::new_inner_with_layout(
            config,
            num_blocks,
            max_num_blocks,
            cache_dtype,
            layout,
            index_dtype,
            cpu_access,
        )
    }

    /// Exercise the GPU-staging fallback, including command failure injection.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn new_private_for_test(
        config: PagedAttentionConfig,
        num_blocks: u32,
        max_num_blocks: u32,
        cache_dtype: MetalDtype,
    ) -> Result<Self, String> {
        Self::new_inner(config, num_blocks, max_num_blocks, cache_dtype, false)
    }

    #[cfg(all(test, target_os = "macos"))]
    fn new_inner(
        config: PagedAttentionConfig,
        num_blocks: u32,
        max_num_blocks: u32,
        cache_dtype: MetalDtype,
        cpu_access: bool,
    ) -> Result<Self, String> {
        Self::new_inner_with_layout(
            config,
            num_blocks,
            max_num_blocks,
            cache_dtype,
            PageLayout::default(),
            MetalDtype::BFloat16,
            cpu_access,
        )
    }

    fn new_inner_with_layout(
        config: PagedAttentionConfig,
        num_blocks: u32,
        max_num_blocks: u32,
        cache_dtype: MetalDtype,
        layout: PageLayout,
        index_dtype: MetalDtype,
        _cpu_access: bool,
    ) -> Result<Self, String> {
        config.validate()?;
        Self::check_index_dtype(index_dtype)?;
        if num_blocks == 0 {
            return Err("LayerKVPool::new: num_blocks must be > 0".to_string());
        }
        if max_num_blocks < num_blocks {
            return Err(format!(
                "LayerKVPool::new: max_num_blocks ({max_num_blocks}) must be >= num_blocks \
                 ({num_blocks})"
            ));
        }
        if config.num_layers == 0 {
            return Err("LayerKVPool::new: config.num_layers must be > 0".to_string());
        }
        if (layout.index_rows == 0) != (layout.index_dimension == 0)
            || (layout.index_rows > 0 && !config.block_size.is_multiple_of(layout.index_rows))
        {
            return Err(format!(
                "LayerKVPool::new: index plane {} x {} does not divide a {}-token block",
                layout.index_rows, layout.index_dimension, config.block_size
            ));
        }
        if layout.keys_token_major
            && (layout.values_token_major
                || layout.index_rows > 0
                || cache_dtype != MetalDtype::Int8
                || config.block_size != 32)
        {
            return Err(format!(
                "LayerKVPool::new: a keys-token-major page is an int8 32-token page with \
                 dimension-major values and no index plane; got {layout:?}, {cache_dtype:?}, \
                 block_size {}",
                config.block_size
            ));
        }

        // Run the dtype consistency check on every platform so its rejection
        // path is covered by CPU-only test runs. On macOS the byte sizes come
        // from `plane_bytes_for` below, which re-derives the same pair.
        let (_element_size, x) = Self::cache_dtype_layout(cache_dtype)?;

        #[cfg(target_os = "macos")]
        {
            use crate::metal::MetalState;

            let state = MetalState::get()?;

            // head_size must be divisible by x — guard against silent
            // truncation. PagedAttentionConfig::validate already rejects
            // odd head sizes, but x can still mismatch (head_size=120 with
            // int8 x=16 → 7.5, broken). Be explicit.
            if !config.head_size.is_multiple_of(x) {
                return Err(format!(
                    "head_size ({}) must be divisible by x ({}). Cache layout would be broken.",
                    config.head_size, x
                ));
            }

            // Same table the blit ranges are addressed from, so a pool can
            // never be allocated to one geometry and transferred at another.
            let bytes = Self::plane_bytes_for(&config, cache_dtype, layout, index_dtype)?;
            let options = pool_storage_options(&state.device, _cpu_access);
            let mut layers = Vec::with_capacity(config.num_layers as usize);
            for _ in 0..config.num_layers {
                layers.push(
                    LayerPlanes::allocate(&state.device, &bytes, num_blocks, options)
                        .map_err(|error| format!("LayerKVPool::new: {error}"))?,
                );
            }
            // Every plane is a brand-new standalone `MTLBuffer` from
            // `-[MTLDevice newBufferWithLength:options:]`, which Metal
            // guarantees is zero-initialized (both Private and Shared).
            // Skipping an eager GPU blit zero-fill avoids immediately
            // page-faulting and writing multi-GiB of fresh DRAM on pool load.

            Ok(Self {
                config,
                max_num_blocks,
                cache_dtype,
                layout,
                index_dtype,
                generation: AtomicU64::new(0),
                zero_on_vmm_grow: AtomicBool::new(true),
                restore_identity: std::sync::Arc::new(()),
                inner: RwLock::new(PoolInner::new(layers, num_blocks)),
                restore_staging: std::sync::Mutex::new(None),
                residency: std::sync::OnceLock::new(),
            })
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = _element_size;
            if !config.head_size.is_multiple_of(x) {
                return Err(format!(
                    "head_size ({}) must be divisible by x ({}). Cache layout would be broken.",
                    config.head_size, x
                ));
            }
            Self::ensure_cuda_available()?;

            let bytes = Self::plane_bytes_for(&config, cache_dtype, layout, index_dtype)?;
            let mut layers = Vec::with_capacity(config.num_layers as usize);
            for _ in 0..config.num_layers {
                layers.push(
                    CudaLayerPlanes::allocate_for_max(
                        &config,
                        cache_dtype,
                        layout,
                        index_dtype,
                        &bytes,
                        num_blocks,
                        max_num_blocks,
                    )
                    .map_err(|error| format!("LayerKVPool::new: {error}"))?,
                );
            }
            Self::sync_cuda_kv_allocs("LayerKVPool::new")?;
            Ok(Self {
                config,
                max_num_blocks,
                cache_dtype,
                layout,
                index_dtype,
                generation: AtomicU64::new(0),
                zero_on_vmm_grow: AtomicBool::new(true),
                restore_identity: std::sync::Arc::new(()),
                inner: RwLock::new(CudaPoolInner::new(layers, num_blocks)),
                io_lock: std::sync::Mutex::new(()),
            })
        }
    }

    /// Eagerly zero-fill every Metal plane in the pool and wait for the blit
    /// to complete so backing pages are faulted in before inference begins.
    ///
    /// No-op on non-macOS backends.
    pub fn prefault_metal_planes(&self) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        {
            use crate::metal::MetalState;

            let state = MetalState::get()?;
            let bytes = Self::plane_bytes_for(
                &self.config,
                self.cache_dtype,
                self.layout,
                self.index_dtype,
            )?;
            let inner = self.inner_read();
            LayerPlanes::zero_all(
                state,
                &inner.layers,
                &bytes,
                "LayerKVPool::prefault_metal_planes",
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            Ok(())
        }
    }

    /// **Test-only.** Construct a pool for unit tests of consumers (e.g.
    /// `PagedKVCacheAdapter`) that exercise lifecycle / metadata semantics
    /// WITHOUT dispatching kernels.
    ///
    /// Skips `config.validate()` so callers may use arbitrary `block_size`
    /// values for test convenience. That skip is the only thing separating
    /// this from [`Self::new`] now: `block_size` / `head_size` may sit outside
    /// the kernel instantiation list, so a pool from here is still **not for
    /// kernel dispatch**.
    ///
    /// The buffers themselves are real. They are sized from
    /// `plane_bytes_for` — the same table the blit ranges are addressed
    /// from — so the block-transfer entry points
    /// ([`Self::read_block_all_layers`] and friends) operate entirely
    /// in-bounds. They used to be 1-byte placeholders, which every one of
    /// those entry points would happily blit a full block out of: silently on
    /// this hardware, as a process abort under `MTL_DEBUG_LAYER=1`. The GDN
    /// sidecar tests in `mlx-core` genuinely capture and restore blocks
    /// through a pool from here, so "make GPU I/O return `Err` instead" would
    /// have deleted their coverage rather than fixed anything.
    ///
    /// Total allocation is capped at `TEST_POOL_MAX_BYTES`: with
    /// `config.validate()` skipped there is no bound on `block_size`, and a
    /// silent multi-gigabyte allocation is a worse outcome than an `Err`.
    ///
    /// Buffers are `StorageModePrivate`, zero-filled like every pool.
    ///
    /// `cache_dtype` is recorded on the pool so the gather dispatch path
    /// routes through the correct `(io_t, cache_t)` kernel name. Tests that
    /// do not exercise kernel dispatch can pass any of `Float16` /
    /// `BFloat16` / `Int8`.
    ///
    /// `pub` only because this file's tests live in the consuming
    /// `mlx-core` crate (cross-crate `#[cfg(test)]` is not visible).
    /// **Never call this from production code.** Production code MUST
    /// use [`Self::new`]. CPU-only validation tests should call into
    /// `validate_kv_input` (`mlx-core`) directly without going through
    /// any `LayerKVPool` at all.
    pub fn new_for_test(
        config: PagedAttentionConfig,
        num_blocks: u32,
        num_layers: u32,
        cache_dtype: MetalDtype,
    ) -> Result<Self, String> {
        if num_blocks == 0 {
            return Err("LayerKVPool::new_for_test: num_blocks must be > 0".to_string());
        }
        if num_layers == 0 {
            return Err("LayerKVPool::new_for_test: num_layers must be > 0".to_string());
        }
        let mut cfg = config;
        cfg.num_layers = num_layers;

        // Run the dtype consistency check on every platform so the rejection
        // path is covered by CPU-only test runs too.
        let _ = Self::cache_dtype_layout(cache_dtype)?;

        #[cfg(target_os = "macos")]
        {
            use crate::metal::MetalState;
            use metal::MTLResourceOptions;

            let bytes = Self::plane_bytes_for(
                &cfg,
                cache_dtype,
                PageLayout::default(),
                MetalDtype::BFloat16,
            )?;
            let (key_blob, value_blob) = bytes.blob();
            let overflow = || {
                format!(
                    "LayerKVPool::new_for_test: pool size overflows u64 ({key_blob} key + \
                     {value_blob} value bytes per block x {num_blocks} blocks x \
                     {num_layers} layers)"
                )
            };
            let total = key_blob
                .checked_add(value_blob)
                .and_then(|per_block| per_block.checked_mul(num_blocks as u64))
                .and_then(|per_layer| per_layer.checked_mul(num_layers as u64))
                .ok_or_else(overflow)?;
            if total > TEST_POOL_MAX_BYTES {
                return Err(format!(
                    "LayerKVPool::new_for_test: {total} bytes exceeds the {TEST_POOL_MAX_BYTES} \
                     byte test-pool cap ({num_blocks} blocks x {num_layers} layers x \
                     {key_blob}+{value_blob} bytes). `config.validate()` is skipped \
                     here, so nothing else bounds this geometry."
                ));
            }

            let state = MetalState::get()?;
            let mut layers = Vec::with_capacity(num_layers as usize);
            for _ in 0..num_layers {
                layers.push(
                    LayerPlanes::allocate(
                        &state.device,
                        &bytes,
                        num_blocks,
                        MTLResourceOptions::StorageModePrivate,
                    )
                    .map_err(|error| format!("LayerKVPool::new_for_test: {error}"))?,
                );
            }
            // Fresh standalone `MTLBuffer`s from `-[MTLDevice newBufferWithLength:options:]`
            // are already zero-initialized by Metal.

            Ok(Self {
                config: cfg,
                max_num_blocks: num_blocks,
                cache_dtype,
                layout: PageLayout::default(),
                index_dtype: MetalDtype::BFloat16,
                generation: AtomicU64::new(0),
                zero_on_vmm_grow: AtomicBool::new(true),
                restore_identity: std::sync::Arc::new(()),
                inner: RwLock::new(PoolInner::new(layers, num_blocks)),
                restore_staging: std::sync::Mutex::new(None),
                residency: std::sync::OnceLock::new(),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let bytes = Self::plane_bytes_for(
                &cfg,
                cache_dtype,
                PageLayout::default(),
                MetalDtype::BFloat16,
            )?;
            let (key_blob, value_blob) = bytes.blob();
            let overflow = || {
                format!(
                    "LayerKVPool::new_for_test: pool size overflows u64 ({key_blob} key + \
                     {value_blob} value bytes per block x {num_blocks} blocks x \
                     {num_layers} layers)"
                )
            };
            let total = key_blob
                .checked_add(value_blob)
                .and_then(|per_block| per_block.checked_mul(u64::from(num_blocks)))
                .and_then(|per_layer| per_layer.checked_mul(u64::from(num_layers)))
                .ok_or_else(overflow)?;
            if total > TEST_POOL_MAX_BYTES {
                return Err(format!(
                    "LayerKVPool::new_for_test: {total} bytes exceeds the {TEST_POOL_MAX_BYTES} \
                     byte test-pool cap ({num_blocks} blocks x {num_layers} layers x \
                     {key_blob}+{value_blob} bytes). `config.validate()` is skipped \
                     here, so nothing else bounds this geometry."
                ));
            }
            Self::ensure_cuda_available()?;

            let mut layers = Vec::with_capacity(num_layers as usize);
            for _ in 0..num_layers {
                layers.push(
                    CudaLayerPlanes::allocate_for_max(
                        &cfg,
                        cache_dtype,
                        PageLayout::default(),
                        MetalDtype::BFloat16,
                        &bytes,
                        num_blocks,
                        num_blocks,
                    )
                    .map_err(|error| format!("LayerKVPool::new_for_test: {error}"))?,
                );
            }
            Self::sync_cuda_kv_allocs("LayerKVPool::new_for_test")?;
            Ok(Self {
                config: cfg,
                max_num_blocks: num_blocks,
                cache_dtype,
                layout: PageLayout::default(),
                index_dtype: MetalDtype::BFloat16,
                generation: AtomicU64::new(0),
                zero_on_vmm_grow: AtomicBool::new(true),
                restore_identity: std::sync::Arc::new(()),
                inner: RwLock::new(CudaPoolInner::new(layers, num_blocks)),
                io_lock: std::sync::Mutex::new(()),
            })
        }
    }

    /// **Test-only, CPU-only.** Construct a pool with **no** GPU buffers,
    /// intended for adapter-lifecycle tests that exercise the
    /// `PagedKVCacheAdapter` constructor's validation (block_size /
    /// num_blocks agreement) and the pure-CPU bookkeeping paths
    /// (`find_cached_prefix*`, `allocate_suffix_blocks`, `record_tokens`,
    /// `register_full_blocks_for_reuse*`, `release_request`) WITHOUT
    /// touching any Metal device.
    ///
    /// Unlike [`Self::new_for_test`] this does **not** call `MetalState::get`,
    /// so the constructor succeeds on macOS sandboxes / CI VMs that have
    /// no Metal device. The trade-off is that the resulting pool reports
    /// `num_layers() == 0` on macOS (the `layers` vec is empty) — any call
    /// that indexes into per-layer buffers (`key_cache`, `value_cache`,
    /// `key_cache_array_raw`, `value_cache_array_raw`, etc.) will return
    /// `None` / `Err` / panic. **Never
    /// dispatch kernels through this pool.**
    ///
    /// Use cases:
    /// - Image-isolation / extra_keys tests for the adapter that only care
    ///   about the `BlockAllocator`-level prefix-cache behaviour.
    /// - Any other test of adapter bookkeeping that does not need to read
    ///   or write KV bytes.
    ///
    /// `pub` only because the consuming tests live in the `mlx-core` crate.
    /// **Never call this from production code.**
    pub fn new_for_validation_only(
        config: PagedAttentionConfig,
        num_blocks: u32,
        num_layers: u32,
        cache_dtype: MetalDtype,
    ) -> Result<Self, String> {
        if num_blocks == 0 {
            return Err("LayerKVPool::new_for_validation_only: num_blocks must be > 0".to_string());
        }
        if num_layers == 0 {
            return Err("LayerKVPool::new_for_validation_only: num_layers must be > 0".to_string());
        }
        let mut cfg = config;
        cfg.num_layers = num_layers;

        // Still run the dtype consistency check so the rejection path is
        // covered on every platform — same as `new_for_test`.
        let _ = Self::cache_dtype_layout(cache_dtype)?;

        #[cfg(target_os = "macos")]
        {
            // Empty layers vec: `num_layers()` will report 0, and any
            // per-layer buffer accessor will return `None`. The adapter
            // constructor only queries `block_size()` and `num_blocks()`,
            // so this is sufficient for adapter-lifecycle tests.
            Ok(Self {
                config: cfg,
                max_num_blocks: num_blocks,
                cache_dtype,
                layout: PageLayout::default(),
                index_dtype: MetalDtype::BFloat16,
                generation: AtomicU64::new(0),
                zero_on_vmm_grow: AtomicBool::new(true),
                restore_identity: std::sync::Arc::new(()),
                inner: RwLock::new(PoolInner::new(Vec::new(), num_blocks)),
                restore_staging: std::sync::Mutex::new(None),
                residency: std::sync::OnceLock::new(),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            // Empty layers vec (zero GPU allocations, succeeds without CUDA):
            // `num_layers()` reports 0, matching macOS's validation-only pool.
            Ok(Self {
                config: cfg,
                max_num_blocks: num_blocks,
                cache_dtype,
                layout: PageLayout::default(),
                index_dtype: MetalDtype::BFloat16,
                generation: AtomicU64::new(0),
                zero_on_vmm_grow: AtomicBool::new(true),
                restore_identity: std::sync::Arc::new(()),
                inner: RwLock::new(CudaPoolInner::new(Vec::new(), num_blocks)),
                io_lock: std::sync::Mutex::new(()),
            })
        }
    }

    /// Execute peak-bounded Metal layer resize batches for `grow_to` / `shrink_to`.
    ///
    /// Each batch allocates its replacement planes, encodes every staged layer's
    /// plane copies into ONE `MTLCommandBuffer` + ONE `MTLBlitCommandEncoder`
    /// (newly added slots on grow are already zero-initialized by Metal's
    /// `newBufferWithLength:options:` standalone buffer allocation), waits for
    /// completion, swaps residency in one `PoolResidency::swap` call, and drops
    /// the replaced old layers before the next batch allocates. Because `batches`
    /// is planned against [`sequential_resize_peak_bytes`], simultaneous live +
    /// staged bytes never exceed `new_total + 1 * old_layer` (or
    /// `initial_total + new_layer` on shrink).
    ///
    /// If a Metal allocation fails mid-batch while earlier layers in that batch
    /// are already staged, those staged layers are blitted and swapped first
    /// (freeing their old Metal buffers), then the failed layer is retried alone
    /// and remaining layers proceed one at a time.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn resize_metal_layers(
        &self,
        inner: &mut PoolInner,
        state: &crate::metal::MetalState,
        bytes: &PlaneBytes,
        storage: metal::MTLResourceOptions,
        new_num_blocks: u32,
        copy_blocks: u32,
        batches: Vec<Vec<usize>>,
        op: ResizeOp,
    ) -> Result<bool, String> {
        use crate::metal::command_buffer::observe;

        let op_name = op.name();
        let copy_len_for = |plane: Plane| -> Result<u64, String> {
            bytes
                .of(plane)
                .checked_mul(u64::from(copy_blocks))
                .ok_or_else(|| {
                    format!(
                        "{op_name}: cache size overflows u64 ({} bytes per \
                         block x {copy_blocks} blocks)",
                        bytes.of(plane)
                    )
                })
        };
        let key_copy = copy_len_for(Plane::Key)?;
        let value_copy = copy_len_for(Plane::Value)?;
        let scale_copy = copy_len_for(Plane::KeyScale)?;
        let index_copy = copy_len_for(Plane::Index)?;
        let index_scale_copy = copy_len_for(Plane::IndexScale)?;

        let flush_staged = |inner: &mut PoolInner,
                            staged: &mut Vec<(usize, LayerPlanes)>,
                            swapped: &mut bool,
                            batch_count: &mut u32,
                            copy_ms: &mut f64,
                            sync_ms: &mut f64|
         -> Result<(), String> {
            if staged.is_empty() {
                return Ok(());
            }
            #[cfg(test)]
            RESIZE_BATCH_OBSERVER.with(|obs| {
                if let Some(log) = obs.borrow_mut().as_mut() {
                    let existing_bytes: u64 = inner
                        .layers
                        .iter()
                        .fold(0u64, |acc, l| acc.saturating_add(l.length()));
                    let staged_bytes: u64 = staged
                        .iter()
                        .fold(0u64, |acc, (_, l)| acc.saturating_add(l.length()));
                    log.push((existing_bytes.saturating_add(staged_bytes), staged.len()));
                }
            });
            let copy_started = std::time::Instant::now();
            let Some(command_buffer) = state.command_queue.try_new_command_buffer() else {
                *copy_ms += copy_started.elapsed().as_secs_f64() * 1000.0;
                staged.clear();
                return Err("Metal command queue returned no command buffer".to_string());
            };
            let Some(blit) = command_buffer.try_new_blit_command_encoder() else {
                *copy_ms += copy_started.elapsed().as_secs_f64() * 1000.0;
                staged.clear();
                return Err("Metal command buffer returned no blit encoder".to_string());
            };
            for &(layer, ref replacement) in staged.iter() {
                let old = &inner.layers[layer];
                for ((plane, from), (_, to)) in old.planes().zip(replacement.planes()) {
                    let len = match plane {
                        Plane::Key => key_copy,
                        Plane::Value => value_copy,
                        Plane::KeyScale | Plane::ValueScale => scale_copy,
                        Plane::Index => index_copy,
                        Plane::IndexScale => index_scale_copy,
                    };
                    if len > 0 {
                        blit.copy_from_buffer(from, 0, to, 0, len);
                    }
                }
                // On grow, slots `copy_blocks..new_num_blocks` do not need an
                // explicit blit zero-fill: `LayerPlanes::allocate` creates fresh
                // standalone `MTLBuffer`s via `-[MTLDevice newBufferWithLength:options:]`,
                // which Metal guarantees are zero-initialized (avoiding eager
                // GPU page-faulting and multi-GiB DRAM zero-fill writes).
            }
            blit.end_encoding();
            command_buffer.commit();
            *copy_ms += copy_started.elapsed().as_secs_f64() * 1000.0;
            *batch_count = batch_count.saturating_add(1);
            let sync_started = std::time::Instant::now();
            command_buffer.wait_until_completed();
            if let Err(err) = observe(&command_buffer, op_name) {
                *sync_ms += sync_started.elapsed().as_secs_f64() * 1000.0;
                staged.clear();
                return Err(err);
            }
            let old_refs: Vec<&LayerPlanes> = staged
                .iter()
                .map(|&(layer, _)| &inner.layers[layer])
                .collect();
            let new_refs: Vec<&LayerPlanes> =
                staged.iter().map(|(_, replacement)| replacement).collect();
            self.swap_resident_batch(&old_refs, &new_refs);
            *sync_ms += sync_started.elapsed().as_secs_f64() * 1000.0;
            for (layer, replacement) in staged.drain(..) {
                inner.layers[layer] = replacement;
            }
            *swapped = true;
            Ok(())
        };

        let allocate_layer = |layer: usize| -> Result<LayerPlanes, String> {
            let _ = layer;
            #[cfg(test)]
            if RESIZE_TRANSIENT_OOM_ONCE_AT_LAYER.with(std::cell::Cell::get) == Some(layer) {
                RESIZE_TRANSIENT_OOM_ONCE_AT_LAYER.with(|c| c.set(None));
                return Err(format!("injected transient OOM at layer {layer}"));
            }
            // Metal hands out nil buffers when an allocation cannot be
            // backed; `new_buffer` would panic here while the caller holds
            // the pool write lock.
            LayerPlanes::allocate(&state.device, bytes, new_num_blocks, storage)
        };

        let mut swapped = false;
        let mut single_layer_fallback = false;
        let mut outcome: Result<(), String> = Ok(());
        let mut batch_count: u32 = 0;
        let mut alloc_ms: f64 = 0.0;
        let mut copy_ms: f64 = 0.0;
        let mut sync_ms: f64 = 0.0;
        let mut oom_retries: u64 = 0;

        'outer: for batch in batches {
            let mut staged: Vec<(usize, LayerPlanes)> = Vec::with_capacity(batch.len());
            for layer in batch {
                #[cfg(any(test, feature = "test-hooks"))]
                if op.injected_fail_layer() == Some(layer) {
                    let err = format!("{op_name}: injected failure at layer {layer}");
                    if let Err(copy_err) = flush_staged(
                        inner,
                        &mut staged,
                        &mut swapped,
                        &mut batch_count,
                        &mut copy_ms,
                        &mut sync_ms,
                    ) {
                        outcome = Err(copy_err);
                    } else {
                        outcome = Err(err);
                    }
                    break 'outer;
                }
                let alloc_started = std::time::Instant::now();
                let first_attempt = allocate_layer(layer);
                alloc_ms += alloc_started.elapsed().as_secs_f64() * 1000.0;
                let allocated = match first_attempt {
                    Ok(planes) => planes,
                    Err(_) if !staged.is_empty() => {
                        oom_retries = oom_retries.saturating_add(1);
                        if let Err(copy_err) = flush_staged(
                            inner,
                            &mut staged,
                            &mut swapped,
                            &mut batch_count,
                            &mut copy_ms,
                            &mut sync_ms,
                        ) {
                            outcome = Err(copy_err);
                            break 'outer;
                        }
                        single_layer_fallback = true;
                        let retry_started = std::time::Instant::now();
                        let retry_attempt = allocate_layer(layer);
                        alloc_ms += retry_started.elapsed().as_secs_f64() * 1000.0;
                        match retry_attempt {
                            Ok(planes) => planes,
                            Err(retry_err) => {
                                outcome = Err(format!("{op_name}: layer {layer}: {retry_err}"));
                                break 'outer;
                            }
                        }
                    }
                    Err(error) => {
                        outcome = Err(format!("{op_name}: layer {layer}: {error}"));
                        break 'outer;
                    }
                };
                staged.push((layer, allocated));
                if single_layer_fallback
                    && let Err(copy_err) = flush_staged(
                        inner,
                        &mut staged,
                        &mut swapped,
                        &mut batch_count,
                        &mut copy_ms,
                        &mut sync_ms,
                    )
                {
                    outcome = Err(copy_err);
                    break 'outer;
                }
            }
            if let Err(copy_err) = flush_staged(
                inner,
                &mut staged,
                &mut swapped,
                &mut batch_count,
                &mut copy_ms,
                &mut sync_ms,
            ) {
                outcome = Err(copy_err);
                break 'outer;
            }
        }

        if swapped {
            self.generation.fetch_add(1, Ordering::AcqRel);
        }
        if op == ResizeOp::Grow {
            inner.last_grow_stats = (batch_count, alloc_ms, copy_ms, sync_ms, oom_retries);
        }
        outcome.map(|()| swapped)
    }

    /// Grow the pool's per-layer K/V buffers to hold `new_num_blocks` block
    /// slots, preserving every byte of the existing blocks.
    ///
    /// In peak-bounded batches planned by [`plan_resize_batches`]: allocate the
    /// batch's larger planes (fresh standalone `MTLBuffer`s are zero-initialized
    /// by Metal), blit each plane's old bytes to offset 0 (block `i` stays at
    /// byte offset `i * block_bytes`) in one command buffer, wait for the copy,
    /// swap the planes in and drop the old ones, then move to the next batch.
    /// The peak never exceeds the new pool plus one old layer (not old plus
    /// new). [`Self::generation`] is bumped once per call that swapped any layer.
    ///
    /// A failure part way returns `Err`: the layers already swapped hold the
    /// old bytes at the same offsets inside a larger buffer, and
    /// [`Self::num_blocks`] stays at the old count, so every block id stays
    /// valid. A retry skips layers already at the target size.
    ///
    /// Returns `Ok(false)` — a no-op — when `new_num_blocks` is `<=` the
    /// current [`Self::num_blocks`] or exceeds [`Self::max_num_blocks`].
    /// Returns `Ok(true)` when every layer holds `new_num_blocks`.
    ///
    /// # Caller contract
    ///
    /// - Call only from the model's own thread, with **no turn in flight**:
    ///   all GPU dispatches against the pool re-bind buffers per call and
    ///   wait synchronously, but nothing here cancels work that is already
    ///   submitted.
    /// - Any pending pool writes must be flushed (they are — the write paths
    ///   block on completion — so an idle model thread satisfies this).
    /// - Callers holding cached array views of the old buffers must drop them
    ///   before the call, or each old layer stays alive and the peak is old
    ///   plus new; [`Self::generation`] tells other holders to rebuild.
    /// - The `BlockAllocator` is grown separately (`grow_by`); this method
    ///   only reallocates physical storage.
    #[cfg(target_os = "macos")]
    pub fn grow_to(&self, new_num_blocks: u32) -> Result<bool, String> {
        use crate::metal::{MetalState, is_metal_extraction_supported};
        use metal::MTLResourceOptions;

        // Fast path: decline without the write lock.
        {
            let inner = self.inner_read();
            if new_num_blocks <= inner.num_blocks || new_num_blocks > self.max_num_blocks {
                return Ok(false);
            }
            if inner.layers.is_empty() {
                return Err(
                    "LayerKVPool::grow_to: pool has zero layers (validation-only pool)".to_string(),
                );
            }
        }

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }

        // Same table the blit ranges are addressed from — allocation and
        // copy sizes cannot drift apart.
        let bytes = self.plane_bytes()?;

        let mut inner = self.inner_write();
        // Re-check under the write lock: another grow may have landed while
        // we waited for it.
        if new_num_blocks <= inner.num_blocks || new_num_blocks > self.max_num_blocks {
            return Ok(false);
        }
        let old_num_blocks = inner.num_blocks;
        let size = |per_block: u64, blocks: u32| {
            per_block.checked_mul(u64::from(blocks)).ok_or_else(|| {
                format!(
                    "LayerKVPool::grow_to: cache size overflows u64 ({per_block} bytes per \
                     block x {blocks} blocks)"
                )
            })
        };
        let new_layer_bytes = size(bytes.total(), new_num_blocks)?;
        let mut layer_bytes = Vec::with_capacity(inner.layers.len());
        let mut needs_replace = Vec::with_capacity(inner.layers.len());
        for old in &inner.layers {
            let mut at_target = true;
            for (plane, buffer) in old.planes() {
                at_target &= buffer.length() == size(bytes.of(plane), new_num_blocks)?;
            }
            layer_bytes.push(old.length());
            needs_replace.push(!at_target);
        }

        let state = MetalState::get()?;
        // Preserve the original allocation's CPU accessibility across growth.
        let storage = if inner.layers.iter().all(LayerPlanes::all_shared) {
            MTLResourceOptions::StorageModeShared
        } else {
            MTLResourceOptions::StorageModePrivate
        };
        let batches = plan_resize_batches(&layer_bytes, new_layer_bytes, &needs_replace);
        self.resize_metal_layers(
            &mut inner,
            state,
            &bytes,
            storage,
            new_num_blocks,
            old_num_blocks,
            batches,
            ResizeOp::Grow,
        )?;
        inner.num_blocks = new_num_blocks;
        Ok(true)
    }

    /// Execute CUDA layer resizes for `grow_to` / `shrink_to`.
    ///
    /// When layers are CUDA VMM-backed, resizes VMM planes in-place with zero
    /// D2D data copy (bypassing `plan_resize_batches_with_cap`,
    /// `CudaResizeMempoolGuard`, and `mlx_cuda_kv_copy_d2d_batch`), dropping
    /// each old view handle immediately so shrink unmaps run right away, and
    /// flushes all async zero-initializations in one `sync_cuda_kv_allocs`
    /// barrier. Any small legacy planes in a mixed-plane layer (e.g. `< 2 MiB`
    /// int8 scale planes) are copied in a single compact D2D batch without
    /// touching the VMM planes.
    ///
    /// When all planes are legacy `cudaMallocAsync`, runs peak-bounded batches
    /// planned against [`sequential_resize_peak_bytes`], keeping simultaneous
    /// live + staged bytes within `pool_grow_reserved_bytes` / governor
    /// admission.
    #[cfg(not(target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    fn resize_cuda_layers(
        &self,
        inner: &mut CudaPoolInner,
        bytes: &PlaneBytes,
        new_num_blocks: u32,
        copy_blocks: u32,
        layer_bytes: &[u64],
        new_layer_bytes: u64,
        needs_replace: &[bool],
        op: ResizeOp,
    ) -> Result<bool, String> {
        let op_name = op.name();
        let copy_size = |per_block: u64| {
            per_block
                .checked_mul(u64::from(copy_blocks))
                .ok_or_else(|| {
                    format!(
                        "{op_name}: cache size overflows u64 ({per_block} bytes per \
                     block x {copy_blocks} blocks)"
                    )
                })
        };

        // Fast path: CUDA VMM in-place zero-copy resize.
        if inner.layers.iter().any(CudaLayerPlanes::any_vmm) {
            let oom_before = unsafe { mlx_sys::mlx_cuda_kv_oom_retry_count() };
            let _mempool_guard = (!inner.layers.iter().all(CudaLayerPlanes::all_vmm))
                .then(CudaResizeMempoolGuard::enter);
            let mut swapped = false;
            let mut alloc_ms: f64 = 0.0;
            let mut copy_ms: f64 = 0.0;
            let mut vmm_oom_retries: u64 = 0;
            let mut outcome: Result<(), String> = Ok(());
            let mut staged_legacy: Vec<(usize, Plane, CudaPlaneArray)> = Vec::new();

            let flush_legacy = |inner: &mut CudaPoolInner,
                                staged: &mut Vec<(usize, Plane, CudaPlaneArray)>,
                                swapped: &mut bool,
                                copy_ms: &mut f64|
             -> Result<(), String> {
                if staged.is_empty() {
                    return Ok(());
                }
                #[cfg(test)]
                RESIZE_BATCH_OBSERVER.with(|obs| {
                    if let Some(log) = obs.borrow_mut().as_mut() {
                        let existing_bytes: u64 = inner
                            .layers
                            .iter()
                            .fold(0u64, |acc, l| acc.saturating_add(l.length()));
                        let staged_bytes: u64 = staged
                            .iter()
                            .fold(0u64, |acc, (_, _, arr)| acc.saturating_add(arr.length()));
                        let mut prev_layer: Option<usize> = None;
                        let mut distinct_layers = 0usize;
                        for &(l, _, _) in staged.iter() {
                            if prev_layer != Some(l) {
                                distinct_layers += 1;
                                prev_layer = Some(l);
                            }
                        }
                        log.push((existing_bytes.saturating_add(staged_bytes), distinct_layers));
                    }
                });
                let mut dsts = Vec::with_capacity(staged.len());
                let mut dst_offsets = Vec::with_capacity(staged.len());
                let mut srcs = Vec::with_capacity(staged.len());
                let mut src_offsets = Vec::with_capacity(staged.len());
                let mut nbytes = Vec::with_capacity(staged.len());
                for &(layer, plane, ref replacement) in staged.iter() {
                    let from = inner.layers[layer].plane_ref(plane).ok_or_else(|| {
                        format!("{op_name}: missing legacy plane {plane:?} at layer {layer}")
                    })?;
                    let copy_len_u64 = copy_size(bytes.of(plane))?;
                    let copy_len = usize::try_from(copy_len_u64).map_err(|_| {
                        format!(
                            "{op_name}: layer {layer} {plane:?} copy size {copy_len_u64} \
                             overflows usize"
                        )
                    })?;
                    dsts.push(replacement.as_ptr());
                    dst_offsets.push(0);
                    srcs.push(from.as_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(0);
                    nbytes.push(copy_len);
                }
                let copy_started = std::time::Instant::now();
                let ok = unsafe {
                    mlx_sys::mlx_cuda_kv_copy_d2d_batch(
                        dsts.as_ptr(),
                        dst_offsets.as_ptr(),
                        srcs.as_ptr(),
                        src_offsets.as_ptr(),
                        nbytes.as_ptr(),
                        dsts.len(),
                    )
                };
                *copy_ms += copy_started.elapsed().as_secs_f64() * 1000.0;
                if !ok {
                    staged.clear();
                    return Err(format!("{op_name}: CUDA D2D batch copy failed"));
                }
                for (layer, plane, replacement) in staged.drain(..) {
                    if let Some(slot) = inner.layers[layer].plane_mut(plane) {
                        *slot = replacement;
                    }
                }
                *swapped = true;
                Ok(())
            };

            let zero_new_bytes = self.zero_on_vmm_grow.load(Ordering::Relaxed);
            let dirty_tail = inner.dirty_tail_after_shrink && zero_new_bytes;
            'vmm_layers: for (layer, &replace) in needs_replace.iter().enumerate() {
                if !replace {
                    continue;
                }
                #[cfg(test)]
                if op.injected_fail_layer() == Some(layer) {
                    let err = format!("{op_name}: injected failure at layer {layer}");
                    if let Err(copy_err) =
                        flush_legacy(inner, &mut staged_legacy, &mut swapped, &mut copy_ms)
                    {
                        outcome = Err(copy_err);
                    } else {
                        outcome = Err(err);
                    }
                    break 'vmm_layers;
                }
                let planes_in_layer = inner.layers[layer].present_planes();
                for plane in planes_in_layer {
                    let (shape, dtype_code, expected_bytes) = match CudaLayerPlanes::plane_spec(
                        &self.config,
                        self.cache_dtype,
                        self.layout,
                        self.index_dtype,
                        bytes,
                        new_num_blocks,
                        plane,
                    ) {
                        Ok(spec) => spec,
                        Err(err) => {
                            outcome = Err(format!("{op_name}: layer {layer}: {err}"));
                            break 'vmm_layers;
                        }
                    };
                    let preserved_bytes = match copy_size(bytes.of(plane)) {
                        Ok(off) => off.min(expected_bytes),
                        Err(err) => {
                            outcome = Err(err);
                            break 'vmm_layers;
                        }
                    };
                    let Some(slot) = inner.layers[layer].plane_mut(plane) else {
                        continue;
                    };
                    let already_ok = match op {
                        ResizeOp::Grow => {
                            slot.length() == expected_bytes
                                && !(dirty_tail && slot.length() > preserved_bytes)
                        }
                        ResizeOp::Shrink => {
                            slot.length() <= expected_bytes
                                && !slot.has_reclaimable_vmm_tail(expected_bytes)
                        }
                    };
                    if already_ok {
                        continue;
                    }
                    let started = std::time::Instant::now();
                    if slot.is_vmm() {
                        let res = slot.resize_vmm_in_place(
                            &shape,
                            dtype_code,
                            expected_bytes,
                            preserved_bytes,
                            zero_new_bytes,
                            plane,
                        );
                        alloc_ms += started.elapsed().as_secs_f64() * 1000.0;
                        match res {
                            Ok(retries) => {
                                vmm_oom_retries =
                                    vmm_oom_retries.saturating_add(u64::from(retries));
                                swapped = true;
                            }
                            Err(err) => {
                                let _ = flush_legacy(
                                    inner,
                                    &mut staged_legacy,
                                    &mut swapped,
                                    &mut copy_ms,
                                );
                                outcome = Err(format!("{op_name}: layer {layer}: {err}"));
                                break 'vmm_layers;
                            }
                        }
                    } else {
                        let res = CudaPlaneArray::alloc_zero_from(
                            &shape,
                            dtype_code,
                            expected_bytes,
                            preserved_bytes,
                            plane,
                        );
                        alloc_ms += started.elapsed().as_secs_f64() * 1000.0;
                        match res {
                            Ok(replacement) => staged_legacy.push((layer, plane, replacement)),
                            Err(err) => {
                                let _ = flush_legacy(
                                    inner,
                                    &mut staged_legacy,
                                    &mut swapped,
                                    &mut copy_ms,
                                );
                                outcome = Err(format!("{op_name}: layer {layer}: {err}"));
                                break 'vmm_layers;
                            }
                        }
                    }
                }
                // Flush any legacy planes staged for this layer before moving
                // on to the next layer so mixed VMM+legacy pools never stage
                // more than one layer of legacy replacements simultaneously
                // (strictly honoring single-layer governor admission).
                if let Err(copy_err) =
                    flush_legacy(inner, &mut staged_legacy, &mut swapped, &mut copy_ms)
                {
                    outcome = Err(copy_err);
                    break 'vmm_layers;
                }
            }

            if outcome.is_ok()
                && let Err(copy_err) =
                    flush_legacy(inner, &mut staged_legacy, &mut swapped, &mut copy_ms)
            {
                outcome = Err(copy_err);
            }

            let sync_started = std::time::Instant::now();
            if swapped {
                let sync_res = Self::sync_cuda_kv_allocs(op_name);
                self.generation.fetch_add(1, Ordering::AcqRel);
                if sync_res.is_err() && op == ResizeOp::Grow && zero_new_bytes {
                    inner.dirty_tail_after_shrink = true;
                }
                if outcome.is_ok() {
                    outcome = sync_res;
                }
            } else if outcome.is_err() {
                let _ = Self::sync_cuda_kv_allocs(op_name);
            }
            let sync_ms = sync_started.elapsed().as_secs_f64() * 1000.0;
            let oom_after = unsafe { mlx_sys::mlx_cuda_kv_oom_retry_count() };
            if op == ResizeOp::Grow {
                inner.last_grow_stats = (
                    u32::from(swapped),
                    alloc_ms,
                    copy_ms,
                    sync_ms,
                    oom_after.saturating_sub(oom_before).max(vmm_oom_retries),
                );
            }
            return outcome.map(|()| swapped);
        }

        let batches = plan_resize_batches_with_cap(
            layer_bytes,
            new_layer_bytes,
            needs_replace,
            cuda_resize_batch_staged_cap(),
        );
        let oom_before = unsafe { mlx_sys::mlx_cuda_kv_oom_retry_count() };
        let mempool_guard = CudaResizeMempoolGuard::enter();

        let flush_staged = |inner: &mut CudaPoolInner,
                            staged: &mut Vec<(usize, CudaLayerPlanes)>,
                            swapped: &mut bool,
                            executed_batches: &mut u32,
                            copy_ms: &mut f64|
         -> Result<(), String> {
            if staged.is_empty() {
                return Ok(());
            }
            #[cfg(test)]
            RESIZE_BATCH_OBSERVER.with(|obs| {
                if let Some(log) = obs.borrow_mut().as_mut() {
                    let existing_bytes: u64 = inner
                        .layers
                        .iter()
                        .fold(0u64, |acc, l| acc.saturating_add(l.length()));
                    let staged_bytes: u64 = staged
                        .iter()
                        .fold(0u64, |acc, (_, l)| acc.saturating_add(l.length()));
                    log.push((existing_bytes.saturating_add(staged_bytes), staged.len()));
                }
            });
            let est_ops = staged.len().saturating_mul(6);
            let mut dsts = Vec::with_capacity(est_ops);
            let mut dst_offsets = Vec::with_capacity(est_ops);
            let mut srcs = Vec::with_capacity(est_ops);
            let mut src_offsets = Vec::with_capacity(est_ops);
            let mut nbytes = Vec::with_capacity(est_ops);
            for &(layer, ref replacement) in staged.iter() {
                let old = &inner.layers[layer];
                for ((plane, from), (_, to)) in old.planes().zip(replacement.planes()) {
                    let copy_len_u64 = copy_size(bytes.of(plane))?;
                    let copy_len = usize::try_from(copy_len_u64).map_err(|_| {
                        format!(
                            "{op_name}: layer {layer} {plane:?} copy size {copy_len_u64} \
                             overflows usize"
                        )
                    })?;
                    dsts.push(to.as_ptr());
                    dst_offsets.push(0);
                    srcs.push(from.as_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(0);
                    nbytes.push(copy_len);
                }
            }
            let copy_started = std::time::Instant::now();
            // SAFETY: all source/destination arrays are owned and valid for the
            // duration of this synchronized D2D batch copy; `inner` write lock
            // excludes concurrent swaps.
            let ok = unsafe {
                mlx_sys::mlx_cuda_kv_copy_d2d_batch(
                    dsts.as_ptr(),
                    dst_offsets.as_ptr(),
                    srcs.as_ptr(),
                    src_offsets.as_ptr(),
                    nbytes.as_ptr(),
                    dsts.len(),
                )
            };
            *copy_ms += copy_started.elapsed().as_secs_f64() * 1000.0;
            *executed_batches = executed_batches.saturating_add(1);
            if !ok {
                staged.clear();
                return Err(format!("{op_name}: CUDA D2D batch copy failed"));
            }
            for (layer, replacement) in staged.drain(..) {
                inner.layers[layer] = replacement;
            }
            *swapped = true;
            Ok(())
        };

        let allocate_layer = |layer: usize| -> Result<CudaLayerPlanes, String> {
            let _ = layer;
            #[cfg(test)]
            if RESIZE_TRANSIENT_OOM_ONCE_AT_LAYER.with(std::cell::Cell::get) == Some(layer) {
                RESIZE_TRANSIENT_OOM_ONCE_AT_LAYER.with(|c| c.set(None));
                return Err(format!("injected transient OOM at layer {layer}"));
            }
            CudaLayerPlanes::allocate_with_zero_prefix(
                &self.config,
                self.cache_dtype,
                self.layout,
                self.index_dtype,
                bytes,
                new_num_blocks,
                copy_blocks,
            )
        };

        let mut swapped = false;
        let mut single_layer_fallback = false;
        let mut outcome: Result<(), String> = Ok(());
        let mut executed_batches: u32 = 0;
        let mut alloc_ms: f64 = 0.0;
        let mut copy_ms: f64 = 0.0;

        'outer: for batch in batches {
            let mut staged: Vec<(usize, CudaLayerPlanes)> = Vec::with_capacity(batch.len());
            for layer in batch {
                #[cfg(test)]
                if op.injected_fail_layer() == Some(layer) {
                    let err = format!("{op_name}: injected failure at layer {layer}");
                    if let Err(copy_err) = flush_staged(
                        inner,
                        &mut staged,
                        &mut swapped,
                        &mut executed_batches,
                        &mut copy_ms,
                    ) {
                        outcome = Err(copy_err);
                    } else {
                        outcome = Err(err);
                    }
                    break 'outer;
                }
                let alloc_started = std::time::Instant::now();
                let first_attempt = allocate_layer(layer);
                alloc_ms += alloc_started.elapsed().as_secs_f64() * 1000.0;
                let allocated = match first_attempt {
                    Ok(planes) => planes,
                    Err(_) if !staged.is_empty() => {
                        if let Err(copy_err) = flush_staged(
                            inner,
                            &mut staged,
                            &mut swapped,
                            &mut executed_batches,
                            &mut copy_ms,
                        ) {
                            outcome = Err(copy_err);
                            break 'outer;
                        }
                        let _ = Self::sync_cuda_kv_allocs(op_name);
                        single_layer_fallback = true;
                        let retry_started = std::time::Instant::now();
                        let retry_attempt = allocate_layer(layer);
                        alloc_ms += retry_started.elapsed().as_secs_f64() * 1000.0;
                        match retry_attempt {
                            Ok(planes) => planes,
                            Err(retry_err) => {
                                outcome = Err(format!("{op_name}: layer {layer}: {retry_err}"));
                                break 'outer;
                            }
                        }
                    }
                    Err(error) => {
                        outcome = Err(format!("{op_name}: layer {layer}: {error}"));
                        break 'outer;
                    }
                };
                staged.push((layer, allocated));
                if single_layer_fallback
                    && let Err(copy_err) = flush_staged(
                        inner,
                        &mut staged,
                        &mut swapped,
                        &mut executed_batches,
                        &mut copy_ms,
                    )
                {
                    outcome = Err(copy_err);
                    break 'outer;
                }
            }
            if let Err(copy_err) = flush_staged(
                inner,
                &mut staged,
                &mut swapped,
                &mut executed_batches,
                &mut copy_ms,
            ) {
                outcome = Err(copy_err);
                break 'outer;
            }
        }

        // Restore the previous `ReleaseThreshold` BEFORE the final stream sync
        // so any trailing unused mempool blocks are cleanly released back to
        // OS/WDDM instead of staying held while idle.
        drop(mempool_guard);

        let sync_started = std::time::Instant::now();
        if swapped {
            // Drain the final batch's `cudaFreeAsync` calls on `cuda_alloc_stream`
            // so freed VRAM is immediately visible to MLX's default GPU stream.
            let sync_res = Self::sync_cuda_kv_allocs(op_name);
            self.generation.fetch_add(1, Ordering::AcqRel);
            if sync_res.is_err() && op == ResizeOp::Grow {
                inner.dirty_tail_after_shrink = true;
            }
            if outcome.is_ok() {
                outcome = sync_res;
            }
        } else if outcome.is_err() {
            let _ = Self::sync_cuda_kv_allocs(op_name);
        }
        let sync_ms = sync_started.elapsed().as_secs_f64() * 1000.0;
        let oom_after = unsafe { mlx_sys::mlx_cuda_kv_oom_retry_count() };
        if op == ResizeOp::Grow {
            inner.last_grow_stats = (
                executed_batches,
                alloc_ms,
                copy_ms,
                sync_ms,
                oom_after.saturating_sub(oom_before),
            );
        }

        outcome.map(|()| swapped)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn grow_to(&self, new_num_blocks: u32) -> Result<bool, String> {
        {
            let inner = self.inner_read();
            if new_num_blocks <= inner.num_blocks || new_num_blocks > self.max_num_blocks {
                return Ok(false);
            }
            if inner.layers.is_empty() {
                return Err(
                    "LayerKVPool::grow_to: pool has zero layers (validation-only pool)".to_string(),
                );
            }
        }
        Self::ensure_cuda_available()?;

        let bytes = self.plane_bytes()?;
        let mut inner = self.inner_write();
        if new_num_blocks <= inner.num_blocks || new_num_blocks > self.max_num_blocks {
            return Ok(false);
        }
        let old_num_blocks = inner.num_blocks;
        let size = |per_block: u64, blocks: u32| {
            per_block.checked_mul(u64::from(blocks)).ok_or_else(|| {
                format!(
                    "LayerKVPool::grow_to: cache size overflows u64 ({per_block} bytes per \
                     block x {blocks} blocks)"
                )
            })
        };
        let new_layer_bytes = size(bytes.total(), new_num_blocks)?;
        let dirty_tail =
            inner.dirty_tail_after_shrink && self.zero_on_vmm_grow.load(Ordering::Relaxed);
        let mut layer_bytes = Vec::with_capacity(inner.layers.len());
        let mut needs_replace = Vec::with_capacity(inner.layers.len());
        for old in &inner.layers {
            let mut at_target = true;
            for (plane, arr) in old.planes() {
                let target_bytes = size(bytes.of(plane), new_num_blocks)?;
                let preserved = size(bytes.of(plane), old_num_blocks)?;
                let needs_zero = dirty_tail && arr.length() > preserved;
                at_target &= arr.length() == target_bytes && !needs_zero;
            }
            layer_bytes.push(old.length());
            needs_replace.push(!at_target);
        }

        self.resize_cuda_layers(
            &mut inner,
            &bytes,
            new_num_blocks,
            old_num_blocks,
            &layer_bytes,
            new_layer_bytes,
            &needs_replace,
            ResizeOp::Grow,
        )?;
        inner.num_blocks = new_num_blocks;
        inner.dirty_tail_after_shrink = false;
        Ok(true)
    }

    /// Copy block `from`'s slot onto block `to`'s in every layer, for each
    /// `(from, to)` pair, in one command buffer that completes before this
    /// returns. The pairs must name distinct slots. Same caller contract as
    /// [`Self::grow_to`]: no turn in flight, pending writes flushed.
    #[cfg(target_os = "macos")]
    pub fn move_blocks(&self, moves: &[(u32, u32)]) -> Result<(), String> {
        use crate::metal::command_buffer::observe;
        use crate::metal::{MetalState, is_metal_extraction_supported};

        if moves.is_empty() {
            return Ok(());
        }
        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        let bytes = self.plane_bytes()?;
        let inner = self.inner_write();
        for &(from, to) in moves {
            for (layer, planes) in inner.layers.iter().enumerate() {
                for (plane, buffer) in planes.planes() {
                    let fits = |id: u32| {
                        id < inner.num_blocks
                            && Self::block_slot_end(id, bytes.of(plane))
                                .is_some_and(|end| end <= buffer.length())
                    };
                    if !fits(from) || !fits(to) {
                        return Err(format!(
                            "LayerKVPool::move_blocks: layer {layer} {plane:?} buffer cannot hold \
                             blocks {from} and {to} ({} blocks, {} bytes)",
                            inner.num_blocks,
                            buffer.length()
                        ));
                    }
                }
            }
        }
        let state = MetalState::get()?;
        let command_buffer = state
            .command_queue
            .try_new_command_buffer()
            .ok_or_else(|| "Metal command queue returned no command buffer".to_string())?;
        let blit = command_buffer
            .try_new_blit_command_encoder()
            .ok_or_else(|| "Metal command buffer returned no blit encoder".to_string())?;
        for planes in &inner.layers {
            for (plane, buffer) in planes.planes() {
                let block_bytes = bytes.of(plane);
                for &(from, to) in moves {
                    blit.copy_from_buffer(
                        buffer,
                        from as u64 * block_bytes,
                        buffer,
                        to as u64 * block_bytes,
                        block_bytes,
                    );
                }
            }
        }
        blit.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();
        observe(&command_buffer, "LayerKVPool::move_blocks")
    }

    #[cfg(not(target_os = "macos"))]
    pub fn move_blocks(&self, moves: &[(u32, u32)]) -> Result<(), String> {
        if moves.is_empty() {
            return Ok(());
        }
        Self::ensure_cuda_available()?;
        let bytes = self.plane_bytes()?;
        let inner = self.inner_write();
        if inner.layers.is_empty() {
            return Err(
                "LayerKVPool::move_blocks: pool has zero layers (validation-only pool)".to_string(),
            );
        }
        for &(from, to) in moves {
            for (layer, planes) in inner.layers.iter().enumerate() {
                for (plane, arr) in planes.planes() {
                    let fits = |id: u32| {
                        id < inner.num_blocks
                            && Self::block_slot_end(id, bytes.of(plane))
                                .is_some_and(|end| end <= arr.length())
                    };
                    if !fits(from) || !fits(to) {
                        return Err(format!(
                            "LayerKVPool::move_blocks: layer {layer} {plane:?} buffer cannot hold \
                             blocks {from} and {to} ({} blocks, {} bytes)",
                            inner.num_blocks,
                            arr.length()
                        ));
                    }
                }
            }
        }

        let (steps, needs_scratch) = plan_block_moves(moves)?;
        if steps.is_empty() {
            return Ok(());
        }

        let scratch = if needs_scratch {
            Some(
                CudaLayerPlanes::allocate(
                    &self.config,
                    self.cache_dtype,
                    self.layout,
                    self.index_dtype,
                    &bytes,
                    1,
                )
                .map_err(|error| format!("LayerKVPool::move_blocks: cycle scratch: {error}"))?,
            )
        } else {
            None
        };

        let scratch_ptr_for = |plane: Plane| -> Result<*mut mlx_sys::mlx_array, String> {
            let sc = scratch.as_ref().ok_or_else(|| {
                "LayerKVPool::move_blocks: internal error: missing cycle scratch".to_string()
            })?;
            let ptr = match plane {
                Plane::Key => Some(sc.key.as_ptr()),
                Plane::Value => Some(sc.value.as_ptr()),
                Plane::KeyScale => sc.scales.as_ref().map(|(k, _)| k.as_ptr()),
                Plane::ValueScale => sc.scales.as_ref().map(|(_, v)| v.as_ptr()),
                Plane::Index => sc.index.as_ref().map(|idx| idx.as_ptr()),
                Plane::IndexScale => sc.index_scales.as_ref().map(|s| s.as_ptr()),
            };
            ptr.ok_or_else(|| format!("LayerKVPool::move_blocks: missing scratch plane {plane:?}"))
        };

        let est_ops = inner
            .layers
            .len()
            .saturating_mul(6)
            .saturating_mul(steps.len());
        let mut dsts = Vec::with_capacity(est_ops);
        let mut dst_offsets = Vec::with_capacity(est_ops);
        let mut srcs = Vec::with_capacity(est_ops);
        let mut src_offsets = Vec::with_capacity(est_ops);
        let mut nbytes = Vec::with_capacity(est_ops);

        for planes in &inner.layers {
            for (plane, arr) in planes.planes() {
                let block_bytes = bytes.of(plane);
                let len = usize::try_from(block_bytes).map_err(|_| {
                    format!(
                        "LayerKVPool::move_blocks: {plane:?} block size {block_bytes} overflows usize"
                    )
                })?;
                let slot_offset = |id: u32| -> Result<usize, String> {
                    let off_u64 = u64::from(id).checked_mul(block_bytes).ok_or_else(|| {
                        format!("LayerKVPool::move_blocks: offset overflow for block {id}")
                    })?;
                    usize::try_from(off_u64).map_err(|_| {
                        format!("LayerKVPool::move_blocks: offset {off_u64} overflows usize")
                    })
                };
                for &step in &steps {
                    match step {
                        MoveStep::Direct { from, to } => {
                            dsts.push(arr.as_ptr());
                            dst_offsets.push(slot_offset(to)?);
                            srcs.push(arr.as_ptr() as *const mlx_sys::mlx_array);
                            src_offsets.push(slot_offset(from)?);
                            nbytes.push(len);
                        }
                        MoveStep::SaveToScratch { from } => {
                            let sc_ptr = scratch_ptr_for(plane)?;
                            dsts.push(sc_ptr);
                            dst_offsets.push(0);
                            srcs.push(arr.as_ptr() as *const mlx_sys::mlx_array);
                            src_offsets.push(slot_offset(from)?);
                            nbytes.push(len);
                        }
                        MoveStep::LoadFromScratch { to } => {
                            let sc_ptr = scratch_ptr_for(plane)?;
                            dsts.push(arr.as_ptr());
                            dst_offsets.push(slot_offset(to)?);
                            srcs.push(sc_ptr as *const mlx_sys::mlx_array);
                            src_offsets.push(0);
                            nbytes.push(len);
                        }
                    }
                }
            }
        }

        // SAFETY: all plane & scratch arrays remain alive under `inner` write
        // lock through completion of this synchronized ordered batch copy.
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_d2d_batch(
                dsts.as_ptr(),
                dst_offsets.as_ptr(),
                srcs.as_ptr(),
                src_offsets.as_ptr(),
                nbytes.as_ptr(),
                dsts.len(),
            )
        };
        if !ok {
            return Err("LayerKVPool::move_blocks: CUDA D2D batch copy failed".to_string());
        }
        Ok(())
    }

    /// Shrink the pool's per-layer K/V buffers to `new_num_blocks` block
    /// slots, keeping the bytes of blocks below it. The caller moves any
    /// block it keeps from above the cut first ([`Self::move_blocks`]).
    ///
    /// [`Self::num_blocks`] drops to the cut first; then one layer at a time
    /// a smaller pair is allocated, the kept range blitted in, and the pair
    /// swapped for the old one. A failure part way returns `Err` with the
    /// remaining layers still larger than the cut, which keeps every block
    /// below it valid; a retry shrinks those. Bumps [`Self::generation`]
    /// once per call that swapped a layer. `Ok(false)` when no layer was
    /// larger than the cut or the cut is above the current count.
    ///
    /// Same caller contract as [`Self::grow_to`], and the allocator is
    /// shrunk separately (`BlockAllocator::apply_shrink`).
    #[cfg(target_os = "macos")]
    pub fn shrink_to(&self, new_num_blocks: u32) -> Result<bool, String> {
        use crate::metal::{MetalState, is_metal_extraction_supported};
        use metal::MTLResourceOptions;

        if new_num_blocks == 0 {
            return Err("LayerKVPool::shrink_to: a pool keeps at least one block".to_string());
        }
        {
            let inner = self.inner_read();
            if new_num_blocks > inner.num_blocks {
                return Ok(false);
            }
            if inner.layers.is_empty() {
                return Err(
                    "LayerKVPool::shrink_to: pool has zero layers (validation-only pool)"
                        .to_string(),
                );
            }
        }
        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        let bytes = self.plane_bytes()?;
        let size =
            |per_block: u64| {
                per_block.checked_mul(u64::from(new_num_blocks)).ok_or_else(|| {
                format!(
                    "LayerKVPool::shrink_to: cache size overflows u64 ({per_block} bytes per \
                     block x {new_num_blocks} blocks)"
                )
            })
            };

        let mut inner = self.inner_write();
        if new_num_blocks > inner.num_blocks {
            return Ok(false);
        }
        let new_layer_bytes = size(bytes.total())?;
        let mut layer_bytes = Vec::with_capacity(inner.layers.len());
        let mut needs_replace = Vec::with_capacity(inner.layers.len());
        for old in &inner.layers {
            let mut within = true;
            for (plane, buffer) in old.planes() {
                within &= buffer.length() <= size(bytes.of(plane))?;
            }
            layer_bytes.push(old.length());
            needs_replace.push(!within);
        }
        let state = MetalState::get()?;
        let storage = if inner.layers.iter().all(LayerPlanes::all_shared) {
            MTLResourceOptions::StorageModeShared
        } else {
            MTLResourceOptions::StorageModePrivate
        };
        inner.num_blocks = new_num_blocks;
        let batches = plan_resize_batches(&layer_bytes, new_layer_bytes, &needs_replace);
        self.resize_metal_layers(
            &mut inner,
            state,
            &bytes,
            storage,
            new_num_blocks,
            new_num_blocks,
            batches,
            ResizeOp::Shrink,
        )
    }

    #[cfg(not(target_os = "macos"))]
    pub fn shrink_to(&self, new_num_blocks: u32) -> Result<bool, String> {
        if new_num_blocks == 0 {
            return Err("LayerKVPool::shrink_to: a pool keeps at least one block".to_string());
        }
        {
            let inner = self.inner_read();
            if new_num_blocks > inner.num_blocks {
                return Ok(false);
            }
            if inner.layers.is_empty() {
                return Err(
                    "LayerKVPool::shrink_to: pool has zero layers (validation-only pool)"
                        .to_string(),
                );
            }
        }
        Self::ensure_cuda_available()?;

        let bytes = self.plane_bytes()?;
        let size =
            |per_block: u64| {
                per_block.checked_mul(u64::from(new_num_blocks)).ok_or_else(|| {
                format!(
                    "LayerKVPool::shrink_to: cache size overflows u64 ({per_block} bytes per \
                     block x {new_num_blocks} blocks)"
                )
            })
            };

        let mut inner = self.inner_write();
        if new_num_blocks > inner.num_blocks {
            return Ok(false);
        }
        let new_layer_bytes = size(bytes.total())?;
        let mut layer_bytes = Vec::with_capacity(inner.layers.len());
        let mut needs_replace = Vec::with_capacity(inner.layers.len());
        for old in &inner.layers {
            let mut within = true;
            for (plane, arr) in old.planes() {
                let target_bytes = size(bytes.of(plane))?;
                within &=
                    arr.length() <= target_bytes && !arr.has_reclaimable_vmm_tail(target_bytes);
            }
            layer_bytes.push(old.length());
            needs_replace.push(!within);
        }
        inner.num_blocks = new_num_blocks;

        let res = self.resize_cuda_layers(
            &mut inner,
            &bytes,
            new_num_blocks,
            new_num_blocks,
            &layer_bytes,
            new_layer_bytes,
            &needs_replace,
            ResizeOp::Shrink,
        );
        if res.is_ok() {
            inner.dirty_tail_after_shrink = false;
        } else {
            let blocks = u64::from(new_num_blocks);
            if inner.layers.iter().any(|layer| {
                layer
                    .planes()
                    .any(|(plane, arr)| arr.length() > bytes.of(plane).saturating_mul(blocks))
            }) {
                inner.dirty_tail_after_shrink = true;
            }
        }
        res
    }

    /// Whether a layer's K or V buffer still holds more than
    /// [`Self::num_blocks`] block slots: a [`Self::shrink_to`] that failed
    /// part way, or a [`Self::grow_to`] that did. `shrink_to(num_blocks())`
    /// gives those bytes back.
    pub fn shrink_pending(&self) -> bool {
        let Ok(bytes) = self.plane_bytes() else {
            return false;
        };
        let inner = self.inner_read();
        let blocks = u64::from(inner.num_blocks);
        inner.layers.iter().any(|layer| {
            layer.planes().any(|(plane, buffer)| {
                let expected = bytes.of(plane).saturating_mul(blocks);
                #[cfg(not(target_os = "macos"))]
                if buffer.has_reclaimable_vmm_tail(expected) {
                    return true;
                }
                buffer.length() > expected
            })
        })
    }

    /// Number of transformer layers covered by this pool.
    pub fn num_layers(&self) -> usize {
        self.inner_read().layers.len()
    }

    /// Number of physical blocks in each layer's K/V buffer. This is the
    /// *currently allocated* size — it increases when [`Self::grow_to`]
    /// succeeds.
    pub fn num_blocks(&self) -> u32 {
        self.inner_read().num_blocks
    }

    /// Hard ceiling on [`Self::num_blocks`], fixed at construction.
    pub fn max_num_blocks(&self) -> u32 {
        self.max_num_blocks
    }

    /// Whether every layer plane in this pool is backed by CUDA Virtual Memory
    /// Management (VMM) and can grow/shrink in-place with zero transient copy
    /// overhead. Always `false` on Metal or validation-only pools.
    pub fn is_zero_copy_resizable(&self) -> bool {
        #[cfg(not(target_os = "macos"))]
        {
            let inner = self.inner_read();
            !inner.layers.is_empty() && inner.layers.iter().all(CudaLayerPlanes::all_vmm)
        }
        #[cfg(target_os = "macos")]
        {
            false
        }
    }

    /// Whether any plane in this pool is backed by CUDA VMM (so physical
    /// mappings round up to `mlx_cuda_kv_vmm_granularity()` per plane).
    pub fn has_vmm_planes(&self) -> bool {
        #[cfg(not(target_os = "macos"))]
        {
            let inner = self.inner_read();
            inner.layers.iter().any(CudaLayerPlanes::any_vmm)
        }
        #[cfg(target_os = "macos")]
        {
            false
        }
    }

    /// Monotonic counter bumped by every [`Self::grow_to`] or
    /// [`Self::shrink_to`] that swapped a layer; starts at 0. Consumers caching per-layer array views compare their
    /// snapshot against this to know the buffers were swapped and the views
    /// must be rebuilt.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(crate) fn restore_identity(&self) -> std::sync::Arc<()> {
        std::sync::Arc::clone(&self.restore_identity)
    }

    /// Holds the pool's layer buffers in a residency set of its own, never
    /// attached to a queue (Splash `metal::Residency`), on the process
    /// residency clock. A device without residency sets leaves the pool
    /// unwired, as MLX's own sets do.
    #[cfg(target_os = "macos")]
    pub fn hold_resident(&self) -> Result<(), String> {
        let clock = std::sync::Arc::clone(crate::residency::clock());
        if let Some(residency) = self.attach_residency(clock)? {
            let resident: std::sync::Arc<dyn crate::residency::Resident> = residency;
            crate::residency::register(std::sync::Arc::downgrade(&resident));
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn hold_resident(&self) -> Result<(), String> {
        Ok(())
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn attach_residency(
        &self,
        clock: std::sync::Arc<crate::residency::Clock>,
    ) -> Result<Option<std::sync::Arc<crate::residency::PoolResidency>>, String> {
        use crate::metal::MetalState;
        if self.residency.get().is_some() {
            return Ok(None);
        }
        let state = MetalState::get()?;
        let residency = match crate::residency::PoolResidency::new(&state.device, clock) {
            Ok(residency) => residency,
            Err(error) => {
                tracing::warn!("paged KV pool stays unwired: {error}");
                return Ok(None);
            }
        };
        let inner = self.inner_read();
        let buffers: Vec<&metal::BufferRef> = inner
            .layers
            .iter()
            .flat_map(|layer| layer.planes().map(|(_, buffer)| &**buffer))
            .collect();
        residency.add_all(&buffers);
        drop(inner);
        Ok(self
            .residency
            .set(std::sync::Arc::clone(&residency))
            .is_ok()
            .then_some(residency))
    }

    #[cfg(target_os = "macos")]
    fn swap_resident_batch(&self, old_layers: &[&LayerPlanes], new_layers: &[&LayerPlanes]) {
        if let Some(residency) = self.residency.get() {
            let old: Vec<&metal::BufferRef> = old_layers
                .iter()
                .flat_map(|layer| layer.planes().map(|(_, buffer)| &**buffer))
                .collect();
            let new: Vec<&metal::BufferRef> = new_layers
                .iter()
                .flat_map(|layer| layer.planes().map(|(_, buffer)| &**buffer))
                .collect();
            residency.swap(&old, &new);
        }
    }

    /// Total bytes the pool's buffers currently occupy, summed over every
    /// plane and layer — for cache-limit accounting. Measures the buffers,
    /// so a grow that failed part way counts the layers it grew.
    pub fn total_bytes(&self) -> u64 {
        self.inner_read()
            .layers
            .iter()
            .fold(0u64, |total, layer| total.saturating_add(layer.length()))
    }

    /// Actual physically resident bytes currently mapped across all planes and
    /// layers. For CUDA VMM planes, this returns the live `mapped_bytes`
    /// (aligned up to `gran_min`, including any tail mappings retained by
    /// surviving old views); for Metal and legacy CUDA planes, this equals
    /// [`Self::total_bytes`].
    pub fn resident_bytes(&self) -> u64 {
        #[cfg(not(target_os = "macos"))]
        {
            self.inner_read().layers.iter().fold(0u64, |total, layer| {
                total.saturating_add(layer.resident_bytes())
            })
        }
        #[cfg(target_os = "macos")]
        {
            self.total_bytes()
        }
    }

    /// Project the exact initial physically resident bytes for a pool of
    /// `initial_blocks` (with VMM virtual reservation ceiling `max_blocks`)
    /// using [`PageLayout::default()`].
    ///
    /// CUDA VMM is only enabled for growable pools (`max_blocks > initial_blocks`)
    /// when CUDA VMM is supported (`mlx_cuda_kv_vmm_is_supported()`). For those
    /// pools, each plane whose maximum size (`per_block * max_blocks`) meets
    /// `gran_min` rounds its initial mapped size up to a multiple of `gran_min`;
    /// fixed-capacity pools (`max_blocks == initial_blocks`), planes below
    /// `gran_min`, and non-VMM / Metal pools contribute their exact logical
    /// byte size.
    pub fn projected_initial_resident_bytes(
        config: &PagedAttentionConfig,
        initial_blocks: u32,
        max_blocks: u32,
        cache_dtype: MetalDtype,
    ) -> Result<u64, String> {
        Self::projected_initial_resident_bytes_with_layout(
            config,
            initial_blocks,
            max_blocks,
            cache_dtype,
            PageLayout::default(),
        )
    }

    /// [`Self::projected_initial_resident_bytes`] with an explicit
    /// [`PageLayout`] (including any index plane) and default `BFloat16` index
    /// dtype. CUDA VMM rounding applies only to growable pools
    /// (`max_blocks > initial_blocks`).
    pub fn projected_initial_resident_bytes_with_layout(
        config: &PagedAttentionConfig,
        initial_blocks: u32,
        max_blocks: u32,
        cache_dtype: MetalDtype,
        layout: PageLayout,
    ) -> Result<u64, String> {
        Self::projected_initial_resident_bytes_with_index_dtype(
            config,
            initial_blocks,
            max_blocks,
            cache_dtype,
            layout,
            MetalDtype::BFloat16,
        )
    }

    /// [`Self::projected_initial_resident_bytes_with_layout`] with an explicit
    /// `index_dtype` (`BFloat16`, `Float16`, or `Fp8E4M3` on CUDA) so VMM
    /// `gran_min` projection matches live pools 1-to-1.
    pub fn projected_initial_resident_bytes_with_index_dtype(
        config: &PagedAttentionConfig,
        initial_blocks: u32,
        max_blocks: u32,
        cache_dtype: MetalDtype,
        layout: PageLayout,
        index_dtype: MetalDtype,
    ) -> Result<u64, String> {
        #[cfg(not(target_os = "macos"))]
        let (vmm_supported, gran_min) = {
            // SAFETY: both FFI probes are `noexcept` and internally handle
            // CUDA context initialization.
            let supported = unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() };
            let gran = if supported {
                unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() as u64 }
            } else {
                0
            };
            (supported, gran)
        };
        #[cfg(target_os = "macos")]
        let (vmm_supported, gran_min) = (false, 0u64);
        Self::projected_initial_resident_bytes_inner(
            config,
            initial_blocks,
            max_blocks,
            cache_dtype,
            layout,
            index_dtype,
            vmm_supported,
            gran_min,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn projected_initial_resident_bytes_inner(
        config: &PagedAttentionConfig,
        initial_blocks: u32,
        max_blocks: u32,
        cache_dtype: MetalDtype,
        layout: PageLayout,
        index_dtype: MetalDtype,
        vmm_supported: bool,
        gran_min: u64,
    ) -> Result<u64, String> {
        if max_blocks < initial_blocks {
            return Err(format!(
                "LayerKVPool::projected_initial_resident_bytes: max_blocks ({max_blocks}) \
                 must be >= initial_blocks ({initial_blocks})"
            ));
        }
        let bytes = Self::plane_bytes_for(config, cache_dtype, layout, index_dtype)?;
        let plane_resident = |per_block: u64| -> Result<u64, String> {
            if per_block == 0 {
                return Ok(0);
            }
            let init_bytes = per_block
                .checked_mul(u64::from(initial_blocks))
                .ok_or_else(|| {
                    format!(
                        "LayerKVPool::projected_initial_resident_bytes: {per_block} x \
                         {initial_blocks} overflows u64"
                    )
                })?;
            let max_bytes = per_block
                .checked_mul(u64::from(max_blocks))
                .ok_or_else(|| {
                    format!(
                        "LayerKVPool::projected_initial_resident_bytes: {per_block} x \
                         {max_blocks} overflows u64"
                    )
                })?;
            if vmm_supported
                && max_blocks > initial_blocks
                && gran_min > 0
                && max_bytes >= gran_min
                && usize::try_from(max_bytes).is_ok()
            {
                Ok(align_up_u64(init_bytes, gran_min))
            } else {
                Ok(init_bytes)
            }
        };
        let mut per_layer = 0u64;
        per_layer = per_layer.saturating_add(plane_resident(bytes.key)?);
        per_layer = per_layer.saturating_add(plane_resident(bytes.value)?);
        if bytes.scale > 0 {
            let scale_plane = plane_resident(bytes.scale)?;
            per_layer = per_layer.saturating_add(scale_plane.saturating_mul(2));
        }
        if bytes.index > 0 {
            per_layer = per_layer.saturating_add(plane_resident(bytes.index)?);
        }
        if bytes.index_scale > 0 {
            per_layer = per_layer.saturating_add(plane_resident(bytes.index_scale)?);
        }
        per_layer
            .checked_mul(u64::from(config.num_layers))
            .ok_or_else(|| {
                format!(
                    "LayerKVPool::projected_initial_resident_bytes: per_layer {per_layer} x {} \
                     layers overflows u64",
                    config.num_layers
                )
            })
    }

    /// Exact additional physical bytes a grow to `new_num_blocks` will map
    /// across every plane and layer.
    ///
    /// For each CUDA VMM plane, this computes
    /// `align_up(new_plane_bytes, gran_min).saturating_sub(current_mapped_bytes)`,
    /// which charges the full physical chunk jump when crossing a `2 MiB`
    /// mapping boundary and `0` when the target fits within existing mapped
    /// slack or a retained old view. For non-VMM planes, this computes
    /// `new_plane_bytes.saturating_sub(current_plane_bytes)`.
    pub fn projected_grow_delta_bytes(&self, new_num_blocks: u32) -> Result<u64, String> {
        let bytes = self.plane_bytes()?;
        #[cfg(not(target_os = "macos"))]
        {
            let inner = self.inner_read();
            let vmm_gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
            let mut total_delta = 0u64;
            for layer in &inner.layers {
                for (plane, arr) in layer.planes() {
                    let new_plane_bytes = bytes
                        .of(plane)
                        .checked_mul(u64::from(new_num_blocks))
                        .ok_or_else(|| {
                            format!(
                                "LayerKVPool::projected_grow_delta_bytes: {plane:?} size overflows \
                                 u64 ({new_num_blocks} blocks)"
                            )
                        })?;
                    total_delta = total_delta
                        .saturating_add(arr.projected_grow_delta_bytes(new_plane_bytes, vmm_gran));
                }
            }
            Ok(total_delta)
        }
        #[cfg(target_os = "macos")]
        {
            let inner = self.inner_read();
            let mut total_delta = 0u64;
            for layer in &inner.layers {
                for (plane, buf) in layer.planes() {
                    let new_plane_bytes = bytes
                        .of(plane)
                        .checked_mul(u64::from(new_num_blocks))
                        .ok_or_else(|| {
                            format!(
                                "LayerKVPool::projected_grow_delta_bytes: {plane:?} size overflows \
                                 u64 ({new_num_blocks} blocks)"
                            )
                        })?;
                    total_delta =
                        total_delta.saturating_add(new_plane_bytes.saturating_sub(buf.length()));
                }
            }
            Ok(total_delta)
        }
    }

    /// For a CUDA VMM pool, if shrinking to `desired_target_blocks` would not
    /// cross any reclaimable VMM chunk boundary (and would not shrink any
    /// legacy plane in a mixed pool), return the highest block count in
    /// `min_legal_blocks..desired_target_blocks` that crosses at least one
    /// unpinned VMM tail chunk boundary.
    ///
    /// Returns `desired_target_blocks` unchanged for non-VMM pools, when
    /// `desired_target_blocks` already reclaims physical bytes, or when no
    /// legal cut `>= min_legal_blocks` can cross a VMM chunk boundary.
    pub fn vmm_reclaim_target_blocks(
        &self,
        desired_target_blocks: u32,
        min_legal_blocks: u32,
    ) -> u32 {
        #[cfg(target_os = "macos")]
        {
            let _ = min_legal_blocks;
            desired_target_blocks
        }
        #[cfg(not(target_os = "macos"))]
        {
            if min_legal_blocks >= desired_target_blocks {
                return desired_target_blocks;
            }
            let Ok(bytes) = self.plane_bytes() else {
                return desired_target_blocks;
            };
            let inner = self.inner_read();
            if !inner.layers.iter().any(CudaLayerPlanes::any_vmm) {
                return desired_target_blocks;
            }
            let mut best_target: Option<u32> = None;
            for layer in &inner.layers {
                for (plane, arr) in layer.planes() {
                    let per_block = bytes.of(plane);
                    if per_block == 0 {
                        continue;
                    }
                    let Some(desired_bytes) =
                        per_block.checked_mul(u64::from(desired_target_blocks))
                    else {
                        continue;
                    };
                    match arr.storage {
                        CudaPlaneStorage::Vmm {
                            plane: vmm_plane, ..
                        } => {
                            // SAFETY: `vmm_plane` is a valid handle owned by `arr`
                            // under the `inner` read lock.
                            let cutoff_bytes = unsafe {
                                mlx_sys::mlx_cuda_kv_vmm_plane_reclaimable_cutoff_bytes(vmm_plane)
                                    as u64
                            };
                            if cutoff_bytes == 0 {
                                continue;
                            }
                            if desired_bytes <= cutoff_bytes {
                                // `desired_target_blocks` already crosses an unpinned
                                // VMM chunk boundary.
                                return desired_target_blocks;
                            }
                            let cutoff_blocks =
                                u32::try_from(cutoff_bytes / per_block).unwrap_or(u32::MAX);
                            if cutoff_blocks >= min_legal_blocks
                                && cutoff_blocks < desired_target_blocks
                            {
                                best_target = Some(match best_target {
                                    Some(prev) => prev.max(cutoff_blocks),
                                    None => cutoff_blocks,
                                });
                            }
                        }
                        CudaPlaneStorage::Legacy { .. } => {
                            if desired_bytes < arr.length() {
                                return desired_target_blocks;
                            }
                        }
                    }
                }
            }
            best_target.unwrap_or(desired_target_blocks)
        }
    }

    /// Bytes each layer's buffers occupy now, in layer order. Layers differ
    /// after a grow or a cut that failed part way.
    pub fn layer_bytes(&self) -> Vec<u64> {
        self.inner_read()
            .layers
            .iter()
            .map(|layer| layer.length())
            .collect()
    }

    /// Bytes one layer of `blocks` blocks occupies, every plane included.
    pub fn layer_bytes_for(&self, blocks: u32) -> Result<u64, String> {
        Self::plane_bytes_for(
            &self.config,
            self.cache_dtype,
            self.layout,
            self.index_dtype,
        )?
        .total()
        .checked_mul(u64::from(blocks))
        .ok_or_else(|| format!("LayerKVPool: layer size overflows u64 ({blocks} blocks)"))
    }

    /// Block size in tokens (alias of `config().block_size`).
    pub fn block_size(&self) -> u32 {
        self.config.block_size
    }

    /// Underlying `PagedAttentionConfig`.
    pub fn config(&self) -> &PagedAttentionConfig {
        &self.config
    }

    /// Element dtype of the on-GPU K/V cache. Used by `mlx-sys`'s paged
    /// primitives for `(io_t, cache_t)` template selection.
    pub fn cache_dtype(&self) -> MetalDtype {
        self.cache_dtype
    }

    /// Get the key cache buffer for a layer. `None` if `layer_idx` is out
    /// of range.
    ///
    /// The returned [`TrackedMetalBuffer`] clones the pool's tracking handle:
    /// it stays valid and accounted even if a later [`Self::grow_to`] swaps
    /// the pool's buffers, addressing the *old*, smaller allocation.
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn key_cache(&self, layer_idx: u32) -> Option<TrackedMetalBuffer> {
        self.inner_read()
            .layers
            .get(layer_idx as usize)
            .map(|layer| layer.key.clone())
    }

    /// Get the value cache buffer for a layer. `None` if `layer_idx` is
    /// out of range. Same retain semantics as [`Self::key_cache`].
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn value_cache(&self, layer_idx: u32) -> Option<TrackedMetalBuffer> {
        self.inner_read()
            .layers
            .get(layer_idx as usize)
            .map(|layer| layer.value.clone())
    }

    /// Wrap the K cache buffer for `layer_idx` as a zero-copy MLX `array`
    /// view, suitable for use as an input to a compiled forward graph.
    ///
    /// Shape: `[num_blocks, num_kv_heads, head_size/x, block_size, x]`
    /// (vLLM K layout; matches `LayerKVPool::new`'s allocation).
    /// Dtype: `cache_dtype` (Float16 / BFloat16 / Int8).
    /// Element layout is the kernel's on-GPU layout — callers writing
    /// in-place via `PagedKVWrite` must match.
    ///
    /// The returned pointer is owned by the caller; drop it via
    /// `mlx_array_delete` (the typical wrapper is `MxArray::from_handle`,
    /// which calls delete on Drop). The underlying Metal buffer and its
    /// [`crate::live_kv_pool_bytes`] accounting are both reference-counted:
    /// the FFI helper retains the `MTL::Buffer` and holds a strong reference
    /// to the buffer's [`TrackedMetalBuffer`], releasing both when the final
    /// view/alias drops. Dropping or resizing the pool while keeping the array
    /// view is sound — both the buffer and its byte accounting survive until
    /// the last reference (pool or array) is released.
    ///
    /// Returns `Err` if:
    /// - `layer_idx` is out of range
    /// - Metal extraction is not supported on this host
    /// - the FFI call fails to build the array
    #[cfg(target_os = "macos")]
    pub fn key_cache_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        use crate::metal::is_metal_extraction_supported;

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        let key_cache = {
            let inner = self.inner_read();
            let Some(LayerPlanes { key: key_cache, .. }) = inner.layers.get(layer_idx as usize)
            else {
                return Err(format!(
                    "LayerKVPool::key_cache_array_raw: layer_idx {} out of range \
                     (num_layers = {})",
                    layer_idx,
                    inner.layers.len()
                ));
            };
            // Clone the tracking handle and drop the lock: the view built
            // below wraps this generation of the buffer regardless of any
            // later `grow_to` / `shrink_to`.
            key_cache.clone()
        };

        let dims = self.key_view_shape()?;
        let dtype_code = bridge_dtype_code(self.cache_dtype)?;
        key_cache.wrap_mlx_array_view(&dims, dtype_code, "LayerKVPool::key_cache_array_raw")
    }

    /// Wrap the V cache buffer for `layer_idx` as a zero-copy MLX `array`
    /// view. Shape: `[num_blocks, num_kv_heads, head_size, block_size]`
    /// (vLLM V layout). See [`Self::key_cache_array_raw`] for ownership
    /// semantics (both the Metal buffer and its byte accounting survive
    /// pool resize and drop until the final array view is released).
    #[cfg(target_os = "macos")]
    pub fn value_cache_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        use crate::metal::is_metal_extraction_supported;

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        let value_cache = {
            let inner = self.inner_read();
            let Some(LayerPlanes {
                value: value_cache, ..
            }) = inner.layers.get(layer_idx as usize)
            else {
                return Err(format!(
                    "LayerKVPool::value_cache_array_raw: layer_idx {} out of range \
                     (num_layers = {})",
                    layer_idx,
                    inner.layers.len()
                ));
            };
            value_cache.clone()
        };

        let dims = self.value_view_shape();
        let dtype_code = bridge_dtype_code(self.cache_dtype)?;
        value_cache.wrap_mlx_array_view(&dims, dtype_code, "LayerKVPool::value_cache_array_raw")
    }

    /// Wrap the K scale plane of `layer_idx` as a zero-copy f32 MLX view of
    /// shape [`Self::scale_shape`] (Splash `splash_q8_scale_index`). `Err`
    /// for a pool without scale planes. Ownership as
    /// [`Self::key_cache_array_raw`].
    #[cfg(target_os = "macos")]
    pub fn key_scale_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        self.scale_array_raw(layer_idx, true)
    }

    /// The V twin of [`Self::key_scale_array_raw`].
    #[cfg(target_os = "macos")]
    pub fn value_scale_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        self.scale_array_raw(layer_idx, false)
    }

    #[cfg(target_os = "macos")]
    fn scale_array_raw(
        &self,
        layer_idx: u32,
        key: bool,
    ) -> Result<*mut mlx_sys::mlx_array, String> {
        use crate::metal::is_metal_extraction_supported;

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        let buffer = {
            let inner = self.inner_read();
            let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
                format!(
                    "LayerKVPool::scale_array_raw: layer_idx {layer_idx} out of range \
                     (num_layers = {})",
                    inner.layers.len()
                )
            })?;
            let (key_scales, value_scales) = layer.scales.as_ref().ok_or_else(|| {
                format!(
                    "LayerKVPool::scale_array_raw: a {:?} pool has no scale planes",
                    self.cache_dtype
                )
            })?;
            if key {
                key_scales.clone()
            } else {
                value_scales.clone()
            }
        };
        let dims = self.scale_shape();
        let ctx = if key {
            "LayerKVPool::key_scale_array_raw"
        } else {
            "LayerKVPool::value_scale_array_raw"
        };
        // Code 0 is `BridgeDType::FLOAT32`.
        buffer.wrap_mlx_array_view(&dims, 0, ctx)
    }

    /// Wrap the index plane of `layer_idx` as a zero-copy view
    /// `[num_blocks, index_rows, index_dimension]` in the pool's index dtype
    /// (Splash `indexer_index_keys`). `Err` for a pool without an index
    /// plane. Ownership as [`Self::key_cache_array_raw`].
    #[cfg(target_os = "macos")]
    pub fn index_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        use crate::metal::is_metal_extraction_supported;

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        let buffer = {
            let inner = self.inner_read();
            let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
                format!(
                    "LayerKVPool::index_array_raw: layer_idx {layer_idx} out of range \
                     (num_layers = {})",
                    inner.layers.len()
                )
            })?;
            layer.index.clone().ok_or_else(|| {
                "LayerKVPool::index_array_raw: the pool has no index plane".to_string()
            })?
        };
        let dims = [
            self.num_blocks() as i64,
            self.layout.index_rows as i64,
            self.layout.index_dimension as i64,
        ];
        let dtype_code = bridge_dtype_code(self.index_dtype)?;
        buffer.wrap_mlx_array_view(&dims, dtype_code, "LayerKVPool::index_array_raw")
    }

    /// Wrap the index scale plane of `layer_idx` as a zero-copy view
    /// `[num_blocks, index_rows, index_dimension / 128]` (`UINT8`). `Err` for
    /// a pool without an index scale plane. Ownership as
    /// [`Self::key_cache_array_raw`].
    #[cfg(target_os = "macos")]
    pub fn index_scale_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        use crate::metal::is_metal_extraction_supported;

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        let buffer = {
            let inner = self.inner_read();
            let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
                format!(
                    "LayerKVPool::index_scale_array_raw: layer_idx {layer_idx} out of range \
                     (num_layers = {})",
                    inner.layers.len()
                )
            })?;
            layer.index_scales.clone().ok_or_else(|| {
                "LayerKVPool::index_scale_array_raw: the pool has no index scale plane".to_string()
            })?
        };
        let dims = [
            self.num_blocks() as i64,
            self.layout.index_rows as i64,
            (self.layout.index_dimension / 128) as i64,
        ];
        // Code 5 is `BridgeDType::UINT8` (one UE8M0 scale byte per 128 elems).
        buffer.wrap_mlx_array_view(&dims, 5, "LayerKVPool::index_scale_array_raw")
    }

    /// Clone an owning MLX `array` handle referencing the CUDA K cache plane
    /// for `layer_idx`. The returned handle shares the underlying refcounted
    /// `ArrayDesc` / `allocator::Data` and must be freed via `mlx_array_delete`.
    #[cfg(not(target_os = "macos"))]
    pub fn key_cache_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        Self::ensure_cuda_available()?;
        let inner = self.inner_read();
        let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
            format!(
                "LayerKVPool::key_cache_array_raw: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                inner.layers.len()
            )
        })?;
        layer.key.clone_raw("LayerKVPool::key_cache_array_raw")
    }

    /// Clone an owning MLX `array` handle referencing the CUDA V cache plane
    /// for `layer_idx`. See [`Self::key_cache_array_raw`].
    #[cfg(not(target_os = "macos"))]
    pub fn value_cache_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        Self::ensure_cuda_available()?;
        let inner = self.inner_read();
        let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
            format!(
                "LayerKVPool::value_cache_array_raw: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                inner.layers.len()
            )
        })?;
        layer.value.clone_raw("LayerKVPool::value_cache_array_raw")
    }

    /// Clone an owning MLX `array` handle referencing the CUDA K scale plane
    /// for `layer_idx`. Returns `Err` for a pool without scale planes.
    #[cfg(not(target_os = "macos"))]
    pub fn key_scale_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        self.scale_array_raw(layer_idx, true)
    }

    /// Clone an owning MLX `array` handle referencing the CUDA V scale plane
    /// for `layer_idx`. Returns `Err` for a pool without scale planes.
    #[cfg(not(target_os = "macos"))]
    pub fn value_scale_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        self.scale_array_raw(layer_idx, false)
    }

    #[cfg(not(target_os = "macos"))]
    fn scale_array_raw(
        &self,
        layer_idx: u32,
        key: bool,
    ) -> Result<*mut mlx_sys::mlx_array, String> {
        Self::ensure_cuda_available()?;
        let inner = self.inner_read();
        let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
            format!(
                "LayerKVPool::scale_array_raw: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                inner.layers.len()
            )
        })?;
        let (key_scales, value_scales) = layer.scales.as_ref().ok_or_else(|| {
            format!(
                "LayerKVPool::scale_array_raw: a {:?} pool has no scale planes",
                self.cache_dtype
            )
        })?;
        if key {
            key_scales.clone_raw("LayerKVPool::key_scale_array_raw")
        } else {
            value_scales.clone_raw("LayerKVPool::value_scale_array_raw")
        }
    }

    /// Clone an owning MLX `array` handle referencing the CUDA index plane for
    /// `layer_idx`. Returns `Err` for a pool without an index plane.
    #[cfg(not(target_os = "macos"))]
    pub fn index_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        Self::ensure_cuda_available()?;
        let inner = self.inner_read();
        let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
            format!(
                "LayerKVPool::index_array_raw: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                inner.layers.len()
            )
        })?;
        let index = layer.index.as_ref().ok_or_else(|| {
            "LayerKVPool::index_array_raw: the pool has no index plane".to_string()
        })?;
        index.clone_raw("LayerKVPool::index_array_raw")
    }

    /// Clone an owning MLX `array` handle referencing the CUDA index scale
    /// plane for `layer_idx`. Returns `Err` for a pool without an index scale
    /// plane.
    #[cfg(not(target_os = "macos"))]
    pub fn index_scale_array_raw(&self, layer_idx: u32) -> Result<*mut mlx_sys::mlx_array, String> {
        Self::ensure_cuda_available()?;
        let inner = self.inner_read();
        let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
            format!(
                "LayerKVPool::index_scale_array_raw: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                inner.layers.len()
            )
        })?;
        let index_scales = layer.index_scales.as_ref().ok_or_else(|| {
            "LayerKVPool::index_scale_array_raw: the pool has no index scale plane".to_string()
        })?;
        index_scales.clone_raw("LayerKVPool::index_scale_array_raw")
    }

    /// The K view shape: [`Self::key_cache_shape`], or `[num_blocks,
    /// num_kv_heads, block_size, head_size]` for a page with token-major K.
    pub fn key_view_shape(&self) -> Result<Vec<i64>, String> {
        if self.layout.values_token_major || self.layout.keys_token_major {
            return Ok(self.token_major_shape().to_vec());
        }
        let x = self.cache_pack_factor()?;
        Ok(self.key_cache_shape(x).to_vec())
    }

    /// The V view shape: [`Self::value_cache_shape`], or the token-major K
    /// shape for a token-major page.
    pub fn value_view_shape(&self) -> Vec<i64> {
        if self.layout.values_token_major {
            return self.token_major_shape().to_vec();
        }
        self.value_cache_shape().to_vec()
    }

    fn token_major_shape(&self) -> [i64; 4] {
        let last_dim = if self.cache_dtype == MetalDtype::Nvfp4 {
            (self.config.head_size / 2) as i64
        } else {
            self.config.head_size as i64
        };
        [
            self.num_blocks() as i64,
            self.config.num_kv_heads as i64,
            self.config.block_size as i64,
            last_dim,
        ]
    }

    /// Scale plane view shape `[num_blocks, num_kv_heads, block_size]`.
    pub fn scale_shape(&self) -> [i64; 3] {
        [
            self.num_blocks() as i64,
            self.config.num_kv_heads as i64,
            self.config.block_size as i64,
        ]
    }

    /// Compute the K cache view shape for `layer_idx`. `x` is the
    /// kernel-pack factor (8 for FP16/BF16, 16 for Int8). Pure CPU — pulled
    /// out so unit tests can verify shape correctness without a Metal
    /// host.
    pub fn key_cache_shape(&self, x: u32) -> [i64; 5] {
        [
            self.num_blocks() as i64,
            self.config.num_kv_heads as i64,
            (self.config.head_size / x) as i64,
            self.config.block_size as i64,
            x as i64,
        ]
    }

    /// Compute the V cache view shape for `layer_idx`. Pure CPU — pulled
    /// out so unit tests can verify shape correctness without a Metal
    /// host.
    pub fn value_cache_shape(&self) -> [i64; 4] {
        [
            self.num_blocks() as i64,
            self.config.num_kv_heads as i64,
            self.config.head_size as i64,
            self.config.block_size as i64,
        ]
    }

    /// Compute the kernel-pack factor `x` (8 for FP16/BF16, 16 for Int8).
    /// Mirrors `cache_dtype_layout` but only returns `x`.
    pub fn cache_pack_factor(&self) -> Result<u32, String> {
        Self::cache_dtype_layout(self.cache_dtype).map(|(_, x)| x)
    }

    /// Read the raw bytes for a list of physical blocks from this layer's
    /// K/V buffers back to host. Used by
    /// `PagedKVCacheAdapter::read_kv_range` during cache-hit prefill — the
    /// suffix Q must attend over the cached K/V from the pool, which the
    /// SDPA path needs as MxArrays. This is a host-side read; production
    /// zero-copy gather is a follow-up.
    ///
    /// Returns `(keys_bytes, values_bytes)`:
    /// - `keys_bytes`: concatenation, in `block_ids` order, of each block's
    ///   `key_block_size_bytes()` bytes (vLLM K layout
    ///   `[num_kv_heads, head_size/x, block_size, x]`).
    /// - `values_bytes`: same, but each block is `value_block_size_bytes()`
    ///   bytes (V layout `[num_kv_heads, head_size, block_size]`).
    ///
    /// One blit copy per layer, dispatched up-front; callers can index into
    /// the returned `Vec<u8>` per token without re-blitting. Layout is the
    /// kernel's on-GPU layout — callers convert to logical
    /// `[num_kv_heads, num_tokens, head_size]` themselves.
    ///
    /// # Safety
    /// Pure-bytes copy. The caller must keep `block_ids` valid (each id
    /// `< num_blocks`); out-of-range ids cause an `Err` rather than OOB
    /// reads.
    #[cfg(target_os = "macos")]
    pub fn read_blocks_to_host(
        &self,
        layer_idx: u32,
        block_ids: &[u32],
    ) -> Result<(Vec<u8>, Vec<u8>), String> {
        self.require_vllm_page("LayerKVPool::read_blocks_to_host")?;
        use crate::metal::command_buffer::observe;
        use crate::metal::is_metal_extraction_supported;

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }

        let (layer, num_blocks) = {
            let inner = self.inner_read();
            let Some(layer) = inner.layers.get(layer_idx as usize) else {
                return Err(format!(
                    "LayerKVPool::read_blocks_to_host: layer_idx {} out of range \
                     (num_layers = {})",
                    layer_idx,
                    inner.layers.len()
                ));
            };
            (layer.clone(), inner.num_blocks)
        };
        if block_ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        for &id in block_ids {
            if id >= num_blocks {
                return Err(format!(
                    "LayerKVPool::read_blocks_to_host: block_id {} >= num_blocks {} \
                     (out-of-range physical block)",
                    id, num_blocks
                ));
            }
        }

        let bytes = self.plane_bytes()?;
        // The largest id owns the highest slot, so checking it alone bounds
        // every blit this call encodes.
        if let Some(&max_block_id) = block_ids.iter().max() {
            self.check_slot_fits(
                "LayerKVPool::read_blocks_to_host",
                layer_idx as usize,
                max_block_id,
                &bytes,
            )?;
        }

        let (key_blob, value_blob) = bytes.blob();
        let total_keys = key_blob as usize * block_ids.len();
        let total_values = value_blob as usize * block_ids.len();

        // One shared staging buffer per side, sized for all the requested
        // blocks; per-block, per-plane blits in a single command buffer.
        use crate::metal::MetalState;
        use metal::MTLResourceOptions;
        let state = MetalState::get()?;
        let key_staging = state
            .device
            .try_new_buffer(total_keys as u64, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                "LayerKVPool::read_blocks_to_host: Metal device failed to allocate key staging \
                 buffer"
                    .to_string()
            })?;
        let value_staging = state
            .device
            .try_new_buffer(total_values as u64, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                "LayerKVPool::read_blocks_to_host: Metal device failed to allocate value staging \
                 buffer"
                    .to_string()
            })?;

        let command_buffer = state
            .command_queue
            .try_new_command_buffer()
            .ok_or_else(|| "Metal command queue returned no command buffer".to_string())?;
        let blit_encoder = command_buffer
            .try_new_blit_command_encoder()
            .ok_or_else(|| "Metal command buffer returned no blit encoder".to_string())?;

        for (i, &block_id) in block_ids.iter().enumerate() {
            for (plane, buffer) in layer.planes() {
                let (staging, blob) = if plane.is_key_side() {
                    (&key_staging, key_blob)
                } else {
                    (&value_staging, value_blob)
                };
                blit_encoder.copy_from_buffer(
                    buffer,
                    block_id as u64 * bytes.of(plane),
                    staging,
                    i as u64 * blob + bytes.blob_offset(plane),
                    bytes.of(plane),
                );
            }
        }
        blit_encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();
        // Before the staging buffers are read: an aborted blit leaves them
        // holding uninitialized allocation bytes, which would otherwise be
        // returned as if they were cache contents.
        observe(&command_buffer, "LayerKVPool::read_blocks_to_host")?;

        let mut keys_bytes = vec![0u8; total_keys];
        let mut values_bytes = vec![0u8; total_values];
        // SAFETY: shared staging buffers are CPU-accessible after the blit
        // completes; we copy out before they go out of scope.
        unsafe {
            std::ptr::copy_nonoverlapping(
                key_staging.contents() as *const u8,
                keys_bytes.as_mut_ptr(),
                total_keys,
            );
            std::ptr::copy_nonoverlapping(
                value_staging.contents() as *const u8,
                values_bytes.as_mut_ptr(),
                total_values,
            );
        }
        Ok((keys_bytes, values_bytes))
    }

    #[cfg(not(target_os = "macos"))]
    pub fn read_blocks_to_host(
        &self,
        layer_idx: u32,
        block_ids: &[u32],
    ) -> Result<(Vec<u8>, Vec<u8>), String> {
        self.require_vllm_page("LayerKVPool::read_blocks_to_host")?;
        Self::ensure_cuda_available()?;

        let inner = self.inner_read();
        let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
            format!(
                "LayerKVPool::read_blocks_to_host: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                inner.layers.len()
            )
        })?;
        if block_ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        for &id in block_ids {
            if id >= inner.num_blocks {
                return Err(format!(
                    "LayerKVPool::read_blocks_to_host: block_id {id} >= num_blocks {} \
                     (out-of-range physical block)",
                    inner.num_blocks
                ));
            }
        }

        let bytes = self.plane_bytes()?;
        if let Some(&max_block_id) = block_ids.iter().max() {
            Self::check_slot_fits_cuda_layer(
                "LayerKVPool::read_blocks_to_host",
                layer_idx as usize,
                layer,
                max_block_id,
                &bytes,
            )?;
        }

        let (key_blob, value_blob) = bytes.blob();
        let total_keys_u64 = key_blob
            .checked_mul(block_ids.len() as u64)
            .ok_or_else(|| {
                "LayerKVPool::read_blocks_to_host: key byte size overflow".to_string()
            })?;
        let total_values_u64 = value_blob
            .checked_mul(block_ids.len() as u64)
            .ok_or_else(|| {
                "LayerKVPool::read_blocks_to_host: value byte size overflow".to_string()
            })?;
        let total_keys = usize::try_from(total_keys_u64).map_err(|_| {
            "LayerKVPool::read_blocks_to_host: key byte size overflows usize".to_string()
        })?;
        let total_values = usize::try_from(total_values_u64).map_err(|_| {
            "LayerKVPool::read_blocks_to_host: value byte size overflows usize".to_string()
        })?;

        let mut keys_bytes = vec![0u8; total_keys];
        let mut values_bytes = vec![0u8; total_values];

        let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
        let est_ops = block_ids.len().saturating_mul(6);
        let mut srcs = Vec::with_capacity(est_ops);
        let mut src_offsets = Vec::with_capacity(est_ops);
        let mut host_dsts = Vec::with_capacity(est_ops);
        let mut nbytes = Vec::with_capacity(est_ops);

        for (i, &block_id) in block_ids.iter().enumerate() {
            for (plane, arr) in layer.planes() {
                let plane_len = bytes.of(plane);
                let len = usize::try_from(plane_len).map_err(|_| {
                    format!("LayerKVPool::read_blocks_to_host: {plane:?} size overflows usize")
                })?;
                let src_off = usize::try_from(u64::from(block_id) * plane_len).map_err(|_| {
                    format!("LayerKVPool::read_blocks_to_host: {plane:?} offset overflows usize")
                })?;
                let (dst_base, blob) = if plane.is_key_side() {
                    (keys_bytes.as_mut_ptr(), key_blob)
                } else {
                    (values_bytes.as_mut_ptr(), value_blob)
                };
                let dst_off =
                    usize::try_from(i as u64 * blob + bytes.blob_offset(plane)).map_err(|_| {
                        format!(
                            "LayerKVPool::read_blocks_to_host: {plane:?} host offset overflows usize"
                        )
                    })?;
                srcs.push(arr.as_ptr() as *const mlx_sys::mlx_array);
                src_offsets.push(src_off);
                // SAFETY: `dst_off + len <= total_{keys,values}` because
                // `i < block_ids.len()` and `blob_offset + plane_len <= blob`.
                host_dsts.push(unsafe { dst_base.add(dst_off) } as *mut std::ffi::c_void);
                nbytes.push(len);
            }
        }

        // SAFETY: `inner` read lock keeps every CUDA plane alive, and
        // `keys_bytes` / `values_bytes` live until this synchronized copy returns.
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                srcs.as_ptr(),
                src_offsets.as_ptr(),
                host_dsts.as_ptr(),
                nbytes.as_ptr(),
                srcs.len(),
            )
        };
        if !ok {
            return Err("LayerKVPool::read_blocks_to_host: CUDA D2H batch copy failed".to_string());
        }
        Ok((keys_bytes, values_bytes))
    }

    /// Private-storage blit fallback shared by [`Self::read_block_all_layers`]
    /// and [`Self::read_block_all_layers_into`]. Allocates exactly two staging
    /// buffers (keys and values) for the whole block, blits every layer and
    /// plane into its disjoint window, waits for completion, and observes the
    /// command buffer before returning.
    #[cfg(target_os = "macos")]
    fn blit_block_all_layers_to_staging(
        &self,
        context: &'static str,
        layers: &[LayerPlanes],
        block_id: u32,
        bytes: &PlaneBytes,
    ) -> Result<(Buffer, Buffer), String> {
        use crate::metal::MetalState;
        use crate::metal::command_buffer::observe;
        use metal::MTLResourceOptions;

        let (key_blob, value_blob) = bytes.blob();
        let num_layers = layers.len();

        // Exactly two staging buffers for the whole block; layer `i` owns the
        // blob window at `i * blob_bytes` in each.
        let staging_overflow = |side: &str, per_layer: u64| {
            format!(
                "{context}: {side} staging size overflows u64 \
                 ({per_layer} bytes x {num_layers} layers)"
            )
        };
        let key_staging_size = key_blob
            .checked_mul(num_layers as u64)
            .ok_or_else(|| staging_overflow("key", key_blob))?;
        let value_staging_size = value_blob
            .checked_mul(num_layers as u64)
            .ok_or_else(|| staging_overflow("value", value_blob))?;

        let state = MetalState::get()?;
        let key_staging = state
            .device
            .try_new_buffer(key_staging_size, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                format!("{context}: Metal device failed to allocate key staging buffer")
            })?;
        let value_staging = state
            .device
            .try_new_buffer(value_staging_size, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                format!("{context}: Metal device failed to allocate value staging buffer")
            })?;

        let command_buffer = state
            .command_queue
            .try_new_command_buffer()
            .ok_or_else(|| "Metal command queue returned no command buffer".to_string())?;
        let blit = command_buffer
            .try_new_blit_command_encoder()
            .ok_or_else(|| "Metal command buffer returned no blit encoder".to_string())?;
        for (layer_idx, layer) in layers.iter().enumerate() {
            for (plane, buffer) in layer.planes() {
                let (staging, blob) = if plane.is_key_side() {
                    (&key_staging, key_blob)
                } else {
                    (&value_staging, value_blob)
                };
                blit.copy_from_buffer(
                    buffer,
                    block_id as u64 * bytes.of(plane),
                    staging,
                    layer_idx as u64 * blob + bytes.blob_offset(plane),
                    bytes.of(plane),
                );
            }
        }
        blit.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();
        // Checked before the staging buffers are copied out, so an aborted
        // read exposes no uninitialized bytes to callers.
        observe(&command_buffer, context)?;
        Ok((key_staging, value_staging))
    }

    /// Capture one physical block's native packed bytes for every layer.
    /// Returns `(keys, values)` by layer, byte-identical to
    /// [`Self::read_blocks_to_host`]. Shared buffers are copied on the CPU;
    /// private buffers use one completed staging blit for the whole block.
    ///
    /// The caller must complete prior GPU writes and keep the captured block
    /// pinned and immutable until this call returns. The adapter already flushes
    /// pending pool writes before publishing full blocks. Shared storage then
    /// needs one CPU copy into the writer's owned snapshot; private storage uses
    /// the staging blit below. Neither path lends mutable pool bytes to the SSD
    /// writer.
    ///
    /// Validation (non-empty pool, block-id range, dtype geometry, and that
    /// every layer's buffer is actually long enough to hold the slot) runs
    /// before any Metal command is submitted, so a rejected call issues no
    /// GPU work at all.
    #[cfg(target_os = "macos")]
    pub fn read_block_all_layers(&self, block_id: u32) -> Result<Vec<BlockLayerBytes>, String> {
        use crate::metal::is_metal_extraction_supported;

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        // Clone the layer handles (Metal retains) and snapshot the block
        // count under one read, then drop the lock before any GPU work.
        let (layers, num_blocks) = {
            let inner = self.inner_read();
            (inner.layers.clone(), inner.num_blocks)
        };
        if layers.is_empty() {
            return Err("LayerKVPool::read_block_all_layers: pool has zero layers".to_string());
        }
        if block_id >= num_blocks {
            return Err(format!(
                "LayerKVPool::read_block_all_layers: block_id {} >= num_blocks {} \
                 (out-of-range physical block)",
                block_id, num_blocks
            ));
        }
        let bytes = self.plane_bytes()?;
        let (key_blob, value_blob) = bytes.blob();
        let num_layers = layers.len();
        self.check_slot_fits_all_layers("LayerKVPool::read_block_all_layers", block_id, &bytes)?;

        if layers.iter().all(LayerPlanes::all_shared) {
            let _copy_guard = self
                .restore_staging
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let mut result = Vec::with_capacity(num_layers);
            for layer in &layers {
                let mut keys = vec![0u8; key_blob as usize];
                let mut values = vec![0u8; value_blob as usize];
                for (plane, buffer) in layer.planes() {
                    let blob = if plane.is_key_side() {
                        &mut keys
                    } else {
                        &mut values
                    };
                    let offset = bytes.blob_offset(plane) as usize;
                    let len = bytes.of(plane) as usize;
                    // SAFETY: the shared buffers are retained, their complete
                    // slots were checked above, and the completed-write/pin
                    // contract plus this transfer lease excludes mutation.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (buffer.contents() as *const u8).add(block_id as usize * len),
                            blob[offset..offset + len].as_mut_ptr(),
                            len,
                        );
                    }
                }
                result.push((keys, values));
            }
            return Ok(result);
        }

        let (key_staging, value_staging) = self.blit_block_all_layers_to_staging(
            "LayerKVPool::read_block_all_layers",
            &layers,
            block_id,
            &bytes,
        )?;

        let key_bytes = key_blob as usize;
        let value_bytes = value_blob as usize;
        let mut layers = Vec::with_capacity(num_layers);
        // SAFETY: the shared staging buffers are CPU-accessible now that the
        // blit has completed, they stay alive for this whole loop, and each
        // layer reads its own disjoint window. The cursors walk exactly the
        // `num_layers * blob_bytes` the buffers were allocated at.
        unsafe {
            let mut key_cursor = key_staging.contents() as *const u8;
            let mut value_cursor = value_staging.contents() as *const u8;
            for _ in 0..num_layers {
                let mut keys = vec![0u8; key_bytes];
                let mut values = vec![0u8; value_bytes];
                std::ptr::copy_nonoverlapping(key_cursor, keys.as_mut_ptr(), key_bytes);
                std::ptr::copy_nonoverlapping(value_cursor, values.as_mut_ptr(), value_bytes);
                key_cursor = key_cursor.add(key_bytes);
                value_cursor = value_cursor.add(value_bytes);
                layers.push((keys, values));
            }
        }
        Ok(layers)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn read_block_all_layers(&self, block_id: u32) -> Result<Vec<BlockLayerBytes>, String> {
        Self::ensure_cuda_available()?;
        let inner = self.inner_read();
        if inner.layers.is_empty() {
            return Err("LayerKVPool::read_block_all_layers: pool has zero layers".to_string());
        }
        if block_id >= inner.num_blocks {
            return Err(format!(
                "LayerKVPool::read_block_all_layers: block_id {block_id} >= num_blocks {} \
                 (out-of-range physical block)",
                inner.num_blocks
            ));
        }
        let bytes = self.plane_bytes()?;
        let (key_blob, value_blob) = bytes.blob();
        let key_bytes = usize::try_from(key_blob).map_err(|_| {
            "LayerKVPool::read_block_all_layers: key blob size overflows usize".to_string()
        })?;
        let value_bytes = usize::try_from(value_blob).map_err(|_| {
            "LayerKVPool::read_block_all_layers: value blob size overflows usize".to_string()
        })?;
        for (layer_idx, layer) in inner.layers.iter().enumerate() {
            Self::check_slot_fits_cuda_layer(
                "LayerKVPool::read_block_all_layers",
                layer_idx,
                layer,
                block_id,
                &bytes,
            )?;
        }

        let num_layers = inner.layers.len();
        let mut result: Vec<BlockLayerBytes> = (0..num_layers)
            .map(|_| (vec![0u8; key_bytes], vec![0u8; value_bytes]))
            .collect();

        let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
        let est_ops = num_layers.saturating_mul(6);
        let mut srcs = Vec::with_capacity(est_ops);
        let mut src_offsets = Vec::with_capacity(est_ops);
        let mut host_dsts = Vec::with_capacity(est_ops);
        let mut nbytes = Vec::with_capacity(est_ops);

        for (layer, (keys, values)) in inner.layers.iter().zip(result.iter_mut()) {
            for (plane, arr) in layer.planes() {
                let plane_len = bytes.of(plane);
                let len = usize::try_from(plane_len).map_err(|_| {
                    format!("LayerKVPool::read_block_all_layers: {plane:?} size overflows usize")
                })?;
                let src_off = usize::try_from(u64::from(block_id) * plane_len).map_err(|_| {
                    format!("LayerKVPool::read_block_all_layers: {plane:?} offset overflows usize")
                })?;
                let dst_off = usize::try_from(bytes.blob_offset(plane)).map_err(|_| {
                    format!(
                        "LayerKVPool::read_block_all_layers: {plane:?} blob offset overflows usize"
                    )
                })?;
                let dst_base = if plane.is_key_side() {
                    keys.as_mut_ptr()
                } else {
                    values.as_mut_ptr()
                };
                srcs.push(arr.as_ptr() as *const mlx_sys::mlx_array);
                src_offsets.push(src_off);
                // SAFETY: `dst_off + len <= {key,value}_bytes` by `PlaneBytes::blob`.
                host_dsts.push(unsafe { dst_base.add(dst_off) } as *mut std::ffi::c_void);
                nbytes.push(len);
            }
        }

        // SAFETY: `inner` read lock keeps every CUDA plane alive and `result`
        // buffers remain pinned at their addresses until this synchronized copy returns.
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                srcs.as_ptr(),
                src_offsets.as_ptr(),
                host_dsts.as_ptr(),
                nbytes.as_ptr(),
                srcs.len(),
            )
        };
        if !ok {
            return Err(
                "LayerKVPool::read_block_all_layers: CUDA D2H batch copy failed".to_string(),
            );
        }
        Ok(result)
    }

    /// Capture one physical block's native packed bytes for every layer directly
    /// into caller-owned flat buffer `dst` with zero per-layer allocations.
    ///
    /// `dst.len()` must equal `num_layers * (key_blob + value_blob)`. Layer `l`
    /// occupies `[l * (k + v) .. (l + 1) * (k + v))`, with keys at `[0..k)` and
    /// values at `[k..k + v)` — byte-identical to flattening
    /// [`Self::read_block_all_layers`].
    ///
    /// Shared buffers are copied directly on the CPU into `dst`; private buffers
    /// use the two-staging-buffer blit path and copy directly from staging into
    /// `dst`. All validation and command-buffer observation run before writing
    /// any byte of `dst`.
    #[cfg(target_os = "macos")]
    pub fn read_block_all_layers_into(&self, block_id: u32, dst: &mut [u8]) -> Result<(), String> {
        // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, and
        // `read_block_all_layers_into_uninit` never writes uninitialized bytes into `dst`.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr() as *mut std::mem::MaybeUninit<u8>,
                dst.len(),
            )
        };
        self.read_block_all_layers_into_uninit(block_id, dst_uninit)
    }

    #[cfg(target_os = "macos")]
    fn read_block_all_layers_into_uninit(
        &self,
        block_id: u32,
        dst: &mut [std::mem::MaybeUninit<u8>],
    ) -> Result<(), String> {
        use crate::metal::is_metal_extraction_supported;

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        // Keep the pool read lock held across validation and the shared-memory
        // host memcpy (or private-pool blit encoding/wait) without cloning
        // `LayerPlanes`, so no cloned `MTL::Buffer` handles can outlive a
        // concurrent `resize_metal_layers` swap.
        let inner = self.inner_read();
        let layers = &inner.layers;
        let num_blocks = inner.num_blocks;
        if layers.is_empty() {
            return Err(
                "LayerKVPool::read_block_all_layers_into: pool has zero layers".to_string(),
            );
        }
        if block_id >= num_blocks {
            return Err(format!(
                "LayerKVPool::read_block_all_layers_into: block_id {} >= num_blocks {} \
                 (out-of-range physical block)",
                block_id, num_blocks
            ));
        }
        let bytes = self.plane_bytes()?;
        let (key_blob, value_blob) = bytes.blob();
        let num_layers = layers.len();
        let per_layer_bytes = key_blob.checked_add(value_blob).ok_or_else(|| {
            format!(
                "LayerKVPool::read_block_all_layers_into: per-layer size overflows u64 \
                 (key_blob={key_blob}, value_blob={value_blob})"
            )
        })?;
        let expected_len_u64 = per_layer_bytes
            .checked_mul(num_layers as u64)
            .ok_or_else(|| {
                format!(
                    "LayerKVPool::read_block_all_layers_into: total block size overflows u64 \
                     ({per_layer_bytes} bytes x {num_layers} layers)"
                )
            })?;
        let expected_len = usize::try_from(expected_len_u64).map_err(|_| {
            format!(
                "LayerKVPool::read_block_all_layers_into: total block size {expected_len_u64} \
                 overflows usize"
            )
        })?;
        if dst.len() != expected_len {
            return Err(format!(
                "LayerKVPool::read_block_all_layers_into: destination length {} != expected {} \
                 ({num_layers} layers x ({key_blob} + {value_blob}) bytes)",
                dst.len(),
                expected_len
            ));
        }
        for (layer_idx, layer) in layers.iter().enumerate() {
            if (bytes.scale > 0) != layer.scales.is_some()
                || (bytes.index > 0) != layer.index.is_some()
            {
                return Err(format!(
                    "LayerKVPool::read_block_all_layers_into: layer {layer_idx} plane layout \
                     mismatch against PlaneBytes"
                ));
            }
            Self::check_slot_fits_layer(
                "LayerKVPool::read_block_all_layers_into",
                layer_idx,
                layer,
                block_id,
                &bytes,
            )?;
        }

        let key_bytes = key_blob as usize;
        let value_bytes = value_blob as usize;
        let layer_stride = key_bytes + value_bytes;

        if layers.iter().all(LayerPlanes::all_shared) {
            // Canonical lock ordering (`inner_read()` -> `restore_staging`),
            // matching `write_blocks_all_layers` and `write_block_all_layers`.
            let _copy_guard = self
                .restore_staging
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for (layer_idx, layer) in layers.iter().enumerate() {
                let layer_dst = &mut dst[layer_idx * layer_stride..(layer_idx + 1) * layer_stride];
                let (key_dst, value_dst) = layer_dst.split_at_mut(key_bytes);
                for (plane, buffer) in layer.planes() {
                    let blob = if plane.is_key_side() {
                        &mut *key_dst
                    } else {
                        &mut *value_dst
                    };
                    let offset = bytes.blob_offset(plane) as usize;
                    let len = bytes.of(plane) as usize;
                    // SAFETY: `inner_read()` pins the shared buffers, their
                    // complete slots and plane presence were checked above
                    // (partitioning `[0..key_bytes)` and `[0..value_bytes)` with
                    // zero gaps), `dst.len()` matches `num_layers * (key_bytes +
                    // value_bytes)`, and writing through `*mut u8` initializes
                    // every byte of `dst` without creating `&mut [u8]` over
                    // uninitialized memory.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (buffer.contents() as *const u8).add(block_id as usize * len),
                            blob[offset..offset + len].as_mut_ptr() as *mut u8,
                            len,
                        );
                    }
                }
            }
            return Ok(());
        }

        let (key_staging, value_staging) = self.blit_block_all_layers_to_staging(
            "LayerKVPool::read_block_all_layers_into",
            layers,
            block_id,
            &bytes,
        )?;
        drop(inner);

        // SAFETY: the shared staging buffers are CPU-accessible now that the
        // blit has completed, they stay alive for this whole loop, every plane
        // of every layer was blitted into its disjoint window, and each layer
        // initializes its exact disjoint slice of `dst` (`num_layers *
        // (key_bytes + value_bytes)` bytes).
        unsafe {
            let mut key_cursor = key_staging.contents() as *const u8;
            let mut value_cursor = value_staging.contents() as *const u8;
            let mut dst_cursor = dst.as_mut_ptr() as *mut u8;
            for _ in 0..num_layers {
                std::ptr::copy_nonoverlapping(key_cursor, dst_cursor, key_bytes);
                dst_cursor = dst_cursor.add(key_bytes);
                std::ptr::copy_nonoverlapping(value_cursor, dst_cursor, value_bytes);
                dst_cursor = dst_cursor.add(value_bytes);
                key_cursor = key_cursor.add(key_bytes);
                value_cursor = value_cursor.add(value_bytes);
            }
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn read_block_all_layers_into(&self, block_id: u32, dst: &mut [u8]) -> Result<(), String> {
        Self::ensure_cuda_available()?;
        let inner = self.inner_read();
        if inner.layers.is_empty() {
            return Err(
                "LayerKVPool::read_block_all_layers_into: pool has zero layers".to_string(),
            );
        }
        if block_id >= inner.num_blocks {
            return Err(format!(
                "LayerKVPool::read_block_all_layers_into: block_id {block_id} >= num_blocks {} \
                 (out-of-range physical block)",
                inner.num_blocks
            ));
        }
        let bytes = self.plane_bytes()?;
        let (key_blob, value_blob) = bytes.blob();
        let num_layers = inner.layers.len();
        let per_layer_bytes = key_blob.checked_add(value_blob).ok_or_else(|| {
            format!(
                "LayerKVPool::read_block_all_layers_into: per-layer size overflows u64 \
                 (key_blob={key_blob}, value_blob={value_blob})"
            )
        })?;
        let expected_len_u64 = per_layer_bytes
            .checked_mul(num_layers as u64)
            .ok_or_else(|| {
                format!(
                    "LayerKVPool::read_block_all_layers_into: total block size overflows u64 \
                     ({per_layer_bytes} bytes x {num_layers} layers)"
                )
            })?;
        let expected_len = usize::try_from(expected_len_u64).map_err(|_| {
            format!(
                "LayerKVPool::read_block_all_layers_into: total block size {expected_len_u64} \
                 overflows usize"
            )
        })?;
        if dst.len() != expected_len {
            return Err(format!(
                "LayerKVPool::read_block_all_layers_into: destination length {} != expected {} \
                 ({num_layers} layers x ({key_blob} + {value_blob}) bytes)",
                dst.len(),
                expected_len
            ));
        }
        for (layer_idx, layer) in inner.layers.iter().enumerate() {
            Self::check_slot_fits_cuda_layer(
                "LayerKVPool::read_block_all_layers_into",
                layer_idx,
                layer,
                block_id,
                &bytes,
            )?;
        }

        let key_bytes = usize::try_from(key_blob).map_err(|_| {
            "LayerKVPool::read_block_all_layers_into: key blob overflows usize".to_string()
        })?;
        let layer_stride = usize::try_from(per_layer_bytes).map_err(|_| {
            "LayerKVPool::read_block_all_layers_into: layer stride overflows usize".to_string()
        })?;

        let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
        let est_ops = num_layers.saturating_mul(6);
        let mut srcs = Vec::with_capacity(est_ops);
        let mut src_offsets = Vec::with_capacity(est_ops);
        let mut host_dsts = Vec::with_capacity(est_ops);
        let mut nbytes = Vec::with_capacity(est_ops);

        let dst_base = dst.as_mut_ptr();
        for (layer_idx, layer) in inner.layers.iter().enumerate() {
            let layer_base = layer_idx * layer_stride;
            for (plane, arr) in layer.planes() {
                let plane_len = bytes.of(plane);
                let len = usize::try_from(plane_len).map_err(|_| {
                    format!(
                        "LayerKVPool::read_block_all_layers_into: {plane:?} size overflows usize"
                    )
                })?;
                let src_off = usize::try_from(u64::from(block_id) * plane_len).map_err(|_| {
                    format!(
                        "LayerKVPool::read_block_all_layers_into: {plane:?} offset overflows usize"
                    )
                })?;
                let side_offset = if plane.is_key_side() { 0 } else { key_bytes };
                let blob_off = usize::try_from(bytes.blob_offset(plane)).map_err(|_| {
                    format!(
                        "LayerKVPool::read_block_all_layers_into: {plane:?} blob offset overflows \
                         usize"
                    )
                })?;
                let dst_off = layer_base + side_offset + blob_off;
                srcs.push(arr.as_ptr() as *const mlx_sys::mlx_array);
                src_offsets.push(src_off);
                // SAFETY: `dst.len() == num_layers * (key_bytes + value_bytes)` was
                // validated above and every plane window is disjoint within `dst`.
                host_dsts.push(unsafe { dst_base.add(dst_off) } as *mut std::ffi::c_void);
                nbytes.push(len);
            }
        }

        // SAFETY: `inner` read lock keeps every CUDA plane alive and `dst` is
        // exclusively borrowed through completion of this synchronized copy.
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                srcs.as_ptr(),
                src_offsets.as_ptr(),
                host_dsts.as_ptr(),
                nbytes.as_ptr(),
                srcs.len(),
            )
        };
        if !ok {
            return Err(
                "LayerKVPool::read_block_all_layers_into: CUDA D2H batch copy failed".to_string(),
            );
        }
        Ok(())
    }

    /// Capture multiple physical blocks' native packed bytes for every layer directly
    /// into caller-owned flat buffer `dst` in one batched transfer.
    ///
    /// `dst.len()` must equal `block_ids.len() * num_layers * (key_blob + value_blob)`.
    /// Byte layout is identical to calling [`Self::read_block_all_layers_into`] for each
    /// `block_id` into `&mut dst[i * block_stride .. (i + 1) * block_stride]`.
    #[cfg(target_os = "macos")]
    pub fn read_blocks_all_layers_into(
        &self,
        block_ids: &[u32],
        dst: &mut [u8],
    ) -> Result<(), String> {
        // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, and
        // `read_blocks_all_layers_into_uninit` never writes uninitialized bytes
        // into `dst`.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr() as *mut std::mem::MaybeUninit<u8>,
                dst.len(),
            )
        };
        self.read_blocks_all_layers_into_uninit(block_ids, dst_uninit)
    }

    /// Like [`Self::read_blocks_all_layers_into`], but accepts an uninitialized
    /// destination slice so callers avoid zero-faulting multi-MiB host buffers
    /// before Metal shared-buffer copies / staging blits overwrite every byte.
    ///
    /// On `Ok(())`, every byte in `dst` is guaranteed initialized.
    #[cfg(target_os = "macos")]
    pub fn read_blocks_all_layers_into_uninit(
        &self,
        block_ids: &[u32],
        dst: &mut [std::mem::MaybeUninit<u8>],
    ) -> Result<(), String> {
        let (num_layers, num_blocks) = {
            let inner = self.inner_read();
            (inner.layers.len(), inner.num_blocks)
        };
        if num_layers == 0 {
            return Err(
                "LayerKVPool::read_blocks_all_layers_into: pool has zero layers".to_string(),
            );
        }
        for &block_id in block_ids {
            if block_id >= num_blocks {
                return Err(format!(
                    "LayerKVPool::read_blocks_all_layers_into: block_id {block_id} >= num_blocks \
                     {num_blocks} (out-of-range physical block)"
                ));
            }
        }
        let bytes = self.plane_bytes()?;
        let (key_blob, value_blob) = bytes.blob();
        let per_layer_bytes = key_blob.checked_add(value_blob).ok_or_else(|| {
            format!(
                "LayerKVPool::read_blocks_all_layers_into: per-layer size overflows u64 \
                 (key_blob={key_blob}, value_blob={value_blob})"
            )
        })?;
        let block_stride_u64 = per_layer_bytes
            .checked_mul(num_layers as u64)
            .ok_or_else(|| {
                format!(
                    "LayerKVPool::read_blocks_all_layers_into: block size overflows u64 \
                     ({per_layer_bytes} bytes x {num_layers} layers)"
                )
            })?;
        let expected_len_u64 = block_stride_u64
            .checked_mul(block_ids.len() as u64)
            .ok_or_else(|| {
                format!(
                    "LayerKVPool::read_blocks_all_layers_into: total size overflows u64 \
                     ({block_stride_u64} bytes x {} blocks)",
                    block_ids.len()
                )
            })?;
        let block_stride = usize::try_from(block_stride_u64).map_err(|_| {
            format!(
                "LayerKVPool::read_blocks_all_layers_into: block size {block_stride_u64} \
                 overflows usize"
            )
        })?;
        let expected_len = usize::try_from(expected_len_u64).map_err(|_| {
            format!(
                "LayerKVPool::read_blocks_all_layers_into: total size {expected_len_u64} \
                 overflows usize"
            )
        })?;
        if dst.len() != expected_len {
            return Err(format!(
                "LayerKVPool::read_blocks_all_layers_into: destination length {} != expected {} \
                 ({} blocks x {num_layers} layers x ({key_blob} + {value_blob}) bytes)",
                dst.len(),
                expected_len,
                block_ids.len()
            ));
        }
        if block_ids.is_empty() {
            return Ok(());
        }
        for (slot_idx, &block_id) in block_ids.iter().enumerate() {
            let start = slot_idx * block_stride;
            self.read_block_all_layers_into_uninit(
                block_id,
                &mut dst[start..start + block_stride],
            )?;
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn read_blocks_all_layers_into(
        &self,
        block_ids: &[u32],
        dst: &mut [u8],
    ) -> Result<(), String> {
        // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, and
        // `read_blocks_all_layers_into_uninit_impl` never writes uninitialized
        // bytes into `dst`.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr() as *mut std::mem::MaybeUninit<u8>,
                dst.len(),
            )
        };
        self.read_blocks_all_layers_into_uninit_impl(
            "LayerKVPool::read_blocks_all_layers_into",
            block_ids,
            dst_uninit,
            false,
        )
    }

    /// Like [`Self::read_blocks_all_layers_into`], but writes directly into an
    /// uninitialized slice via `mlx_cuda_kv_copy_d2h_batch` so callers avoid
    /// zero-faulting multi-MiB host buffers before GPU D2H overwrites every byte.
    ///
    /// On `Ok(())`, every byte in `dst` is guaranteed initialized.
    #[cfg(not(target_os = "macos"))]
    pub fn read_blocks_all_layers_into_uninit(
        &self,
        block_ids: &[u32],
        dst: &mut [std::mem::MaybeUninit<u8>],
    ) -> Result<(), String> {
        self.read_blocks_all_layers_into_uninit_impl(
            "LayerKVPool::read_blocks_all_layers_into_uninit",
            block_ids,
            dst,
            true,
        )
    }

    #[cfg(not(target_os = "macos"))]
    fn read_blocks_all_layers_into_uninit_impl(
        &self,
        context: &str,
        block_ids: &[u32],
        dst: &mut [std::mem::MaybeUninit<u8>],
        zero_before_fallback: bool,
    ) -> Result<(), String> {
        Self::ensure_cuda_available()?;
        let inner = self.inner_read();
        if inner.layers.is_empty() {
            return Err(format!("{context}: pool has zero layers"));
        }
        for &block_id in block_ids {
            if block_id >= inner.num_blocks {
                return Err(format!(
                    "{context}: block_id {block_id} >= num_blocks {} (out-of-range physical block)",
                    inner.num_blocks
                ));
            }
        }
        let bytes = self.plane_bytes()?;
        let (key_blob, value_blob) = bytes.blob();
        let num_layers = inner.layers.len();
        let per_layer_bytes = key_blob.checked_add(value_blob).ok_or_else(|| {
            format!(
                "{context}: per-layer size overflows u64 \
                 (key_blob={key_blob}, value_blob={value_blob})"
            )
        })?;
        let block_stride_u64 = per_layer_bytes
            .checked_mul(num_layers as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: block size overflows u64 \
                     ({per_layer_bytes} bytes x {num_layers} layers)"
                )
            })?;
        let expected_len_u64 = block_stride_u64
            .checked_mul(block_ids.len() as u64)
            .ok_or_else(|| {
                format!(
                    "{context}: total size overflows u64 \
                     ({block_stride_u64} bytes x {} blocks)",
                    block_ids.len()
                )
            })?;
        let block_stride = usize::try_from(block_stride_u64)
            .map_err(|_| format!("{context}: block size {block_stride_u64} overflows usize"))?;
        let expected_len = usize::try_from(expected_len_u64)
            .map_err(|_| format!("{context}: total size {expected_len_u64} overflows usize"))?;
        if dst.len() != expected_len {
            return Err(format!(
                "{context}: destination length {} != expected {} \
                 ({} blocks x {num_layers} layers x ({key_blob} + {value_blob}) bytes)",
                dst.len(),
                expected_len,
                block_ids.len()
            ));
        }
        if block_ids.is_empty() {
            return Ok(());
        }
        if let Some(&max_block_id) = block_ids.iter().max() {
            for (layer_idx, layer) in inner.layers.iter().enumerate() {
                Self::check_slot_fits_cuda_layer(context, layer_idx, layer, max_block_id, &bytes)?;
            }
        }

        let key_bytes = usize::try_from(key_blob)
            .map_err(|_| format!("{context}: key blob overflows usize"))?;
        let layer_stride = usize::try_from(per_layer_bytes)
            .map_err(|_| format!("{context}: layer stride overflows usize"))?;

        let ok = {
            let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
            let est_ops = block_ids.len().saturating_mul(num_layers).saturating_mul(6);
            let mut srcs = Vec::with_capacity(est_ops);
            let mut src_offsets = Vec::with_capacity(est_ops);
            let mut host_dsts = Vec::with_capacity(est_ops);
            let mut nbytes = Vec::with_capacity(est_ops);

            let dst_base = dst.as_mut_ptr() as *mut u8;
            let mut written_bytes: usize = 0;
            for (slot_idx, &block_id) in block_ids.iter().enumerate() {
                let block_base = slot_idx * block_stride;
                for (layer_idx, layer) in inner.layers.iter().enumerate() {
                    let layer_base = block_base + layer_idx * layer_stride;
                    for (plane, arr) in layer.planes() {
                        let plane_len = bytes.of(plane);
                        let len = usize::try_from(plane_len)
                            .map_err(|_| format!("{context}: {plane:?} size overflows usize"))?;
                        let src_off = usize::try_from(u64::from(block_id) * plane_len)
                            .map_err(|_| format!("{context}: {plane:?} offset overflows usize"))?;
                        let side_offset = if plane.is_key_side() { 0 } else { key_bytes };
                        let blob_off = usize::try_from(bytes.blob_offset(plane)).map_err(|_| {
                            format!("{context}: {plane:?} blob offset overflows usize")
                        })?;
                        let dst_off = layer_base + side_offset + blob_off;
                        srcs.push(arr.as_ptr() as *const mlx_sys::mlx_array);
                        src_offsets.push(src_off);
                        // SAFETY: `dst.len() == block_ids.len() * num_layers * (key_bytes + value_bytes)`
                        // was validated above and every `(block, layer, plane)` window is disjoint
                        // within `dst`.
                        host_dsts.push(unsafe { dst_base.add(dst_off) } as *mut std::ffi::c_void);
                        nbytes.push(len);
                        written_bytes = written_bytes.checked_add(len).ok_or_else(|| {
                            format!("{context}: written byte count overflows usize")
                        })?;
                    }
                }
            }
            if written_bytes != expected_len {
                return Err(format!(
                    "{context}: internal plane coverage mismatch ({written_bytes} != {expected_len})"
                ));
            }

            // SAFETY: `inner` read lock keeps every CUDA plane alive, `dst` is
            // exclusively borrowed through completion of this synchronized copy,
            // and the disjoint descriptors cover every byte `[0..expected_len)`.
            unsafe {
                mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                    srcs.as_ptr(),
                    src_offsets.as_ptr(),
                    host_dsts.as_ptr(),
                    nbytes.as_ptr(),
                    srcs.len(),
                )
            }
        };
        if ok {
            return Ok(());
        }
        drop(inner);
        // SAFETY: when `zero_before_fallback` is true, zero-initializing all
        // `dst.len()` bytes makes the `&mut [u8]` slice sound before calling
        // `read_block_all_layers_into`; when false, `dst` came from `&mut [u8]`.
        let init_dst = unsafe {
            if zero_before_fallback {
                std::ptr::write_bytes(dst.as_mut_ptr(), 0, dst.len());
            }
            std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len())
        };
        for (slot_idx, &block_id) in block_ids.iter().enumerate() {
            let start = slot_idx * block_stride;
            self.read_block_all_layers_into(block_id, &mut init_dst[start..start + block_stride])?;
        }
        Ok(())
    }

    /// Restore raw cache-layout bytes for physical blocks in one layer.
    ///
    /// This is the exact inverse of [`Self::read_blocks_to_host`]. The input
    /// bytes use the native paged-cache layouts (packed K and vLLM V), not a
    /// logical token-major tensor. Both buffers must contain exactly one
    /// block-sized region per `block_ids` entry. Validation happens before
    /// any Metal command is submitted, so malformed/corrupt cold-cache data
    /// cannot partially overwrite the pool.
    #[cfg(target_os = "macos")]
    pub fn write_blocks_from_host(
        &self,
        layer_idx: u32,
        block_ids: &[u32],
        keys_bytes: &[u8],
        values_bytes: &[u8],
    ) -> Result<(), String> {
        self.require_vllm_page("LayerKVPool::write_blocks_from_host")?;
        use crate::metal::command_buffer::observe;
        use crate::metal::{MetalState, is_metal_extraction_supported};
        use metal::MTLResourceOptions;

        if !is_metal_extraction_supported() {
            return Err("Metal GPU not available".to_string());
        }
        let (layer, num_blocks) = {
            let inner = self.inner_read();
            let Some(layer) = inner.layers.get(layer_idx as usize) else {
                return Err(format!(
                    "LayerKVPool::write_blocks_from_host: layer_idx {} out of range \
                     (num_layers = {})",
                    layer_idx,
                    inner.layers.len()
                ));
            };
            (layer.clone(), inner.num_blocks)
        };
        for &id in block_ids {
            if id >= num_blocks {
                return Err(format!(
                    "LayerKVPool::write_blocks_from_host: block_id {} >= num_blocks {}",
                    id, num_blocks
                ));
            }
        }

        let bytes = self.plane_bytes()?;
        let (key_blob, value_blob) = bytes.blob();
        let expected_keys = key_blob as usize * block_ids.len();
        let expected_values = value_blob as usize * block_ids.len();
        if keys_bytes.len() != expected_keys || values_bytes.len() != expected_values {
            return Err(format!(
                "LayerKVPool::write_blocks_from_host: byte length mismatch (keys {} != {}, values {} != {})",
                keys_bytes.len(),
                expected_keys,
                values_bytes.len(),
                expected_values
            ));
        }
        if block_ids.is_empty() {
            return Ok(());
        }
        // The largest id owns the highest slot, so checking it alone bounds
        // every blit this call encodes. Placed before the first blit is
        // encoded, like every other rejection here, so a pool too small for
        // the transfer is left bit-for-bit unmodified.
        if let Some(&max_block_id) = block_ids.iter().max() {
            self.check_slot_fits(
                "LayerKVPool::write_blocks_from_host",
                layer_idx as usize,
                max_block_id,
                &bytes,
            )?;
        }

        let state = MetalState::get()?;
        let key_staging = state
            .device
            .try_new_buffer_with_slice(keys_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                "LayerKVPool::write_blocks_from_host: Metal device failed to allocate key \
                 staging buffer"
                    .to_string()
            })?;
        let value_staging = state
            .device
            .try_new_buffer_with_slice(values_bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| {
                "LayerKVPool::write_blocks_from_host: Metal device failed to allocate value \
                 staging buffer"
                    .to_string()
            })?;
        let command_buffer = state
            .command_queue
            .try_new_command_buffer()
            .ok_or_else(|| "Metal command queue returned no command buffer".to_string())?;
        let blit = command_buffer
            .try_new_blit_command_encoder()
            .ok_or_else(|| "Metal command buffer returned no blit encoder".to_string())?;
        for (i, &block_id) in block_ids.iter().enumerate() {
            for (plane, buffer) in layer.planes() {
                let (staging, blob) = if plane.is_key_side() {
                    (&key_staging, key_blob)
                } else {
                    (&value_staging, value_blob)
                };
                blit.copy_from_buffer(
                    staging,
                    i as u64 * blob + bytes.blob_offset(plane),
                    buffer,
                    block_id as u64 * bytes.of(plane),
                    bytes.of(plane),
                );
            }
        }
        blit.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();
        observe(&command_buffer, "LayerKVPool::write_blocks_from_host")
    }

    #[cfg(not(target_os = "macos"))]
    pub fn write_blocks_from_host(
        &self,
        layer_idx: u32,
        block_ids: &[u32],
        keys_bytes: &[u8],
        values_bytes: &[u8],
    ) -> Result<(), String> {
        self.require_vllm_page("LayerKVPool::write_blocks_from_host")?;
        Self::ensure_cuda_available()?;

        let inner = self.inner_read();
        let layer = inner.layers.get(layer_idx as usize).ok_or_else(|| {
            format!(
                "LayerKVPool::write_blocks_from_host: layer_idx {layer_idx} out of range \
                 (num_layers = {})",
                inner.layers.len()
            )
        })?;
        for &id in block_ids {
            if id >= inner.num_blocks {
                return Err(format!(
                    "LayerKVPool::write_blocks_from_host: block_id {id} >= num_blocks {}",
                    inner.num_blocks
                ));
            }
        }

        let bytes = self.plane_bytes()?;
        let (key_blob, value_blob) = bytes.blob();
        let expected_keys_u64 = key_blob
            .checked_mul(block_ids.len() as u64)
            .ok_or_else(|| {
                "LayerKVPool::write_blocks_from_host: key byte size overflow".to_string()
            })?;
        let expected_values_u64 =
            value_blob
                .checked_mul(block_ids.len() as u64)
                .ok_or_else(|| {
                    "LayerKVPool::write_blocks_from_host: value byte size overflow".to_string()
                })?;
        let expected_keys = usize::try_from(expected_keys_u64).map_err(|_| {
            "LayerKVPool::write_blocks_from_host: key byte size overflows usize".to_string()
        })?;
        let expected_values = usize::try_from(expected_values_u64).map_err(|_| {
            "LayerKVPool::write_blocks_from_host: value byte size overflows usize".to_string()
        })?;
        if keys_bytes.len() != expected_keys || values_bytes.len() != expected_values {
            return Err(format!(
                "LayerKVPool::write_blocks_from_host: byte length mismatch (keys {} != {}, values {} != {})",
                keys_bytes.len(),
                expected_keys,
                values_bytes.len(),
                expected_values
            ));
        }
        if block_ids.is_empty() {
            return Ok(());
        }
        if let Some(&max_block_id) = block_ids.iter().max() {
            Self::check_slot_fits_cuda_layer(
                "LayerKVPool::write_blocks_from_host",
                layer_idx as usize,
                layer,
                max_block_id,
                &bytes,
            )?;
        }

        let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
        let est_ops = block_ids.len().saturating_mul(6);
        let mut dsts = Vec::with_capacity(est_ops);
        let mut dst_offsets = Vec::with_capacity(est_ops);
        let mut host_srcs = Vec::with_capacity(est_ops);
        let mut nbytes = Vec::with_capacity(est_ops);

        for (i, &block_id) in block_ids.iter().enumerate() {
            for (plane, arr) in layer.planes() {
                let plane_len = bytes.of(plane);
                let len = usize::try_from(plane_len).map_err(|_| {
                    format!("LayerKVPool::write_blocks_from_host: {plane:?} size overflows usize")
                })?;
                let dst_off = usize::try_from(u64::from(block_id) * plane_len).map_err(|_| {
                    format!("LayerKVPool::write_blocks_from_host: {plane:?} offset overflows usize")
                })?;
                let (src_base, blob) = if plane.is_key_side() {
                    (keys_bytes.as_ptr(), key_blob)
                } else {
                    (values_bytes.as_ptr(), value_blob)
                };
                let src_off =
                    usize::try_from(i as u64 * blob + bytes.blob_offset(plane)).map_err(|_| {
                        format!(
                            "LayerKVPool::write_blocks_from_host: {plane:?} host offset overflows \
                             usize"
                        )
                    })?;
                dsts.push(arr.as_ptr());
                dst_offsets.push(dst_off);
                // SAFETY: `src_off + len <= expected_{keys,values}` validated above.
                host_srcs.push(unsafe { src_base.add(src_off) } as *const std::ffi::c_void);
                nbytes.push(len);
            }
        }

        // SAFETY: `inner` read lock keeps every CUDA plane alive and caller slices
        // stay live through completion of this synchronized H2D batch copy.
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_h2d_batch(
                dsts.as_ptr(),
                dst_offsets.as_ptr(),
                host_srcs.as_ptr(),
                nbytes.as_ptr(),
                dsts.len(),
            )
        };
        if !ok {
            return Err(
                "LayerKVPool::write_blocks_from_host: CUDA H2D batch copy failed".to_string(),
            );
        }
        Ok(())
    }

    /// Restore one physical block's native packed bytes for every layer.
    /// `layers[i]` supplies `(keys, values)` for layer `i` and must cover the
    /// complete pool geometry. Uses the same CPU/shared or GPU/private path as
    /// [`Self::write_blocks_all_layers`].
    ///
    /// # Partial-overwrite invariant
    ///
    /// Every check — layer count, block-id range, *each* layer's key and
    /// value byte length, and *each* layer's buffer being long enough to hold
    /// the slot — completes before the first CPU copy or blit. A call
    /// rejected by *validation* therefore leaves the pool bit-for-bit
    /// unmodified rather than half-written. This is the whole safety story for
    /// corrupt cold-cache data: a pool holding the first `k` layers of one
    /// prefix and the remaining layers of another decodes to wrong tokens with
    /// no error anywhere.
    ///
    /// On the private-buffer fallback, a command-buffer failure carries no
    /// such guarantee — the blits were
    /// already submitted, and an aborted buffer may have applied some layers
    /// and not others. What every `Err` from this function does guarantee is
    /// that the caller was told, so the caller must treat the target block as
    /// holding undefined bytes and must not publish it. `ColdCacheManager::
    /// restore_block` does exactly that: it frees the block without ever
    /// reaching `publish_restored_prefix`.
    #[cfg(target_os = "macos")]
    pub fn write_block_all_layers(
        &self,
        block_id: u32,
        layers: &[(&[u8], &[u8])],
    ) -> Result<(), String> {
        self.write_blocks_all_layers(&[(block_id, layers.to_vec())])
    }

    /// Upload a block chain in bounded chunks. Validate the complete input
    /// before touching the pool; publication remains the caller's transaction.
    /// The caller owns the reserved destinations and must keep GPU accesses to
    /// those slots idle until this call returns. The pool generation and transfer
    /// lease stay locked through completion, preventing growth and other host
    /// transfers from racing the copy. Shared buffers need no staging allocation
    /// or GPU submission; private buffers retain the bounded blit fallback.
    #[cfg(target_os = "macos")]
    pub fn write_blocks_all_layers(&self, blocks: &[BlockUpload<'_>]) -> Result<(), String> {
        use crate::metal::MetalState;
        use crate::metal::command_buffer::observe;
        use metal::MTLResourceOptions;
        if blocks.is_empty() {
            return Ok(());
        }
        let inner = self.inner_read();
        let layers = &inner.layers;
        if layers.is_empty() {
            return Err("LayerKVPool::write_block_all_layers: pool has zero layers".into());
        }
        let bytes = self.plane_bytes()?;
        let (key_bytes, value_bytes) = bytes.blob();
        let mut destinations = std::collections::HashSet::with_capacity(blocks.len());
        for (block_id, source) in blocks {
            if *block_id >= inner.num_blocks {
                return Err(format!(
                    "restore block id {block_id} >= num_blocks {}",
                    inner.num_blocks
                ));
            }
            if !destinations.insert(*block_id) {
                return Err(format!("duplicate restore block id {block_id}"));
            }
            if source.len() != layers.len() {
                return Err(format!(
                    "restore layer count {} != {}",
                    source.len(),
                    layers.len()
                ));
            }
            for (layer, ((keys, values), planes)) in source.iter().zip(layers).enumerate() {
                if keys.len() as u64 != key_bytes || values.len() as u64 != value_bytes {
                    return Err(format!("restore layer {layer} byte length mismatch"));
                }
                for (plane, buffer) in planes.planes() {
                    let per_block = bytes.of(plane);
                    let end = Self::block_slot_end(*block_id, per_block)
                        .ok_or_else(|| format!("restore layer {layer} {plane:?} slot overflow"))?;
                    if end > buffer.length() {
                        return Err(format!(
                            "restore layer {layer} {plane:?} buffer is {} bytes but \
                            block {block_id} requires {end} ({per_block} bytes per block)",
                            buffer.length()
                        ));
                    }
                }
            }
        }
        if layers.iter().all(LayerPlanes::all_shared) {
            let _copy_guard = self
                .restore_staging
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for (block_id, source) in blocks {
                for ((keys, values), planes) in source.iter().zip(layers) {
                    for (plane, buffer) in planes.planes() {
                        let blob = if plane.is_key_side() { keys } else { values };
                        let offset = bytes.blob_offset(plane) as usize;
                        let len = bytes.of(plane) as usize;
                        // SAFETY: all source lengths and destination slots were
                        // checked before any write. Shared buffers remain
                        // retained under the generation lock; the transfer
                        // lease serializes host access and reserved slots
                        // exclude live GPU users.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                blob[offset..offset + len].as_ptr(),
                                (buffer.contents() as *mut u8).add(*block_id as usize * len),
                                len,
                            );
                        }
                    }
                }
            }
            return Ok(());
        }

        let key_per_block = key_bytes
            .checked_mul(layers.len() as u64)
            .ok_or("restore key staging size overflow")?;
        let value_per_block = value_bytes
            .checked_mul(layers.len() as u64)
            .ok_or("restore value staging size overflow")?;
        let per_block = key_per_block
            .checked_add(value_per_block)
            .filter(|n| *n > 0)
            .ok_or("restore staging size overflow")?;
        let chunk_blocks = (RESTORE_STAGING_BYTES / per_block)
            .max(1)
            .min(blocks.len() as u64) as usize;
        let key_capacity = key_per_block
            .checked_mul(chunk_blocks as u64)
            .ok_or("restore key staging size overflow")?;
        let value_capacity = value_per_block
            .checked_mul(chunk_blocks as u64)
            .ok_or("restore value staging size overflow")?;
        let state = MetalState::get()?;
        let mut retained = self
            .restore_staging
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if retained
            .as_ref()
            .is_some_and(|(k, v)| k.length() < key_capacity || v.length() < value_capacity)
        {
            // The preceding transfer completed. Drop undersized staging before
            // allocating its replacement so two retained allowances never overlap.
            *retained = None;
        }
        let pair = match retained.as_ref() {
            Some((k, v)) if k.length() >= key_capacity && v.length() >= value_capacity => {
                (k.clone(), v.clone())
            }
            _ => (
                state
                    .device
                    .try_new_buffer(key_capacity, MTLResourceOptions::StorageModeShared)
                    .ok_or("allocate restore key staging")?,
                state
                    .device
                    .try_new_buffer(value_capacity, MTLResourceOptions::StorageModeShared)
                    .ok_or("allocate restore value staging")?,
            ),
        };
        let (key_staging, value_staging) = &pair;
        for chunk in blocks.chunks(chunk_blocks) {
            // Exclusive staging lease; the preceding chunk has completed.
            // Sizes and destination ranges were checked for the entire chain.
            unsafe {
                let mut k = key_staging.contents() as *mut u8;
                let mut v = value_staging.contents() as *mut u8;
                for (_, source) in chunk {
                    for (keys, values) in source {
                        std::ptr::copy_nonoverlapping(keys.as_ptr(), k, keys.len());
                        std::ptr::copy_nonoverlapping(values.as_ptr(), v, values.len());
                        k = k.add(keys.len());
                        v = v.add(values.len());
                    }
                }
            }
            let command_buffer = state
                .command_queue
                .try_new_command_buffer()
                .ok_or_else(|| "Metal command queue returned no command buffer".to_string())?;
            let blit = command_buffer
                .try_new_blit_command_encoder()
                .ok_or_else(|| "Metal command buffer returned no blit encoder".to_string())?;
            for (position, (block_id, _)) in chunk.iter().enumerate() {
                for (layer, planes) in layers.iter().enumerate() {
                    let source = (position * layers.len() + layer) as u64;
                    for (plane, buffer) in planes.planes() {
                        let (staging, blob) = if plane.is_key_side() {
                            (key_staging, key_bytes)
                        } else {
                            (value_staging, value_bytes)
                        };
                        blit.copy_from_buffer(
                            staging,
                            source * blob + bytes.blob_offset(plane),
                            buffer,
                            u64::from(*block_id) * bytes.of(plane),
                            bytes.of(plane),
                        );
                    }
                }
            }
            blit.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();
            observe(&command_buffer, "LayerKVPool::write_block_all_layers")?;
        }
        if key_staging.length().saturating_add(value_staging.length()) <= RESTORE_STAGING_BYTES {
            *retained = Some(pair);
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn write_blocks_all_layers(&self, blocks: &[BlockUpload<'_>]) -> Result<(), String> {
        if blocks.is_empty() {
            return Ok(());
        }
        Self::ensure_cuda_available()?;
        let inner = self.inner_read();
        let layers = &inner.layers;
        if layers.is_empty() {
            return Err("LayerKVPool::write_block_all_layers: pool has zero layers".into());
        }
        let bytes = self.plane_bytes()?;
        let (key_bytes, value_bytes) = bytes.blob();
        let mut destinations = std::collections::HashSet::with_capacity(blocks.len());
        for (block_id, source) in blocks {
            if *block_id >= inner.num_blocks {
                return Err(format!(
                    "restore block id {block_id} >= num_blocks {}",
                    inner.num_blocks
                ));
            }
            if !destinations.insert(*block_id) {
                return Err(format!("duplicate restore block id {block_id}"));
            }
            if source.len() != layers.len() {
                return Err(format!(
                    "restore layer count {} != {}",
                    source.len(),
                    layers.len()
                ));
            }
            for (layer, ((keys, values), planes)) in source.iter().zip(layers).enumerate() {
                if keys.len() as u64 != key_bytes || values.len() as u64 != value_bytes {
                    return Err(format!("restore layer {layer} byte length mismatch"));
                }
                for (plane, arr) in planes.planes() {
                    let per_block = bytes.of(plane);
                    let end = Self::block_slot_end(*block_id, per_block)
                        .ok_or_else(|| format!("restore layer {layer} {plane:?} slot overflow"))?;
                    if end > arr.length() {
                        return Err(format!(
                            "restore layer {layer} {plane:?} buffer is {} bytes but \
                             block {block_id} requires {end} ({per_block} bytes per block)",
                            arr.length()
                        ));
                    }
                }
            }
        }

        let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
        let est_ops = blocks.len().saturating_mul(layers.len()).saturating_mul(6);
        let mut dsts = Vec::with_capacity(est_ops);
        let mut dst_offsets = Vec::with_capacity(est_ops);
        let mut host_srcs = Vec::with_capacity(est_ops);
        let mut nbytes = Vec::with_capacity(est_ops);

        for (block_id, source) in blocks {
            for ((keys, values), planes) in source.iter().zip(layers) {
                for (plane, arr) in planes.planes() {
                    let blob = if plane.is_key_side() { keys } else { values };
                    let plane_len = bytes.of(plane);
                    let len = usize::try_from(plane_len).map_err(|_| {
                        format!(
                            "LayerKVPool::write_blocks_all_layers: {plane:?} size overflows usize"
                        )
                    })?;
                    let dst_off =
                        usize::try_from(u64::from(*block_id) * plane_len).map_err(|_| {
                            format!(
                                "LayerKVPool::write_blocks_all_layers: {plane:?} offset overflows \
                                 usize"
                            )
                        })?;
                    let blob_off = usize::try_from(bytes.blob_offset(plane)).map_err(|_| {
                        format!(
                            "LayerKVPool::write_blocks_all_layers: {plane:?} blob offset \
                             overflows usize"
                        )
                    })?;
                    dsts.push(arr.as_ptr());
                    dst_offsets.push(dst_off);
                    // SAFETY: all blob lengths and plane bounds were validated above.
                    host_srcs
                        .push(unsafe { blob.as_ptr().add(blob_off) } as *const std::ffi::c_void);
                    nbytes.push(len);
                }
            }
        }

        // SAFETY: `inner` read lock keeps every CUDA plane alive and all borrowed
        // slices in `blocks` stay valid until this synchronized H2D batch returns.
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_h2d_batch(
                dsts.as_ptr(),
                dst_offsets.as_ptr(),
                host_srcs.as_ptr(),
                nbytes.as_ptr(),
                dsts.len(),
            )
        };
        if !ok {
            return Err("LayerKVPool::write_blocks_all_layers: CUDA H2D batch copy failed".into());
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn write_block_all_layers(
        &self,
        block_id: u32,
        layers: &[(&[u8], &[u8])],
    ) -> Result<(), String> {
        self.write_blocks_all_layers(&[(block_id, layers.to_vec())])
    }

    /// Read one 32-token Qwen4 Int8 page (`block_id`) for a single layer
    /// directly from `StorageModeShared` Metal buffers, splitting its K/V and
    /// f32 scale planes into eight packed 4-token `SsdKvPlanes` records
    /// (`out_kv[0..8]`) plus the 2,048-byte BF16 index page (`out_index`).
    ///
    /// Acquires `inner_read()` followed by the `restore_staging` host-transfer
    /// lease (matching [`Self::write_blocks_all_layers`]'s lock order so
    /// pool resizes and host transfers cannot race or deadlock).
    ///
    /// # Safety
    ///
    /// Direct CPU reads from `StorageModeShared` Metal buffers bypass GPU
    /// command-queue ordering. The caller MUST uphold both invariants:
    ///
    /// 1. All prior GPU writes to `block_id` on every GPU stream have completed
    ///    before this call begins.
    /// 2. No concurrent GPU kernel or host thread mutates `block_id` (or
    ///    triggers pool reallocation or in-place modification of `block_id`)
    ///    while this call runs.
    #[cfg(target_os = "macos")]
    pub unsafe fn read_page_layer_split_4tok(
        &self,
        layer_idx: usize,
        block_id: u32,
        out_kv: &mut [[u8; crate::ssd_kv_planes::SSD_KV_RECORD_BYTES]; 8],
        out_index: &mut [u8; crate::ssd_kv_planes::SSD_KV_INDEX_PAGE_BYTES],
    ) -> Result<(), String> {
        use crate::ssd_kv_planes::{
            SSD_KV_HEAD_DIM, SSD_KV_INDEX_DIM, SSD_KV_INDEX_PAGE_BYTES, SSD_KV_INDEX_ROWS_PER_PAGE,
            SSD_KV_K_SLOT_BYTES, SSD_KV_NUM_HEADS, SSD_KV_PAGE_TOKENS, SSD_KV_SCALE_SLOT_BYTES,
            SSD_KV_V_SLOT_BYTES,
        };

        const CTX: &str = "LayerKVPool::read_page_layer_split_4tok";
        const PAGE_TOKENS: u32 = 32;
        const SUB_BLOCKS: usize = (PAGE_TOKENS as usize) / SSD_KV_PAGE_TOKENS;
        const HEAD_KV_CHUNK_BYTES: usize = SSD_KV_PAGE_TOKENS * SSD_KV_HEAD_DIM;
        const HEAD_SCALE_CHUNK_BYTES: usize = SSD_KV_PAGE_TOKENS * 4;
        const RECORD_V_OFFSET: usize = SSD_KV_K_SLOT_BYTES;
        const RECORD_K_SCALE_OFFSET: usize = RECORD_V_OFFSET + SSD_KV_V_SLOT_BYTES;
        const RECORD_V_SCALE_OFFSET: usize = RECORD_K_SCALE_OFFSET + SSD_KV_SCALE_SLOT_BYTES;

        if self.cache_dtype != MetalDtype::Int8 {
            return Err(format!(
                "{CTX}: requires MetalDtype::Int8, got {:?}",
                self.cache_dtype
            ));
        }
        if self.config.block_size != PAGE_TOKENS
            || self.config.num_kv_heads != SSD_KV_NUM_HEADS as u32
            || self.config.head_size != SSD_KV_HEAD_DIM as u32
        {
            return Err(format!(
                "{CTX}: requires (block_size=32, num_kv_heads=2, head_size=256), got ({}, {}, {})",
                self.config.block_size, self.config.num_kv_heads, self.config.head_size
            ));
        }
        if !self.layout.values_token_major
            || self.layout.index_rows != SSD_KV_INDEX_ROWS_PER_PAGE as u32
            || self.layout.index_dimension != SSD_KV_INDEX_DIM as u32
        {
            return Err(format!(
                "{CTX}: requires token-major values with 8x128 index plane, got {:?}",
                self.layout
            ));
        }
        if self.index_dtype != MetalDtype::BFloat16 {
            return Err(format!(
                "{CTX}: requires BFloat16 index plane, got {:?}",
                self.index_dtype
            ));
        }

        let inner = self.inner_read();
        let layer = inner.layers.get(layer_idx).ok_or_else(|| {
            format!(
                "{CTX}: layer_idx {layer_idx} out of range (num_layers = {})",
                inner.layers.len()
            )
        })?;
        if block_id >= inner.num_blocks {
            return Err(format!(
                "{CTX}: block_id {block_id} >= num_blocks {}",
                inner.num_blocks
            ));
        }
        if !layer.all_shared() {
            return Err(format!(
                "{CTX}: layer {layer_idx} buffers are not StorageModeShared"
            ));
        }
        let (k_scale, v_scale) = layer
            .scales
            .as_ref()
            .ok_or_else(|| format!("{CTX}: layer {layer_idx} has no scale planes"))?;
        let index = layer
            .index
            .as_ref()
            .ok_or_else(|| format!("{CTX}: layer {layer_idx} has no index plane"))?;

        let bytes = self.plane_bytes()?;
        Self::check_slot_fits_layer(CTX, layer_idx, layer, block_id, &bytes)?;

        let key_ptr = layer.key.contents() as *const u8;
        let val_ptr = layer.value.contents() as *const u8;
        let ks_ptr = k_scale.contents() as *const u8;
        let vs_ptr = v_scale.contents() as *const u8;
        let idx_ptr = index.contents() as *const u8;
        if key_ptr.is_null()
            || val_ptr.is_null()
            || ks_ptr.is_null()
            || vs_ptr.is_null()
            || idx_ptr.is_null()
        {
            return Err(format!(
                "{CTX}: layer {layer_idx} has a Metal buffer with null contents pointer"
            ));
        }

        let page = usize::try_from(block_id)
            .map_err(|_| format!("{CTX}: block_id {block_id} overflows usize"))?;
        let idx_offset = page
            .checked_mul(SSD_KV_INDEX_PAGE_BYTES)
            .ok_or_else(|| format!("{CTX}: index page offset overflows usize"))?;

        // Lock ordering matches `write_blocks_all_layers`: `inner_read()` first,
        // `restore_staging` second, preventing AB-BA deadlocks with pool growth
        // while serializing host copies against `write_blocks_all_layers`.
        let _staging_guard = self
            .restore_staging
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // SAFETY: `inner_read()` pins `layer`, `_staging_guard` serializes
        // against host writers (`write_blocks_all_layers`), and every plane
        // buffer is retained with `StorageModeShared` and non-null `contents()`.
        // The caller upholds GPU completion and no concurrent mutation of
        // `block_id`. `check_slot_fits_layer` verified that `block_id` fits
        // completely in every plane:
        //   - K / V: `((block_id + 1) * 2 * 32 * 256) <= buffer.length()`
        //   - scales: `((block_id + 1) * 2 * 32 * 4) <= buffer.length()`
        //   - index: `((block_id + 1) * 2048) <= buffer.length()`
        // Every destination slice inside `out_kv[sub]` and `out_index` is exact
        // and disjoint from Metal memory.
        unsafe {
            for (sub, dst_rec) in out_kv.iter_mut().enumerate().take(SUB_BLOCKS) {
                let dst_ptr = dst_rec.as_mut_ptr();
                for h in 0..SSD_KV_NUM_HEADS {
                    let tok_base = (page * SSD_KV_NUM_HEADS + h) * (PAGE_TOKENS as usize)
                        + sub * SSD_KV_PAGE_TOKENS;
                    let kv_src_off = tok_base * SSD_KV_HEAD_DIM;
                    let scale_src_off = tok_base * 4;

                    std::ptr::copy_nonoverlapping(
                        key_ptr.add(kv_src_off),
                        dst_ptr.add(h * HEAD_KV_CHUNK_BYTES),
                        HEAD_KV_CHUNK_BYTES,
                    );
                    std::ptr::copy_nonoverlapping(
                        val_ptr.add(kv_src_off),
                        dst_ptr.add(RECORD_V_OFFSET + h * HEAD_KV_CHUNK_BYTES),
                        HEAD_KV_CHUNK_BYTES,
                    );
                    std::ptr::copy_nonoverlapping(
                        ks_ptr.add(scale_src_off),
                        dst_ptr.add(RECORD_K_SCALE_OFFSET + h * HEAD_SCALE_CHUNK_BYTES),
                        HEAD_SCALE_CHUNK_BYTES,
                    );
                    std::ptr::copy_nonoverlapping(
                        vs_ptr.add(scale_src_off),
                        dst_ptr.add(RECORD_V_SCALE_OFFSET + h * HEAD_SCALE_CHUNK_BYTES),
                        HEAD_SCALE_CHUNK_BYTES,
                    );
                }
            }
            std::ptr::copy_nonoverlapping(
                idx_ptr.add(idx_offset),
                out_index.as_mut_ptr(),
                SSD_KV_INDEX_PAGE_BYTES,
            );
        }
        Ok(())
    }

    /// # Safety
    ///
    /// See the macOS implementation: callers must have completed all prior GPU
    /// writes to `block_id` on every GPU stream and ensure no concurrent GPU
    /// kernel or host thread mutates `block_id` (or triggers pool reallocation
    /// or in-place modification of `block_id`) while this call runs.
    #[cfg(not(target_os = "macos"))]
    pub unsafe fn read_page_layer_split_4tok(
        &self,
        _layer_idx: usize,
        _block_id: u32,
        _out_kv: &mut [[u8; crate::ssd_kv_planes::SSD_KV_RECORD_BYTES]; 8],
        _out_index: &mut [u8; crate::ssd_kv_planes::SSD_KV_INDEX_PAGE_BYTES],
    ) -> Result<(), String> {
        Err("read_page_layer_split_4tok requires macOS Metal unified memory".to_string())
    }

    /// Format-aware extraction of one 32-token page at `(layer_idx, block_id)`
    /// split into 8 contiguous 4-token packed KV records (`out_kv`, length
    /// `8 * format.record_bytes()`) and its 8-row index page (`out_index`,
    /// length `2,048` B for `BFloat16` or `1,024` B for `Fp8E4M3`).
    ///
    /// Works on both macOS Metal (`Int8` + `BFloat16` or `Fp8E4M3` index) and
    /// CUDA (`Nvfp4` + `Fp8E4M3` index, `Bf16` + `BFloat16` index).
    ///
    /// # Safety
    ///
    /// Same preconditions as [`Self::read_page_layer_split_4tok`]: all prior
    /// GPU writes to `block_id` must have completed and no concurrent GPU
    /// kernel or host writer may mutate `block_id` while this call runs.
    pub unsafe fn read_page_layer_split_4tok_slice(
        &self,
        layer_idx: usize,
        block_id: u32,
        format: crate::ssd_kv_planes::SsdKvFormat,
        out_kv: &mut [u8],
        out_index: &mut [u8],
    ) -> Result<(), String> {
        // SAFETY: Preconditions forwarded directly to `read_pages_layer_split_4tok_batch`.
        unsafe {
            self.read_pages_layer_split_4tok_batch(
                layer_idx,
                &[block_id],
                format,
                out_kv,
                out_index,
            )
        }
    }

    /// Batched format-aware extraction of `block_ids.len()` 32-token pages at
    /// `layer_idx`, splitting each page into 8 contiguous 4-token packed KV
    /// records (`out_kv`, length `block_ids.len() * 8 * format.record_bytes()`)
    /// and copying each page's 8-row index plane (`out_index`, length
    /// `block_ids.len() * index_page_bytes`, where `index_page_bytes` is `2,048`
    /// for `BFloat16` and `1,024` for `Fp8E4M3`).
    ///
    /// On CUDA, all requested blocks' K, V, optional scale, and index planes
    /// are transferred from VRAM in a single `mlx_cuda_kv_copy_d2h_batch` call
    /// before de-interleaving `[Hkv=2, 32, row_bytes]` into 8 packed 4-token
    /// `[Hkv=2, 4, row_bytes]` records on the host.
    ///
    /// # Safety
    ///
    /// Same preconditions as [`Self::read_page_layer_split_4tok`] for every
    /// block in `block_ids`.
    pub unsafe fn read_pages_layer_split_4tok_batch(
        &self,
        layer_idx: usize,
        block_ids: &[u32],
        format: crate::ssd_kv_planes::SsdKvFormat,
        out_kv: &mut [u8],
        out_index: &mut [u8],
    ) -> Result<(), String> {
        use crate::ssd_kv_planes::{
            SSD_KV_HEAD_DIM, SSD_KV_INDEX_DIM, SSD_KV_INDEX_PAGE_BYTES_BF16,
            SSD_KV_INDEX_PAGE_BYTES_FP8, SSD_KV_INDEX_ROWS_PER_PAGE, SSD_KV_NUM_HEADS,
            SSD_KV_PAGE_TOKENS, SsdKvFormat,
        };

        const CTX: &str = "LayerKVPool::read_pages_layer_split_4tok_batch";
        const PAGE_TOKENS: u32 = 32;
        const SUB_BLOCKS: usize = (PAGE_TOKENS as usize) / SSD_KV_PAGE_TOKENS;

        if self.cache_dtype != format.metal_dtype() {
            return Err(format!(
                "{CTX}: format {format:?} requires cache_dtype {:?}, got {:?}",
                format.metal_dtype(),
                self.cache_dtype
            ));
        }
        let index_dtype_ok = match format {
            SsdKvFormat::Int8 => {
                matches!(self.index_dtype, MetalDtype::BFloat16 | MetalDtype::Fp8E4M3)
            }
            SsdKvFormat::Nvfp4 | SsdKvFormat::Bf16 => {
                self.index_dtype == format.index_metal_dtype()
            }
        };
        if !index_dtype_ok {
            return Err(format!(
                "{CTX}: format {format:?} does not support index_dtype {:?}",
                self.index_dtype
            ));
        }
        if self.config.block_size != PAGE_TOKENS
            || self.config.num_kv_heads != SSD_KV_NUM_HEADS as u32
            || self.config.head_size != SSD_KV_HEAD_DIM as u32
        {
            return Err(format!(
                "{CTX}: requires (block_size=32, num_kv_heads=2, head_size=256), got ({}, {}, {})",
                self.config.block_size, self.config.num_kv_heads, self.config.head_size
            ));
        }
        if !self.layout.values_token_major
            || self.layout.index_rows != SSD_KV_INDEX_ROWS_PER_PAGE as u32
            || self.layout.index_dimension != SSD_KV_INDEX_DIM as u32
        {
            return Err(format!(
                "{CTX}: requires token-major values with 8x128 index plane, got {:?}",
                self.layout
            ));
        }

        let rec_bytes = format.record_bytes();
        let idx_bytes = match self.index_dtype {
            MetalDtype::Fp8E4M3 => SSD_KV_INDEX_PAGE_BYTES_FP8,
            MetalDtype::BFloat16 => SSD_KV_INDEX_PAGE_BYTES_BF16,
            _ => unreachable!(),
        };
        let expected_kv_len = block_ids
            .len()
            .checked_mul(SUB_BLOCKS)
            .and_then(|v| v.checked_mul(rec_bytes))
            .ok_or_else(|| format!("{CTX}: out_kv length overflows usize"))?;
        if out_kv.len() != expected_kv_len {
            return Err(format!(
                "{CTX}: out_kv length {} != expected {} ({} blocks x {SUB_BLOCKS} x {rec_bytes})",
                out_kv.len(),
                expected_kv_len,
                block_ids.len()
            ));
        }
        let expected_idx_len = block_ids
            .len()
            .checked_mul(idx_bytes)
            .ok_or_else(|| format!("{CTX}: out_index length overflows usize"))?;
        if out_index.len() != expected_idx_len {
            return Err(format!(
                "{CTX}: out_index length {} != expected {} ({} blocks x {idx_bytes})",
                out_index.len(),
                expected_idx_len,
                block_ids.len()
            ));
        }

        let bytes = self.plane_bytes()?;
        let page_kv_bytes = usize::try_from(bytes.key)
            .map_err(|_| format!("{CTX}: key plane block size overflows usize"))?;
        let page_scale_bytes = usize::try_from(bytes.scale)
            .map_err(|_| format!("{CTX}: scale plane block size overflows usize"))?;
        let kv_row_bytes = format.kv_row_bytes();
        let scale_row_bytes = format.scale_row_bytes();
        let head_kv_chunk = SSD_KV_PAGE_TOKENS * kv_row_bytes;
        let head_scale_chunk = SSD_KV_PAGE_TOKENS * scale_row_bytes;
        let v_off = format.v_record_offset();
        let ks_off = format.k_scale_record_offset();
        let vs_off = format.v_scale_record_offset();

        if page_kv_bytes != SSD_KV_NUM_HEADS * (PAGE_TOKENS as usize) * kv_row_bytes
            || usize::try_from(bytes.value) != Ok(page_kv_bytes)
            || page_scale_bytes != SSD_KV_NUM_HEADS * (PAGE_TOKENS as usize) * scale_row_bytes
            || usize::try_from(bytes.index) != Ok(idx_bytes)
        {
            return Err(format!(
                "{CTX}: internal PlaneBytes mismatch for format {format:?}: {bytes:?}"
            ));
        }

        #[cfg(target_os = "macos")]
        {
            let inner = self.inner_read();
            let layer = inner.layers.get(layer_idx).ok_or_else(|| {
                format!(
                    "{CTX}: layer_idx {layer_idx} out of range (num_layers = {})",
                    inner.layers.len()
                )
            })?;
            if !layer.all_shared() {
                return Err(format!(
                    "{CTX}: layer {layer_idx} buffers are not StorageModeShared"
                ));
            }
            if format.has_scales() != layer.scales.is_some() {
                return Err(format!(
                    "{CTX}: layer {layer_idx} scale plane presence ({}) does not match format {:?}",
                    layer.scales.is_some(),
                    format
                ));
            }
            let index = layer
                .index
                .as_ref()
                .ok_or_else(|| format!("{CTX}: layer {layer_idx} has no index plane"))?;

            for &block_id in block_ids {
                if block_id >= inner.num_blocks {
                    return Err(format!(
                        "{CTX}: block_id {block_id} >= num_blocks {}",
                        inner.num_blocks
                    ));
                }
                Self::check_slot_fits_layer(CTX, layer_idx, layer, block_id, &bytes)?;
            }
            if block_ids.is_empty() {
                return Ok(());
            }

            let key_ptr = layer.key.contents() as *const u8;
            let val_ptr = layer.value.contents() as *const u8;
            let idx_ptr = index.contents() as *const u8;
            if key_ptr.is_null() || val_ptr.is_null() || idx_ptr.is_null() {
                return Err(format!(
                    "{CTX}: layer {layer_idx} has a Metal buffer with null contents pointer"
                ));
            }
            let scale_ptrs = match layer.scales.as_ref() {
                Some((ks, vs)) => {
                    let kp = ks.contents() as *const u8;
                    let vp = vs.contents() as *const u8;
                    if kp.is_null() || vp.is_null() {
                        return Err(format!(
                            "{CTX}: layer {layer_idx} has a scale buffer with null contents pointer"
                        ));
                    }
                    Some((kp, vp))
                }
                None => None,
            };

            let _staging_guard = self
                .restore_staging
                .lock()
                .unwrap_or_else(|e| e.into_inner());

            for (page_i, &block_id) in block_ids.iter().enumerate() {
                let page = usize::try_from(block_id)
                    .map_err(|_| format!("{CTX}: block_id {block_id} overflows usize"))?;
                let kv_page_off = page
                    .checked_mul(page_kv_bytes)
                    .ok_or_else(|| format!("{CTX}: KV page offset overflows usize"))?;
                let scale_page_off = page
                    .checked_mul(page_scale_bytes)
                    .ok_or_else(|| format!("{CTX}: scale page offset overflows usize"))?;
                let idx_page_off = page
                    .checked_mul(idx_bytes)
                    .ok_or_else(|| format!("{CTX}: index page offset overflows usize"))?;

                // SAFETY: `inner_read()` pins `layer`, `_staging_guard`
                // serializes host copies, every Metal buffer is
                // `StorageModeShared` with non-null `contents()`, and
                // `check_slot_fits_layer` validated `block_id` fits every plane.
                unsafe {
                    let k_page = key_ptr.add(kv_page_off);
                    let v_page = val_ptr.add(kv_page_off);
                    for sub in 0..SUB_BLOCKS {
                        let rec_base = (page_i * SUB_BLOCKS + sub) * rec_bytes;
                        let dst_ptr = out_kv.as_mut_ptr().add(rec_base);
                        for h in 0..SSD_KV_NUM_HEADS {
                            let tok_base = h * (PAGE_TOKENS as usize) + sub * SSD_KV_PAGE_TOKENS;
                            let kv_src_off = tok_base * kv_row_bytes;
                            std::ptr::copy_nonoverlapping(
                                k_page.add(kv_src_off),
                                dst_ptr.add(h * head_kv_chunk),
                                head_kv_chunk,
                            );
                            std::ptr::copy_nonoverlapping(
                                v_page.add(kv_src_off),
                                dst_ptr.add(v_off + h * head_kv_chunk),
                                head_kv_chunk,
                            );
                            if let Some((ks_ptr, vs_ptr)) = scale_ptrs {
                                let sc_src_off = tok_base * scale_row_bytes;
                                std::ptr::copy_nonoverlapping(
                                    ks_ptr.add(scale_page_off + sc_src_off),
                                    dst_ptr.add(ks_off + h * head_scale_chunk),
                                    head_scale_chunk,
                                );
                                std::ptr::copy_nonoverlapping(
                                    vs_ptr.add(scale_page_off + sc_src_off),
                                    dst_ptr.add(vs_off + h * head_scale_chunk),
                                    head_scale_chunk,
                                );
                            }
                        }
                    }
                    std::ptr::copy_nonoverlapping(
                        idx_ptr.add(idx_page_off),
                        out_index.as_mut_ptr().add(page_i * idx_bytes),
                        idx_bytes,
                    );
                }
            }
            Ok(())
        }

        #[cfg(not(target_os = "macos"))]
        {
            let per_page_host_kv = page_kv_bytes
                .checked_mul(2)
                .and_then(|v| v.checked_add(page_scale_bytes.checked_mul(2)?))
                .ok_or_else(|| format!("{CTX}: per-page staging size overflows usize"))?;
            let total_host_kv = per_page_host_kv
                .checked_mul(block_ids.len())
                .ok_or_else(|| format!("{CTX}: total staging size overflows usize"))?;

            let mut host_kv_buf: Vec<u8> = Vec::new();
            {
                let inner = self.inner_read();
                let layer = inner.layers.get(layer_idx).ok_or_else(|| {
                    format!(
                        "{CTX}: layer_idx {layer_idx} out of range (num_layers = {})",
                        inner.layers.len()
                    )
                })?;
                if format.has_scales() != layer.scales.is_some() {
                    return Err(format!(
                        "{CTX}: layer {layer_idx} scale plane presence ({}) does not match format {:?}",
                        layer.scales.is_some(),
                        format
                    ));
                }
                let index = layer
                    .index
                    .as_ref()
                    .ok_or_else(|| format!("{CTX}: layer {layer_idx} has no index plane"))?;

                for &block_id in block_ids {
                    if block_id >= inner.num_blocks {
                        return Err(format!(
                            "{CTX}: block_id {block_id} >= num_blocks {}",
                            inner.num_blocks
                        ));
                    }
                    Self::check_slot_fits_cuda_layer(CTX, layer_idx, layer, block_id, &bytes)?;
                }
                if block_ids.is_empty() {
                    return Ok(());
                }

                host_kv_buf.resize(total_host_kv, 0u8);

                let ops_per_block = if layer.scales.is_some() {
                    5usize
                } else {
                    3usize
                };
                let cap = block_ids.len().saturating_mul(ops_per_block);
                let mut srcs: Vec<*const mlx_sys::mlx_array> = Vec::with_capacity(cap);
                let mut src_offsets: Vec<usize> = Vec::with_capacity(cap);
                let mut host_dsts: Vec<*mut std::ffi::c_void> = Vec::with_capacity(cap);
                let mut nbytes: Vec<usize> = Vec::with_capacity(cap);

                let kv_base = host_kv_buf.as_mut_ptr();
                let idx_base = out_index.as_mut_ptr();
                let k_off_in_page = 0usize;
                let v_off_in_page = page_kv_bytes;
                let ks_off_in_page = 2 * page_kv_bytes;
                let vs_off_in_page = 2 * page_kv_bytes + page_scale_bytes;

                for (page_i, &block_id) in block_ids.iter().enumerate() {
                    let page = usize::try_from(block_id)
                        .map_err(|_| format!("{CTX}: block_id {block_id} overflows usize"))?;
                    let kv_src_off = page
                        .checked_mul(page_kv_bytes)
                        .ok_or_else(|| format!("{CTX}: KV offset overflows usize"))?;
                    let idx_src_off = page
                        .checked_mul(idx_bytes)
                        .ok_or_else(|| format!("{CTX}: index offset overflows usize"))?;
                    // SAFETY: `page_i * per_page_host_kv + per_page_host_kv <= host_kv_buf.len()`.
                    let page_dst = unsafe { kv_base.add(page_i * per_page_host_kv) };

                    srcs.push(layer.key.as_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(kv_src_off);
                    // SAFETY: `k_off_in_page + page_kv_bytes <= per_page_host_kv`.
                    host_dsts.push(unsafe { page_dst.add(k_off_in_page) } as *mut std::ffi::c_void);
                    nbytes.push(page_kv_bytes);

                    srcs.push(layer.value.as_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(kv_src_off);
                    // SAFETY: `v_off_in_page + page_kv_bytes <= per_page_host_kv`.
                    host_dsts.push(unsafe { page_dst.add(v_off_in_page) } as *mut std::ffi::c_void);
                    nbytes.push(page_kv_bytes);

                    if let Some((ref ks, ref vs)) = layer.scales {
                        let scale_src_off = page
                            .checked_mul(page_scale_bytes)
                            .ok_or_else(|| format!("{CTX}: scale offset overflows usize"))?;
                        srcs.push(ks.as_ptr() as *const mlx_sys::mlx_array);
                        src_offsets.push(scale_src_off);
                        // SAFETY: `ks_off_in_page + page_scale_bytes <= per_page_host_kv`.
                        host_dsts
                            .push(unsafe { page_dst.add(ks_off_in_page) } as *mut std::ffi::c_void);
                        nbytes.push(page_scale_bytes);

                        srcs.push(vs.as_ptr() as *const mlx_sys::mlx_array);
                        src_offsets.push(scale_src_off);
                        // SAFETY: `vs_off_in_page + page_scale_bytes <= per_page_host_kv`.
                        host_dsts
                            .push(unsafe { page_dst.add(vs_off_in_page) } as *mut std::ffi::c_void);
                        nbytes.push(page_scale_bytes);
                    }

                    srcs.push(index.as_ptr() as *const mlx_sys::mlx_array);
                    src_offsets.push(idx_src_off);
                    // SAFETY: `page_i * idx_bytes + idx_bytes <= out_index.len()`.
                    host_dsts
                        .push(unsafe { idx_base.add(page_i * idx_bytes) } as *mut std::ffi::c_void);
                    nbytes.push(idx_bytes);
                }

                let ok = {
                    let _io_guard = self.io_lock.lock().unwrap_or_else(|p| p.into_inner());
                    // SAFETY: `inner` read lock keeps every CUDA plane alive,
                    // `host_kv_buf` and `out_index` are exclusively owned with
                    // disjoint destination slices, and `check_slot_fits_cuda_layer`
                    // bounds-checked every `(block_id, plane)` range.
                    unsafe {
                        mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                            srcs.as_ptr(),
                            src_offsets.as_ptr(),
                            host_dsts.as_ptr(),
                            nbytes.as_ptr(),
                            srcs.len(),
                        )
                    }
                };
                if !ok {
                    return Err(format!("{CTX}: mlx_cuda_kv_copy_d2h_batch failed"));
                }
            }

            // De-interleave each 32-token page `[Hkv=2, 32, row_bytes]` into 8
            // contiguous 4-token packed records `[sub][H0_4tok | H1_4tok]`.
            let has_scales = format.has_scales();
            for page_i in 0..block_ids.len() {
                let page_slice =
                    &host_kv_buf[page_i * per_page_host_kv..(page_i + 1) * per_page_host_kv];
                let k_page = &page_slice[..page_kv_bytes];
                let v_page = &page_slice[page_kv_bytes..2 * page_kv_bytes];
                let ks_page = &page_slice[2 * page_kv_bytes..2 * page_kv_bytes + page_scale_bytes];
                let vs_page = &page_slice[2 * page_kv_bytes + page_scale_bytes
                    ..2 * page_kv_bytes + 2 * page_scale_bytes];

                for sub in 0..SUB_BLOCKS {
                    let rec_base = (page_i * SUB_BLOCKS + sub) * rec_bytes;
                    let rec = &mut out_kv[rec_base..rec_base + rec_bytes];
                    for h in 0..SSD_KV_NUM_HEADS {
                        let tok_base = h * (PAGE_TOKENS as usize) + sub * SSD_KV_PAGE_TOKENS;
                        let kv_src_off = tok_base * kv_row_bytes;
                        rec[h * head_kv_chunk..(h + 1) * head_kv_chunk]
                            .copy_from_slice(&k_page[kv_src_off..kv_src_off + head_kv_chunk]);
                        rec[v_off + h * head_kv_chunk..v_off + (h + 1) * head_kv_chunk]
                            .copy_from_slice(&v_page[kv_src_off..kv_src_off + head_kv_chunk]);
                        if has_scales {
                            let sc_src_off = tok_base * scale_row_bytes;
                            rec[ks_off + h * head_scale_chunk..ks_off + (h + 1) * head_scale_chunk]
                                .copy_from_slice(
                                    &ks_page[sc_src_off..sc_src_off + head_scale_chunk],
                                );
                            rec[vs_off + h * head_scale_chunk..vs_off + (h + 1) * head_scale_chunk]
                                .copy_from_slice(
                                    &vs_page[sc_src_off..sc_src_off + head_scale_chunk],
                                );
                        }
                    }
                }
            }
            Ok(())
        }
    }
}

#[cfg(not(target_os = "macos"))]
impl Drop for LayerKVPool {
    fn drop(&mut self) {
        let had_layers = {
            let inner = self
                .inner
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let had = !inner.layers.is_empty();
            // Drop every layer plane first so any legacy `cudaFreeAsync` calls
            // are queued on `cuda_alloc_stream` before the flush barrier below.
            inner.layers.clear();
            had
        };
        if had_layers {
            let _ = Self::sync_cuda_kv_allocs("LayerKVPool::drop");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_config(num_layers: u32) -> PagedAttentionConfig {
        PagedAttentionConfig {
            // block_size must be 8/16/32 for PagedAttentionConfig::validate.
            block_size: 8,
            gpu_memory_mb: 256,
            head_size: 64,
            num_kv_heads: 2,
            num_layers,
            max_seq_len: Some(64),
            max_batch_size: Some(2),
        }
    }

    #[test]
    fn test_new_rejects_zero_num_blocks() {
        let config = base_config(2);
        let res = LayerKVPool::new(config, 0, 0, MetalDtype::Float16);
        assert!(res.is_err(), "expected error, got Ok");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("num_blocks"),
            "expected message to mention num_blocks, got: {msg}"
        );
    }

    #[test]
    fn test_new_rejects_zero_num_layers() {
        // PagedAttentionConfig::validate already rejects num_layers == 0,
        // but we want a clear error path through LayerKVPool::new too.
        let config = PagedAttentionConfig {
            num_layers: 0,
            ..base_config(2)
        };
        let res = LayerKVPool::new(config, 4, 4, MetalDtype::Float16);
        assert!(res.is_err(), "expected error, got Ok");
    }

    #[test]
    fn test_new_validates_config() {
        // Invalid block_size 64 (must be 8/16/32).
        let bad = PagedAttentionConfig {
            block_size: 64,
            ..base_config(2)
        };
        let res = LayerKVPool::new(bad, 4, 4, MetalDtype::Float16);
        assert!(res.is_err(), "expected validation error, got Ok");
    }

    /// Float32 cache is never supported (no kernel instantiation).
    #[test]
    fn test_new_rejects_float32_dtype() {
        let cfg = base_config(2);
        let res = LayerKVPool::new(cfg, 4, 4, MetalDtype::Float32);
        assert!(res.is_err(), "expected Float32 rejection");
        let msg = res.err().unwrap();
        assert!(
            msg.contains("Float32"),
            "error must mention Float32, got: {msg}"
        );
    }

    #[test]
    fn resize_batch_planner_stays_within_admitted_peak_for_grow_and_shrink() {
        fn simulate_batches(
            layer_bytes: &[u64],
            new_layer_bytes: u64,
            needs_replace: &[bool],
            batches: &[Vec<usize>],
        ) -> u128 {
            let expected: Vec<usize> = needs_replace
                .iter()
                .enumerate()
                .filter_map(|(i, &r)| r.then_some(i))
                .collect();
            let flattened: Vec<usize> = batches.iter().flatten().copied().collect();
            assert_eq!(
                flattened, expected,
                "batches must cover every replaced layer exactly once in ascending order"
            );
            assert!(
                batches.iter().all(|b| !b.is_empty()),
                "batches must never contain an empty entry"
            );

            let mut cur: Vec<u128> = layer_bytes.iter().map(|&b| u128::from(b)).collect();
            let mut live: u128 = cur.iter().sum();
            let mut peak = live;
            let new_u128 = u128::from(new_layer_bytes);
            for batch in batches {
                let mut staged = 0u128;
                for _ in batch {
                    staged += new_u128;
                    peak = peak.max(live + staged);
                }
                for &layer in batch {
                    live = live + new_u128 - cur[layer];
                    cur[layer] = new_u128;
                }
            }
            peak
        }

        // 1. Uniform 32-layer 2x geometric grow: coalesces into O(log L) batches
        //    while keeping peak <= new_total + 1 * old_layer (never new + full old).
        let grow_2x = [16u64; 32];
        let replace_all = [true; 32];
        let batches = plan_resize_batches(&grow_2x, 32, &replace_all);
        let lens: Vec<usize> = batches.iter().map(Vec::len).collect();
        assert_eq!(lens, vec![16, 8, 4, 2, 1, 1]);
        let peak = simulate_batches(&grow_2x, 32, &replace_all, &batches);
        assert_eq!(peak, 32 * 32 + 16);

        // 2. Large prefill jump (16 -> 256 across 32 layers): room is 32*240 + 16 = 7696
        //    so Batch 1 takes 30 layers; remaining room is 496 < 2*256 -> [30, 1, 1].
        let batches = plan_resize_batches(&grow_2x, 256, &replace_all);
        let lens: Vec<usize> = batches.iter().map(Vec::len).collect();
        assert_eq!(lens, vec![30, 1, 1]);
        let peak = simulate_batches(&grow_2x, 256, &replace_all, &batches);
        assert_eq!(peak, 32 * 256 + 16);

        // 3. Near-ceiling small step (512 -> 520 across 32 layers): room is
        //    32*8 + 512 = 768 < 2*520, so planner stays strictly 1 layer/batch.
        let near_ceiling = [512u64; 32];
        let batches = plan_resize_batches(&near_ceiling, 520, &replace_all);
        assert_eq!(batches.len(), 32);
        assert!(batches.iter().all(|b| b.len() == 1));
        let peak = simulate_batches(&near_ceiling, 520, &replace_all, &batches);
        assert_eq!(peak, 32 * 520 + 512);

        // 4. Uniform 32-layer 2x shrink (256 -> 128): starts with 1 layer (so
        //    peak <= old_total + 1 * new_layer) then doubles as freed bytes grow.
        let shrink_2x = [256u64; 32];
        let batches = plan_resize_batches(&shrink_2x, 128, &replace_all);
        let lens: Vec<usize> = batches.iter().map(Vec::len).collect();
        assert_eq!(lens, vec![1, 2, 4, 8, 16, 1]);
        let peak = simulate_batches(&shrink_2x, 128, &replace_all, &batches);
        assert_eq!(peak, 32 * 256 + 128);

        // 5. Uniform 16-layer 4x shrink (16 -> 4): only 3 batches [1, 4, 11].
        let shrink_4x = [16u64; 16];
        let replace_16 = [true; 16];
        let batches = plan_resize_batches(&shrink_4x, 4, &replace_16);
        let lens: Vec<usize> = batches.iter().map(Vec::len).collect();
        assert_eq!(lens, vec![1, 4, 11]);
        let peak = simulate_batches(&shrink_4x, 4, &replace_16, &batches);
        assert_eq!(peak, 16 * 16 + 4);

        // 6. Heterogeneous cases matching `paged_kv_cache_adapter::pool_grow_reserved_bytes`:
        //    peak == new_total + pool_grow_reserved_bytes.
        for (layers, target, expected_peak) in [
            ([4u64, 4, 10, 10], 7u64, 41u128),
            ([10, 10, 10, 4], 7, 41),
            ([4, 4, 4, 4], 7, 32),
            ([4, 4, 7, 7], 7, 32),
            ([10, 4, 4, 4], 7, 32),
        ] {
            let mask: Vec<bool> = layers.iter().map(|&b| b != target).collect();
            let budget = sequential_resize_peak_bytes(&layers, target, &mask);
            assert_eq!(budget, expected_peak, "layers={layers:?} target={target}");
            let batches = plan_resize_batches(&layers, target, &mask);
            let observed = simulate_batches(&layers, target, &mask, &batches);
            assert!(
                observed <= budget,
                "layers={layers:?} target={target}: observed {observed} > budget {budget}"
            );
        }

        // 7. Huge u64 values do not saturate/clamp the budget comparison.
        let huge = [u64::MAX / 4; 4];
        let huge_target = u64::MAX / 4 + 1;
        let mask = [true; 4];
        let budget = sequential_resize_peak_bytes(&huge, huge_target, &mask);
        let batches = plan_resize_batches(&huge, huge_target, &mask);
        let observed = simulate_batches(&huge, huge_target, &mask, &batches);
        assert!(observed <= budget);
        assert_eq!(batches.len(), 4);

        // 8. Property sweep across heterogeneous layer vectors for both grow and shrink.
        let cases: &[(&[u64], u64)] = &[
            (&[], 4),
            (&[8], 8),
            (&[8], 16),
            (&[8], 4),
            (&[4, 4, 4, 4, 4, 4, 4, 4], 5),
            (&[10, 10, 4, 4], 4),
            (&[12, 4, 12, 4, 8, 8, 4, 12], 9),
            (&[12, 4, 12, 4, 8, 8, 4, 12], 6),
            (&[100; 16], 96),
            (&[100; 16], 104),
        ];
        for &(layers, target) in cases {
            for is_shrink in [false, true] {
                let mask: Vec<bool> = layers
                    .iter()
                    .map(|&b| if is_shrink { b > target } else { b != target })
                    .collect();
                let budget = sequential_resize_peak_bytes(layers, target, &mask);
                let batches = plan_resize_batches(layers, target, &mask);
                let observed = simulate_batches(layers, target, &mask, &batches);
                assert!(
                    observed <= budget,
                    "is_shrink={is_shrink} layers={layers:?} target={target}: \
                     observed {observed} > budget {budget}"
                );
            }
        }
    }

    #[test]
    fn resize_batch_planner_staged_cap_bounds_large_layers_and_coalesces_small_ones() {
        let cap = Some(256u128 << 20);
        let replace_10 = [true; 10];

        // Small layers (8 MiB -> 34 MiB): 7 layers fit inside the 256 MiB cap.
        let small = [8u64 << 20; 10];
        let small_batches = plan_resize_batches_with_cap(&small, 34u64 << 20, &replace_10, cap);
        let small_lens: Vec<usize> = small_batches.iter().map(Vec::len).collect();
        assert_eq!(small_lens, vec![7, 2, 1]);

        // Medium layers (34 MiB -> 72 MiB): capped at 3 layers (216 MiB) per batch.
        let med = [34u64 << 20; 10];
        let med_batches = plan_resize_batches_with_cap(&med, 72u64 << 20, &replace_10, cap);
        assert!(med_batches.iter().all(|b| b.len() <= 3));
        assert_eq!(
            med_batches.iter().flatten().copied().collect::<Vec<_>>(),
            (0..10).collect::<Vec<_>>()
        );

        // Large layers (72 MiB -> 150 MiB, 150 -> 252 MiB, 252 -> 355 MiB):
        // always makes progress with 1 layer per batch rather than staging 750+ MiB.
        for (old_mib, new_mib) in [(72u64, 150u64), (150, 252), (252, 355)] {
            let layers = [old_mib << 20; 10];
            let batches = plan_resize_batches_with_cap(&layers, new_mib << 20, &replace_10, cap);
            assert_eq!(batches.len(), 10);
            assert!(batches.iter().all(|b| b.len() == 1));
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_new_allocates_per_layer_buffers() {
        let config = base_config(3);
        let pool = match LayerKVPool::new(config, 4, 4, MetalDtype::Float16) {
            Ok(p) => p,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_new_allocates_per_layer_buffers: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        assert_eq!(pool.num_layers(), 3);
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.block_size(), 8);
        assert_eq!(pool.cache_dtype(), MetalDtype::Float16);
        for layer_idx in 0..3 {
            assert!(pool.key_cache(layer_idx).is_some(), "layer {layer_idx} K");
            assert!(pool.value_cache(layer_idx).is_some(), "layer {layer_idx} V");
        }
        assert!(
            pool.key_cache(3).is_none(),
            "out-of-range layer must return None"
        );
    }

    /// BF16 pool: `cache_dtype` round-trips through the getter and the
    /// per-layer buffer sizing matches the F16 case (both 2 bytes per
    /// element). Skipped on no-Metal hosts.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_new_allocates_bf16_pool() {
        let pool = match LayerKVPool::new(base_config(2), 4, 4, MetalDtype::BFloat16) {
            Ok(p) => p,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_new_allocates_bf16_pool: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        assert_eq!(pool.cache_dtype(), MetalDtype::BFloat16);
        assert_eq!(pool.num_layers(), 2);
    }

    /// Shape helpers compute the vLLM K layout
    /// `[num_blocks, num_kv_heads, head_size/x, block_size, x]` for a
    /// bf16 (x=8) cache and the matching V layout
    /// `[num_blocks, num_kv_heads, head_size, block_size]`.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_cache_view_shapes_bf16() {
        let pool = match LayerKVPool::new(base_config(2), 4, 4, MetalDtype::BFloat16) {
            Ok(p) => p,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_cache_view_shapes_bf16: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let x = pool.cache_pack_factor().expect("pack factor");
        assert_eq!(x, 8, "bf16 expects x=8");
        let k_shape = pool.key_cache_shape(x);
        // num_blocks=4, num_kv_heads=2, head_size=64, block_size=8.
        // head_size/x = 64/8 = 8.
        assert_eq!(k_shape, [4, 2, 8, 8, 8]);
        let v_shape = pool.value_cache_shape();
        assert_eq!(v_shape, [4, 2, 64, 8]);
    }

    /// `key_cache_array_raw` / `value_cache_array_raw` round-trip a real
    /// MLX array view that points at the per-layer Metal buffer.
    /// We only check non-null + delete; testing the buffer pointer
    /// equivalence requires `mlx_array_get_metal_buffer` after eval and
    /// is covered by a higher-level integration test.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_cache_array_raw_round_trip() {
        let pool = match LayerKVPool::new(base_config(2), 4, 4, MetalDtype::BFloat16) {
            Ok(p) => p,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_cache_array_raw_round_trip: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let k = pool.key_cache_array_raw(0).expect("key view");
        assert!(!k.is_null());
        unsafe { mlx_sys::mlx_array_delete(k) };

        let v = pool.value_cache_array_raw(0).expect("value view");
        assert!(!v.is_null());
        unsafe { mlx_sys::mlx_array_delete(v) };

        // Out-of-range layer
        let oob = pool.key_cache_array_raw(99);
        assert!(oob.is_err());
    }

    /// Cold-cache persistence operates on the exact packed BF16 bytes. Prove
    /// that the host upload is the inverse of extraction without routing
    /// through an MLX tensor or changing the native K/V layout.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_bf16_raw_block_host_metal_round_trip() {
        let pool = match LayerKVPool::new(base_config(1), 2, 2, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_bf16_raw_block_host_metal_round_trip: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        // heads=2 * head_size=64 * block_size=8 * sizeof(bf16)=2.
        let block_bytes = 2 * 64 * 8 * 2;
        let keys: Vec<u8> = (0..block_bytes).map(|i| (i % 251) as u8).collect();
        let values: Vec<u8> = (0..block_bytes).map(|i| (250 - (i % 251)) as u8).collect();

        pool.write_blocks_from_host(0, &[1], &keys, &values)
            .expect("raw BF16 upload");
        let (read_keys, read_values) = pool
            .read_blocks_to_host(0, &[1])
            .expect("raw BF16 extraction");
        assert_eq!(read_keys, keys);
        assert_eq!(read_values, values);

        let short = &keys[..keys.len() - 1];
        assert!(
            pool.write_blocks_from_host(0, &[1], short, &values)
                .is_err(),
            "malformed cold data must be rejected before Metal upload"
        );
    }

    /// Per-layer bytes for a batched-path test: every layer gets a distinct
    /// pattern, so a wrong staging offset (layer `i` written at layer `j`'s
    /// window) cannot pass by looking the same everywhere.
    #[cfg(target_os = "macos")]
    fn distinct_layer_bytes(num_layers: usize, per_side: usize) -> Vec<BlockLayerBytes> {
        (0..num_layers)
            .map(|layer| {
                let keys = (0..per_side)
                    .map(|i| ((layer * 37 + i * 7 + 1) % 251) as u8)
                    .collect();
                let values = (0..per_side)
                    .map(|i| ((layer * 91 + i * 13 + 5) % 251) as u8)
                    .collect();
                (keys, values)
            })
            .collect()
    }

    /// Seed `block_id` with a per-layer sentinel through the trusted per-layer
    /// path and return the bytes written, so a neighbouring block can be shown
    /// untouched afterwards.
    ///
    /// Reading a never-written block and asserting zeros is weaker than it
    /// looks: it cannot tell "this block was already garbage" apart from "the
    /// batched write spilled into it". The
    /// sentinel pattern differs from [`distinct_layer_bytes`] in both
    /// coefficients, so a spill of the payload is always visible.
    #[cfg(target_os = "macos")]
    fn seed_sentinel_block(
        pool: &LayerKVPool,
        block_id: u32,
        per_side: usize,
    ) -> Vec<BlockLayerBytes> {
        let sentinel: Vec<BlockLayerBytes> = (0..pool.num_layers())
            .map(|layer| {
                let keys = (0..per_side)
                    .map(|i| ((layer * 53 + i * 3 + 199) % 251) as u8)
                    .collect();
                let values = (0..per_side)
                    .map(|i| ((layer * 17 + i * 29 + 227) % 251) as u8)
                    .collect();
                (keys, values)
            })
            .collect();
        for (layer, (keys, values)) in sentinel.iter().enumerate() {
            pool.write_blocks_from_host(layer as u32, &[block_id], keys, values)
                .expect("sentinel seed");
        }
        sentinel
    }

    /// Read every block of every layer through the trusted per-layer path.
    /// Used to assert the pool is untouched after a rejected batched write.
    #[cfg(target_os = "macos")]
    fn snapshot_pool(pool: &LayerKVPool) -> Vec<BlockLayerBytes> {
        let mut out = Vec::new();
        for block in 0..pool.num_blocks() {
            for layer in 0..pool.num_layers() as u32 {
                out.push(pool.read_blocks_to_host(layer, &[block]).expect("readback"));
            }
        }
        out
    }

    /// The batched whole-block write must land byte-identical bytes to the
    /// per-layer write it replaces, and the batched whole-block read must
    /// return byte-identical bytes to the per-layer read it replaces. Uses a
    /// non-zero block id and distinct per-layer contents so a block-offset or
    /// layer-offset bug cannot coincidentally agree.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_batched_block_io_matches_per_layer_path() {
        const LAYERS: usize = 4;
        let pool = match LayerKVPool::new(base_config(LAYERS as u32), 4, 4, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_batched_block_io_matches_per_layer_path: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        // heads=2 * head_size=64 * block_size=8 * sizeof(bf16)=2.
        let per_side = 2 * 64 * 8 * 2;
        let payload = distinct_layer_bytes(LAYERS, per_side);
        let sentinel = seed_sentinel_block(&pool, 0, per_side);

        // Same payload, two different non-zero blocks: one uploaded the old
        // way, one the batched way.
        let per_layer_block = 1u32;
        let batched_block = 3u32;
        for (layer, (keys, values)) in payload.iter().enumerate() {
            pool.write_blocks_from_host(layer as u32, &[per_layer_block], keys, values)
                .expect("per-layer upload");
        }
        let borrowed: Vec<(&[u8], &[u8])> = payload
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        pool.write_block_all_layers(batched_block, &borrowed)
            .expect("batched upload");

        for (layer, (keys, values)) in payload.iter().enumerate() {
            let (old_k, old_v) = pool
                .read_blocks_to_host(layer as u32, &[per_layer_block])
                .expect("per-layer readback");
            let (new_k, new_v) = pool
                .read_blocks_to_host(layer as u32, &[batched_block])
                .expect("per-layer readback of batched block");
            assert_eq!(&new_k, &old_k, "layer {layer} keys differ between paths");
            assert_eq!(&new_v, &old_v, "layer {layer} values differ between paths");
            assert_eq!(&new_k, keys, "layer {layer} keys differ from input");
            assert_eq!(&new_v, values, "layer {layer} values differ from input");
        }

        // Read side: batched readback == per-layer readback, per layer.
        let batched_read = pool
            .read_block_all_layers(batched_block)
            .expect("batched readback");
        assert_eq!(batched_read.len(), LAYERS);
        for (layer, (keys, values)) in batched_read.iter().enumerate() {
            let (old_k, old_v) = pool
                .read_blocks_to_host(layer as u32, &[batched_block])
                .expect("per-layer readback");
            assert_eq!(keys, &old_k, "layer {layer} batched-read keys differ");
            assert_eq!(values, &old_v, "layer {layer} batched-read values differ");
            assert_eq!(
                keys, &payload[layer].0,
                "layer {layer} keys differ from input"
            );
            assert_eq!(
                values, &payload[layer].1,
                "layer {layer} values differ from input"
            );
        }

        // The neighbouring block still holds its sentinel — proves the batched
        // write did not spill across block slots.
        let untouched = pool
            .read_block_all_layers(0)
            .expect("batched readback of untouched block");
        assert_eq!(
            untouched, sentinel,
            "batched write must not touch other block slots"
        );
    }

    /// The partial-overwrite invariant: every rejection path must leave the
    /// pool bit-for-bit unmodified. The byte-length cases deliberately corrupt
    /// the LAST layer, which is exactly what a lazily validating
    /// implementation would only notice after blitting all the earlier layers.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_batched_write_rejections_leave_pool_unmodified() {
        const LAYERS: usize = 4;
        let pool = match LayerKVPool::new(base_config(LAYERS as u32), 4, 4, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_batched_write_rejections_leave_pool_unmodified: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let per_side = 2 * 64 * 8 * 2;
        let good = distinct_layer_bytes(LAYERS, per_side);
        let borrowed: Vec<(&[u8], &[u8])> = good
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        pool.write_block_all_layers(2, &borrowed).expect("seed");
        let before = snapshot_pool(&pool);

        // A wholly different payload, so any byte that does land is visible.
        let poison = distinct_layer_bytes(LAYERS, per_side)
            .into_iter()
            .map(|(k, v)| {
                (
                    k.iter().map(|b| b ^ 0xff).collect::<Vec<u8>>(),
                    v.iter().map(|b| b ^ 0xff).collect::<Vec<u8>>(),
                )
            })
            .collect::<Vec<_>>();

        // 1. Too few layers.
        let short_count: Vec<(&[u8], &[u8])> = poison[..LAYERS - 1]
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        let err = pool
            .write_block_all_layers(2, &short_count)
            .expect_err("wrong layer count must be rejected");
        assert!(err.contains("layer count"), "unexpected error: {err}");

        // 2. Too many layers.
        let mut long = poison.clone();
        long.push(poison[0].clone());
        let long_count: Vec<(&[u8], &[u8])> = long
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        assert!(
            pool.write_block_all_layers(2, &long_count).is_err(),
            "extra layer must be rejected"
        );

        // 3. Last layer's keys are one byte short.
        let mut bad_keys: Vec<(&[u8], &[u8])> = poison
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        bad_keys[LAYERS - 1].0 = &poison[LAYERS - 1].0[..per_side - 1];
        let err = pool
            .write_block_all_layers(2, &bad_keys)
            .expect_err("short keys must be rejected");
        assert!(
            err.contains(&format!("layer {}", LAYERS - 1)),
            "error must name the offending layer: {err}"
        );

        // 4. Last layer's values are one byte short.
        let mut bad_values: Vec<(&[u8], &[u8])> = poison
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        bad_values[LAYERS - 1].1 = &poison[LAYERS - 1].1[..per_side - 1];
        assert!(
            pool.write_block_all_layers(2, &bad_values).is_err(),
            "short values must be rejected"
        );

        // 5. Out-of-range block id.
        let all_good: Vec<(&[u8], &[u8])> = poison
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        let err = pool
            .write_block_all_layers(pool.num_blocks(), &all_good)
            .expect_err("out-of-range block id must be rejected");
        assert!(err.contains("num_blocks"), "unexpected error: {err}");

        assert_eq!(
            snapshot_pool(&pool),
            before,
            "a rejected batched write must not modify any byte of the pool"
        );

        // The read side rejects an out-of-range block id too.
        assert!(pool.read_block_all_layers(pool.num_blocks()).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn multi_block_upload_validates_the_entire_chain_and_reuses_staging() {
        let pool =
            LayerKVPool::new_inner(base_config(4), 4, 4, MetalDtype::BFloat16, false).unwrap();
        let payload = distinct_layer_bytes(4, 2 * 64 * 8 * 2);
        let borrow = || {
            payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect::<Vec<_>>()
        };
        let uploads = vec![(0, borrow()), (2, borrow())];
        pool.write_blocks_all_layers(&uploads).unwrap();
        assert_eq!(pool.read_block_all_layers(0).unwrap(), payload);
        assert_eq!(pool.read_block_all_layers(2).unwrap(), payload);
        let before = snapshot_pool(&pool);
        let pointers = {
            let guard = pool.restore_staging.lock().unwrap();
            let (k, v) = guard.as_ref().unwrap();
            (k.contents(), v.contents())
        };
        // A malformed later block must reject before writing the earlier one.
        let poison = poison_layer_bytes(&payload);
        let mut invalid = vec![
            (
                0,
                poison
                    .iter()
                    .map(|(k, v)| (k.as_slice(), v.as_slice()))
                    .collect(),
            ),
            (2, borrow()),
        ];
        invalid[1].1[3].1 = &payload[3].1[..1];
        assert!(pool.write_blocks_all_layers(&invalid).is_err());
        assert_eq!(snapshot_pool(&pool), before);
        assert!(
            pool.write_blocks_all_layers(&[(0, borrow()), (0, borrow())])
                .is_err()
        );
        pool.write_blocks_all_layers(&uploads).unwrap();
        let guard = pool.restore_staging.lock().unwrap();
        let (k, v) = guard.as_ref().unwrap();
        assert_eq!((k.contents(), v.contents()), pointers);
        assert!(k.length() + v.length() <= RESTORE_STAGING_BYTES);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn shared_transfers_match_gpu_bytes_and_preserve_storage_on_growth() {
        let Ok(state) = crate::metal::MetalState::get() else {
            return;
        };
        if !state.device.has_unified_memory() {
            return;
        }
        for dtype in [MetalDtype::Float16, MetalDtype::BFloat16] {
            let config = base_config(3);
            let pool = LayerKVPool::new_inner(config, 4, 8, dtype, true).unwrap();
            let (key_bytes, _) = pool.block_blob_bytes().unwrap();
            let payload = distinct_layer_bytes(3, key_bytes as usize);
            let borrow = || {
                payload
                    .iter()
                    .map(|(k, v)| (k.as_slice(), v.as_slice()))
                    .collect::<Vec<_>>()
            };
            pool.write_blocks_all_layers(&[(0, borrow()), (2, borrow())])
                .unwrap();
            // This API always uses a GPU staging blit, independently of the
            // optimized all-layer transfer. It sees exactly the CPU-written bits.
            for (layer, expected) in payload.iter().enumerate() {
                assert_eq!(
                    pool.read_blocks_to_host(layer as u32, &[2]).unwrap(),
                    *expected
                );
            }
            let before = pool.read_block_all_layers(0).unwrap();
            let poison = poison_layer_bytes(&payload);
            let mut malformed = vec![
                (
                    0,
                    poison
                        .iter()
                        .map(|(k, v)| (k.as_slice(), v.as_slice()))
                        .collect::<Vec<_>>(),
                ),
                (2, borrow()),
            ];
            malformed[1].1[2].1 = &payload[2].1[..1];
            assert!(pool.write_blocks_all_layers(&malformed).is_err());
            assert!(
                pool.write_blocks_all_layers(&[(0, borrow()), (0, borrow())])
                    .is_err()
            );
            assert_eq!(pool.read_block_all_layers(0).unwrap(), before);
            // Conversely, complete GPU writes must be visible to CPU capture.
            for (layer, (k, v)) in poison.iter().enumerate() {
                pool.write_blocks_from_host(layer as u32, &[2], k, v)
                    .unwrap();
            }
            assert_eq!(pool.read_block_all_layers(2).unwrap(), poison);
            assert!(pool.grow_to(8).unwrap());
            assert_eq!(pool.read_block_all_layers(0).unwrap(), payload);
            assert_eq!(pool.read_block_all_layers(2).unwrap(), poison);
            pool.write_blocks_all_layers(&[(7, borrow())]).unwrap();
            assert_eq!(pool.read_block_all_layers(7).unwrap(), payload);
            assert!(pool.inner_read().layers.iter().all(LayerPlanes::all_shared));
            assert!(
                pool.restore_staging.lock().unwrap().is_none(),
                "CPU transfers must not allocate staging"
            );
        }
        let private =
            LayerKVPool::new_inner(base_config(2), 4, 8, MetalDtype::BFloat16, false).unwrap();
        assert!(private.grow_to(8).unwrap());
        assert!(private.inner_read().layers.iter().all(|layer| {
            layer
                .planes()
                .all(|(_, b)| b.storage_mode() == metal::MTLStorageMode::Private)
        }));
    }

    /// Which side of a layer's `(key, value)` pair a mutation shrinks.
    ///
    /// Both are checked by `check_slot_fits`, and a test that only ever shrinks
    /// the key buffer cannot tell the `("value", ..)` row of that loop from a
    /// deleted one.
    #[cfg(target_os = "macos")]
    #[derive(Clone, Copy)]
    enum ShrinkSide {
        Key,
        Value,
    }

    /// Swap one layer's key OR value buffer for a 1-byte one — exactly the
    /// placeholder `new_for_test` used to hand every caller — and return the
    /// pair that was there so the caller can put it back.
    ///
    /// The LAST layer is the victim on purpose: a check that inspects only
    /// layer 0 passes with this in place.
    #[cfg(target_os = "macos")]
    fn shrink_layer_buffer(pool: &LayerKVPool, layer_idx: usize, side: ShrinkSide) -> LayerPlanes {
        use crate::metal::MetalState;
        use metal::MTLResourceOptions;
        let state = MetalState::get().expect("metal state for the shrink");
        let mut inner = pool.inner_write();
        let saved = inner.layers[layer_idx].clone();
        let stub = TrackedMetalBuffer::new(
            state
                .device
                .try_new_buffer(1, MTLResourceOptions::StorageModePrivate)
                .expect("stub buffer must allocate"),
        );
        match side {
            ShrinkSide::Key => inner.layers[layer_idx].key = stub,
            ShrinkSide::Value => inner.layers[layer_idx].value = stub,
        }
        saved
    }

    /// A payload that differs from `distinct_layer_bytes` in every byte, so a
    /// blit that should have been rejected is visible in a pool snapshot.
    ///
    /// Re-offering the SAME bytes the pool was seeded with cannot show that:
    /// an unchecked write would rewrite each layer with what was already
    /// there and the snapshot would compare equal.
    #[cfg(target_os = "macos")]
    fn poison_layer_bytes(payload: &[BlockLayerBytes]) -> Vec<BlockLayerBytes> {
        payload
            .iter()
            .map(|(keys, values)| {
                (
                    keys.iter().map(|byte| byte ^ 0xff).collect(),
                    values.iter().map(|byte| byte ^ 0xff).collect(),
                )
            })
            .collect()
    }

    /// `block_id < num_blocks` says the id is a legal index. It does NOT say
    /// the layer's buffer is big enough to hold that slot, and the two came
    /// apart for real: `new_for_test` allocated 1-byte buffers while reporting
    /// `num_blocks = 8`, so the whole-block entry points blitted 1024 bytes a
    /// side out of a 1-byte buffer on every `mlx-core` GDN sidecar test.
    ///
    /// Metal does not catch it. The oversized blit was measured on this
    /// machine finishing `Completed` with a nil error, so `observe` cannot
    /// see it; under `MTL_DEBUG_LAYER=1` the same blit aborts the process.
    /// The only thing that can reject it is a length check in Rust.
    ///
    /// Dies if `check_slot_fits_all_layers` is dropped from either entry
    /// point, if it is narrowed to layer 0, or if either the `("key", ..)` or
    /// the `("value", ..)` row is dropped from `check_slot_fits`'s loop.
    ///
    /// The rejected write offers POISON rather than the bytes already in the
    /// pool, so the "did not modify the pool" assertion is a real detector: an
    /// unchecked write reaches every non-victim layer, and re-offering the
    /// seeded bytes would have left the snapshot equal either way.
    #[cfg(target_os = "macos")]
    #[test]
    fn batched_block_io_rejects_a_layer_buffer_too_small_for_the_slot() {
        const LAYERS: usize = 4;
        let pool = match LayerKVPool::new(base_config(LAYERS as u32), 4, 4, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping batched_block_io_rejects_a_layer_buffer_too_small: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let per_side = 2 * 64 * 8 * 2;
        let payload = distinct_layer_bytes(LAYERS, per_side);
        let borrowed: Vec<(&[u8], &[u8])> = payload
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        let poison = poison_layer_bytes(&payload);
        let poison_borrowed: Vec<(&[u8], &[u8])> = poison
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        pool.write_block_all_layers(2, &borrowed).expect("seed");
        let before = snapshot_pool(&pool);

        let victim = LAYERS - 1;
        for side in [ShrinkSide::Key, ShrinkSide::Value] {
            let saved = shrink_layer_buffer(&pool, victim, side);

            let read_err = pool.read_block_all_layers(2).expect_err(
                "reading a block out of a 1-byte layer buffer must be rejected, not blitted",
            );
            let write_err = pool.write_block_all_layers(2, &poison_borrowed).expect_err(
                "writing a block into a 1-byte layer buffer must be rejected, not blitted",
            );
            for (label, err) in [("read", &read_err), ("write", &write_err)] {
                assert!(
                    err.contains(&format!("layer {victim}")),
                    "{label} error must name the offending layer: {err}"
                );
                assert!(
                    err.contains("is 1 bytes"),
                    "{label} error must report the buffer's real length: {err}"
                );
                assert!(
                    err.contains(&format!("{per_side} bytes per block")),
                    "{label} error must report the slot size it needed: {err}"
                );
            }

            // Restore the real buffer, then prove neither rejection touched the
            // pool: both must return before the first blit is encoded, which is
            // the partial-overwrite invariant `write_block_all_layers` documents.
            pool.inner_write().layers[victim] = saved;
            assert_eq!(
                snapshot_pool(&pool),
                before,
                "a transfer rejected for a short buffer must not modify any byte of the pool"
            );
        }
    }

    /// The per-layer pair carries the same defect and is the one that runs in
    /// production — `PagedKVCacheAdapter::read_kv_range` calls
    /// `read_blocks_to_host` on every cache-hit prefill.
    ///
    /// The `Value` arm is what covers `check_slot_fits`'s `("value", ..)` row:
    /// with only the value buffer short, an unchecked write still blits the
    /// full-size KEY into the real key buffer, so the poison shows up in the
    /// snapshot after the value buffer is put back.
    #[cfg(target_os = "macos")]
    #[test]
    fn per_layer_block_io_rejects_a_layer_buffer_too_small_for_the_slot() {
        const LAYERS: usize = 4;
        let pool = match LayerKVPool::new(base_config(LAYERS as u32), 4, 4, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping per_layer_block_io_rejects_a_layer_buffer_too_small: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let per_side = 2 * 64 * 8 * 2;
        let payload = distinct_layer_bytes(LAYERS, per_side);
        let borrowed: Vec<(&[u8], &[u8])> = payload
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        let poison = poison_layer_bytes(&payload);
        pool.write_block_all_layers(2, &borrowed).expect("seed");
        let before = snapshot_pool(&pool);

        let victim = LAYERS - 1;
        for side in [ShrinkSide::Key, ShrinkSide::Value] {
            let saved = shrink_layer_buffer(&pool, victim, side);

            let read_err = pool
                .read_blocks_to_host(victim as u32, &[2])
                .expect_err("per-layer read out of a 1-byte buffer must be rejected");
            let (keys, values) = &poison[victim];
            let write_err = pool
                .write_blocks_from_host(victim as u32, &[2], keys, values)
                .expect_err("per-layer write into a 1-byte buffer must be rejected");
            for (label, err) in [("read", &read_err), ("write", &write_err)] {
                assert!(
                    err.contains(&format!("layer {victim}")),
                    "{label} error must name the offending layer: {err}"
                );
                assert!(
                    err.contains("is 1 bytes"),
                    "{label} error must report the buffer's real length: {err}"
                );
            }

            // An untouched layer of the same pool still works, so the check
            // rejects the short buffer rather than the call.
            pool.read_blocks_to_host(0, &[2])
                .expect("a correctly sized layer must still transfer");

            pool.inner_write().layers[victim] = saved;
            assert_eq!(
                snapshot_pool(&pool),
                before,
                "a per-layer transfer rejected for a short buffer must not modify the pool"
            );
        }
    }

    /// `new_for_test` pools must be able to do the block I/O the `mlx-core`
    /// GDN sidecar tests drive through them. With 1-byte buffers the transfer
    /// was encoded anyway and "succeeded" against uninitialized staging bytes;
    /// the round trip below is what tells those two states apart.
    ///
    /// Dies if `new_for_test` goes back to 1-byte buffers — with the length
    /// check present both calls return `Err`, and without it the readback
    /// returns allocation garbage instead of the payload.
    #[cfg(target_os = "macos")]
    #[test]
    fn new_for_test_pools_round_trip_a_whole_block() {
        const LAYERS: u32 = 2;
        const NUM_BLOCKS: u32 = 4;
        let pool = match LayerKVPool::new_for_test(
            base_config(LAYERS),
            NUM_BLOCKS,
            LAYERS,
            MetalDtype::Float16,
        ) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping new_for_test_pools_round_trip_a_whole_block: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new_for_test failure: {e}"),
        };
        let PlaneBytes {
            key: key_block_size,
            value: value_block_size,
            ..
        } = pool.plane_bytes().expect("pool geometry");
        for layer in 0..LAYERS as usize {
            let inner = pool.inner_read();
            assert_eq!(
                inner.layers[layer].key.length(),
                key_block_size * NUM_BLOCKS as u64,
                "layer {layer} key buffer must hold every block slot"
            );
            assert_eq!(
                inner.layers[layer].value.length(),
                value_block_size * NUM_BLOCKS as u64,
                "layer {layer} value buffer must hold every block slot"
            );
        }

        let per_side = key_block_size as usize;
        let sentinel = seed_sentinel_block(&pool, 0, per_side);
        let payload = distinct_layer_bytes(LAYERS as usize, per_side);
        let borrowed: Vec<(&[u8], &[u8])> = payload
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        pool.write_block_all_layers(2, &borrowed)
            .expect("batched write into a test pool");
        let read_back = pool
            .read_block_all_layers(2)
            .expect("batched read from a test pool");
        assert_eq!(
            read_back, payload,
            "a test pool must return the bytes that were written to it"
        );
        assert_eq!(
            pool.read_block_all_layers(0)
                .expect("batched read of the sentinel block"),
            sentinel,
            "the write must land in block 2's slot only"
        );
    }

    /// `new_for_test` skips `config.validate()`, so nothing upstream bounds
    /// the geometry it is handed. The byte count must therefore be computed
    /// with checked arithmetic and capped, not multiplied out and allocated.
    ///
    /// Needs no GPU: both rejections happen before `MetalState::get`.
    #[cfg(target_os = "macos")]
    #[test]
    fn new_for_test_rejects_a_geometry_it_cannot_allocate() {
        // 1. The product overflows u64 outright.
        let overflowing = PagedAttentionConfig {
            block_size: u32::MAX,
            num_kv_heads: u32::MAX,
            head_size: u32::MAX,
            num_layers: 1,
            ..PagedAttentionConfig::default()
        };
        let err = LayerKVPool::new_for_test(overflowing, u32::MAX, 1, MetalDtype::Float16)
            .map(|_| ())
            .expect_err("a geometry whose byte count overflows u64 must be rejected");
        assert!(
            err.contains("overflow"),
            "expected an overflow rejection, got: {err}"
        );

        // 2. The product fits, but the pool would be far larger than any test
        //    needs. Silently allocating it is worse than an `Err`.
        let huge = LayerKVPool::new_for_test(base_config(2), 100_000, 2, MetalDtype::Float16)
            .map(|_| ())
            .expect_err("a pool over the test cap must be rejected");
        assert!(
            huge.contains("test-pool cap"),
            "expected a cap rejection, got: {huge}"
        );
    }

    /// `max_num_blocks < num_blocks` is a contradiction: the pool would
    /// start larger than its own growth ceiling. Rejected before any Metal
    /// work, so this runs without a GPU.
    #[test]
    fn test_new_rejects_max_below_num_blocks() {
        let res = LayerKVPool::new(base_config(2), 4, 2, MetalDtype::Float16);
        let msg = res
            .err()
            .expect("max_num_blocks < num_blocks must be rejected");
        assert!(
            msg.contains("max_num_blocks"),
            "error must mention max_num_blocks, got: {msg}"
        );
    }

    /// End-to-end growth: a pool allocated small with headroom up to
    /// `max_num_blocks` preserves every written byte across two grows, the
    /// newly exposed block-id range is writable, no-op and over-max grows
    /// return `Ok(false)`, and `generation` tracks exactly the successful
    /// swaps.
    #[cfg(target_os = "macos")]
    #[test]
    fn grow_to_preserves_bytes_and_extends_the_writable_range() {
        const LAYERS: u32 = 3;
        const INITIAL: u32 = 4;
        const MAX: u32 = 8;
        let pool = match LayerKVPool::new(base_config(LAYERS), INITIAL, MAX, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping grow_to_preserves_bytes_and_extends_the_writable_range: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        assert_eq!(pool.num_blocks(), INITIAL);
        assert_eq!(pool.max_num_blocks(), MAX);
        assert_eq!(pool.generation(), 0);
        // heads=2 * head_size=64 * block_size=8 * sizeof(bf16)=2 per side.
        let per_side = 2 * 64 * 8 * 2u64;
        let expected_total = |blocks: u32| per_side * 2 * blocks as u64 * LAYERS as u64;
        assert_eq!(pool.total_bytes(), expected_total(INITIAL));
        let old_layer0_key = pool.key_cache(0).expect("layer 0 key buffer");

        // Seed every initial block with a per-layer, per-block pattern.
        let mut seeds: Vec<Vec<BlockLayerBytes>> = Vec::new();
        for block in 0..INITIAL {
            let payload = distinct_layer_bytes(LAYERS as usize, per_side as usize)
                .into_iter()
                .map(|(k, v)| {
                    (
                        k.iter().map(|b| b ^ (block as u8)).collect::<Vec<u8>>(),
                        v.iter().map(|b| b ^ (block as u8)).collect::<Vec<u8>>(),
                    )
                })
                .collect::<Vec<_>>();
            let borrowed: Vec<(&[u8], &[u8])> = payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            pool.write_block_all_layers(block, &borrowed)
                .expect("seed write");
            seeds.push(payload);
        }

        // No-op grows: below, equal, and beyond the max all decline without
        // touching state.
        for target in [INITIAL - 1, INITIAL, MAX + 1] {
            assert!(
                !pool.grow_to(target).expect("no-op grow"),
                "grow_to({target}) must be a no-op"
            );
        }
        assert_eq!(pool.num_blocks(), INITIAL);
        assert_eq!(pool.generation(), 0);

        // First grow: 4 -> 6.
        assert!(pool.grow_to(6).expect("grow to 6"));
        assert_eq!(pool.num_blocks(), 6);
        assert_eq!(pool.generation(), 1);
        assert_eq!(pool.total_bytes(), expected_total(6));
        // The swap really happened: the pool now hands out a different buffer.
        assert_ne!(
            pool.key_cache(0).expect("layer 0 key buffer").as_ptr(),
            old_layer0_key.as_ptr(),
            "a successful grow must swap in freshly allocated buffers"
        );

        // Second grow: 6 -> 8 (the max). Composes with the first.
        assert!(pool.grow_to(MAX).expect("grow to max"));
        assert_eq!(pool.num_blocks(), MAX);
        assert_eq!(pool.generation(), 2);
        assert_eq!(pool.total_bytes(), expected_total(MAX));
        assert!(
            !pool.grow_to(MAX + 1).expect("over-max grow"),
            "growing past max_num_blocks must decline"
        );
        assert_eq!(pool.generation(), 2);

        // Every byte written before both grows reads back identically.
        for (block, payload) in seeds.iter().enumerate() {
            let read_back = pool
                .read_block_all_layers(block as u32)
                .expect("readback of pre-grow block");
            assert_eq!(
                &read_back, payload,
                "block {block} must survive both grows byte-for-byte"
            );
        }

        // The newly exposed range is writable and readable.
        for block in [5u32, 7] {
            let payload = distinct_layer_bytes(LAYERS as usize, per_side as usize);
            let borrowed: Vec<(&[u8], &[u8])> = payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            pool.write_block_all_layers(block, &borrowed)
                .expect("write into the grown range");
            let read_back = pool
                .read_block_all_layers(block)
                .expect("readback from the grown range");
            assert_eq!(read_back, payload, "block {block} in the grown range");
        }

        // And the pre-grow bytes are still intact after those writes.
        for (block, payload) in seeds.iter().enumerate() {
            let read_back = pool
                .read_block_all_layers(block as u32)
                .expect("final readback of pre-grow block");
            assert_eq!(
                &read_back, payload,
                "block {block} after grown-range writes"
            );
        }
    }

    /// Gate: a grow that fails at layer 2 of 4 keeps layers 0 and 1 swapped
    /// to the larger size with their bytes, leaves `num_blocks` at the old
    /// count, counts the real buffer lengths, and a retry finishes. Mutation:
    /// allocate and blit every layer before swapping any (build-then-swap) →
    /// red (layer 0 still at the old size).
    #[cfg(target_os = "macos")]
    #[test]
    fn grow_to_failing_part_way_keeps_grown_layers_valid() {
        const LAYERS: u32 = 4;
        const INITIAL: u32 = 4;
        const MAX: u32 = 8;
        const FAIL_AT: usize = 2;
        let pool = match LayerKVPool::new(base_config(LAYERS), INITIAL, MAX, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping grow_to_failing_part_way_keeps_grown_layers_valid: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let per_side = 2 * 64 * 8 * 2u64;
        let mut seeds: Vec<Vec<BlockLayerBytes>> = Vec::new();
        for block in 0..INITIAL {
            let payload = distinct_layer_bytes(LAYERS as usize, per_side as usize)
                .into_iter()
                .map(|(k, v)| {
                    (
                        k.iter().map(|b| b ^ (block as u8)).collect::<Vec<u8>>(),
                        v.iter().map(|b| b ^ (block as u8)).collect::<Vec<u8>>(),
                    )
                })
                .collect::<Vec<_>>();
            let borrowed: Vec<(&[u8], &[u8])> = payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            pool.write_block_all_layers(block, &borrowed)
                .expect("seed write");
            seeds.push(payload);
        }
        let layer_len = |layer: u32| {
            (
                pool.key_cache(layer).expect("key").length(),
                pool.value_cache(layer).expect("value").length(),
            )
        };
        let old_len = (per_side * INITIAL as u64, per_side * INITIAL as u64);
        let new_len = (per_side * MAX as u64, per_side * MAX as u64);
        let untouched = pool.key_cache(FAIL_AT as u32).expect("key").as_ptr();

        GROW_FAIL_AT_LAYER.with(|cell| cell.set(Some(FAIL_AT)));
        let failed = pool.grow_to(MAX);
        GROW_FAIL_AT_LAYER.with(|cell| cell.set(None));
        assert!(failed.is_err(), "the injected failure must surface");
        for layer in 0..LAYERS {
            let expected = if (layer as usize) < FAIL_AT {
                new_len
            } else {
                old_len
            };
            assert_eq!(
                layer_len(layer),
                expected,
                "layer {layer} after the failure"
            );
        }
        assert_eq!(
            pool.key_cache(FAIL_AT as u32).expect("key").as_ptr(),
            untouched
        );
        assert_eq!(pool.num_blocks(), INITIAL);
        assert_eq!(pool.generation(), 1);
        assert_eq!(
            pool.total_bytes(),
            2 * per_side
                * (FAIL_AT as u64 * MAX as u64 + (LAYERS as u64 - FAIL_AT as u64) * INITIAL as u64)
        );
        for (block, payload) in seeds.iter().enumerate() {
            assert_eq!(
                &pool.read_block_all_layers(block as u32).expect("readback"),
                payload,
                "block {block} after the failed grow"
            );
        }

        assert!(pool.grow_to(MAX).expect("retry"));
        assert_eq!(pool.num_blocks(), MAX);
        assert_eq!(pool.generation(), 2);
        for layer in 0..LAYERS {
            assert_eq!(layer_len(layer), new_len, "layer {layer} after the retry");
        }
        assert_eq!(
            pool.total_bytes(),
            2 * per_side * MAX as u64 * LAYERS as u64
        );
        for (block, payload) in seeds.iter().enumerate() {
            assert_eq!(
                &pool.read_block_all_layers(block as u32).expect("readback"),
                payload,
                "block {block} after the retry"
            );
        }
    }

    /// A grown pool seeded with 8 distinct blocks, `None` without Metal.
    #[cfg(target_os = "macos")]
    fn seeded_grown_pool(layers: u32) -> Option<(LayerKVPool, Vec<Vec<BlockLayerBytes>>, u64)> {
        let pool = match LayerKVPool::new(base_config(layers), 4, 8, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => return None,
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        assert!(pool.grow_to(8).expect("grow to 8"));
        let per_side = 2 * 64 * 8 * 2u64;
        let mut seeds = Vec::new();
        for block in 0..8u32 {
            let payload = distinct_layer_bytes(layers as usize, per_side as usize)
                .into_iter()
                .map(|(k, v)| {
                    (
                        k.iter().map(|b| b ^ (block as u8 + 1)).collect::<Vec<u8>>(),
                        v.iter().map(|b| b ^ (block as u8 + 1)).collect::<Vec<u8>>(),
                    )
                })
                .collect::<Vec<_>>();
            let borrowed: Vec<(&[u8], &[u8])> = payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            pool.write_block_all_layers(block, &borrowed)
                .expect("seed write");
            seeds.push(payload);
        }
        Some((pool, seeds, per_side))
    }

    /// Gate: blocks 6 and 7 moved onto 1 and 2, then the pool cut to 4
    /// blocks: blocks 0 and 3 keep their bytes, 1 and 2 hold the moved
    /// bytes, block 4 is out of range, the buffers measure 4 blocks and the
    /// generation moves once. Mutation: return `Ok(())` from `move_blocks`
    /// before encoding → red (block 1 reads its own old bytes).
    #[cfg(target_os = "macos")]
    #[test]
    fn shrink_to_keeps_low_and_moved_blocks() {
        const LAYERS: u32 = 3;
        let Some((pool, seeds, per_side)) = seeded_grown_pool(LAYERS) else {
            return;
        };
        let generation = pool.generation();
        pool.move_blocks(&[(6, 1), (7, 2)]).expect("move");
        assert_eq!(pool.generation(), generation);
        assert!(pool.shrink_to(4).expect("shrink"));
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.generation(), generation + 1);
        assert_eq!(pool.total_bytes(), per_side * 2 * 4 * LAYERS as u64);
        for (block, seed) in [(0u32, 0usize), (1, 6), (2, 7), (3, 3)] {
            assert_eq!(
                pool.read_block_all_layers(block).expect("readback"),
                seeds[seed],
                "block {block}"
            );
        }
        assert!(pool.read_block_all_layers(4).is_err());
        assert!(!pool.shrink_to(4).expect("no-op shrink"));
        assert!(!pool.shrink_to(5).expect("cut above the count"));
        assert_eq!(pool.generation(), generation + 1);
        assert!(pool.grow_to(6).expect("regrow"));
        assert_eq!(pool.read_block_all_layers(1).expect("readback"), seeds[6]);
    }

    /// Gate: a cut that fails at layer 2 of 4 leaves layers 0 and 1 at the
    /// cut and 2 and 3 at the old size, `num_blocks` already at the cut,
    /// every block below it readable in every layer and the measured bytes
    /// counted; a retry finishes. Mutation: set `num_blocks` only after every
    /// layer is swapped → red (8 ≠ 4 after the failure).
    #[cfg(target_os = "macos")]
    #[test]
    fn shrink_to_failing_part_way_keeps_every_block_valid() {
        const LAYERS: u32 = 4;
        const FAIL_AT: usize = 2;
        let Some((pool, seeds, per_side)) = seeded_grown_pool(LAYERS) else {
            return;
        };
        let generation = pool.generation();
        SHRINK_FAIL_AT_LAYER.with(|cell| cell.set(Some(FAIL_AT)));
        let failed = pool.shrink_to(4);
        SHRINK_FAIL_AT_LAYER.with(|cell| cell.set(None));
        assert!(failed.is_err(), "the injected failure must surface");
        assert_eq!(pool.num_blocks(), 4);
        assert!(pool.shrink_pending(), "layers 2 and 3 still hold 8 blocks");
        assert_eq!(pool.generation(), generation + 1);
        for layer in 0..LAYERS {
            let blocks = if (layer as usize) < FAIL_AT { 4 } else { 8 };
            assert_eq!(
                pool.key_cache(layer).expect("key").length(),
                per_side * blocks,
                "layer {layer}"
            );
        }
        assert_eq!(
            pool.total_bytes(),
            2 * per_side * (FAIL_AT as u64 * 4 + (LAYERS as u64 - FAIL_AT as u64) * 8)
        );
        for (block, seed) in seeds.iter().enumerate().take(4) {
            assert_eq!(
                &pool.read_block_all_layers(block as u32).expect("readback"),
                seed,
                "block {block} after the failed cut"
            );
        }
        assert!(pool.read_block_all_layers(5).is_err());

        assert!(pool.shrink_to(4).expect("retry"));
        assert!(!pool.shrink_pending());
        assert_eq!(pool.generation(), generation + 2);
        assert_eq!(pool.total_bytes(), 2 * per_side * 4 * LAYERS as u64);
        for (block, seed) in seeds.iter().enumerate().take(4) {
            assert_eq!(
                &pool.read_block_all_layers(block as u32).expect("readback"),
                seed,
                "block {block} after the retry"
            );
        }
    }

    /// Peak-bounded batched Metal grow & shrink: verifies batch coalescing
    /// obeys `sequential_resize_peak_bytes`, preserves every byte, zero-fills
    /// newly grown slots, updates residency sets cleanly, and recovers from a
    /// transient mid-batch allocation failure via single-layer fallback.
    #[cfg(target_os = "macos")]
    #[test]
    fn metal_grow_and_shrink_batched_peak_bounded_and_oom_recovery() {
        const LAYERS: u32 = 16;
        let pool = match LayerKVPool::new(base_config(LAYERS), 4, 16, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping metal_grow_and_shrink_batched_peak_bounded_and_oom_recovery: {e}"
                );
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };

        fn observe_resize<F: FnOnce() -> Result<bool, String>>(
            f: F,
        ) -> (Result<bool, String>, Vec<(u64, usize)>) {
            RESIZE_BATCH_OBSERVER.with(|obs| *obs.borrow_mut() = Some(Vec::new()));
            let res = f();
            let log = RESIZE_BATCH_OBSERVER
                .with(|obs| obs.borrow_mut().take())
                .unwrap_or_default();
            (res, log)
        }

        let per_side = 2 * 64 * 8 * 2u64;
        let mut seeds: Vec<Vec<BlockLayerBytes>> = Vec::new();
        for block in 0..4u32 {
            let payload = distinct_layer_bytes(LAYERS as usize, per_side as usize)
                .into_iter()
                .map(|(k, v)| {
                    (
                        k.iter().map(|b| b ^ (block as u8 + 1)).collect::<Vec<u8>>(),
                        v.iter().map(|b| b ^ (block as u8 + 1)).collect::<Vec<u8>>(),
                    )
                })
                .collect::<Vec<_>>();
            let borrowed: Vec<(&[u8], &[u8])> = payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            pool.write_block_all_layers(block, &borrowed)
                .expect("seed write");
            seeds.push(payload);
        }

        let clock = crate::residency::Clock::new(600.0).expect("residency clock");
        let residency = pool.attach_residency(clock).expect("attach residency");
        let check_residency = |pool: &LayerKVPool| {
            if let Some(residency) = residency.as_ref() {
                let inner = pool.inner_read();
                assert_eq!(residency.allocation_count(), 2 * inner.layers.len() as u64);
                for layer in &inner.layers {
                    for (plane, buffer) in layer.planes() {
                        assert!(residency.contains(buffer), "{plane:?} must stay resident");
                    }
                }
                drop(inner);
                assert_eq!(residency.members_bytes(), pool.total_bytes());
            }
        };
        check_residency(&pool);

        let unit = pool.layer_bytes_for(1).expect("unit bytes");
        assert_eq!(pool.last_grow_stats(), (0, 0.0, 0.0, 0.0, 0));

        // 1. 2x grow (4 -> 8): batches [8, 4, 2, 1, 1], peak <= (16*8 + 4) * unit.
        let old_layers = pool.inner_read().layers.clone();
        let (res, log) = observe_resize(|| pool.grow_to(8));
        assert!(res.expect("batched grow 4->8"));
        let batch_lens: Vec<usize> = log.iter().map(|&(_, n)| n).collect();
        assert_eq!(batch_lens, vec![8, 4, 2, 1, 1]);
        let (grow1_batches, grow1_alloc_ms, grow1_copy_ms, grow1_sync_ms, grow1_oom_retries) =
            pool.last_grow_stats();
        assert_eq!(grow1_batches, 5);
        assert_eq!(grow1_oom_retries, 0);
        assert!(
            grow1_alloc_ms >= 0.0 && grow1_copy_ms >= 0.0 && grow1_sync_ms >= 0.0,
            "grow1 timings must be non-negative: ({grow1_alloc_ms}, {grow1_copy_ms}, {grow1_sync_ms})"
        );
        let max_live = log.iter().map(|&(bytes, _)| bytes).max().unwrap();
        assert!(
            max_live <= (16 * 8 + 4) * unit,
            "4->8 peak {max_live} exceeded admitted peak {}",
            (16 * 8 + 4) * unit
        );
        assert_eq!(pool.num_blocks(), 8);
        assert_eq!(pool.generation(), 1);
        check_residency(&pool);
        if let Some(residency) = residency.as_ref() {
            for layer in &old_layers {
                assert!(layer.planes().all(|(_, buf)| !residency.contains(buf)));
            }
        }
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(
                &pool.read_block_all_layers(b as u32).expect("readback"),
                seed,
                "block {b} preserved across batched grow"
            );
        }
        for layer in 0..LAYERS {
            let (k, v) = pool
                .read_blocks_to_host(layer, &[4, 5, 6, 7])
                .expect("zero check");
            assert!(
                k.iter().chain(&v).all(|&byte| byte == 0),
                "grown slots 4..8 on layer {layer} must be zero-filled"
            );
        }

        // 2. Transient mid-batch OOM at layer 3 during 8 -> 16:
        //    must flush layers 0..3 first, retry layer 3 alone, then go 1-by-1.
        RESIZE_TRANSIENT_OOM_ONCE_AT_LAYER.with(|c| c.set(Some(3)));
        let (res, log) = observe_resize(|| pool.grow_to(16));
        RESIZE_TRANSIENT_OOM_ONCE_AT_LAYER.with(|c| c.set(None));
        assert!(res.expect("mid-batch OOM must recover"));
        let batch_lens: Vec<usize> = log.iter().map(|&(_, n)| n).collect();
        assert_eq!(batch_lens[0], 3, "layers 0..3 must flush before retry");
        assert!(
            batch_lens[1..].iter().all(|&n| n == 1),
            "remaining layers must proceed one at a time after OOM: {batch_lens:?}"
        );
        let admitted_peak = (16 * 16 + 8) * unit;
        assert!(
            log.iter().all(|&(bytes, _)| bytes <= admitted_peak),
            "mid-batch OOM recovery exceeded admitted peak"
        );
        assert_eq!(pool.num_blocks(), 16);
        assert_eq!(pool.generation(), 2);
        let (grow2_batches, grow2_alloc_ms, grow2_copy_ms, grow2_sync_ms, grow2_oom_retries) =
            pool.last_grow_stats();
        assert_eq!(grow2_batches, batch_lens.len() as u32);
        assert_eq!(grow2_oom_retries, 1);
        assert!(
            grow2_alloc_ms >= 0.0 && grow2_copy_ms >= 0.0 && grow2_sync_ms >= 0.0,
            "grow2 timings must be non-negative: ({grow2_alloc_ms}, {grow2_copy_ms}, {grow2_sync_ms})"
        );
        check_residency(&pool);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(
                &pool.read_block_all_layers(b as u32).expect("readback"),
                seed,
                "block {b} preserved across OOM fallback grow"
            );
        }

        // 3. Batched shrink (16 -> 4): starts with 1 layer, coalesces later batches,
        //    and stays within single-layer peak (16*16 + 4) * unit.
        let (res, log) = observe_resize(|| pool.shrink_to(4));
        assert!(res.expect("batched shrink 16->4"));
        assert_eq!(log[0].1, 1, "first shrink batch must stage at most 1 layer");
        assert!(
            log.len() < 16,
            "shrink 16->4 must coalesce later batches (got {} batches)",
            log.len()
        );
        let max_live = log.iter().map(|&(bytes, _)| bytes).max().unwrap();
        assert!(
            max_live <= (16 * 16 + 4) * unit,
            "16->4 shrink peak {max_live} exceeded single-layer peak {}",
            (16 * 16 + 4) * unit
        );
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.generation(), 3);
        // Shrink must not overwrite the recorded `last_grow_stats`.
        let (post_shrink_batches, _, _, _, post_shrink_oom_retries) = pool.last_grow_stats();
        assert_eq!(post_shrink_batches, grow2_batches);
        assert_eq!(post_shrink_oom_retries, 1);
        check_residency(&pool);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(
                &pool.read_block_all_layers(b as u32).expect("readback"),
                seed,
                "block {b} preserved across batched shrink"
            );
        }
    }

    /// Test-only constructors pin `max_num_blocks == num_blocks`: a pool
    /// built by `new_for_test` is not growable and `grow_to` declines.
    #[cfg(target_os = "macos")]
    #[test]
    fn new_for_test_pools_are_not_growable() {
        let pool = match LayerKVPool::new_for_test(base_config(2), 4, 2, MetalDtype::Float16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping new_for_test_pools_are_not_growable: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new_for_test failure: {e}"),
        };
        assert_eq!(pool.max_num_blocks(), 4);
        assert!(!pool.grow_to(6).expect("grow past max"));
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.generation(), 0);
    }

    #[cfg(target_os = "macos")]
    fn resident_pool(
        layers: u32,
        blocks: u32,
        max: u32,
    ) -> Option<(LayerKVPool, std::sync::Arc<crate::residency::PoolResidency>)> {
        let pool = match LayerKVPool::new(base_config(layers), blocks, max, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => return None,
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let clock = crate::residency::Clock::new(600.0).unwrap();
        let residency = pool.attach_residency(clock).unwrap()?;
        Some((pool, residency))
    }

    #[cfg(target_os = "macos")]
    fn assert_set_holds_the_layers(
        pool: &LayerKVPool,
        residency: &crate::residency::PoolResidency,
    ) {
        let inner = pool.inner_read();
        let planes = inner
            .layers
            .iter()
            .map(|layer| layer.planes().count())
            .sum::<usize>();
        assert_eq!(residency.allocation_count(), planes as u64);
        for layer in &inner.layers {
            for (plane, buffer) in layer.planes() {
                assert!(residency.contains(buffer), "{plane:?} is not resident");
            }
        }
        drop(inner);
        assert_eq!(residency.members_bytes(), pool.total_bytes());
    }

    /// Splash `MetalAllocation::attach` / `detach`: the pool's residency set
    /// holds exactly its live layer buffers, across a grow and a shrink.
    ///
    /// Mutation M6: the grow skips the set's add/remove.
    #[cfg(target_os = "macos")]
    #[test]
    fn pool_residency_set_holds_every_layer_buffer() {
        let Some((pool, residency)) = resident_pool(4, 4, 8) else {
            eprintln!("skipping pool_residency_set_holds_every_layer_buffer: no residency sets");
            return;
        };
        assert_set_holds_the_layers(&pool, &residency);
        let old: Vec<LayerPlanes> = pool.inner_read().layers.clone();
        assert!(pool.grow_to(8).unwrap());
        assert_eq!(pool.generation(), 1);
        assert_set_holds_the_layers(&pool, &residency);
        for layer in &old {
            assert!(
                layer
                    .planes()
                    .all(|(_, buffer)| !residency.contains(buffer))
            );
        }
        assert!(pool.shrink_to(4).unwrap());
        assert_eq!(pool.generation(), 2);
        assert_set_holds_the_layers(&pool, &residency);
    }

    /// Splash `allocationDoesNotRequestResidency`: adding buffers commits the
    /// set; only the beat requests residency.
    ///
    /// Mutation M8: `add_all` / `swap` request residency per buffer.
    #[cfg(target_os = "macos")]
    #[test]
    fn allocation_does_not_request_residency() {
        let Some((pool, residency)) = resident_pool(16, 2, 4) else {
            eprintln!("skipping allocation_does_not_request_residency: no residency sets");
            return;
        };
        assert_eq!(residency.requests(), 0);
        assert!(pool.grow_to(4).unwrap());
        assert_eq!(residency.requests(), 0);
        assert!(!residency.held());
    }

    /// A command buffer that aborts must turn into an `Err`, not a silent
    /// success. The input here is FULLY valid, so every validation path
    /// returns `Ok` and the only thing that can produce an error is reading
    /// the submitted buffer's status back.
    ///
    /// Scope: the armed seam substitutes for the observation only. A real
    /// device fault reaching `cb.status()` is NOT covered — see
    /// `crate::metal::command_buffer::arm_failure`. This also deliberately
    /// does NOT assert the pool is unmodified: the blits genuinely ran, and
    /// asserting bit-equality would only pass because the seam is a lie.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_batched_write_reports_a_failed_command_buffer() {
        use crate::metal::command_buffer::arm_failure;

        const LAYERS: usize = 4;
        let pool = match LayerKVPool::new_inner(
            base_config(LAYERS as u32),
            4,
            4,
            MetalDtype::BFloat16,
            false,
        ) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_batched_write_reports_a_failed_command_buffer: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let per_side = 2 * 64 * 8 * 2;
        let good = distinct_layer_bytes(LAYERS, per_side);
        let borrowed: Vec<(&[u8], &[u8])> = good
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();

        let armed = arm_failure("LayerKVPool::write_block_all_layers");
        let err = pool
            .write_block_all_layers(2, &borrowed)
            .expect_err("an aborted command buffer must not report success");
        assert!(
            err.contains("LayerKVPool::write_block_all_layers"),
            "error must name the failed submission: {err}"
        );
        assert!(
            err.contains("did not complete"),
            "error must say the buffer never completed: {err}"
        );

        // Deliberately still armed: the arm is consumed by the call it fired
        // on, so this identical call must succeed. A sticky arm would fail
        // here and would otherwise silently poison every later submission on
        // this thread.
        pool.write_block_all_layers(2, &borrowed)
            .expect("the arm must fire exactly once");
        drop(armed);
    }

    /// The read side must reject an aborted command buffer BEFORE it copies
    /// the staging buffers out, so no `BlockLayerBytes` is ever built from
    /// bytes the GPU never wrote. That ordering is what stops the cold tier
    /// persisting a half-read block as if it were valid.
    ///
    /// Scope caveat: this test passes with the check on either side of the
    /// copy-out loop; it pins that the check exists and propagates, not where
    /// it sits. The placement is a review item.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_batched_read_reports_a_failed_command_buffer() {
        use crate::metal::command_buffer::arm_failure;

        const LAYERS: usize = 4;
        let pool = match LayerKVPool::new_inner(
            base_config(LAYERS as u32),
            4,
            4,
            MetalDtype::BFloat16,
            false,
        ) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_batched_read_reports_a_failed_command_buffer: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };

        let armed = arm_failure("LayerKVPool::read_block_all_layers");
        // `map` to the layer count first, so a failing assertion prints that
        // count rather than dumping every block byte.
        let err = pool
            .read_block_all_layers(1)
            .map(|layers| layers.len())
            .expect_err("an aborted command buffer must not yield block bytes");
        assert!(
            err.contains("LayerKVPool::read_block_all_layers"),
            "error must name the failed submission: {err}"
        );

        // Still armed, for the same one-shot reason as the write-side test.
        assert_eq!(
            pool.read_block_all_layers(1)
                .map(|layers| layers.len())
                .expect("the arm must fire exactly once"),
            LAYERS
        );
        drop(armed);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_read_block_all_layers_into_matches_vec_shared_private_and_int8() {
        use crate::metal::command_buffer::arm_failure;

        const LAYERS: usize = 3;
        let cases: &[(&str, MetalDtype, PageLayout, bool)] = &[
            (
                "bf16-shared",
                MetalDtype::BFloat16,
                PageLayout::default(),
                true,
            ),
            (
                "bf16-private",
                MetalDtype::BFloat16,
                PageLayout::default(),
                false,
            ),
            (
                "int8-ktm-shared",
                MetalDtype::Int8,
                PageLayout {
                    keys_token_major: true,
                    ..PageLayout::default()
                },
                true,
            ),
            (
                "int8-ktm-private",
                MetalDtype::Int8,
                PageLayout {
                    keys_token_major: true,
                    ..PageLayout::default()
                },
                false,
            ),
        ];

        for &(label, dtype, layout, cpu_access) in cases {
            let mut cfg = base_config(LAYERS as u32);
            if layout.keys_token_major {
                cfg.block_size = 32;
            }
            let pool = match LayerKVPool::new_inner_with_layout(
                cfg,
                4,
                4,
                dtype,
                layout,
                MetalDtype::BFloat16,
                cpu_access,
            ) {
                Ok(pool) => pool,
                Err(e) if e.contains("No Metal device found") => {
                    eprintln!("skipping test_read_block_all_layers_into ({label}): {e}");
                    return;
                }
                Err(e) => panic!("unexpected LayerKVPool construction failure ({label}): {e}"),
            };

            let (k_len, v_len) = pool.block_blob_bytes().unwrap();
            let k_len = k_len as usize;
            let v_len = v_len as usize;
            let expected_len = LAYERS * (k_len + v_len);

            let payload: Vec<BlockLayerBytes> = (0..LAYERS)
                .map(|layer| {
                    let k: Vec<u8> = (0..k_len)
                        .map(|i| ((i * 7 + layer * 41 + 13) % 251) as u8)
                        .collect();
                    let v: Vec<u8> = (0..v_len)
                        .map(|i| ((i * 11 + layer * 53 + 29) % 251) as u8)
                        .collect();
                    (k, v)
                })
                .collect();
            let borrowed: Vec<(&[u8], &[u8])> = payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            pool.write_block_all_layers(2, &borrowed).unwrap();

            let nested = pool.read_block_all_layers(2).unwrap();
            assert_eq!(nested, payload, "{label}: read_block_all_layers mismatch");

            let mut expected_flat = Vec::with_capacity(expected_len);
            for (k, v) in &nested {
                expected_flat.extend_from_slice(k);
                expected_flat.extend_from_slice(v);
            }

            let mut actual_flat = vec![0xAAu8; expected_len];
            pool.read_block_all_layers_into(2, &mut actual_flat)
                .unwrap();
            assert_eq!(
                actual_flat, expected_flat,
                "{label}: read_block_all_layers_into must match flattened read_block_all_layers"
            );

            // Wrong length and out-of-range block_id must fail without mutating `dst`.
            let mut short = vec![0xCCu8; expected_len - 1];
            assert!(pool.read_block_all_layers_into(2, &mut short).is_err());
            assert!(
                short.iter().all(|&b| b == 0xCC),
                "{label}: short dst mutated"
            );

            let mut long = vec![0xDDu8; expected_len + 1];
            assert!(pool.read_block_all_layers_into(2, &mut long).is_err());
            assert!(long.iter().all(|&b| b == 0xDD), "{label}: long dst mutated");

            let mut untouched = vec![0xEEu8; expected_len];
            assert!(
                pool.read_block_all_layers_into(pool.num_blocks(), &mut untouched)
                    .is_err()
            );
            assert!(
                untouched.iter().all(|&b| b == 0xEE),
                "{label}: out-of-range dst mutated"
            );

            // Private blit path must reject an aborted command buffer without writing `dst`.
            if !cpu_access {
                let mut aborted_dst = vec![0x5Au8; expected_len];
                let armed = arm_failure("LayerKVPool::read_block_all_layers_into");
                let err = pool
                    .read_block_all_layers_into(2, &mut aborted_dst)
                    .expect_err("aborted blit must fail");
                assert!(
                    err.contains("LayerKVPool::read_block_all_layers_into"),
                    "{label}: error must name read_block_all_layers_into: {err}"
                );
                assert!(
                    aborted_dst.iter().all(|&b| b == 0x5A),
                    "{label}: aborted blit must leave dst untouched"
                );
                pool.read_block_all_layers_into(2, &mut aborted_dst)
                    .expect("arm fires once");
                assert_eq!(aborted_dst, expected_flat, "{label}: post-arm readback");
                drop(armed);
            }
        }
    }

    /// Every other byte-level test in this module uses `head_size = 64`, so the
    /// suite never observed a second head size and could not tell
    /// `head_size`-proportional sizing from a constant. This drives
    /// `head_size = 80` — legal per `PagedAttentionConfig::validate`, and
    /// `80 % 8 == 0` so `LayerKVPool::new` accepts it on the BF16 `x = 8` arm —
    /// through both the per-layer and the batched path.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_bf16_block_io_at_head_size_80() {
        const LAYERS: usize = 3;
        // K: heads=2 * (head_size=80 / x=8) * block_size=8 * x=8 * 2 B = 2560.
        // V: heads=2 * head_size=80 * block_size=8 * 2 B = 2560.
        const PER_SIDE: usize = 2 * (80 / 8) * 8 * 8 * 2;
        let cfg = PagedAttentionConfig {
            head_size: 80,
            ..base_config(LAYERS as u32)
        };
        let pool = match LayerKVPool::new(cfg, 4, 4, MetalDtype::BFloat16) {
            Ok(pool) => pool,
            Err(e) if e.contains("No Metal device found") => {
                eprintln!("skipping test_bf16_block_io_at_head_size_80: {e}");
                return;
            }
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };
        let payload = distinct_layer_bytes(LAYERS, PER_SIDE);
        let sentinel = seed_sentinel_block(&pool, 0, PER_SIDE);

        let per_layer_block = 1u32;
        let batched_block = 3u32;
        for (layer, (keys, values)) in payload.iter().enumerate() {
            pool.write_blocks_from_host(layer as u32, &[per_layer_block], keys, values)
                .expect("per-layer upload at head_size 80");
        }
        let borrowed: Vec<(&[u8], &[u8])> = payload
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        pool.write_block_all_layers(batched_block, &borrowed)
            .expect("batched upload at head_size 80");

        let batched_read = pool
            .read_block_all_layers(batched_block)
            .expect("batched readback at head_size 80");
        assert_eq!(batched_read.len(), LAYERS);
        for (layer, (keys, values)) in batched_read.iter().enumerate() {
            // Sizing must track head_size 80, not the 64 the rest of the
            // module hard-codes (that would be 2048 per side).
            assert_eq!(keys.len(), PER_SIDE, "layer {layer} K block bytes");
            assert_eq!(values.len(), PER_SIDE, "layer {layer} V block bytes");

            let (old_k, old_v) = pool
                .read_blocks_to_host(layer as u32, &[per_layer_block])
                .expect("per-layer readback at head_size 80");
            assert_eq!(keys, &old_k, "layer {layer} keys differ between paths");
            assert_eq!(values, &old_v, "layer {layer} values differ between paths");
            assert_eq!(
                keys, &payload[layer].0,
                "layer {layer} keys differ from input"
            );
            assert_eq!(
                values, &payload[layer].1,
                "layer {layer} values differ from input"
            );
        }

        let untouched = pool
            .read_block_all_layers(0)
            .expect("batched readback of untouched block");
        assert_eq!(
            untouched, sentinel,
            "writes at head_size 80 must not touch other block slots"
        );
    }

    /// `PagedAttentionConfig::validate` accepts `head_size = 120`, but the int8
    /// pack factor is 16 and `120 / 16 = 7.5` — the packed K layout has no
    /// integral shape. `LayerKVPool::new` must refuse instead of allocating a
    /// buffer sized from the truncated quotient, which would be 8 heads-worth
    /// of lanes short of what the kernel addresses.
    #[cfg(target_os = "macos")]
    #[test]
    fn test_new_rejects_int8_head_size_not_divisible_by_pack_factor() {
        let cfg = PagedAttentionConfig {
            head_size: 120,
            block_size: 16,
            ..base_config(2)
        };
        assert!(
            cfg.validate().is_ok(),
            "head_size 120 must be config-legal, or this test proves nothing"
        );
        let msg = match LayerKVPool::new(cfg, 4, 4, MetalDtype::Int8) {
            Ok(_) => panic!("expected head_size/pack-factor rejection, got Ok"),
            Err(e) if e.contains("No Metal device found") => {
                eprintln!(
                    "skipping test_new_rejects_int8_head_size_not_divisible_by_pack_factor: {e}"
                );
                return;
            }
            Err(e) => e,
        };
        assert_eq!(
            msg,
            "head_size (120) must be divisible by x (16). Cache layout would be broken."
        );

        // The same head size is fine on the BF16 arm (`x = 8`, `120 % 8 == 0`),
        // so the rejection is about the int8 geometry and not about 120 itself.
        let bf16 = PagedAttentionConfig {
            head_size: 120,
            ..base_config(2)
        };
        assert!(
            LayerKVPool::new(bf16, 4, 4, MetalDtype::BFloat16).is_ok(),
            "head_size 120 is a multiple of the BF16 pack factor and must be accepted"
        );
    }

    #[test]
    fn test_bridge_dtype_code_table() {
        assert_eq!(bridge_dtype_code(MetalDtype::Float16).unwrap(), 2);
        assert_eq!(bridge_dtype_code(MetalDtype::BFloat16).unwrap(), 3);
        assert!(bridge_dtype_code(MetalDtype::Float32).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn validation_only_pool_tracks_zero_live_bytes() {
        let pool = LayerKVPool::new_for_validation_only(base_config(4), 8, 4, MetalDtype::Float16)
            .expect("validation-only pool");
        assert_eq!(pool.resident_bytes(), 0);
        assert_eq!(pool.inner_read().tracked_live_bytes(), 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn live_bytes_guard_tracks_partial_resize_failures_and_retries() {
        const LAYERS: u32 = 4;
        const INITIAL: u32 = 4;
        const MID: u32 = 8;
        const MAX: u32 = 16;

        let pool = match LayerKVPool::new(base_config(LAYERS), INITIAL, MAX, MetalDtype::Float16) {
            Ok(p) => p,
            Err(e) if e.contains("No Metal device") => return,
            Err(e) => panic!("unexpected LayerKVPool::new failure: {e}"),
        };

        let initial_bytes = pool.resident_bytes();
        assert!(initial_bytes > 0);
        assert_eq!(pool.inner_read().tracked_live_bytes(), initial_bytes);

        // No-op grow (same size / above max) leaves tracked bytes unchanged.
        assert!(!pool.grow_to(INITIAL).unwrap());
        assert!(!pool.grow_to(MAX + 1).unwrap());
        assert_eq!(pool.inner_read().tracked_live_bytes(), initial_bytes);

        // Partial grow failure at layer 2: layers 0..2 swapped, layers 2..4 unchanged.
        GROW_FAIL_AT_LAYER.with(|cell| cell.set(Some(2)));
        let grow_err = pool.grow_to(MAX);
        GROW_FAIL_AT_LAYER.with(|cell| cell.set(None));
        assert!(grow_err.is_err());
        let partial_grow_bytes = pool.resident_bytes();
        assert!(partial_grow_bytes > initial_bytes);
        assert_eq!(pool.inner_read().tracked_live_bytes(), partial_grow_bytes);

        // Retry grow completes remaining layers.
        assert!(pool.grow_to(MAX).unwrap());
        let full_grow_bytes = pool.resident_bytes();
        assert!(full_grow_bytes > partial_grow_bytes);
        assert_eq!(pool.inner_read().tracked_live_bytes(), full_grow_bytes);

        // Partial shrink failure at layer 2: layers 0..2 shrunk, layers 2..4 still large.
        SHRINK_FAIL_AT_LAYER.with(|cell| cell.set(Some(2)));
        let shrink_err = pool.shrink_to(MID);
        SHRINK_FAIL_AT_LAYER.with(|cell| cell.set(None));
        assert!(shrink_err.is_err());
        let partial_shrink_bytes = pool.resident_bytes();
        assert!(partial_shrink_bytes < full_grow_bytes);
        assert_eq!(pool.inner_read().tracked_live_bytes(), partial_shrink_bytes);

        // Retry shrink completes remaining layers.
        assert!(pool.shrink_to(MID).unwrap());
        let mid_bytes = pool.resident_bytes();
        assert!(mid_bytes < partial_shrink_bytes);
        assert_eq!(pool.inner_read().tracked_live_bytes(), mid_bytes);

        // Invalid shrink to 0 returns Err without changing tracked bytes.
        assert!(pool.shrink_to(0).is_err());
        assert_eq!(pool.inner_read().tracked_live_bytes(), mid_bytes);
    }
}

/// Measurement-only harness (temporary, `#[ignore]`d, not part of any gate).
/// Counterfactual for the cold-tier restore upload: production issues one
/// `write_blocks_from_host` per layer, each of which commits its own Metal
/// command buffer and blocks in `wait_until_completed`. This measures that
/// shape against encoding every layer into a single command buffer with one
/// commit+wait, which is the only difference between the two arms.
#[cfg(all(test, target_os = "macos"))]
mod upload_batching_bench {
    use super::*;
    use crate::metal::{MetalDtype, MetalState, is_metal_extraction_supported};
    use metal::MTLResourceOptions;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
    use std::time::Instant;

    const L: u32 = 28;
    const KVH: u32 = 8;
    const HS: u32 = 128;
    const BS: u32 = 16;
    const REPS: usize = 64;

    fn cfg() -> PagedAttentionConfig {
        PagedAttentionConfig {
            block_size: BS,
            gpu_memory_mb: 2048,
            head_size: HS,
            num_kv_heads: KVH,
            num_layers: L,
            max_seq_len: Some(4096),
            max_batch_size: Some(1),
        }
    }

    #[test]
    #[ignore = "measurement harness; run explicitly with --ignored"]
    fn bench_restore_chain_upload_batching() {
        let pool = LayerKVPool::new(cfg(), 32, 32, MetalDtype::BFloat16).unwrap();
        let (key_bytes, value_bytes) = pool.block_blob_bytes().unwrap();
        let keys = vec![37u8; key_bytes as usize];
        let values = vec![83u8; value_bytes as usize];
        let layers = (0..L)
            .map(|_| (keys.as_slice(), values.as_slice()))
            .collect::<Vec<_>>();
        for count in [1u32, 4, 8, 16, 32] {
            let uploads = (0..count)
                .map(|id| (id, layers.clone()))
                .collect::<Vec<_>>();
            let mut old = Vec::new();
            let mut batch = Vec::new();
            for round in 0..10 {
                for batched in if round % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    let start = Instant::now();
                    for _ in 0..4 {
                        if batched {
                            pool.write_blocks_all_layers(&uploads).unwrap();
                        } else {
                            for id in 0..count {
                                pool.write_block_all_layers(id, &layers).unwrap();
                            }
                        }
                    }
                    if round > 1 {
                        (if batched { &mut batch } else { &mut old })
                            .push(start.elapsed().as_secs_f64() * 1e3 / 4.0);
                    }
                }
            }
            old.sort_by(f64::total_cmp);
            batch.sort_by(f64::total_cmp);
            let bytes = u64::from(count) * u64::from(L) * (key_bytes + value_bytes);
            eprintln!(
                "restore_chain blocks={count} bytes={bytes} per_block_cb_ms={:.4} batched_cb_ms={:.4}",
                old[old.len() / 2],
                batch[batch.len() / 2]
            );
        }
    }

    /// Per-family cost of BOTH directions, at each model's real KV geometry:
    /// the old per-layer shape (one command buffer + commit + wait per layer)
    /// against the batched whole-block entry points that replaced it
    /// (`write_block_all_layers` on restore, `read_block_all_layers` on
    /// capture). Both arms call the real production APIs.
    #[test]
    #[ignore = "measurement harness; run explicitly with --ignored"]
    fn bench_block_io_cost_by_model_family() {
        if !is_metal_extraction_supported() {
            eprintln!("skipping: no Metal");
            return;
        }
        // (label, layers, kv_heads, head_size)
        let families = [
            ("qwen3-0.6b-mlx-bf16", 28u32, 8u32, 128u32),
            ("gemma-4-e2b-it-mlx", 35, 1, 256),
            ("Qwen3.5-0.8B (24L/2H/256)", 24, 2, 256),
            ("Qwen dense 27B (16L/4H/256)", 16, 4, 256),
        ];
        let f = |d: std::time::Duration| d.as_secs_f64() * 1e3 / REPS as f64;
        eprintln!(
            "\n=== per-block cost, per-layer vs batched (block_size {BS}, bf16, {REPS} reps) ==="
        );
        for (label, l, kvh, hs) in families {
            let c = PagedAttentionConfig {
                block_size: BS,
                gpu_memory_mb: 2048,
                head_size: hs,
                num_kv_heads: kvh,
                num_layers: l,
                max_seq_len: Some(4096),
                max_batch_size: Some(1),
            };
            let pool = match LayerKVPool::new(c, 8, 8, MetalDtype::BFloat16) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("  {label}: skipped ({e})");
                    continue;
                }
            };
            let per_side = (kvh * hs * BS * 2) as usize;
            let owned: Vec<(Vec<u8>, Vec<u8>)> = (0..l as usize)
                .map(|layer| {
                    (
                        (0..per_side)
                            .map(|i| ((layer * 37 + i) % 251) as u8)
                            .collect(),
                        (0..per_side)
                            .map(|i| ((layer * 91 + i * 3) % 251) as u8)
                            .collect(),
                    )
                })
                .collect();
            let borrowed: Vec<(&[u8], &[u8])> = owned
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect();
            let bid = 3u32;

            let write_per_layer = |pool: &LayerKVPool| {
                for (layer, (k, v)) in owned.iter().enumerate() {
                    pool.write_blocks_from_host(layer as u32, &[bid], k, v)
                        .unwrap();
                }
            };
            let read_per_layer = |pool: &LayerKVPool| {
                let mut out = Vec::with_capacity(l as usize);
                for layer in 0..l {
                    out.push(pool.read_blocks_to_host(layer, &[bid]).unwrap());
                }
                std::hint::black_box(&out);
            };
            for _ in 0..4 {
                write_per_layer(&pool);
                pool.write_block_all_layers(bid, &borrowed).unwrap();
                read_per_layer(&pool);
                std::hint::black_box(pool.read_block_all_layers(bid).unwrap());
            }

            let t = Instant::now();
            for _ in 0..REPS {
                write_per_layer(&pool);
            }
            let w_old = t.elapsed();
            let t = Instant::now();
            for _ in 0..REPS {
                pool.write_block_all_layers(bid, &borrowed).unwrap();
            }
            let w_new = t.elapsed();
            let t = Instant::now();
            for _ in 0..REPS {
                read_per_layer(&pool);
            }
            let r_old = t.elapsed();
            let t = Instant::now();
            for _ in 0..REPS {
                std::hint::black_box(pool.read_block_all_layers(bid).unwrap());
            }
            let r_new = t.elapsed();

            eprintln!(
                "\n  {label} — {l} layers, {} B/block ({} B/token)",
                per_side * 2 * l as usize,
                per_side * 2 * l as usize / BS as usize
            );
            eprintln!(
                "    restore upload  per-layer {:7.3} ms -> batched {:6.3} ms   {:5.1}x",
                f(w_old),
                f(w_new),
                f(w_old) / f(w_new)
            );
            eprintln!(
                "    capture readback per-layer {:6.3} ms -> batched {:6.3} ms   {:5.1}x",
                f(r_old),
                f(r_new),
                f(r_old) / f(r_new)
            );
        }
    }

    /// Per-family upload cost: production per-layer shape vs one batched
    /// command buffer, for each model's real KV geometry.
    #[test]
    #[ignore = "measurement harness; run explicitly with --ignored"]
    fn bench_upload_cost_by_model_family() {
        if !is_metal_extraction_supported() {
            eprintln!("skipping: no Metal");
            return;
        }
        // (label, layers, kv_heads, head_size)
        let families = [
            ("qwen3-0.6b-mlx-bf16", 28u32, 8u32, 128u32),
            ("gemma-4-e2b-it-mlx", 35, 1, 256),
            ("Qwen3.5-0.8B (24L/2H/256)", 24, 2, 256),
            ("Qwen dense 27B (16L/4H/256)", 16, 4, 256),
        ];
        eprintln!("\n=== per-block upload cost by family (block_size {BS}, bf16) ===");
        for (label, l, kvh, hs) in families {
            let c = PagedAttentionConfig {
                block_size: BS,
                gpu_memory_mb: 2048,
                head_size: hs,
                num_kv_heads: kvh,
                num_layers: l,
                max_seq_len: Some(4096),
                max_batch_size: Some(1),
            };
            let pool = match LayerKVPool::new(c, 8, 8, MetalDtype::BFloat16) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("  {label}: skipped ({e})");
                    continue;
                }
            };
            let per_side = (kvh * hs * BS * 2) as usize;
            let keys: Vec<u8> = (0..per_side).map(|i| (i % 251) as u8).collect();
            let values: Vec<u8> = (0..per_side).map(|i| (250 - (i % 251)) as u8).collect();
            let bid = 3u32;
            let st = MetalState::get().unwrap();
            for _ in 0..4 {
                for x in 0..l {
                    pool.write_blocks_from_host(x, &[bid], &keys, &values)
                        .unwrap();
                }
            }
            let t = Instant::now();
            for _ in 0..REPS {
                for x in 0..l {
                    pool.write_blocks_from_host(x, &[bid], &keys, &values)
                        .unwrap();
                }
            }
            let pl = t.elapsed();
            let t = Instant::now();
            for _ in 0..REPS {
                let ks = st
                    .device
                    .try_new_buffer_with_slice(&keys, MTLResourceOptions::StorageModeShared)
                    .expect("staging keys buffer must allocate");
                let vs = st
                    .device
                    .try_new_buffer_with_slice(&values, MTLResourceOptions::StorageModeShared)
                    .expect("staging values buffer must allocate");
                let cb = st
                    .command_queue
                    .try_new_command_buffer()
                    .expect("queue must provide a command buffer");
                let bl = cb
                    .try_new_blit_command_encoder()
                    .expect("command buffer must provide a blit encoder");
                for x in 0..l as usize {
                    let LayerPlanes {
                        key: kc, value: vc, ..
                    } = pool.inner_read().layers[x].clone();
                    bl.copy_from_buffer(&ks, 0, &kc, bid as u64 * per_side as u64, per_side as u64);
                    bl.copy_from_buffer(&vs, 0, &vc, bid as u64 * per_side as u64, per_side as u64);
                }
                bl.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
            let ba = t.elapsed();
            let f = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            eprintln!(
                "  {label:26} {l:2}L  {:7} B/blk  {:5} B/token | per-layer {:7.3} ms  batched \
                 {:6.3} ms  {:5.1}x",
                per_side * 2 * l as usize,
                per_side * 2 * l as usize / BS as usize,
                f(pl) / REPS as f64,
                f(ba) / REPS as f64,
                f(pl) / f(ba)
            );
        }
    }

    #[test]
    #[ignore = "measurement harness; run explicitly with --ignored"]
    fn bench_per_layer_commit_vs_single_command_buffer() {
        if !is_metal_extraction_supported() {
            eprintln!("skipping: no Metal");
            return;
        }
        let pool = match LayerKVPool::new(cfg(), 8, 8, MetalDtype::BFloat16) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("skipping: {e}");
                return;
            }
        };
        let per_side = (KVH * HS * BS * 2) as usize;
        let keys: Vec<u8> = (0..per_side).map(|i| (i % 251) as u8).collect();
        let values: Vec<u8> = (0..per_side).map(|i| (250 - (i % 251)) as u8).collect();
        let block_id = 3u32;

        // Arm 1: production shape — one write_blocks_from_host per layer.
        for _ in 0..4 {
            for l in 0..L {
                pool.write_blocks_from_host(l, &[block_id], &keys, &values)
                    .unwrap();
            }
        }
        let t = Instant::now();
        for _ in 0..REPS {
            for l in 0..L {
                pool.write_blocks_from_host(l, &[block_id], &keys, &values)
                    .unwrap();
            }
        }
        let per_layer = t.elapsed();

        // Arm 2: identical blits, one command buffer, one commit+wait.
        let state = MetalState::get().unwrap();
        let key_block_size = per_side as u64;
        let value_block_size = per_side as u64;
        let batched_once = |pool: &LayerKVPool| {
            let ks = state
                .device
                .try_new_buffer_with_slice(&keys, MTLResourceOptions::StorageModeShared)
                .expect("staging keys buffer must allocate");
            let vs = state
                .device
                .try_new_buffer_with_slice(&values, MTLResourceOptions::StorageModeShared)
                .expect("staging values buffer must allocate");
            let cb = state
                .command_queue
                .try_new_command_buffer()
                .expect("queue must provide a command buffer");
            let blit = cb
                .try_new_blit_command_encoder()
                .expect("command buffer must provide a blit encoder");
            for l in 0..L as usize {
                let LayerPlanes {
                    key: kc, value: vc, ..
                } = pool.inner_read().layers[l].clone();
                blit.copy_from_buffer(
                    &ks,
                    0,
                    &kc,
                    block_id as u64 * key_block_size,
                    key_block_size,
                );
                blit.copy_from_buffer(
                    &vs,
                    0,
                    &vc,
                    block_id as u64 * value_block_size,
                    value_block_size,
                );
            }
            blit.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        };
        for _ in 0..4 {
            batched_once(&pool);
        }
        let t = Instant::now();
        for _ in 0..REPS {
            batched_once(&pool);
        }
        let batched = t.elapsed();

        // Arm 3: bare command-buffer round-trip cost (no blits at all).
        let t = Instant::now();
        for _ in 0..REPS * L as usize {
            let cb = state
                .command_queue
                .try_new_command_buffer()
                .expect("queue must provide a command buffer");
            let blit = cb
                .try_new_blit_command_encoder()
                .expect("command buffer must provide a blit encoder");
            blit.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }
        let empty = t.elapsed();

        // Arm 4: per-layer commit+wait, but staging buffers allocated ONCE.
        // Isolates command-buffer round-trip cost from staging allocation.
        let ks_reuse = state
            .device
            .try_new_buffer_with_slice(&keys, MTLResourceOptions::StorageModeShared)
            .expect("staging keys buffer must allocate");
        let vs_reuse = state
            .device
            .try_new_buffer_with_slice(&values, MTLResourceOptions::StorageModeShared)
            .expect("staging values buffer must allocate");
        let t = Instant::now();
        for _ in 0..REPS {
            for l in 0..L as usize {
                let LayerPlanes {
                    key: kc, value: vc, ..
                } = pool.inner_read().layers[l].clone();
                let cb = state
                    .command_queue
                    .try_new_command_buffer()
                    .expect("queue must provide a command buffer");
                let blit = cb
                    .try_new_blit_command_encoder()
                    .expect("command buffer must provide a blit encoder");
                blit.copy_from_buffer(
                    &ks_reuse,
                    0,
                    &kc,
                    block_id as u64 * key_block_size,
                    key_block_size,
                );
                blit.copy_from_buffer(
                    &vs_reuse,
                    0,
                    &vc,
                    block_id as u64 * value_block_size,
                    value_block_size,
                );
                blit.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            }
        }
        let per_layer_reused_staging = t.elapsed();

        // Arm 5: single command buffer, but a fresh staging pair per layer.
        // Isolates staging allocation cost from command-buffer round-trips.
        let t = Instant::now();
        for _ in 0..REPS {
            let cb = state
                .command_queue
                .try_new_command_buffer()
                .expect("queue must provide a command buffer");
            let blit = cb
                .try_new_blit_command_encoder()
                .expect("command buffer must provide a blit encoder");
            let mut hold = Vec::with_capacity(L as usize * 2);
            for l in 0..L as usize {
                let ks = state
                    .device
                    .try_new_buffer_with_slice(&keys, MTLResourceOptions::StorageModeShared)
                    .expect("staging keys buffer must allocate");
                let vs = state
                    .device
                    .try_new_buffer_with_slice(&values, MTLResourceOptions::StorageModeShared)
                    .expect("staging values buffer must allocate");
                let LayerPlanes {
                    key: kc, value: vc, ..
                } = pool.inner_read().layers[l].clone();
                blit.copy_from_buffer(
                    &ks,
                    0,
                    &kc,
                    block_id as u64 * key_block_size,
                    key_block_size,
                );
                blit.copy_from_buffer(
                    &vs,
                    0,
                    &vc,
                    block_id as u64 * value_block_size,
                    value_block_size,
                );
                hold.push((ks, vs));
            }
            blit.end_encoding();
            cb.commit();
            cb.wait_until_completed();
        }
        let one_cb_fresh_staging = t.elapsed();

        // Arm 6: staging allocation alone (no GPU work at all).
        let t = Instant::now();
        for _ in 0..REPS {
            let mut hold = Vec::with_capacity(L as usize * 2);
            for _ in 0..L as usize {
                hold.push((
                    state
                        .device
                        .try_new_buffer_with_slice(&keys, MTLResourceOptions::StorageModeShared)
                        .expect("staging keys buffer must allocate"),
                    state
                        .device
                        .try_new_buffer_with_slice(&values, MTLResourceOptions::StorageModeShared)
                        .expect("staging values buffer must allocate"),
                ));
            }
            std::hint::black_box(&hold);
        }
        let staging_alloc_only = t.elapsed();

        let f = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        eprintln!(
            "\n=== upload of one {L}-layer block ({} B), {REPS} reps ===",
            per_side * 2 * L as usize
        );
        eprintln!(
            "  per-layer  ({L} commit+wait): {:8.4} ms/block",
            f(per_layer) / REPS as f64
        );
        eprintln!(
            "  batched    (1 commit+wait):  {:8.4} ms/block",
            f(batched) / REPS as f64
        );
        eprintln!(
            "  speedup from batching:       {:8.2}x",
            f(per_layer) / f(batched)
        );
        eprintln!(
            "  bare empty command buffer:   {:8.4} ms each  ({:.4} ms x {L} = {:.4} ms/block of pure round-trip)",
            f(empty) / (REPS * L as usize) as f64,
            f(empty) / (REPS * L as usize) as f64,
            f(empty) / REPS as f64
        );
        eprintln!("  --- isolating the two changes that differ between the arms ---");
        eprintln!(
            "  {L} commit+wait, staging reused ONCE: {:8.4} ms/block  (cost of command buffers alone)",
            f(per_layer_reused_staging) / REPS as f64
        );
        eprintln!(
            "  1 commit+wait, {} fresh staging bufs: {:8.4} ms/block  (cost of allocations alone)",
            L * 2,
            f(one_cb_fresh_staging) / REPS as f64
        );
        eprintln!(
            "  {} staging allocations, no GPU work:  {:8.4} ms/block",
            L * 2,
            f(staging_alloc_only) / REPS as f64
        );

        // Arms 7/8: the same two shapes, but with unrelated GPU work in flight on
        // the SAME process-wide command queue (metal/state.rs:33) — the real
        // condition during a turn, where inference owns the queue. Each
        // `wait_until_completed` then also waits out whatever is queued ahead.
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let big: Vec<u8> = vec![7u8; 4 << 20];
        let bg = std::thread::spawn(move || {
            let st = MetalState::get().unwrap();
            let a = st
                .device
                .try_new_buffer_with_slice(&big, MTLResourceOptions::StorageModeShared)
                .expect("background source buffer must allocate");
            let b = st
                .device
                .try_new_buffer(big.len() as u64, MTLResourceOptions::StorageModePrivate)
                .expect("background destination buffer must allocate");
            let mut n = 0u64;
            while !stop_bg.load(AtomicOrdering::Relaxed) {
                let cb = st
                    .command_queue
                    .try_new_command_buffer()
                    .expect("queue must provide a command buffer");
                let bl = cb
                    .try_new_blit_command_encoder()
                    .expect("command buffer must provide a blit encoder");
                for _ in 0..8 {
                    bl.copy_from_buffer(&a, 0, &b, 0, big.len() as u64);
                }
                bl.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                n += 1;
            }
            n
        });
        std::thread::sleep(std::time::Duration::from_millis(200));
        let t = Instant::now();
        for _ in 0..REPS {
            for l in 0..L {
                pool.write_blocks_from_host(l, &[block_id], &keys, &values)
                    .unwrap();
            }
        }
        let per_layer_busy = t.elapsed();
        let t = Instant::now();
        for _ in 0..REPS {
            batched_once(&pool);
        }
        let batched_busy = t.elapsed();
        stop.store(true, AtomicOrdering::Relaxed);
        let bg_iters = bg.join().unwrap();

        eprintln!("  --- same two shapes with the GPU queue busy ({bg_iters} bg submissions) ---");
        eprintln!(
            "  per-layer, GPU busy:         {:8.4} ms/block  ({:.2}x its own idle number)",
            f(per_layer_busy) / REPS as f64,
            f(per_layer_busy) / f(per_layer)
        );
        eprintln!(
            "  batched,   GPU busy:         {:8.4} ms/block  ({:.2}x its own idle number)",
            f(batched_busy) / REPS as f64,
            f(batched_busy) / f(batched)
        );
        eprintln!(
            "  batching speedup when busy:  {:8.2}x",
            f(per_layer_busy) / f(batched_busy)
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod int8_tests {
    use super::*;

    const H: usize = 4;
    const D: usize = 256;
    const BS: usize = 16;
    const X: usize = 16;
    const DATA: usize = H * D * BS;
    const SCALES: usize = H * BS * 4;

    fn int8_config(num_layers: u32) -> PagedAttentionConfig {
        PagedAttentionConfig {
            block_size: BS as u32,
            gpu_memory_mb: 256,
            head_size: D as u32,
            num_kv_heads: H as u32,
            num_layers,
            max_seq_len: Some(256),
            max_batch_size: Some(1),
        }
    }

    fn metal() -> bool {
        crate::metal::MetalState::get().is_ok()
    }

    /// The int8 element and f32 scale written for (block, layer, side, head,
    /// token, dimension); every block, layer and side differs.
    fn element(block: usize, layer: usize, side: usize, h: usize, t: usize, d: usize) -> i8 {
        (((block * 131 + layer * 61 + side * 29 + h * 17 + t * 7 + d * 3) % 255) as i32 - 127) as i8
    }

    fn scale(block: usize, layer: usize, side: usize, h: usize, t: usize) -> f32 {
        1.0 + (block * 1000 + layer * 100 + side * 50 + h * 16 + t) as f32 / 64.0
    }

    /// Splash `PageStorage::layerSpans` blob of one side: data in the pool's
    /// layout (K vLLM x=16, V `splash_kv_value_element`), then the scales at
    /// `splash_q8_scale_index`.
    fn blob(block: usize, layer: usize, side: usize) -> Vec<u8> {
        let mut out = vec![0u8; DATA + SCALES];
        for h in 0..H {
            for t in 0..BS {
                for d in 0..D {
                    let index = if side == 0 {
                        ((h * (D / X) + d / X) * BS + t) * X + d % X
                    } else {
                        (h * D + d) * BS + t
                    };
                    out[index] = element(block, layer, side, h, t, d) as u8;
                }
                let at = DATA + (h * BS + t) * 4;
                out[at..at + 4].copy_from_slice(&scale(block, layer, side, h, t).to_ne_bytes());
            }
        }
        out
    }

    fn blobs(block: usize, layers: usize) -> Vec<BlockLayerBytes> {
        (0..layers)
            .map(|layer| (blob(block, layer, 0), blob(block, layer, 1)))
            .collect()
    }

    fn upload(block: u32, payload: &[BlockLayerBytes]) -> BlockUpload<'_> {
        (
            block,
            payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect(),
        )
    }

    /// Shape, dtype code and host bytes of an MLX view over a Shared buffer.
    fn view(raw: *mut mlx_sys::mlx_array) -> (Vec<i64>, i32, *const u8) {
        assert!(!raw.is_null());
        unsafe {
            let ndim = mlx_sys::mlx_array_ndim(raw);
            let mut shape = vec![0i64; ndim];
            mlx_sys::mlx_array_shape(raw, shape.as_mut_ptr());
            let dtype = mlx_sys::mlx_array_dtype(raw);
            let data = mlx_sys::mlx_array_data_ptr(raw) as *const u8;
            assert!(!data.is_null(), "a Shared pool view has host data");
            (shape, dtype, data)
        }
    }

    fn row_major(shape: &[i64], index: &[usize]) -> usize {
        shape
            .iter()
            .zip(index)
            .fold(0usize, |flat, (&dim, &i)| flat * dim as usize + i)
    }

    #[test]
    fn int8_is_its_own_kind() {
        let int8 = MetalDtype::Int8;
        assert_eq!(int8.size(), 1);
        assert_eq!(int8.io_dtype(), MetalDtype::BFloat16);
        assert_eq!(int8.scale_bytes(), 4);
        assert_eq!(int8.type_string(), "char");
        assert_eq!(MetalDtype::BFloat16.io_dtype(), MetalDtype::BFloat16);
        assert_eq!(MetalDtype::BFloat16.scale_bytes(), 0);
        assert_eq!(LayerKVPool::cache_dtype_layout(int8), Ok((1, 16)));
        assert_eq!(bridge_dtype_code(int8), Ok(6));
    }

    /// A Flash Next page (Splash `QwenHybridLayout::kvLayout`): K and V
    /// token-major views, a bf16 index plane after the K/V planes in the
    /// block (Splash `PageStorage::indexPlaneOffset`), counted in the block
    /// bytes and kept across a grow; no per-layer host blob and no raw
    /// kernel. Mutation H1:
    /// `require_vllm_page` accepts every layout → red.
    #[test]
    fn selected_block_page_has_an_index_plane_and_no_host_blob() {
        if !metal() {
            return;
        }
        let layout = PageLayout {
            values_token_major: true,
            index_rows: 4,
            index_dimension: 128,
            ..PageLayout::default()
        };
        let pool =
            LayerKVPool::new_with_layout(int8_config(2), 3, 6, MetalDtype::Int8, layout).unwrap();
        let index = (4 * 128 * 2) as u64;
        assert_eq!(
            pool.bytes_per_block(),
            Ok(2 * (2 * (DATA + SCALES) as u64 + index))
        );
        assert_eq!(
            pool.layer_bytes_for(3),
            Ok(3 * (2 * (DATA + SCALES) as u64 + index))
        );
        assert!(pool.grow_to(6).unwrap());
        assert_eq!(pool.total_bytes(), 6 * pool.bytes_per_block().unwrap());
        {
            let inner = pool.inner_read();
            for layer in &inner.layers {
                assert_eq!(layer.index.as_ref().map(|b| b.length()), Some(6 * index));
                let order: Vec<Plane> = layer.planes().map(|(plane, _)| plane).collect();
                assert_eq!(
                    order,
                    [
                        Plane::Key,
                        Plane::KeyScale,
                        Plane::Value,
                        Plane::ValueScale,
                        Plane::Index
                    ]
                );
            }
        }
        for (raw, shape, code) in [
            (pool.key_cache_array_raw(1).unwrap(), vec![6, 4, 16, 256], 6),
            (
                pool.value_cache_array_raw(1).unwrap(),
                vec![6, 4, 16, 256],
                6,
            ),
            (pool.index_array_raw(1).unwrap(), vec![6, 4, 128], 3),
        ] {
            unsafe {
                let ndim = mlx_sys::mlx_array_ndim(raw);
                let mut dims = vec![0i64; ndim];
                mlx_sys::mlx_array_shape(raw, dims.as_mut_ptr());
                assert_eq!(dims, shape);
                assert_eq!(mlx_sys::mlx_array_dtype(raw), code);
                mlx_sys::mlx_array_delete(raw);
            }
        }
        assert!(pool.read_blocks_to_host(0, &[0]).is_err());
        assert!(
            LayerKVPool::new_with_layout(
                int8_config(2),
                3,
                6,
                MetalDtype::Int8,
                PageLayout {
                    index_rows: 3,
                    ..layout
                }
            )
            .is_err()
        );
    }

    /// A Flash Next page crosses the host whole: the value side carries V,
    /// its scales and the index slot, and a write then a read of every layer
    /// gives each plane's bytes back, the index plane holding the index slot.
    /// Mutation: the index slot sits at offset 0 of the value blob → red.
    #[test]
    fn flash_next_pages_cross_the_host() {
        if !metal() {
            return;
        }
        let layout = PageLayout {
            values_token_major: true,
            index_rows: 4,
            index_dimension: 128,
            ..PageLayout::default()
        };
        let index = 4 * 128 * 2;
        let pool =
            LayerKVPool::new_with_layout(int8_config(2), 3, 3, MetalDtype::Int8, layout).unwrap();
        assert_eq!(
            pool.block_blob_bytes(),
            Ok(((DATA + SCALES) as u64, (DATA + SCALES + index) as u64))
        );
        let side = |layer: usize, which: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((i * 7 + layer * 31 + which * 101) % 251) as u8)
                .collect()
        };
        let payload: Vec<BlockLayerBytes> = (0..2)
            .map(|layer| {
                (
                    side(layer, 0, DATA + SCALES),
                    side(layer, 1, DATA + SCALES + index),
                )
            })
            .collect();
        pool.write_blocks_all_layers(&[upload(2, &payload)])
            .unwrap();
        assert_eq!(pool.read_block_all_layers(2).unwrap(), payload);
        for (layer, (_, values)) in payload.iter().enumerate() {
            let raw = pool.index_array_raw(layer as u32).unwrap();
            let (_, _, data) = view(raw);
            let plane = unsafe { std::slice::from_raw_parts(data.add(2 * index), index) }.to_vec();
            unsafe { mlx_sys::mlx_array_delete(raw) };
            assert_eq!(plane, &values[DATA + SCALES..], "layer {layer} index plane");
        }
    }

    /// Mutation M2: `plane_bytes_for` leaves the scale bytes out.
    #[test]
    fn int8_pool_has_four_planes() {
        if !metal() {
            return;
        }
        let pool = LayerKVPool::new_for_test(int8_config(2), 5, 2, MetalDtype::Int8).unwrap();
        {
            let inner = pool.inner_read();
            for layer in &inner.layers {
                assert_eq!(layer.key.length(), (5 * DATA) as u64);
                assert_eq!(layer.value.length(), (5 * DATA) as u64);
                let (key_scales, value_scales) = layer.scales.as_ref().expect("int8 scale planes");
                assert_eq!(key_scales.length(), (5 * SCALES) as u64);
                assert_eq!(value_scales.length(), (5 * SCALES) as u64);
                let order: Vec<Plane> = layer.planes().map(|(plane, _)| plane).collect();
                assert_eq!(
                    order,
                    [Plane::Key, Plane::KeyScale, Plane::Value, Plane::ValueScale]
                );
            }
        }
        assert_eq!(
            pool.block_blob_bytes(),
            Ok(((DATA + SCALES) as u64, (DATA + SCALES) as u64))
        );
        let per_block =
            crate::profile::bytes_per_block(2, H as u32, D as u32, BS as u32, MetalDtype::Int8)
                .unwrap();
        assert_eq!(pool.total_bytes(), 5 * per_block);
        assert_eq!(pool.layer_bytes_for(5), Ok(5 * per_block / 2));
        for (raw, shape, code) in [
            (
                pool.key_cache_array_raw(1).unwrap(),
                vec![5, 4, 16, 16, 16],
                6,
            ),
            (
                pool.value_cache_array_raw(1).unwrap(),
                vec![5, 4, 256, 16],
                6,
            ),
            (pool.key_scale_array_raw(1).unwrap(), vec![5, 4, 16], 0),
            (pool.value_scale_array_raw(1).unwrap(), vec![5, 4, 16], 0),
        ] {
            unsafe {
                let ndim = mlx_sys::mlx_array_ndim(raw);
                let mut dims = vec![0i64; ndim];
                mlx_sys::mlx_array_shape(raw, dims.as_mut_ptr());
                assert_eq!(dims, shape);
                assert_eq!(mlx_sys::mlx_array_dtype(raw), code);
                mlx_sys::mlx_array_delete(raw);
            }
        }

        let bf16 = LayerKVPool::new_for_test(int8_config(2), 5, 2, MetalDtype::BFloat16).unwrap();
        assert!(
            bf16.inner_read()
                .layers
                .iter()
                .all(|layer| layer.scales.is_none())
        );
        assert!(bf16.key_scale_array_raw(0).is_err());
        let bf16_block =
            crate::profile::bytes_per_block(2, H as u32, D as u32, BS as u32, MetalDtype::BFloat16)
                .unwrap();
        assert_eq!(bf16.total_bytes(), 5 * bf16_block);
        assert_eq!(
            bf16.block_blob_bytes(),
            Ok(((2 * DATA) as u64, (2 * DATA) as u64))
        );
    }

    /// Layout gate, host half: every K / V / scale element written through
    /// host IO is read back through the MLX views at the index formulas.
    ///
    /// Mutation M3: the V view is built token-major `[nb, H, bs, D]`.
    #[test]
    fn int8_layout_matches_the_index_formulas() {
        if !metal() {
            return;
        }
        let pool = LayerKVPool::new_inner(int8_config(2), 5, 5, MetalDtype::Int8, true).unwrap();
        if !pool.inner_read().layers.iter().all(LayerPlanes::all_shared) {
            return;
        }
        for block in [0usize, 3] {
            let (k, v) = (blob(block, 1, 0), blob(block, 1, 1));
            pool.write_blocks_from_host(1, &[block as u32], &k, &v)
                .unwrap();
        }
        let key = pool.key_cache_array_raw(1).unwrap();
        let value = pool.value_cache_array_raw(1).unwrap();
        let key_scale = pool.key_scale_array_raw(1).unwrap();
        let value_scale = pool.value_scale_array_raw(1).unwrap();
        let (key_shape, key_code, key_data) = view(key);
        let (value_shape, value_code, value_data) = view(value);
        let (scale_shape, _, key_scale_data) = view(key_scale);
        let (_, _, value_scale_data) = view(value_scale);
        assert_eq!((key_code, value_code), (6, 6));
        assert_eq!(key_shape, [5, 4, 16, 16, 16]);
        assert_eq!(value_shape, [5, 4, 256, 16], "V is dimension-major");
        assert_eq!(scale_shape, [5, 4, 16]);
        for block in [0usize, 3] {
            for h in 0..H {
                for t in 0..BS {
                    for d in 0..D {
                        let k = unsafe {
                            *key_data.add(row_major(&key_shape, &[block, h, d / X, t, d % X]))
                        } as i8;
                        let v =
                            unsafe { *value_data.add(row_major(&value_shape, &[block, h, d, t])) }
                                as i8;
                        assert_eq!(
                            k,
                            element(block, 1, 0, h, t, d),
                            "K b{block} h{h} t{t} d{d}"
                        );
                        assert_eq!(
                            v,
                            element(block, 1, 1, h, t, d),
                            "V b{block} h{h} t{t} d{d}"
                        );
                    }
                    let at = row_major(&scale_shape, &[block, h, t]);
                    let read = |data: *const u8| unsafe { *(data as *const f32).add(at) };
                    assert_eq!(read(key_scale_data), scale(block, 1, 0, h, t));
                    assert_eq!(read(value_scale_data), scale(block, 1, 1, h, t));
                }
            }
        }
        unsafe {
            for raw in [key, value, key_scale, value_scale] {
                mlx_sys::mlx_array_delete(raw);
            }
        }
        assert_eq!(
            pool.read_block_all_layers(3).unwrap()[1],
            (blob(3, 1, 0), blob(3, 1, 1))
        );
        let (keys, values) = pool.read_blocks_to_host(1, &[3, 0]).unwrap();
        assert_eq!(keys, [blob(3, 1, 0), blob(0, 1, 0)].concat());
        assert_eq!(values, [blob(3, 1, 1), blob(0, 1, 1)].concat());

        let private = LayerKVPool::new_for_test(int8_config(2), 5, 2, MetalDtype::Int8).unwrap();
        private
            .write_blocks_from_host(1, &[3], &blob(3, 1, 0), &blob(3, 1, 1))
            .unwrap();
        assert_eq!(
            private.read_block_all_layers(3).unwrap()[1],
            (blob(3, 1, 0), blob(3, 1, 1))
        );
        assert_eq!(
            private.read_blocks_to_host(1, &[3]).unwrap(),
            (blob(3, 1, 0), blob(3, 1, 1))
        );
    }

    /// Mutation M4: `move_blocks` skips the scale slots.
    #[test]
    fn int8_host_io_carries_every_plane() {
        if !metal() {
            return;
        }
        for shared in [true, false] {
            let pool =
                LayerKVPool::new_inner(int8_config(2), 4, 4, MetalDtype::Int8, shared).unwrap();
            let payloads: Vec<Vec<BlockLayerBytes>> = (0..3).map(|block| blobs(block, 2)).collect();
            pool.write_blocks_all_layers(&[
                upload(0, &payloads[0]),
                upload(1, &payloads[1]),
                upload(2, &payloads[2]),
            ])
            .unwrap();
            for (block, payload) in payloads.iter().enumerate() {
                assert_eq!(&pool.read_block_all_layers(block as u32).unwrap(), payload);
            }
            pool.write_block_all_layers(
                3,
                &payloads[2]
                    .iter()
                    .map(|(k, v)| (k.as_slice(), v.as_slice()))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            assert_eq!(pool.read_block_all_layers(3).unwrap(), payloads[2]);
            pool.move_blocks(&[(2, 0)]).unwrap();
            assert_eq!(
                pool.read_block_all_layers(0).unwrap(),
                payloads[2],
                "shared={shared}"
            );
            assert!(pool.shrink_to(2).unwrap());
            assert!(!pool.shrink_pending());
            assert_eq!(pool.read_block_all_layers(0).unwrap(), payloads[2]);
            assert_eq!(pool.read_block_all_layers(1).unwrap(), payloads[1]);
            assert_eq!(pool.total_bytes(), 2 * pool.layer_bytes_for(2).unwrap());
        }
    }

    /// Mutation M5: `grow_to` skips the scale planes' blit.
    #[test]
    fn grow_to_carries_four_planes() {
        if !metal() {
            return;
        }
        for shared in [true, false] {
            let pool =
                LayerKVPool::new_inner(int8_config(2), 4, 8, MetalDtype::Int8, shared).unwrap();
            let payloads: Vec<Vec<BlockLayerBytes>> = (0..4).map(|block| blobs(block, 2)).collect();
            let uploads: Vec<BlockUpload<'_>> = payloads
                .iter()
                .enumerate()
                .map(|(block, payload)| upload(block as u32, payload))
                .collect();
            pool.write_blocks_all_layers(&uploads).unwrap();
            assert!(pool.grow_to(8).unwrap());
            assert_eq!(pool.generation(), 1);
            assert_eq!(pool.num_blocks(), 8);
            for (block, payload) in payloads.iter().enumerate() {
                assert_eq!(
                    &pool.read_block_all_layers(block as u32).unwrap(),
                    payload,
                    "block {block} shared={shared}"
                );
            }
            let fresh = blobs(7, 2);
            pool.write_blocks_all_layers(&[upload(7, &fresh)]).unwrap();
            assert_eq!(pool.read_block_all_layers(7).unwrap(), fresh);
            let per_block =
                crate::profile::bytes_per_block(2, H as u32, D as u32, BS as u32, MetalDtype::Int8)
                    .unwrap();
            assert_eq!(pool.total_bytes(), 8 * per_block);
        }
    }

    /// Mutation M6: `swap_resident` passes K/V only.
    #[test]
    fn pool_residency_set_holds_every_plane() {
        if !metal() {
            return;
        }
        let pool = LayerKVPool::new(int8_config(2), 4, 8, MetalDtype::Int8).unwrap();
        let clock = crate::residency::Clock::new(600.0).unwrap();
        let Some(residency) = pool.attach_residency(clock).unwrap() else {
            return;
        };
        let holds = |pool: &LayerKVPool| {
            let inner = pool.inner_read();
            assert_eq!(residency.allocation_count(), 4 * inner.layers.len() as u64);
            for layer in &inner.layers {
                for (plane, buffer) in layer.planes() {
                    assert!(residency.contains(buffer), "{plane:?} is not resident");
                }
            }
            drop(inner);
            assert_eq!(residency.members_bytes(), pool.total_bytes());
        };
        holds(&pool);
        let old: Vec<LayerPlanes> = pool.inner_read().layers.clone();
        assert!(pool.grow_to(8).unwrap());
        holds(&pool);
        for layer in &old {
            assert!(
                layer
                    .planes()
                    .all(|(_, buffer)| !residency.contains(buffer))
            );
        }
        assert!(pool.shrink_to(4).unwrap());
        holds(&pool);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod zero_fill_tests {
    use super::*;
    use crate::metal::MetalState;

    fn config() -> PagedAttentionConfig {
        PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 256,
            head_size: 128,
            num_kv_heads: 2,
            num_layers: 2,
            max_seq_len: Some(16 * 8),
            max_batch_size: Some(1),
        }
    }

    fn nonzero(pool: &LayerKVPool, blocks: &[u32]) -> usize {
        (0..pool.num_layers() as u32)
            .map(|layer| {
                let (keys, values) = pool.read_blocks_to_host(layer, blocks).unwrap();
                keys.iter().chain(&values).filter(|&&b| b != 0).count()
            })
            .sum()
    }

    /// The fill a new pool and a grow run (Splash's KV extents are
    /// zero-filled): planes of 0xFF in every byte read back zero after it,
    /// and a new pool and the blocks a grow adds read back zero.
    ///
    /// Mutation Z1 (the fill skipped) goes red.
    #[test]
    fn pool_planes_are_zero_filled() {
        let Ok(state) = MetalState::get() else {
            return;
        };
        for dtype in [MetalDtype::BFloat16, MetalDtype::Int8] {
            let pool = LayerKVPool::new(config(), 4, 8, dtype).unwrap();
            assert_eq!(nonzero(&pool, &[0, 1, 2, 3]), 0, "{dtype:?}: new pool");
            assert!(pool.grow_to(8).unwrap());
            assert_eq!(nonzero(&pool, &[4, 5, 6, 7]), 0, "{dtype:?}: grown blocks");

            let (key_blob, value_blob) = pool.block_blob_bytes().unwrap();
            let ids: Vec<u32> = (0..8).collect();
            for layer in 0..2 {
                pool.write_blocks_from_host(
                    layer,
                    &ids,
                    &vec![0xff; 8 * key_blob as usize],
                    &vec![0xff; 8 * value_blob as usize],
                )
                .unwrap();
            }
            assert!(nonzero(&pool, &ids) > 0);
            let bytes = pool.plane_bytes().unwrap();
            LayerPlanes::zero_all(state, &pool.inner_read().layers, &bytes, "zero_fill_tests")
                .unwrap();
            assert_eq!(nonzero(&pool, &ids), 0, "{dtype:?}: filled planes");
        }
    }

    #[test]
    fn prefault_metal_planes_zeroes_dirty_planes() {
        if MetalState::get().is_err() {
            return;
        }
        for dtype in [MetalDtype::BFloat16, MetalDtype::Int8] {
            let pool = LayerKVPool::new(config(), 4, 4, dtype).unwrap();
            let (key_blob, value_blob) = pool.block_blob_bytes().unwrap();
            let ids: Vec<u32> = (0..4).collect();
            for layer in 0..2 {
                pool.write_blocks_from_host(
                    layer,
                    &ids,
                    &vec![0xab; 4 * key_blob as usize],
                    &vec![0xcd; 4 * value_blob as usize],
                )
                .unwrap();
            }
            assert!(nonzero(&pool, &ids) > 0, "{dtype:?}: dirty planes");
            pool.prefault_metal_planes().unwrap();
            assert_eq!(
                nonzero(&pool, &ids),
                0,
                "{dtype:?}: prefault_metal_planes must zero all planes"
            );
        }
    }
}
#[cfg(all(test, target_os = "macos"))]
mod split_latent_tests {
    use super::*;

    const LAYERS: u32 = 12;
    const BS: usize = 32;
    const HALF: usize = 288;
    const INDEX_ROWS: usize = 8;
    const INDEX_DIM: usize = 128;
    const PLANE: usize = BS * HALF * 2;
    const INDEX: usize = INDEX_ROWS * INDEX_DIM * 2;

    /// The Hy4 pool: the 576-wide latent row of 12 indexed layers split over
    /// the K and V planes, one KV head of 288 (`pool-layout.json`).
    fn hy4_config(num_layers: u32) -> PagedAttentionConfig {
        PagedAttentionConfig {
            block_size: BS as u32,
            gpu_memory_mb: 256,
            head_size: HALF as u32,
            num_kv_heads: 1,
            num_layers,
            max_seq_len: Some(1024),
            max_batch_size: Some(4),
        }
    }

    fn hy4_layout() -> PageLayout {
        PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: INDEX_ROWS as u32,
            index_dimension: INDEX_DIM as u32,
        }
    }

    fn hy4_pool(num_layers: u32, blocks: u32, max_blocks: u32) -> Option<LayerKVPool> {
        crate::metal::MetalState::get().ok()?;
        Some(
            LayerKVPool::new_with_index_dtype(
                hy4_config(num_layers),
                blocks,
                max_blocks,
                MetalDtype::Float16,
                hy4_layout(),
                MetalDtype::Float16,
            )
            .unwrap(),
        )
    }

    /// Shape and dtype code of an MLX view; the view is deleted.
    fn shape_and_code(raw: *mut mlx_sys::mlx_array) -> (Vec<i64>, i32) {
        assert!(!raw.is_null());
        unsafe {
            let ndim = mlx_sys::mlx_array_ndim(raw);
            let mut dims = vec![0i64; ndim];
            mlx_sys::mlx_array_shape(raw, dims.as_mut_ptr());
            let code = mlx_sys::mlx_array_dtype(raw);
            mlx_sys::mlx_array_delete(raw);
            (dims, code)
        }
    }

    fn upload(block: u32, payload: &[BlockLayerBytes]) -> BlockUpload<'_> {
        (
            block,
            payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect(),
        )
    }

    /// Every pool built without an index dtype keeps the bf16 index plane and
    /// the byte counts it had: the vLLM page, and the Flash Next page in bf16
    /// and int8 (H 4, D 256, block 16, index 4 x 128, 2 layers).
    /// Mutation: `new_with_layout` passes f16 → red.
    #[test]
    fn existing_layouts_keep_a_bf16_index_plane() {
        if crate::metal::MetalState::get().is_err() {
            return;
        }
        let config = PagedAttentionConfig {
            block_size: 16,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads: 4,
            num_layers: 2,
            max_seq_len: Some(256),
            max_batch_size: Some(1),
        };
        let plain = LayerKVPool::new(config.clone(), 2, 2, MetalDtype::BFloat16).unwrap();
        assert_eq!(plain.index_dtype(), MetalDtype::BFloat16);
        assert_eq!(plain.bytes_per_block(), Ok(2 * 2 * 32_768));
        let flash_next = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 4,
            index_dimension: 128,
        };
        for (dtype, per_layer) in [
            (MetalDtype::BFloat16, 2 * 32_768 + 1_024),
            (MetalDtype::Int8, 2 * (16_384 + 256) + 1_024),
        ] {
            let pool =
                LayerKVPool::new_with_layout(config.clone(), 2, 2, dtype, flash_next).unwrap();
            assert_eq!(pool.index_dtype(), MetalDtype::BFloat16, "{dtype:?}");
            assert_eq!(pool.bytes_per_block(), Ok(2 * per_layer), "{dtype:?}");
            let (dims, code) = shape_and_code(pool.index_array_raw(0).unwrap());
            assert_eq!((dims, code), (vec![2, 4, 128], 3), "{dtype:?}");
        }
    }

    /// The Hy4 page is 466,944 B over 12 layers: K and V planes of 32 x 288
    /// f16 (18,432 B each) and an f16 index plane of 8 x 128 (2,048 B); its
    /// views are token-major f16 and the index view is f16.
    /// Mutation: `index_array_raw` keeps code 3 → red.
    #[test]
    fn split_latent_page_bytes_and_views() {
        let Some(pool) = hy4_pool(LAYERS, 3, 6) else {
            return;
        };
        assert_eq!(pool.index_dtype(), MetalDtype::Float16);
        assert_eq!(pool.bytes_per_block(), Ok(466_944));
        assert_eq!(
            pool.block_blob_bytes(),
            Ok((PLANE as u64, (PLANE + INDEX) as u64))
        );
        assert_eq!(hy4_layout().index_bytes(), INDEX as u64);
        assert!(pool.grow_to(6).unwrap());
        assert_eq!(pool.total_bytes(), 6 * 466_944);
        for layer in [0, LAYERS - 1] {
            for (raw, want) in [
                (
                    pool.key_cache_array_raw(layer).unwrap(),
                    vec![6, 1, 32, 288],
                ),
                (
                    pool.value_cache_array_raw(layer).unwrap(),
                    vec![6, 1, 32, 288],
                ),
                (pool.index_array_raw(layer).unwrap(), vec![6, 8, 128]),
            ] {
                assert_eq!(shape_and_code(raw), (want, 2), "layer {layer}");
            }
        }
    }

    /// An index plane is bf16 or f16; any other dtype is refused before a
    /// buffer is allocated.
    #[test]
    fn index_plane_dtype_is_two_bytes() {
        if crate::metal::MetalState::get().is_err() {
            return;
        }
        for dtype in [MetalDtype::Int8, MetalDtype::Float32] {
            assert!(
                LayerKVPool::new_with_index_dtype(
                    hy4_config(1),
                    1,
                    1,
                    MetalDtype::Float16,
                    hy4_layout(),
                    dtype,
                )
                .is_err(),
                "{dtype:?}"
            );
        }
    }

    /// A Hy4 page crosses the host whole (the cold blob): the key side is the
    /// K plane, the value side the V plane then the f16 index slot; a write
    /// then a read of every layer gives each plane's bytes back, the index
    /// view holds the index slot, and a grow keeps them.
    /// Mutation: the index slot sits at offset 0 of the value blob → red.
    #[test]
    fn split_latent_pages_cross_the_host() {
        let Some(pool) = hy4_pool(2, 3, 4) else {
            return;
        };
        let side = |layer: usize, which: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((i * 13 + layer * 37 + which * 101) % 251) as u8)
                .collect()
        };
        let payload: Vec<BlockLayerBytes> = (0..2)
            .map(|layer| (side(layer, 0, PLANE), side(layer, 1, PLANE + INDEX)))
            .collect();
        pool.write_blocks_all_layers(&[upload(1, &payload)])
            .unwrap();
        assert_eq!(pool.read_block_all_layers(1).unwrap(), payload);
        assert!(pool.grow_to(4).unwrap());
        assert_eq!(pool.read_block_all_layers(1).unwrap(), payload);
        for (layer, (_, values)) in payload.iter().enumerate() {
            let raw = pool.index_array_raw(layer as u32).unwrap();
            let plane = unsafe {
                let data = mlx_sys::mlx_array_data_ptr(raw) as *const u8;
                assert!(!data.is_null(), "a Shared pool view has host data");
                let plane = std::slice::from_raw_parts(data.add(INDEX), INDEX).to_vec();
                mlx_sys::mlx_array_delete(raw);
                plane
            };
            assert_eq!(plane, &values[PLANE..], "layer {layer} index plane");
        }
    }

    /// macOS Metal `Int8 + Fp8E4M3` pool lifecycle: `check_index_dtype`,
    /// `bytes_per_block` (`34,304 B/layer`), `block_blob_bytes` (`16,640`,
    /// `17,664`), `index_array_raw` (`UINT8` code 5), host blob round-trip,
    /// `read_page_layer_split_4tok_slice` / `read_pages_layer_split_4tok_batch`
    /// (`1,024 B` FP8 index page), `grow_to`, `move_blocks`, and `shrink_to`.
    #[test]
    fn metal_int8_fp8_index_pool_lifecycle_and_roundtrip() {
        assert!(LayerKVPool::check_index_dtype(MetalDtype::Fp8E4M3).is_ok());
        assert!(LayerKVPool::check_index_dtype(MetalDtype::Fp8E4M3Ue8m0).is_err());

        if crate::metal::MetalState::get().is_err() {
            return;
        }
        let num_layers = 4u32;
        let cfg = PagedAttentionConfig {
            block_size: 32,
            gpu_memory_mb: 256,
            head_size: 256,
            num_kv_heads: 2,
            num_layers,
            max_seq_len: Some(1024),
            max_batch_size: Some(4),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let pool = LayerKVPool::new_with_index_dtype(
            cfg,
            4,
            12,
            MetalDtype::Int8,
            layout,
            MetalDtype::Fp8E4M3,
        )
        .unwrap();

        // Per layer: K=16,384 + Ks=256 = 16,640; V=16,384 + Vs=256 + Idx(FP8)=1,024 = 17,664.
        // Total = 34,304 B/layer -> 4 * 34,304 = 137,216 B/block.
        assert_eq!(pool.cache_dtype(), MetalDtype::Int8);
        assert_eq!(pool.index_dtype(), MetalDtype::Fp8E4M3);
        assert_eq!(pool.bytes_per_block(), Ok(u64::from(num_layers) * 34_304));
        assert_eq!(pool.block_blob_bytes(), Ok((16_640, 17_664)));
        assert_eq!(pool.total_bytes(), 4 * u64::from(num_layers) * 34_304);

        for layer in [0, num_layers - 1] {
            assert_eq!(
                shape_and_code(pool.index_array_raw(layer).unwrap()),
                (vec![4, 8, 128], 5),
                "layer {layer} FP8 index view must be UINT8 [4, 8, 128]"
            );
        }

        // Write distinct bytes across all 5 planes for blocks 0..4 and verify round-trip.
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let seeds: Vec<Vec<BlockLayerBytes>> = (0..4usize)
            .map(|b| {
                (0..num_layers as usize)
                    .map(|layer| {
                        let k = (0..k_len as usize)
                            .map(|i| ((i * 7 + b * 131 + layer * 37 + 11) % 251) as u8)
                            .collect();
                        let v = (0..v_len as usize)
                            .map(|i| ((i * 13 + b * 97 + layer * 61 + 23) % 251) as u8)
                            .collect();
                        (k, v)
                    })
                    .collect()
            })
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        // Verify split-4tok extraction reads exact 1,024-byte FP8 index pages and
        // rejects BF16-sized output slices.
        use crate::ssd_kv_planes::{
            SSD_KV_INDEX_PAGE_BYTES_BF16, SSD_KV_INDEX_PAGE_BYTES_FP8, SSD_KV_RECORD_BYTES,
            SsdKvFormat,
        };
        let mut out_kv = vec![0u8; 8 * SSD_KV_RECORD_BYTES];
        let mut out_idx = vec![0u8; SSD_KV_INDEX_PAGE_BYTES_FP8];
        let mut wrong_idx = vec![0u8; SSD_KV_INDEX_PAGE_BYTES_BF16];
        for (b, block_seeds) in seeds.iter().enumerate() {
            for (layer, (_, v_blob)) in block_seeds.iter().enumerate() {
                // SAFETY: Single-threaded test with exclusive ownership of `pool`.
                unsafe {
                    pool.read_page_layer_split_4tok_slice(
                        layer,
                        b as u32,
                        SsdKvFormat::Int8,
                        &mut out_kv,
                        &mut out_idx,
                    )
                }
                .unwrap();
                assert_eq!(
                    out_idx.as_slice(),
                    &v_blob[16_640..16_640 + SSD_KV_INDEX_PAGE_BYTES_FP8],
                    "layer {layer} block {b} FP8 index page mismatch"
                );
            }
        }
        // SAFETY: Single-threaded test validating error rejection on wrong slice length.
        assert!(
            unsafe {
                pool.read_page_layer_split_4tok_slice(
                    0,
                    0,
                    SsdKvFormat::Int8,
                    &mut out_kv,
                    &mut wrong_idx,
                )
            }
            .is_err(),
            "BF16-sized index buffer must be rejected for Fp8E4M3 index pool"
        );

        // Grow to 10 blocks, verify seeded blocks survive and tail is zeroed.
        assert!(pool.grow_to(10).unwrap());
        assert_eq!(pool.num_blocks(), 10);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        for b in 4..10u32 {
            let layers = pool.read_block_all_layers(b).unwrap();
            assert!(
                layers
                    .iter()
                    .all(|(k, v)| k.iter().chain(v.iter()).all(|&byte| byte == 0)),
                "grown block {b} must be zero-initialized"
            );
        }

        // Move blocks into disjoint destination slots (as required by `move_blocks`),
        // then relocate high slot 7 down below the shrink cut before shrinking to 6.
        pool.move_blocks(&[(0, 4), (1, 5), (3, 7)]).unwrap();
        assert_eq!(&pool.read_block_all_layers(4).unwrap(), &seeds[0]);
        assert_eq!(&pool.read_block_all_layers(5).unwrap(), &seeds[1]);
        assert_eq!(&pool.read_block_all_layers(7).unwrap(), &seeds[3]);
        pool.move_blocks(&[(7, 3)]).unwrap();

        // Shrink back to 6 blocks and verify blocks 0..6 survive bit-exact.
        assert!(pool.shrink_to(6).unwrap());
        assert_eq!(pool.num_blocks(), 6);
        assert_eq!(&pool.read_block_all_layers(4).unwrap(), &seeds[0]);
        assert_eq!(&pool.read_block_all_layers(5).unwrap(), &seeds[1]);
        assert_eq!(&pool.read_block_all_layers(2).unwrap(), &seeds[2]);
        assert_eq!(&pool.read_block_all_layers(3).unwrap(), &seeds[3]);
    }
}

#[cfg(all(test, target_os = "macos"))]
mod ktm_tests;

#[cfg(all(test, not(target_os = "macos")))]
mod cuda_tests {
    use super::*;

    static CUDA_TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn cuda_test_guard() -> std::sync::MutexGuard<'static, ()> {
        CUDA_TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn cuda() -> bool {
        unsafe { mlx_sys::mlx_cuda_is_available() }
    }

    fn vllm_config(
        num_layers: u32,
        block_size: u32,
        num_kv_heads: u32,
        head_size: u32,
    ) -> PagedAttentionConfig {
        PagedAttentionConfig {
            block_size,
            gpu_memory_mb: 256,
            head_size,
            num_kv_heads,
            num_layers,
            max_seq_len: Some(block_size * 32),
            max_batch_size: Some(2),
        }
    }

    fn shape_and_code(raw: *mut mlx_sys::mlx_array) -> (Vec<i64>, i32) {
        assert!(!raw.is_null());
        unsafe {
            let ndim = mlx_sys::mlx_array_ndim(raw);
            let mut dims = vec![0i64; ndim];
            mlx_sys::mlx_array_shape(raw, dims.as_mut_ptr());
            let code = mlx_sys::mlx_array_dtype(raw);
            mlx_sys::mlx_array_delete(raw);
            (dims, code)
        }
    }

    fn distinct_block(
        block: usize,
        layers: usize,
        key_len: usize,
        value_len: usize,
    ) -> Vec<BlockLayerBytes> {
        (0..layers)
            .map(|layer| {
                let k = (0..key_len)
                    .map(|i| ((i * 7 + block * 131 + layer * 37 + 11) % 251) as u8)
                    .collect();
                let v = (0..value_len)
                    .map(|i| ((i * 13 + block * 97 + layer * 61 + 23) % 251) as u8)
                    .collect();
                (k, v)
            })
            .collect()
    }

    fn upload(block: u32, payload: &[BlockLayerBytes]) -> BlockUpload<'_> {
        (
            block,
            payload
                .iter()
                .map(|(k, v)| (k.as_slice(), v.as_slice()))
                .collect(),
        )
    }

    fn d2h_plane_bytes(raw: *const mlx_sys::mlx_array, offset: usize, len: usize) -> Vec<u8> {
        let mut out = vec![0x5Au8; len];
        let srcs = [raw];
        let src_offsets = [offset];
        let host_dsts = [out.as_mut_ptr() as *mut std::ffi::c_void];
        let nbytes = [len];
        let ok = unsafe {
            mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                srcs.as_ptr(),
                src_offsets.as_ptr(),
                host_dsts.as_ptr(),
                nbytes.as_ptr(),
                1,
            )
        };
        assert!(ok, "mlx_cuda_kv_copy_d2h_batch failed");
        out
    }

    fn all_zero_pool(pool: &LayerKVPool, blocks: std::ops::Range<u32>) -> bool {
        for block in blocks {
            let layers = pool.read_block_all_layers(block).expect("read block");
            if layers
                .iter()
                .any(|(k, v)| k.iter().chain(v.iter()).any(|&b| b != 0))
            {
                return false;
            }
        }
        true
    }

    #[test]
    fn layer_kv_pool_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LayerKVPool>();
        assert_eq!(RESTORE_STAGING_BYTES, 0);
    }

    #[test]
    fn validation_only_pool_works_without_gpu_allocs_and_rejects_io() {
        let cfg = vllm_config(2, 16, 2, 64);
        let pool = LayerKVPool::new_for_validation_only(cfg, 4, 2, MetalDtype::BFloat16)
            .expect("new_for_validation_only must succeed without GPU allocs");
        assert_eq!(pool.num_layers(), 0);
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.max_num_blocks(), 4);
        assert_eq!(pool.total_bytes(), 0);
        assert!(pool.layer_bytes().is_empty());
        assert!(!pool.shrink_pending());
        assert!(pool.hold_resident().is_ok());

        assert!(pool.key_cache_array_raw(0).is_err());
        assert!(pool.value_cache_array_raw(0).is_err());
        assert!(pool.key_scale_array_raw(0).is_err());
        assert!(pool.value_scale_array_raw(0).is_err());
        assert!(pool.index_array_raw(0).is_err());
        assert!(pool.read_blocks_to_host(0, &[0]).is_err());
        assert!(pool.write_blocks_from_host(0, &[0], &[], &[]).is_err());
        assert!(pool.read_block_all_layers(0).is_err());
        assert!(pool.read_block_all_layers_into(0, &mut []).is_err());
        assert!(pool.write_block_all_layers(0, &[]).is_err());
        assert!(pool.move_blocks(&[(0, 1)]).is_err());
        assert!(pool.shrink_to(2).is_err());
    }

    #[test]
    fn new_for_test_cap_and_int8_head_size_divisibility() {
        // 1. Overflow rejected before GPU allocation.
        let overflowing = PagedAttentionConfig {
            block_size: u32::MAX,
            num_kv_heads: u32::MAX,
            head_size: u32::MAX,
            num_layers: 1,
            ..PagedAttentionConfig::default()
        };
        let err = LayerKVPool::new_for_test(overflowing, u32::MAX, 1, MetalDtype::Float16)
            .map(|_| ())
            .expect_err("overflow must be rejected");
        assert!(err.contains("overflow"), "unexpected error: {err}");

        // 2. Cap rejected before GPU allocation.
        let huge =
            LayerKVPool::new_for_test(vllm_config(2, 8, 2, 64), 100_000, 2, MetalDtype::Float16)
                .map(|_| ())
                .expect_err("over-cap test pool must be rejected");
        assert!(huge.contains("test-pool cap"), "unexpected error: {huge}");

        // 3. Int8 head_size=120 is not divisible by pack factor x=16.
        let bad_int8 = vllm_config(2, 16, 2, 120);
        let msg = LayerKVPool::new(bad_int8, 4, 4, MetalDtype::Int8)
            .map(|_| ())
            .expect_err("head_size=120 must be rejected for Int8");
        assert_eq!(
            msg,
            "head_size (120) must be divisible by x (16). Cache layout would be broken."
        );
    }

    #[test]
    fn alloc_cuda_kv_plane_rejects_invalid_args() {
        unsafe {
            assert!(mlx_sys::mlx_array_alloc_cuda_kv_plane(std::ptr::null(), 0, 2).is_null());
            assert!(mlx_sys::mlx_array_alloc_cuda_kv_plane(std::ptr::null(), 2, 2).is_null());
            let zero_dim = [4i64, 0, 16];
            assert!(mlx_sys::mlx_array_alloc_cuda_kv_plane(zero_dim.as_ptr(), 3, 2).is_null());
            let neg_dim = [4i64, -1, 16];
            assert!(mlx_sys::mlx_array_alloc_cuda_kv_plane(neg_dim.as_ptr(), 3, 2).is_null());
            let huge_dim = [i64::from(i32::MAX) + 1, 2];
            assert!(mlx_sys::mlx_array_alloc_cuda_kv_plane(huge_dim.as_ptr(), 2, 2).is_null());
            let overflow_dims = [
                i64::from(i32::MAX),
                i64::from(i32::MAX),
                i64::from(i32::MAX),
            ];
            assert!(mlx_sys::mlx_array_alloc_cuda_kv_plane(overflow_dims.as_ptr(), 3, 2).is_null());
            let ok_dims = [2i64, 4];
            assert!(mlx_sys::mlx_array_alloc_cuda_kv_plane(ok_dims.as_ptr(), 2, -1).is_null());
            assert!(mlx_sys::mlx_array_alloc_cuda_kv_plane(ok_dims.as_ptr(), 2, 7).is_null());
        }
    }

    #[test]
    fn cuda_alloc_shapes_dtypes_and_zero_init_all_layouts() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_alloc_shapes_dtypes_and_zero_init_all_layouts: CUDA unavailable"
            );
            return;
        }

        // 1. FP16 vLLM
        let fp16 = LayerKVPool::new(vllm_config(2, 8, 2, 64), 4, 4, MetalDtype::Float16).unwrap();
        assert_eq!(fp16.num_layers(), 2);
        assert_eq!(fp16.num_blocks(), 4);
        assert_eq!(
            shape_and_code(fp16.key_cache_array_raw(0).unwrap()),
            (vec![4, 2, 8, 8, 8], 2)
        );
        assert_eq!(
            shape_and_code(fp16.value_cache_array_raw(1).unwrap()),
            (vec![4, 2, 64, 8], 2)
        );
        assert!(fp16.key_scale_array_raw(0).is_err());
        assert!(fp16.index_array_raw(0).is_err());
        assert!(
            all_zero_pool(&fp16, 0..4),
            "FP16 pool must be zero-initialized"
        );

        // 2. BF16 vLLM
        let bf16 = LayerKVPool::new(vllm_config(2, 8, 2, 64), 4, 4, MetalDtype::BFloat16).unwrap();
        assert_eq!(
            shape_and_code(bf16.key_cache_array_raw(0).unwrap()),
            (vec![4, 2, 8, 8, 8], 3)
        );
        assert_eq!(
            shape_and_code(bf16.value_cache_array_raw(1).unwrap()),
            (vec![4, 2, 64, 8], 3)
        );
        assert!(
            all_zero_pool(&bf16, 0..4),
            "BF16 pool must be zero-initialized"
        );

        // 3. INT8 vLLM
        let int8 = LayerKVPool::new(vllm_config(2, 16, 4, 256), 3, 3, MetalDtype::Int8).unwrap();
        assert_eq!(
            shape_and_code(int8.key_cache_array_raw(0).unwrap()),
            (vec![3, 4, 16, 16, 16], 6)
        );
        assert_eq!(
            shape_and_code(int8.value_cache_array_raw(0).unwrap()),
            (vec![3, 4, 256, 16], 6)
        );
        assert_eq!(
            shape_and_code(int8.key_scale_array_raw(0).unwrap()),
            (vec![3, 4, 16], 0)
        );
        assert_eq!(
            shape_and_code(int8.value_scale_array_raw(1).unwrap()),
            (vec![3, 4, 16], 0)
        );
        assert!(int8.index_array_raw(0).is_err());
        assert!(
            all_zero_pool(&int8, 0..3),
            "INT8 vLLM pool must be zero-initialized"
        );

        // 4. INT8 KTM (keys_token_major, block_size = 32)
        let ktm_layout = PageLayout {
            keys_token_major: true,
            ..PageLayout::default()
        };
        let ktm = LayerKVPool::new_with_layout(
            vllm_config(2, 32, 4, 256),
            3,
            3,
            MetalDtype::Int8,
            ktm_layout,
        )
        .unwrap();
        assert_eq!(
            shape_and_code(ktm.key_cache_array_raw(0).unwrap()),
            (vec![3, 4, 32, 256], 6)
        );
        assert_eq!(
            shape_and_code(ktm.value_cache_array_raw(0).unwrap()),
            (vec![3, 4, 256, 32], 6)
        );
        assert_eq!(
            shape_and_code(ktm.key_scale_array_raw(0).unwrap()),
            (vec![3, 4, 32], 0)
        );
        assert_eq!(
            shape_and_code(ktm.value_scale_array_raw(0).unwrap()),
            (vec![3, 4, 32], 0)
        );
        assert!(ktm.read_blocks_to_host(0, &[0]).is_err());
        assert!(ktm.write_blocks_from_host(0, &[0], &[], &[]).is_err());
        assert!(
            all_zero_pool(&ktm, 0..3),
            "INT8 KTM pool must be zero-initialized"
        );

        // 5. VT (values_token_major, BF16)
        let vt_layout = PageLayout {
            values_token_major: true,
            ..PageLayout::default()
        };
        let vt = LayerKVPool::new_with_layout(
            vllm_config(2, 16, 2, 64),
            3,
            3,
            MetalDtype::BFloat16,
            vt_layout,
        )
        .unwrap();
        assert_eq!(
            shape_and_code(vt.key_cache_array_raw(0).unwrap()),
            (vec![3, 2, 16, 64], 3)
        );
        assert_eq!(
            shape_and_code(vt.value_cache_array_raw(1).unwrap()),
            (vec![3, 2, 16, 64], 3)
        );
        assert!(vt.read_blocks_to_host(0, &[0]).is_err());
        assert!(all_zero_pool(&vt, 0..3), "VT pool must be zero-initialized");

        // 6a. INT8 VT + BF16 index plane
        let fn_layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 4,
            index_dimension: 128,
        };
        let fn_pool = LayerKVPool::new_with_layout(
            vllm_config(2, 16, 4, 256),
            3,
            3,
            MetalDtype::Int8,
            fn_layout,
        )
        .unwrap();
        assert_eq!(
            shape_and_code(fn_pool.key_cache_array_raw(0).unwrap()),
            (vec![3, 4, 16, 256], 6)
        );
        assert_eq!(
            shape_and_code(fn_pool.value_cache_array_raw(0).unwrap()),
            (vec![3, 4, 16, 256], 6)
        );
        assert_eq!(
            shape_and_code(fn_pool.key_scale_array_raw(0).unwrap()),
            (vec![3, 4, 16], 0)
        );
        assert_eq!(
            shape_and_code(fn_pool.value_scale_array_raw(0).unwrap()),
            (vec![3, 4, 16], 0)
        );
        assert_eq!(
            shape_and_code(fn_pool.index_array_raw(1).unwrap()),
            (vec![3, 4, 128], 3)
        );
        assert!(
            all_zero_pool(&fn_pool, 0..3),
            "INT8+BF16-index pool must be zero-initialized"
        );

        // 6b. FP16 VT + FP16 index plane (split-latent)
        let hy4_layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let hy4 = LayerKVPool::new_with_index_dtype(
            vllm_config(2, 32, 1, 288),
            2,
            2,
            MetalDtype::Float16,
            hy4_layout,
            MetalDtype::Float16,
        )
        .unwrap();
        assert_eq!(
            shape_and_code(hy4.key_cache_array_raw(0).unwrap()),
            (vec![2, 1, 32, 288], 2)
        );
        assert_eq!(
            shape_and_code(hy4.value_cache_array_raw(0).unwrap()),
            (vec![2, 1, 32, 288], 2)
        );
        assert_eq!(
            shape_and_code(hy4.index_array_raw(1).unwrap()),
            (vec![2, 8, 128], 2)
        );
        assert_eq!(hy4.total_bytes(), 2 * hy4.bytes_per_block().unwrap());
        assert!(
            all_zero_pool(&hy4, 0..2),
            "FP16+FP16-index pool must be zero-initialized"
        );
    }

    #[test]
    fn cuda_host_io_roundtrip_and_validation() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!("skipping cuda_host_io_roundtrip_and_validation: CUDA unavailable");
            return;
        }

        // Per-layer host IO (vLLM BF16 & INT8).
        for dtype in [MetalDtype::Float16, MetalDtype::BFloat16, MetalDtype::Int8] {
            let pool = LayerKVPool::new(vllm_config(3, 16, 2, 64), 4, 4, dtype).unwrap();
            let (k_len, v_len) = pool.block_blob_bytes().unwrap();
            let (k_len, v_len) = (k_len as usize, v_len as usize);

            let b0 = distinct_block(0, 3, k_len, v_len);
            let b2 = distinct_block(2, 3, k_len, v_len);
            let b3 = distinct_block(3, 3, k_len, v_len);

            // Multi-block non-contiguous per-layer write & read on layer 1.
            let keys_cat = [b3[1].0.as_slice(), b0[1].0.as_slice()].concat();
            let vals_cat = [b3[1].1.as_slice(), b0[1].1.as_slice()].concat();
            pool.write_blocks_from_host(1, &[3, 0], &keys_cat, &vals_cat)
                .unwrap();
            let (rk, rv) = pool.read_blocks_to_host(1, &[3, 0]).unwrap();
            assert_eq!(rk, keys_cat, "{dtype:?}: per-layer keys mismatch");
            assert_eq!(rv, vals_cat, "{dtype:?}: per-layer values mismatch");

            // Bad lengths & OOB block_id must be rejected without modifying layer 1.
            assert!(
                pool.write_blocks_from_host(1, &[3, 0], &keys_cat[..keys_cat.len() - 1], &vals_cat)
                    .is_err()
            );
            assert!(
                pool.write_blocks_from_host(1, &[4], &b2[1].0, &b2[1].1)
                    .is_err()
            );
            let (rk2, rv2) = pool.read_blocks_to_host(1, &[3, 0]).unwrap();
            assert_eq!((rk2, rv2), (keys_cat, vals_cat));

            // Multi-block all-layer upload + flat read_block_all_layers_into.
            pool.write_blocks_all_layers(&[upload(0, &b0), upload(2, &b2)])
                .unwrap();
            assert_eq!(pool.read_block_all_layers(0).unwrap(), b0);
            assert_eq!(pool.read_block_all_layers(2).unwrap(), b2);

            let mut expected_flat = Vec::with_capacity(3 * (k_len + v_len));
            for (k, v) in &b2 {
                expected_flat.extend_from_slice(k);
                expected_flat.extend_from_slice(v);
            }
            let mut actual_flat = vec![0xAAu8; expected_flat.len()];
            pool.read_block_all_layers_into(2, &mut actual_flat)
                .unwrap();
            assert_eq!(actual_flat, expected_flat, "{dtype:?}: flat read mismatch");

            // Validation failures leave pool and `dst` untouched.
            let mut bad_dst = vec![0xCCu8; expected_flat.len() - 1];
            assert!(pool.read_block_all_layers_into(2, &mut bad_dst).is_err());
            assert!(bad_dst.iter().all(|&b| b == 0xCC));

            assert!(
                pool.write_blocks_all_layers(&[upload(0, &b3), upload(0, &b2)])
                    .is_err(),
                "duplicate destination block must be rejected"
            );
            let mut truncated = upload(0, &b3);
            truncated.1[2].1 = &b3[2].1[..v_len - 1];
            assert!(pool.write_blocks_all_layers(&[truncated]).is_err());
            assert_eq!(
                pool.read_block_all_layers(0).unwrap(),
                b0,
                "rejected batch write must leave block 0 untouched"
            );
        }

        // All-layer host IO on INT8 VT + Index plane, verifying every plane's
        // exact offset via direct D2H readback of the raw plane handles.
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 4,
            index_dimension: 128,
        };
        let pool =
            LayerKVPool::new_with_layout(vllm_config(2, 16, 2, 64), 3, 3, MetalDtype::Int8, layout)
                .unwrap();
        let pb = pool.plane_bytes().unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let payload = distinct_block(5, 2, k_len as usize, v_len as usize);
        let borrowed: Vec<(&[u8], &[u8])> = payload
            .iter()
            .map(|(k, v)| (k.as_slice(), v.as_slice()))
            .collect();
        pool.write_block_all_layers(2, &borrowed).unwrap();
        assert_eq!(pool.read_block_all_layers(2).unwrap(), payload);

        let mut flat = vec![0u8; 2 * (k_len + v_len) as usize];
        pool.read_block_all_layers_into(2, &mut flat).unwrap();
        let mut expected_flat = Vec::new();
        for (k, v) in &payload {
            expected_flat.extend_from_slice(k);
            expected_flat.extend_from_slice(v);
        }
        assert_eq!(flat, expected_flat);

        // Verify each individual CUDA plane holds the exact slice for block 2.
        for (layer_idx, (k_blob, v_blob)) in payload.iter().enumerate() {
            let l = layer_idx as u32;
            let k_raw = pool.key_cache_array_raw(l).unwrap();
            let ks_raw = pool.key_scale_array_raw(l).unwrap();
            let v_raw = pool.value_cache_array_raw(l).unwrap();
            let vs_raw = pool.value_scale_array_raw(l).unwrap();
            let idx_raw = pool.index_array_raw(l).unwrap();

            assert_eq!(
                d2h_plane_bytes(k_raw, 2 * pb.key as usize, pb.key as usize),
                &k_blob[..pb.key as usize]
            );
            assert_eq!(
                d2h_plane_bytes(ks_raw, 2 * pb.scale as usize, pb.scale as usize),
                &k_blob[pb.key as usize..]
            );
            assert_eq!(
                d2h_plane_bytes(v_raw, 2 * pb.value as usize, pb.value as usize),
                &v_blob[..pb.value as usize]
            );
            assert_eq!(
                d2h_plane_bytes(vs_raw, 2 * pb.scale as usize, pb.scale as usize),
                &v_blob[pb.value as usize..(pb.value + pb.scale) as usize]
            );
            assert_eq!(
                d2h_plane_bytes(idx_raw, 2 * pb.index as usize, pb.index as usize),
                &v_blob[(pb.value + pb.scale) as usize..]
            );
            unsafe {
                for raw in [k_raw, ks_raw, v_raw, vs_raw, idx_raw] {
                    mlx_sys::mlx_array_delete(raw);
                }
            }
        }
    }

    #[test]
    fn cuda_grow_to_preserves_old_zeroes_new_and_recovers_partial_failure() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_grow_to_preserves_old_zeroes_new_and_recovers_partial_failure: CUDA unavailable"
            );
            return;
        }

        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 4,
            index_dimension: 64,
        };
        let pool =
            LayerKVPool::new_with_layout(vllm_config(4, 16, 2, 64), 4, 8, MetalDtype::Int8, layout)
                .unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let seeds: Vec<_> = (0..4)
            .map(|b| distinct_block(b, 4, k_len as usize, v_len as usize))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();

        // No-op grows decline without bumping generation.
        for target in [3, 4, 9] {
            assert!(!pool.grow_to(target).unwrap());
        }
        assert_eq!(pool.generation(), 0);
        assert_eq!(pool.num_blocks(), 4);

        // Partial grow failure at layer 2 of 4.
        GROW_FAIL_AT_LAYER.with(|c| c.set(Some(2)));
        let failed = pool.grow_to(6);
        GROW_FAIL_AT_LAYER.with(|c| c.set(None));
        assert!(failed.is_err());
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.generation(), 1);
        assert!(
            pool.shrink_pending(),
            "layers 0..2 hold 6 blocks while num_blocks is 4"
        );
        let per_layer_4 = pool.layer_bytes_for(4).unwrap();
        let per_layer_6 = pool.layer_bytes_for(6).unwrap();
        assert_eq!(
            pool.layer_bytes(),
            vec![per_layer_6, per_layer_6, per_layer_4, per_layer_4]
        );
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        // Retry completes 4 -> 6, preserving old blocks and zeroing 4..6.
        assert!(pool.grow_to(6).unwrap());
        assert_eq!(pool.num_blocks(), 6);
        assert_eq!(pool.generation(), 2);
        assert!(!pool.shrink_pending());
        assert_eq!(pool.total_bytes(), 6 * pool.bytes_per_block().unwrap());
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(
            all_zero_pool(&pool, 4..6),
            "newly grown blocks must be zeroed"
        );

        // Second grow 6 -> 8 + writing into new slots.
        assert!(pool.grow_to(8).unwrap());
        assert_eq!(pool.num_blocks(), 8);
        assert_eq!(pool.generation(), 3);
        assert!(all_zero_pool(&pool, 4..8));
        let b7 = distinct_block(7, 4, k_len as usize, v_len as usize);
        pool.write_blocks_all_layers(&[upload(7, &b7)]).unwrap();
        assert_eq!(pool.read_block_all_layers(7).unwrap(), b7);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
    }

    #[test]
    fn cuda_move_blocks_handles_chains_cycles_and_shrink_to() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_move_blocks_handles_chains_cycles_and_shrink_to: CUDA unavailable"
            );
            return;
        }

        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 4,
            index_dimension: 64,
        };
        let pool =
            LayerKVPool::new_with_layout(vllm_config(4, 16, 2, 64), 8, 8, MetalDtype::Int8, layout)
                .unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let seeds: Vec<_> = (0..8)
            .map(|b| distinct_block(b, 4, k_len as usize, v_len as usize))
            .collect();
        let reset_seeds = |pool: &LayerKVPool| {
            let uploads: Vec<BlockUpload<'_>> = seeds
                .iter()
                .enumerate()
                .map(|(b, p)| upload(b as u32, p))
                .collect();
            pool.write_blocks_all_layers(&uploads).unwrap();
        };

        // 1. Overlapping acyclic chain: 0 -> 1, 1 -> 2, 2 -> 3.
        reset_seeds(&pool);
        pool.move_blocks(&[(0, 1), (1, 2), (2, 3)]).unwrap();
        assert_eq!(pool.read_block_all_layers(0).unwrap(), seeds[0]);
        assert_eq!(pool.read_block_all_layers(1).unwrap(), seeds[0]);
        assert_eq!(pool.read_block_all_layers(2).unwrap(), seeds[1]);
        assert_eq!(pool.read_block_all_layers(3).unwrap(), seeds[2]);
        assert_eq!(pool.read_block_all_layers(4).unwrap(), seeds[4]);

        // 2. 2-cycle swap + self-move: 0 <-> 1, 2 -> 2.
        reset_seeds(&pool);
        pool.move_blocks(&[(0, 1), (1, 0), (2, 2)]).unwrap();
        assert_eq!(pool.read_block_all_layers(0).unwrap(), seeds[1]);
        assert_eq!(pool.read_block_all_layers(1).unwrap(), seeds[0]);
        assert_eq!(pool.read_block_all_layers(2).unwrap(), seeds[2]);

        // 3. 3-cycle rotation: 0 -> 1 -> 2 -> 0.
        reset_seeds(&pool);
        pool.move_blocks(&[(0, 1), (1, 2), (2, 0)]).unwrap();
        assert_eq!(pool.read_block_all_layers(0).unwrap(), seeds[2]);
        assert_eq!(pool.read_block_all_layers(1).unwrap(), seeds[0]);
        assert_eq!(pool.read_block_all_layers(2).unwrap(), seeds[1]);

        // 4. Combined cycle + fan-out chain: 0 <-> 1, 0 -> 2 -> 3.
        reset_seeds(&pool);
        pool.move_blocks(&[(0, 1), (1, 0), (0, 2), (2, 3)]).unwrap();
        assert_eq!(pool.read_block_all_layers(0).unwrap(), seeds[1]);
        assert_eq!(pool.read_block_all_layers(1).unwrap(), seeds[0]);
        assert_eq!(pool.read_block_all_layers(2).unwrap(), seeds[0]);
        assert_eq!(pool.read_block_all_layers(3).unwrap(), seeds[2]);

        // 5. Rejections leave pool untouched.
        reset_seeds(&pool);
        assert!(pool.move_blocks(&[(0, 2), (1, 2)]).is_err());
        assert!(pool.move_blocks(&[(0, 8)]).is_err());
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        // 6. Disjoint compaction followed by partial-failure + retry shrink_to.
        pool.move_blocks(&[(6, 1), (7, 2)]).unwrap();
        assert!(pool.shrink_to(0).is_err());
        assert!(!pool.shrink_to(9).unwrap());

        let gen0 = pool.generation();
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(Some(2)));
        let failed = pool.shrink_to(4);
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(None));
        assert!(failed.is_err());
        assert_eq!(pool.num_blocks(), 4);
        assert!(pool.shrink_pending());
        assert_eq!(pool.generation(), gen0 + 1);
        for (block, seed_idx) in [(0u32, 0usize), (1, 6), (2, 7), (3, 3)] {
            assert_eq!(pool.read_block_all_layers(block).unwrap(), seeds[seed_idx]);
        }

        // Retry completes shrink and clears shrink_pending.
        assert!(pool.shrink_to(4).unwrap());
        assert!(!pool.shrink_pending());
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.generation(), gen0 + 2);
        assert_eq!(pool.total_bytes(), 4 * pool.bytes_per_block().unwrap());
        assert!(
            !pool.shrink_to(4).unwrap(),
            "already shrunk must be a no-op"
        );
        assert_eq!(pool.generation(), gen0 + 2);
        assert!(pool.read_block_all_layers(4).is_err());
        for (block, seed_idx) in [(0u32, 0usize), (1, 6), (2, 7), (3, 3)] {
            assert_eq!(pool.read_block_all_layers(block).unwrap(), seeds[seed_idx]);
        }
    }

    #[test]
    fn cuda_raw_handles_survive_grow_shrink_and_pool_drop() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_raw_handles_survive_grow_shrink_and_pool_drop: CUDA unavailable"
            );
            return;
        }

        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 4,
            index_dimension: 64,
        };
        let pool =
            LayerKVPool::new_with_layout(vllm_config(2, 16, 2, 64), 2, 4, MetalDtype::Int8, layout)
                .unwrap();
        let pb = pool.plane_bytes().unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let original = distinct_block(0, 2, k_len as usize, v_len as usize);
        pool.write_blocks_all_layers(&[upload(0, &original)])
            .unwrap();

        // Clone raw handles BEFORE grow & drop.
        let k_raw = pool.key_cache_array_raw(0).unwrap();
        let v_raw = pool.value_cache_array_raw(0).unwrap();
        let ks_raw = pool.key_scale_array_raw(0).unwrap();
        let vs_raw = pool.value_scale_array_raw(0).unwrap();
        let idx_raw = pool.index_array_raw(0).unwrap();

        // Grow, overwrite block 0 in the new planes, shrink, and drop the pool.
        assert!(pool.grow_to(4).unwrap());
        let overwritten: Vec<BlockLayerBytes> = original
            .iter()
            .map(|(k, v)| {
                (
                    k.iter().map(|b| b ^ 0xff).collect(),
                    v.iter().map(|b| b ^ 0xff).collect(),
                )
            })
            .collect();
        pool.write_blocks_all_layers(&[upload(0, &overwritten)])
            .unwrap();
        assert!(pool.shrink_to(3).unwrap());
        drop(pool);

        // Surviving cloned handles must still read the original pre-grow bytes.
        assert_eq!(
            d2h_plane_bytes(k_raw, 0, pb.key as usize),
            &original[0].0[..pb.key as usize]
        );
        assert_eq!(
            d2h_plane_bytes(ks_raw, 0, pb.scale as usize),
            &original[0].0[pb.key as usize..]
        );
        assert_eq!(
            d2h_plane_bytes(v_raw, 0, pb.value as usize),
            &original[0].1[..pb.value as usize]
        );
        assert_eq!(
            d2h_plane_bytes(vs_raw, 0, pb.scale as usize),
            &original[0].1[pb.value as usize..(pb.value + pb.scale) as usize]
        );
        assert_eq!(
            d2h_plane_bytes(idx_raw, 0, pb.index as usize),
            &original[0].1[(pb.value + pb.scale) as usize..]
        );

        unsafe {
            for raw in [k_raw, v_raw, ks_raw, vs_raw, idx_raw] {
                mlx_sys::mlx_array_delete(raw);
            }
        }
    }

    #[test]
    fn cuda_external_pool_does_not_inflate_mlx_active_memory() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_external_pool_does_not_inflate_mlx_active_memory: CUDA unavailable"
            );
            return;
        }

        let active_memory = || -> u64 {
            let mut value = 0u64;
            let rc = unsafe { mlx_sys::mlx_get_active_memory(&mut value) };
            assert_eq!(rc, 0, "mlx_get_active_memory failed");
            value
        };

        let before = active_memory();
        // 4 layers x 8 blocks x 2 sides x 4 kv_heads x 256 head_size x 32 block_size x 2 B = 4 MiB.
        let pool =
            LayerKVPool::new(vllm_config(4, 32, 4, 256), 8, 16, MetalDtype::BFloat16).unwrap();
        assert_eq!(pool.total_bytes(), 4 << 20);
        let after_new = active_memory();
        assert_eq!(
            after_new, before,
            "external CUDA KV pool must not inflate mlx_get_active_memory() (before={before}, after_new={after_new})"
        );

        // Grow to 8 MiB and execute a cycle move (allocating 1-block scratch) + shrink.
        assert!(pool.grow_to(16).unwrap());
        assert_eq!(pool.total_bytes(), 8 << 20);
        let after_grow = active_memory();
        assert_eq!(
            after_grow, before,
            "growing external CUDA KV pool must not inflate mlx_get_active_memory()"
        );

        pool.move_blocks(&[(0, 1), (1, 0)]).unwrap();
        let after_move = active_memory();
        assert_eq!(
            after_move, before,
            "cycle scratch in move_blocks must not inflate mlx_get_active_memory()"
        );

        assert!(pool.shrink_to(4).unwrap());
        drop(pool);
        let after_drop = active_memory();
        assert_eq!(
            after_drop, before,
            "dropping external CUDA KV pool must leave mlx_get_active_memory() unchanged"
        );
    }

    #[test]
    fn cuda_grow_and_shrink_stay_within_governor_admitted_peak() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_grow_and_shrink_stay_within_governor_admitted_peak: CUDA unavailable"
            );
            return;
        }

        fn observe_resize<F: FnOnce() -> Result<bool, String>>(
            f: F,
        ) -> (Result<bool, String>, Vec<(u64, usize)>) {
            RESIZE_BATCH_OBSERVER.with(|obs| *obs.borrow_mut() = Some(Vec::new()));
            let res = f();
            let log = RESIZE_BATCH_OBSERVER
                .with(|obs| obs.borrow_mut().take())
                .unwrap_or_default();
            (res, log)
        }

        // 16-layer pool (4 -> 8 -> 9 -> 4) exercises geometric batching,
        // near-ceiling stepping, and shrink batching on real CUDA planes.
        let pool =
            LayerKVPool::new(vllm_config(16, 16, 2, 64), 4, 32, MetalDtype::BFloat16).unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let seeds: Vec<_> = (0..4)
            .map(|b| distinct_block(b, 16, k_len as usize, v_len as usize))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();
        let per_layer_block = pool.layer_bytes_for(1).unwrap();

        // 1. 2x grow (4 -> 8): admitted peak = 16*8 + 4 = 132 layer-blocks
        //    (naive full staging would hit 16*8 + 16*4 = 192).
        let (res, log) = observe_resize(|| pool.grow_to(8));
        assert!(res.unwrap());
        let batch_lens: Vec<usize> = log.iter().map(|&(_, n)| n).collect();
        assert_eq!(batch_lens, vec![8, 4, 2, 1, 1]);
        let max_live = log.iter().map(|&(bytes, _)| bytes).max().unwrap();
        assert!(
            max_live <= 132 * per_layer_block,
            "4->8 peak {max_live} exceeded governor admitted peak {}",
            132 * per_layer_block
        );
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(all_zero_pool(&pool, 4..8));

        // 2. Small near-ceiling grow (8 -> 9): admitted peak = 16*9 + 8 = 152
        //    layer-blocks (naive full staging would hit 272).
        let (res, log) = observe_resize(|| pool.grow_to(9));
        assert!(res.unwrap());
        let max_live = log.iter().map(|&(bytes, _)| bytes).max().unwrap();
        assert!(
            max_live <= 152 * per_layer_block,
            "8->9 peak {max_live} exceeded governor admitted peak {}",
            152 * per_layer_block
        );
        assert!(all_zero_pool(&pool, 4..9));
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        // 3. Shrink (9 -> 4): admitted peak = 16*9 + 4 = 148 layer-blocks
        //    (naive full staging would hit 16*9 + 16*4 = 208).
        let (res, log) = observe_resize(|| pool.shrink_to(4));
        assert!(res.unwrap());
        assert_eq!(log[0].1, 1, "first shrink batch must stage at most 1 layer");
        assert!(
            log.len() < 16,
            "shrink 9->4 must coalesce later batches as freed bytes accumulate (got {} batches)",
            log.len()
        );
        let max_live = log.iter().map(|&(bytes, _)| bytes).max().unwrap();
        assert!(
            max_live <= 148 * per_layer_block,
            "9->4 shrink peak {max_live} exceeded single-layer peak {}",
            148 * per_layer_block
        );
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        // 4. Tiny step where room < 2 * new_layer (8-layer pool 16 -> 17):
        //    admitted peak = 8*17 + 16 = 152; room = 24 < 34 -> strictly 1 layer/batch.
        let tight =
            LayerKVPool::new(vllm_config(8, 16, 2, 64), 16, 32, MetalDtype::BFloat16).unwrap();
        let tight_unit = tight.layer_bytes_for(1).unwrap();
        let (res, log) = observe_resize(|| tight.grow_to(17));
        assert!(res.unwrap());
        assert_eq!(log.len(), 8);
        assert!(log.iter().all(|&(_, n)| n == 1));
        assert!(log.iter().all(|&(bytes, _)| bytes <= 152 * tight_unit));

        // 5. Heterogeneous post-failed-shrink grow ([4, 4, 10, 10] -> 7):
        //    admitted peak = 41 layer-blocks (28 + 13), matching `pool_grow_reserved_bytes`.
        let het =
            LayerKVPool::new(vllm_config(4, 16, 2, 64), 10, 16, MetalDtype::BFloat16).unwrap();
        let het_unit = het.layer_bytes_for(1).unwrap();
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(Some(2)));
        let cut = het.shrink_to(4);
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(None));
        assert!(cut.is_err());
        assert_eq!(
            het.layer_bytes(),
            [4, 4, 10, 10].map(|b| b * het_unit).to_vec()
        );
        let (res, log) = observe_resize(|| het.grow_to(7));
        assert!(res.unwrap());
        let max_live = log.iter().map(|&(bytes, _)| bytes).max().unwrap();
        assert!(
            max_live <= 41 * het_unit,
            "heterogeneous [4,4,10,10]->7 peak {max_live} exceeded admitted peak {}",
            41 * het_unit
        );
        assert_eq!(het.num_blocks(), 7);
        assert!(!het.shrink_pending());
    }

    #[test]
    fn cuda_batched_resize_partial_failure_and_mid_batch_oom_recovery() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_batched_resize_partial_failure_and_mid_batch_oom_recovery: CUDA unavailable"
            );
            return;
        }

        let pool =
            LayerKVPool::new(vllm_config(16, 16, 2, 64), 4, 16, MetalDtype::BFloat16).unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let seeds: Vec<_> = (0..4)
            .map(|b| distinct_block(b, 16, k_len as usize, v_len as usize))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();
        let unit = pool.layer_bytes_for(1).unwrap();

        // A. Partial grow failure inside Batch 2 (layer 10 of batches [0..8], [8..12], ...):
        //    must commit Batch 1 (0..8) + layers 8..10, bump generation ONCE, and retry cleanly.
        GROW_FAIL_AT_LAYER.with(|c| c.set(Some(10)));
        let failed = pool.grow_to(8);
        GROW_FAIL_AT_LAYER.with(|c| c.set(None));
        assert!(failed.is_err());
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(
            pool.generation(),
            1,
            "generation must bump once across multiple committed batches"
        );
        assert!(pool.shrink_pending());
        let expected_partial: Vec<u64> = (0..16)
            .map(|l| if l < 10 { 8 * unit } else { 4 * unit })
            .collect();
        assert_eq!(pool.layer_bytes(), expected_partial);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        assert!(pool.grow_to(8).unwrap());
        assert_eq!(pool.num_blocks(), 8);
        assert_eq!(pool.generation(), 2);
        assert!(!pool.shrink_pending());
        assert!(all_zero_pool(&pool, 4..8));
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        // B. Transient mid-batch OOM at layer 3 of Batch 1 during 8 -> 16:
        //    must flush layers 0..3 (releasing their old buffers), retry layer 3
        //    alone, and finish remaining layers one at a time cleanly.
        RESIZE_BATCH_OBSERVER.with(|obs| *obs.borrow_mut() = Some(Vec::new()));
        RESIZE_TRANSIENT_OOM_ONCE_AT_LAYER.with(|c| c.set(Some(3)));
        let res = pool.grow_to(16);
        RESIZE_TRANSIENT_OOM_ONCE_AT_LAYER.with(|c| c.set(None));
        let log = RESIZE_BATCH_OBSERVER
            .with(|obs| obs.borrow_mut().take())
            .unwrap_or_default();
        assert!(res.unwrap(), "transient mid-batch OOM must recover");
        assert_eq!(pool.num_blocks(), 16);
        assert_eq!(pool.generation(), 3);
        let batch_lens: Vec<usize> = log.iter().map(|&(_, n)| n).collect();
        assert_eq!(
            batch_lens[0], 3,
            "layers 0..3 must commit before retrying layer 3"
        );
        assert!(
            batch_lens[1..].iter().all(|&n| n == 1),
            "remaining layers must proceed one at a time after mid-batch OOM: {batch_lens:?}"
        );
        let admitted_peak = (16 * 16 + 8) * unit;
        assert!(
            log.iter().all(|&(bytes, _)| bytes <= admitted_peak),
            "mid-batch OOM fallback exceeded admitted peak"
        );
        assert!(all_zero_pool(&pool, 4..16));
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        // C. Partial shrink failure inside Batch 2 (layer 2 of batches [0], [1..5], ...):
        //    must commit layers 0..2, bump generation ONCE, preserve 0..4, and retry cleanly.
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(Some(2)));
        let failed = pool.shrink_to(4);
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(None));
        assert!(failed.is_err());
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.generation(), 4);
        assert!(pool.shrink_pending());
        let expected_shrink_partial: Vec<u64> = (0..16)
            .map(|l| if l < 2 { 4 * unit } else { 16 * unit })
            .collect();
        assert_eq!(pool.layer_bytes(), expected_shrink_partial);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        assert!(pool.shrink_to(4).unwrap());
        assert_eq!(pool.num_blocks(), 4);
        assert_eq!(pool.generation(), 5);
        assert!(!pool.shrink_pending());
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
    }

    #[test]
    fn cuda_kv_staging_bounded_multi_chunk_and_released_on_clear_cache() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_kv_staging_bounded_multi_chunk_and_released_on_clear_cache: CUDA unavailable"
            );
            return;
        }

        // Start from a clean state.
        unsafe { mlx_sys::mlx_clear_cache() };
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_staging_bytes() },
            0,
            "staging bytes must be 0 after mlx_clear_cache()"
        );

        // 12 layers x 32 blocks x 2 sides x 2 kv_heads x 32 block_size x 256 head_size x 2 B
        // = 24 MiB total across 768 ops (> 16 MiB, forcing 3x 8 MiB chunks in both H2D & D2H).
        const LAYERS: usize = 12;
        const BLOCKS: usize = 32;
        const STAGING_LIMIT: usize = (16 << 20) + (1 << 20);

        let pool = LayerKVPool::new(
            vllm_config(LAYERS as u32, 32, 2, 256),
            BLOCKS as u32,
            BLOCKS as u32,
            MetalDtype::BFloat16,
        )
        .unwrap();
        assert_eq!(pool.total_bytes(), 24 << 20);
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let (k_len, v_len) = (k_len as usize, v_len as usize);
        let block_total = LAYERS * (k_len + v_len);
        assert_eq!(BLOCKS * block_total, 24 << 20);

        let seeds: Vec<Vec<BlockLayerBytes>> = (0..BLOCKS)
            .map(|b| distinct_block(b, LAYERS, k_len, v_len))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();

        // 1. Multi-chunk 24 MiB H2D upload.
        pool.write_blocks_all_layers(&uploads).unwrap();
        let staging_after_h2d = unsafe { mlx_sys::mlx_cuda_kv_staging_bytes() };
        assert!(
            staging_after_h2d > 0 && staging_after_h2d <= STAGING_LIMIT,
            "H2D staging bytes {staging_after_h2d} must be in (0, {STAGING_LIMIT}]"
        );

        // 2. Multi-chunk 24 MiB D2H readback and bit-exact verification.
        let all_ids: Vec<u32> = (0..BLOCKS as u32).collect();
        let mut expected_flat = Vec::with_capacity(24 << 20);
        for block in &seeds {
            for (k, v) in block {
                expected_flat.extend_from_slice(k);
                expected_flat.extend_from_slice(v);
            }
        }
        let mut actual_flat = vec![0x5Au8; expected_flat.len()];
        pool.read_blocks_all_layers_into(&all_ids, &mut actual_flat)
            .unwrap();
        assert_eq!(
            actual_flat, expected_flat,
            "24 MiB multi-chunk H2D -> D2H round-trip mismatch"
        );
        let staging_after_d2h = unsafe { mlx_sys::mlx_cuda_kv_staging_bytes() };
        assert!(
            staging_after_d2h > 0 && staging_after_d2h <= STAGING_LIMIT,
            "D2H staging bytes {staging_after_d2h} must be in (0, {STAGING_LIMIT}]"
        );

        // 3. Multi-chunk descriptor cap check (> kKvMaxDescsPerChunk = 8192 ops).
        //    Layer 0 K plane is 32 * 32 KiB = 1 MiB; copy 9000 distinct 64-byte slices (576 KiB).
        const DESC_OPS: usize = 9_000;
        const SLICE_LEN: usize = 64;
        let k0_raw = pool.key_cache_array_raw(0).unwrap();
        let src_buf: Vec<u8> = (0..DESC_OPS * SLICE_LEN)
            .map(|i| ((i * 29 + 17) % 251) as u8)
            .collect();
        let mut dst_buf = vec![0xA5u8; DESC_OPS * SLICE_LEN];
        let dsts = vec![k0_raw; DESC_OPS];
        let srcs_const = vec![k0_raw as *const mlx_sys::mlx_array; DESC_OPS];
        let offsets: Vec<usize> = (0..DESC_OPS).map(|i| i * SLICE_LEN).collect();
        let lens = vec![SLICE_LEN; DESC_OPS];
        let host_srcs: Vec<*const std::ffi::c_void> = (0..DESC_OPS)
            .map(|i| unsafe { src_buf.as_ptr().add(i * SLICE_LEN) as *const std::ffi::c_void })
            .collect();
        let host_dsts: Vec<*mut std::ffi::c_void> = (0..DESC_OPS)
            .map(|i| unsafe { dst_buf.as_mut_ptr().add(i * SLICE_LEN) as *mut std::ffi::c_void })
            .collect();
        let ok_h2d = unsafe {
            mlx_sys::mlx_cuda_kv_copy_h2d_batch(
                dsts.as_ptr(),
                offsets.as_ptr(),
                host_srcs.as_ptr(),
                lens.as_ptr(),
                DESC_OPS,
            )
        };
        assert!(ok_h2d, "9000-op H2D descriptor-chunked copy failed");
        let ok_d2h = unsafe {
            mlx_sys::mlx_cuda_kv_copy_d2h_batch(
                srcs_const.as_ptr(),
                offsets.as_ptr(),
                host_dsts.as_ptr(),
                lens.as_ptr(),
                DESC_OPS,
            )
        };
        assert!(ok_d2h, "9000-op D2H descriptor-chunked copy failed");
        unsafe { mlx_sys::mlx_array_delete(k0_raw) };
        assert_eq!(
            dst_buf, src_buf,
            "9000-op descriptor-chunked round-trip mismatch"
        );
        let staging_after_descs = unsafe { mlx_sys::mlx_cuda_kv_staging_bytes() };
        assert!(
            staging_after_descs <= STAGING_LIMIT,
            "staging bytes after 9000-op batch ({staging_after_descs}) exceeded {STAGING_LIMIT}"
        );

        // 4. mlx_clear_cache() must release all staging buffers back to 0.
        unsafe { mlx_sys::mlx_clear_cache() };
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_staging_bytes() },
            0,
            "mlx_clear_cache() must release CUDA KV staging buffers"
        );

        // 5. Re-allocation after release must still pass bit-exact round-trip.
        let check_ids = [31u32, 15, 7, 0];
        let fresh: Vec<Vec<BlockLayerBytes>> = check_ids
            .iter()
            .enumerate()
            .map(|(i, _)| distinct_block(100 + i, LAYERS, k_len, v_len))
            .collect();
        let fresh_uploads: Vec<BlockUpload<'_>> = check_ids
            .iter()
            .zip(fresh.iter())
            .map(|(&id, p)| upload(id, p))
            .collect();
        pool.write_blocks_all_layers(&fresh_uploads).unwrap();

        let mut expected_post = Vec::with_capacity(check_ids.len() * block_total);
        for block in &fresh {
            for (k, v) in block {
                expected_post.extend_from_slice(k);
                expected_post.extend_from_slice(v);
            }
        }
        let mut actual_post = vec![0x3Cu8; expected_post.len()];
        pool.read_blocks_all_layers_into(&check_ids, &mut actual_post)
            .unwrap();
        assert_eq!(
            actual_post, expected_post,
            "post-clear H2D -> D2H round-trip mismatch"
        );
        let staging_post = unsafe { mlx_sys::mlx_cuda_kv_staging_bytes() };
        assert!(
            staging_post > 0 && staging_post <= STAGING_LIMIT,
            "post-clear staging bytes {staging_post} must be in (0, {STAGING_LIMIT}]"
        );

        unsafe { mlx_sys::mlx_clear_cache() };
        assert_eq!(unsafe { mlx_sys::mlx_cuda_kv_staging_bytes() }, 0);
    }

    #[test]
    fn cuda_vmm_zero_copy_grow_shrink_slack_zeroing_and_partial_failure() {
        let _serial = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_vmm_zero_copy_grow_shrink_slack_zeroing_and_partial_failure: \
                 CUDA unavailable"
            );
            return;
        }
        if !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            eprintln!(
                "skipping cuda_vmm_zero_copy_grow_shrink_slack_zeroing_and_partial_failure: \
                 CUDA VMM unsupported or disabled"
            );
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0, "supported VMM must report positive granularity");

        // 4 layers, block_size=32, num_kv_heads=4, head_size=256, BF16:
        // 1 block per plane = 4 * 32 * 256 * 2 = 64 KiB.
        // 16 blocks = 1 MiB/plane, 48 blocks = 3 MiB/plane, 64 blocks = 4 MiB/plane (>= 2 MiB).
        let cfg = vllm_config(4, 32, 4, 256);
        let max_blocks = ((gran.max(2 << 20) * 2) / (64 << 10)).max(64) as u32;
        let pool = LayerKVPool::new(cfg, 16, max_blocks, MetalDtype::BFloat16).unwrap();
        assert!(
            pool.is_zero_copy_resizable(),
            "pool with max_plane_bytes >= gran_min must activate CUDA VMM"
        );
        let unit = pool.layer_bytes_for(1).unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();

        // Seed blocks 0..16 with distinct patterns.
        let seeds: Vec<_> = (0..16)
            .map(|b| distinct_block(b, 4, k_len as usize, v_len as usize))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();

        // 1. Zero-copy grow 16 -> 48 (1 MiB -> 3 MiB per plane, crossing a 2 MiB chunk boundary).
        let gen0 = pool.generation();
        assert!(pool.grow_to(48).unwrap());
        assert_eq!(pool.num_blocks(), 48);
        assert_eq!(pool.generation(), gen0 + 1);
        let (batches, _alloc_ms, copy_ms, _sync_ms, _oom) = pool.last_grow_stats();
        assert_eq!(batches, 1, "VMM grow must execute in 1 batch");
        assert_eq!(copy_ms, 0.0, "VMM grow must perform zero D2D copies");
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(
            all_zero_pool(&pool, 16..48),
            "newly grown VMM blocks 16..48 (including slack) must be strictly zero"
        );

        // 2. Dirtied blocks in [16..48) (both < 2 MiB slack and >= 2 MiB chunk),
        //    then shrink 48 -> 16 and re-grow 16 -> 48: slack AND remapped chunks
        //    must BOTH be strictly zeroed!
        let dirty: Vec<_> = (16..48)
            .map(|b| distinct_block(100 + b, 4, k_len as usize, v_len as usize))
            .collect();
        let dirty_uploads: Vec<BlockUpload<'_>> = dirty
            .iter()
            .enumerate()
            .map(|(i, p)| upload((16 + i) as u32, p))
            .collect();
        pool.write_blocks_all_layers(&dirty_uploads).unwrap();

        assert!(pool.shrink_to(16).unwrap());
        assert_eq!(pool.num_blocks(), 16);
        assert_eq!(pool.generation(), gen0 + 2);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        assert!(pool.grow_to(48).unwrap());
        assert_eq!(pool.num_blocks(), 48);
        assert_eq!(pool.generation(), gen0 + 3);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(
            all_zero_pool(&pool, 16..48),
            "re-grown VMM blocks 16..48 must zero prior 2 MiB slack bytes too"
        );

        // 3. Partial grow failure via GROW_FAIL_AT_LAYER=2 on 48 -> 64 and clean retry.
        GROW_FAIL_AT_LAYER.with(|c| c.set(Some(2)));
        let failed = pool.grow_to(64);
        GROW_FAIL_AT_LAYER.with(|c| c.set(None));
        assert!(failed.is_err());
        assert_eq!(pool.num_blocks(), 48);
        assert_eq!(pool.generation(), gen0 + 4);
        assert!(pool.shrink_pending());
        assert_eq!(
            pool.layer_bytes(),
            vec![64 * unit, 64 * unit, 48 * unit, 48 * unit]
        );
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        assert!(pool.grow_to(64).unwrap());
        assert_eq!(pool.num_blocks(), 64);
        assert_eq!(pool.generation(), gen0 + 5);
        assert!(!pool.shrink_pending());
        assert!(all_zero_pool(&pool, 48..64));
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
    }

    #[test]
    fn cuda_vmm_surviving_views_pin_chunks_and_do_not_inflate_mlx_active_memory() {
        let _serial = cuda_test_guard();
        if !cuda() || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            eprintln!(
                "skipping cuda_vmm_surviving_views_pin_chunks_and_do_not_inflate_mlx_active_memory: \
                 CUDA VMM unavailable"
            );
            return;
        }

        let active_memory = || -> u64 {
            let mut value = 0u64;
            let rc = unsafe { mlx_sys::mlx_get_active_memory(&mut value) };
            assert_eq!(rc, 0, "mlx_get_active_memory failed");
            value
        };

        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        let max_blocks = ((gran.max(2 << 20) * 3) / (64 << 10)).max(80) as u32;
        let before = active_memory();

        let pool = LayerKVPool::new(
            vllm_config(2, 32, 4, 256),
            64,
            max_blocks,
            MetalDtype::BFloat16,
        )
        .unwrap();
        assert!(pool.is_zero_copy_resizable());
        assert_eq!(
            active_memory(),
            before,
            "VMM pool creation must not inflate mlx_get_active_memory()"
        );

        let pb = pool.plane_bytes().unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let block0 = distinct_block(1, 2, k_len as usize, v_len as usize);
        let block63 = distinct_block(63, 2, k_len as usize, v_len as usize);
        pool.write_blocks_all_layers(&[upload(0, &block0), upload(63, &block63)])
            .unwrap();

        // Clone raw view at 64 blocks (4 MiB), then shrink pool to 16 blocks (1 MiB).
        // `active_view_bytes` must keep tail chunks [2 MiB..4 MiB) mapped until `k_raw` drops.
        let k_raw = pool.key_cache_array_raw(0).unwrap();
        assert!(pool.shrink_to(16).unwrap());
        assert_eq!(
            active_memory(),
            before,
            "VMM shrink must not inflate mlx_get_active_memory()"
        );

        // Even after dropping the pool itself, `k_raw` must keep both block 0 and
        // tail block 63 (in the 2..4 MiB chunk) readable without fault.
        drop(pool);
        assert_eq!(
            d2h_plane_bytes(k_raw, 0, pb.key as usize),
            &block0[0].0[..pb.key as usize]
        );
        assert_eq!(
            d2h_plane_bytes(k_raw, 63 * pb.key as usize, pb.key as usize),
            &block63[0].0[..pb.key as usize]
        );

        unsafe { mlx_sys::mlx_array_delete(k_raw) };
        assert_eq!(
            active_memory(),
            before,
            "dropping final VMM view must leave mlx_get_active_memory() unchanged"
        );
    }

    #[test]
    fn cuda_vmm_int8_mixed_planes_grow_and_shrink_preserve_data() {
        let _serial = cuda_test_guard();
        if !cuda() || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            eprintln!(
                "skipping cuda_vmm_int8_mixed_planes_grow_and_shrink_preserve_data: \
                 CUDA VMM unavailable"
            );
            return;
        }

        // Int8 pool where K/V max plane = 128 * 32 KiB = 4 MiB (VMM) while
        // f32 scale max plane = 128 * 512 B = 64 KiB (< 2 MiB, Legacy).
        let cfg = vllm_config(2, 32, 4, 256);
        let pool = LayerKVPool::new(cfg, 32, 128, MetalDtype::Int8).unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let seeds: Vec<_> = (0..4)
            .map(|b| distinct_block(b, 2, k_len as usize, v_len as usize))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();

        // Grow 32 -> 96 (1 MiB -> 3 MiB K/V VMM, 16 KiB -> 48 KiB scales Legacy).
        assert!(pool.grow_to(96).unwrap());
        assert_eq!(pool.num_blocks(), 96);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(all_zero_pool(&pool, 32..96));

        // Shrink 96 -> 16 and verify K, V, and scale planes all survive intact.
        assert!(pool.shrink_to(16).unwrap());
        assert_eq!(pool.num_blocks(), 16);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
    }

    #[test]
    fn cuda_vmm_resident_bytes_and_projected_grow_delta_across_boundary() {
        let _serial = cuda_test_guard();
        if !cuda() || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            eprintln!(
                "skipping cuda_vmm_resident_bytes_and_projected_grow_delta_across_boundary: \
                 CUDA VMM unavailable"
            );
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0);

        // 4 layers (8 planes: K+V * 4), block_size=32, num_kv_heads=4, head_size=256, BF16:
        // 1 block per plane = 64 KiB.
        // Pick `boundary_blocks = gran / 64 KiB` (32 blocks for 2 MiB gran) so each plane
        // starts at EXACTLY 1 * gran physically mapped bytes.
        let per_plane_block = 64u64 << 10;
        assert_eq!(gran % per_plane_block, 0);
        let boundary_blocks = (gran / per_plane_block) as u32;
        let max_blocks = boundary_blocks * 2;
        let cfg = vllm_config(4, 32, 4, 256);
        let baseline_live = crate::live_kv_pool_bytes();
        let pool = LayerKVPool::new(cfg, boundary_blocks, max_blocks, MetalDtype::BFloat16)
            .expect("vmm pool");
        assert!(pool.is_zero_copy_resizable());
        assert!(pool.has_vmm_planes());
        assert_eq!(pool.total_bytes(), 8 * gran);
        assert_eq!(pool.resident_bytes(), 8 * gran);
        assert_eq!(crate::live_kv_pool_bytes(), baseline_live + 8 * gran);

        // Growing by 1 block crosses the `gran` boundary on all 8 planes:
        // logical delta = 8 * 64 KiB = 512 KiB, physical delta = 8 * gran (16 MiB).
        let logical_1blk_delta = 8 * per_plane_block;
        let phys_1blk_delta = pool
            .projected_grow_delta_bytes(boundary_blocks + 1)
            .unwrap();
        assert_eq!(phys_1blk_delta, 8 * gran);
        assert!(phys_1blk_delta > logical_1blk_delta);

        assert!(pool.grow_to(boundary_blocks + 1).unwrap());
        assert_eq!(pool.resident_bytes(), 16 * gran);
        assert_eq!(crate::live_kv_pool_bytes(), baseline_live + 16 * gran);
        assert_eq!(
            pool.total_bytes(),
            8 * gran + logical_1blk_delta,
            "logical total_bytes stays exact while resident_bytes tracks mapped VMM chunks"
        );

        // Growing further within the already-mapped 2nd chunk maps 0 new physical bytes.
        assert_eq!(
            pool.projected_grow_delta_bytes(max_blocks).unwrap(),
            0,
            "grow within existing VMM chunk slack must project 0 delta"
        );

        // Hold an external raw view on layer 0's K plane at `boundary_blocks + 1`
        // (2 * gran mapped), then shrink the pool to `boundary_blocks / 2`:
        // 7 planes unmap down to 1 * gran, while layer 0's K stays at 2 * gran!
        let k_raw = pool.key_cache_array_raw(0).unwrap();
        assert!(pool.shrink_to(boundary_blocks / 2).unwrap());
        assert_eq!(pool.resident_bytes(), 9 * gran);
        assert_eq!(
            crate::live_kv_pool_bytes(),
            baseline_live + 9 * gran,
            "live_kv_pool_bytes must include retained VMM tail granule while old view lives"
        );
        assert_eq!(
            pool.projected_grow_delta_bytes(boundary_blocks + 1)
                .unwrap(),
            7 * gran,
            "retained old view on layer 0 K must reduce projected re-grow delta by 1 * gran"
        );

        // Drop the surviving old view: layer 0 K immediately unmaps tail chunk
        // and `live_kv_pool_bytes()` drops immediately without another pool resize.
        unsafe { mlx_sys::mlx_array_delete(k_raw) };
        assert_eq!(pool.resident_bytes(), 8 * gran);
        assert_eq!(
            crate::live_kv_pool_bytes(),
            baseline_live + 8 * gran,
            "live_kv_pool_bytes must drop immediately when deferred VMM view unmaps tail granule"
        );
        assert_eq!(
            pool.projected_grow_delta_bytes(boundary_blocks + 1)
                .unwrap(),
            8 * gran
        );

        // Retain a view across pool drop: its 1 * gran remains accounted until
        // the surviving view itself is destroyed.
        let v_raw = pool.value_cache_array_raw(0).unwrap();
        drop(pool);
        assert_eq!(
            crate::live_kv_pool_bytes(),
            baseline_live + gran,
            "retained VMM view surviving pool drop must stay accounted until deleted"
        );
        unsafe { mlx_sys::mlx_array_delete(v_raw) };
        assert_eq!(
            crate::live_kv_pool_bytes(),
            baseline_live,
            "deleting final retained VMM view must return live_kv_pool_bytes to baseline"
        );

        // Mixed VMM + Legacy Int8 pool: K/V planes use VMM (max = 2 * gran >= gran)
        // while f32 scale planes stay Legacy (max = 2 * gran / 64 < gran).
        // Verify legacy plane bytes stay counted across resize and pool drop
        // until the last surviving legacy view is deleted.
        let mixed_cfg = vllm_config(2, 32, 4, 256);
        let kv_int8_per_block = 32u64 << 10;
        assert_eq!(gran % kv_int8_per_block, 0);
        let mixed_init_blocks = (gran / kv_int8_per_block) as u32;
        let mixed_max_blocks = mixed_init_blocks * 2;
        let baseline_vmm = unsafe { mlx_sys::mlx_cuda_kv_vmm_live_bytes() };
        let baseline_legacy = unsafe { mlx_sys::mlx_cuda_kv_legacy_live_bytes() };
        let mixed = LayerKVPool::new(
            mixed_cfg,
            mixed_init_blocks,
            mixed_max_blocks,
            MetalDtype::Int8,
        )
        .expect("mixed int8 vmm+legacy pool");
        assert!(mixed.has_vmm_planes());
        assert!(!mixed.is_zero_copy_resizable());
        let mixed_pb = mixed.plane_bytes().unwrap();
        let init_scale_plane = u64::from(mixed_init_blocks) * mixed_pb.scale;
        assert!(init_scale_plane > 0 && u64::from(mixed_max_blocks) * mixed_pb.scale < gran);
        assert_eq!(mixed.resident_bytes(), 4 * gran + 4 * init_scale_plane);
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_live_bytes() },
            baseline_vmm + 4 * gran
        );
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_legacy_live_bytes() },
            baseline_legacy + 4 * init_scale_plane
        );
        assert_eq!(
            crate::live_kv_pool_bytes(),
            baseline_live + 4 * gran + 4 * init_scale_plane
        );

        // Hold an external raw view on layer 0's legacy K-scale plane across
        // `grow_to`: the pool reallocates all 4 legacy scale planes at the new
        // size while the retained old legacy buffer remains counted until freed.
        let ks_old_raw = mixed.key_scale_array_raw(0).unwrap();
        let grown_blocks = mixed_init_blocks + 1;
        let grown_scale_plane = u64::from(grown_blocks) * mixed_pb.scale;
        assert!(mixed.grow_to(grown_blocks).unwrap());
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_live_bytes() },
            baseline_vmm + 8 * gran
        );
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_legacy_live_bytes() },
            baseline_legacy + 4 * grown_scale_plane + init_scale_plane,
            "retained legacy scale view must remain counted across resize"
        );
        assert_eq!(
            crate::live_kv_pool_bytes(),
            baseline_live + 8 * gran + 4 * grown_scale_plane + init_scale_plane,
            "live_kv_pool_bytes must include retained old legacy plane bytes across resize"
        );

        // Deleting the retained old legacy view immediately subtracts its bytes.
        unsafe { mlx_sys::mlx_array_delete(ks_old_raw) };
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_legacy_live_bytes() },
            baseline_legacy + 4 * grown_scale_plane
        );
        assert_eq!(
            crate::live_kv_pool_bytes(),
            baseline_live + 8 * gran + 4 * grown_scale_plane
        );

        // Hold a legacy V-scale view across pool drop: all VMM planes and the
        // other 3 legacy scale planes release immediately while the surviving
        // legacy view keeps its bytes counted until destroyed.
        let vs_raw = mixed.value_scale_array_raw(0).unwrap();
        drop(mixed);
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_live_bytes() },
            baseline_vmm,
            "dropping mixed pool with only a legacy view retained must release all VMM bytes"
        );
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_legacy_live_bytes() },
            baseline_legacy + grown_scale_plane,
            "retained legacy scale view surviving pool drop must stay counted until deleted"
        );
        assert_eq!(
            crate::live_kv_pool_bytes(),
            baseline_live + grown_scale_plane,
            "live_kv_pool_bytes must retain surviving legacy view bytes across pool drop"
        );

        unsafe { mlx_sys::mlx_array_delete(vs_raw) };
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_legacy_live_bytes() },
            baseline_legacy
        );
        assert_eq!(
            crate::live_kv_pool_bytes(),
            baseline_live,
            "deleting final retained legacy view must return live_kv_pool_bytes to baseline"
        );
    }

    /// Regression test (Round 2 Finding 2): when a VMM `shrink_to` fails
    /// partway (e.g. `64 -> 16` failing at layer 1, leaving `num_blocks == 16`
    /// while layers `1..4` still hold dirty bytes in `16..64`), a subsequent
    /// `grow_to(80)` (and `grow_to(64)` / `grow_to(32)`) MUST zero ALL stale
    /// blocks `16..new_num_blocks` across ALL layers while preserving `0..16`.
    #[test]
    fn cuda_vmm_grow_after_partial_shrink_zeroes_stale_tail_bytes() {
        let _serial = cuda_test_guard();
        if !cuda() || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            eprintln!(
                "skipping cuda_vmm_grow_after_partial_shrink_zeroes_stale_tail_bytes: \
                 CUDA VMM unavailable"
            );
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0);

        // 4 layers, block_size=32, num_kv_heads=4, head_size=256, BF16:
        // 1 block/plane = 64 KiB, 64 blocks = 4 MiB/plane, 80 blocks = 5 MiB/plane.
        let cfg = vllm_config(4, 32, 4, 256);
        let max_blocks = ((gran.max(2 << 20) * 3) / (64 << 10)).max(80) as u32;
        let pool = LayerKVPool::new(cfg, 64, max_blocks, MetalDtype::BFloat16).unwrap();
        assert!(pool.is_zero_copy_resizable());
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();

        let seeds: Vec<_> = (0..16)
            .map(|b| distinct_block(b, 4, k_len as usize, v_len as usize))
            .collect();
        let seed_uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&seed_uploads).unwrap();

        let dirty_tail = |pool: &LayerKVPool| {
            let dirty: Vec<_> = (16..64)
                .map(|b| distinct_block(200 + b, 4, k_len as usize, v_len as usize))
                .collect();
            let uploads: Vec<BlockUpload<'_>> = dirty
                .iter()
                .enumerate()
                .map(|(i, p)| upload((16 + i) as u32, p))
                .collect();
            pool.write_blocks_all_layers(&uploads).unwrap();
        };

        // Case 1: partial shrink `64 -> 16` failing at layer 1, then grow `16 -> 80`.
        dirty_tail(&pool);
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(Some(1)));
        let failed = pool.shrink_to(16);
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(None));
        assert!(failed.is_err());
        assert_eq!(pool.num_blocks(), 16);
        assert!(pool.shrink_pending());

        assert!(pool.grow_to(80).unwrap());
        assert_eq!(pool.num_blocks(), 80);
        assert!(!pool.shrink_pending());
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(
            all_zero_pool(&pool, 16..80),
            "grow_to(80) after partial shrink 64->16 must zero stale blocks 16..80 across all layers"
        );

        // Case 2: shrink to 64, dirty 16..64, fail `64 -> 16` at layer 1, then grow `16 -> 64`
        // (same target size as untouched layers 1..3!).
        assert!(pool.shrink_to(64).unwrap());
        dirty_tail(&pool);
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(Some(1)));
        assert!(pool.shrink_to(16).is_err());
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(None));
        assert_eq!(pool.num_blocks(), 16);

        assert!(pool.grow_to(64).unwrap());
        assert_eq!(pool.num_blocks(), 64);
        assert!(!pool.shrink_pending());
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(
            all_zero_pool(&pool, 16..64),
            "grow_to(64) after partial shrink 64->16 must zero stale blocks 16..64 on untouched layers"
        );

        // Case 3: dirty 16..64, fail `64 -> 16` at layer 1, then grow `16 -> 32`
        // (smaller than untouched layers 1..3's 64 blocks!).
        dirty_tail(&pool);
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(Some(1)));
        assert!(pool.shrink_to(16).is_err());
        SHRINK_FAIL_AT_LAYER.with(|c| c.set(None));
        assert_eq!(pool.num_blocks(), 16);

        assert!(pool.grow_to(32).unwrap());
        assert_eq!(pool.num_blocks(), 32);
        assert!(!pool.shrink_pending());
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(
            all_zero_pool(&pool, 16..32),
            "grow_to(32) after partial shrink 64->16 must zero stale blocks 16..32 on untouched layers"
        );
    }

    /// Regression test (Round 2 Finding 3): in a mixed VMM+legacy CUDA pool
    /// (large K/V planes >= 2 MiB on VMM + small index plane < 2 MiB on legacy
    /// across 8 layers), growing or shrinking must flush each layer's legacy
    /// replacement before allocating the next layer so simultaneous live+staged
    /// bytes stay strictly within single-layer governor admission rather than
    /// staging all 8 layers' legacy planes simultaneously.
    #[test]
    fn cuda_vmm_mixed_planes_grow_and_shrink_stay_within_single_layer_staging_budget() {
        let _serial = cuda_test_guard();
        if !cuda() || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            eprintln!(
                "skipping cuda_vmm_mixed_planes_grow_and_shrink_stay_within_single_layer_staging_budget: \
                 CUDA VMM unavailable"
            );
            return;
        }

        fn observe_resize<F: FnOnce() -> Result<bool, String>>(
            f: F,
        ) -> (Result<bool, String>, Vec<(u64, usize)>) {
            RESIZE_BATCH_OBSERVER.with(|obs| *obs.borrow_mut() = Some(Vec::new()));
            let res = f();
            let log = RESIZE_BATCH_OBSERVER
                .with(|obs| obs.borrow_mut().take())
                .unwrap_or_default();
            (res, log)
        }

        // 8 layers, block_size=32, num_kv_heads=2, head_size=256, BF16,
        // with a 32x256 BF16 index plane:
        //   K/V per block = 32 KiB -> max 96 blocks = 3 MiB (>= 2 MiB -> VMM)
        //   Index per block = 16 KiB -> max 96 blocks = 1.5 MiB (< 2 MiB -> Legacy)
        let cfg = vllm_config(8, 32, 2, 256);
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 32,
            index_dimension: 256,
        };
        let pool = LayerKVPool::new_with_layout(cfg, 32, 96, MetalDtype::BFloat16, layout)
            .expect("mixed VMM+legacy pool");
        assert!(pool.has_vmm_planes(), "K/V planes must be VMM-backed");
        assert!(
            !pool.is_zero_copy_resizable(),
            "small index plane (< 2 MiB) must stay legacy so pool is mixed VMM+legacy"
        );

        let old_layer_bytes = pool.layer_bytes();
        let new_layer_bytes = pool.layer_bytes_for(96).unwrap();
        let admitted_grow_peak =
            sequential_resize_peak_bytes(&old_layer_bytes, new_layer_bytes, &[true; 8]) as u64;
        // Naive all-layers legacy staging would hold 8 * (3+3 MiB VMM) + 8 * 0.5 MiB (old idx)
        // + 8 * 1.5 MiB (staged idx) = 64.0 MiB > admitted_grow_peak (62.5 MiB)!
        let pb = pool.plane_bytes().unwrap();
        let naive_all_staged_peak = 8 * ((pb.key + pb.value) * 96 + pb.index * 32 + pb.index * 96);
        assert!(
            naive_all_staged_peak > admitted_grow_peak,
            "test geometry must ensure all-layer staging ({naive_all_staged_peak}) exceeds single-layer admitted peak ({admitted_grow_peak})"
        );

        let (res, grow_log) = observe_resize(|| pool.grow_to(96));
        assert!(res.unwrap());
        assert_eq!(pool.num_blocks(), 96);
        assert_eq!(
            grow_log.len(),
            8,
            "mixed VMM+legacy grow must flush each layer's legacy plane individually (got {} flushes)",
            grow_log.len()
        );
        assert!(
            grow_log.iter().all(|&(_, layers)| layers == 1),
            "every mixed grow flush must stage at most 1 layer of legacy planes (got {grow_log:?})"
        );
        let max_grow_live = grow_log.iter().map(|&(bytes, _)| bytes).max().unwrap();
        assert!(
            max_grow_live <= admitted_grow_peak,
            "mixed VMM+legacy grow peak {max_grow_live} exceeded single-layer admitted peak {admitted_grow_peak}"
        );

        // Shrink 96 -> 32 must likewise flush 1 layer at a time within single-layer shrink peak.
        let shrink_old_layers = pool.layer_bytes();
        let shrink_new_layer = pool.layer_bytes_for(32).unwrap();
        let admitted_shrink_peak =
            sequential_resize_peak_bytes(&shrink_old_layers, shrink_new_layer, &[true; 8]) as u64;
        let (res, shrink_log) = observe_resize(|| pool.shrink_to(32));
        assert!(res.unwrap());
        assert_eq!(pool.num_blocks(), 32);
        assert_eq!(shrink_log.len(), 8);
        assert!(
            shrink_log.iter().all(|&(_, layers)| layers == 1),
            "every mixed shrink flush must stage at most 1 layer of legacy planes (got {shrink_log:?})"
        );
        let max_shrink_live = shrink_log.iter().map(|&(bytes, _)| bytes).max().unwrap();
        assert!(
            max_shrink_live <= admitted_shrink_peak,
            "mixed VMM+legacy shrink peak {max_shrink_live} exceeded single-layer shrink peak {admitted_shrink_peak}"
        );
    }

    #[test]
    fn projected_initial_resident_bytes_rounds_only_vmm_eligible_planes() {
        let gran = 2u64 << 20; // 2 MiB
        // 12 layers, 2 kv_heads, head_dim 256, block_size 32, BF16 + 8x128 index:
        // K = 32 KiB/block, V = 32 KiB/block, Index = 2 KiB/block.
        let cfg = PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 2,
            head_size: 256,
            num_layers: 12,
            gpu_memory_mb: 256,
            max_seq_len: Some(65_536),
            max_batch_size: Some(4),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let logical_96 = 12u64 * 96 * (32_768 + 32_768 + 2_048);

        // Non-VMM: exact logical bytes.
        assert_eq!(
            LayerKVPool::projected_initial_resident_bytes_inner(
                &cfg,
                96,
                2080,
                MetalDtype::BFloat16,
                layout,
                MetalDtype::BFloat16,
                false,
                gran,
            )
            .unwrap(),
            logical_96
        );

        // VMM with max_blocks=2080: K/V max = 65 MiB >= 2 MiB, Index max = 4.06 MiB >= 2 MiB.
        // At 96 blocks: K=3 MiB->4 MiB, V=3 MiB->4 MiB, Index=192 KiB->2 MiB => 10 MiB/layer * 12 = 120 MiB.
        assert_eq!(
            LayerKVPool::projected_initial_resident_bytes_inner(
                &cfg,
                96,
                2080,
                MetalDtype::BFloat16,
                layout,
                MetalDtype::BFloat16,
                true,
                gran,
            )
            .unwrap(),
            12 * (4 * (1 << 20) + 4 * (1 << 20) + 2 * (1 << 20))
        );

        // VMM with max_blocks=512: K/V max = 16 MiB >= 2 MiB (VMM), Index max = 1 MiB < 2 MiB (legacy!).
        // At 96 blocks: K=4 MiB, V=4 MiB, Index=192 KiB (unrounded!).
        assert_eq!(
            LayerKVPool::projected_initial_resident_bytes_inner(
                &cfg,
                96,
                512,
                MetalDtype::BFloat16,
                layout,
                MetalDtype::BFloat16,
                true,
                gran,
            )
            .unwrap(),
            12 * (4 * (1 << 20) + 4 * (1 << 20) + 96 * 2_048)
        );

        // Fixed-capacity pool (initial_blocks == max_blocks): CUDA VMM is skipped
        // even when VMM is supported and plane sizes meet gran_min (K/V = 3 MiB >= 2 MiB),
        // returning exact logical bytes with zero VMM rounding overhead.
        assert_eq!(
            LayerKVPool::projected_initial_resident_bytes_inner(
                &cfg,
                96,
                96,
                MetalDtype::BFloat16,
                layout,
                MetalDtype::BFloat16,
                true,
                gran,
            )
            .unwrap(),
            logical_96
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_fixed_capacity_pool_skips_vmm_and_matches_logical_bytes() {
        let _serial = cuda_test_guard();
        if !cuda() || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0);
        // 2 kv_heads, head_dim 256, block_size 32, BF16 => K = V = 32 KiB/block.
        // Pick num_blocks == max_num_blocks so K/V planes are >= gran and not
        // aligned to gran (e.g. 96 blocks => 3 MiB when gran == 2 MiB).
        let per_block_plane = 32u64 << 10;
        let target_plane_bytes = gran.saturating_add((gran / 2).max(per_block_plane));
        let num_blocks = u32::try_from(target_plane_bytes / per_block_plane).unwrap();
        assert!(u64::from(num_blocks) * per_block_plane >= gran);
        assert_ne!((u64::from(num_blocks) * per_block_plane) % gran, 0);

        let cfg = PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 2,
            head_size: 256,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(65_536),
            max_batch_size: Some(4),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let projected = LayerKVPool::projected_initial_resident_bytes_with_layout(
            &cfg,
            num_blocks,
            num_blocks,
            MetalDtype::BFloat16,
            layout,
        )
        .expect("projection");
        let pool =
            LayerKVPool::new_with_layout(cfg, num_blocks, num_blocks, MetalDtype::BFloat16, layout)
                .expect("live fixed-capacity pool");
        assert_eq!(
            pool.resident_bytes(),
            pool.total_bytes(),
            "fixed-capacity CUDA pool must allocate exact logical bytes without VMM rounding"
        );
        assert_eq!(
            projected,
            pool.resident_bytes(),
            "projected initial resident bytes must match fixed-capacity pool.resident_bytes()"
        );
        assert!(
            !pool
                .inner_read()
                .layers
                .iter()
                .any(CudaLayerPlanes::any_vmm),
            "fixed-capacity CUDA pool must not use VMM-backed planes"
        );
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_projected_initial_resident_bytes_matches_live_pool() {
        if !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            return;
        }
        let cfg = PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 2,
            head_size: 256,
            num_layers: 4,
            gpu_memory_mb: 256,
            max_seq_len: Some(65_536),
            max_batch_size: Some(4),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        // Both K/V (max=65 MiB) and Index (max=4.06 MiB) are VMM-eligible; initial=96 is unaligned.
        let projected = LayerKVPool::projected_initial_resident_bytes_with_layout(
            &cfg,
            96,
            2080,
            MetalDtype::BFloat16,
            layout,
        )
        .expect("projection");
        let pool = LayerKVPool::new_with_layout(cfg, 96, 2080, MetalDtype::BFloat16, layout)
            .expect("live pool");
        assert_eq!(
            projected,
            pool.resident_bytes(),
            "projected initial resident bytes must match actual CUDA VMM pool.resident_bytes()"
        );
        assert!(
            projected > pool.total_bytes(),
            "unaligned 96-block VMM pool must exceed logical total_bytes()"
        );
    }

    /// Regression test (Round 6 Finding 1): if `sync_cuda_kv_allocs` fails
    /// after all VMM views resize during `grow_to`, the failure must latch so
    /// a same-size retry cannot skip the already-sized planes and publish
    /// unconfirmed pages without re-zeroing `[old_num_blocks .. target)` and
    /// confirming a successful allocation-stream sync.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_vmm_failed_alloc_sync_latches_dirty_tail_until_retry_sync_succeeds() {
        struct ResetAllocSyncFail;
        impl Drop for ResetAllocSyncFail {
            fn drop(&mut self) {
                FAIL_CUDA_ALLOC_SYNC.with(|c| c.set(false));
            }
        }

        let _serial = cuda_test_guard();
        if !cuda() || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            eprintln!(
                "skipping cuda_vmm_failed_alloc_sync_latches_dirty_tail_until_retry_sync_succeeds: \
                 CUDA VMM unavailable"
            );
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0);

        let cfg = vllm_config(4, 32, 4, 256);
        let max_blocks = ((gran.max(2 << 20) * 2) / (64 << 10)).max(64) as u32;
        let pool = LayerKVPool::new(cfg, 16, max_blocks, MetalDtype::BFloat16).unwrap();
        assert!(pool.is_zero_copy_resizable());
        let unit = pool.layer_bytes_for(1).unwrap();
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();

        let seeds: Vec<_> = (0..16)
            .map(|b| distinct_block(b, 4, k_len as usize, v_len as usize))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();

        let gen0 = pool.generation();
        let _reset = ResetAllocSyncFail;

        // 1. Fail the final allocation-stream sync after all VMM views resize 16 -> 48.
        FAIL_CUDA_ALLOC_SYNC.with(|c| c.set(true));
        let err1 = pool.grow_to(48);
        assert!(
            err1.is_err(),
            "grow_to must fail when sync_cuda_kv_allocs fails"
        );
        assert_eq!(pool.num_blocks(), 16, "num_blocks must remain unchanged");
        assert_eq!(pool.generation(), gen0 + 1);
        assert!(pool.shrink_pending());
        assert_eq!(
            pool.layer_bytes(),
            vec![48 * unit; 4],
            "all VMM views are already resized to target shape before sync failed"
        );
        assert_eq!(pool.last_grow_stats().0, 1);

        // 2. Retry same-size grow_to(48) while sync still fails: must NOT skip
        //    planes or publish 48 blocks.
        let err2 = pool.grow_to(48);
        assert!(
            err2.is_err(),
            "same-size retry must still fail while sync_cuda_kv_allocs fails"
        );
        assert_eq!(
            pool.num_blocks(),
            16,
            "same-size retry must not publish unconfirmed blocks"
        );
        assert_eq!(
            pool.generation(),
            gen0 + 2,
            "retry must re-process and re-zero all planes instead of skipping"
        );
        assert_eq!(pool.last_grow_stats().0, 1);

        // 3. Clear injected sync failure and retry same-size grow_to(48): must
        //    re-zero [16..48), confirm sync, and publish 48 blocks.
        FAIL_CUDA_ALLOC_SYNC.with(|c| c.set(false));
        assert!(pool.grow_to(48).unwrap());
        assert_eq!(pool.num_blocks(), 48);
        assert_eq!(pool.generation(), gen0 + 3);
        assert!(!pool.shrink_pending());
        assert_eq!(pool.last_grow_stats().0, 1);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(
            all_zero_pool(&pool, 16..48),
            "tail blocks 16..48 must be strictly zero after retry succeeds"
        );
    }

    /// Regression test (Round 7 Finding 1): failed pre-unmap alloc-stream syncs
    /// and failed `cuMemUnmap` calls in `reclaim_tail_locked` /
    /// `rollback_chunks_locked` must leave the chunk in `chunks` and keep
    /// `mapped_bytes` accurate (never reporting fake reclaimed bytes or losing
    /// chunk handles), and recover cleanly once the fault clears.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_vmm_failed_unmap_or_sync_preserves_mapped_bytes_and_recovers() {
        struct ResetVmmFault;
        impl Drop for ResetVmmFault {
            fn drop(&mut self) {
                unsafe { mlx_sys::mlx_cuda_kv_vmm_set_fault_for_test(0) };
            }
        }

        let _serial = cuda_test_guard();
        if !cuda() || !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            eprintln!(
                "skipping cuda_vmm_failed_unmap_or_sync_preserves_mapped_bytes_and_recovers: \
                 CUDA VMM unavailable"
            );
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() };
        assert!(gran > 0);
        assert_eq!(gran % 2, 0);
        let _reset = ResetVmmFault;

        // BF16 (`dtype_code = 3`, 2 bytes/elem): 1 chunk = `gran / 2` elements.
        let elems_per_gran = (gran / 2) as i64;
        let shape_1 = [elems_per_gran];
        let shape_2 = [elems_per_gran * 2];
        let max_bytes = gran * 3;

        let mut view: *mut mlx_sys::mlx_array = std::ptr::null_mut();
        let plane = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_create(
                shape_1.as_ptr(),
                shape_1.len(),
                3,
                max_bytes,
                &mut view,
            )
        };
        assert!(!plane.is_null() && !view.is_null());
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            gran
        );

        // 1. Pre-unmap alloc-stream sync failure (`fault = 1`):
        //    Grow 1*gran -> 2*gran (queues `cudaMemsetAsync`, setting `kv_alloc_pending = true`),
        //    then shrink 2*gran -> 1*gran with fault = 1.
        let mut oom_retries = 0u32;
        let view_2 = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_2.as_ptr(),
                shape_2.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(!view_2.is_null());
        unsafe { mlx_sys::mlx_array_delete(view) };
        view = view_2;
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            2 * gran
        );

        unsafe { mlx_sys::mlx_cuda_kv_vmm_set_fault_for_test(1) };
        let view_1_sync_fail = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_1.as_ptr(),
                shape_1.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(!view_1_sync_fail.is_null());
        unsafe { mlx_sys::mlx_array_delete(view) };
        view = view_1_sync_fail;
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            2 * gran,
            "failed pre-unmap alloc stream sync must not unmap or decrement mapped_bytes"
        );

        // Clear fault and retry same-size resize -> must sync, unmap chunk 2, and drop to 1*gran.
        unsafe { mlx_sys::mlx_cuda_kv_vmm_set_fault_for_test(0) };
        let view_1_retry = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_1.as_ptr(),
                shape_1.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(!view_1_retry.is_null());
        unsafe { mlx_sys::mlx_array_delete(view) };
        view = view_1_retry;
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            gran,
            "clearing sync fault and retrying must reclaim the retained tail chunk"
        );

        // 2. `cuMemUnmap` failure (`fault = 2`) in `reclaim_tail_locked`:
        let view_2b = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_2.as_ptr(),
                shape_2.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(!view_2b.is_null());
        unsafe { mlx_sys::mlx_array_delete(view) };
        view = view_2b;
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            2 * gran
        );

        unsafe { mlx_sys::mlx_cuda_kv_vmm_set_fault_for_test(2) };
        let view_1_unmap_fail = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_1.as_ptr(),
                shape_1.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(!view_1_unmap_fail.is_null());
        unsafe { mlx_sys::mlx_array_delete(view) };
        view = view_1_unmap_fail;
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            2 * gran,
            "failed cuMemUnmap must preserve chunk and mapped_bytes"
        );

        // Growing back to 2*gran while chunk 2 is still mapped must reuse the existing mapping
        // cleanly instead of colliding with `cuMemMap` on an already-mapped VA.
        unsafe { mlx_sys::mlx_cuda_kv_vmm_set_fault_for_test(0) };
        let view_2_regrow = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_2.as_ptr(),
                shape_2.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(
            !view_2_regrow.is_null(),
            "regrowing after failed cuMemUnmap must reuse retained mapped chunk cleanly"
        );
        unsafe { mlx_sys::mlx_array_delete(view) };
        view = view_2_regrow;
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            2 * gran
        );

        // Shrink back to 1*gran with fault cleared -> unmaps cleanly.
        let view_1_clean = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_1.as_ptr(),
                shape_1.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(!view_1_clean.is_null());
        unsafe { mlx_sys::mlx_array_delete(view) };
        view = view_1_clean;
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            gran
        );

        // 3. `rollback_chunks_locked` when `cuMemSetAccess` + `cuMemUnmap` both fail (`fault = 2 | 4`):
        //    Resize must fail (null), `mapped_bytes` must stay at 2*gran (matching real VA),
        //    and clearing faults must allow growing to 2*gran (re-applying `cuMemSetAccess`)
        //    and shrinking back to 1*gran cleanly.
        unsafe { mlx_sys::mlx_cuda_kv_vmm_set_fault_for_test(2 | 4) };
        let view_2_rollback_fail = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_2.as_ptr(),
                shape_2.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(
            view_2_rollback_fail.is_null(),
            "grow must fail when cuMemSetAccess fails"
        );
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            2 * gran,
            "failed rollback cuMemUnmap must keep chunk and mapped_bytes matching actual VA"
        );

        unsafe { mlx_sys::mlx_cuda_kv_vmm_set_fault_for_test(0) };
        let view_2_recovered = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_2.as_ptr(),
                shape_2.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(
            !view_2_recovered.is_null(),
            "clearing faults must re-apply cuMemSetAccess on retained rollback chunk and succeed"
        );
        unsafe { mlx_sys::mlx_array_delete(view) };
        view = view_2_recovered;
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            2 * gran
        );

        let view_1_final = unsafe {
            mlx_sys::mlx_cuda_kv_vmm_plane_resize(
                plane,
                shape_1.as_ptr(),
                shape_1.len(),
                3,
                gran,
                &mut oom_retries,
            )
        };
        assert!(!view_1_final.is_null());
        unsafe { mlx_sys::mlx_array_delete(view) };
        unsafe { mlx_sys::mlx_array_delete(view_1_final) };
        assert_eq!(
            unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_mapped_bytes(plane) },
            gran
        );
        unsafe { mlx_sys::mlx_cuda_kv_vmm_plane_destroy(plane) };
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_vmm_grow_without_zeroing_preserves_data_and_skips_alloc_sync() {
        if !unsafe { mlx_sys::mlx_cuda_is_available() } {
            eprintln!(
                "skipping cuda_vmm_grow_without_zeroing_preserves_data_and_skips_alloc_sync: \
                 CUDA unavailable"
            );
            return;
        }
        if !unsafe { mlx_sys::mlx_cuda_kv_vmm_is_supported() } {
            eprintln!(
                "skipping cuda_vmm_grow_without_zeroing_preserves_data_and_skips_alloc_sync: \
                 CUDA VMM unsupported or disabled"
            );
            return;
        }
        let gran = unsafe { mlx_sys::mlx_cuda_kv_vmm_granularity() } as u64;
        assert!(gran > 0, "supported VMM must report positive granularity");
        assert_eq!(
            LayerKVPool::vmm_max_chunk_bytes(),
            16 << 20,
            "CUDA VMM max chunk size must be 16 MiB"
        );

        let cfg = vllm_config(4, 32, 4, 256);
        let max_blocks = ((gran.max(2 << 20) * 2) / (64 << 10)).max(64) as u32;
        let pool = LayerKVPool::new(cfg, 16, max_blocks, MetalDtype::BFloat16).unwrap();
        assert!(pool.is_zero_copy_resizable());
        assert!(pool.zero_on_vmm_grow());
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();

        let seeds: Vec<_> = (0..16)
            .map(|b| distinct_block(b, 4, k_len as usize, v_len as usize))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();

        pool.set_zero_on_vmm_grow(false);
        assert!(!pool.zero_on_vmm_grow());

        let gen0 = pool.generation();
        assert!(pool.grow_to(48).unwrap());
        assert_eq!(pool.num_blocks(), 48);
        assert_eq!(pool.generation(), gen0 + 1);
        let (batches, _alloc_ms, copy_ms, sync_ms, _oom) = pool.last_grow_stats();
        assert_eq!(batches, 1);
        assert_eq!(copy_ms, 0.0, "VMM grow must perform zero D2D copies");
        assert!(
            sync_ms < 10.0,
            "zero_on_vmm_grow=false must skip cudaMemsetAsync alloc-stream sync (got {sync_ms:.3} ms)"
        );

        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }

        // Newly grown slots must be writable and readable.
        let tail_seed = distinct_block(77, 4, k_len as usize, v_len as usize);
        let tail_upload = [upload(47, &tail_seed)];
        pool.write_blocks_all_layers(&tail_upload).unwrap();
        assert_eq!(pool.read_block_all_layers(47).unwrap(), tail_seed);
    }

    #[test]
    fn nvfp4_fp8_plane_bytes_profile_and_projected_vmm_math() {
        assert_eq!(MetalDtype::Nvfp4.row_data_bytes(256), Ok(128));
        assert_eq!(MetalDtype::Nvfp4.row_scale_bytes(256), Ok(16));
        assert!(MetalDtype::Nvfp4.has_scales());
        assert_eq!(MetalDtype::Nvfp4.io_dtype(), MetalDtype::BFloat16);
        assert!(MetalDtype::Nvfp4.row_data_bytes(250).is_err());
        assert!(MetalDtype::Nvfp4.row_scale_bytes(0).is_err());
        assert_eq!(MetalDtype::Fp8E4M3.row_data_bytes(128), Ok(128));
        assert_eq!(MetalDtype::Fp8E4M3.row_scale_bytes(128), Ok(0));
        assert!(!MetalDtype::Fp8E4M3.has_scales());
        assert_eq!(MetalDtype::Fp8E4M3.io_dtype(), MetalDtype::BFloat16);
        assert_eq!(bridge_dtype_code(MetalDtype::Nvfp4), Ok(5));
        assert_eq!(bridge_dtype_code(MetalDtype::Fp8E4M3), Ok(5));

        // 1L, Hkv=2, bs=32, D=256: 2 * 1 * 2 * 32 * (128 + 16) = 18,432 B.
        assert_eq!(
            crate::profile::bytes_per_block(1, 2, 256, 32, MetalDtype::Nvfp4).unwrap(),
            18_432
        );
        assert_eq!(
            crate::profile::bytes_per_block(10, 2, 256, 32, MetalDtype::Nvfp4).unwrap(),
            184_320
        );

        let cfg = PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 2,
            head_size: 256,
            num_layers: 10,
            gpu_memory_mb: 256,
            max_seq_len: Some(65_536),
            max_batch_size: Some(4),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        assert_eq!(layout.index_bytes(), 2_048);
        assert_eq!(layout.index_bytes_for(MetalDtype::Fp8E4M3), 1_024);

        #[cfg(not(target_os = "macos"))]
        {
            let pb =
                LayerKVPool::plane_bytes_for(&cfg, MetalDtype::Nvfp4, layout, MetalDtype::Fp8E4M3)
                    .unwrap();
            assert_eq!(pb.key, 8_192);
            assert_eq!(pb.value, 8_192);
            assert_eq!(pb.scale, 1_024);
            assert_eq!(pb.index, 1_024);
            assert_eq!(pb.total(), 19_456);
            assert_eq!(pb.blob(), (9_216, 10_240));

            // Non-VT layout must be rejected for NVFP4.
            assert!(
                LayerKVPool::plane_bytes_for(
                    &cfg,
                    MetalDtype::Nvfp4,
                    PageLayout::default(),
                    MetalDtype::Fp8E4M3,
                )
                .is_err()
            );

            // VMM projection math with gran = 2 MiB:
            // At max_blocks = 512:
            //   K/V max = 512 * 8 KiB = 4 MiB >= 2 MiB -> VMM-rounded (at 64 blks: 512 KiB -> 2 MiB)
            //   Ks/Vs max = 512 * 1 KiB = 512 KiB < 2 MiB -> legacy (at 64 blks: 64 KiB)
            //   Index max = 512 * 1 KiB = 512 KiB < 2 MiB -> legacy (at 64 blks: 64 KiB)
            let gran = 2u64 << 20;
            let proj = LayerKVPool::projected_initial_resident_bytes_inner(
                &cfg,
                64,
                512,
                MetalDtype::Nvfp4,
                layout,
                MetalDtype::Fp8E4M3,
                true,
                gran,
            )
            .unwrap();
            assert_eq!(
                proj,
                10 * (gran + gran + 64 * 1_024 + 64 * 1_024 + 64 * 1_024)
            );
        }

        #[cfg(target_os = "macos")]
        {
            assert!(
                LayerKVPool::plane_bytes_for(
                    &cfg,
                    MetalDtype::Nvfp4,
                    layout,
                    MetalDtype::BFloat16,
                )
                .is_err()
            );
            assert!(LayerKVPool::check_index_dtype(MetalDtype::Fp8E4M3).is_ok());
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_nvfp4_fp8_pool_lifecycle_and_roundtrip() {
        let _guard = cuda_test_guard();
        if !cuda() {
            eprintln!("skipping cuda_nvfp4_fp8_pool_lifecycle_and_roundtrip: CUDA unavailable");
            return;
        }
        let cfg = PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 2,
            head_size: 256,
            num_layers: 10,
            gpu_memory_mb: 256,
            max_seq_len: Some(65_536),
            max_batch_size: Some(4),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 8,
            index_dimension: 128,
        };
        let init_blocks = 8u32;
        let max_blocks = 512u32;
        let projected = LayerKVPool::projected_initial_resident_bytes_with_index_dtype(
            &cfg,
            init_blocks,
            max_blocks,
            MetalDtype::Nvfp4,
            layout,
            MetalDtype::Fp8E4M3,
        )
        .unwrap();
        let pool = LayerKVPool::new_with_index_dtype(
            cfg.clone(),
            init_blocks,
            max_blocks,
            MetalDtype::Nvfp4,
            layout,
            MetalDtype::Fp8E4M3,
        )
        .unwrap();

        assert_eq!(pool.cache_dtype(), MetalDtype::Nvfp4);
        assert_eq!(pool.index_dtype(), MetalDtype::Fp8E4M3);
        assert_eq!(pool.bytes_per_block().unwrap(), 10 * 19_456);
        assert_eq!(pool.block_blob_bytes().unwrap(), (9_216, 10_240));
        assert_eq!(
            pool.resident_bytes(),
            projected,
            "projected_initial_resident_bytes_with_index_dtype must match live NVFP4+FP8 pool 1-to-1"
        );

        // Verify all 5 plane shapes and UINT8 (5) dtype codes.
        for layer in [0u32, 9u32] {
            assert_eq!(
                shape_and_code(pool.key_cache_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 2, 32, 128], 5)
            );
            assert_eq!(
                shape_and_code(pool.value_cache_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 2, 32, 128], 5)
            );
            assert_eq!(
                shape_and_code(pool.key_scale_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 2, 32, 16], 5)
            );
            assert_eq!(
                shape_and_code(pool.value_scale_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 2, 32, 16], 5)
            );
            assert_eq!(
                shape_and_code(pool.index_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 8, 128], 5)
            );
        }

        // Write distinct bytes across all 5 planes for blocks 0..8 and verify round-trip.
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let seeds: Vec<_> = (0..init_blocks as usize)
            .map(|b| distinct_block(b, 10, k_len as usize, v_len as usize))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();

        let stride = 10 * (k_len + v_len) as usize;
        let mut flat = vec![0u8; stride];
        for (b, seed) in seeds.iter().enumerate() {
            pool.read_block_all_layers_into(b as u32, &mut flat)
                .unwrap();
            let mut off = 0usize;
            for (k_exp, v_exp) in seed {
                assert_eq!(&flat[off..off + k_exp.len()], k_exp.as_slice());
                off += k_exp.len();
                assert_eq!(&flat[off..off + v_exp.len()], v_exp.as_slice());
                off += v_exp.len();
            }
            assert_eq!(off, stride);
        }

        // Grow (VMM in-place on K/V + legacy on small scale/index planes).
        assert!(pool.grow_to(32).unwrap());
        assert_eq!(pool.num_blocks(), 32);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(all_zero_pool(&pool, 8..32));

        // Move blocks with a 3-cycle (0->1, 1->2, 2->0) + direct move (3->10).
        pool.move_blocks(&[(0, 1), (1, 2), (2, 0), (3, 10)])
            .unwrap();
        assert_eq!(&pool.read_block_all_layers(1).unwrap(), &seeds[0]);
        assert_eq!(&pool.read_block_all_layers(2).unwrap(), &seeds[1]);
        assert_eq!(&pool.read_block_all_layers(0).unwrap(), &seeds[2]);
        assert_eq!(&pool.read_block_all_layers(10).unwrap(), &seeds[3]);

        // Shrink back to 16 blocks and verify blocks 0..16 survive bit-exact.
        assert!(pool.shrink_to(16).unwrap());
        assert_eq!(pool.num_blocks(), 16);
        assert_eq!(&pool.read_block_all_layers(1).unwrap(), &seeds[0]);
        assert_eq!(&pool.read_block_all_layers(2).unwrap(), &seeds[1]);
        assert_eq!(&pool.read_block_all_layers(0).unwrap(), &seeds[2]);
        assert_eq!(&pool.read_block_all_layers(10).unwrap(), &seeds[3]);
    }

    #[test]
    fn fp8_ue8m0_plane_bytes_profile_and_projected_vmm_math() {
        assert_eq!(MetalDtype::Fp8E4M3Ue8m0.type_string(), "uchar");
        assert_eq!(MetalDtype::Fp8E4M3Ue8m0.size(), 1);
        assert_eq!(MetalDtype::Fp8E4M3Ue8m0.scale_bytes(), 0);
        assert_eq!(MetalDtype::Fp8E4M3Ue8m0.row_data_bytes(256), Ok(256));
        assert_eq!(MetalDtype::Fp8E4M3Ue8m0.row_scale_bytes(256), Ok(2));
        assert_eq!(MetalDtype::Fp8E4M3Ue8m0.row_data_bytes(128), Ok(128));
        assert_eq!(MetalDtype::Fp8E4M3Ue8m0.row_scale_bytes(128), Ok(1));
        assert!(MetalDtype::Fp8E4M3Ue8m0.has_scales());
        assert_eq!(MetalDtype::Fp8E4M3Ue8m0.io_dtype(), MetalDtype::BFloat16);
        assert!(MetalDtype::Fp8E4M3Ue8m0.row_data_bytes(192).is_err());
        assert!(MetalDtype::Fp8E4M3Ue8m0.row_scale_bytes(0).is_err());
        assert_eq!(bridge_dtype_code(MetalDtype::Fp8E4M3Ue8m0), Ok(5));
        assert_eq!(crate::profile::dtype_size_for(MetalDtype::Fp8E4M3Ue8m0), 1);

        // Unscaled Fp8E4M3 (Qwen4) remains untouched.
        assert_eq!(MetalDtype::Fp8E4M3.row_scale_bytes(128), Ok(0));
        assert!(!MetalDtype::Fp8E4M3.has_scales());

        // NemoChonk trunk geometry: L=16, Hkv=1, D=256, bs=32 ->
        // 2 * 16 * 1 * 32 * (256 + 2) = 264,192 B (16,512 B/layer).
        assert_eq!(
            crate::profile::bytes_per_block(1, 1, 256, 32, MetalDtype::Fp8E4M3Ue8m0).unwrap(),
            16_512
        );
        assert_eq!(
            crate::profile::bytes_per_block(16, 1, 256, 32, MetalDtype::Fp8E4M3Ue8m0).unwrap(),
            264_192
        );

        let cfg = PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 1,
            head_size: 256,
            num_layers: 16,
            gpu_memory_mb: 256,
            max_seq_len: Some(65_536),
            max_batch_size: Some(4),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 32,
            index_dimension: 128,
        };
        assert_eq!(layout.index_bytes_for(MetalDtype::Fp8E4M3Ue8m0), 4_096);
        assert_eq!(
            layout.index_scale_bytes_for(MetalDtype::Fp8E4M3Ue8m0),
            Ok(32)
        );
        assert_eq!(layout.index_scale_bytes_for(MetalDtype::Fp8E4M3), Ok(0));
        assert_eq!(
            PageLayout::default().index_scale_bytes_for(MetalDtype::Fp8E4M3Ue8m0),
            Ok(0)
        );

        #[cfg(not(target_os = "macos"))]
        {
            let pb = LayerKVPool::plane_bytes_for(
                &cfg,
                MetalDtype::Fp8E4M3Ue8m0,
                layout,
                MetalDtype::Fp8E4M3Ue8m0,
            )
            .unwrap();
            assert_eq!(pb.key, 8_192);
            assert_eq!(pb.value, 8_192);
            assert_eq!(pb.scale, 64);
            assert_eq!(pb.index, 4_096);
            assert_eq!(pb.index_scale, 32);
            assert_eq!(pb.total(), 20_640);
            assert_eq!(pb.blob(), (8_256, 12_384));
            assert_eq!(pb.blob_offset(Plane::IndexScale), 8_192 + 64 + 4_096);

            // Non-VT layout must be rejected for Fp8E4M3Ue8m0.
            assert!(
                LayerKVPool::plane_bytes_for(
                    &cfg,
                    MetalDtype::Fp8E4M3Ue8m0,
                    PageLayout::default(),
                    MetalDtype::Fp8E4M3Ue8m0,
                )
                .is_err()
            );

            // VMM projection math with gran = 2 MiB at max_blocks = 512, init = 64:
            //   K/V max = 512 * 8 KiB = 4 MiB >= 2 MiB -> VMM-rounded (64 * 8 KiB -> 2 MiB)
            //   Ks/Vs max = 512 * 64 B = 32 KiB < 2 MiB -> legacy (64 * 64 B = 4 KiB)
            //   Index max = 512 * 4 KiB = 2 MiB >= 2 MiB -> VMM-rounded (64 * 4 KiB -> 2 MiB)
            //   IndexScale max = 512 * 32 B = 16 KiB < 2 MiB -> legacy (64 * 32 B = 2 KiB)
            let gran = 2u64 << 20;
            let proj = LayerKVPool::projected_initial_resident_bytes_inner(
                &cfg,
                64,
                512,
                MetalDtype::Fp8E4M3Ue8m0,
                layout,
                MetalDtype::Fp8E4M3Ue8m0,
                true,
                gran,
            )
            .unwrap();
            assert_eq!(proj, 16 * (gran + gran + 2 * (64 * 64) + gran + 64 * 32));
        }

        #[cfg(target_os = "macos")]
        {
            assert!(
                LayerKVPool::plane_bytes_for(
                    &cfg,
                    MetalDtype::Fp8E4M3Ue8m0,
                    layout,
                    MetalDtype::BFloat16,
                )
                .is_err()
            );
            assert!(LayerKVPool::check_index_dtype(MetalDtype::Fp8E4M3Ue8m0).is_err());
        }
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn cuda_fp8_ue8m0_six_plane_pool_lifecycle_and_roundtrip() {
        let _guard = cuda_test_guard();
        if !cuda() {
            eprintln!(
                "skipping cuda_fp8_ue8m0_six_plane_pool_lifecycle_and_roundtrip: CUDA unavailable"
            );
            return;
        }
        let cfg = PagedAttentionConfig {
            block_size: 32,
            num_kv_heads: 1,
            head_size: 256,
            num_layers: 16,
            gpu_memory_mb: 256,
            max_seq_len: Some(65_536),
            max_batch_size: Some(4),
        };
        let layout = PageLayout {
            values_token_major: true,
            keys_token_major: false,
            index_rows: 32,
            index_dimension: 128,
        };
        let init_blocks = 8u32;
        let max_blocks = 512u32;
        let projected = LayerKVPool::projected_initial_resident_bytes_with_index_dtype(
            &cfg,
            init_blocks,
            max_blocks,
            MetalDtype::Fp8E4M3Ue8m0,
            layout,
            MetalDtype::Fp8E4M3Ue8m0,
        )
        .unwrap();
        let pool = LayerKVPool::new_with_index_dtype(
            cfg.clone(),
            init_blocks,
            max_blocks,
            MetalDtype::Fp8E4M3Ue8m0,
            layout,
            MetalDtype::Fp8E4M3Ue8m0,
        )
        .unwrap();

        assert_eq!(pool.cache_dtype(), MetalDtype::Fp8E4M3Ue8m0);
        assert_eq!(pool.index_dtype(), MetalDtype::Fp8E4M3Ue8m0);
        assert_eq!(pool.bytes_per_block().unwrap(), 16 * 20_640);
        assert_eq!(pool.block_blob_bytes().unwrap(), (8_256, 12_384));
        assert_eq!(
            pool.resident_bytes(),
            projected,
            "projected_initial_resident_bytes_with_index_dtype must match live 6-plane FP8 UE8M0 pool 1-to-1"
        );

        // Verify all 6 plane shapes and UINT8 (5) dtype codes.
        for layer in [0u32, 15u32] {
            assert_eq!(
                shape_and_code(pool.key_cache_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 1, 32, 256], 5)
            );
            assert_eq!(
                shape_and_code(pool.value_cache_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 1, 32, 256], 5)
            );
            assert_eq!(
                shape_and_code(pool.key_scale_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 1, 32, 2], 5)
            );
            assert_eq!(
                shape_and_code(pool.value_scale_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 1, 32, 2], 5)
            );
            assert_eq!(
                shape_and_code(pool.index_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 32, 128], 5)
            );
            assert_eq!(
                shape_and_code(pool.index_scale_array_raw(layer).unwrap()),
                (vec![init_blocks as i64, 32, 1], 5)
            );
        }

        // Write distinct bytes across all 6 planes for blocks 0..8 and verify round-trip.
        let (k_len, v_len) = pool.block_blob_bytes().unwrap();
        let seeds: Vec<_> = (0..init_blocks as usize)
            .map(|b| distinct_block(b, 16, k_len as usize, v_len as usize))
            .collect();
        let uploads: Vec<BlockUpload<'_>> = seeds
            .iter()
            .enumerate()
            .map(|(b, p)| upload(b as u32, p))
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();

        let stride = 16 * (k_len + v_len) as usize;
        let mut flat = vec![0u8; stride];
        for (b, seed) in seeds.iter().enumerate() {
            pool.read_block_all_layers_into(b as u32, &mut flat)
                .unwrap();
            let mut off = 0usize;
            for (k_exp, v_exp) in seed {
                assert_eq!(&flat[off..off + k_exp.len()], k_exp.as_slice());
                off += k_exp.len();
                assert_eq!(&flat[off..off + v_exp.len()], v_exp.as_slice());
                off += v_exp.len();
            }
            assert_eq!(off, stride);
        }

        // Grow to 32 blocks: verify seeded blocks survive bit-exact and tail is zeroed.
        assert!(pool.grow_to(32).unwrap());
        assert_eq!(pool.num_blocks(), 32);
        for (b, seed) in seeds.iter().enumerate() {
            assert_eq!(&pool.read_block_all_layers(b as u32).unwrap(), seed);
        }
        assert!(all_zero_pool(&pool, 8..32));

        // Move blocks with a 3-cycle (0->1, 1->2, 2->0) + direct move (3->10).
        pool.move_blocks(&[(0, 1), (1, 2), (2, 0), (3, 10)])
            .unwrap();
        assert_eq!(&pool.read_block_all_layers(1).unwrap(), &seeds[0]);
        assert_eq!(&pool.read_block_all_layers(2).unwrap(), &seeds[1]);
        assert_eq!(&pool.read_block_all_layers(0).unwrap(), &seeds[2]);
        assert_eq!(&pool.read_block_all_layers(10).unwrap(), &seeds[3]);

        // Shrink back to 16 blocks and verify blocks 0..16 survive bit-exact across all 6 planes.
        assert!(pool.shrink_to(16).unwrap());
        assert_eq!(pool.num_blocks(), 16);
        assert_eq!(&pool.read_block_all_layers(1).unwrap(), &seeds[0]);
        assert_eq!(&pool.read_block_all_layers(2).unwrap(), &seeds[1]);
        assert_eq!(&pool.read_block_all_layers(0).unwrap(), &seeds[2]);
        assert_eq!(&pool.read_block_all_layers(10).unwrap(), &seeds[3]);
    }
}
