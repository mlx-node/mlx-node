//! In-memory GGUF import: the file is read in aligned windows into a small
//! ring of staging buffers, and every band of rows is repacked (GPU kernels,
//! or the pure-Rust CPU fallback) straight into the final weight buffers. The
//! resulting map equals `load_gguf_tensors` with the plan's Tiled64 tensors
//! permuted like `tile_kquant_weights_for_disk`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use napi::{Error, Result};

use crate::array::alloc::{DstPtrs, OutLayout, SendPtr};
use crate::array::{DType, MxArray, clear_cache, synchronize};
use crate::stream::{DeviceType, Stream};
#[cfg(any(test, feature = "test-hooks"))]
use crate::utils::gguf::NativeGgufFamily;
use crate::utils::gguf::{
    GgufFile, GgufLoadOptions, GgufTensorInfo, GgufTensorType, convert_tensor_dtype,
    extract_clef_head_assets, fixup_gemma4_mmproj_layout, fixup_gemma4v_mmproj_layout,
    fixup_qwen35_linear_attn, fixup_qwen35_moe_shared_expert_gate, fixup_shapes,
    gguf_name_to_hf_for_metadata, is_gather_only_mxfp8, is_inkling2_mmproj_gguf, load_gguf_tensor,
    remap_keys,
};
use crate::utils::gguf_cpu_repack::{
    copy_dense_band_into, cpu_kquant_band_into, decode_affine_band_into,
};
use crate::utils::gguf_gpu::{
    CudaDeviceBudget, GpuRepackKind, RepackDst, band_offset_rule, gpu_kind_for,
    gpu_repack_available, gpu_repack_band,
};
use crate::utils::gguf_plan::{ImportOptions, ImportPlan};
use crate::utils::gguf_read::{
    ALIGN, CHUNK_BYTES, PageCacheMode, READ_THREADS, ReadAt, Reader, SLOT_BYTES, SLOTS, Window,
    log_load_start, maybe_log_slow_disk, plan_reads, sampled_resident_fraction, set_nocache,
};
use crate::utils::gguf_source::{GgufFileHandle, GgufFileIdentity, GgufIdentity, GgufSourceSet};
use crate::utils::host::physical_memory;

pub const CPU_THREADS: usize = 8;
/// Staged source bytes the CPU fallback may have queued or running.
pub const CPU_INFLIGHT_BYTES: usize = 256 << 20;
/// Source bytes of one CPU job.
pub const CPU_BAND_BYTES: usize = 2 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepackBackend {
    Auto,
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    CpuOnly,
}

#[derive(Clone, Debug, Default)]
pub struct LoadStats {
    /// Bytes read from the file (whole aligned windows).
    pub bytes: u64,
    /// Time the model thread spent waiting on reads.
    pub read_secs: f64,
    pub preload_secs: f64,
    pub nocache: bool,
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub resident: Option<f64>,
    pub gpu_tensors: usize,
    pub cpu_tensors: usize,
}

pub struct RawTensors {
    pub map: HashMap<String, MxArray>,
    /// `(gguf name, shards, rows per shard)` for the plan's `ple_shard`.
    pub ple_shards: Option<(String, Vec<MxArray>, usize)>,
    pub stats: LoadStats,
}

#[derive(Clone, Debug)]
pub struct ReadConfig {
    pub slot_bytes: usize,
    pub slots: usize,
    pub read_threads: usize,
    pub chunk_bytes: usize,
    pub cpu_threads: usize,
    pub cpu_inflight_bytes: usize,
    pub cpu_band_bytes: usize,
}

impl Default for ReadConfig {
    fn default() -> Self {
        Self {
            slot_bytes: SLOT_BYTES,
            slots: SLOTS,
            read_threads: READ_THREADS,
            chunk_bytes: CHUNK_BYTES,
            cpu_threads: CPU_THREADS,
            cpu_inflight_bytes: CPU_INFLIGHT_BYTES,
            cpu_band_bytes: CPU_BAND_BYTES,
        }
    }
}

/// What a test can observe of one import.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportEvent {
    /// The read of window `w` was issued into its slot.
    Submitted(usize),
    /// Window `w`'s GPU work and CPU jobs finished; its slot may be refilled.
    Completed(usize),
    Stopped,
    ReadersIdle,
    CpuJoined,
    GpuSynced,
    Freed,
    CacheCleared,
}

/// Test hooks and counters of one import; `Default` observes nothing.
#[derive(Default)]
pub struct ImportProbe {
    pub record: bool,
    pub events: Mutex<Vec<ImportEvent>>,
    /// Set right before the staging and destination buffers are released.
    pub freed: AtomicBool,
    pub max_alloc_bytes: AtomicUsize,
    pub max_cpu_inflight: AtomicUsize,
    pub gpu_error_at_window: Option<usize>,
    pub panic_at_window: Option<usize>,
    /// `(tensor name, byte offset in the tensor, bit)` flipped in the staged
    /// bytes after the read, before any repack.
    pub flip: Option<(String, usize, u8)>,
    /// The planes the import also writes from the staged bands.
    pub planes: Option<crate::utils::gguf_planes::PlanesPlan>,
    /// Armed: the next Tiled64 GPU band of 128 rows or more is written 64
    /// rows down, its last 64 rows dropped.
    #[cfg(any(test, feature = "test-hooks"))]
    pub band_shift: AtomicBool,
}

impl ImportProbe {
    fn event(&self, e: ImportEvent) {
        if self.record {
            self.events
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(e);
        }
    }

    fn alloc(&self, bytes: usize) {
        self.max_alloc_bytes.fetch_max(bytes, Ordering::Relaxed);
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn shifted(&self, layout: OutLayout, row0: usize, rows: usize) -> (usize, usize) {
        if layout == OutLayout::Tiled64
            && rows >= 128
            && self.band_shift.swap(false, Ordering::Relaxed)
        {
            (row0 + 64, rows - 64)
        } else {
            (row0, rows)
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Route {
    Gpu(GpuRepackKind, OutLayout),
    CpuKQuant(OutLayout),
    CpuAffine,
    Dense(DType),
    Ple(DType, usize),
    /// Rare types with no band repacker: the tensor's bytes are gathered and
    /// handed to `load_gguf_tensor` on the model thread.
    Whole,
}

impl Route {
    pub fn row_multiple(self) -> usize {
        match self {
            Route::Gpu(_, OutLayout::Tiled64) | Route::CpuKQuant(OutLayout::Tiled64) => 64,
            _ => 1,
        }
    }
}

fn dense_dtype(t: GgufTensorType) -> Option<DType> {
    match t {
        GgufTensorType::F32 => Some(DType::Float32),
        GgufTensorType::F16 => Some(DType::Float16),
        GgufTensorType::BF16 => Some(DType::BFloat16),
        _ => None,
    }
}

pub fn route_for(t: &GgufTensorInfo, plan: &ImportPlan, gpu: bool) -> Result<Route> {
    let ty = t.tensor_type;
    if is_gather_only_mxfp8(t) {
        // Refused at planning: DeepSeek-V4.1's 202 GB engram table is gather-only
        // and must never be allocated or imported whole.
        return Err(Error::from_reason(format!(
            "MXFP8 tensor '{}' is gather-only and cannot be imported",
            t.name
        )));
    }
    if let Some((name, rows)) = &plan.ple_shard
        && *name == t.name
    {
        let dtype = dense_dtype(ty).filter(|_| t.dims.len() == 2 && *rows > 0);
        return dtype.map(|d| Route::Ple(d, *rows)).ok_or_else(|| {
            Error::from_reason(format!(
                "GGUF tensor '{}' ({}, dims {:?}) cannot be loaded as row shards",
                t.name,
                ty.name(),
                t.dims
            ))
        });
    }
    let tiled = plan.tiled_gguf_names.contains(&t.name);
    if ty.k_quant_format().is_some() && plan.import_k_quants {
        let layout = if tiled {
            OutLayout::Tiled64
        } else {
            OutLayout::RowMajor
        };
        return Ok(match gpu_kind_for(ty).filter(|_| gpu) {
            Some(kind) => Route::Gpu(kind, layout),
            None => Route::CpuKQuant(layout),
        });
    }
    if tiled {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' of type {} is planned Tiled64 but is not an imported K-quant",
            t.name,
            ty.name()
        )));
    }
    if let Some(kind) = gpu_kind_for(ty).filter(|_| gpu) {
        return Ok(Route::Gpu(kind, OutLayout::RowMajor));
    }
    Ok(match ty {
        GgufTensorType::Q4_0
        | GgufTensorType::Q4_1
        | GgufTensorType::Q5_0
        | GgufTensorType::Q5_1
        | GgufTensorType::Q8_0
        | GgufTensorType::MXFP4
        | GgufTensorType::MXFP8
        | GgufTensorType::NVFP4 => Route::CpuAffine,
        _ => match dense_dtype(ty) {
            Some(d) => Route::Dense(d),
            None => Route::Whole,
        },
    })
}

/// A tensor's destination while its bands arrive.
pub enum Dst {
    Empty,
    Consumed,
    GpuRepack {
        dst: Option<RepackDst>,
        k: usize,
    },
    Repack {
        dst: Option<RepackDst>,
        ptrs: DstPtrs,
    },
    Dense {
        array: MxArray,
        ptr: SendPtr<u8>,
    },
    Ple {
        shards: Vec<(MxArray, SendPtr<u8>)>,
        rows_per_shard: usize,
    },
    Whole(Vec<u8>),
    Done(Vec<(String, MxArray)>),
}

struct TensorState {
    route: Route,
    bands_left: usize,
    dst: Dst,
}

/// Owns the staging ring and every destination buffer of one file's import.
/// Declared before the reader / CPU worker scope, so on any exit (error,
/// panic, success) it drops only after the scope has stopped the readers,
/// waited for their issued reads and joined the CPU jobs ([`Quiesce`]); it
/// then waits for the GPU stream before releasing anything.
struct ImportGuard<'p> {
    slots: Vec<(MxArray, SendPtr<u8>)>,
    states: Vec<TensorState>,
    gpu: bool,
    consuming: bool,
    probe: &'p ImportProbe,
    planes: Option<crate::utils::gguf_planes::PlanesWriter>,
}

impl Drop for ImportGuard<'_> {
    fn drop(&mut self) {
        if self.gpu {
            Stream::default(DeviceType::Gpu).synchronize();
        } else if self.consuming {
            // Consumers use the default device even when source repacking
            // ran entirely on the CPU (including CPU-only builds).
            synchronize();
        }
        self.probe.event(ImportEvent::GpuSynced);
        self.probe.freed.store(true, Ordering::Release);
        self.slots.clear();
        self.states.clear();
        self.planes.take();
        self.probe.event(ImportEvent::Freed);
        clear_cache();
        self.probe.event(ImportEvent::CacheCleared);
    }
}

/// First local of the scope, so it drops before the scope's threads are
/// joined: stop the readers, wait for every issued read, join the CPU jobs.
struct Quiesce<'a, 's> {
    reader: &'a Reader<'s>,
    pool: &'a CpuPool,
    probe: &'a ImportProbe,
}

impl Drop for Quiesce<'_, '_> {
    fn drop(&mut self) {
        self.reader.stop();
        self.probe.event(ImportEvent::Stopped);
        self.reader.wait_all_issued();
        self.probe.event(ImportEvent::ReadersIdle);
        self.pool.stop_and_join();
        self.probe.event(ImportEvent::CpuJoined);
    }
}

enum CpuWork {
    KQuant {
        info: GgufTensorInfo,
        src: SendPtr<u8>,
        len: usize,
        row0: usize,
        rows: usize,
        dst: DstPtrs,
    },
    Affine {
        ty: GgufTensorType,
        src: SendPtr<u8>,
        len: usize,
        row0: usize,
        rows: usize,
        dst: DstPtrs,
    },
    Copy {
        src: SendPtr<u8>,
        len: usize,
        dst: SendPtr<u8>,
        dst_off: usize,
    },
}

impl CpuWork {
    fn run(&self) -> Result<()> {
        // SAFETY (all arms): `src..src+len` lies in a staging slot whose read
        // finished before the job was queued and which is not refilled or
        // freed before the job's window completes or the pool is joined;
        // the destination rows are this job's alone.
        match self {
            CpuWork::KQuant {
                info,
                src,
                len,
                row0,
                rows,
                dst,
            } => {
                let blocks = unsafe { std::slice::from_raw_parts(src.0, *len) };
                cpu_kquant_band_into(info, blocks, *row0, *rows, dst)
            }
            CpuWork::Affine {
                ty,
                src,
                len,
                row0,
                rows,
                dst,
            } => {
                let blocks = unsafe { std::slice::from_raw_parts(src.0, *len) };
                decode_affine_band_into(*ty, blocks, *row0, *rows, dst.k, dst)
            }
            CpuWork::Copy {
                src,
                len,
                dst,
                dst_off,
            } => {
                let bytes = unsafe { std::slice::from_raw_parts(src.0, *len) };
                unsafe { copy_dense_band_into(bytes, *dst, *dst_off) };
                Ok(())
            }
        }
    }
}

struct CpuJob {
    window: usize,
    bytes: usize,
    work: CpuWork,
}

#[derive(Default)]
struct PoolState {
    queue: VecDeque<CpuJob>,
    pending: HashMap<usize, usize>,
    inflight: usize,
    running: usize,
    closed: bool,
    error: Option<String>,
}

struct PoolShared {
    state: Mutex<PoolState>,
    changed: Condvar,
}

impl PoolShared {
    fn lock(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'g>(&self, g: MutexGuard<'g, PoolState>) -> MutexGuard<'g, PoolState> {
        self.changed.wait(g).unwrap_or_else(PoisonError::into_inner)
    }
}

/// CPU fallback workers in the caller's thread scope. Jobs never call MLX.
pub struct CpuPool {
    shared: Arc<PoolShared>,
    cap: usize,
}

#[cfg(any(test, feature = "test-hooks"))]
std::thread_local! {
    static CPU_POOL_SPAWN_FAILURE_AT: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
pub fn set_cpu_pool_spawn_failure_at(at: Option<usize>) {
    CPU_POOL_SPAWN_FAILURE_AT.with(|failure| failure.set(at));
}

impl CpuPool {
    pub fn start<'s>(scope: &'s std::thread::Scope<'s, '_>, threads: usize, cap: usize) -> Self {
        // Keep the owner live during startup so a spawn panic closes earlier workers.
        let pool = Self {
            shared: Arc::new(PoolShared {
                state: Mutex::new(PoolState::default()),
                changed: Condvar::new(),
            }),
            cap: cap.max(1),
        };
        for _index in 0..threads.max(1) {
            let shared = Arc::clone(&pool.shared);
            #[cfg(any(test, feature = "test-hooks"))]
            if CPU_POOL_SPAWN_FAILURE_AT.with(|failure| failure.get()) == Some(_index) {
                panic!("injected CpuPool spawn failure");
            }
            scope.spawn(move || cpu_worker(&shared));
        }
        pool
    }

    fn error(state: &PoolState) -> Result<()> {
        match &state.error {
            Some(e) => Err(Error::from_reason(e.clone())),
            None => Ok(()),
        }
    }

    /// Queue `job`, first waiting until the in-flight source bytes leave room
    /// for it. Returns the in-flight bytes after queueing.
    fn submit(&self, job: CpuJob) -> Result<usize> {
        let mut state = self.shared.lock();
        while state.error.is_none() && state.inflight > 0 && state.inflight + job.bytes > self.cap {
            state = self.shared.wait(state);
        }
        Self::error(&state)?;
        state.inflight += job.bytes;
        *state.pending.entry(job.window).or_default() += 1;
        state.queue.push_back(job);
        let inflight = state.inflight;
        drop(state);
        self.shared.changed.notify_all();
        Ok(inflight)
    }

    fn wait_window(&self, window: usize) -> Result<()> {
        let mut state = self.shared.lock();
        while state.pending.get(&window).is_some_and(|&n| n > 0) {
            state = self.shared.wait(state);
        }
        state.pending.remove(&window);
        Self::error(&state)
    }

    /// Drop every queued job and wait for the running ones.
    fn stop_and_join(&self) {
        let mut state = self.shared.lock();
        while let Some(job) = state.queue.pop_front() {
            state.inflight -= job.bytes;
            if let Some(n) = state.pending.get_mut(&job.window) {
                *n -= 1;
            }
        }
        while state.running > 0 {
            state = self.shared.wait(state);
        }
        drop(state);
        self.shared.changed.notify_all();
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.stop_and_join();
        self.shared.lock().closed = true;
        self.shared.changed.notify_all();
    }
}

fn cpu_worker(shared: &PoolShared) {
    loop {
        let job = {
            let mut state = shared.lock();
            loop {
                if let Some(job) = state.queue.pop_front() {
                    state.running += 1;
                    break job;
                }
                if state.closed {
                    return;
                }
                state = shared.wait(state);
            }
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.work.run()))
            .unwrap_or_else(|_| Err(Error::from_reason("GGUF CPU repack job panicked")));
        let mut state = shared.lock();
        state.running -= 1;
        state.inflight -= job.bytes;
        if let Some(n) = state.pending.get_mut(&job.window) {
            *n -= 1;
        }
        if let Err(e) = result
            && state.error.is_none()
        {
            state.error = Some(e.reason.clone());
        }
        drop(state);
        shared.changed.notify_all();
    }
}

/// A `Read + Seek` view of one tensor's gathered bytes at the absolute file
/// offset `base`, for `load_gguf_tensor`.
struct OffsetReader<'a> {
    base: u64,
    buf: &'a [u8],
    pos: usize,
}

impl Read for OffsetReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let rest = self.buf.get(self.pos..).unwrap_or_default();
        let n = rest.len().min(out.len());
        out[..n].copy_from_slice(&rest[..n]);
        self.pos += n;
        Ok(n)
    }
}

impl Seek for OffsetReader<'_> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let abs = match pos {
            SeekFrom::Start(x) => Some(x),
            SeekFrom::Current(d) => (self.base + self.pos as u64).checked_add_signed(d),
            SeekFrom::End(d) => (self.base + self.buf.len() as u64).checked_add_signed(d),
        };
        let rel = abs
            .and_then(|a| a.checked_sub(self.base))
            .and_then(|r| usize::try_from(r).ok())
            .ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "seek outside the gathered tensor",
                )
            })?;
        self.pos = rel;
        Ok(self.base + rel as u64)
    }
}

pub fn alloc_dst(
    t: &GgufTensorInfo,
    route: Route,
    probe: &ImportProbe,
    budget: &CudaDeviceBudget,
) -> Result<Dst> {
    Ok(match route {
        Route::Gpu(kind, layout) => {
            let (dst, meta) = RepackDst::alloc_gpu_for_kind_with_budget(t, kind, layout, budget)?;
            for a in std::iter::once(&dst.weight)
                .chain(dst.scales.as_ref())
                .chain(dst.biases.as_ref())
            {
                probe.alloc(a.nbytes());
            }
            Dst::GpuRepack {
                dst: Some(dst),
                k: meta.k,
            }
        }
        Route::CpuKQuant(layout) => {
            let (dst, ptrs) = RepackDst::alloc(t, layout)?;
            for a in std::iter::once(&dst.weight)
                .chain(dst.scales.as_ref())
                .chain(dst.biases.as_ref())
            {
                probe.alloc(a.nbytes());
            }
            Dst::Repack {
                dst: Some(dst),
                ptrs,
            }
        }
        Route::CpuAffine => {
            if t.tensor_type == GgufTensorType::MXFP8 {
                let block = t.tensor_type.block_size();
                let shape = t.mlx_shape();
                let k = shape.last().copied().unwrap_or(0);
                if k <= 0 || !(k as usize).is_multiple_of(block) {
                    return Err(Error::from_reason(format!(
                        "GGUF tensor '{}' has last dimension {k}; expected a positive multiple of {block}",
                        t.name
                    )));
                }
                let k = k as usize;
                let rows = usize::try_from(t.num_elements()?).map_err(|_| {
                    Error::from_reason(format!(
                        "GGUF tensor '{}' element count exceeds usize",
                        t.name
                    ))
                })? / k;
                let blocks = k / block;
                let mut w_shape = shape.clone();
                if let Some(last) = w_shape.last_mut() {
                    *last = (blocks * 8) as i64;
                }
                let mut s_shape = shape;
                if let Some(last) = s_shape.last_mut() {
                    *last = blocks as i64;
                }
                let (weight, weight_ptr, w_bytes) = MxArray::alloc_uninit(&w_shape, DType::Uint32)?;
                let (scales, scales_ptr, s_bytes) = MxArray::alloc_uninit(&s_shape, DType::Uint8)?;
                probe.alloc(w_bytes);
                probe.alloc(s_bytes);
                let dst = RepackDst {
                    weight,
                    scales: Some(scales),
                    biases: None,
                };
                let ptrs = DstPtrs {
                    weight: weight_ptr,
                    scales: Some(scales_ptr),
                    biases: None,
                    rows,
                    k,
                    layout: OutLayout::RowMajor,
                };
                Dst::Repack {
                    dst: Some(dst),
                    ptrs,
                }
            } else {
                alloc_dst(t, Route::CpuKQuant(OutLayout::RowMajor), probe, budget)?
            }
        }
        Route::Dense(dtype) => {
            let (array, ptr, bytes) = MxArray::alloc_uninit(&t.mlx_shape(), dtype)?;
            probe.alloc(bytes);
            Dst::Dense { array, ptr }
        }
        Route::Ple(dtype, rows_per_shard) => {
            let shape = t.mlx_shape();
            let (rows, cols) = (shape[0], shape[1]);
            let mut shards = Vec::new();
            let mut row0 = 0i64;
            while row0 < rows {
                let n = (rows - row0).min(rows_per_shard as i64);
                let (array, ptr, bytes) = MxArray::alloc_uninit(&[n, cols], dtype)?;
                probe.alloc(bytes);
                shards.push((array, ptr));
                row0 += n;
            }
            Dst::Ple {
                shards,
                rows_per_shard,
            }
        }
        Route::Whole => {
            let n = usize::try_from(t.data_size()?).map_err(|_| {
                Error::from_reason(format!("GGUF tensor '{}' does not fit in memory", t.name))
            })?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(n).map_err(|e| {
                Error::from_reason(format!(
                    "Failed to allocate {n} bytes for GGUF tensor '{}': {e}",
                    t.name
                ))
            })?;
            buf.resize(n, 0);
            Dst::Whole(buf)
        }
    })
}

pub fn collect_tensor(
    t: &GgufTensorInfo,
    dst: Dst,
    map: &mut HashMap<String, MxArray>,
    ple_shards: &mut Option<(String, Vec<MxArray>, usize)>,
) -> Result<()> {
    match dst {
        Dst::GpuRepack { dst: Some(dst), .. } | Dst::Repack { dst: Some(dst), .. } => {
            let prefix = t.name.strip_suffix(".weight").unwrap_or(&t.name);
            let RepackDst {
                weight,
                scales,
                biases,
            } = dst;
            map.insert(t.name.clone(), weight);
            if let Some(s) = scales {
                map.insert(format!("{prefix}.scales"), s);
            }
            if let Some(b) = biases {
                map.insert(format!("{prefix}.biases"), b);
            }
        }
        Dst::Dense { array, .. } => {
            map.insert(t.name.clone(), array);
        }
        Dst::Ple {
            shards,
            rows_per_shard,
        } => {
            *ple_shards = Some((
                t.name.clone(),
                shards.into_iter().map(|(a, _)| a).collect(),
                rows_per_shard,
            ));
        }
        Dst::Done(arrays) => map.extend(arrays),
        Dst::Consumed => {}
        Dst::Empty
        | Dst::Whole(_)
        | Dst::GpuRepack { dst: None, .. }
        | Dst::Repack { dst: None, .. } => {
            return Err(Error::from_reason(format!(
                "GGUF tensor '{}' was not fully read",
                t.name
            )));
        }
    }
    Ok(())
}

pub type TensorConsumer<'a> = dyn FnMut(HashMap<String, MxArray>) -> Result<()> + 'a;
pub type ClefTensorConsumer<'a> =
    dyn FnMut(HashMap<String, MxArray>, &CudaDeviceBudget) -> Result<()> + 'a;

/// Groups become available only after their last window's GPU and CPU work
/// completes. Moving their destinations out lets subsequent reads reuse the
/// source buffers after the model-specific consumer has finished with them.
pub struct ConsumeGroups<'a> {
    pub groups: Vec<Vec<usize>>,
    pub ready: Vec<Vec<usize>>,
    pub consume: &'a mut TensorConsumer<'a>,
}

impl ConsumeGroups<'_> {
    fn plan(&mut self, windows: &[Window], tensors: usize) -> Result<()> {
        let mut last = vec![0; tensors];
        for (w, window) in windows.iter().enumerate() {
            for band in &window.bands {
                last[band.tensor] = w;
            }
        }
        self.ready = vec![Vec::new(); windows.len()];
        let mut seen = HashSet::new();
        for (group, indices) in self.groups.iter().enumerate() {
            let mut end = 0;
            for &i in indices {
                if i >= tensors || !seen.insert(i) {
                    return Err(Error::from_reason("invalid GGUF consumer group"));
                }
                end = end.max(last[i]);
            }
            if !indices.is_empty() {
                self.ready[end].push(group);
            }
        }
        Ok(())
    }

    fn complete(&mut self, w: usize, header: &GgufFile, states: &mut [TensorState]) -> Result<()> {
        for group in std::mem::take(&mut self.ready[w]) {
            let mut map = HashMap::new();
            let mut ple = None;
            for &i in &self.groups[group] {
                if states[i].bands_left != 0 {
                    return Err(Error::from_reason(
                        "GGUF consumer received an incomplete tensor",
                    ));
                }
                let dst = std::mem::replace(&mut states[i].dst, Dst::Consumed);
                collect_tensor(&header.tensors[i], dst, &mut map, &mut ple)?;
            }
            if ple.is_some() {
                return Err(Error::from_reason(
                    "GGUF consumer cannot take row-sharded tensors",
                ));
            }
            (self.consume)(map)?;
        }
        Ok(())
    }
}

/// Read every tensor of `h` into its final arrays (model thread only).
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
pub fn read_gguf_tensors(
    h: &GgufFileHandle,
    plan: &ImportPlan,
    backend: RepackBackend,
    mode: PageCacheMode,
) -> Result<RawTensors> {
    read_gguf_tensors_with(
        &h.file,
        h,
        plan,
        backend,
        mode,
        &ReadConfig::default(),
        &ImportProbe::default(),
    )
}

/// [`read_gguf_tensors`] reading through `src` (the handle's file, or a test
/// double over it) with explicit ring / pool sizes.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
pub fn read_gguf_tensors_with(
    src: &dyn ReadAt,
    h: &GgufFileHandle,
    plan: &ImportPlan,
    backend: RepackBackend,
    mode: PageCacheMode,
    cfg: &ReadConfig,
    probe: &ImportProbe,
) -> Result<RawTensors> {
    let budget = CudaDeviceBudget::for_current_device();
    read_gguf_tensors_consuming(src, h, plan, backend, mode, cfg, probe, None, &budget)
}

pub fn read_gguf_tensors_consuming(
    src: &dyn ReadAt,
    h: &GgufFileHandle,
    plan: &ImportPlan,
    backend: RepackBackend,
    mode: PageCacheMode,
    cfg: &ReadConfig,
    probe: &ImportProbe,
    mut consumer: Option<&mut ConsumeGroups<'_>>,
    budget: &CudaDeviceBudget,
) -> Result<RawTensors> {
    let started = Instant::now();
    let header: &GgufFile = &h.header;
    let gpu = backend == RepackBackend::Auto && gpu_repack_available();
    let mut routes = header
        .tensors
        .iter()
        .map(|t| route_for(t, plan, gpu))
        .collect::<Result<Vec<_>>>()?;
    let windows = plan_reads(header, h.len, cfg.slot_bytes, &|i| routes[i].row_multiple())?;

    let mut bands = vec![0usize; header.tensors.len()];
    let mut tensor_last_window = vec![0usize; header.tensors.len()];
    for (w, window) in windows.iter().enumerate() {
        for b in &window.bands {
            bands[b.tensor] += 1;
            tensor_last_window[b.tensor] = w;
            if let Route::Gpu(kind, layout) = routes[b.tensor]
                && !b.src_off.is_multiple_of(band_offset_rule(kind))
            {
                routes[b.tensor] = if kind.is_kquant() {
                    Route::CpuKQuant(layout)
                } else {
                    Route::CpuAffine
                };
            }
        }
    }
    if let Some(i) = bands.iter().position(|&n| n == 0) {
        return Err(Error::from_reason(format!(
            "GGUF tensor '{}' has no data to read",
            header.tensors[i].name
        )));
    }
    let mut last_window = vec![Vec::new(); windows.len()];
    for (i, (&route, &w)) in routes.iter().zip(&tensor_last_window).enumerate() {
        if matches!(route, Route::CpuKQuant(_) | Route::CpuAffine) {
            last_window[w].push(i);
        }
    }
    if let Some(consumer) = consumer.as_mut() {
        consumer.plan(&windows, header.tensors.len())?;
    }

    let gpu_tensors = routes
        .iter()
        .filter(|r| matches!(r, Route::Gpu(..)))
        .count();
    let stats_base = LoadStats {
        bytes: windows.iter().map(|w| w.len as u64).sum(),
        gpu_tensors,
        cpu_tensors: routes.len() - gpu_tensors,
        ..LoadStats::default()
    };

    let mut guard = ImportGuard {
        slots: Vec::new(),
        states: routes
            .iter()
            .zip(&bands)
            .map(|(&route, &bands_left)| TensorState {
                route,
                bands_left,
                dst: Dst::Empty,
            })
            .collect(),
        gpu: gpu_tensors > 0,
        consuming: consumer.is_some(),
        probe,
        planes: match &probe.planes {
            Some(_) if consumer.is_some() => {
                return Err(Error::from_reason("a consuming import writes no planes"));
            }
            Some(plan) => Some(crate::utils::gguf_planes::PlanesWriter::new(
                header,
                plan,
                |i| routes[i].row_multiple() == 64,
                &bands,
            )?),
            None => None,
        },
    };
    let slot_len = windows.iter().map(|w| w.len).max().unwrap_or(0);
    for _ in 0..cfg.slots.max(1).min(windows.len()) {
        let (array, ptr, bytes) = MxArray::alloc_uninit(&[slot_len as i64], DType::Uint8)?;
        probe.alloc(bytes);
        guard.slots.push((array, ptr));
    }

    let mut nocache = mode.nocache(stats_base.bytes, physical_memory());
    if nocache
        && guard
            .slots
            .iter()
            .any(|(_, p)| !(p.0 as usize).is_multiple_of(ALIGN as usize))
    {
        tracing::warn!(
            "GGUF '{}': staging buffers are not {ALIGN}-byte aligned; reading through the page cache",
            h.path.display()
        );
        nocache = false;
    }
    if nocache && let Err(e) = set_nocache(&h.file) {
        tracing::warn!(
            "GGUF '{}': cannot bypass the page cache ({e}); reading through it",
            h.path.display()
        );
        nocache = false;
    }
    let resident = sampled_resident_fraction(&h.file, h.len);
    log_load_start(&h.path, stats_base.bytes, nocache, resident);

    let timing = std::thread::scope(|scope| {
        let reader = Reader::start(scope, src, &h.path, cfg.read_threads, cfg.chunk_bytes);
        let pool = CpuPool::start(scope, cfg.cpu_threads, cfg.cpu_inflight_bytes);
        let _quiesce = Quiesce {
            reader: &reader,
            pool: &pool,
            probe,
        };
        let mut run = Run {
            reader: &reader,
            pool: &pool,
            guard: &mut guard,
            windows: &windows,
            last_window: &last_window,
            header,
            plan,
            cfg,
            probe,
            budget,
        };
        run.all(consumer)
    })?;

    let mut map = HashMap::new();
    let mut ple_shards = None;
    for (t, state) in header.tensors.iter().zip(std::mem::take(&mut guard.states)) {
        collect_tensor(t, state.dst, &mut map, &mut ple_shards)?;
    }
    if let Some(writer) = guard.planes.take() {
        map.extend(writer.finish()?);
    }
    drop(guard);
    if let Some(secs) = timing.first_gib_secs {
        maybe_log_slow_disk(&h.path, stats_base.bytes, secs);
    }
    Ok(RawTensors {
        map,
        ple_shards,
        stats: LoadStats {
            read_secs: timing.read_secs,
            preload_secs: started.elapsed().as_secs_f64(),
            nocache,
            #[cfg(any(test, feature = "test-hooks"))]
            resident,
            ..stats_base
        },
    })
}

struct Timing {
    read_secs: f64,
    first_gib_secs: Option<f64>,
}

struct Run<'r, 's, 'p> {
    reader: &'r Reader<'s>,
    pool: &'r CpuPool,
    guard: &'r mut ImportGuard<'p>,
    windows: &'r [Window],
    last_window: &'r [Vec<usize>],
    header: &'r GgufFile,
    plan: &'r ImportPlan,
    cfg: &'r ReadConfig,
    probe: &'r ImportProbe,
    budget: &'r CudaDeviceBudget,
}

impl Run<'_, '_, '_> {
    fn submit(&self, w: usize) {
        let (_, ptr) = &self.guard.slots[w % self.guard.slots.len()];
        let window = &self.windows[w];
        self.probe.event(ImportEvent::Submitted(w));
        self.reader
            .submit(w as u64, *ptr, window.len, window.file_off);
    }

    fn complete(&self, w: usize, gpu_outputs: &[MxArray]) -> Result<()> {
        let refs: Vec<&MxArray> = gpu_outputs.iter().collect();
        MxArray::eval_arrays_with_context(&refs, "GGUF repack window")?;
        self.pool.wait_window(w)?;
        self.probe.event(ImportEvent::Completed(w));
        Ok(())
    }

    /// Promote finished `CpuKQuant` / `CpuAffine` tensors from window `w` to
    /// CUDA device memory (`device >= 0`) within `self.budget`, releasing their
    /// `device == -1` host buffers back into `host_buffer_cache_` for reuse by
    /// subsequent windows.
    fn promote_finished_cpu_repacks(&mut self, w: usize) -> Result<()> {
        if !crate::accelerator::cuda_ops_available() || self.budget.is_exhausted() {
            return Ok(());
        }
        let Some(indices) = self.last_window.get(w) else {
            return Ok(());
        };
        for &i in indices {
            if self.budget.is_exhausted() {
                break;
            }
            let state = &mut self.guard.states[i];
            if state.bands_left != 0 {
                continue;
            }
            if let Dst::Repack {
                dst: Some(repack), ..
            } = &mut state.dst
            {
                let w_bytes = repack.weight.cuda_host_bytes() as u64;
                let s_bytes = repack
                    .scales
                    .as_ref()
                    .map_or(0, |s| s.cuda_host_bytes() as u64);
                let b_bytes = repack
                    .biases
                    .as_ref()
                    .map_or(0, |b| b.cuda_host_bytes() as u64);
                let Some(total_bytes) = w_bytes
                    .checked_add(s_bytes)
                    .and_then(|v| v.checked_add(b_bytes))
                else {
                    continue;
                };
                if total_bytes == 0 || !self.budget.try_reserve(total_bytes) {
                    continue;
                }
                let mut allocated = 0u64;
                let promote_part =
                    |arr: &mut MxArray, bytes: u64, allocated: &mut u64| -> Result<bool> {
                        if bytes == 0 {
                            return Ok(true);
                        }
                        match arr.ensure_cuda_device() {
                            Ok(Some(dev)) => {
                                *arr = dev;
                                *allocated = allocated.saturating_add(bytes);
                                Ok(true)
                            }
                            Ok(None) => Ok(false),
                            Err(err) => Err(err),
                        }
                    };
                let step = (|| -> Result<bool> {
                    if !promote_part(&mut repack.weight, w_bytes, &mut allocated)? {
                        return Ok(false);
                    }
                    if let Some(scales) = repack.scales.as_mut()
                        && !promote_part(scales, s_bytes, &mut allocated)?
                    {
                        return Ok(false);
                    }
                    if let Some(biases) = repack.biases.as_mut()
                        && !promote_part(biases, b_bytes, &mut allocated)?
                    {
                        return Ok(false);
                    }
                    Ok(true)
                })();
                match step {
                    Ok(true) => {}
                    Ok(false) => {
                        self.budget.mark_exhausted();
                        break;
                    }
                    Err(err) => {
                        self.budget.release(total_bytes.saturating_sub(allocated));
                        return Err(err);
                    }
                }
            }
        }
        Ok(())
    }

    /// Window `w + slots - 1` reuses the slot of window `w - 1`, so it is
    /// issued only after window `w - 1` completed.
    fn all(&mut self, mut consumer: Option<&mut ConsumeGroups<'_>>) -> Result<Timing> {
        let n = self.windows.len();
        let slots = self.guard.slots.len();
        let mut timing = Timing {
            read_secs: 0.0,
            first_gib_secs: None,
        };
        if n == 0 {
            return Ok(timing);
        }
        let started = Instant::now();
        let mut read_bytes = 0u64;
        for w in 0..(slots - 1).min(n) {
            self.submit(w);
        }
        let mut pending: Vec<MxArray> = Vec::new();
        for w in 0..n {
            if w > 0 {
                self.complete(w - 1, &std::mem::take(&mut pending))?;
                self.promote_finished_cpu_repacks(w - 1)?;
                if let Some(consumer) = consumer.as_mut() {
                    consumer.complete(w - 1, self.header, &mut self.guard.states)?;
                }
            }
            let next = w + slots - 1;
            if next < n {
                self.submit(next);
            }
            let wait_start = Instant::now();
            self.reader.wait(w as u64)?;
            timing.read_secs += wait_start.elapsed().as_secs_f64();
            read_bytes += self.windows[w].len as u64;
            if timing.first_gib_secs.is_none() && read_bytes >= 1 << 30 {
                timing.first_gib_secs = Some(started.elapsed().as_secs_f64());
            }
            pending = self.window(w)?;
            let refs: Vec<&MxArray> = pending.iter().collect();
            MxArray::async_eval_arrays(&refs);
        }
        self.complete(n - 1, &pending)?;
        drop(pending);
        self.promote_finished_cpu_repacks(n - 1)?;
        if let Some(consumer) = consumer.as_mut() {
            consumer.complete(n - 1, self.header, &mut self.guard.states)?;
        }
        Ok(timing)
    }

    /// Route every band of window `w`; returns the GPU arrays it encoded.
    fn window(&mut self, w: usize) -> Result<Vec<MxArray>> {
        let (windows, header, plan) = (self.windows, self.header, self.plan);
        let slot = w % self.guard.slots.len();
        let (staging, base) = self.guard.slots[slot].clone();
        if let Some((name, off, bit)) = &self.probe.flip {
            for band in &windows[w].bands {
                let start = band.row0 * (band.bytes / band.rows);
                if header.tensors[band.tensor].name == *name
                    && (start..start + band.bytes).contains(off)
                {
                    // SAFETY: window `w`'s read has finished and nothing
                    // touches its slot until the window completes.
                    unsafe { *base.0.add(band.src_off + off - start) ^= 1u8 << (bit & 7) };
                }
            }
        }
        let mut outputs = Vec::new();
        for band in &windows[w].bands {
            if self.probe.panic_at_window == Some(w) {
                panic!("injected panic in GGUF window {w}");
            }
            let t = &header.tensors[band.tensor];
            let state = &mut self.guard.states[band.tensor];
            if matches!(state.dst, Dst::Empty) {
                state.dst = alloc_dst(t, state.route, self.probe, self.budget)?;
            }
            let src = SendPtr(base.0.wrapping_add(band.src_off));
            let row_bytes = band.bytes / band.rows;
            match (state.route, &mut state.dst) {
                (Route::Gpu(kind, layout), Dst::GpuRepack { dst, k }) => {
                    let current = dst.take().ok_or_else(|| {
                        Error::from_reason(format!("GGUF tensor '{}' lost its arrays", t.name))
                    })?;
                    let (row0, rows) = (band.row0, band.rows);
                    #[cfg(any(test, feature = "test-hooks"))]
                    let (row0, rows) = self.probe.shifted(layout, row0, rows);
                    let next = gpu_repack_band(
                        &staging,
                        band.src_off as u64,
                        kind,
                        layout,
                        u32_of(*k, t)?,
                        u32_of(row0, t)?,
                        u32_of(rows, t)?,
                        current,
                    )?;
                    outputs.push(next.weight.clone());
                    outputs.extend(next.scales.iter().cloned());
                    outputs.extend(next.biases.iter().cloned());
                    *dst = Some(next);
                }
                (Route::CpuKQuant(layout), Dst::Repack { ptrs, .. }) => {
                    let unit = Route::CpuKQuant(layout).row_multiple();
                    let sub = (self.cfg.cpu_band_bytes / row_bytes / unit).max(1) * unit;
                    let ptrs = *ptrs;
                    let mut r = 0;
                    while r < band.rows {
                        let rows = sub.min(band.rows - r);
                        self.queue(
                            w,
                            rows * row_bytes,
                            CpuWork::KQuant {
                                info: t.clone(),
                                src: SendPtr(src.0.wrapping_add(r * row_bytes)),
                                len: rows * row_bytes,
                                row0: band.row0 + r,
                                rows,
                                dst: ptrs,
                            },
                        )?;
                        r += rows;
                    }
                }
                (Route::CpuAffine, Dst::Repack { ptrs, .. }) => {
                    let sub = (self.cfg.cpu_band_bytes / row_bytes).max(1);
                    let ptrs = *ptrs;
                    let mut r = 0;
                    while r < band.rows {
                        let rows = sub.min(band.rows - r);
                        self.queue(
                            w,
                            rows * row_bytes,
                            CpuWork::Affine {
                                ty: t.tensor_type,
                                src: SendPtr(src.0.wrapping_add(r * row_bytes)),
                                len: rows * row_bytes,
                                row0: band.row0 + r,
                                rows,
                                dst: ptrs,
                            },
                        )?;
                        r += rows;
                    }
                }
                (Route::Dense(_), Dst::Dense { ptr, .. }) => {
                    let (ptr, at) = (*ptr, band.row0 * row_bytes);
                    self.copy_bytes(w, src, band.bytes, ptr, at)?;
                }
                (
                    Route::Ple(..),
                    Dst::Ple {
                        shards,
                        rows_per_shard,
                    },
                ) => {
                    let rps = *rows_per_shard;
                    let targets: Vec<SendPtr<u8>> = shards.iter().map(|(_, p)| *p).collect();
                    let mut r = 0;
                    while r < band.rows {
                        let row = band.row0 + r;
                        let in_shard = row % rps;
                        let rows = (rps - in_shard).min(band.rows - r);
                        let target = *targets.get(row / rps).ok_or_else(|| {
                            Error::from_reason(format!(
                                "GGUF tensor '{}' row {row} has no shard",
                                t.name
                            ))
                        })?;
                        self.copy_bytes(
                            w,
                            SendPtr(src.0.wrapping_add(r * row_bytes)),
                            rows * row_bytes,
                            target,
                            in_shard * row_bytes,
                        )?;
                        r += rows;
                    }
                }
                (Route::Whole, Dst::Whole(buf)) => {
                    let at = band.row0 * row_bytes;
                    // SAFETY: window `w`'s read has finished and nothing
                    // writes its slot until the window completes.
                    let bytes = unsafe { std::slice::from_raw_parts(src.0, band.bytes) };
                    buf.get_mut(at..at + band.bytes)
                        .ok_or_else(|| {
                            Error::from_reason(format!(
                                "GGUF tensor '{}' band runs past its bytes",
                                t.name
                            ))
                        })?
                        .copy_from_slice(bytes);
                }
                _ => {
                    return Err(Error::from_reason(format!(
                        "GGUF tensor '{}' destination does not match its route",
                        t.name
                    )));
                }
            }
            if let Some(writer) = self.guard.planes.as_mut()
                && let Some(planes) =
                    writer.band(&staging, band.tensor, band.src_off, band.row0, band.rows)?
            {
                outputs.push(planes);
            }
            let state = &mut self.guard.states[band.tensor];
            state.bands_left -= 1;
            if state.bands_left == 0
                && let Dst::Whole(buf) = &state.dst
            {
                let mut reader = OffsetReader {
                    base: header.data_offset + t.offset,
                    buf,
                    pos: 0,
                };
                let options = GgufLoadOptions {
                    verbose: false,
                    import_k_quants: plan.import_k_quants,
                };
                state.dst = Dst::Done(load_gguf_tensor(&mut reader, header, t, options)?);
            }
        }
        if self.probe.gpu_error_at_window == Some(w) {
            return Err(Error::from_reason(format!(
                "injected GPU repack failure in GGUF window {w}"
            )));
        }
        Ok(outputs)
    }

    fn queue(&self, w: usize, bytes: usize, work: CpuWork) -> Result<()> {
        let inflight = self.pool.submit(CpuJob {
            window: w,
            bytes,
            work,
        })?;
        self.probe
            .max_cpu_inflight
            .fetch_max(inflight, Ordering::Relaxed);
        Ok(())
    }

    /// Copy `len` staged bytes to `dst + at` in jobs of at most
    /// `cpu_band_bytes`.
    fn copy_bytes(
        &self,
        w: usize,
        src: SendPtr<u8>,
        len: usize,
        dst: SendPtr<u8>,
        at: usize,
    ) -> Result<()> {
        let step = self.cfg.cpu_band_bytes.max(1);
        let mut done = 0;
        while done < len {
            let n = step.min(len - done);
            self.queue(
                w,
                n,
                CpuWork::Copy {
                    src: SendPtr(src.0.wrapping_add(done)),
                    len: n,
                    dst,
                    dst_off: at + done,
                },
            )?;
            done += n;
        }
        Ok(())
    }
}

fn u32_of(v: usize, t: &GgufTensorInfo) -> Result<u32> {
    u32::try_from(v).map_err(|_| {
        Error::from_reason(format!(
            "GGUF tensor '{}': {v} exceeds the GPU repack's 32-bit range",
            t.name
        ))
    })
}

/// The tensor transform shared by `convert_gguf_to_safetensors` and the
/// loader's preload.
pub struct ImportedWeights {
    pub weights: HashMap<String, MxArray>,
    pub clef_head: Option<(HashMap<String, MxArray>, serde_json::Value)>,
    /// Keys whose array is a lazy view or reshuffle of the read buffers (not a
    /// dtype-pass output). The loader copies them into contiguous storage, as
    /// the safetensors round trip did.
    pub views: HashSet<String>,
}

fn is_available(a: &MxArray) -> bool {
    // SAFETY: the handle is a live array.
    unsafe { mlx_sys::mlx_array_is_available(a.as_raw_ptr()) }
}

/// The `--dtype` target for `key`, or `None` when the pass leaves it alone.
fn dtype_pass_target(
    key: &str,
    arr: &MxArray,
    plan: &ImportPlan,
    opts: &ImportOptions,
) -> Result<Option<DType>> {
    if opts.dtype.filter(|_| !plan.prism).is_none() {
        return Ok(None);
    }
    Ok(dtype_target_for(key, arr.dtype()?, plan, opts))
}

fn dtype_target_for(
    key: &str,
    dtype: DType,
    plan: &ImportPlan,
    opts: &ImportOptions,
) -> Option<DType> {
    let target = opts.dtype.filter(|_| !plan.prism)?;
    if plan.preserve_dtype_keys.contains(key)
        || key.ends_with(".scales")
        || key.ends_with(".scale")
        || key.ends_with(".biases")
        || dtype == DType::Uint32
    {
        return None;
    }
    Some(target)
}

/// The checkpoint key and dtype of each dense table and quantized
/// `.weight` / `.scales` the import makes from `header`, from the header
/// alone. A tensor the import leaves out or refuses has none.
pub fn imported_dtypes(
    header: &GgufFile,
    plan: &ImportPlan,
    opts: &ImportOptions,
) -> Vec<(String, DType)> {
    let mut out = Vec::new();
    for t in &header.tensors {
        if is_gather_only_mxfp8(t) {
            continue;
        }
        let Some(key) = gguf_name_to_hf_for_metadata(&t.name, &header.metadata) else {
            continue;
        };
        let ty = t.tensor_type;
        if !plan.role.is_primary()
            && is_inkling2_mmproj_gguf(&header.metadata)
            && ty == GgufTensorType::Q8_0
        {
            out.push((key, DType::BFloat16));
            continue;
        }
        let scales = if let Some(format) = ty.k_quant_format() {
            if !plan.import_k_quants {
                continue;
            }
            if format.scales_are_signed() {
                DType::Int8
            } else {
                DType::Uint8
            }
        } else if ty.is_mlx_affine_quantized() {
            DType::Float16
        } else if ty.is_mlx_mxfp4_quantized()
            || ty.is_mlx_nvfp4_quantized()
            || ty.is_mlx_mxfp8_quantized()
        {
            DType::Uint8
        } else {
            if let Some(source) = dense_dtype(ty) {
                let dtype = dtype_target_for(&key, source, plan, opts).unwrap_or(source);
                out.push((key, dtype));
            }
            continue;
        };
        let prefix = key.strip_suffix(".weight").unwrap_or(&key);
        out.push((format!("{prefix}.scales"), scales));
        out.push((key, DType::Uint32));
    }
    out
}

/// `(gguf name, rows per shard)` for the one dense 2-D tensor whose
/// checkpoint key satisfies `is_target`, when it imports as `dtype` and its
/// imported bytes exceed `budget`; rows per shard = max(1, budget / imported
/// row bytes). Header only.
pub fn plan_dense_row_shards(
    header: &GgufFile,
    plan: &ImportPlan,
    opts: &ImportOptions,
    is_target: &dyn Fn(&str) -> bool,
    dtype: DType,
    budget: usize,
) -> Result<Option<(String, usize)>> {
    let mut hits = header.tensors.iter().filter_map(|t| {
        let key = gguf_name_to_hf_for_metadata(&t.name, &header.metadata)?;
        is_target(&key).then_some((t, key))
    });
    let Some((t, key)) = hits.next() else {
        return Ok(None);
    };
    if let Some((other, _)) = hits.next() {
        return Err(Error::from_reason(format!(
            "GGUF tensors '{}' and '{}' both map to checkpoint key '{key}'",
            t.name, other.name
        )));
    }
    let (Some(source), [cols, rows]) = (dense_dtype(t.tensor_type), t.dims.as_slice()) else {
        return Ok(None);
    };
    if dtype_target_for(&key, source, plan, opts).unwrap_or(source) != dtype {
        return Ok(None);
    }
    let row_bytes = usize::try_from(*cols)
        .ok()
        .and_then(|cols| cols.checked_mul(dtype.byte_size()))
        .filter(|&bytes| bytes > 0);
    let total = row_bytes.and_then(|row| usize::try_from(*rows).ok()?.checked_mul(row));
    match (row_bytes, total) {
        (Some(row_bytes), Some(total)) if total > budget => {
            Ok(Some((t.name.clone(), (budget / row_bytes).max(1))))
        }
        (Some(_), Some(_)) => Ok(None),
        _ => Err(Error::from_reason(format!(
            "GGUF tensor '{}' has dims {:?} that overflow a row-shard plan",
            t.name, t.dims
        ))),
    }
}

/// GGUF → HF names, layout fixups, the CLEF head split, and the optional
/// `--dtype` pass. Numeric ops run on the CPU device.
pub fn transform_imported(
    raw: HashMap<String, MxArray>,
    gguf: &GgufFile,
    plan: &ImportPlan,
    opts: &ImportOptions,
) -> Result<ImportedWeights> {
    transform_imported_part(raw, gguf, plan, opts, true)
}

fn transform_imported_part(
    raw: HashMap<String, MxArray>,
    gguf: &GgufFile,
    plan: &ImportPlan,
    opts: &ImportOptions,
    extract_head: bool,
) -> Result<ImportedWeights> {
    tracing::info!("Remapping tensor names to HuggingFace format...");
    let mut weights = remap_keys(raw, &gguf.metadata)?;

    // Unified Gemma4 mmproj tensors need name-aware CHW→HWC and position-table
    // permutations after remapping, before the generic shape fixups run. The
    // gemma4v SigLIP tower needs its own conv-kernel→Linear reshape.
    fixup_gemma4_mmproj_layout(&mut weights, &gguf.metadata)?;
    fixup_gemma4v_mmproj_layout(&mut weights, &gguf.metadata)?;

    fixup_shapes(&mut weights)?;

    // Sparse Qwen3.5 stores its shared-expert gate as a bare vector while the
    // MLX block is a `Linear(hidden, 1)`.
    fixup_qwen35_moe_shared_expert_gate(&mut weights, &gguf.metadata)?;

    fixup_qwen35_linear_attn(&mut weights, &gguf.metadata, plan.native_qwen35_layout)?;

    // After the GDN fixups (which only touch `linear_attn.*` keys) and before
    // the dtype pass, so head tensors keep their stored f32/f16 precision.
    let clef_head = if extract_head {
        extract_clef_head_assets(&mut weights, gguf)?
    } else {
        None
    };

    let mut views: HashSet<String> = weights
        .iter()
        .filter(|(_, a)| !is_available(a))
        .map(|(k, _)| k.clone())
        .collect();

    // Inkling2 `mmproj-Q8_0.gguf`: dequantize packed Q8_0 `(Uint32 weight, Float16 scales)`
    // pairs directly into dense BF16 on CPU using FP32 scales and exact `-128.0 * scales`
    // symmetric biases (matching Splash `VisionPreparation.cpp:33-43`).
    if !plan.role.is_primary() && is_inkling2_mmproj_gguf(&gguf.metadata) {
        let q8_bases: Vec<String> = weights
            .keys()
            .filter_map(|k| k.strip_suffix(".scales").map(str::to_owned))
            .filter(|base| {
                !weights.contains_key(&format!("{base}.biases"))
                    && weights
                        .get(&format!("{base}.weight"))
                        .and_then(|w| w.dtype().ok())
                        == Some(DType::Uint32)
                    && weights
                        .get(&format!("{base}.scales"))
                        .and_then(|s| s.dtype().ok())
                        == Some(DType::Float16)
            })
            .collect();
        for base in q8_bases {
            let weight_key = format!("{base}.weight");
            let scales_key = format!("{base}.scales");
            let Some(w) = weights.remove(&weight_key) else {
                continue;
            };
            let Some(scales) = weights.remove(&scales_key) else {
                weights.insert(weight_key, w);
                continue;
            };
            let scales_f32 = convert_tensor_dtype(scales, DType::Float32)?;
            let biases_f32 = scales_f32.mul_scalar_cpu(-128.0)?;
            let dequant =
                MxArray::dequantize_cpu(&w, &scales_f32, Some(&biases_f32), 32, 8, "affine")?;
            let bf16 = convert_tensor_dtype(dequant, DType::BFloat16)?;
            views.remove(&weight_key);
            views.remove(&scales_key);
            weights.insert(weight_key, bf16);
        }
    }

    if let Some(target_dtype) = opts.dtype.filter(|_| !plan.prism) {
        tracing::info!("Converting to {target_dtype:?}...");
        let keys: Vec<String> = weights.keys().cloned().collect();
        for key in keys {
            let Some(arr) = weights.get(&key) else {
                continue;
            };
            if dtype_pass_target(&key, arr, plan, opts)?.is_none() {
                continue;
            }
            if let Some(arr) = weights.remove(&key) {
                if arr.dtype()? != target_dtype {
                    views.remove(&key);
                }
                weights.insert(key, convert_tensor_dtype(arr, target_dtype)?);
            }
        }
    }
    Ok(ImportedWeights {
        weights,
        clef_head,
        views,
    })
}

/// Output bytes evaluated per batch while materializing the transform.
const EVAL_BATCH_BYTES: usize = 512 << 20;

fn eval_lazy<'a>(arrays: impl Iterator<Item = &'a MxArray>) -> Result<()> {
    let mut batch: Vec<&MxArray> = Vec::new();
    let mut bytes = 0usize;
    for a in arrays {
        if is_available(a) {
            continue;
        }
        bytes += a.nbytes();
        batch.push(a);
        if bytes >= EVAL_BATCH_BYTES {
            MxArray::eval_arrays_with_context(&batch, "GGUF import transform")?;
            batch.clear();
            bytes = 0;
        }
    }
    MxArray::eval_arrays_with_context(&batch, "GGUF import transform")
}

/// Promoted CUDA byte threshold before clearing MLX's host buffer cache.
const CUDA_PROMOTE_FLUSH_BYTES: usize = 256 << 20;

/// Promote a settled `device == -1` array to CUDA device memory (`device >= 0`)
/// within `budget`, clearing MLX's host buffer cache and refreshing live VRAM
/// every 256 MiB of promoted bytes so freed pinned-host buffers do not balloon
/// peak RAM and external GPU allocations cannot erode the reserve.
///
/// Returns `Ok(true)` if the caller should continue checking later arrays, or
/// `Ok(false)` if the CUDA device budget is exhausted and promotion should stop.
fn promote_array_with_budget(
    arr: &mut MxArray,
    promoted_bytes: &mut usize,
    budget: &CudaDeviceBudget,
) -> Result<bool> {
    if budget.is_exhausted() {
        return Ok(false);
    }
    let host_bytes = arr.cuda_host_bytes();
    if host_bytes == 0 {
        return Ok(true);
    }
    let host_bytes_u64 = host_bytes as u64;
    if !budget.try_reserve(host_bytes_u64) {
        return Ok(!budget.is_exhausted());
    }
    match arr.ensure_cuda_device() {
        Ok(Some(dev)) => {
            *arr = dev;
            *promoted_bytes = promoted_bytes.saturating_add(host_bytes);
            if *promoted_bytes >= CUDA_PROMOTE_FLUSH_BYTES {
                clear_cache();
                *promoted_bytes = 0;
                budget.refresh_from_free();
            }
            Ok(!budget.is_exhausted())
        }
        Ok(None) => {
            budget.mark_exhausted();
            Ok(false)
        }
        Err(err) => {
            budget.release(host_bytes_u64);
            Err(err)
        }
    }
}

/// Copy `views` into contiguous storage, evaluate every lazy array, and on CUDA
/// promote any remaining pinned-host arrays to GPU device memory within `budget`.
pub fn materialize(
    map: &mut HashMap<String, MxArray>,
    views: &HashSet<String>,
    budget: &CudaDeviceBudget,
) -> Result<()> {
    for key in views {
        if let Some(a) = map.get_mut(key) {
            *a = a.deep_copy()?;
        }
    }
    eval_lazy(map.values())?;
    if crate::accelerator::cuda_ops_available() {
        budget.refresh_from_free();
        let mut promoted_bytes = 0usize;
        for arr in map.values_mut() {
            if !promote_array_with_budget(arr, &mut promoted_bytes, budget)? {
                break;
            }
        }
    }
    Ok(())
}

/// One GGUF file of a preload: path, the header parsed at prepare, the
/// identity taken under the prepare lock, and its import plan.
pub type PreloadFile = (PathBuf, Arc<GgufFile>, GgufFileIdentity, ImportPlan);

/// The main GGUF of a preload: every part (path, its own header, identity),
/// the merged header the plan was made from, and that plan.
#[derive(Clone)]
pub struct PreloadMain {
    pub parts: Vec<(PathBuf, Arc<GgufFile>, GgufFileIdentity)>,
    pub header: Arc<GgufFile>,
    pub plan: ImportPlan,
}

pub struct PreloadInput {
    pub main: PreloadMain,
    pub companion: Option<PreloadFile>,
    /// Read the companion (gemma: media on; muse: draft present).
    pub load_companion: bool,
    pub opts: ImportOptions,
    /// The planes the main file's import also writes; never on a streamed
    /// (CLEF) load.
    pub planes: Option<crate::utils::gguf_planes::PlanesPlan>,
    /// Test hook: `(tensor name, byte offset, bit)` flipped in the main file's
    /// staged bytes.
    #[cfg(any(test, feature = "test-hooks"))]
    pub flip: Option<(String, usize, u8)>,
}

impl PreloadInput {
    pub fn new(
        main: PreloadMain,
        companion: Option<PreloadFile>,
        load_companion: bool,
        opts: ImportOptions,
    ) -> Self {
        Self {
            main,
            companion,
            load_companion,
            opts,
            planes: None,
            #[cfg(any(test, feature = "test-hooks"))]
            flip: None,
        }
    }

    /// Every GGUF this load names, read or not: the companion is part of the
    /// checkpoint even when this load skips it.
    pub fn identity(&self) -> GgufIdentity {
        GgufIdentity::new(
            &self
                .main
                .parts
                .iter()
                .map(|(_, _, identity)| identity.clone())
                .collect::<Vec<_>>(),
            self.companion.as_ref().map(|(_, _, identity, _)| identity),
        )
    }
}

pub struct GgufPreload {
    /// Before `expand_symmetric_affine_biases` (what the old cache's
    /// `model.safetensors` held).
    pub main: HashMap<String, MxArray>,
    /// gemma mmproj → vision map; muse draft → draft map. Empty when the
    /// companion was not read.
    pub companion: HashMap<String, MxArray>,
    pub clef_head: Option<(HashMap<String, MxArray>, serde_json::Value)>,
    /// Row shards of the plan's `ple_shard` tensor (absent from `main`).
    pub ple_shards: Option<(Vec<MxArray>, usize)>,
    /// The planes of `PreloadInput::planes`, by planes key (absent from
    /// `main`).
    pub planes: HashMap<String, MxArray>,
    #[cfg(any(test, feature = "test-hooks"))]
    #[allow(dead_code)]
    pub identity: GgufIdentity,
    pub stats: LoadStats,
    /// Shared CUDA device-memory budget used during preload, carried into
    /// downstream weight installation and post-load residency passes.
    pub(crate) cuda_budget: Option<CudaDeviceBudget>,
}

fn add_stats(total: &mut LoadStats, part: &LoadStats) {
    total.bytes += part.bytes;
    total.read_secs += part.read_secs;
    total.gpu_tensors += part.gpu_tensors;
    total.cpu_tensors += part.cpu_tensors;
}

impl GgufPreload {
    /// GGUF's usual 2-D conv is reshaped to [C,K,1] by import. An unusual
    /// unsanitized 3-D conv makes sanitize's norm shift a whole-checkpoint
    /// decision; retain the ordinary path for that layout rather than deciding
    /// norms independently in layers that do not carry a conv (or final_norm).
    pub fn clef_layers_sanitize_independently(header: &GgufFile) -> bool {
        header.tensors.iter().all(|tensor| {
            let key = gguf_name_to_hf_for_metadata(&tensor.name, &header.metadata);
            !key.is_some_and(|key| key.contains("conv1d.weight"))
                || tensor.dims.len() <= 2
                || tensor.dims.first() == Some(&1)
        })
    }

    /// Model thread only.
    pub fn load(input: &PreloadInput) -> Result<Self> {
        Self::load_with(input, RepackBackend::Auto)
    }

    pub fn load_with(input: &PreloadInput, backend: RepackBackend) -> Result<Self> {
        Self::load_consuming(input, backend, None)
    }

    /// Stream complete backbone layers to CLEF's residency pass. Tables and
    /// the complete decision head still take the ordinary preload path.
    pub fn load_clef(input: &PreloadInput, consume: &mut ClefTensorConsumer<'_>) -> Result<Self> {
        Self::load_consuming(input, RepackBackend::Auto, Some(consume))
    }

    fn load_consuming(
        input: &PreloadInput,
        backend: RepackBackend,
        mut consume: Option<&mut ClefTensorConsumer<'_>>,
    ) -> Result<Self> {
        let started = Instant::now();
        let mode = PageCacheMode::from_env()?;
        let (main_header, main_plan) = (&input.main.header, &input.main.plan);
        let companion = input.companion.as_ref().filter(|_| input.load_companion);
        let companion_is_inkling2_mmproj = companion
            .as_ref()
            .is_some_and(|(_, header, _, _)| is_inkling2_mmproj_gguf(&header.metadata));
        let main_parts_ref: Vec<_> = input
            .main
            .parts
            .iter()
            .map(|(path, header, identity)| (path.as_path(), header.clone(), identity))
            .collect();
        let mut set = match GgufSourceSet::open(
            &main_parts_ref,
            companion.map(|(path, header, identity, _)| (path.as_path(), header.clone(), identity)),
        ) {
            Ok(set) => set,
            Err(err) if companion_is_inkling2_mmproj => {
                tracing::warn!(
                    "Inkling2: failed to open vision projector companion ({err}); continuing in text-only mode"
                );
                GgufSourceSet::open(&main_parts_ref, None)?
            }
            Err(err) => return Err(err),
        };
        let mode = split_page_cache_mode(mode, &set.main, physical_memory());

        let main_probe = ImportProbe {
            planes: input.planes.clone(),
            #[cfg(any(test, feature = "test-hooks"))]
            flip: input.flip.clone(),
            ..ImportProbe::default()
        };
        let streaming = consume.is_some();
        if streaming && set.main.len() != 1 {
            return Err(Error::from_reason("streamed CLEF load reads one GGUF file"));
        }
        let mut groups = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        if streaming {
            for (i, tensor) in main_header.tensors.iter().enumerate() {
                // Use the mapped key so MTP tensors and the decision head are
                // never confused with backbone layers, even in a shared blk.* namespace.
                if let Some(key) = gguf_name_to_hf_for_metadata(&tensor.name, &main_header.metadata)
                {
                    let key = crate::models::mtp_drafter::strip_wrapper_prefix(&key);
                    if let Some(rest) = key.strip_prefix("layers.")
                        && let Some((layer, _)) = rest.split_once('.')
                        && let Ok(layer) = layer.parse::<usize>()
                    {
                        groups.entry(layer).or_default().push(i);
                    }
                }
            }
        }
        let budget = CudaDeviceBudget::for_current_device();
        let mut transform = |map| {
            let mut imported =
                transform_imported_part(map, main_header, main_plan, &input.opts, false)?;
            materialize(&mut imported.weights, &imported.views, &budget)?;
            match consume.as_deref_mut() {
                Some(consume) => consume(imported.weights, &budget)?,
                None => unreachable!("consumer groups require a callback"),
            }
            budget.refresh_from_free();
            Ok(())
        };
        let mut consumer = ConsumeGroups {
            groups: groups.into_values().collect(),
            ready: Vec::new(),
            consume: &mut transform,
        };
        // CLEF keeps read slots alive through streamed residency. A slightly
        // smaller slot bounds peak memory while preserving read overlap.
        let read_config = ReadConfig {
            slot_bytes: if streaming { 63 << 20 } else { SLOT_BYTES },
            ..ReadConfig::default()
        };
        let mut raw_map = HashMap::new();
        let mut raw_ple_shards = None;
        let mut stats = LoadStats::default();
        let mut consumer = streaming.then_some(&mut consumer);
        for (index, part) in set.main.iter().enumerate() {
            let raw = read_gguf_tensors_consuming(
                &part.file,
                part,
                main_plan,
                backend,
                mode,
                &read_config,
                &main_probe,
                consumer.as_deref_mut(),
                &budget,
            )?;
            if index == 0 {
                stats = raw.stats.clone();
            } else {
                add_stats(&mut stats, &raw.stats);
            }
            raw_map.extend(raw.map);
            if raw.ple_shards.is_some() {
                raw_ple_shards = raw.ple_shards;
            }
        }
        let mut planes = HashMap::new();
        for t in input.planes.iter().flat_map(|plan| &plan.tensors) {
            let array = raw_map.remove(&t.key).ok_or_else(|| {
                Error::from_reason(format!("GGUF planes {} were not written", t.key))
            })?;
            planes.insert(t.key.clone(), array);
        }
        eval_lazy(planes.values())?;
        let ImportedWeights {
            weights: mut main,
            clef_head,
            views,
        } = transform_imported(raw_map, main_header, main_plan, &input.opts)?;
        materialize(&mut main, &views, &budget)?;

        let clef_head = match clef_head {
            Some((mut head, config)) => {
                let lazy: HashSet<String> = head
                    .iter()
                    .filter(|(_, a)| !is_available(a))
                    .map(|(k, _)| k.clone())
                    .collect();
                materialize(&mut head, &lazy, &budget)?;
                Some((head, config))
            }
            None => None,
        };

        let ple_shards = match raw_ple_shards {
            Some((name, shards, rows_per_shard)) => {
                let key = gguf_name_to_hf_for_metadata(&name, &main_header.metadata).ok_or_else(
                    || {
                        Error::from_reason(format!(
                            "GGUF row-sharded tensor '{name}' has no checkpoint name"
                        ))
                    },
                )?;
                let mut shards = shards
                    .into_iter()
                    .map(
                        |shard| match dtype_pass_target(&key, &shard, main_plan, &input.opts)? {
                            Some(target) => convert_tensor_dtype(shard, target),
                            None => Ok(shard),
                        },
                    )
                    .collect::<Result<Vec<_>>>()?;
                eval_lazy(shards.iter())?;
                if crate::accelerator::cuda_ops_available() {
                    budget.refresh_from_free();
                    let mut promoted_bytes = 0usize;
                    for shard in &mut shards {
                        if !promote_array_with_budget(shard, &mut promoted_bytes, &budget)? {
                            break;
                        }
                    }
                }
                Some((shards, rows_per_shard))
            }
            None => None,
        };

        let mut companion_map = HashMap::new();
        let mut drop_inkling2_companion = false;
        if let (Some(handle), Some((_, header, _, plan))) = (&set.companion, companion) {
            if is_inkling2_mmproj_gguf(&header.metadata) {
                let companion_res = (|| -> Result<(HashMap<String, MxArray>, LoadStats)> {
                    let raw = read_gguf_tensors_consuming(
                        &handle.file,
                        handle,
                        plan,
                        backend,
                        mode,
                        &ReadConfig::default(),
                        &ImportProbe::default(),
                        None,
                        &budget,
                    )?;
                    let imported = transform_imported(raw.map, header, plan, &input.opts)?;
                    let mut map = imported.weights;
                    materialize(&mut map, &imported.views, &budget)?;
                    Ok((map, raw.stats))
                })();
                match companion_res {
                    Ok((map, comp_stats)) => {
                        add_stats(&mut stats, &comp_stats);
                        companion_map = map;
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Inkling2: failed to preload vision projector companion ({err}); continuing in text-only mode"
                        );
                        drop_inkling2_companion = true;
                    }
                }
            } else {
                let raw = read_gguf_tensors_consuming(
                    &handle.file,
                    handle,
                    plan,
                    backend,
                    mode,
                    &ReadConfig::default(),
                    &ImportProbe::default(),
                    None,
                    &budget,
                )?;
                add_stats(&mut stats, &raw.stats);
                let imported = transform_imported(raw.map, header, plan, &input.opts)?;
                companion_map = imported.weights;
                materialize(&mut companion_map, &imported.views, &budget)?;
            }
        }
        if drop_inkling2_companion {
            set.companion = None;
        }

        set.recheck()?;
        synchronize();
        clear_cache();
        stats.preload_secs = started.elapsed().as_secs_f64();
        Ok(Self {
            main,
            companion: companion_map,
            clef_head,
            ple_shards,
            planes,
            #[cfg(any(test, feature = "test-hooks"))]
            identity: input.identity(),
            stats,
            cuda_budget: Some(budget),
        })
    }
}

/// Splash reads a split GGUF as one file: the page-cache decision is taken
/// once from every part's bytes, not per part.
pub fn split_page_cache_mode(
    mode: PageCacheMode,
    parts: &[GgufFileHandle],
    ram: Option<u64>,
) -> PageCacheMode {
    if parts.len() < 2 {
        return mode;
    }
    let bytes = parts
        .iter()
        .map(|h| h.len.saturating_sub(h.header.data_offset))
        .sum();
    if mode.nocache(bytes, ram) {
        PageCacheMode::Off
    } else {
        PageCacheMode::On
    }
}

/// Gate-1 harness: per-tensor manifests of a preload in the real-golden JSON
/// format (`{name: {dtype, shape, sha256}}`).
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
#[cfg_attr(not(test), allow(clippy::unwrap_used, clippy::expect_used))]
#[doc(hidden)]
pub mod gate {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;

    use super::*;
    use crate::utils::gguf::parse_gguf;
    use crate::utils::gguf_plan::{OutputRole, annotate_gguf_header, plan_gguf_import};
    use crate::utils::gguf_source::file_identity;
    use crate::utils::gguf_test_fixtures::sha256_hex;

    fn st_dtype(d: DType) -> &'static str {
        match d {
            DType::Float32 => "F32",
            DType::Float16 => "F16",
            DType::BFloat16 => "BF16",
            DType::Int32 => "I32",
            DType::Uint32 => "U32",
            DType::Uint8 => "U8",
            DType::Int8 => "I8",
        }
    }

    pub fn tensor_bytes(a: &MxArray) -> Vec<u8> {
        MxArray::eval_arrays_with_context(&[a], "gguf gate manifest").unwrap();
        match a.dtype().unwrap() {
            DType::Uint32 => a
                .to_uint32()
                .unwrap()
                .to_vec()
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            DType::Int32 => a
                .to_int32()
                .unwrap()
                .to_vec()
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect(),
            DType::Uint8 => a.to_uint8().unwrap(),
            DType::Int8 => a.to_int8().unwrap().into_iter().map(|v| v as u8).collect(),
            DType::Float16 | DType::BFloat16 => a
                .to_uint16_native()
                .unwrap()
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect(),
            DType::Float32 => a
                .to_float32()
                .unwrap()
                .to_vec()
                .into_iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect(),
        }
    }

    fn manifest_entry(a: &MxArray) -> serde_json::Value {
        let shape: Vec<i64> = a.shape().unwrap().to_vec();
        serde_json::json!({
            "dtype": st_dtype(a.dtype().unwrap()),
            "shape": shape,
            "sha256": sha256_hex(&tensor_bytes(a)),
        })
    }

    pub fn manifest(map: &HashMap<String, MxArray>) -> BTreeMap<String, serde_json::Value> {
        map.iter()
            .map(|(name, a)| (name.clone(), manifest_entry(a)))
            .collect()
    }

    /// Hash a weight map without retaining its tensors after each entry.
    pub fn manifest_owned(map: HashMap<String, MxArray>) -> BTreeMap<String, serde_json::Value> {
        map.into_iter()
            .map(|(name, a)| (name, manifest_entry(&a)))
            .collect()
    }

    /// The input native prepare would hand the loader for `main`
    /// (+ `companion`): same plan options as its converter calls.
    pub fn preload_input(
        main: &Path,
        companion: Option<&Path>,
        family: NativeGgufFamily,
        load_companion: bool,
    ) -> Result<PreloadInput> {
        let parent = main.parent().unwrap_or(Path::new("."));
        let base = ImportOptions {
            dtype: Some(DType::BFloat16),
            import_k_quants: true,
            ..ImportOptions::default()
        };
        let main_opts = ImportOptions {
            native_qwen35_layout: matches!(
                family,
                NativeGgufFamily::Qwen35 | NativeGgufFamily::Qwen35Moe | NativeGgufFamily::Clef
            ),
            config_source_dir: parent
                .join("config.json")
                .is_file()
                .then(|| parent.to_path_buf()),
            ..base.clone()
        };
        let companion_opts = ImportOptions {
            config_source_dir: Some(parent.to_path_buf()),
            ..base
        };
        let file = |path: &Path, opts: &ImportOptions, role: OutputRole| -> Result<PreloadFile> {
            let mut header = parse_gguf(path)?;
            annotate_gguf_header(&mut header);
            let plan = plan_gguf_import(&header, path, opts, role)?;
            let meta = fs::metadata(path)
                .map_err(|e| Error::from_reason(format!("{}: {e}", path.display())))?;
            let identity = file_identity(path, &header, &meta)?;
            Ok((identity.path.clone(), Arc::new(header), identity, plan))
        };
        let companion_role = OutputRole::Companion {
            filename: match family {
                NativeGgufFamily::MuseGlimmer => "draft.safetensors",
                _ => "vision.safetensors",
            }
            .to_string(),
        };
        let (path, header, identity, plan) = file(main, &main_opts, OutputRole::Primary)?;
        Ok(PreloadInput::new(
            PreloadMain {
                parts: vec![(path, header.clone(), identity)],
                header,
                plan,
            },
            companion
                .map(|c| file(c, &companion_opts, companion_role))
                .transpose()?,
            load_companion,
            main_opts,
        ))
    }

    pub fn family_from_env() -> NativeGgufFamily {
        match std::env::var("MLX_GATE_FAMILY").as_deref() {
            Err(_) | Ok("qwen3_5") => NativeGgufFamily::Qwen35,
            Ok("qwen3") => NativeGgufFamily::Qwen3,
            Ok("qwen3_5_moe") => NativeGgufFamily::Qwen35Moe,
            Ok("qwen3_moe") => NativeGgufFamily::Qwen3Moe,
            Ok("clef") => NativeGgufFamily::Clef,
            Ok("gemma4") => NativeGgufFamily::Gemma4,
            Ok("muse_glimmer") => NativeGgufFamily::MuseGlimmer,
            Ok(other) => panic!("unknown MLX_GATE_FAMILY '{other}'"),
        }
    }

    pub fn compare(label: &str, got: &BTreeMap<String, serde_json::Value>, golden: &Path) -> usize {
        let want: BTreeMap<String, serde_json::Value> =
            serde_json::from_slice(&fs::read(golden).unwrap())
                .unwrap_or_else(|e| panic!("{}: {e}", golden.display()));
        let mut bad = 0;
        for name in want.keys().filter(|k| !got.contains_key(*k)) {
            eprintln!("{label}: MISSING {name}");
            bad += 1;
        }
        for (name, entry) in got {
            match want.get(name) {
                None => {
                    eprintln!("{label}: EXTRA {name}");
                    bad += 1;
                }
                Some(w) if w != entry => {
                    eprintln!("{label}: DIFF {name}: got {entry} want {w}");
                    bad += 1;
                }
                Some(_) => {}
            }
        }
        eprintln!(
            "{label}: {}/{} equal",
            want.len().saturating_sub(bad.min(want.len())),
            want.len()
        );
        bad
    }

    pub const GGUF_MAGIC: u32 = crate::utils::gguf::GGUF_MAGIC;
    pub const GGUF_VERSION_3: u32 = crate::utils::gguf::GGUF_VERSION_3;
    pub const GGUF_VALUE_TYPE_UINT32: u32 = crate::utils::gguf::GgufValueType::Uint32 as u32;
    pub const GGUF_VALUE_TYPE_STRING: u32 = crate::utils::gguf::GgufValueType::String as u32;

    pub fn gguf_name_to_hf_for_metadata(
        name: &str,
        metadata: &HashMap<String, crate::utils::gguf::GgufMetaValue>,
    ) -> Option<String> {
        crate::utils::gguf::gguf_name_to_hf_for_metadata(name, metadata)
    }

    pub fn load_gguf_tensor(
        reader: &mut (impl Read + Seek),
        gguf: &GgufFile,
        tensor: &GgufTensorInfo,
        options: GgufLoadOptions,
    ) -> Result<Vec<(String, MxArray)>> {
        crate::utils::gguf::load_gguf_tensor(reader, gguf, tensor, options)
    }

    pub fn remap_keys(
        weights: HashMap<String, MxArray>,
        metadata: &HashMap<String, crate::utils::gguf::GgufMetaValue>,
    ) -> Result<HashMap<String, MxArray>> {
        crate::utils::gguf::remap_keys(weights, metadata)
    }

    pub fn fixup_qwen35_linear_attn(
        weights: &mut HashMap<String, MxArray>,
        metadata: &HashMap<String, crate::utils::gguf::GgufMetaValue>,
        preserve_tiled_layout: bool,
    ) -> Result<()> {
        crate::utils::gguf::fixup_qwen35_linear_attn(weights, metadata, preserve_tiled_layout)
    }
}
