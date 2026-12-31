//! Row-addressable embedding / PLE lookup for `Store`: Metal bank-coalesced
//! batched `WindowBank` LRU, CUDA batched raw-row gather, and background row
//! prefetch.

use super::super::row_fetch::{Fetcher, Job};
use super::{LookupStats, MAX_READ_BYTES, Store, Weight, array_bytes, err};
use crate::array::MxArray;
use napi::Result;
#[cfg(any(unix, windows))]
use std::collections::VecDeque;
use std::collections::{HashMap, HashSet};
#[cfg(any(unix, windows))]
use std::mem::ManuallyDrop;
use std::sync::Arc;
use std::sync::atomic::Ordering;
#[cfg(any(unix, windows))]
use std::sync::atomic::{AtomicBool, AtomicUsize};
#[cfg(any(unix, windows))]
use std::sync::{Condvar, Mutex, Weak};

/// Reader threads for token/PLE rows: 17 random 90 B-2.7 KB reads per token.
/// Direct expert fills yield while these rows are pending.
const ROW_READERS: usize = 32;

/// Maximum inputs per `MxArray::concatenate_many` node in the bank-coalesced
/// gather tree so extreme warm-cache fragmentation never builds a wide concat.
const MAX_CONCAT_FANIN: usize = 32;

/// Upload a contiguous `u16` (`BFloat16` or `Float16`) PLE buffer into an
/// [`MxArray`]. On CUDA payloads `> 8 KiB` (where `CudaAllocator`'s
/// `next_power_of_2` rounding reaches `>= 16 KiB` and `MxArray::from_bfloat16`
/// / `from_float16` would trigger `move_to_device_memory` ->
/// `encoder.synchronize()`), routes all prefill and decode/verify calls through
/// `mlx_array_from_u16_cuda_async`, which uploads on `cuda_alloc_stream()` via
/// the persistent 4-slot pinned ring with GPU-stream ordering
/// (`cudaStreamWaitEvent`), returning a pure GPU device-resident leaf array
/// without polluting `host_buffer_cache_` or stalling the CPU.
fn upload_ple_u16(data: &[u16], shape: &[i64], is_f16: bool) -> Result<MxArray> {
    if crate::accelerator::cuda_ops_available()
        && data.len().saturating_mul(std::mem::size_of::<u16>()) > 8192
    {
        let expected = shape
            .iter()
            .try_fold(1usize, |acc, &d| usize::try_from(d).ok()?.checked_mul(acc));
        if expected == Some(data.len()) {
            // SAFETY: `data` has exact length matching `shape`, and
            // `mlx_array_from_u16_cuda_async` completes its host-side copy
            // before returning so `data` may be dropped or recycled right away.
            let handle = unsafe {
                mlx_sys::mlx_array_from_u16_cuda_async(
                    data.as_ptr(),
                    shape.as_ptr(),
                    shape.len(),
                    is_f16,
                )
            };
            if !handle.is_null() {
                return MxArray::from_handle(handle, "array_from_u16_cuda_async");
            }
        }
    }
    if is_f16 {
        MxArray::from_float16(data, shape)
    } else {
        MxArray::from_bfloat16(data, shape)
    }
}

/// GGML 16-entry non-linear codebook for `IQ4_NL` (matches `kIQ4NLValues` in
/// `crates/mlx-sys/src/metal/kquant/kquant.h` and `mlx_kquant.cpp`).
#[cfg(any(unix, windows))]
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Fast IEEE 754 `f32 -> bf16` round-to-nearest-even (RNE) bit manipulation
/// for finite values (`|v| <= 65504 * 128 < 8.4e6`, never overflows BF16).
#[cfg(any(unix, windows))]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code)
)]
#[inline(always)]
fn f32_to_bf16_rne_finite(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding_bias = 0x7FFFu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Scalar `IQ4_NL` -> BF16 decoder with fast finite-RNE bit manipulation and
/// `half::bf16::from_f32` fallback for Inf/NaN scales (0-ULP bit-exact across
/// all 65,536 `f16` scales × 16 codebook entries).
#[cfg(any(unix, windows))]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code)
)]
#[inline]
pub fn decode_iq4nl_row_bf16_scalar(src: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 18);
    for (blk, out) in src
        .as_chunks::<18>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let mut lut = [0u16; 16];
        if d.is_finite() {
            for (slot, &kv) in lut.iter_mut().zip(&KVALUES_IQ4NL) {
                *slot = f32_to_bf16_rne_finite(d * (kv as f32));
            }
        } else {
            for (slot, &kv) in lut.iter_mut().zip(&KVALUES_IQ4NL) {
                *slot = half::bf16::from_f32(d * (kv as f32)).to_bits();
            }
        }
        let qs = &blk[2..18];
        for lane in 0..16 {
            let b = qs[lane];
            out[lane] = lut[(b & 0x0f) as usize];
            out[lane + 16] = lut[(b >> 4) as usize];
        }
    }
}

#[cfg(all(any(unix, windows), target_arch = "aarch64", target_endian = "little"))]
const KVALUES_IQ4NL_F32: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

#[cfg(all(any(unix, windows), target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn round4_bf16_neon(
    vf: std::arch::aarch64::float32x4_t,
    vbias: std::arch::aarch64::uint32x4_t,
    vone: std::arch::aarch64::uint32x4_t,
) -> std::arch::aarch64::uint16x4_t {
    use std::arch::aarch64::*;
    let bits = vreinterpretq_u32_f32(vf);
    let lsb = vandq_u32(vshrq_n_u32::<16>(bits), vone);
    let rounded = vaddq_u32(vaddq_u32(bits, vbias), lsb);
    vshrn_n_u32::<16>(rounded)
}

/// Baseline ARM64 NEON `IQ4_NL` -> BF16 decoder (`vqtbl1q_u8` + `vzip1/2q_u8`,
/// 0-ULP bit-exact with scalar for all 65,536 `f16` scales × 16 codes).
#[cfg(all(any(unix, windows), target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn decode_iq4nl_row_bf16_neon(src: &[u8], dst: &mut [u16]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 18);
    let vbias = vdupq_n_u32(0x7FFFu32);
    let vone = vdupq_n_u32(1u32);
    let vmask_0f = vdupq_n_u8(0x0fu8);
    // SAFETY: `KVALUES_IQ4NL_F32` has 16 `f32` elements (4 × 4 lanes).
    let (k0, k1, k2, k3) = unsafe {
        let kp = KVALUES_IQ4NL_F32.as_ptr();
        (
            vld1q_f32(kp),
            vld1q_f32(kp.add(4)),
            vld1q_f32(kp.add(8)),
            vld1q_f32(kp.add(12)),
        )
    };
    for (blk, out) in src
        .as_chunks::<18>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let (lut_a, lut_b) = if d.is_finite() {
            let vd = vdupq_n_f32(d);
            // SAFETY: caller enabled `neon` via `#[target_feature(enable = "neon")]`.
            let lo8 = unsafe {
                vcombine_u16(
                    round4_bf16_neon(vmulq_f32(k0, vd), vbias, vone),
                    round4_bf16_neon(vmulq_f32(k1, vd), vbias, vone),
                )
            };
            let hi8 = unsafe {
                vcombine_u16(
                    round4_bf16_neon(vmulq_f32(k2, vd), vbias, vone),
                    round4_bf16_neon(vmulq_f32(k3, vd), vbias, vone),
                )
            };
            (vreinterpretq_u8_u16(lo8), vreinterpretq_u8_u16(hi8))
        } else {
            let mut lut = [0u16; 16];
            for (slot, &kv) in lut.iter_mut().zip(&KVALUES_IQ4NL) {
                *slot = half::bf16::from_f32(d * (kv as f32)).to_bits();
            }
            // SAFETY: `lut` has 16 `u16` elements (2 × 8 lanes).
            unsafe {
                (
                    vreinterpretq_u8_u16(vld1q_u16(lut.as_ptr())),
                    vreinterpretq_u8_u16(vld1q_u16(lut.as_ptr().add(8))),
                )
            }
        };
        let lut_lo = vuzp1q_u8(lut_a, lut_b);
        let lut_hi = vuzp2q_u8(lut_a, lut_b);
        // SAFETY: `blk` is `[u8; 18]` (`blk[2..18]` is 16 bytes) and `out` is
        // `[u16; 32]` (4 × 8 `u16` stores).
        unsafe {
            let qs = vld1q_u8(blk.as_ptr().add(2));
            let idx_lo = vandq_u8(qs, vmask_0f);
            let idx_hi = vshrq_n_u8::<4>(qs);

            let r0_lo = vqtbl1q_u8(lut_lo, idx_lo);
            let r0_hi = vqtbl1q_u8(lut_hi, idx_lo);
            let dst_p = out.as_mut_ptr();
            vst1q_u16(dst_p, vreinterpretq_u16_u8(vzip1q_u8(r0_lo, r0_hi)));
            vst1q_u16(dst_p.add(8), vreinterpretq_u16_u8(vzip2q_u8(r0_lo, r0_hi)));

            let r1_lo = vqtbl1q_u8(lut_lo, idx_hi);
            let r1_hi = vqtbl1q_u8(lut_hi, idx_hi);
            vst1q_u16(dst_p.add(16), vreinterpretq_u16_u8(vzip1q_u8(r1_lo, r1_hi)));
            vst1q_u16(dst_p.add(24), vreinterpretq_u16_u8(vzip2q_u8(r1_lo, r1_hi)));
        }
    }
}

/// Decode one `IQ4_NL` row directly into IEEE BF16 raw `u16` bits.
///
/// Layout per 32-element (18-byte) block (`gguf_kquant.rs` `IQ4NL`):
/// - `blk[0..2]`: little-endian `f16` block scale `d`
/// - `blk[2..18]`: 16 bytes of packed 4-bit codes where byte `lane` stores
///   element `lane` in the low nibble (`& 0x0f`) and element `lane + 16` in
///   the high nibble (`>> 4`).
///
/// Matches `kquant_dequantize` (`bfloat(float(d) * float(kIQ4NLValues[code]))`)
/// bit-for-bit (0 ULP) across all 65,536 `f16` scales.
#[cfg(any(unix, windows))]
#[inline]
pub fn decode_iq4nl_row_bf16(src: &[u8], dst: &mut [u16]) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory baseline on `aarch64`.
        unsafe { decode_iq4nl_row_bf16_neon(src, dst) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        decode_iq4nl_row_bf16_scalar(src, dst);
    }
}

/// Scalar `Q8_0` -> BF16 decoder with fast finite-RNE bit manipulation and
/// `half::bf16::from_f32` fallback for Inf/NaN scales (0-ULP bit-exact across
/// all 65,536 `f16` scales × 256 `i8` values).
#[cfg(any(unix, windows))]
#[cfg_attr(
    all(target_arch = "aarch64", target_endian = "little", not(test)),
    allow(dead_code)
)]
#[inline]
pub fn decode_q8_0_row_bf16_scalar(src: &[u8], dst: &mut [u16]) {
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 34);
    for (blk, out) in src
        .as_chunks::<34>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        if d.is_finite() {
            for (slot, &q) in out.iter_mut().zip(&blk[2..]) {
                *slot = f32_to_bf16_rne_finite(d * (q as i8 as f32));
            }
        } else {
            for (slot, &q) in out.iter_mut().zip(&blk[2..]) {
                *slot = half::bf16::from_f32(d * (q as i8 as f32)).to_bits();
            }
        }
    }
}

/// Baseline ARM64 NEON `Q8_0` -> BF16 decoder (0-ULP bit-exact with scalar for
/// all 65,536 `f16` scales × 256 `i8` values).
#[cfg(all(any(unix, windows), target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn decode_q8_0_row_bf16_neon(src: &[u8], dst: &mut [u16]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * 34);
    let vbias = vdupq_n_u32(0x7FFFu32);
    let vone = vdupq_n_u32(1u32);
    for (blk, out) in src
        .as_chunks::<34>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0.iter_mut())
    {
        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        if !d.is_finite() {
            for (slot, &q) in out.iter_mut().zip(&blk[2..]) {
                *slot = half::bf16::from_f32(d * (q as i8 as f32)).to_bits();
            }
            continue;
        }
        let vd = vdupq_n_f32(d);
        // SAFETY: `blk` is `[u8; 34]` (`blk[2..34]` is 32 `i8`s = 2 × 16) and
        // `out` is `[u16; 32]` (2 × 2 × 8 `u16` stores); `neon` is enabled.
        unsafe {
            for half_idx in 0..2 {
                let q8 = vld1q_s8(blk.as_ptr().add(2 + half_idx * 16).cast::<i8>());
                let q16_lo = vmovl_s8(vget_low_s8(q8));
                let q16_hi = vmovl_high_s8(q8);

                let f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_lo))), vd);
                let f1 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q16_lo)), vd);
                let f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_hi))), vd);
                let f3 = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(q16_hi)), vd);

                let dst_p = out.as_mut_ptr().add(half_idx * 16);
                vst1q_u16(
                    dst_p,
                    vcombine_u16(
                        round4_bf16_neon(f0, vbias, vone),
                        round4_bf16_neon(f1, vbias, vone),
                    ),
                );
                vst1q_u16(
                    dst_p.add(8),
                    vcombine_u16(
                        round4_bf16_neon(f2, vbias, vone),
                        round4_bf16_neon(f3, vbias, vone),
                    ),
                );
            }
        }
    }
}

/// Decode one `Q8_0` row directly into IEEE BF16 raw `u16` bits.
///
/// Layout per 32-element (34-byte) block:
/// - `blk[0..2]`: little-endian `f16` block scale `d`
/// - `blk[2..34]`: 32 signed `i8` codes (`q`)
///
/// Matches GGML `dequantize_row_q8_0` (`bf16(float(d) * float(q))`) bit-for-bit.
#[cfg(any(unix, windows))]
#[inline]
pub fn decode_q8_0_row_bf16(src: &[u8], dst: &mut [u16]) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        // SAFETY: NEON is mandatory baseline on `aarch64`.
        unsafe { decode_q8_0_row_bf16_neon(src, dst) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        decode_q8_0_row_bf16_scalar(src, dst);
    }
}

#[derive(Clone)]
enum SafeRowDecode {
    Fp8(Arc<[u16; 256]>),
    Bf16,
    F16,
}

#[inline]
fn decode_safe_row(decode: &SafeRowDecode, src: &[u8], dst: &mut [u16]) {
    match decode {
        SafeRowDecode::Fp8(lut) => {
            let lut: &[u16; 256] = lut;
            let (dst_chunks, dst_rem) = dst.as_chunks_mut::<8>();
            let (src_chunks, src_rem) = src.as_chunks::<8>();
            for (d, s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
                d[0] = lut[s[0] as usize];
                d[1] = lut[s[1] as usize];
                d[2] = lut[s[2] as usize];
                d[3] = lut[s[3] as usize];
                d[4] = lut[s[4] as usize];
                d[5] = lut[s[5] as usize];
                d[6] = lut[s[6] as usize];
                d[7] = lut[s[7] as usize];
            }
            for (d, &b) in dst_rem.iter_mut().zip(src_rem.iter()) {
                *d = lut[b as usize];
            }
        }
        SafeRowDecode::Bf16 | SafeRowDecode::F16 => {
            #[cfg(target_endian = "little")]
            {
                let elems = dst.len().min(src.len() / 2);
                // SAFETY: `u16` has no invalid bit patterns and on little-endian
                // `copy_nonoverlapping` matches `u16::from_le_bytes` identically.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        dst.as_mut_ptr().cast::<u8>(),
                        elems * 2,
                    );
                }
            }
            #[cfg(not(target_endian = "little"))]
            {
                for (d, chunk) in dst.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                    *d = u16::from_le_bytes(*chunk);
                }
            }
        }
    }
}

#[cfg(any(unix, windows))]
struct SafeShardPlan {
    mapped: Arc<super::MappedFile>,
    offset: u64,
    row_bytes: usize,
    decode: SafeRowDecode,
}

#[cfg(any(unix, windows))]
struct SafePleJob {
    shards: Vec<SafeShardPlan>,
    plan: Vec<(u16, u32)>,
    #[cfg(windows)]
    prefetch_claimed: AtomicBool,
    width: usize,
    chunk_rows: usize,
    total_chunks: usize,
    out_ptr: *mut u16,
    out_len: usize,
    out_cap: usize,
    out_taken: AtomicBool,
    next_chunk: AtomicUsize,
    remaining_chunks: AtomicUsize,
    aborted: AtomicBool,
    done_mu: Mutex<bool>,
    done_cv: Condvar,
}

// SAFETY: `SafePleJob` only shares `out_ptr` across worker threads via disjoint
// chunk ranges claimed atomically through `next_chunk`; ownership of the buffer
// is reclaimed either in `SafePleDecodeHandle::join` (after `remaining_chunks == 0`
// with Acquire ordering) or in `SafePleJob::drop` (when the last `Arc` drops).
// All other fields (`Arc<MappedFile>`, `Arc<[u16; 256]>`, atomics, `Mutex`, `Condvar`)
// are `Send + Sync`.
#[cfg(any(unix, windows))]
unsafe impl Send for SafePleJob {}
#[cfg(any(unix, windows))]
unsafe impl Sync for SafePleJob {}

#[cfg(any(unix, windows))]
impl Drop for SafePleJob {
    fn drop(&mut self) {
        if !self.out_taken.swap(true, Ordering::AcqRel) && !self.out_ptr.is_null() {
            // SAFETY: Dropping the final `Arc<SafePleJob>` guarantees no worker
            // or handle retains access to `out_ptr`.
            unsafe {
                drop(Vec::from_raw_parts(
                    self.out_ptr,
                    self.out_len,
                    self.out_cap,
                ));
            }
        }
    }
}

#[cfg(any(unix, windows))]
struct SafeChunkDoneGuard<'a> {
    job: &'a SafePleJob,
}

#[cfg(any(unix, windows))]
impl Drop for SafeChunkDoneGuard<'_> {
    fn drop(&mut self) {
        if self.job.remaining_chunks.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut done = self.job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            drop(done);
            self.job.done_cv.notify_all();
        }
    }
}

/// Minimum row count in a [`SafePleJob`] before issuing batched Windows
/// `PrefetchVirtualMemory` hints (avoids syscall overhead on tiny batches).
#[cfg(windows)]
const SAFE_PLE_WINDOWS_PREFETCH_MIN_ROWS: usize = 32;

/// Sort `(offset, len)` byte ranges ascending and merge overlapping,
/// byte-adjacent, or same/adjacent-4KiB-page ranges into minimal
/// `PrefetchVirtualMemory` spans without pulling in unrequested 4 KiB pages.
#[cfg(any(windows, test, feature = "test-hooks"))]
pub fn coalesce_4k_page_ranges(mut ranges: Vec<(u64, usize)>) -> Vec<(u64, usize)> {
    ranges.retain(|&(_, len)| len > 0);
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable_by_key(|&(off, _)| off);
    let mut merged: Vec<(u64, usize)> = Vec::with_capacity(ranges.len());
    for (off, len) in ranges {
        if let Some((prev_off, prev_len)) = merged.last_mut() {
            let prev_end = prev_off.saturating_add(*prev_len as u64);
            let next_end = off.saturating_add(len as u64);
            let prev_last_page = prev_end.saturating_sub(1) >> 12;
            let next_first_page = off >> 12;
            if next_first_page <= prev_last_page.saturating_add(1) {
                let new_end = prev_end.max(next_end);
                if let Ok(new_len) = usize::try_from(new_end - *prev_off) {
                    *prev_len = new_len;
                    continue;
                }
            }
        }
        merged.push((off, len));
    }
    merged
}

#[cfg(windows)]
#[inline]
fn safe_ple_prefetch_should_stop(job: &SafePleJob) -> bool {
    job.aborted.load(Ordering::Acquire)
        || job.next_chunk.load(Ordering::Relaxed) >= job.total_chunks
}

/// Issue one batched Win32 `PrefetchVirtualMemory` call per unique physical
/// mapped safetensors file inside the claiming worker thread so the model
/// thread never stalls preparing prefetch groups before Layer 0 launches.
#[cfg(windows)]
fn prefetch_safe_ple_job_windows(job: &SafePleJob) {
    if safe_ple_prefetch_should_stop(job) {
        return;
    }
    let mut file_ptrs: Vec<(usize, usize)> = Vec::new();
    let mut shard_to_file: Vec<u16> = Vec::with_capacity(job.shards.len());
    for (s_idx, shard) in job.shards.iter().enumerate() {
        let ptr = Arc::as_ptr(&shard.mapped) as usize;
        let f_idx = if let Some(pos) = file_ptrs.iter().position(|&(p, _)| p == ptr) {
            pos
        } else {
            let pos = file_ptrs.len();
            file_ptrs.push((ptr, s_idx));
            pos
        };
        shard_to_file.push(f_idx as u16);
    }
    if file_ptrs.is_empty() || safe_ple_prefetch_should_stop(job) {
        return;
    }
    let avg_per_file = job.plan.len().div_ceil(file_ptrs.len());
    let mut groups: Vec<Vec<(u64, usize)>> = (0..file_ptrs.len())
        .map(|_| Vec::with_capacity(avg_per_file))
        .collect();
    for &(shard_idx, row_id) in &job.plan {
        let s_idx = shard_idx as usize;
        let shard = &job.shards[s_idx];
        let byte_off = shard.offset + (row_id as u64) * (shard.row_bytes as u64);
        groups[shard_to_file[s_idx] as usize].push((byte_off, shard.row_bytes));
    }
    for ((_, rep_shard_idx), ranges) in file_ptrs.into_iter().zip(groups) {
        if safe_ple_prefetch_should_stop(job) {
            break;
        }
        if ranges.is_empty() {
            continue;
        }
        let merged = coalesce_4k_page_ranges(ranges);
        if safe_ple_prefetch_should_stop(job) {
            break;
        }
        job.shards[rep_shard_idx].mapped.advise_willneed(&merged);
    }
}

#[cfg(any(unix, windows))]
fn run_safe_ple_job_yieldable(job: &SafePleJob, high_queue_len: Option<&AtomicUsize>) {
    let width = job.width;
    let total_rows = job.plan.len();
    loop {
        if job.aborted.load(Ordering::Acquire) {
            break;
        }
        if let Some(high) = high_queue_len
            && high.load(Ordering::Acquire) > 0
        {
            // Yield between chunks of a normal-priority prefill job as soon as
            // a high-priority decode/verify job enters the pool.
            break;
        }
        let chunk_idx = job.next_chunk.fetch_add(1, Ordering::Relaxed);
        if chunk_idx >= job.total_chunks {
            break;
        }
        let _guard = SafeChunkDoneGuard { job };
        let start_row = chunk_idx * job.chunk_rows;
        let end_row = (start_row + job.chunk_rows).min(total_rows);
        // SAFETY: `chunk_idx` is uniquely claimed by this thread via atomic
        // `fetch_add(1)`, so `[start_row * width .. end_row * width]` is
        // disjoint from every other chunk's output slice inside `job.out_ptr`.
        let d_chunk = unsafe {
            std::slice::from_raw_parts_mut(
                job.out_ptr.add(start_row * width),
                (end_row - start_row) * width,
            )
        };
        let plan_slice = &job.plan[start_row..end_row];
        for (i, &(shard_idx, row_id)) in plan_slice.iter().enumerate() {
            #[cfg(target_arch = "x86_64")]
            if let Some(&(pf_shard_idx, pf_row_id)) = plan_slice.get(i + 6) {
                let pf_shard = &job.shards[pf_shard_idx as usize];
                let pf_off = pf_shard.offset + (pf_row_id as u64) * (pf_shard.row_bytes as u64);
                if let Some(pf_src) = pf_shard.mapped.slice(pf_off, pf_shard.row_bytes) {
                    // SAFETY: `pf_src` points inside a live read-only mapping and
                    // `_mm_prefetch` is a non-faulting hint.
                    unsafe {
                        std::arch::x86_64::_mm_prefetch(
                            pf_src.as_ptr().cast::<i8>(),
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
            }
            let shard = &job.shards[shard_idx as usize];
            let byte_off = shard.offset + (row_id as u64) * (shard.row_bytes as u64);
            let dst_off = i * width;
            if let Some(src) = shard.mapped.slice(byte_off, shard.row_bytes) {
                decode_safe_row(&shard.decode, src, &mut d_chunk[dst_off..dst_off + width]);
            } else {
                // Defensive zero-fill so recycled buffers can never leak stale data.
                d_chunk[dst_off..dst_off + width].fill(0);
            }
        }
    }
}

#[cfg(any(unix, windows))]
fn run_safe_ple_job(job: &SafePleJob) {
    run_safe_ple_job_yieldable(job, None);
}

#[cfg(any(unix, windows))]
struct SafePleDecodeHandle {
    job: Option<Arc<SafePleJob>>,
}

#[cfg(any(unix, windows))]
impl SafePleDecodeHandle {
    #[inline]
    fn is_done(&self) -> bool {
        self.job
            .as_ref()
            .is_none_or(|j| j.remaining_chunks.load(Ordering::Acquire) == 0)
    }

    fn join(mut self) -> Vec<u16> {
        let Some(job) = self.job.take() else {
            return Vec::new();
        };
        // Steal any remaining unclaimed chunks on the caller thread so 0-worker
        // fallback or busy pools never stall waiting on workers.
        run_safe_ple_job(&job);
        if job.remaining_chunks.load(Ordering::Acquire) > 0 {
            let mut done = job.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            while !*done {
                done = job.done_cv.wait(done).unwrap_or_else(|e| e.into_inner());
            }
        }
        if !job.out_taken.swap(true, Ordering::AcqRel) && !job.out_ptr.is_null() {
            // SAFETY: `remaining_chunks == 0` with Acquire ordering guarantees
            // all worker writes have completed and no worker will touch `out_ptr`.
            unsafe { Vec::from_raw_parts(job.out_ptr, job.out_len, job.out_cap) }
        } else {
            Vec::new()
        }
    }
}

#[cfg(any(unix, windows))]
impl Drop for SafePleDecodeHandle {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            job.aborted.store(true, Ordering::Release);
        }
    }
}

/// Scheduling priority for [`SafePlePool`] jobs.
#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum SafePlePriority {
    /// Latency-critical decode/verify PLE lookup: jumps ahead of queued
    /// prefill jobs and preempts workers between prefill chunks.
    High,
    /// Prefill / cross-chunk prefetch PLE lookup: yields between chunks when a
    /// [`Self::High`] decode job arrives.
    Normal,
}

/// Row-count threshold below which synchronous `lookup_sharded_rows_host`
/// calls are treated as decode/verify waves (`<= 2048` rows covers up to
/// 4 lanes × 16 tree nodes × 16 rows/tok = 1024 rows) and given
/// [`SafePlePriority::High`] priority.
#[cfg(any(unix, windows))]
const SAFE_PLE_HIGH_PRIORITY_MAX_ROWS: usize = 2048;

#[cfg(any(unix, windows))]
struct SafePoolState {
    stop: bool,
    high_queue: VecDeque<Weak<SafePleJob>>,
    normal_queue: VecDeque<Weak<SafePleJob>>,
}

#[cfg(any(unix, windows))]
struct SafePoolShared {
    state: Mutex<SafePoolState>,
    high_queue_len: AtomicUsize,
    cv: Condvar,
}

/// Maximum recycled `Vec<u16>` output buffers retained by [`SafePlePool`].
#[cfg(any(unix, windows))]
const SAFE_PLE_MAX_RECYCLED_BUFS: usize = 2;

/// Maximum per-buffer element capacity retained in the recycle pool (64 MiB).
#[cfg(any(unix, windows))]
const SAFE_PLE_MAX_RECYCLED_ELEMS: usize = 32 * 1024 * 1024;

/// Maximum per-buffer element capacity kept warm in [`SafePlePool`] once all
/// turns go idle (2 MiB = 1M `u16` elements). Larger prefill scratch buffers
/// are dropped on idle so up to 128 MiB of host RAM is returned to the OS.
#[cfg(any(unix, windows))]
const SAFE_PLE_IDLE_KEEP_ELEMS: usize = 1024 * 1024;

/// Persistent worker pool serving parallel `mmap`-backed safetensors PLE
/// gather/decode across prefills without spawning fresh OS threads per turn.
#[cfg(any(unix, windows))]
pub(super) struct SafePlePool {
    shared: Arc<SafePoolShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
    recycled: Mutex<Vec<Vec<u16>>>,
}

#[cfg(any(unix, windows))]
impl SafePlePool {
    fn new() -> Self {
        let worker_count = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(4, 16);
        Self::with_workers(worker_count)
    }

    fn with_workers(worker_count: usize) -> Self {
        let shared = Arc::new(SafePoolShared {
            state: Mutex::new(SafePoolState {
                stop: false,
                high_queue: VecDeque::new(),
                normal_queue: VecDeque::new(),
            }),
            high_queue_len: AtomicUsize::new(0),
            cv: Condvar::new(),
        });
        let mut pool = Self {
            shared: Arc::clone(&shared),
            workers: Vec::with_capacity(worker_count),
            recycled: Mutex::new(Vec::with_capacity(SAFE_PLE_MAX_RECYCLED_BUFS)),
        };
        for idx in 0..worker_count {
            let shared = Arc::clone(&shared);
            match std::thread::Builder::new()
                .name(format!("qwen4-safe-ple-{idx}"))
                .spawn(move || safe_ple_worker_loop(shared))
            {
                Ok(handle) => pool.workers.push(handle),
                Err(_) => break,
            }
        }
        pool
    }

    #[inline]
    fn worker_count(&self) -> usize {
        self.workers.len()
    }

    fn take_buf(&self, total_elems: usize) -> Vec<u16> {
        let mut recycled = self.recycled.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = recycled
            .iter()
            .position(|b| b.len() >= total_elems)
            .or_else(|| recycled.iter().position(|b| b.capacity() >= total_elems))
        {
            let mut buf = recycled.swap_remove(pos);
            drop(recycled);
            if buf.len() >= total_elems {
                buf.truncate(total_elems);
            } else {
                buf.resize(total_elems, 0);
            }
            return buf;
        }
        drop(recycled);
        vec![0u16; total_elems]
    }

    fn recycle_buf(&self, buf: Vec<u16>) {
        if buf.capacity() == 0 || buf.capacity() > SAFE_PLE_MAX_RECYCLED_ELEMS {
            return;
        }
        let mut recycled = self.recycled.lock().unwrap_or_else(|e| e.into_inner());
        if recycled.len() < SAFE_PLE_MAX_RECYCLED_BUFS {
            recycled.push(buf);
        }
    }

    /// Drop oversized recycled prefill buffers (`> 2 MiB`) once all turns have
    /// closed, keeping small decode-sized buffers warm while returning up to
    /// 128 MiB of prefill host decode scratch to the allocator/OS.
    pub(super) fn trim_idle(&self) {
        let mut recycled = self.recycled.lock().unwrap_or_else(|e| e.into_inner());
        recycled.retain(|buf| buf.capacity() <= SAFE_PLE_IDLE_KEEP_ELEMS);
    }

    fn submit(&self, job: Arc<SafePleJob>, priority: SafePlePriority) -> SafePleDecodeHandle {
        if !self.workers.is_empty() {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.stop {
                match priority {
                    SafePlePriority::High => {
                        state.high_queue.push_back(Arc::downgrade(&job));
                        self.shared
                            .high_queue_len
                            .store(state.high_queue.len(), Ordering::Release);
                    }
                    SafePlePriority::Normal => {
                        state.normal_queue.push_back(Arc::downgrade(&job));
                    }
                }
                drop(state);
                self.shared.cv.notify_all();
            }
        }
        SafePleDecodeHandle { job: Some(job) }
    }
}

#[cfg(any(unix, windows))]
impl Drop for SafePlePool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.stop = true;
            state.high_queue.clear();
            state.normal_queue.clear();
            self.shared.high_queue_len.store(0, Ordering::Release);
        }
        self.shared.cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(any(unix, windows))]
fn pop_live_safe_ple_job(queue: &mut VecDeque<Weak<SafePleJob>>) -> Option<Arc<SafePleJob>> {
    while let Some(front) = queue.front() {
        let Some(job) = front.upgrade() else {
            queue.pop_front();
            continue;
        };
        if job.aborted.load(Ordering::Acquire)
            || job.next_chunk.load(Ordering::Relaxed) >= job.total_chunks
        {
            queue.pop_front();
        } else {
            return Some(job);
        }
    }
    None
}

#[cfg(any(unix, windows))]
fn safe_ple_worker_loop(shared: Arc<SafePoolShared>) {
    crate::utils::host::set_current_thread_qos_user_initiated();
    loop {
        let (job, priority) = {
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if state.stop {
                    return;
                }
                let high_next = pop_live_safe_ple_job(&mut state.high_queue);
                shared
                    .high_queue_len
                    .store(state.high_queue.len(), Ordering::Release);
                if let Some(job) = high_next {
                    break (job, SafePlePriority::High);
                }
                if let Some(job) = pop_live_safe_ple_job(&mut state.normal_queue) {
                    break (job, SafePlePriority::Normal);
                }
                state = shared.cv.wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        #[cfg(windows)]
        if job.plan.len() >= SAFE_PLE_WINDOWS_PREFETCH_MIN_ROWS
            && !job.prefetch_claimed.swap(true, Ordering::AcqRel)
        {
            prefetch_safe_ple_job_windows(&job);
        }
        match priority {
            SafePlePriority::High => run_safe_ple_job_yieldable(&job, None),
            SafePlePriority::Normal => {
                run_safe_ple_job_yieldable(&job, Some(&shared.high_queue_len))
            }
        }
    }
}

enum AsyncPleLookupInner {
    #[cfg(any(unix, windows))]
    Gguf(super::ple_pool::PleDecodeHandle),
    #[cfg(any(unix, windows))]
    SafeMmap(SafePleDecodeHandle),
    #[cfg(not(any(unix, windows)))]
    _Never(std::convert::Infallible),
}

/// Handle to an in-flight async PLE row lookup started before Layer 0 and
/// joined at Layer 1 via [`Store::finish_async_ple_lookup`].
pub struct AsyncPleLookup {
    inner: AsyncPleLookupInner,
    rows: usize,
    width: usize,
    out_is_f16: bool,
    bytes_read: u64,
}

impl AsyncPleLookup {
    /// Returns `true` when the lookup already completed synchronously or its
    /// background worker job has finished decoding.
    #[inline]
    pub fn is_done(&self) -> bool {
        match &self.inner {
            #[cfg(any(unix, windows))]
            AsyncPleLookupInner::Gguf(handle) => handle.is_done(),
            #[cfg(any(unix, windows))]
            AsyncPleLookupInner::SafeMmap(handle) => handle.is_done(),
            #[cfg(not(any(unix, windows)))]
            AsyncPleLookupInner::_Never(never) => match *never {},
        }
    }
}

/// One lookup window's Metal buffer, shared by the rows it imported. It is
/// released with its last row view, so it is charged whole until then.
pub struct WindowBank {
    pub bytes: u64,
    pub(super) views: usize,
    /// Backing `[retain, width]` decoded Metal buffer for O(1) bank-coalesced `take()`.
    pub(super) buffer: MxArray,
    /// Row ID -> slot index within `buffer` (unique per bank).
    pub(super) slots: HashMap<usize, i32>,
}

/// Concatenate a slice of arrays in bounded fan-in rounds (<= `MAX_CONCAT_FANIN`
/// inputs per MLX concat node).
fn concatenate_bounded(mut parts: Vec<MxArray>) -> Result<MxArray> {
    if parts.len() == 1 {
        return parts
            .pop()
            .ok_or_else(|| err("concatenate_bounded expected non-empty parts"));
    }
    while parts.len() > MAX_CONCAT_FANIN {
        let mut next = Vec::with_capacity(parts.len().div_ceil(MAX_CONCAT_FANIN));
        for chunk in parts.chunks(MAX_CONCAT_FANIN) {
            if chunk.len() == 1 {
                next.push(chunk[0].clone());
            } else {
                next.push(MxArray::concatenate_many(chunk.iter().collect(), Some(0))?);
            }
        }
        parts = next;
    }
    if parts.len() == 1 {
        parts
            .pop()
            .ok_or_else(|| err("concatenate_bounded expected final part"))
    } else {
        MxArray::concatenate_many(parts.iter().collect(), Some(0))
    }
}

/// Read `row_id` directly into `dst` (zero intermediate `Vec<u8>` on Unix and Windows).
fn read_row_into(
    d: &super::Tensor,
    file: &std::fs::File,
    row_id: usize,
    dst: &mut [u8],
) -> Result<()> {
    use crate::utils::gguf_read::ReadAt;
    let (offset, bytes) = d.range(row_id, 1)?;
    if dst.len() != bytes as usize {
        return Err(err("SSD row payload does not match its descriptor"));
    }
    file.read_exact_at(dst, offset).map_err(err)
}

/// One cached raw quantized row in the CUDA host-RAM row cache, with a CLOCK
/// (second-chance) reference bit set on every cache hit.
pub struct RawRowEntry {
    pub bytes: Vec<u8>,
    pub referenced: bool,
}

/// Byte cap for the CUDA host-RAM raw-row cache (`token_embd` /
/// `per_layer_token_embd`). Uses 75% of the row-cache budget up to 768 MiB
/// (3x the original 256 MiB CLOCK cap while keeping host WDDM commit bounded),
/// defaults to 256 MiB when unbounded (`0`), and respects tiny budgets
/// (`< 16 MiB`) verbatim so unit tests can exercise tight eviction bounds.
pub fn cuda_raw_rows_limit(cache_limit: u64) -> u64 {
    if cache_limit == 0 {
        256 << 20
    } else {
        let three_quarters = ((cache_limit as u128 * 3) / 4) as u64;
        three_quarters.min(768 << 20).max(cache_limit.min(16 << 20))
    }
}

/// Borrowed lookup key for `HashMap<(String, usize), RawRowEntry>` so CUDA
/// raw-row cache checks and reads allocate zero `String`s.
trait RawRowKey {
    fn raw_row_key(&self) -> (&str, usize);
}

impl RawRowKey for (String, usize) {
    fn raw_row_key(&self) -> (&str, usize) {
        (self.0.as_str(), self.1)
    }
}

struct RawRowKeyRef<'a>(&'a str, usize);

impl RawRowKey for RawRowKeyRef<'_> {
    fn raw_row_key(&self) -> (&str, usize) {
        (self.0, self.1)
    }
}

impl<'a> std::borrow::Borrow<dyn RawRowKey + 'a> for (String, usize) {
    fn borrow(&self) -> &(dyn RawRowKey + 'a) {
        self
    }
}

impl PartialEq for dyn RawRowKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.raw_row_key() == other.raw_row_key()
    }
}

impl Eq for dyn RawRowKey + '_ {}

impl std::hash::Hash for dyn RawRowKey + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (name, row) = self.raw_row_key();
        name.hash(state);
        row.hash(state);
    }
}

#[inline]
fn raw_row_get_mut<'a>(
    map: &'a mut HashMap<(String, usize), RawRowEntry>,
    name: &str,
    row_id: usize,
) -> Option<&'a mut RawRowEntry> {
    let key = RawRowKeyRef(name, row_id);
    map.get_mut(&key as &(dyn RawRowKey + '_))
}

#[inline]
pub fn raw_row_contains(
    map: &HashMap<(String, usize), RawRowEntry>,
    name: &str,
    row_id: usize,
) -> bool {
    let key = RawRowKeyRef(name, row_id);
    map.contains_key(&key as &(dyn RawRowKey + '_))
}

/// Borrowed lookup key for `HashMap<(String, usize, usize), Arc<Weight>>` so
/// decoded-row LRU presence checks allocate zero `String`s.
trait CacheKey {
    fn cache_key(&self) -> (&str, usize, usize);
}

impl CacheKey for (String, usize, usize) {
    fn cache_key(&self) -> (&str, usize, usize) {
        (self.0.as_str(), self.1, self.2)
    }
}

struct CacheKeyRef<'a>(&'a str, usize, usize);

impl CacheKey for CacheKeyRef<'_> {
    fn cache_key(&self) -> (&str, usize, usize) {
        (self.0, self.1, self.2)
    }
}

impl<'a> std::borrow::Borrow<dyn CacheKey + 'a> for (String, usize, usize) {
    fn borrow(&self) -> &(dyn CacheKey + 'a) {
        self
    }
}

impl PartialEq for dyn CacheKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.cache_key() == other.cache_key()
    }
}

impl Eq for dyn CacheKey + '_ {}

impl std::hash::Hash for dyn CacheKey + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let (name, start, rows) = self.cache_key();
        name.hash(state);
        start.hash(state);
        rows.hash(state);
    }
}

#[inline]
fn cache_contains(
    map: &HashMap<(String, usize, usize), Arc<Weight>>,
    name: &str,
    start: usize,
    rows: usize,
) -> bool {
    let key = CacheKeyRef(name, start, rows);
    map.contains_key(&key as &(dyn CacheKey + '_))
}

#[inline]
fn is_metal_q6k_embed_candidate(bank: &Weight) -> bool {
    crate::accelerator::metal_ops_available()
        && bank.bits == 6
        && bank.group == 16
        && bank.scales.is_some()
        && bank.biases.is_some()
        && (bank.mode == "q6k" || bank.mode == "q6k@t64")
}

/// 1-dispatch zero-budget Metal Q6_K embedding lookup for resident `"q6k"` or
/// `"q6k@t64"` banks. Returns `Ok(None)` when ineligible or when the Metal
/// primitive declines (e.g. non-Metal host or `MLX_METAL_RUNTIME_COMPILE=0`) so
/// callers fall back cleanly to `take` + `dense_pending()`.
fn try_q6k_embedding_lookup_bank(bank: &Weight, ids: &MxArray) -> Result<Option<MxArray>> {
    if !is_metal_q6k_embed_candidate(bank) {
        return Ok(None);
    }
    let (Some(scales), Some(biases)) = (&bank.scales, &bank.biases) else {
        return Ok(None);
    };
    if bank.values.ndim()? != 2
        || bank.values.dtype()? != crate::array::DType::Uint32
        || scales.ndim()? != 2
        || scales.dtype()? != crate::array::DType::Int8
        || biases.ndim()? != 2
        || biases.dtype()? != crate::array::DType::Float16
    {
        return Ok(None);
    }
    let vocab = bank.values.shape_at(0)?;
    let w_cols = bank.values.shape_at(1)?;
    let is_tiled64 = bank.mode == "q6k@t64";
    if vocab <= 0 || w_cols <= 0 || w_cols % 48 != 0 || (is_tiled64 && vocab % 64 != 0) {
        return Ok(None);
    }
    let k_i64 = (w_cols / 3) * 16;
    if k_i64 <= 0
        || k_i64 > i64::from(i32::MAX)
        || k_i64 % 256 != 0
        || scales.shape_at(0)? != vocab
        || scales.shape_at(1)? != k_i64 / 16
        || biases.shape_at(0)? != vocab
        || biases.shape_at(1)? != k_i64 / 256
    {
        return Ok(None);
    }
    // SAFETY: All handles are live validated `MxArray`s; `mlx_q6k_embedding_lookup`
    // returns null cleanly on non-Metal hosts or unsupported inputs/environments.
    let raw = unsafe {
        mlx_sys::mlx_q6k_embedding_lookup(
            ids.as_raw_ptr(),
            bank.values.as_raw_ptr(),
            scales.as_raw_ptr(),
            biases.as_raw_ptr(),
            is_tiled64,
            crate::array::DType::BFloat16 as i32,
            k_i64 as i32,
        )
    };
    if !raw.is_null() {
        Ok(Some(MxArray::from_handle(raw, "q6k_embedding_lookup")?))
    } else {
        Ok(None)
    }
}

impl Store {
    /// True when `name` is an inline-decodable GGUF `IQ4_NL` or `Q8_0` table
    /// (not in `self.banks`) whose rows decode directly into contiguous BF16
    /// via parallel `pread` + NEON without `Fetcher`, `KQuantRepacker` / affine
    /// repack, GPU `mlx_dequantize`, or `WindowBank` LRU churn.
    #[cfg(any(unix, windows))]
    pub fn can_direct_inline(&self, name: &str) -> bool {
        !self.banks.contains_key(name)
            && self.tensors.get(name).is_some_and(|d| {
                let block_bytes = match d.encoding {
                    super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::IQ4NL) => 18usize,
                    super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::Q8_0) => 34usize,
                    _ => return false,
                };
                let Ok(width) = d.width() else {
                    return false;
                };
                let Ok(row_bytes) = d.row_bytes() else {
                    return false;
                };
                width.is_multiple_of(32)
                    && row_bytes as usize == (width / 32) * block_bytes
                    && self.mapped_files.contains_key(&d.path)
            })
    }

    #[cfg(not(any(unix, windows)))]
    #[inline]
    pub fn can_direct_inline(&self, _name: &str) -> bool {
        false
    }

    #[cfg(any(unix, windows))]
    fn inline_ple_descriptor(
        &self,
        name: &str,
    ) -> Result<Option<(super::ple_pool::TableIdentity, usize)>> {
        if self.banks.contains_key(name) {
            return Ok(None);
        }
        let Some(d) = self.tensors.get(name) else {
            return Ok(None);
        };
        let format = match d.encoding {
            super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::IQ4NL) => {
                super::ple_pool::InlinePleFormat::Iq4Nl
            }
            super::Encoding::Gguf(crate::utils::gguf::GgufTensorType::Q8_0) => {
                super::ple_pool::InlinePleFormat::Q8_0
            }
            _ => return Ok(None),
        };
        if !self.mapped_files.contains_key(&d.path) {
            return Ok(None);
        }
        let width = d.width()?;
        let total_rows = d.rows()?;
        if !width.is_multiple_of(32) {
            return Ok(None);
        }
        let row_bytes = (width / 32) * format.block_bytes();
        if d.row_bytes()? as usize != row_bytes {
            return Ok(None);
        }
        Ok(Some((
            super::ple_pool::TableIdentity {
                path: d.path.clone(),
                table_offset: d.offset,
                format,
                width,
                row_bytes,
            },
            total_rows,
        )))
    }

    /// Return the host-pinned GGUF PLE table matching `table` when active and
    /// `table.path` is still mapped (honoring `clear_mapped_files_for_test()`).
    #[cfg(any(unix, windows))]
    #[inline]
    fn matching_pinned_ple(
        &self,
        table: &super::ple_pool::TableIdentity,
    ) -> Option<Arc<super::ple_pool::PinnedPleTable>> {
        let pinned = self.pinned_ple.get()?;
        if !self.mapped_files.contains_key(&table.path) || !pinned.matches(table) {
            return None;
        }
        Some(pinned)
    }

    /// True when parallel PLE worker threads are permitted (always `true` in
    /// production; respects `self.row_readers` in 0-worker unit tests).
    #[inline]
    pub(in super::super) fn allows_ple_workers(&self) -> bool {
        #[cfg(not(any(test, feature = "test-hooks")))]
        {
            true
        }
        #[cfg(any(test, feature = "test-hooks"))]
        {
            self.row_readers
        }
    }

    #[cfg(any(unix, windows))]
    fn safe_ple_pool(&mut self) -> Arc<SafePlePool> {
        if let Some(pool) = &self.safe_ple_pool {
            return Arc::clone(pool);
        }
        let pool = Arc::new(SafePlePool::new());
        self.safe_ple_pool = Some(Arc::clone(&pool));
        pool
    }

    /// Release oversized recycled safetensors PLE prefill decode buffers
    /// (`> 2 MiB`) once all turns have closed.
    pub(in super::super) fn trim_idle_safe_ple_buffers(&self) {
        #[cfg(any(unix, windows))]
        if let Some(pool) = &self.safe_ple_pool {
            pool.trim_idle();
        }
    }

    /// True when `name` is an `mmap`-backed safetensors PLE n-gram shard
    /// (FP8/BF16/F16, not in `self.banks`) served by single-buffer host gather.
    #[cfg(any(unix, windows))]
    pub(in super::super) fn can_direct_mmap_safe_ple(&self, name: &str) -> bool {
        !self.banks.contains_key(name)
            && name.contains(".ple_embedding.ngram_embedding.")
            && self.tensors.get(name).is_some_and(|d| {
                (matches!(d.encoding, super::Encoding::SafeFp8E4M3(_))
                    || matches!(
                        &d.encoding,
                        super::Encoding::Safe(dt) if matches!(dt.as_str(), "F8_E4M3" | "BF16" | "F16")
                    ))
                    && self.mapped_files.contains_key(&d.path)
            })
    }

    #[cfg(not(any(unix, windows)))]
    #[inline]
    pub(in super::super) fn can_direct_mmap_safe_ple(&self, _name: &str) -> bool {
        false
    }

    #[cfg(any(unix, windows))]
    fn submit_safe_ple_plan(
        &mut self,
        shard_plans: Vec<SafeShardPlan>,
        plan: Vec<(u16, u32)>,
        width: usize,
        priority: SafePlePriority,
    ) -> Result<(Arc<SafePlePool>, SafePleDecodeHandle)> {
        let total_rows = plan.len();
        let total_elems = total_rows
            .checked_mul(width)
            .ok_or_else(|| err("Sharded PLE lookup output size overflow"))?;

        let pool = self.safe_ple_pool();
        let min_chunk = if total_rows <= 512 { 16 } else { 64 };
        let workers = pool
            .worker_count()
            .max(1)
            .min(total_rows.div_ceil(min_chunk))
            .max(1);
        let chunk_rows = (total_rows / (workers * 4))
            .clamp(min_chunk, 512)
            .min(total_rows)
            .max(1);
        let total_chunks = total_rows.div_ceil(chunk_rows);

        let mut out_vec = ManuallyDrop::new(pool.take_buf(total_elems));
        let (out_ptr, out_len, out_cap) = (out_vec.as_mut_ptr(), out_vec.len(), out_vec.capacity());

        let job = Arc::new(SafePleJob {
            shards: shard_plans,
            plan,
            #[cfg(windows)]
            prefetch_claimed: AtomicBool::new(false),
            width,
            chunk_rows,
            total_chunks,
            out_ptr,
            out_len,
            out_cap,
            out_taken: AtomicBool::new(false),
            next_chunk: AtomicUsize::new(0),
            remaining_chunks: AtomicUsize::new(total_chunks),
            aborted: AtomicBool::new(false),
            done_mu: Mutex::new(false),
            done_cv: Condvar::new(),
        });

        let handle = pool.submit(job, priority);
        Ok((pool, handle))
    }

    #[cfg(any(unix, windows))]
    #[allow(clippy::type_complexity)]
    fn begin_safe_mmap_ple_pairs(
        &mut self,
        shards: &[(&str, &[(usize, usize)])],
        total_rows: usize,
        priority: SafePlePriority,
    ) -> Result<Option<(Arc<SafePlePool>, SafePleDecodeHandle, u64, usize, bool)>> {
        if total_rows == 0
            || shards.is_empty()
            || !self.allows_ple_workers()
            || shards.len() >= u16::MAX as usize
        {
            return Ok(None);
        }

        let mut width: Option<usize> = None;
        let mut out_is_f16: Option<bool> = None;
        let mut assigned_rows = 0usize;
        let mut total_bytes = 0u64;
        let mut shard_plans: Vec<SafeShardPlan> = Vec::with_capacity(shards.len());
        let mut plan: Vec<(u16, u32)> = vec![(u16::MAX, 0); total_rows];

        for &(name, pairs) in shards {
            if pairs.is_empty() {
                continue;
            }
            if self.banks.contains_key(name) {
                return Ok(None);
            }
            let d = self.descriptor(name)?;
            if d.path.as_os_str().is_empty() {
                return Ok(None);
            }
            let Some(mapped) = self.mapped_files.get(&d.path).cloned() else {
                return Ok(None);
            };
            let (decode, is_f16, elem_bytes) = match &d.encoding {
                super::Encoding::SafeFp8E4M3(lut) => {
                    (SafeRowDecode::Fp8(Arc::clone(lut)), false, 1usize)
                }
                super::Encoding::Safe(dt) if dt == "F8_E4M3" => (
                    SafeRowDecode::Fp8(Arc::clone(super::default_fp8_bf16_lut())),
                    false,
                    1usize,
                ),
                super::Encoding::Safe(dt) if dt == "BF16" => (SafeRowDecode::Bf16, false, 2usize),
                super::Encoding::Safe(dt) if dt == "F16" => (SafeRowDecode::F16, true, 2usize),
                _ => return Ok(None),
            };
            let w = d.width()?;
            let shard_rows = d.rows()?;
            let row_bytes = d.row_bytes()? as usize;
            if row_bytes == 0 || row_bytes != w.saturating_mul(elem_bytes) {
                return Ok(None);
            }
            if let Some(prev_w) = width {
                if prev_w != w {
                    return Ok(None);
                }
            } else {
                width = Some(w);
            }
            if let Some(prev_f16) = out_is_f16 {
                if prev_f16 != is_f16 {
                    return Ok(None);
                }
            } else {
                out_is_f16 = Some(is_f16);
            }
            for &(out_idx, row_id) in pairs {
                if out_idx >= total_rows || row_id >= shard_rows {
                    return Err(err("Lookup window exceeds tensor or staging bounds"));
                }
            }
            assigned_rows = assigned_rows
                .checked_add(pairs.len())
                .ok_or_else(|| err("Sharded PLE lookup row count overflow"))?;

            let shard_idx = shard_plans.len();
            let shard_u16 = shard_idx as u16;
            let offset = d.offset;
            let shard_bounds_ok = (shard_rows as u64)
                .checked_mul(row_bytes as u64)
                .and_then(|bytes| usize::try_from(bytes).ok())
                .is_some_and(|bytes| mapped.slice(offset, bytes).is_some());
            for &(out_idx, row_id) in pairs {
                if plan[out_idx].0 != u16::MAX {
                    return Ok(None);
                }
                let Ok(row_u32) = u32::try_from(row_id) else {
                    return Ok(None);
                };
                if !shard_bounds_ok {
                    let Some(byte_off) = (row_id as u64)
                        .checked_mul(row_bytes as u64)
                        .and_then(|rel| offset.checked_add(rel))
                    else {
                        return Ok(None);
                    };
                    if mapped.slice(byte_off, row_bytes).is_none() {
                        return Ok(None);
                    }
                }
                plan[out_idx] = (shard_u16, row_u32);
                total_bytes = total_bytes.saturating_add(row_bytes as u64);
            }

            shard_plans.push(SafeShardPlan {
                mapped,
                offset,
                row_bytes,
                decode,
            });
        }

        let (Some(width), Some(out_is_f16)) = (width, out_is_f16) else {
            return Ok(None);
        };
        if assigned_rows != total_rows {
            return Ok(None);
        }

        let (pool, handle) = self.submit_safe_ple_plan(shard_plans, plan, width, priority)?;
        Ok(Some((pool, handle, total_bytes, width, out_is_f16)))
    }

    /// Start an async parallel `mmap` gather + FP8/BF16/F16 decode from a
    /// pre-built output-order `plan: Vec<(shard_idx, local_row_id)>`, avoiding
    /// intermediate `by_shard` grouping and double scatter on the hot prefill path.
    pub(in super::super) fn begin_async_safe_ple_plan(
        &mut self,
        shard_names: &[&str],
        plan: Vec<(u16, u32)>,
    ) -> Result<Option<AsyncPleLookup>> {
        self.begin_async_safe_ple_plan_with_priority(shard_names, plan, SafePlePriority::Normal)
    }

    /// Priority-aware variant of [`Self::begin_async_safe_ple_plan`]: prefill
    /// uses [`SafePlePriority::Normal`], while latency-critical decode/verify
    /// trees submit at [`SafePlePriority::High`].
    pub(in super::super) fn begin_async_safe_ple_plan_with_priority(
        &mut self,
        shard_names: &[&str],
        plan: Vec<(u16, u32)>,
        priority: SafePlePriority,
    ) -> Result<Option<AsyncPleLookup>> {
        #[cfg(any(unix, windows))]
        {
            let total_rows = plan.len();
            if total_rows == 0
                || shard_names.is_empty()
                || !self.allows_ple_workers()
                || shard_names.len() >= u16::MAX as usize
            {
                return Ok(None);
            }

            let mut width: Option<usize> = None;
            let mut out_is_f16: Option<bool> = None;
            let mut shared_row_bytes: Option<usize> = None;
            let mut shard_plans: Vec<SafeShardPlan> = Vec::with_capacity(shard_names.len());
            let mut shard_rows_table: Vec<usize> = Vec::with_capacity(shard_names.len());

            for &name in shard_names {
                if self.banks.contains_key(name) {
                    return Ok(None);
                }
                let d = self.descriptor(name)?;
                if d.path.as_os_str().is_empty() {
                    return Ok(None);
                }
                let Some(mapped) = self.mapped_files.get(&d.path).cloned() else {
                    return Ok(None);
                };
                let (decode, is_f16, elem_bytes) = match &d.encoding {
                    super::Encoding::SafeFp8E4M3(lut) => {
                        (SafeRowDecode::Fp8(Arc::clone(lut)), false, 1usize)
                    }
                    super::Encoding::Safe(dt) if dt == "F8_E4M3" => (
                        SafeRowDecode::Fp8(Arc::clone(super::default_fp8_bf16_lut())),
                        false,
                        1usize,
                    ),
                    super::Encoding::Safe(dt) if dt == "BF16" => {
                        (SafeRowDecode::Bf16, false, 2usize)
                    }
                    super::Encoding::Safe(dt) if dt == "F16" => (SafeRowDecode::F16, true, 2usize),
                    _ => return Ok(None),
                };
                let w = d.width()?;
                let shard_rows = d.rows()?;
                let row_bytes = d.row_bytes()? as usize;
                if row_bytes == 0 || row_bytes != w.saturating_mul(elem_bytes) {
                    return Ok(None);
                }
                if let Some(prev_w) = width {
                    if prev_w != w {
                        return Ok(None);
                    }
                } else {
                    width = Some(w);
                }
                if let Some(prev_f16) = out_is_f16 {
                    if prev_f16 != is_f16 {
                        return Ok(None);
                    }
                } else {
                    out_is_f16 = Some(is_f16);
                }
                if let Some(prev_rb) = shared_row_bytes {
                    if prev_rb != row_bytes {
                        return Ok(None);
                    }
                } else {
                    shared_row_bytes = Some(row_bytes);
                }
                let Some(shard_total_bytes) = (shard_rows as u64)
                    .checked_mul(row_bytes as u64)
                    .and_then(|bytes| usize::try_from(bytes).ok())
                else {
                    return Ok(None);
                };
                if mapped.slice(d.offset, shard_total_bytes).is_none() {
                    return Ok(None);
                }
                shard_rows_table.push(shard_rows);
                shard_plans.push(SafeShardPlan {
                    mapped,
                    offset: d.offset,
                    row_bytes,
                    decode,
                });
            }

            let (Some(width), Some(out_is_f16), Some(row_bytes)) =
                (width, out_is_f16, shared_row_bytes)
            else {
                return Ok(None);
            };
            for &(s, r) in &plan {
                let Some(&sr) = shard_rows_table.get(s as usize) else {
                    return Err(err("Lookup window exceeds tensor or staging bounds"));
                };
                if (r as usize) >= sr {
                    return Err(err("Lookup window exceeds tensor or staging bounds"));
                }
            }

            let total_bytes = (total_rows as u64).saturating_mul(row_bytes as u64);
            let (_pool, handle) = self.submit_safe_ple_plan(shard_plans, plan, width, priority)?;
            Ok(Some(AsyncPleLookup {
                inner: AsyncPleLookupInner::SafeMmap(handle),
                rows: total_rows,
                width,
                out_is_f16,
                bytes_read: total_bytes,
            }))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (shard_names, plan, priority);
            Ok(None)
        }
    }

    /// Start an async parallel `mmap` gather + FP8/BF16/F16 decode across
    /// safetensors PLE shards on [`SafePlePool`], returning `Ok(None)` when
    /// ineligible (GPU-resident, unmapped, unsupported encoding, 0-worker mode,
    /// or non-Unix/Windows).
    ///
    /// Runs pure host CPU mmap reads + LUT decode into `Vec<u16>` on background
    /// worker threads (zero MLX/GPU calls until [`Self::finish_async_ple_lookup`]
    /// runs on the model thread).
    pub fn begin_async_sharded_ple_lookup(
        &mut self,
        shards: &[(&str, &[(usize, usize)])],
        total_rows: usize,
    ) -> Result<Option<AsyncPleLookup>> {
        #[cfg(any(unix, windows))]
        {
            let priority = if total_rows <= SAFE_PLE_HIGH_PRIORITY_MAX_ROWS {
                SafePlePriority::High
            } else {
                SafePlePriority::Normal
            };
            let Some((_pool, handle, total_bytes, width, out_is_f16)) =
                self.begin_safe_mmap_ple_pairs(shards, total_rows, priority)?
            else {
                return Ok(None);
            };
            Ok(Some(AsyncPleLookup {
                inner: AsyncPleLookupInner::SafeMmap(handle),
                rows: total_rows,
                width,
                out_is_f16,
                bytes_read: total_bytes,
            }))
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (shards, total_rows);
            Ok(None)
        }
    }

    /// True when background `Fetcher` row prefetch is unnecessary for `name`
    /// (already GPU-resident in `self.banks` or served by zero-churn inline
    /// `IQ4_NL` / `Q8_0` -> `BF16` or safetensors PLE decode).
    pub fn skips_row_prefetch(&self, name: &str) -> bool {
        self.banks.contains_key(name)
            || self.can_direct_inline(name)
            || self.can_direct_mmap_safe_ple(name)
    }

    /// Single-buffer host gather across multiple safetensors shards (e.g., 128
    /// FP8/BF16 PLE n-gram shards): reads every requested `(out_row_idx, local_row_id)`
    /// directly via `mmap` (Unix/Windows) or `cuda_raw_rows` / `Fetcher` / ascending `pread`,
    /// decodes FP8/BF16/F16 straight into ONE contiguous `u16` buffer in `out_row_idx`
    /// order using each shard's precomputed FP8->BF16 LUT, and returns ONE `MxArray`
    /// of shape `[total_rows, width]`.
    ///
    /// Returns `Ok(None)` if any shard is GPU-resident in `self.banks`, has an
    /// empty path, is not a host-readable FP8/BF16/F16 safetensors tensor, or
    /// mixes incompatible row widths/output dtypes, so callers fall back cleanly.
    pub fn lookup_sharded_rows_host(
        &mut self,
        shards: &[(&str, &[(usize, usize)])],
        total_rows: usize,
    ) -> Result<Option<MxArray>> {
        use crate::utils::gguf_read::ReadAt;

        struct ShardSpec<'a> {
            name: &'a str,
            pairs: &'a [(usize, usize)],
            path: std::path::PathBuf,
            offset: u64,
            row_bytes: usize,
            decode: SafeRowDecode,
        }

        if total_rows == 0 || shards.is_empty() {
            return Ok(None);
        }

        // Decode/verify and prefill batches (`total_rows >= 32`): when every
        // shard is `mmap`-backed and `out_idx` forms a disjoint bijection over
        // `0..total_rows`, decode in parallel on the persistent `SafePlePool`
        // with work-stealing chunks and buffer reuse.
        #[cfg(any(unix, windows))]
        if total_rows >= 32
            && let Some((pool, handle, total_bytes, width, out_is_f16)) = self
                .begin_safe_mmap_ple_pairs(
                    shards,
                    total_rows,
                    if total_rows <= SAFE_PLE_HIGH_PRIORITY_MAX_ROWS {
                        SafePlePriority::High
                    } else {
                        SafePlePriority::Normal
                    },
                )?
        {
            let out = handle.join();
            self.lookup
                .lookups
                .fetch_add(total_rows as u64, Ordering::Relaxed);
            self.count_bytes_read(total_bytes);
            let shape = [total_rows as i64, width as i64];
            let res = upload_ple_u16(&out, &shape, out_is_f16).map(Some);
            pool.recycle_buf(out);
            return res;
        }

        let mut width: Option<usize> = None;
        let mut out_is_f16: Option<bool> = None;
        let mut assigned_rows = 0usize;
        let mut specs: Vec<ShardSpec<'_>> = Vec::with_capacity(shards.len());

        for &(name, pairs) in shards {
            if pairs.is_empty() {
                continue;
            }
            if self.banks.contains_key(name) {
                return Ok(None);
            }
            let d = self.descriptor(name)?;
            if d.path.as_os_str().is_empty() {
                return Ok(None);
            }
            let (decode, is_f16, elem_bytes) = match &d.encoding {
                super::Encoding::SafeFp8E4M3(lut) => {
                    (SafeRowDecode::Fp8(Arc::clone(lut)), false, 1usize)
                }
                super::Encoding::Safe(dt) if dt == "F8_E4M3" => (
                    SafeRowDecode::Fp8(Arc::clone(super::default_fp8_bf16_lut())),
                    false,
                    1usize,
                ),
                super::Encoding::Safe(dt) if dt == "BF16" => (SafeRowDecode::Bf16, false, 2usize),
                super::Encoding::Safe(dt) if dt == "F16" => (SafeRowDecode::F16, true, 2usize),
                _ => return Ok(None),
            };
            let w = d.width()?;
            let shard_rows = d.rows()?;
            let row_bytes = d.row_bytes()? as usize;
            if row_bytes == 0 || row_bytes != w.saturating_mul(elem_bytes) {
                return Ok(None);
            }
            if let Some(prev_w) = width {
                if prev_w != w {
                    return Ok(None);
                }
            } else {
                width = Some(w);
            }
            if let Some(prev_f16) = out_is_f16 {
                if prev_f16 != is_f16 {
                    return Ok(None);
                }
            } else {
                out_is_f16 = Some(is_f16);
            }
            for &(out_idx, row_id) in pairs {
                if out_idx >= total_rows || row_id >= shard_rows {
                    return Err(err("Lookup window exceeds tensor or staging bounds"));
                }
            }
            assigned_rows = assigned_rows
                .checked_add(pairs.len())
                .ok_or_else(|| err("Sharded PLE lookup row count overflow"))?;
            specs.push(ShardSpec {
                name,
                pairs,
                path: d.path.clone(),
                offset: d.offset,
                row_bytes,
                decode,
            });
        }

        let (Some(width), Some(out_is_f16)) = (width, out_is_f16) else {
            return Ok(None);
        };
        if assigned_rows != total_rows {
            return Ok(None);
        }
        let total_elems = total_rows
            .checked_mul(width)
            .ok_or_else(|| err("Sharded PLE lookup output size overflow"))?;

        let mut stack_out = [0u16; 2048];
        let mut heap_out = if total_elems <= 2048 {
            Vec::new()
        } else {
            vec![0u16; total_elems]
        };
        let dst: &mut [u16] = if total_elems <= 2048 {
            &mut stack_out[..total_elems]
        } else {
            &mut heap_out
        };

        // `(spec_idx, out_idx, row_id)` for rows not served directly from `mmap` or `cuda_raw_rows`.
        let mut missing: Vec<(usize, usize, usize)> = Vec::new();
        #[cfg(any(unix, windows))]
        let mut mmap_lookups = 0u64;
        #[cfg(any(unix, windows))]
        let mut mmap_bytes = 0u64;

        for (spec_idx, spec) in specs.iter().enumerate() {
            #[cfg(any(unix, windows))]
            if let Some(mapped) = self.mapped_files.get(&spec.path) {
                for &(out_idx, row_id) in spec.pairs {
                    if let Some(byte_off) = (row_id as u64)
                        .checked_mul(spec.row_bytes as u64)
                        .and_then(|rel| spec.offset.checked_add(rel))
                        && let Some(src) = mapped.slice(byte_off, spec.row_bytes)
                    {
                        let dst_off = out_idx * width;
                        decode_safe_row(&spec.decode, src, &mut dst[dst_off..dst_off + width]);
                        mmap_lookups += 1;
                        mmap_bytes = mmap_bytes.saturating_add(spec.row_bytes as u64);
                    } else {
                        missing.push((spec_idx, out_idx, row_id));
                    }
                }
                continue;
            }
            for &(out_idx, row_id) in spec.pairs {
                LookupStats::count(&self.lookup.lookups);
                if let Some(entry) = raw_row_get_mut(&mut self.cuda_raw_rows, spec.name, row_id)
                    && entry.bytes.len() == spec.row_bytes
                {
                    entry.referenced = true;
                    let dst_off = out_idx * width;
                    decode_safe_row(
                        &spec.decode,
                        &entry.bytes,
                        &mut dst[dst_off..dst_off + width],
                    );
                } else {
                    LookupStats::count(&self.lookup.misses);
                    missing.push((spec_idx, out_idx, row_id));
                }
            }
        }

        #[cfg(any(unix, windows))]
        if mmap_lookups > 0 {
            self.lookup
                .lookups
                .fetch_add(mmap_lookups, Ordering::Relaxed);
            self.count_bytes_read(mmap_bytes);
        }

        if !missing.is_empty() {
            // Deduplicate `(spec_idx, row_id)` so duplicate rows are read once.
            let mut uniq_map: HashMap<(usize, usize), usize> =
                HashMap::with_capacity(missing.len());
            let mut uniq: Vec<(usize, usize, Vec<usize>)> = Vec::with_capacity(missing.len());
            for (spec_idx, out_idx, row_id) in missing {
                if let Some(&u_idx) = uniq_map.get(&(spec_idx, row_id)) {
                    uniq[u_idx].2.push(out_idx);
                } else {
                    let u_idx = uniq.len();
                    uniq_map.insert((spec_idx, row_id), u_idx);
                    uniq.push((spec_idx, row_id, vec![out_idx]));
                }
            }

            let raw_limit = self.cuda_raw_rows_budget();
            let mut need_read: Vec<usize> = Vec::new();
            if let Some(fetcher) = self.rows.as_ref() {
                let keys: Vec<(String, usize)> = uniq
                    .iter()
                    .map(|(spec_idx, row_id, _)| (specs[*spec_idx].name.to_owned(), *row_id))
                    .collect();
                let fetched = fetcher.take_many(&keys);
                for (u_idx, item) in fetched.into_iter().enumerate() {
                    let (spec_idx, row_id, ref out_indices) = uniq[u_idx];
                    let spec = &specs[spec_idx];
                    match item {
                        Some((Ok(bytes), late)) if bytes.len() == spec.row_bytes => {
                            LookupStats::count(if late {
                                &self.lookup.late
                            } else {
                                &self.lookup.prefetched
                            });
                            for &out_idx in out_indices {
                                let dst_off = out_idx * width;
                                decode_safe_row(
                                    &spec.decode,
                                    &bytes,
                                    &mut dst[dst_off..dst_off + width],
                                );
                            }
                            self.count_bytes_read(spec.row_bytes as u64);
                            self.insert_cuda_raw_row(spec.name, row_id, bytes, raw_limit);
                        }
                        other => {
                            if other.is_some() {
                                LookupStats::count(&self.lookup.late);
                            }
                            need_read.push(u_idx);
                        }
                    }
                }
            } else {
                need_read.extend(0..uniq.len());
            }

            if !need_read.is_empty() {
                // Sort ascending by `(path, byte_offset)` for sequential disk I/O.
                need_read.sort_unstable_by(|&a, &b| {
                    let (sa, ra, _) = &uniq[a];
                    let (sb, rb, _) = &uniq[b];
                    let spec_a = &specs[*sa];
                    let spec_b = &specs[*sb];
                    let off_a = spec_a.offset + (*ra as u64) * (spec_a.row_bytes as u64);
                    let off_b = spec_b.offset + (*rb as u64) * (spec_b.row_bytes as u64);
                    (&spec_a.path, off_a).cmp(&(&spec_b.path, off_b))
                });
                let mut total_read_bytes = 0u64;
                for u_idx in need_read {
                    let (spec_idx, row_id, ref out_indices) = uniq[u_idx];
                    let spec = &specs[spec_idx];
                    let byte_off = spec.offset + (row_id as u64) * (spec.row_bytes as u64);
                    let file = self.file(&spec.path)?;
                    let mut buf = vec![0u8; spec.row_bytes];
                    file.read_exact_at(&mut buf, byte_off).map_err(err)?;
                    total_read_bytes = total_read_bytes.saturating_add(spec.row_bytes as u64);
                    for &out_idx in out_indices {
                        let dst_off = out_idx * width;
                        decode_safe_row(&spec.decode, &buf, &mut dst[dst_off..dst_off + width]);
                    }
                    self.insert_cuda_raw_row(spec.name, row_id, buf, raw_limit);
                }
                self.count_bytes_read(total_read_bytes);
            }
        }

        let shape = [total_rows as i64, width as i64];
        upload_ple_u16(dst, &shape, out_is_f16).map(Some)
    }

    /// Submit a non-blocking replaceable background PLE prefetch to [`PlePool`].
    ///
    /// Small batches (`<= 512` unique rows, `<= 128 KiB`) decode into the
    /// bounded `AnchorCache`; larger batches warm the OS page cache via stack
    /// `pread` only with zero cache allocation.
    pub(in super::super) fn prefetch_ple_async(&mut self, name: &str, rows: &[usize]) {
        #[cfg(any(unix, windows))]
        {
            if rows.is_empty() {
                return;
            }
            let Ok(Some((table, total_rows))) = self.inline_ple_descriptor(name) else {
                return;
            };
            if self.matching_pinned_ple(&table).is_some() {
                // Entire raw PLE table is already pinned in host RAM; skip SSD prefetch I/O.
                return;
            }
            let filtered: Vec<usize>;
            let valid_rows: &[usize] = if rows.iter().all(|&r| r < total_rows) {
                rows
            } else {
                filtered = rows.iter().copied().filter(|&r| r < total_rows).collect();
                if filtered.is_empty() {
                    return;
                }
                &filtered
            };
            let Ok(file) = self.ple_file_for(&table.path) else {
                return;
            };
            let Ok(pool) = self.ple_pool() else {
                return;
            };
            self.ple_prefetch_gen = self.ple_prefetch_gen.wrapping_add(1);
            let generation = self.ple_prefetch_gen;
            pool.submit_prefetch(generation, file, table, valid_rows);
        }
        #[cfg(not(any(unix, windows)))]
        let _ = (name, rows);
    }

    /// Issue non-blocking prefetch hints for `rows` of a table so I/O overlaps
    /// with GPU compute.
    ///
    /// On macOS, `madvise(MADV_WILLNEED)` blocks synchronously on SSD page-ins
    /// so it is NEVER called: eligible inline PLE tables use non-blocking
    /// [`Self::prefetch_ple_async`] into `PlePool` / `AnchorCache`, and other
    /// tables are a no-op. On Linux, `madvise(MADV_WILLNEED)` remains active.
    pub fn advise_mmap_rows(&mut self, name: &str, rows: &[usize]) {
        #[cfg(target_os = "macos")]
        {
            if !rows.is_empty() && self.can_direct_inline(name) {
                self.prefetch_ple_async(name, rows);
            }
        }
        #[cfg(any(windows, all(unix, not(target_os = "macos"))))]
        {
            if rows.is_empty() || self.banks.contains_key(name) {
                return;
            }
            let Some(d) = self.tensors.get(name) else {
                return;
            };
            let Some(mapped) = self.mapped_files.get(&d.path) else {
                return;
            };
            let Ok(total_rows) = d.rows() else {
                return;
            };
            let Ok(row_bytes_u64) = d.row_bytes() else {
                return;
            };
            let Ok(row_bytes) = usize::try_from(row_bytes_u64) else {
                return;
            };
            if row_bytes == 0 {
                return;
            }
            let mut unique: Vec<usize> = rows.iter().copied().filter(|&r| r < total_rows).collect();
            if unique.is_empty() {
                return;
            }
            unique.sort_unstable();
            unique.dedup();
            let mut ranges: Vec<(u64, usize)> = Vec::with_capacity(unique.len());
            for row in unique {
                if let Some(off) = (row as u64)
                    .checked_mul(row_bytes_u64)
                    .and_then(|rel| d.offset.checked_add(rel))
                {
                    ranges.push((off, row_bytes));
                }
            }
            mapped.advise_willneed(&ranges);
        }
        #[cfg(not(any(unix, windows)))]
        let _ = (name, rows);
    }

    /// True when `name` is backed by an in-RAM [`PinnedPleTable`] whose small
    /// decode lookup (`rows <= PINNED_PLE_DECODE_SYNC_MAX_ROWS`) would execute
    /// synchronously on the caller's thread instead of on `PlePool` workers.
    ///
    /// Verify-tree callers check this before Layer 0 so pinned PLE decodes are
    /// deferred to Layer 1 (overlapping with Layer 0 GPU compute) instead of
    /// stalling Layer 0 submission on the main thread.
    pub(in crate::models::qwen4_exp) fn is_pinned_ple_sync_decode(
        &self,
        name: &str,
        rows: usize,
    ) -> bool {
        #[cfg(any(unix, windows))]
        {
            rows <= super::ple_pool::PINNED_PLE_DECODE_SYNC_MAX_ROWS
                && self
                    .inline_ple_descriptor(name)
                    .ok()
                    .flatten()
                    .is_some_and(|(table, _)| self.matching_pinned_ple(&table).is_some())
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (name, rows);
            false
        }
    }

    /// Start an async parallel positional-read + decode PLE row lookup on
    /// [`PlePool`] with explicit [`super::ple_pool::PleDecodePriority`],
    /// returning `Ok(None)` when `name` is ineligible (or on non-Unix/Windows).
    ///
    /// Preserves exact `decodedRowLookups`, `decodedRowMisses`, and `bytes_read`
    /// accounting (`self.cache`, `window_banks`, and `rows` untouched).
    #[cfg(any(unix, windows))]
    pub fn begin_async_ple_lookup_with_priority(
        &mut self,
        name: &str,
        ids: &[usize],
        priority: super::ple_pool::PleDecodePriority,
    ) -> Result<Option<AsyncPleLookup>> {
        if ids.is_empty() {
            return Ok(None);
        }
        let Some((table, total_rows)) = self.inline_ple_descriptor(name)? else {
            return Ok(None);
        };
        if ids.iter().any(|&id| id >= total_rows) {
            return Err(err("Lookup window exceeds tensor or staging bounds"));
        }
        let width = table.width;
        let row_bytes = table.row_bytes;
        let _ = ids
            .len()
            .checked_mul(width)
            .ok_or_else(|| err("Inline PLE lookup output size overflow"))?;
        let (handle, is_pinned) = if let Some(pinned) = self.matching_pinned_ple(&table) {
            let sync_max = match priority {
                super::ple_pool::PleDecodePriority::Decode => {
                    super::ple_pool::PINNED_PLE_DECODE_SYNC_MAX_ROWS
                }
                super::ple_pool::PleDecodePriority::Prefill => {
                    super::ple_pool::PINNED_PLE_SYNC_MAX_ROWS
                }
            };
            let handle = if ids.len() <= sync_max {
                let out = pinned.decode_rows_sync(ids).map_err(err)?;
                super::ple_pool::PleDecodeHandle::ready(out)
            } else {
                let pool = self.ple_pool()?;
                pool.submit_decode_pinned_with_priority(pinned, ids, priority)
                    .map_err(err)?
            };
            (handle, true)
        } else {
            let pool = self.ple_pool()?;
            (
                pool.submit_decode_with_lazy_file(
                    |path| self.ple_file_for(path),
                    err,
                    table,
                    ids,
                    priority,
                )?,
                false,
            )
        };

        // Pinned lookups decode purely from RAM (sequential file bytes were
        // already charged once when `PinnedPleTable::load_from_file` ran).
        let bytes_read = if is_pinned {
            0
        } else {
            (ids.len() as u64).saturating_mul(row_bytes as u64)
        };

        Ok(Some(AsyncPleLookup {
            inner: AsyncPleLookupInner::Gguf(handle),
            rows: ids.len(),
            width,
            out_is_f16: false,
            bytes_read,
        }))
    }

    /// Start an async parallel `pread` + NEON PLE row lookup on [`PlePool`] at
    /// [`super::ple_pool::PleDecodePriority::Decode`], returning `Ok(None)` when
    /// `name` is ineligible (or on non-Unix).
    ///
    /// Preserves exact `decodedRowLookups`, `decodedRowMisses`, and `bytes_read`
    /// accounting (`self.cache`, `window_banks`, and `rows` untouched).
    pub fn begin_async_ple_lookup(
        &mut self,
        name: &str,
        ids: &[usize],
    ) -> Result<Option<AsyncPleLookup>> {
        #[cfg(any(unix, windows))]
        {
            self.begin_async_ple_lookup_with_priority(
                name,
                ids,
                super::ple_pool::PleDecodePriority::Decode,
            )
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (name, ids);
            Ok(None)
        }
    }

    /// Join an in-flight [`AsyncPleLookup`] and materialize the contiguous
    /// `[rows, width]` `BFloat16` (or `Float16` for F16 safetensors PLE) [`MxArray`].
    pub fn finish_async_ple_lookup(&mut self, pending: AsyncPleLookup) -> Result<MxArray> {
        let shape = [pending.rows as i64, pending.width as i64];
        match pending.inner {
            #[cfg(any(unix, windows))]
            AsyncPleLookupInner::Gguf(handle) => {
                let (out, misses) = handle.join_with_stats().map_err(err)?;
                self.lookup
                    .lookups
                    .fetch_add(pending.rows as u64, Ordering::Relaxed);
                if misses > 0 {
                    self.lookup
                        .misses
                        .fetch_add(misses as u64, Ordering::Relaxed);
                }
                if pending.bytes_read > 0 {
                    self.count_bytes_read(pending.bytes_read);
                }
                let res = upload_ple_u16(&out, &shape, false);
                if let Some(pool) = &self.ple_pool {
                    pool.recycle_buf(out);
                }
                res
            }
            #[cfg(any(unix, windows))]
            AsyncPleLookupInner::SafeMmap(handle) => {
                let out = handle.join();
                self.lookup
                    .lookups
                    .fetch_add(pending.rows as u64, Ordering::Relaxed);
                self.count_bytes_read(pending.bytes_read);
                let res = upload_ple_u16(&out, &shape, pending.out_is_f16);
                if let Some(pool) = &self.safe_ple_pool {
                    pool.recycle_buf(out);
                }
                res
            }
            #[cfg(not(any(unix, windows)))]
            AsyncPleLookupInner::_Never(never) => match never {},
        }
    }

    /// Zero-churn inline `IQ4_NL` / `Q8_0` -> `BF16` decode via dedicated
    /// `ReadAt` positional reads (`F_RDAHEAD = 0` on macOS) + NEON/scalar
    /// (`PlePool` for `> 4` rows, inline stack read + `AnchorCache` check for
    /// `<= 4` rows or 0-worker test mode).
    #[cfg(any(unix, windows))]
    fn lookup_rows_mmap_inline(
        &mut self,
        name: &str,
        ids: &[usize],
        total_rows: usize,
        width: usize,
    ) -> Result<Option<MxArray>> {
        use crate::utils::gguf_read::ReadAt;
        let Some((table, desc_rows)) = self.inline_ple_descriptor(name)? else {
            return Ok(None);
        };
        if desc_rows != total_rows || table.width != width {
            return Ok(None);
        }
        let total_elems = ids
            .len()
            .checked_mul(width)
            .ok_or_else(|| err("Inline PLE lookup output size overflow"))?;

        #[cfg(not(any(test, feature = "test-hooks")))]
        let allow_workers = true;
        #[cfg(any(test, feature = "test-hooks"))]
        let allow_workers = self.row_readers;

        let priority = if ids.len() > super::ple_pool::PLE_PREFILL_CACHE_INSERT_MAX_MISSES {
            super::ple_pool::PleDecodePriority::Prefill
        } else {
            super::ple_pool::PleDecodePriority::Decode
        };

        if let Some(pinned) = self.matching_pinned_ple(&table) {
            let sync_max = match priority {
                super::ple_pool::PleDecodePriority::Decode => {
                    super::ple_pool::PINNED_PLE_DECODE_SYNC_MAX_ROWS
                }
                super::ple_pool::PleDecodePriority::Prefill => {
                    super::ple_pool::PINNED_PLE_SYNC_MAX_ROWS
                }
            };
            if ids.len() > sync_max && allow_workers {
                let Some(pending) =
                    self.begin_async_ple_lookup_with_priority(name, ids, priority)?
                else {
                    return Ok(None);
                };
                return self.finish_async_ple_lookup(pending).map(Some);
            }
            let shape = [ids.len() as i64, width as i64];
            if total_elems <= 2048 {
                let mut stack_out = [0u16; 2048];
                let dst = &mut stack_out[..total_elems];
                for (slot, &row_id) in ids.iter().enumerate() {
                    pinned
                        .decode_row_into(row_id, &mut dst[slot * width..(slot + 1) * width])
                        .map_err(err)?;
                }
                self.lookup
                    .lookups
                    .fetch_add(ids.len() as u64, Ordering::Relaxed);
                return MxArray::from_bfloat16(dst, &shape).map(Some);
            }
            let out = pinned.decode_rows_sync(ids).map_err(err)?;
            self.lookup
                .lookups
                .fetch_add(ids.len() as u64, Ordering::Relaxed);
            return upload_ple_u16(&out, &shape, false).map(Some);
        }

        if ids.len() > 4 && allow_workers {
            let Some(pending) = self.begin_async_ple_lookup_with_priority(name, ids, priority)?
            else {
                return Ok(None);
            };
            return self.finish_async_ple_lookup(pending).map(Some);
        }

        let file = self.ple_file_for(&table.path)?;
        if super::ple_pool::PleRowCache::supports_table(table.width, table.format, table.row_bytes)
            && (self.ple_pool.is_none() || (self.ple_pool_for_pinned && !self.has_pinned_ple()))
        {
            let _ = self.ple_pool();
        }
        let pool = self.ple_pool.as_ref().cloned();
        let cache = pool
            .as_ref()
            .and_then(|p| p.anchor_cache_snapshot())
            .filter(|c| c.matches_table(&table));
        let row_cache_tid = pool
            .as_ref()
            .map_or(0, |p| p.register_row_cache_table(&table));
        let row_cache_gen = pool.as_ref().map_or(0, |p| p.row_cache_admission_gen());
        let row_bytes = table.row_bytes;
        let shape = [ids.len() as i64, width as i64];
        let insert_hot = ids.len() <= super::ple_pool::PLE_PREFILL_CACHE_INSERT_MAX_MISSES;

        self.lookup
            .lookups
            .fetch_add(ids.len() as u64, Ordering::Relaxed);
        self.count_bytes_read((ids.len() as u64).saturating_mul(row_bytes as u64));

        let decode_inline_pread = |dst: &mut [u16]| -> Result<u64> {
            let mut stack_raw = [0u8; 256];
            let mut heap_raw = if row_bytes > stack_raw.len() {
                vec![0u8; row_bytes]
            } else {
                Vec::new()
            };
            let raw_buf: &mut [u8] = if row_bytes <= stack_raw.len() {
                &mut stack_raw[..row_bytes]
            } else {
                &mut heap_raw[..row_bytes]
            };
            let mut inline_misses = 0u64;
            for (slot, &row_id) in ids.iter().enumerate() {
                let dst_slice = &mut dst[slot * width..(slot + 1) * width];
                if let Some(cached) = cache.as_deref().and_then(|c| c.get_row(row_id)) {
                    dst_slice.copy_from_slice(cached);
                    continue;
                }
                if row_cache_tid != 0
                    && let Some(p) = pool.as_deref()
                    && p.row_cache_get_decoded(row_cache_tid, row_id, table.format, dst_slice)
                {
                    continue;
                }
                inline_misses += 1;
                let off = table.table_offset + (row_id as u64) * (row_bytes as u64);
                file.read_exact_at(raw_buf, off).map_err(err)?;
                table.format.decode_row(raw_buf, dst_slice);
                if row_cache_tid != 0
                    && let Some(p) = pool.as_deref()
                {
                    p.row_cache_insert_with_ref_if_gen(
                        row_cache_tid,
                        row_id,
                        raw_buf,
                        insert_hot,
                        row_cache_gen,
                    );
                }
            }
            Ok(inline_misses)
        };

        if total_elems <= 2048 {
            let mut stack_out = [0u16; 2048];
            let dst = &mut stack_out[..total_elems];
            let inline_misses = decode_inline_pread(dst)?;
            if inline_misses > 0 {
                self.lookup
                    .misses
                    .fetch_add(inline_misses, Ordering::Relaxed);
            }
            return MxArray::from_bfloat16(dst, &shape).map(Some);
        }

        let mut out = vec![0u16; total_elems];
        let inline_misses = decode_inline_pread(&mut out)?;
        if inline_misses > 0 {
            self.lookup
                .misses
                .fetch_add(inline_misses, Ordering::Relaxed);
        }
        upload_ple_u16(&out, &shape, false).map(Some)
    }

    /// Gather a bounded lookup window, sharing duplicate rows. Decoded rows
    /// use the existing Store-owned LRU and its byte accounting, so no second
    /// cache is reserved. The gather stays lazy: the layer that consumes it
    /// submits the imports and dequantizations with its own graph instead of
    /// draining the GPU at the token start.
    pub fn lookup_rows(&mut self, name: &str, ids: &[usize]) -> Result<MxArray> {
        let (total_rows, width, is_safe_mxfp8) = {
            let d = self.descriptor(name)?;
            (
                d.rows()?,
                d.width()?,
                matches!(d.encoding, super::Encoding::SafeMxfp8(_)),
            )
        };
        if ids.is_empty() || ids.iter().any(|&id| id >= total_rows) {
            return Err(err("Lookup window exceeds tensor or staging bounds"));
        }
        #[cfg(any(unix, windows))]
        if !self.banks.contains_key(name)
            && !is_safe_mxfp8
            && let Some(arr) = self.lookup_rows_mmap_inline(name, ids, total_rows, width)?
        {
            return Ok(arr);
        }
        if super::super::cuda_qwen4_fast_enabled()
            && !self.banks.contains_key(name)
            && !is_safe_mxfp8
            && (self.plan.direct || total_rows > 1024)
        {
            // Deduplicate the full `ids` slice first, then chunk only unique
            // rows within MAX_READ_BYTES and 65,535 rows so duplicate rows
            // across C=4096..8192 prefill chunks (e.g. PLE 16*M = 65K..131K)
            // are never decoded or uploaded multiple times.
            let max_rows = ((MAX_READ_BYTES / ((width as u64).saturating_mul(4).max(1))) as usize)
                .clamp(1, 65535);
            return self.lookup_rows_cuda_batched(name, ids, max_rows);
        }
        // Automatically chunk large prefill windows (e.g. M = 4096..8192) so
        // each staging batch respects `MAX_READ_BYTES` and 65,536 rows without
        // failing large prefill chunks.
        let max_rows =
            ((MAX_READ_BYTES / ((width as u64).saturating_mul(4).max(1))) as usize).clamp(1, 65536);
        if ids.len() > max_rows {
            let mut parts = Vec::with_capacity(ids.len().div_ceil(max_rows));
            for chunk in ids.chunks(max_rows) {
                parts.push(self.lookup_rows_chunk(name, chunk)?);
            }
            return concatenate_bounded(parts);
        }
        self.lookup_rows_chunk(name, ids)
    }

    /// True when `name` is backed by a row-addressable resident bank that can
    /// serve on-device `take` + optional dequantization without host readback.
    pub fn has_row_bank(&self, name: &str) -> bool {
        self.banks
            .get(name)
            .is_some_and(|bank| !bank.is_tiled64_q8() && !bank.mode.ends_with("@t64"))
    }

    /// On-device row gather from a resident row bank (`ids`: 1-D `[N]`),
    /// avoiding host readback for chained GPU draft steps.
    ///
    /// Returns `Ok(None)` when `name` has no eligible row bank or `ids` is not
    /// a non-empty 1-D array.
    ///
    /// # Dtype and bounds contract
    /// - Accepts ONLY `DType::Int32` or `DType::Uint32` indices; any other
    ///   dtype (`Float32`, `Float16`, `BFloat16`, `Uint8`, `Int8`, or MLX
    ///   dtypes outside [`crate::array::DType`] such as `Int64`/`Bool`/`Uint64`)
    ///   returns `Err(Status::InvalidArg)`.
    /// - Validates that the resident bank has `1 <= row_count <= i32::MAX`
    ///   (and matching `scales`/`biases` row counts when quantized).
    /// - Computes `valid = (0 <= ids < row_count)` on-device in the original
    ///   `ids` dtype **before** any narrowing cast to `Int32`, clamps invalid
    ///   indices to row `0` prior to `take()`, and masks any invalid output
    ///   rows to exact zero on-device with zero host synchronization.
    pub fn lookup_rows_device(&self, name: &str, ids: &MxArray) -> Result<Option<MxArray>> {
        if !self.has_row_bank(name) || ids.ndim()? != 1 {
            return Ok(None);
        }
        let n = ids.shape_at(0)?;
        if n <= 0 {
            return Ok(None);
        }
        let Some(bank) = self.banks.get(name) else {
            return Ok(None);
        };
        let dtype = ids.dtype().map_err(|e| {
            napi::Error::new(
                napi::Status::InvalidArg,
                format!("lookup_rows_device({name}): expected Int32 or Uint32 ids ({e})"),
            )
        })?;
        let row_count = bank.values.shape_at(0)?;
        if row_count <= 0 || row_count > i64::from(i32::MAX) {
            return Err(napi::Error::new(
                napi::Status::InvalidArg,
                format!("lookup_rows_device({name}): invalid resident bank row_count {row_count}"),
            ));
        }
        if let Some(ref s) = bank.scales
            && s.shape_at(0)? != row_count
        {
            return Err(napi::Error::new(
                napi::Status::InvalidArg,
                format!(
                    "lookup_rows_device({name}): bank scales row_count {} != values row_count {row_count}",
                    s.shape_at(0)?
                ),
            ));
        }
        if let Some(ref b) = bank.biases
            && b.shape_at(0)? != row_count
        {
            return Err(napi::Error::new(
                napi::Status::InvalidArg,
                format!(
                    "lookup_rows_device({name}): bank biases row_count {} != values row_count {row_count}",
                    b.shape_at(0)?
                ),
            ));
        }
        let (valid, safe_idx) = match dtype {
            crate::array::DType::Int32 => {
                let zero = MxArray::from_int32(&[0], &[1])?;
                let limit = MxArray::from_int32(&[row_count as i32], &[1])?;
                let valid = ids.greater_equal(&zero)?.logical_and(&ids.less(&limit)?)?;
                let safe_idx = valid.where_(ids, &zero)?;
                (valid, safe_idx)
            }
            crate::array::DType::Uint32 => {
                let zero = MxArray::from_uint32(&[0], &[1])?;
                let limit = MxArray::from_uint32(&[row_count as u32], &[1])?;
                let valid = ids.less(&limit)?;
                let safe_idx = valid
                    .where_(ids, &zero)?
                    .astype(crate::array::DType::Int32)?;
                (valid, safe_idx)
            }
            other => {
                return Err(napi::Error::new(
                    napi::Status::InvalidArg,
                    format!(
                        "lookup_rows_device({name}): expected Int32 or Uint32 ids, got {other:?}"
                    ),
                ));
            }
        };
        let out = if bank.scales.is_none() {
            bank.values.take(&safe_idx, 0)?
        } else if let Some(dense) = try_q6k_embedding_lookup_bank(bank, &safe_idx)? {
            dense
        } else {
            let gathered = Weight {
                values: bank.values.take(&safe_idx, 0)?,
                dense_bf16: None,
                scales: bank
                    .scales
                    .as_ref()
                    .map(|s| s.take(&safe_idx, 0))
                    .transpose()?,
                biases: bank
                    .biases
                    .as_ref()
                    .map(|b| b.take(&safe_idx, 0))
                    .transpose()?,
                qlinear: None,
                ..(**bank).clone()
            };
            gathered.dense_pending()?
        };
        let out_ndim = out.ndim()? as usize;
        if out_ndim == 0 {
            return Err(napi::Error::new(
                napi::Status::InvalidArg,
                format!("lookup_rows_device({name}): unexpected 0-D gather output"),
            ));
        }
        let mut mask_shape = vec![1i64; out_ndim];
        mask_shape[0] = n;
        let zero_shape = vec![1i64; out_ndim];
        let valid_mask = valid.reshape(&mask_shape)?;
        let zero_row = MxArray::zeros(&zero_shape, Some(out.dtype()?))?;
        let masked = valid_mask.where_(&out, &zero_row)?;
        self.lookup.lookups.fetch_add(n as u64, Ordering::Relaxed);
        Ok(Some(masked))
    }

    fn lookup_rows_chunk(&mut self, name: &str, ids: &[usize]) -> Result<MxArray> {
        // Single-row warm-LRU fast path (e.g. decode `embed_token`): avoids
        // `Tensor::clone()`, `HashMap`, and `Vec` allocations while preserving
        // exact lookup stats and LRU touch semantics.
        if ids.len() == 1 && !self.banks.contains_key(name) {
            let key = (name.to_owned(), ids[0], 1);
            if let Some(w) = self.cache.get(&key).cloned() {
                LookupStats::count(&self.lookup.lookups);
                if !self.protected.contains(&key) {
                    self.touch(key);
                }
                return w.dense_pending();
            }
        }

        // 1-dispatch zero-budget Metal Q6_K fast path (row-major `"q6k"` or
        // `"q6k@t64"`): gathers all `ids` directly without dedup, `HashMap`,
        // second `take()`, or binding the full 418+ MB table against MLX's
        // Metal CB resource-bytes budget.
        if let Some(bank) = self.banks.get(name)
            && is_metal_q6k_embed_candidate(bank)
            && ids.iter().all(|&id| id <= i32::MAX as usize)
        {
            let mut stack_ids = [0i32; 64];
            let heap_ids: Vec<i32>;
            let ids_slice: &[i32] = if ids.len() <= stack_ids.len() {
                for (dst, &id) in stack_ids[..ids.len()].iter_mut().zip(ids) {
                    *dst = id as i32;
                }
                &stack_ids[..ids.len()]
            } else {
                heap_ids = ids.iter().map(|&id| id as i32).collect();
                &heap_ids
            };
            let idx_arr = MxArray::from_int32(ids_slice, &[ids_slice.len() as i64])?;
            if let Some(dense) = try_q6k_embedding_lookup_bank(bank, &idx_arr)? {
                self.lookup
                    .lookups
                    .fetch_add(ids.len() as u64, Ordering::Relaxed);
                return Ok(dense);
            }
        }

        // 1. Deduplicate `ids` in one pass into `unique_ids` and `order`.
        let mut unique_ids: Vec<usize> = Vec::with_capacity(ids.len());
        let mut order: Vec<i32> = Vec::with_capacity(ids.len());
        let mut identity = true;
        if ids.len() <= 32 {
            for (pos, &id) in ids.iter().enumerate() {
                let slot = if let Some(idx) = unique_ids.iter().position(|&u| u == id) {
                    identity = false;
                    idx as i32
                } else {
                    let slot = unique_ids.len() as i32;
                    if slot as usize != pos {
                        identity = false;
                    }
                    unique_ids.push(id);
                    slot
                };
                order.push(slot);
            }
        } else {
            let mut unique_map: HashMap<usize, i32> = HashMap::with_capacity(ids.len());
            for (pos, &id) in ids.iter().enumerate() {
                let slot = if let Some(&slot) = unique_map.get(&id) {
                    identity = false;
                    slot
                } else {
                    let slot = unique_ids.len() as i32;
                    if slot as usize != pos {
                        identity = false;
                    }
                    unique_ids.push(id);
                    unique_map.insert(id, slot);
                    slot
                };
                order.push(slot);
            }
        }

        // Fast path for tensors fully resident in `self.banks`: 1 take + 1 dequant
        // instead of per-row slice + dequant + N-way concat.
        if let Some(bank) = self.banks.get(name).cloned() {
            for _ in &unique_ids {
                LookupStats::count(&self.lookup.lookups);
            }
            if bank.scales.is_none() {
                let all_ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
                return bank
                    .values
                    .take(&MxArray::from_int32(&all_ids, &[all_ids.len() as i64])?, 0);
            }
            let uniq_i32: Vec<i32> = unique_ids.iter().map(|&id| id as i32).collect();
            let idx_arr = MxArray::from_int32(&uniq_i32, &[uniq_i32.len() as i64])?;
            let gathered = Weight {
                values: bank.values.take(&idx_arr, 0)?,
                dense_bf16: None,
                scales: bank
                    .scales
                    .as_ref()
                    .map(|s| s.take(&idx_arr, 0))
                    .transpose()?,
                biases: bank
                    .biases
                    .as_ref()
                    .map(|b| b.take(&idx_arr, 0))
                    .transpose()?,
                qlinear: None,
                ..(*bank).clone()
            };
            let dense = gathered.dense_pending()?;
            return if identity {
                Ok(dense)
            } else {
                dense.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
            };
        }

        // 2. Partition `unique_ids` into cached hits (grouped by `bank_id` for
        //    coalesced `bank.buffer.take`) and misses.
        let mut bank_hits: HashMap<u64, Vec<(usize, i32, MxArray)>> = HashMap::new();
        let mut bank_buffers: HashMap<u64, MxArray> = HashMap::new();
        let mut bank_order: Vec<u64> = Vec::new();
        let mut standalone_hits: Vec<(usize, MxArray)> = Vec::new();
        let mut hit_rows: Vec<usize> = Vec::new();
        let mut miss_ids: Vec<(usize, usize)> = Vec::new();
        let mut cache_key = (name.to_owned(), 0usize, 1usize);

        for (unique_slot, &row_id) in unique_ids.iter().enumerate() {
            LookupStats::count(&self.lookup.lookups);
            cache_key.1 = row_id;
            if let Some(w) = self.cache.get(&cache_key).cloned() {
                if !self.protected.contains(&cache_key) {
                    hit_rows.push(row_id);
                }
                if let Some(&bank_id) = self.row_bank.get(&cache_key)
                    && let Some(bank) = self.window_banks.get(&bank_id)
                    && let Some(&slot_in_bank) = bank.slots.get(&row_id)
                {
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        bank_buffers.entry(bank_id)
                    {
                        entry.insert(bank.buffer.clone());
                        bank_order.push(bank_id);
                    }
                    bank_hits.entry(bank_id).or_default().push((
                        unique_slot,
                        slot_in_bank,
                        w.values.clone(),
                    ));
                } else {
                    standalone_hits.push((unique_slot, w.dense_pending()?));
                }
            } else {
                LookupStats::count(&self.lookup.misses);
                miss_ids.push((unique_slot, row_id));
            }
        }

        // Touch hits before any eviction so rows hit by this window stay ahead
        // of stale entries from older windows.
        for row_id in hit_rows {
            self.touch((name.to_owned(), row_id, 1));
        }

        // 3. Batched raw-byte gather + ONE `import_bytes` + ONE `dense_pending()`
        //    for ALL `M = miss_ids.len()` misses.
        let miss_count = miss_ids.len();
        let mut fresh_opt: Option<MxArray> = None;

        if miss_count > 0 {
            let d = self.descriptor(name)?.clone();
            let row_bytes = d.row_bytes()? as usize;
            let total_raw_bytes = (miss_count as u64).saturating_mul(row_bytes as u64);

            // Check active memory budget and macOS growth headroom ONCE for the batch.
            if let Some(limit) =
                self.active_limit(crate::cache_limit::coordinator().registered_pool_bytes())
            {
                super::super::memory::check_active_memory_budget(
                    limit,
                    crate::array::memory::anonymous_active_memory,
                    crate::array::memory::cache_memory_bytes,
                    crate::array::memory::trim_cache,
                    std::thread::sleep,
                )?;
            }
            super::super::memory::maintain_freelist(self.plan.physical_bytes);
            if cfg!(target_os = "macos") && self.growth_bytes >= 256 << 20 {
                super::super::memory::check_growth_headroom(self.plan.use_direct_turn_floor())?;
                self.growth_bytes = 0;
            }

            let mut raw_buf = vec![0u8; miss_count.saturating_mul(row_bytes)];

            // Pull any prefetched rows from `self.rows` via O(N) `take_many`.
            let mut need_read: Vec<(usize, usize)> = Vec::new();
            if let Some(fetcher) = self.rows.as_ref() {
                let keys: Vec<(String, usize)> = miss_ids
                    .iter()
                    .map(|&(_, row_id)| (name.to_string(), row_id))
                    .collect();
                let fetched = fetcher.take_many(&keys);
                for (miss_idx, (&(_, row_id), item)) in miss_ids.iter().zip(fetched).enumerate() {
                    match item {
                        Some((Ok(bytes), late)) if bytes.len() == row_bytes => {
                            LookupStats::count(if late {
                                &self.lookup.late
                            } else {
                                &self.lookup.prefetched
                            });
                            let dst = miss_idx * row_bytes;
                            raw_buf[dst..dst + row_bytes].copy_from_slice(&bytes);
                        }
                        other => {
                            if other.is_some() {
                                LookupStats::count(&self.lookup.late);
                            }
                            need_read.push((miss_idx, row_id));
                        }
                    }
                }
            } else {
                need_read.extend(
                    miss_ids
                        .iter()
                        .enumerate()
                        .map(|(miss_idx, &(_, row_id))| (miss_idx, row_id)),
                );
            }

            if !need_read.is_empty() {
                // Sort ascending by row_id (= ascending file offset) for sequential I/O.
                need_read.sort_unstable_by_key(|&(_, row_id)| row_id);

                #[cfg(not(any(test, feature = "test-hooks")))]
                let allow_workers = true;
                #[cfg(any(test, feature = "test-hooks"))]
                let allow_workers = self.row_readers;

                // Fast zero-syscall mmap gather when the tensor's shard is mapped
                // (e.g. `per_layer_token_embd.weight`): avoids `Fetcher` mutex /
                // condvar wakeups, `Job` heap allocations, and `pread` syscalls.
                #[cfg(unix)]
                if let Some(mapped) = self.mapped_files.get(&d.path).cloned() {
                    let mut fallback = Vec::new();
                    if need_read.len() <= 256 || !allow_workers {
                        for &(miss_idx, row_id) in &need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && let Some(src) = mapped.slice(offset, row_bytes)
                            {
                                let dst = miss_idx * row_bytes;
                                raw_buf[dst..dst + row_bytes].copy_from_slice(src);
                            } else {
                                fallback.push((miss_idx, row_id));
                            }
                        }
                    } else {
                        let mut ranges: Vec<(usize, u64)> = Vec::with_capacity(need_read.len());
                        for &(miss_idx, row_id) in &need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && mapped.slice(offset, row_bytes).is_some()
                            {
                                ranges.push((miss_idx, offset));
                            } else {
                                fallback.push((miss_idx, row_id));
                            }
                        }
                        if !ranges.is_empty() {
                            let mut scratch = vec![0u8; ranges.len().saturating_mul(row_bytes)];
                            let workers = 16usize.min(ranges.len().div_ceil(64)).max(1);
                            let chunk_rows = ranges.len().div_ceil(workers);
                            let mapped_ref = &mapped;
                            std::thread::scope(|scope| {
                                for (r_chunk, s_chunk) in ranges
                                    .chunks(chunk_rows)
                                    .zip(scratch.chunks_mut(chunk_rows * row_bytes))
                                {
                                    scope.spawn(move || {
                                        for (i, &(_, offset)) in r_chunk.iter().enumerate() {
                                            if let Some(src) = mapped_ref.slice(offset, row_bytes) {
                                                let off = i * row_bytes;
                                                s_chunk[off..off + row_bytes].copy_from_slice(src);
                                            }
                                        }
                                    });
                                }
                            });
                            for (i, &(miss_idx, _)) in ranges.iter().enumerate() {
                                let src = i * row_bytes;
                                let dst = miss_idx * row_bytes;
                                raw_buf[dst..dst + row_bytes]
                                    .copy_from_slice(&scratch[src..src + row_bytes]);
                            }
                        }
                    }
                    need_read = fallback;
                }

                if allow_workers && need_read.len() >= 32 {
                    if self.rows.is_none() {
                        self.rows = Some(
                            Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending))
                                .map_err(err)?,
                        );
                    }
                    let file = self.file(&d.path)?;
                    let path = self.path_arc(&d.path);
                    let mut jobs = Vec::with_capacity(need_read.len());
                    let mut keys = Vec::with_capacity(need_read.len());
                    for &(_, row_id) in &need_read {
                        let (offset, len) = d.range(row_id, 1)?;
                        let key = (name.to_string(), row_id);
                        jobs.push(Job {
                            key: key.clone(),
                            file: Arc::clone(&file),
                            path: Some(Arc::clone(&path)),
                            offset,
                            len: len as usize,
                        });
                        keys.push(key);
                    }
                    if let Some(fetcher) = self.rows.as_ref() {
                        fetcher.request(jobs);
                        let got = fetcher.take_many(&keys);
                        let mut fallback = Vec::new();
                        for (&(miss_idx, row_id), item) in need_read.iter().zip(got) {
                            match item {
                                Some((Ok(bytes), _)) if bytes.len() == row_bytes => {
                                    let dst = miss_idx * row_bytes;
                                    raw_buf[dst..dst + row_bytes].copy_from_slice(&bytes);
                                }
                                _ => fallback.push((miss_idx, row_id)),
                            }
                        }
                        need_read = fallback;
                    }
                }

                if !need_read.is_empty() {
                    let file = self.file(&d.path)?;
                    for (miss_idx, row_id) in need_read {
                        let dst = miss_idx * row_bytes;
                        read_row_into(&d, &file, row_id, &mut raw_buf[dst..dst + row_bytes])?;
                    }
                }
            }

            // ONE import + ONE lazy dequantization for all `M` misses.
            let (fresh, extra_scale_bytes) = if let super::Encoding::SafeMxfp8(sc) = &d.encoding {
                use crate::utils::gguf_read::ReadAt;
                let width = d.width()?;
                if !width.is_multiple_of(32) {
                    return Err(err("SSD MXFP8 tensor width must be divisible by 32"));
                }
                let scale_row_bytes = width / 32;
                let mut scale_buf = vec![0u8; miss_count.saturating_mul(scale_row_bytes)];
                let scale_file = self.file(&sc.path)?;
                let mut sorted_misses: Vec<(usize, usize)> = miss_ids
                    .iter()
                    .enumerate()
                    .map(|(miss_idx, &(_, row_id))| (miss_idx, row_id))
                    .collect();
                sorted_misses.sort_unstable_by_key(|&(_, row_id)| row_id);
                for (miss_idx, row_id) in sorted_misses {
                    let (sc_off, sc_bytes) = d.mxfp8_scales_range(sc, row_id, 1)?;
                    if sc_bytes as usize != scale_row_bytes {
                        return Err(err("SSD MXFP8 scale row size mismatch"));
                    }
                    let dst = miss_idx * scale_row_bytes;
                    scale_file
                        .read_exact_at(&mut scale_buf[dst..dst + scale_row_bytes], sc_off)
                        .map_err(err)?;
                }
                let fresh = d
                    .import_mxfp8_bytes(&raw_buf, &scale_buf, miss_count, false)?
                    .dense_pending()?;
                (fresh, scale_buf.len() as u64)
            } else {
                let fresh = d
                    .import_bytes_with_cache(&raw_buf, miss_count, false)?
                    .dense_pending()?;
                (fresh, 0u64)
            };
            self.count_bytes_read(total_raw_bytes.saturating_add(extra_scale_bytes));

            let total_fresh_bytes = array_bytes(&fresh)?;
            let row_decoded_bytes = total_fresh_bytes / (miss_count as u64);
            self.growth_bytes += total_fresh_bytes;

            // 4. Exact LRU eviction & `WindowBank` insertion matching sequential
            //    per-row eviction semantics (preserving every `weights/tests.rs` invariant).
            let evict_target = self
                .cache_limit
                .saturating_sub(self.import_staging_bytes()?);
            let non_evictable = self
                .bank_bytes
                .saturating_add(self.slot_bytes)
                .saturating_add(self.protected_bytes);
            if non_evictable > evict_target {
                self.evict_to(evict_target)?;
            }
            let room = evict_target.saturating_sub(non_evictable);
            let max_surviving = room
                .checked_div(row_decoded_bytes)
                .map_or(miss_count, |n| n as usize + 1);
            let retain = miss_count.min(max_surviving);
            let dropped = miss_count - retain;
            let target_before =
                evict_target.saturating_sub((retain.saturating_sub(1) as u64) * row_decoded_bytes);
            self.evict_to(target_before)?;

            if dropped > 0 {
                self.lookup
                    .evicted_rows
                    .fetch_add(dropped as u64, Ordering::Relaxed);
                self.lookup
                    .evicted_row_bytes
                    .fetch_add((dropped as u64) * row_decoded_bytes, Ordering::Relaxed);
            }

            if retain == 1 {
                let (_, row_id) = miss_ids[miss_count - 1];
                let single = if miss_count == 1 {
                    fresh.clone()
                } else {
                    fresh
                        .slice_axis(0, (miss_count - 1) as i64, miss_count as i64)?
                        .deep_copy()?
                };
                let single_bytes = array_bytes(&single)?;
                let key = (name.to_string(), row_id, 1);
                self.cache.insert(
                    key,
                    Arc::new(Weight {
                        values: single,
                        dense_bf16: None,
                        scales: None,
                        biases: None,
                        group: 0,
                        bits: 0,
                        mode: String::new(),
                        q8_symmetric_128: false,
                        qlinear: None,
                    }),
                );
                self.cache_bytes += single_bytes;
                self.peak_cache_bytes = self.peak_cache_bytes.max(self.cache_bytes);
            } else if retain > 1 {
                let bank_buf = if retain == miss_count {
                    fresh.clone()
                } else {
                    fresh
                        .slice_axis(0, dropped as i64, miss_count as i64)?
                        .deep_copy()?
                };
                let bank_bytes = array_bytes(&bank_buf)?;
                let bank_id = self.next_window_bank;
                self.next_window_bank += 1;
                let mut slots = HashMap::with_capacity(retain);
                for (i, &(_, row_id)) in miss_ids[dropped..].iter().enumerate() {
                    let key = (name.to_string(), row_id, 1);
                    let view = bank_buf.slice_axis(0, i as i64, i as i64 + 1)?;
                    self.cache.insert(
                        key.clone(),
                        Arc::new(Weight {
                            values: view,
                            dense_bf16: None,
                            scales: None,
                            biases: None,
                            group: 0,
                            bits: 0,
                            mode: String::new(),
                            q8_symmetric_128: false,
                            qlinear: None,
                        }),
                    );
                    self.row_bank.insert(key, bank_id);
                    slots.insert(row_id, i as i32);
                }
                self.window_banks.insert(
                    bank_id,
                    WindowBank {
                        bytes: bank_bytes,
                        views: retain,
                        buffer: bank_buf,
                        slots,
                    },
                );
                self.cache_bytes += bank_bytes;
                self.peak_cache_bytes = self.peak_cache_bytes.max(self.cache_bytes);
            }

            // Re-touch every live row of this window in `unique_ids` order so
            // relative LRU recency between hits and misses matches sequential order.
            for &row_id in &unique_ids {
                cache_key.1 = row_id;
                if self.cache.contains_key(&cache_key) && !self.protected.contains(&cache_key) {
                    self.touch(cache_key.clone());
                }
            }

            fresh_opt = Some(fresh);
        }

        // 5. Bank-coalesced gather (ZERO 16k-input `concatenate_many`!).
        let hits_count = unique_ids.len() - miss_count;

        // Fast path A (cold prefill: 0 hits): `fresh` already holds all `U` unique rows in order.
        if hits_count == 0 {
            let fresh = fresh_opt.ok_or_else(|| err("Lookup missed all rows without batch"))?;
            return if identity {
                Ok(fresh)
            } else {
                fresh.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
            };
        }

        // Fast path B (all warm hits from 1 WindowBank, 0 misses, 0 standalone hits):
        if miss_count == 0 && standalone_hits.is_empty() && bank_order.len() == 1 {
            let bank_id = bank_order[0];
            let hit_list = &bank_hits[&bank_id];
            if hit_list.len() == 1 && order.len() == 1 {
                return Ok(hit_list[0].2.clone());
            }
            let mut slot_of_unique = vec![0i32; unique_ids.len()];
            for &(unique_slot, slot_in_bank, _) in hit_list {
                slot_of_unique[unique_slot] = slot_in_bank;
            }
            let bank_order_ids: Vec<i32> =
                order.iter().map(|&u| slot_of_unique[u as usize]).collect();
            let bank_buf = &bank_buffers[&bank_id];
            return bank_buf.take(
                &MxArray::from_int32(&bank_order_ids, &[bank_order_ids.len() as i64])?,
                0,
            );
        }

        // Fast path C (1 standalone hit, 0 misses, 0 banked hits, 1 output row):
        if miss_count == 0
            && bank_order.is_empty()
            && standalone_hits.len() == 1
            && order.len() == 1
        {
            return standalone_hits
                .pop()
                .map(|(_, view)| view)
                .ok_or_else(|| err("Lookup missing standalone hit"));
        }
        // General path: 1 `fresh` + 1 coalesced `take()` per multi-hit bank + standalone views.
        let mut parts: Vec<MxArray> = Vec::with_capacity(
            usize::from(fresh_opt.is_some()) + bank_order.len() + standalone_hits.len(),
        );
        let mut unique_pos = vec![0i32; unique_ids.len()];
        let mut offset = 0i32;

        if let Some(fresh) = fresh_opt {
            for (miss_idx, &(unique_slot, _)) in miss_ids.iter().enumerate() {
                unique_pos[unique_slot] = offset + miss_idx as i32;
            }
            offset += miss_count as i32;
            parts.push(fresh);
        }

        for bank_id in bank_order {
            let mut hit_list = bank_hits.remove(&bank_id).unwrap_or_default();
            if hit_list.len() == 1 {
                if let Some((unique_slot, _, view)) = hit_list.pop() {
                    unique_pos[unique_slot] = offset;
                    offset += 1;
                    parts.push(view);
                }
            } else if !hit_list.is_empty() {
                let bank_slots: Vec<i32> = hit_list.iter().map(|&(_, s, _)| s).collect();
                let bank_buf = &bank_buffers[&bank_id];
                let gathered = bank_buf.take(
                    &MxArray::from_int32(&bank_slots, &[bank_slots.len() as i64])?,
                    0,
                )?;
                for (j, &(unique_slot, _, _)) in hit_list.iter().enumerate() {
                    unique_pos[unique_slot] = offset + j as i32;
                }
                offset += hit_list.len() as i32;
                parts.push(gathered);
            }
        }

        for (unique_slot, view) in standalone_hits {
            unique_pos[unique_slot] = offset;
            offset += 1;
            parts.push(view);
        }

        let window = concatenate_bounded(parts)?;
        let final_order: Vec<i32> = order.iter().map(|&u| unique_pos[u as usize]).collect();
        if final_order.len() == offset as usize
            && final_order.iter().enumerate().all(|(i, &p)| p == i as i32)
        {
            Ok(window)
        } else {
            window.take(
                &MxArray::from_int32(&final_order, &[final_order.len() as i64])?,
                0,
            )
        }
    }

    /// CUDA batched row gather: deduplicates the full `ids` slice first,
    /// collects raw quantized bytes for every unique row (from the host raw-row
    /// cache via `&str` lookup, parallel `Fetcher::take_many`, or ascending
    /// pread), packs unique rows into bounded chunks of at most `max_rows`, and
    /// runs `import_bytes` + GPU `dequantize` only on unique rows.
    pub fn lookup_rows_cuda_batched(
        &mut self,
        name: &str,
        ids: &[usize],
        max_rows: usize,
    ) -> Result<MxArray> {
        let d = self.descriptor(name)?.clone();
        let row_bytes = d.row_bytes()? as usize;
        let max_rows = max_rows.max(1);

        let init_cap = ids.len().min(65536);
        let mut unique_map: HashMap<usize, i32> = HashMap::with_capacity(init_cap);
        let mut unique_ids: Vec<usize> = Vec::with_capacity(init_cap);
        let mut order: Vec<i32> = Vec::with_capacity(ids.len());
        let mut identity = true;
        for (pos, &id) in ids.iter().enumerate() {
            let slot = if let Some(&slot) = unique_map.get(&id) {
                identity = false;
                slot
            } else {
                let slot = i32::try_from(unique_ids.len())
                    .map_err(|_| err("CUDA batched lookup unique row count exceeds i32"))?;
                if slot as usize != pos {
                    identity = false;
                }
                unique_ids.push(id);
                unique_map.insert(id, slot);
                slot
            };
            order.push(slot);
        }

        let num_unique = unique_ids.len();
        let num_chunks = num_unique.div_ceil(max_rows);
        let mut flats: Vec<(usize, Vec<u8>)> = (0..num_chunks)
            .map(|c| {
                let start = c * max_rows;
                let chunk_rows = (num_unique - start).min(max_rows);
                (chunk_rows, vec![0u8; chunk_rows.saturating_mul(row_bytes)])
            })
            .collect();

        let mut missing: Vec<(usize, usize)> = Vec::new();
        for (slot, &row_id) in unique_ids.iter().enumerate() {
            LookupStats::count(&self.lookup.lookups);
            if let Some(entry) = raw_row_get_mut(&mut self.cuda_raw_rows, name, row_id)
                && entry.bytes.len() == row_bytes
            {
                entry.referenced = true;
                let c = slot / max_rows;
                let off = (slot % max_rows) * row_bytes;
                flats[c].1[off..off + row_bytes].copy_from_slice(&entry.bytes);
            } else {
                LookupStats::count(&self.lookup.misses);
                missing.push((slot, row_id));
            }
        }

        if !missing.is_empty() {
            let fetched = if let Some(fetcher) = self.rows.as_ref() {
                let keys: Vec<(String, usize)> = missing
                    .iter()
                    .map(|&(_, row_id)| (name.to_string(), row_id))
                    .collect();
                Some(fetcher.take_many(&keys))
            } else {
                None
            };

            let mut need_read: Vec<(usize, usize)> = Vec::new();
            let raw_limit = self.cuda_raw_rows_budget();

            let mut ready_rows: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(missing.len());
            if let Some(fetched) = fetched {
                for (&(slot, row_id), item) in missing.iter().zip(fetched) {
                    match item {
                        Some((Ok(bytes), late)) if bytes.len() == row_bytes => {
                            LookupStats::count(if late {
                                &self.lookup.late
                            } else {
                                &self.lookup.prefetched
                            });
                            ready_rows.push((slot, row_id, bytes));
                        }
                        other => {
                            if other.is_some() {
                                LookupStats::count(&self.lookup.late);
                            }
                            need_read.push((slot, row_id));
                        }
                    }
                }
            } else {
                need_read.extend_from_slice(&missing);
            }

            if !need_read.is_empty() {
                need_read.sort_unstable_by_key(|&(_, row_id)| row_id);
                #[cfg(not(any(test, feature = "test-hooks")))]
                let allow_workers = true;
                #[cfg(any(test, feature = "test-hooks"))]
                let allow_workers = self.row_readers;

                #[cfg(unix)]
                if let Some(mapped) = self.mapped_files.get(&d.path).cloned() {
                    let mut fallback = Vec::new();
                    if need_read.len() <= 256 || !allow_workers {
                        for (slot, row_id) in need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && let Some(src) = mapped.slice(offset, row_bytes)
                            {
                                ready_rows.push((slot, row_id, src.to_vec()));
                            } else {
                                fallback.push((slot, row_id));
                            }
                        }
                    } else {
                        let mut ranges: Vec<(usize, usize, u64)> =
                            Vec::with_capacity(need_read.len());
                        for (slot, row_id) in need_read {
                            let (offset, len) = d.range(row_id, 1)?;
                            if len as usize == row_bytes
                                && mapped.slice(offset, row_bytes).is_some()
                            {
                                ranges.push((slot, row_id, offset));
                            } else {
                                fallback.push((slot, row_id));
                            }
                        }
                        if !ranges.is_empty() {
                            let mut scratch = vec![0u8; ranges.len().saturating_mul(row_bytes)];
                            let workers = 16usize.min(ranges.len().div_ceil(64)).max(1);
                            let chunk_rows = ranges.len().div_ceil(workers);
                            let mapped_ref = &mapped;
                            std::thread::scope(|scope| {
                                for (r_chunk, s_chunk) in ranges
                                    .chunks(chunk_rows)
                                    .zip(scratch.chunks_mut(chunk_rows * row_bytes))
                                {
                                    scope.spawn(move || {
                                        for (i, &(_, _, offset)) in r_chunk.iter().enumerate() {
                                            if let Some(src) = mapped_ref.slice(offset, row_bytes) {
                                                let off = i * row_bytes;
                                                s_chunk[off..off + row_bytes].copy_from_slice(src);
                                            }
                                        }
                                    });
                                }
                            });
                            for (i, &(slot, row_id, _)) in ranges.iter().enumerate() {
                                let src = i * row_bytes;
                                ready_rows.push((
                                    slot,
                                    row_id,
                                    scratch[src..src + row_bytes].to_vec(),
                                ));
                            }
                        }
                    }
                    need_read = fallback;
                }

                if allow_workers && need_read.len() >= 8 {
                    if self.rows.is_none() {
                        self.rows = Some(
                            Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending))
                                .map_err(err)?,
                        );
                    }
                    let file = self.file(&d.path)?;
                    let path = self.path_arc(&d.path);
                    let mut jobs = Vec::with_capacity(need_read.len());
                    let mut keys = Vec::with_capacity(need_read.len());
                    for &(_, row_id) in &need_read {
                        let (offset, len) = d.range(row_id, 1)?;
                        let key = (name.to_string(), row_id);
                        jobs.push(Job {
                            key: key.clone(),
                            file: Arc::clone(&file),
                            path: Some(Arc::clone(&path)),
                            offset,
                            len: len as usize,
                        });
                        keys.push(key);
                    }
                    if let Some(fetcher) = self.rows.as_ref() {
                        fetcher.request(jobs);
                        let got = fetcher.take_many(&keys);
                        let mut fallback = Vec::new();
                        for (&(slot, row_id), item) in need_read.iter().zip(got) {
                            match item {
                                Some((Ok(bytes), _)) if bytes.len() == row_bytes => {
                                    ready_rows.push((slot, row_id, bytes));
                                }
                                _ => fallback.push((slot, row_id)),
                            }
                        }
                        need_read = fallback;
                    }
                }
                if !need_read.is_empty() {
                    let file = self.file(&d.path)?;
                    for (slot, row_id) in need_read {
                        let bytes = d.read_rows(&file, row_id, 1)?;
                        ready_rows.push((slot, row_id, bytes));
                    }
                }
            }

            let total_read_bytes = (ready_rows.len() as u64).saturating_mul(row_bytes as u64);
            self.count_bytes_read(total_read_bytes);

            for (slot, row_id, bytes) in ready_rows {
                let c = slot / max_rows;
                let off = (slot % max_rows) * row_bytes;
                flats[c].1[off..off + row_bytes].copy_from_slice(&bytes);
                self.insert_cuda_raw_row(name, row_id, bytes, raw_limit);
            }
        }

        let dense = if flats.len() == 1 {
            let (chunk_rows, flat) = &flats[0];
            d.import_bytes_with_cache(flat, *chunk_rows, false)?
                .dense_pending()?
        } else {
            let mut parts = Vec::with_capacity(flats.len());
            for (chunk_rows, flat) in &flats {
                parts.push(
                    d.import_bytes_with_cache(flat, *chunk_rows, false)?
                        .dense_pending()?,
                );
            }
            MxArray::concatenate_many(parts.iter().collect(), Some(0))?
        };
        if identity {
            Ok(dense)
        } else {
            dense.take(&MxArray::from_int32(&order, &[order.len() as i64])?, 0)
        }
    }

    /// Effective host-RAM byte cap for `cuda_raw_rows`: uses the memory plan's
    /// dedicated `row_cache_bytes` share when planned (clamped by `cache_limit`
    /// if lower), or `cache_limit` directly when unplanned.
    pub fn cuda_raw_rows_budget(&self) -> u64 {
        let effective = match self.store_plan.map(|plan| plan.row_cache_bytes) {
            Some(row_bytes) if row_bytes > 0 && self.cache_limit > 0 => {
                row_bytes.min(self.cache_limit)
            }
            Some(row_bytes) if row_bytes > 0 => row_bytes,
            _ => self.cache_limit,
        };
        cuda_raw_rows_limit(effective)
    }

    /// Insert one raw quantized row into the host-RAM CUDA row cache, using
    /// O(1) CLOCK (second-chance) eviction whenever inserting `bytes` would
    /// exceed `raw_limit`.
    fn insert_cuda_raw_row(&mut self, name: &str, row_id: usize, bytes: Vec<u8>, raw_limit: u64) {
        let b = bytes.len() as u64;
        if b == 0 || b > raw_limit {
            return;
        }
        let mismatched_len =
            if let Some(existing) = raw_row_get_mut(&mut self.cuda_raw_rows, name, row_id) {
                if existing.bytes.len() == bytes.len() {
                    existing.referenced = true;
                    return;
                }
                Some(existing.bytes.len() as u64)
            } else {
                None
            };
        if let Some(old_len) = mismatched_len {
            let _ = self.cuda_raw_rows.remove(&(name.to_string(), row_id));
            self.cuda_raw_rows_bytes = self.cuda_raw_rows_bytes.saturating_sub(old_len);
        }
        while self.cuda_raw_rows_bytes.saturating_add(b) > raw_limit {
            let Some(evict) = self.cuda_raw_rows_order.pop_front() else {
                // Defensive resync if the clock ring ever emptied unexpectedly.
                self.cuda_raw_rows_bytes = self
                    .cuda_raw_rows
                    .values()
                    .map(|e| e.bytes.len() as u64)
                    .sum();
                break;
            };
            let give_second_chance = self.cuda_raw_rows.get_mut(&evict).map(|entry| {
                if entry.referenced {
                    entry.referenced = false;
                    true
                } else {
                    false
                }
            });
            match give_second_chance {
                Some(true) => {
                    self.cuda_raw_rows_order.push_back(evict);
                }
                Some(false) => {
                    if let Some(old) = self.cuda_raw_rows.remove(&evict) {
                        self.cuda_raw_rows_bytes = self
                            .cuda_raw_rows_bytes
                            .saturating_sub(old.bytes.len() as u64);
                    }
                }
                None => {}
            }
        }
        let key = (name.to_string(), row_id);
        self.cuda_raw_rows.insert(
            key.clone(),
            RawRowEntry {
                bytes,
                referenced: false,
            },
        );
        self.cuda_raw_rows_order.push_back(key);
        self.cuda_raw_rows_bytes = self.cuda_raw_rows_bytes.saturating_add(b);
    }

    /// Fast single-table row prefetch: checks `self.banks`, the hot decoded
    /// LRU, and the CUDA raw-row cache via zero-allocation `&str` lookups
    /// before allocating dedup/job structures or touching the 32-thread
    /// `Fetcher`, returning immediately on warm hits.
    pub fn prefetch_table_rows(&mut self, name: &str, rows: &[usize]) -> Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        if !self.row_readers {
            return Ok(());
        }
        if rows.is_empty() || self.skips_row_prefetch(name) {
            return Ok(());
        }
        let has_cuda_raw = !self.cuda_raw_rows.is_empty();
        let mut first_miss = None;
        for (idx, &row) in rows.iter().enumerate() {
            if cache_contains(&self.cache, name, row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, row))
            {
                continue;
            }
            first_miss = Some(idx);
            break;
        }
        let Some(first_miss) = first_miss else {
            return Ok(());
        };
        let d = self.descriptor(name)?.clone();
        let file = self.file(&d.path)?;
        let path = self.path_arc(&d.path);
        let rem = &rows[first_miss..];
        let mut seen = HashSet::with_capacity(rem.len().min(65536));
        let mut jobs = Vec::with_capacity(rem.len().min(65536));
        for &row in rem {
            if !seen.insert(row)
                || cache_contains(&self.cache, name, row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, row))
            {
                continue;
            }
            let (offset, len) = d.range(row, 1)?;
            jobs.push(Job {
                key: (name.to_owned(), row),
                file: Arc::clone(&file),
                path: Some(Arc::clone(&path)),
                offset,
                len: len as usize,
            });
        }
        if jobs.is_empty() {
            return Ok(());
        }
        // One ascending sweep per table instead of a random walk of the
        // checkpoint: the rows of a window are read in file order.
        jobs.sort_by_key(|job| (Arc::as_ptr(&job.file) as usize, job.offset));
        if self.rows.is_none() {
            self.rows =
                Some(Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending)).map_err(err)?);
        }
        if let Some(fetcher) = &self.rows {
            fetcher.request(jobs);
        }
        Ok(())
    }

    /// Alias for [`Self::prefetch_table_rows`], kept for internal callers
    /// invoking single-table prefetch under its CUDA branch name.
    #[allow(dead_code)]
    pub(in super::super) fn prefetch_tensor_rows(
        &mut self,
        name: &str,
        rows: &[usize],
    ) -> Result<()> {
        self.prefetch_table_rows(name, rows)
    }

    /// Start reading rows `(tensor, row)` on the reader threads; rows the
    /// LRU or a bank already holds are skipped. `read_impl` takes the bytes
    /// when it imports the row.
    pub fn prefetch_rows(&mut self, keys: &[(String, usize)]) -> Result<()> {
        #[cfg(any(test, feature = "test-hooks"))]
        if !self.row_readers {
            return Ok(());
        }
        if keys.is_empty() {
            return Ok(());
        }
        let has_cuda_raw = !self.cuda_raw_rows.is_empty();
        let mut first_miss = None;
        for (idx, (name, row)) in keys.iter().enumerate() {
            if self.skips_row_prefetch(name)
                || cache_contains(&self.cache, name, *row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, *row))
            {
                continue;
            }
            first_miss = Some(idx);
            break;
        }
        let Some(first_miss) = first_miss else {
            return Ok(());
        };
        let rem = &keys[first_miss..];
        let mut seen = HashSet::with_capacity(rem.len());
        let mut jobs = Vec::with_capacity(rem.len());
        let mut last_table: Option<(
            &str,
            super::Tensor,
            Arc<std::fs::File>,
            Arc<std::path::PathBuf>,
        )> = None;
        for (name, row) in rem {
            if !seen.insert((name.as_str(), *row))
                || self.skips_row_prefetch(name)
                || cache_contains(&self.cache, name, *row, 1)
                || (has_cuda_raw && raw_row_contains(&self.cuda_raw_rows, name, *row))
            {
                continue;
            }
            let reuse = last_table
                .as_ref()
                .is_some_and(|(cached_name, _, _, _)| *cached_name == name.as_str());
            if !reuse {
                let d = self.descriptor(name)?.clone();
                let file = self.file(&d.path)?;
                let path = self.path_arc(&d.path);
                last_table = Some((name.as_str(), d, file, path));
            }
            let Some((_, d, file, path)) = last_table.as_ref() else {
                continue;
            };
            let (offset, len) = d.range(*row, 1)?;
            jobs.push(Job {
                key: (name.clone(), *row),
                file: Arc::clone(file),
                path: Some(Arc::clone(path)),
                offset,
                len: len as usize,
            });
        }
        if jobs.is_empty() {
            return Ok(());
        }
        // One ascending sweep per table instead of a random walk of the
        // checkpoint: the rows of a window are read in file order.
        jobs.sort_by_key(|job| (Arc::as_ptr(&job.file) as usize, job.offset));
        if self.rows.is_none() {
            self.rows =
                Some(Fetcher::new(ROW_READERS, Arc::clone(&self.rows_pending)).map_err(err)?);
        }
        if let Some(fetcher) = &self.rows {
            fetcher.request(jobs);
        }
        Ok(())
    }

    /// Finish the reads in flight, then stop the reader threads: the rows
    /// they fetched stay ready, a row requested later is read late.
    #[cfg(any(test, feature = "test-hooks"))]
    pub fn pause_rows(&mut self) {
        if let Some(fetcher) = &mut self.rows {
            fetcher.wait_idle();
            fetcher.pause();
        }
    }
}

#[cfg(test)]
mod q6k_embed_tests {
    use super::*;
    use crate::array::DType;

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn next_u32(&mut self) -> u32 {
            (self.next_u64() >> 32) as u32
        }
        fn next_u8(&mut self) -> u8 {
            (self.next_u64() >> 56) as u8
        }
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x007f_ffff;
        if exp == 0 {
            return sign;
        }
        let f16_exp = exp - 127 + 15;
        if f16_exp <= 0 {
            return sign;
        }
        if f16_exp >= 31 {
            return sign | 0x7bff;
        }
        sign | ((f16_exp as u16) << 10) | ((frac >> 13) as u16)
    }

    /// Build synthetic row-major Q6_K `(w, scales, biases)` covering signed
    /// int8 extremes (-128, -1, 0, 1, 127) and float16 zero/subnormal/signed
    /// super-scales.
    fn make_row_major_q6k(vocab: usize, k: usize, seed: u64) -> (MxArray, MxArray, MxArray) {
        assert_eq!(k % 256, 0);
        let mut rng = Rng(seed);
        let w_cols = (k / 16) * 3;
        let s_cols = k / 16;
        let b_cols = k / 256;

        let mut w_data = Vec::with_capacity(vocab * w_cols);
        for _ in 0..(vocab * w_cols) {
            w_data.push(rng.next_u32());
        }

        let mut s_data = Vec::with_capacity(vocab * s_cols);
        for i in 0..(vocab * s_cols) {
            let v = match i % 23 {
                0 => -128i8,
                1 => -1i8,
                2 => 0i8,
                3 => 1i8,
                4 => 127i8,
                _ => rng.next_u8() as i8,
            };
            s_data.push(v);
        }

        let mut b_f16 = Vec::with_capacity(vocab * b_cols);
        for i in 0..(vocab * b_cols) {
            let bits = match i % 19 {
                0 => 0x0000u16, // +0.0
                1 => 0x8000u16, // -0.0
                2 => 0x0001u16, // smallest positive f16 subnormal
                3 => 0x03ffu16, // largest positive f16 subnormal
                4 => 0x8001u16, // negative f16 subnormal
                _ => {
                    let mag = ((rng.next_u32() % 1000) as f32) * 1e-4;
                    let signed = if (rng.next_u8() & 1) == 0 { mag } else { -mag };
                    f32_to_f16_bits(signed)
                }
            };
            b_f16.push(bits);
        }

        let w = MxArray::from_uint32(&w_data, &[vocab as i64, w_cols as i64]).unwrap();
        let scales = MxArray::from_int8(&s_data, &[vocab as i64, s_cols as i64]).unwrap();
        let biases = MxArray::from_float16(&b_f16, &[vocab as i64, b_cols as i64]).unwrap();
        (w, scales, biases)
    }

    /// Permute row-major Q6_K `[V, ...]` (`V % 64 == 0, K % 256 == 0`) into the
    /// exact Tiled64 layout (`mlx_kquant.h`).
    fn repack_q6k_to_tiled64(
        w: &MxArray,
        scales: &MxArray,
        biases: &MxArray,
        vocab: usize,
        k: usize,
    ) -> (MxArray, MxArray, MxArray) {
        assert_eq!(vocab % 64, 0);
        assert_eq!(k % 256, 0);
        let tiles = vocab as i64 / 64;
        let units = k as i64 / 32;
        let nsb = k as i64 / 256;

        // w: [tiles, 64, units, 6] -> [tiles, units, 64, 6] -> [vocab, 3*K/16]
        let w_t = w
            .reshape(&[tiles, 64, units, 6])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
            .reshape(&[vocab as i64, ((k / 16) * 3) as i64])
            .unwrap();
        // scales: [tiles, 64, nsb, 16] -> [tiles, nsb, 64, 16] -> [vocab, K/16]
        let s_t = scales
            .reshape(&[tiles, 64, nsb, 16])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
            .reshape(&[vocab as i64, (k / 16) as i64])
            .unwrap();
        // biases: [tiles, 64, nsb, 1] -> [tiles, nsb, 64, 1] -> [vocab, K/256]
        let b_t = biases
            .reshape(&[tiles, 64, nsb, 1])
            .unwrap()
            .transpose(Some(&[0, 2, 1, 3]))
            .unwrap()
            .reshape(&[vocab as i64, (k / 256) as i64])
            .unwrap();
        MxArray::eval_arrays(&[&w_t, &s_t, &b_t]).unwrap();
        (w_t, s_t, b_t)
    }

    fn reference_q6k_lookup(
        ids: &MxArray,
        w: &MxArray,
        scales: &MxArray,
        biases: &MxArray,
        out_dtype: DType,
    ) -> MxArray {
        let gw = w.take(ids, 0).unwrap();
        let gs = scales.take(ids, 0).unwrap();
        let gb = biases.take(ids, 0).unwrap();
        let handle = unsafe {
            mlx_sys::mlx_dequantize(
                gw.as_raw_ptr(),
                gs.as_raw_ptr(),
                gb.as_raw_ptr(),
                16,
                6,
                out_dtype as i32,
                c"q6k".as_ptr(),
            )
        };
        MxArray::from_handle(handle, "ref_q6k_dequant").unwrap()
    }

    fn assert_bit_exact(got: &MxArray, expected: &MxArray, dt: DType, label: &str) {
        assert_eq!(
            got.shape().unwrap().as_ref(),
            expected.shape().unwrap().as_ref(),
            "{label}: shape mismatch"
        );
        assert_eq!(got.dtype().unwrap(), dt, "{label}: got dtype mismatch");
        assert_eq!(
            expected.dtype().unwrap(),
            dt,
            "{label}: expected dtype mismatch"
        );
        MxArray::eval_arrays(&[got, expected]).unwrap();
        match dt {
            DType::Float32 => {
                let a = got.to_float32_vec().unwrap();
                let b = expected.to_float32_vec().unwrap();
                assert_eq!(a.len(), b.len(), "{label}: len mismatch");
                for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{label}: f32 bit mismatch at idx {i}: got {x} (0x{:08x}) vs expected {y} (0x{:08x})",
                        x.to_bits(),
                        y.to_bits()
                    );
                }
            }
            DType::BFloat16 | DType::Float16 => {
                let a = got.to_uint16_native().unwrap();
                let b = expected.to_uint16_native().unwrap();
                assert_eq!(a.len(), b.len(), "{label}: len mismatch");
                for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(
                        x, y,
                        "{label}: {dt:?} 16-bit mismatch at idx {i}: got 0x{x:04x} vs expected 0x{y:04x}"
                    );
                }
            }
            other => panic!("unexpected dtype {other:?}"),
        }
    }

    fn call_q6k_embed(
        ids: &MxArray,
        w: &MxArray,
        scales: &MxArray,
        biases: &MxArray,
        is_tiled64: bool,
        out_dtype: DType,
        k: usize,
    ) -> MxArray {
        let raw = unsafe {
            mlx_sys::mlx_q6k_embedding_lookup(
                ids.as_raw_ptr(),
                w.as_raw_ptr(),
                scales.as_raw_ptr(),
                biases.as_raw_ptr(),
                is_tiled64,
                out_dtype as i32,
                k as i32,
            )
        };
        assert!(!raw.is_null(), "mlx_q6k_embedding_lookup returned null");
        MxArray::from_handle(raw, "q6k_embed_test").unwrap()
    }

    #[test]
    fn q6k_embedding_lookup_0ulp_parity_row_major_and_tiled64() {
        if !crate::accelerator::metal_ops_available() {
            return;
        }
        let vocab = 128usize; // divisible by 64 for Tiled64
        let k = 512usize; // divisible by 256
        let (w_rm, s_rm, b_rm) = make_row_major_q6k(vocab, k, 0x0006_61CE_5EED);
        let (w_t64, s_t64, b_t64) = repack_q6k_to_tiled64(&w_rm, &s_rm, &b_rm, vocab, k);

        let bank_rm = Weight {
            values: w_rm.clone(),
            dense_bf16: None,
            scales: Some(s_rm.clone()),
            biases: Some(b_rm.clone()),
            group: 16,
            bits: 6,
            mode: "q6k".into(),
            q8_symmetric_128: false,
            qlinear: None,
        };
        let bank_t64 = Weight {
            values: w_t64.clone(),
            dense_bf16: None,
            scales: Some(s_t64.clone()),
            biases: Some(b_t64.clone()),
            group: 16,
            bits: 6,
            mode: "q6k@t64".into(),
            q8_symmetric_128: false,
            qlinear: None,
        };

        let mut rng = Rng(0x2468_ACE0_1357_9BDF);
        for &m in &[1usize, 8, 16, 64, 2048] {
            // Int32 IDs with duplicates and negative wrap-around.
            let ids_i32: Vec<i32> = (0..m)
                .map(|i| {
                    if i % 7 == 3 {
                        0 // repeated duplicate ID
                    } else if i % 11 == 5 {
                        -((rng.next_u32() % (vocab as u32 - 1) + 1) as i32)
                    } else {
                        (rng.next_u32() % vocab as u32) as i32
                    }
                })
                .collect();
            let ids = MxArray::from_int32(&ids_i32, &[m as i64]).unwrap();

            for &dt in &[DType::BFloat16, DType::Float16, DType::Float32] {
                let ref_out = reference_q6k_lookup(&ids, &w_rm, &s_rm, &b_rm, dt);
                let got_rm = call_q6k_embed(&ids, &w_rm, &s_rm, &b_rm, false, dt, k);
                let got_t64 = call_q6k_embed(&ids, &w_t64, &s_t64, &b_t64, true, dt, k);
                assert_bit_exact(&got_rm, &ref_out, dt, &format!("i32_rm M={m} {dt:?}"));
                assert_bit_exact(&got_t64, &ref_out, dt, &format!("i32_t64 M={m} {dt:?}"));
            }

            // `try_q6k_embedding_lookup_bank` (BF16) for both RowMajor and Tiled64.
            let ref_bf16 = reference_q6k_lookup(&ids, &w_rm, &s_rm, &b_rm, DType::BFloat16);
            let got_bank_rm = try_q6k_embedding_lookup_bank(&bank_rm, &ids)
                .unwrap()
                .expect("bank_rm must use mlx_q6k_embedding_lookup");
            let got_bank_t64 = try_q6k_embedding_lookup_bank(&bank_t64, &ids)
                .unwrap()
                .expect("bank_t64 must use mlx_q6k_embedding_lookup");
            assert_bit_exact(
                &got_bank_rm,
                &ref_bf16,
                DType::BFloat16,
                &format!("bank_rm M={m}"),
            );
            assert_bit_exact(
                &got_bank_t64,
                &ref_bf16,
                DType::BFloat16,
                &format!("bank_t64 M={m}"),
            );

            // Uint32 IDs with duplicates.
            let ids_u32: Vec<u32> = (0..m)
                .map(|i| {
                    if i % 5 == 2 {
                        63
                    } else {
                        rng.next_u32() % vocab as u32
                    }
                })
                .collect();
            let uids = MxArray::from_uint32(&ids_u32, &[m as i64]).unwrap();
            for &dt in &[DType::BFloat16, DType::Float16, DType::Float32] {
                let ref_out = reference_q6k_lookup(&uids, &w_rm, &s_rm, &b_rm, dt);
                let got_rm = call_q6k_embed(&uids, &w_rm, &s_rm, &b_rm, false, dt, k);
                let got_t64 = call_q6k_embed(&uids, &w_t64, &s_t64, &b_t64, true, dt, k);
                assert_bit_exact(&got_rm, &ref_out, dt, &format!("u32_rm M={m} {dt:?}"));
                assert_bit_exact(&got_t64, &ref_out, dt, &format!("u32_t64 M={m} {dt:?}"));
            }
        }

        // Row-major with vocab not divisible by 64 succeeds for row-major and declines for Tiled64.
        let vocab_odd = 100usize;
        let (w_odd, s_odd, b_odd) = make_row_major_q6k(vocab_odd, k, 0xABCD_EF01);
        let odd_ids = MxArray::from_int32(&[0, 1, 63, 64, 99, -1, -100], &[7]).unwrap();
        let ref_odd = reference_q6k_lookup(&odd_ids, &w_odd, &s_odd, &b_odd, DType::BFloat16);
        let got_odd = call_q6k_embed(&odd_ids, &w_odd, &s_odd, &b_odd, false, DType::BFloat16, k);
        assert_bit_exact(&got_odd, &ref_odd, DType::BFloat16, "odd_vocab_rm");
        let declined_t64 = unsafe {
            mlx_sys::mlx_q6k_embedding_lookup(
                odd_ids.as_raw_ptr(),
                w_odd.as_raw_ptr(),
                s_odd.as_raw_ptr(),
                b_odd.as_raw_ptr(),
                true,
                DType::BFloat16 as i32,
                k as i32,
            )
        };
        assert!(
            declined_t64.is_null(),
            "Tiled64 must decline vocab not divisible by 64"
        );

        // Non-contiguous 2D transposed IDs, empty IDs, and OOB zero-fill (signed & unsigned).
        let ids_2d = MxArray::from_int32(&[0, 17, 63, 64, 95, 127], &[2, 3]).unwrap();
        let ids_t = ids_2d.transpose(Some(&[1, 0])).unwrap();
        let ref_t = reference_q6k_lookup(&ids_t, &w_rm, &s_rm, &b_rm, DType::BFloat16);
        let got_t = call_q6k_embed(&ids_t, &w_rm, &s_rm, &b_rm, false, DType::BFloat16, k);
        assert_bit_exact(&got_t, &ref_t, DType::BFloat16, "non_contiguous_2d_ids");

        let empty_ids = MxArray::from_int32(&[], &[0, 3]).unwrap();
        let got_empty = call_q6k_embed(&empty_ids, &w_rm, &s_rm, &b_rm, false, DType::BFloat16, k);
        assert_eq!(got_empty.shape().unwrap().as_ref(), &[0, 3, k as i64]);
        got_empty.eval();

        let oob_i32 = MxArray::from_int32(
            &[-(vocab as i32) - 1, vocab as i32, i32::MAX, i32::MIN],
            &[4],
        )
        .unwrap();
        let oob_rm = call_q6k_embed(&oob_i32, &w_rm, &s_rm, &b_rm, false, DType::BFloat16, k);
        let oob_t64 = call_q6k_embed(&oob_i32, &w_t64, &s_t64, &b_t64, true, DType::BFloat16, k);
        MxArray::eval_arrays(&[&oob_rm, &oob_t64]).unwrap();
        assert!(oob_rm.to_uint16_native().unwrap().iter().all(|&b| b == 0));
        assert!(oob_t64.to_uint16_native().unwrap().iter().all(|&b| b == 0));

        let oob_u32 = MxArray::from_uint32(&[vocab as u32, u32::MAX], &[2]).unwrap();
        let oob_u32_out = call_q6k_embed(&oob_u32, &w_rm, &s_rm, &b_rm, false, DType::Float32, k);
        oob_u32_out.eval();
        assert!(
            oob_u32_out
                .to_float32_vec()
                .unwrap()
                .iter()
                .all(|&v| v.to_bits() == 0)
        );

        // Distinct output dtypes on identical inputs in one eval must stay distinct
        // (regression check for `Q6KEmbeddingLookup::is_equivalent` including `out_dtype_`).
        let same_ids = MxArray::from_int32(&[0, 5, 63, 127], &[4]).unwrap();
        let out_bf16 = call_q6k_embed(&same_ids, &w_rm, &s_rm, &b_rm, false, DType::BFloat16, k);
        let out_f32 = call_q6k_embed(&same_ids, &w_rm, &s_rm, &b_rm, false, DType::Float32, k);
        MxArray::eval_arrays(&[&out_bf16, &out_f32]).unwrap();
        let ref_bf16 = reference_q6k_lookup(&same_ids, &w_rm, &s_rm, &b_rm, DType::BFloat16);
        let ref_f32 = reference_q6k_lookup(&same_ids, &w_rm, &s_rm, &b_rm, DType::Float32);
        assert_bit_exact(&out_bf16, &ref_bf16, DType::BFloat16, "same_inputs_bf16");
        assert_bit_exact(&out_f32, &ref_f32, DType::Float32, "same_inputs_f32");
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn safe_ple_pool_prioritizes_high_over_normal_and_preempts_between_chunks() {
        use std::io::Write;
        use std::time::Instant;

        let dir = std::env::temp_dir().join(format!(
            "qwen4_safe_ple_prio_{}_{}",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ple_bf16.bin");
        let width = 8usize;
        let num_rows = 256usize;
        {
            let mut f = std::fs::File::create(&path).unwrap();
            let mut bytes = Vec::with_capacity(num_rows * width * 2);
            for r in 0..num_rows {
                for c in 0..width {
                    let val = ((r as u16) << 4) | (c as u16);
                    bytes.extend_from_slice(&val.to_le_bytes());
                }
            }
            f.write_all(&bytes).unwrap();
        }
        let mapped = Arc::new(
            super::super::MappedFile::open(&path)
                .unwrap()
                .expect("non-empty temp shard should mmap"),
        );

        let make_job = |rows: usize, chunk_rows: usize, offset_row: usize| -> Arc<SafePleJob> {
            let plan: Vec<(u16, u32)> = (0..rows)
                .map(|r| (0u16, ((r + offset_row) % num_rows) as u32))
                .collect();
            let total_chunks = rows.div_ceil(chunk_rows);
            let mut out_vec = ManuallyDrop::new(vec![0u16; rows * width]);
            let (out_ptr, out_len, out_cap) =
                (out_vec.as_mut_ptr(), out_vec.len(), out_vec.capacity());
            Arc::new(SafePleJob {
                shards: vec![SafeShardPlan {
                    mapped: Arc::clone(&mapped),
                    offset: 0,
                    row_bytes: width * 2,
                    decode: SafeRowDecode::Bf16,
                }],
                plan,
                #[cfg(windows)]
                prefetch_claimed: AtomicBool::new(false),
                width,
                chunk_rows,
                total_chunks,
                out_ptr,
                out_len,
                out_cap,
                out_taken: AtomicBool::new(false),
                next_chunk: AtomicUsize::new(0),
                remaining_chunks: AtomicUsize::new(total_chunks),
                aborted: AtomicBool::new(false),
                done_mu: Mutex::new(false),
                done_cv: Condvar::new(),
            })
        };

        // 1. Direct queue-order test on a 1-worker pool: hold the queue mutex
        //    so both Normal and High are queued simultaneously, then verify
        //    the single worker drains High before touching Normal.
        let pool = SafePlePool::with_workers(1);
        let normal_job = make_job(128, 32, 0);
        let high_job = make_job(64, 32, 100);
        let (normal_handle, high_handle) = {
            let mut state = pool.shared.state.lock().unwrap();
            state.normal_queue.push_back(Arc::downgrade(&normal_job));
            state.high_queue.push_back(Arc::downgrade(&high_job));
            pool.shared
                .high_queue_len
                .store(state.high_queue.len(), Ordering::Release);
            drop(state);
            pool.shared.cv.notify_all();
            (
                SafePleDecodeHandle {
                    job: Some(Arc::clone(&normal_job)),
                },
                SafePleDecodeHandle {
                    job: Some(Arc::clone(&high_job)),
                },
            )
        };

        // Wait for the worker to complete the High job without caller stealing,
        // and verify it completed before Normal finished.
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while !high_handle.is_done() {
            assert!(Instant::now() < deadline, "high-priority job timed out");
            std::thread::yield_now();
        }
        let high_out = high_handle.join();
        assert_eq!(high_out.len(), 64 * width);
        for r in 0..64 {
            let src_row = (r + 100) % num_rows;
            for c in 0..width {
                assert_eq!(
                    high_out[r * width + c],
                    ((src_row as u16) << 4) | (c as u16)
                );
            }
        }

        let normal_out = normal_handle.join();
        assert_eq!(normal_out.len(), 128 * width);
        for r in 0..128 {
            for c in 0..width {
                assert_eq!(normal_out[r * width + c], ((r as u16) << 4) | (c as u16));
            }
        }

        // 2. Yield test: verify `run_safe_ple_job_yieldable` stops cleanly
        //    between chunks when `high_queue_len > 0` without aborting.
        let yield_job = make_job(128, 32, 0);
        let yield_handle = SafePleDecodeHandle {
            job: Some(Arc::clone(&yield_job)),
        };
        let high_flag = AtomicUsize::new(1);
        run_safe_ple_job_yieldable(&yield_job, Some(&high_flag));
        assert_eq!(
            yield_job.next_chunk.load(Ordering::Acquire),
            0,
            "normal job must yield immediately when high_queue_len > 0"
        );
        assert!(!yield_job.aborted.load(Ordering::Acquire));
        let yielded_out = yield_handle.join();
        assert_eq!(yielded_out.len(), 128 * width);
        assert_eq!(yielded_out[0], 0);
        assert_eq!(yielded_out[127 * width + 7], ((127u16) << 4) | 7);

        drop(pool);
        drop(mapped);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
