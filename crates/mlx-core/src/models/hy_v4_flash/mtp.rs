//! The MTP head `blk.{n_layers}` (llama.cpp PR #32517 `graph_mtp`) and its
//! per-sequence state, f32 math:
//!
//! ```text
//! x = eh_proj · [ rms(e)·enorm ; rms(h)·hnorm ]     e = token_embd[t(p+1)]   h = h_trunk(p)
//! x = x + attn(x)                                   one indexed layer, own K/V rows and indexer
//! x = x + ffn(x)                                    latent MoE, resident affine-4 experts
//! h_mtp = rms(x)·shared_head_norm  ──► logits = output · h_mtp   (h_mtp feeds the next draft)
//! ```
//!
//! MTP row `p` pairs `h_trunk(p)` with token `p + 1` (llama's pair
//! `(h_p, x_{p+1})`), so it lags the trunk by one row: a trunk call of rows
//! `[s, e)` writes MTP rows `s - 1 .. e - 1` from the carried seed
//! `h_trunk(s - 1)` and its own rows. Rows, groups and indexer positions
//! count from MTP row 0; the attention RoPE runs at `p + 1`, the position
//! llama gives the row (scores depend on differences only).
//!
//! The K/V rows live in one buffer that grows with them (`KvRows`), never
//! one sized for the whole context up front. A settled sequence (`Lagged`)
//! holds `trunk - 1` MTP rows and the seed `h_trunk(trunk - 1)`.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

use std::collections::VecDeque;
use std::mem::{MaybeUninit, align_of, size_of};

use napi::{Error, Result};

use super::attention::{Geometry, Mla, Projected};
use super::cache::ROW_DTYPE;
use super::indexer::{Call, Indexer, IndexerGeometry, IndexerMark, IndexerState, TokTail};
use super::ladder::Snapshot;
use super::model::{Mark, Model, Output, Session, Want, head_rows};
use super::moe::{ExpertSource, FfnConfig, LayerFfn, RowKind, qlinear};
use super::mtp_weights::{self, MtpWeights};
use super::ops::{
    fast_rope, rms_norm, rope_inv_freqs, try_mtp_eh_norm_concat, try_post_norm_add_rms_norm,
};
use super::owner::fill_draft;
use super::prefill::{Runner, Seq, index_keeps, session_keeps};
use super::prefix_state::PrefixState;
use super::scan::Scan;
use super::sparse::gather_sink_attention;
use super::weights::{
    Dense, LayerWeights, NextnWeights, OUTPUT, Residual, quantize_affine4_array,
    quantize_affine4_from_bf16_raw, quantize_sym_q8_array, quantize_sym_q8_from_bf16_raw,
};
use crate::array::{DType, MxArray};
use crate::cache_limit::{CacheLimitGuard, coordinator};
use crate::models::moe_common::{Weight, inv_freqs};
use crate::moe_stream::io::ShardSet;
use crate::nn::Embedding;
use crate::utils::gguf::GgufTensorType;

/// The K/V buffer's rows are a multiple of this.
const BLOCK_ROWS: usize = 32;
/// Trunk output rows kept as seeds: a rollback of up to `WINDOW_SLACK` rows
/// still finds the seed of the row it lands on.
pub const SEEDS: usize = 8;
/// MTP rows a draft may hold past the trunk.
pub const DRAFT_SLACK: usize = 4;
/// Draft-only LM head format override (`q4` default, `symq8`, `bf16`).
pub const MTP_HEAD_ENV: &str = "MLX_HY4_MTP_HEAD";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpHeadMode {
    Q4,
    SymQ8,
    Bf16,
}

#[cfg(feature = "test-hooks")]
thread_local! {
    static TEST_MTP_HEAD: std::cell::Cell<Option<MtpHeadMode>> = const { std::cell::Cell::new(None) };
}

pub fn parse_mtp_head_mode(raw: Option<&str>) -> Result<MtpHeadMode> {
    let Some(v) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(MtpHeadMode::Q4);
    };
    if v.eq_ignore_ascii_case("q4") {
        Ok(MtpHeadMode::Q4)
    } else if v.eq_ignore_ascii_case("symq8") {
        Ok(MtpHeadMode::SymQ8)
    } else if v.eq_ignore_ascii_case("bf16") {
        Ok(MtpHeadMode::Bf16)
    } else {
        Err(bad(format!(
            "{MTP_HEAD_ENV}={v:?}: expected 'q4', 'symq8', or 'bf16'"
        )))
    }
}

pub fn mtp_head_mode() -> Result<MtpHeadMode> {
    #[cfg(feature = "test-hooks")]
    if let Some(m) = TEST_MTP_HEAD.with(std::cell::Cell::get) {
        return Ok(m);
    }
    parse_mtp_head_mode(std::env::var(MTP_HEAD_ENV).ok().as_deref())
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn with_mtp_head<T>(mode: MtpHeadMode, f: impl FnOnce() -> T) -> T {
    let prev = TEST_MTP_HEAD.with(|c| c.replace(Some(mode)));
    struct Reset(Option<MtpHeadMode>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_MTP_HEAD.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(prev);
    f()
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        let top = (bits >> 16) as u16;
        return if (bits & 0x007F_FFFF) != 0 {
            top | 0x0040
        } else {
            top
        };
    }
    let round_bias = 0x0000_7FFF + ((bits >> 16) & 1);
    ((bits.wrapping_add(round_bias)) >> 16) as u16
}

fn affine4_quantize_f32_range(
    src: &[f32],
    w_out: &mut [MaybeUninit<u32>],
    s_out: &mut [MaybeUninit<u16>],
    b_out: &mut [MaybeUninit<u16>],
) {
    for (((vals, w_grp), s_dst), b_dst) in src
        .as_chunks::<64>()
        .0
        .iter()
        .zip(w_out.as_chunks_mut::<8>().0)
        .zip(s_out.iter_mut())
        .zip(b_out.iter_mut())
    {
        let mut min_v = vals[0];
        let mut max_v = vals[0];
        for &v in &vals[1..] {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let bias_bits = f32_to_bf16_bits(min_v);
        let bias = f32::from_bits(u32::from(bias_bits) << 16);
        let scale_bits = f32_to_bf16_bits((max_v - bias) / 15.0);
        let scale = f32::from_bits(u32::from(scale_bits) << 16);
        s_dst.write(scale_bits);
        b_dst.write(bias_bits);
        if scale == 0.0 || !scale.is_finite() {
            w_grp.fill(MaybeUninit::new(0));
            continue;
        }
        let inv = 1.0 / scale;
        for (j, dst) in w_grp.iter_mut().enumerate() {
            let base = j * 8;
            let mut word = 0u32;
            for lane in 0..8 {
                let q = ((vals[base + lane] - bias) * inv).round().clamp(0.0, 15.0) as u32;
                word |= q << (lane * 4);
            }
            dst.write(word);
        }
    }
}

fn affine4_quantize_f32_chunk(
    src: &[f32],
    w_out: &mut [MaybeUninit<u32>],
    s_out: &mut [MaybeUninit<u16>],
    b_out: &mut [MaybeUninit<u16>],
) {
    let groups = s_out.len();
    debug_assert_eq!(src.len(), groups * 64);
    debug_assert_eq!(w_out.len(), groups * 8);
    debug_assert_eq!(b_out.len(), groups);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(16);
    if threads <= 1 || groups < 2048 {
        affine4_quantize_f32_range(src, w_out, s_out, b_out);
        return;
    }
    let chunk_g = groups.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut s_rem = s_out;
        let mut b_rem = b_out;
        let mut w_rem = w_out;
        let mut x_rem = src;
        while !s_rem.is_empty() {
            let take = chunk_g.min(s_rem.len());
            let (sc, sr) = s_rem.split_at_mut(take);
            let (bc, br) = b_rem.split_at_mut(take);
            let (wc, wr) = w_rem.split_at_mut(take * 8);
            let (xc, xr) = x_rem.split_at(take * 64);
            s_rem = sr;
            b_rem = br;
            w_rem = wr;
            x_rem = xr;
            scope.spawn(move || affine4_quantize_f32_range(xc, wc, sc, bc));
        }
    });
}

/// Quantizes a 2-D `Dense::SymQ8` / `Dense::Q8` LM head `[rows, k]` (`k % 64 == 0`)
/// into `Dense::Qmm4` (affine-4 g64, bf16 scales & biases) in 4096-row chunks to
/// keep transient peak memory ~50 MiB instead of materializing the full F32 matrix.
fn quantize_affine4_from_dense_chunked(output: &Dense, rows: usize, k: usize) -> Result<Dense> {
    if rows == 0 || k == 0 || !k.is_multiple_of(64) {
        return Err(bad(format!(
            "Affine4 draft head shape [{rows}, {k}] requires k > 0 divisible by 64"
        )));
    }
    let n = rows
        .checked_mul(k)
        .ok_or_else(|| bad("Affine4 draft head size overflows"))?;
    let groups = n / 64;
    let groups_per_row = k / 64;
    let (ri, ki) = (
        i64::try_from(rows).map_err(|_| bad("row count exceeds i64"))?,
        i64::try_from(k).map_err(|_| bad("col count exceeds i64"))?,
    );
    let (w_arr, w_ptr, w_bytes) = MxArray::alloc_uninit(&[ri, ki / 8], DType::Uint32)?;
    let (s_arr, s_ptr, s_bytes) = MxArray::alloc_uninit(&[ri, ki / 64], DType::BFloat16)?;
    let (b_arr, b_ptr, b_bytes) = MxArray::alloc_uninit(&[ri, ki / 64], DType::BFloat16)?;
    let w_len = groups * 8;
    if w_len.checked_mul(size_of::<u32>()) != Some(w_bytes)
        || w_ptr.0.align_offset(align_of::<u32>()) != 0
        || groups.checked_mul(size_of::<u16>()) != Some(s_bytes)
        || s_ptr.0.align_offset(align_of::<u16>()) != 0
        || groups.checked_mul(size_of::<u16>()) != Some(b_bytes)
        || b_ptr.0.align_offset(align_of::<u16>()) != 0
    {
        return Err(bad(
            "Affine4 draft head alloc_uninit size or alignment mismatch",
        ));
    }
    // SAFETY: `alloc_uninit` returned freshly allocated writable buffers alive
    // for the lifetime of `w_arr`/`s_arr`/`b_arr` with verified size/alignment;
    // `MaybeUninit<T>` has no initialization invariant.
    let w_slice =
        unsafe { std::slice::from_raw_parts_mut(w_ptr.0.cast::<MaybeUninit<u32>>(), w_len) };
    let s_slice =
        unsafe { std::slice::from_raw_parts_mut(s_ptr.0.cast::<MaybeUninit<u16>>(), groups) };
    let b_slice =
        unsafe { std::slice::from_raw_parts_mut(b_ptr.0.cast::<MaybeUninit<u16>>(), groups) };
    const CHUNK_ROWS: usize = 4096;
    let mut row = 0usize;
    while row < rows {
        let hi = (row + CHUNK_ROWS).min(rows);
        let chunk_f32 = output
            .row_range(row as i64, hi as i64)?
            .f32()?
            .to_float32()?;
        let g_lo = row * groups_per_row;
        let g_hi = hi * groups_per_row;
        affine4_quantize_f32_chunk(
            chunk_f32.as_ref(),
            &mut w_slice[g_lo * 8..g_hi * 8],
            &mut s_slice[g_lo..g_hi],
            &mut b_slice[g_lo..g_hi],
        );
        row = hi;
    }
    if rows > CHUNK_ROWS {
        crate::array::clear_cache();
    }
    Ok(Dense::Qmm4 {
        w: w_arr,
        scales: s_arr,
        biases: b_arr,
    })
}

fn promote_dense_cuda(d: &mut Dense) -> Result<()> {
    match d {
        Dense::Qmm4 { w, scales, biases } | Dense::Qmm { w, scales, biases } => {
            w.promote_cuda_device()?;
            scales.promote_cuda_device()?;
            biases.promote_cuda_device()?;
        }
        Dense::SymQ8 { w, scales } | Dense::Q8 { w, scales } | Dense::Nvfp4 { w, scales } => {
            w.promote_cuda_device()?;
            scales.promote_cuda_device()?;
        }
        Dense::Array(a) => {
            a.promote_cuda_device()?;
        }
        Dense::MmapBf16 { .. } | Dense::MmapQ8_0 { .. } => {}
    }
    Ok(())
}

/// Extra resident bytes of the draft-only quantized LM head (`output.weight`)
/// when enabled via `MLX_HY4_MTP_HEAD`, or 0 when `bf16` or not applicable.
pub fn draft_head_bytes(scan: &Scan) -> Result<u64> {
    let mode = mtp_head_mode()?;
    if mode == MtpHeadMode::Bf16 {
        return Ok(0);
    }
    let Some(entry) = scan.tensors.get(OUTPUT) else {
        return Ok(0);
    };
    let tt = entry.loc.info.tensor_type;
    // NVFP4 output heads are already 4-bit (~209 MiB) and kept untouched.
    if tt == GgufTensorType::NVFP4 {
        return Ok(0);
    }
    // SymQ8 mode is a no-op when `output.weight` is already Q8_0 (`Dense::SymQ8`).
    if mode == MtpHeadMode::SymQ8 && tt == GgufTensorType::Q8_0 {
        return Ok(0);
    }
    let shape = super::weights::held_shape(&entry.loc.info)?;
    let &[_, k] = shape.as_slice() else {
        return Ok(0);
    };
    let n = entry.loc.info.num_elements()?;
    match mode {
        MtpHeadMode::Q4 => {
            if k <= 0 || k % 64 != 0 {
                return Ok(0);
            }
            (n / 2)
                .checked_add(n / 16)
                .ok_or_else(|| bad("draft LM head bytes overflow u64"))
        }
        MtpHeadMode::SymQ8 => {
            if k <= 0 || k % 32 != 0 {
                return Ok(0);
            }
            n.checked_add(n / 16)
                .ok_or_else(|| bad("draft LM head bytes overflow u64"))
        }
        MtpHeadMode::Bf16 => Ok(0),
    }
}

pub(crate) fn build_draft_head(output: &Dense) -> Result<Option<Dense>> {
    let mode = mtp_head_mode()?;
    if mode == MtpHeadMode::Bf16 {
        return Ok(None);
    }
    let t0 = std::time::Instant::now();
    let (label, mut q) = match mode {
        MtpHeadMode::Q4 => {
            let q = match output {
                Dense::Array(a) => {
                    if a.ndim()? != 2 || a.shape_at(1)? <= 0 || a.shape_at(1)? % 64 != 0 {
                        return Ok(None);
                    }
                    quantize_affine4_array(a)?
                }
                Dense::MmapBf16 { cols, .. } => {
                    if *cols <= 0 || cols % 64 != 0 {
                        return Ok(None);
                    }
                    let Some((raw, rows, k)) = output.mmap_bf16_raw_slice()? else {
                        return Ok(None);
                    };
                    quantize_affine4_from_bf16_raw(raw, rows, k)?
                }
                Dense::SymQ8 { w, scales } | Dense::Q8 { w, scales } => {
                    if w.ndim()? != 2 || scales.ndim()? != 2 {
                        return Ok(None);
                    }
                    let rows = w.shape_at(0)? as usize;
                    let k = scales.shape_at(1)? as usize * 32;
                    if rows == 0 || k == 0 || !k.is_multiple_of(64) {
                        return Ok(None);
                    }
                    quantize_affine4_from_dense_chunked(output, rows, k)?
                }
                // `Dense::Nvfp4` is already 4-bit (~209 MiB) — leave untouched.
                _ => return Ok(None),
            };
            ("Q4 g64", q)
        }
        MtpHeadMode::SymQ8 => {
            let q = match output {
                Dense::Array(a) => {
                    if a.ndim()? != 2 || a.shape_at(1)? <= 0 || a.shape_at(1)? % 32 != 0 {
                        return Ok(None);
                    }
                    quantize_sym_q8_array(a)?
                }
                Dense::MmapBf16 { cols, .. } => {
                    if *cols <= 0 || cols % 32 != 0 {
                        return Ok(None);
                    }
                    let Some((raw, rows, k)) = output.mmap_bf16_raw_slice()? else {
                        return Ok(None);
                    };
                    quantize_sym_q8_from_bf16_raw(raw, rows, k)?
                }
                _ => return Ok(None),
            };
            ("SymQ8", q)
        }
        MtpHeadMode::Bf16 => return Ok(None),
    };
    if crate::accelerator::cuda_ops_available() {
        promote_dense_cuda(&mut q)?;
    }
    tracing::info!(
        "hy_v4_flash MTP draft head: {label} {} bytes ({:.0} ms)",
        q.nbytes(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    Ok(Some(q))
}

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 MTP: {msg}"))
}

/// The MTP rows a trunk call of `n` rows at `start` writes: `rows` rows from
/// row `at`, the seed `h_trunk(start - 1)` first when `seed`; the call's
/// own rows `0..n - 1` follow, paired with its last `rows` token ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lag {
    pub at: usize,
    pub seed: bool,
    pub rows: usize,
}

pub fn lag(start: usize, n: usize) -> Lag {
    match start.checked_sub(1) {
        Some(at) => Lag {
            at,
            seed: true,
            rows: n,
        },
        None => Lag {
            at: 0,
            seed: false,
            rows: n.saturating_sub(1),
        },
    }
}

fn round_up(n: usize) -> usize {
    n.div_ceil(BLOCK_ROWS) * BLOCK_ROWS
}

/// Minimum rows for a CUDA-pinned MTP K/V slab.
const CUDA_SLAB_MIN_ROWS: usize = 4096;
/// Upper bound up to which CUDA-pinned MTP K/V slabs double by powers of two.
const CUDA_SLAB_DOUBLE_CAP: usize = 32_768;
/// Linear row increment once a CUDA-pinned MTP K/V slab exceeds
/// [`CUDA_SLAB_DOUBLE_CAP`], avoiding +72 MiB per-owner jumps at 65,537 rows.
const CUDA_SLAB_STEP_ROWS: usize = 16_384;

/// Next CUDA-pinned MTP K/V slab row count holding at least `want_rows`
/// (clamped to `cap`): power-of-two doubling from `4,096` up to `32,768`, then
/// smooth `16,384`-row increments above `32,768`.
pub(crate) fn cuda_kv_slab_rows(held: usize, want_rows: usize, cap: usize) -> usize {
    let min_need = round_up(want_rows.max(1)).max(CUDA_SLAB_MIN_ROWS);
    let target = if held == 0 {
        min_need
    } else {
        let grown = if held < CUDA_SLAB_DOUBLE_CAP {
            held.saturating_mul(2).max(CUDA_SLAB_MIN_ROWS)
        } else {
            held.saturating_add(CUDA_SLAB_STEP_ROWS)
        };
        min_need.max(grown)
    };
    let rows = if target <= CUDA_SLAB_DOUBLE_CAP {
        target.checked_next_power_of_two().unwrap_or(cap)
    } else {
        target
            .div_ceil(CUDA_SLAB_STEP_ROWS)
            .saturating_mul(CUDA_SLAB_STEP_ROWS)
    };
    rows.min(cap)
}

fn rows_of(x: &MxArray, width: i64) -> Result<usize> {
    match x.shape()?.as_ref() {
        &[n, w] if w == width && n > 0 => Ok(n as usize),
        s => Err(bad(format!("rows {s:?}, need [n > 0, {width}]"))),
    }
}

/// f16 K/V rows in one buffer written in place; rows past `len` are dead.
/// A write past the buffer moves the rows to one of twice the rows (a
/// multiple of `BLOCK_ROWS`, at most `cap`); a cut that leaves a quarter or
/// less live moves them to one of twice the live rows. The array must have
/// exactly one handle (this struct): a second one turns every in-place
/// write into a copy of the whole buffer.
pub struct KvRows {
    width: i64,
    cap: usize,
    buf: Option<MxArray>,
    held: usize,
    len: usize,
    /// Set when allocated via `cuda_ensure_buf`; keeps GPU buffer pointer fixed
    /// across speculative rollbacks for CUDA Graphs.
    cuda_pinned: bool,
}

impl KvRows {
    pub fn new(width: i64, cap: usize) -> Self {
        Self {
            width,
            cap,
            buf: None,
            held: 0,
            len: 0,
            cuda_pinned: false,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Rows the buffer holds, live or dead.
    pub fn capacity(&self) -> usize {
        self.held
    }

    /// The buffer `[capacity, width]`; rows `0..len` are live. A caller must
    /// not keep the handle (or a view of it) past its call.
    pub fn rows(&self) -> Result<&MxArray> {
        self.buf
            .as_ref()
            .ok_or_else(|| bad("K/V read before the first write"))
    }

    /// Moves the live rows to a buffer of `rows` rows (`>= len`).
    fn resize(&mut self, rows: usize) -> Result<()> {
        let r = i64::try_from(rows).map_err(|_| bad("K/V rows exceed i64"))?;
        let mut b = MxArray::zeros(&[r, self.width], Some(ROW_DTYPE))?;
        if self.len > 0
            && let Some(old) = &self.buf
        {
            let live = old.slice(&[0, 0], &[self.len as i64, self.width])?;
            b.slice_assign_axis_inplace(0, 0, self.len as i64, &live)?;
        }
        MxArray::eval_arrays_with_context(&[&b], "hy_v4_flash MTP K/V resize")?;
        self.buf = Some(b);
        self.held = rows;
        Ok(())
    }

    /// Writes `kv [n, width]` (stored as f16) at `start` (== `len()`).
    pub fn write(&mut self, kv: &MxArray, start: usize) -> Result<()> {
        if start != self.len {
            return Err(bad(format!("K/V write at {start}, {} rows held", self.len)));
        }
        let n = rows_of(kv, self.width)?;
        let end = start + n;
        if end > self.cap {
            return Err(bad(format!(
                "K/V write to {end} past the {} rows a draft holds",
                self.cap
            )));
        }
        let kv_cast = if kv.dtype()? == ROW_DTYPE {
            None
        } else {
            Some(kv.astype(ROW_DTYPE)?)
        };
        let kv_ref = kv_cast.as_ref().unwrap_or(kv);
        if end > self.held {
            self.resize(round_up(end).max(2 * self.held).min(self.cap))?;
        }
        let buf = self.buf.as_mut().ok_or_else(|| bad("K/V buffer missing"))?;
        buf.slice_assign_axis_inplace(0, start as i64, end as i64, kv_ref)?;
        super::stats::defer(&*buf, "hy_v4_flash MTP K/V write")?;
        self.len = end;
        Ok(())
    }

    /// Forgets the rows past `len`; a cut to 0 frees the buffer.
    pub fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.len {
            return Err(bad(format!(
                "K/V truncate to {len}, {} rows held",
                self.len
            )));
        }
        self.len = len;
        if len == 0 {
            self.buf = None;
            self.held = 0;
            self.cuda_pinned = false;
            return Ok(());
        }
        if !self.cuda_pinned {
            let keep = round_up(len);
            if 4 * keep <= self.held {
                self.resize((2 * keep).min(self.cap))?;
            }
        }
        Ok(())
    }

    pub fn nbytes(&self) -> usize {
        self.buf.as_ref().map_or(0, MxArray::nbytes)
    }

    /// Ensures a growable GPU-resident `device == 0` f16 slab holding at least
    /// `need_len` rows (`initial = min(cap, max(4096, round_up(need)))`, doubling
    /// up to `32,768` and then stepping by `16,384` up to `cap`), keeping the
    /// buffer pointer stable across speculative rollbacks for CUDA Graph capture.
    pub(crate) fn cuda_ensure_buf(&mut self, need_len: usize) -> Result<&MxArray> {
        if need_len > self.cap {
            return Err(bad(format!(
                "K/V write to {need_len} past the {} rows a draft holds",
                self.cap
            )));
        }
        if self.cap == 0 {
            return Err(bad("K/V buffer capacity is 0"));
        }
        let want_rows = need_len.max(1);
        if self.buf.is_none() || want_rows > self.held {
            let new_rows = cuda_kv_slab_rows(self.held, want_rows, self.cap);
            let r = i64::try_from(new_rows).map_err(|_| bad("K/V rows exceed i64"))?;
            let mut new_buf = match MxArray::alloc_gpu_uninit(&[r, self.width], ROW_DTYPE)? {
                Some(b) => b,
                None => {
                    let b = MxArray::zeros(&[r, self.width], Some(ROW_DTYPE))?;
                    MxArray::eval_arrays_with_context(&[&b], "hy_v4_flash MTP K/V cuda alloc")?;
                    b
                }
            };
            if self.len > 0
                && let Some(old) = &self.buf
            {
                let live = old.slice(&[0, 0], &[self.len as i64, self.width])?;
                new_buf = match crate::kernels::hy4::ring_write_in_place(&new_buf, &live, 0, 0)? {
                    Some(updated) => updated,
                    None => {
                        new_buf.slice_assign_axis_inplace(0, 0, self.len as i64, &live)?;
                        new_buf
                    }
                };
                MxArray::eval_arrays_with_context(&[&new_buf], "hy_v4_flash MTP K/V cuda grow")?;
            }
            self.buf = Some(new_buf);
            self.held = new_rows;
        } else if let Some(b) = self.buf.as_mut()
            && b.is_available()
        {
            b.promote_cuda_device()?;
        }
        self.cuda_pinned = true;
        self.buf.as_ref().ok_or_else(|| bad("K/V buffer missing"))
    }

    /// Clones the current K/V slab handle (if allocated) for transactional
    /// rollback across deferred CUDA writes.
    pub(crate) fn cuda_buf_clone(&self) -> Option<MxArray> {
        self.buf.clone()
    }

    /// Restores the saved optional K/V slab handle on step rollback.
    pub(crate) fn cuda_restore_buf_opt(&mut self, buf: Option<MxArray>) {
        self.held = buf
            .as_ref()
            .and_then(|b| b.shape_at(0).ok())
            .map_or(0, |r| r.max(0) as usize);
        self.buf = buf;
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn is_buf_available(&self) -> bool {
        self.buf.as_ref().is_none_or(MxArray::is_available)
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn is_buf_available(&self) -> bool {
        self.buf.as_ref().is_none_or(MxArray::is_available)
    }

    /// Commits `buf` after an in-place CUDA write up to `new_len` rows.
    pub(crate) fn cuda_commit(&mut self, buf: MxArray, new_len: usize) -> Result<()> {
        super::stats::defer(&buf, "hy_v4_flash MTP K/V write")?;
        self.buf = Some(buf);
        self.len = new_len;
        Ok(())
    }
}

/// The last `SEEDS` trunk output rows by position, copies of their own.
#[derive(Default)]
pub struct Seeds {
    rows: VecDeque<(usize, MxArray)>,
}

impl Seeds {
    /// Copies of the last rows of `h [n, d]` (positions `start..start + n`).
    pub fn copies(h: &MxArray, start: usize) -> Result<Vec<(usize, MxArray)>> {
        let (n, d) = (h.shape_at(0)? as usize, h.shape_at(1)?);
        if n == 1 && h.dtype()? == DType::Float32 {
            // Single-row f32 hidden is already a standalone immutable `[1, d]`
            // buffer — cloning avoids a redundant `slice + deep_copy + eval`
            // sync on every AR decode / Step A forward.
            return Ok(vec![(start, h.clone())]);
        }
        let k = n.min(SEEDS);
        let mut out = Vec::with_capacity(k);
        for r in n - k..n {
            let row = h
                .slice(&[r as i64, 0], &[r as i64 + 1, d])?
                .astype(DType::Float32)?
                .deep_copy()?;
            out.push((start + r, row));
        }
        let live: Vec<&MxArray> = out.iter().map(|(_, a)| a).collect();
        super::stats::defer_many(&live, "hy_v4_flash MTP seed")?;
        Ok(out)
    }

    /// Adds `rows` (ascending positions) in place of any at or past the first.
    pub fn extend(&mut self, rows: Vec<(usize, MxArray)>) {
        if let Some(&(first, _)) = rows.first() {
            self.cut(first);
        }
        self.rows.extend(rows);
        while self.rows.len() > SEEDS {
            self.rows.pop_front();
        }
    }

    pub fn get(&self, pos: usize) -> Option<&MxArray> {
        self.rows.iter().find(|(p, _)| *p == pos).map(|(_, a)| a)
    }

    /// Drops the rows at or past `len`.
    pub fn cut(&mut self, len: usize) {
        self.rows.retain(|(p, _)| *p < len);
    }

    pub fn clear(&mut self) {
        self.rows.clear();
    }

    pub fn nbytes(&self) -> usize {
        self.rows.iter().map(|(_, a)| a.nbytes()).sum()
    }
}

/// One sequence's MTP state: its K/V rows, its indexer and the seeds.
pub struct Draft {
    kv: KvRows,
    index: IndexerState,
    seeds: Seeds,
    kpool: usize,
    cap: usize,
}

/// A settled draft to go back to: its rows, indexer and seed.
#[derive(Clone)]
pub struct DraftMark {
    len: usize,
    index: IndexerMark,
    seed: Option<(usize, MxArray)>,
}

impl DraftMark {
    /// MTP rows held at the mark.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The indexer tail at the mark.
    pub fn tail(&self) -> &TokTail {
        self.index.tail()
    }

    /// `h_trunk(len)`, the seed of the next MTP row.
    pub fn seed(&self) -> Option<&MxArray> {
        self.seed.as_ref().map(|(_, h)| h)
    }
}

impl Draft {
    /// An empty draft of latent rows `row` wide for a sequence of at most
    /// `cap` trunk positions.
    pub fn new(row: i64, g: &IndexerGeometry, cap: usize) -> Self {
        let cap = cap + DRAFT_SLACK;
        Self {
            kv: KvRows::new(row, cap),
            index: IndexerState::new(cap, g),
            seeds: Seeds::default(),
            kpool: g.kpool,
            cap,
        }
    }

    /// MTP rows held.
    pub fn len(&self) -> usize {
        self.kv.len()
    }

    pub fn index(&self) -> &IndexerState {
        &self.index
    }

    /// Fills an empty draft with `m` settled rows: K/V `kv [m, row]` (none
    /// when `m = 0`), the pooled keys of their closed groups, the indexer
    /// tail of `m` positions and the seed `h_trunk(m)` (`[1, d]` f32). On
    /// error the draft stays empty.
    pub fn fill(
        &mut self,
        kv: Option<&MxArray>,
        pooled: Option<&MxArray>,
        tail: TokTail,
        seed: MxArray,
    ) -> Result<()> {
        if !self.is_empty() || !self.index.is_empty() || self.seeds.nbytes() > 0 {
            return Err(bad("fill of a draft that holds rows"));
        }
        let m = kv.map(|k| k.shape_at(0)).transpose()?.unwrap_or(0) as usize;
        if tail.len() != m {
            return Err(bad(format!(
                "{m} K/V rows with an indexer tail of {}",
                tail.len()
            )));
        }
        self.index.fill(pooled, tail)?;
        if let Some(k) = kv
            && let Err(e) = self.kv.write(k, 0)
        {
            self.index.truncate(0)?;
            return Err(e);
        }
        self.seeds.extend(vec![(m, seed)]);
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.kv.is_empty()
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn kv(&self) -> &KvRows {
        &self.kv
    }

    pub(crate) fn kv_and_index_mut(&mut self) -> (&mut KvRows, &mut IndexerState) {
        (&mut self.kv, &mut self.index)
    }

    pub fn seed(&self, pos: usize) -> Option<&MxArray> {
        self.seeds.get(pos)
    }

    pub fn seeds_mut(&mut self) -> &mut Seeds {
        &mut self.seeds
    }

    /// Whether `cut(len)` would succeed.
    pub fn can_cut(&self, len: usize) -> bool {
        len <= self.len() && index_keeps(self.index.len(), self.index.held(), self.kpool, len)
    }

    /// Drops the rows past `len`; refused with nothing changed.
    pub fn cut(&mut self, len: usize) -> Result<()> {
        if len > self.len() {
            return Err(bad(format!("cut to {len}, {} rows held", self.len())));
        }
        self.index.truncate(len)?;
        self.kv.truncate(len)?;
        // Defense-in-depth on full reset: if an earlier deferred GPU write failed
        // or was abandoned before materializing, drop any unevaluated buffer
        // handles so a later turn cannot re-enter the failed lazy graph.
        if len == 0 {
            if !self.kv.is_buf_available() {
                self.kv.cuda_restore_buf_opt(None);
            }
            if !self.index.is_pooled_buf_available() {
                self.index.cuda_restore_pooled_buf(None);
            }
            if !self.index.is_tail_buf_available() {
                self.index.reset_empty()?;
            }
        }
        Ok(())
    }

    pub(super) fn mark(&self, trunk: usize) -> Option<DraftMark> {
        let len = trunk.checked_sub(1);
        let seed = match len {
            Some(at) => Some((at, self.seeds.get(at)?.clone())),
            None => None,
        };
        if self.len() != len.unwrap_or(0) {
            return None;
        }
        let index = self.index.mark();
        // Detach and materialize the draft indexer tail snapshot immediately
        // (matching `Session::mark`) so subsequent in-place CUDA ring writes
        // cannot overwrite slots referenced by a retained `DraftMark`.
        if let Some(rows) = index.tail().rows()
            && MxArray::eval_arrays_with_context(&[rows], "hy_v4_flash draft mark").is_err()
        {
            return None;
        }
        Some(DraftMark {
            len: self.len(),
            index,
            seed,
        })
    }

    pub(super) fn can_restore(&self, m: &DraftMark) -> bool {
        m.len <= self.len()
            && m.index.len() == m.len
            && m.len / self.kpool.max(1) <= self.index.pooled_len()
    }

    pub(super) fn restore(&mut self, m: &DraftMark) -> Result<()> {
        self.index.restore(m.index.clone())?;
        self.kv.truncate(m.len)?;
        self.seeds.clear();
        if let Some(s) = &m.seed {
            self.seeds.extend(vec![s.clone()]);
        }
        Ok(())
    }

    pub fn nbytes(&self) -> usize {
        self.kv.nbytes() + self.index.nbytes() + self.seeds.nbytes()
    }
}

/// Pre-mutation GPU handles and indexer metadata held across deferred CUDA
/// MTP commit / draft writes so a failing flush, decode, or verify step
/// restores materialized buffers and tail layout (`ring_cap`, `held`, `len`)
/// cleanly instead of leaving poisoned lazy handles or mismatched ring metadata.
pub(crate) struct DraftRollback {
    keep: usize,
    is_commit: bool,
    prev_kv: Option<MxArray>,
    prev_pooled: Option<MxArray>,
    prev_tail: Option<MxArray>,
    prev_held: usize,
    had_tail_buf: bool,
    mark: Option<IndexerMark>,
}

impl DraftRollback {
    pub(crate) fn capture(d: &Draft, rows: usize, is_commit: bool) -> Result<Self> {
        let keep = d.len();
        let index = d.index();
        let prev_kv = d.kv().cuda_buf_clone();
        let prev_pooled = index.cuda_pooled_buf_clone();
        let prev_tail = index.cuda_tail_rows_clone();
        let prev_held = index.held();
        let had_tail_buf = index.tail().rows().is_some();
        let fast_rb = (index.is_empty() && rows <= index.tail().target_ring_cap())
            || (index.tail().ring_cap() > 0 && rows <= index.tail().rollback_slack());
        let mark = if fast_rb {
            None
        } else {
            let m_snap = index.mark();
            if let Some(tail_rows) = m_snap.tail().rows() {
                MxArray::eval_arrays_with_context(&[tail_rows], "hy_v4_flash MTP rollback mark")?;
            }
            Some(m_snap)
        };
        Ok(Self {
            keep,
            is_commit,
            prev_kv,
            prev_pooled,
            prev_tail,
            prev_held,
            had_tail_buf,
            mark,
        })
    }

    /// Lazy rollback capture for single-step CUDA draft calls: never calls
    /// `eval_arrays_with_context`, and skips `index.mark()` when `!mutates_index`.
    pub(crate) fn capture_for_draft(d: &Draft, mutates_index: bool) -> Self {
        Self::capture_for_proposal(d, usize::from(mutates_index))
    }

    /// Lazy rollback capture across a multi-depth CUDA proposal of up to
    /// `max_steps` draft rows: never calls `eval_arrays_with_context` (0 host
    /// syncs) and uses O(1) ring rollback whenever `max_steps` fits within
    /// `rollback_slack()`.
    pub(crate) fn capture_for_proposal(d: &Draft, max_steps: usize) -> Self {
        let keep = d.len();
        let index = d.index();
        let prev_kv = d.kv().cuda_buf_clone();
        let prev_pooled = index.cuda_pooled_buf_clone();
        let prev_tail = index.cuda_tail_rows_clone();
        let prev_held = index.held();
        let had_tail_buf = index.tail().rows().is_some();
        let fast_rb = max_steps == 0
            || (index.is_empty() && max_steps <= index.tail().target_ring_cap())
            || (index.tail().ring_cap() > 0 && max_steps <= index.tail().rollback_slack());
        let mark = (!fast_rb).then(|| index.mark());
        Self {
            keep,
            is_commit: false,
            prev_kv,
            prev_pooled,
            prev_tail,
            prev_held,
            had_tail_buf,
            mark,
        }
    }

    pub(crate) fn keep(&self) -> usize {
        self.keep
    }

    pub(crate) fn is_commit(&self) -> bool {
        self.is_commit
    }

    pub(crate) fn restore(self, d: &mut Draft) {
        let (kv, index) = d.kv_and_index_mut();
        kv.cuda_restore_buf_opt(self.prev_kv);
        let _ = kv.truncate(self.keep);
        index.cuda_restore_pooled_buf(self.prev_pooled);
        index.cuda_restore_tail_rows(self.prev_tail);
        if let Some(m_snap) = self.mark {
            let _ = index.restore(m_snap);
        } else if !self.had_tail_buf {
            let _ = index.reset_empty();
        } else if index.len() > self.keep {
            let _ = index.rollback_push(self.keep, self.prev_held);
        }
    }
}

/// The MTP layer; built once at load.
pub struct MtpLayer {
    layer: usize,
    dim: i64,
    eps: f32,
    w: LayerWeights,
    mla: Mla,
    indexer: Indexer,
    ffn: LayerFfn,
    /// MLA RoPE inverse frequencies (the commit path's own K rows).
    inv_freqs: MxArray,
    /// `token_embd` as a packed embedding: the draft inputs.
    embedding: Embedding,
    /// Optional draft-only SymQ8 copy of `output.weight`; trunk verification
    /// always uses the lossless BF16 trunk head.
    draft_head: Option<Dense>,
    cuda_cache: Option<super::cuda_forward::MtpCudaCache>,
    bytes: u64,
    _guard: CacheLimitGuard,
    _draft_head_guard: Option<CacheLimitGuard>,
}

/// The draft-input embedding over `token_embd`'s codes: rows equal to
/// `Dense::rows`' (f16 for Q8_0 codes).
fn draft_embedding(token_embd: &Dense, vocab: usize, dim: usize) -> Result<Embedding> {
    let (v, d) = (
        u32::try_from(vocab).map_err(|_| bad("vocab exceeds u32"))?,
        u32::try_from(dim).map_err(|_| bad("dim exceeds u32"))?,
    );
    match token_embd {
        Dense::Array(a) => Embedding::from_weight(a),
        Dense::Q8 { w, scales } | Dense::SymQ8 { w, scales } => {
            let b = scales
                .astype(DType::Float32)?
                .mul_scalar(-128.0)?
                .astype(scales.dtype()?)?;
            MxArray::eval_arrays_with_context(&[&b], "hy_v4_flash MTP embedding")?;
            let mut e = Embedding::new_uninitialized(v, d)?;
            e.load_quantized_packed(w, scales, Some(&b), 32, 8, "affine")?;
            Ok(e)
        }
        Dense::Qmm { w, scales, biases } => {
            let mut e = Embedding::new_uninitialized(v, d)?;
            e.load_quantized_packed(w, scales, Some(biases), 32, 8, "affine")?;
            Ok(e)
        }
        Dense::Qmm4 { w, scales, biases } => {
            let mut e = Embedding::new_uninitialized(v, d)?;
            e.load_quantized_packed(w, scales, Some(biases), 64, 4, "affine")?;
            Ok(e)
        }
        Dense::MmapQ8_0 {
            buf, byte_offset, ..
        } => {
            let mut e = Embedding::new_uninitialized(v, d)?;
            e.load_gguf_q8_0_mmap(buf, *byte_offset)?;
            Ok(e)
        }
        Dense::MmapBf16 { .. } | Dense::Nvfp4 { .. } => Embedding::from_weight(&token_embd.f32()?),
    }
}

impl MtpLayer {
    /// Reads blk.{n_layers} through the headers and descriptors the trunk
    /// was loaded with and builds the layer beside `model`. Model thread
    /// only.
    pub fn load(scan: &Scan, shards: &ShardSet, model: &Model) -> Result<Self> {
        let w = mtp_weights::load(scan, shards)?;
        let tok = model.weights().token_embd();
        Self::new_with_head(model.cfg(), w, tok, Some(model.weights().output()))
    }

    pub fn new(
        cfg: &super::config::HyV4FlashConfig,
        mw: MtpWeights,
        token_embd: &Dense,
    ) -> Result<Self> {
        Self::new_with_head(cfg, mw, token_embd, None)
    }

    pub fn new_with_head(
        cfg: &super::config::HyV4FlashConfig,
        mw: MtpWeights,
        token_embd: &Dense,
        output_head: Option<&Dense>,
    ) -> Result<Self> {
        let MtpWeights {
            layer,
            weights: w,
            experts,
            bytes,
            guard,
            ..
        } = mw;
        let l = cfg
            .layers
            .get(layer)
            .ok_or_else(|| bad(format!("layer {layer} of {}", cfg.layers.len())))?;
        if !l.mtp || layer != cfg.n_layers {
            return Err(bad(format!("layer {layer} is not the MTP layer")));
        }
        if !matches!(w.residual, Residual::Mtp(_)) || w.engram.is_some() {
            return Err(bad("trunk weights where the MTP layer is expected"));
        }
        let iw = w
            .indexer
            .as_ref()
            .ok_or_else(|| bad("the MTP layer has no indexer weights"))?;
        let g = Geometry::of(cfg, layer)?;
        let inv_freqs = rope_inv_freqs(&inv_freqs(g.rope_dim, g.rope_theta, None))?;
        let indexer = Indexer::new(IndexerGeometry::of(cfg, layer)?, iw)?;
        let mla = Mla::new(g, &w.attn)?;
        let cuda_cache = super::cuda_forward::MtpCudaCache::build(cfg, layer, &w, &experts)?;
        let ffn = LayerFfn::new(
            &FfnConfig::of(cfg, layer)?,
            layer,
            &w.ffn,
            Some(ExpertSource::Resident(experts)),
        )?;
        let embedding = draft_embedding(token_embd, cfg.vocab_size, cfg.dim)?;
        let draft_head = match output_head {
            Some(head) => build_draft_head(head)?,
            None => None,
        };
        let draft_head_bytes = draft_head.as_ref().map_or(0, |h| h.nbytes() as u64);
        let draft_head_guard =
            (draft_head_bytes > 0).then(|| coordinator().register(draft_head_bytes));
        let total_bytes = bytes
            .checked_add(draft_head_bytes)
            .ok_or_else(|| bad("MTP layer bytes overflow u64"))?;
        Ok(Self {
            layer,
            dim: cfg.dim as i64,
            eps: cfg.norm_eps,
            w,
            mla,
            indexer,
            ffn,
            inv_freqs,
            embedding,
            draft_head,
            cuda_cache,
            bytes: total_bytes,
            _guard: guard,
            _draft_head_guard: draft_head_guard,
        })
    }

    pub fn draft_head(&self) -> Option<&Dense> {
        self.draft_head.as_ref()
    }

    pub(crate) fn cuda_cache(&self) -> Option<&super::cuda_forward::MtpCudaCache> {
        self.cuda_cache.as_ref()
    }

    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn cuda_fast_active(&self) -> bool {
        self.cuda_cache.is_some() && super::cuda_forward::cuda_fast_enabled()
    }

    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn cuda_fast_active(&self) -> bool {
        self.cuda_cache.is_some() && super::cuda_forward::cuda_fast_enabled()
    }

    pub(crate) fn weights(&self) -> &LayerWeights {
        &self.w
    }

    pub(crate) fn nextn_weights(&self) -> Result<&NextnWeights> {
        self.nextn()
    }

    pub(crate) fn indexer_weights_ref(&self) -> Result<&super::weights::IndexerWeights> {
        self.indexer_weights()
    }

    pub(crate) fn eps(&self) -> f32 {
        self.eps
    }

    pub(crate) fn dim(&self) -> i64 {
        self.dim
    }

    pub(crate) fn mla(&self) -> &Mla {
        &self.mla
    }

    pub(crate) fn indexer(&self) -> &Indexer {
        &self.indexer
    }

    pub(crate) fn ffn(&self) -> &LayerFfn {
        &self.ffn
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    /// Bytes of the held weights.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn embedding(&self) -> &Embedding {
        &self.embedding
    }

    /// An empty draft for a sequence of at most `cap` trunk positions.
    pub fn new_draft(&self, cap: usize) -> Draft {
        Draft::new(
            self.mla.geometry().row() as i64,
            self.indexer.geometry(),
            cap,
        )
    }

    fn nextn(&self) -> Result<&NextnWeights> {
        match &self.w.residual {
            Residual::Mtp(n) => Ok(n),
            Residual::Hc { .. } => Err(bad("the MTP layer has HC weights")),
        }
    }

    /// `eh_proj · [rms(e)·enorm ; rms(h)·hnorm]` `[m, d]` f32.
    fn eh(&self, e: &MxArray, h: &MxArray) -> Result<MxArray> {
        let n = self.nextn()?;
        if let Some(cat) = try_mtp_eh_norm_concat(e, h, &n.enorm, &n.hnorm, self.eps)? {
            return qlinear(&cat, &n.eh_proj);
        }
        let a = rms_norm(&e.astype(DType::Float32)?, &n.enorm, self.eps)?;
        let b = rms_norm(&h.astype(DType::Float32)?, &n.hnorm, self.eps)?;
        qlinear(&MxArray::concatenate(&a, &b, 1)?, &n.eh_proj)
    }

    /// `rms(x)·attn_norm` and the K/V rows of `x [m, d]` at MTP rows
    /// `at..at + m` (`Mla::project` at RoPE `at + 1`, without the queries).
    fn latent(&self, x: &MxArray, at: usize) -> Result<(MxArray, MxArray)> {
        let g = self.mla.geometry();
        let w = &self.w.attn;
        let m = x.shape_at(0)?;
        let (kv_lora, rd) = (g.kv_lora as i64, g.rope_dim as i64);
        let pos: Vec<u64> = (at + 1..at + 1 + m as usize).map(|p| p as u64).collect();
        let xn = rms_norm(&x.astype(DType::Float32)?, &w.norm, g.eps)?;
        let ckv = qlinear(&xn, &w.kv_a)?;
        let kv = rms_norm(&ckv.slice(&[0, 0], &[m, kv_lora])?, &w.kv_a_norm, g.eps)?;
        let k_pe = fast_rope(
            &ckv.slice(&[0, kv_lora], &[m, kv_lora + rd])?,
            &self.inv_freqs,
            &pos,
        )?;
        Ok((xn, MxArray::concatenate(&kv, &k_pe, -1)?))
    }

    fn indexer_weights(&self) -> Result<&super::weights::IndexerWeights> {
        self.w
            .indexer
            .as_ref()
            .ok_or_else(|| bad("the MTP layer has no indexer weights"))
    }

    /// Appends the exact rows pairing `h [m, d]` (trunk outputs) with the
    /// next tokens `ids` (m) at the end of `d`; their K/V and indexer keys
    /// only. On error `d` is as it was.
    pub fn commit(&self, model: &Model, d: &mut Draft, h: &MxArray, ids: &[u32]) -> Result<()> {
        if self.cuda_fast_active() {
            return super::cuda_forward::mtp_commit_cuda(self, model, d, h, ids);
        }
        self.commit_eager(model, d, h, ids)
    }

    /// Like [`Self::commit`], leaving CUDA deferred KV/indexer updates in the
    /// caller's active `DeferScope` with zero blocking host sync so they fuse
    /// into the immediately following draft or trunk forward.
    pub(crate) fn commit_lazy(
        &self,
        model: &Model,
        d: &mut Draft,
        h: &MxArray,
        ids: &[u32],
    ) -> Result<()> {
        if self.cuda_fast_active() {
            return super::cuda_forward::mtp_commit_cuda_with_flush(self, model, d, h, ids, false);
        }
        self.commit_eager(model, d, h, ids)
    }

    fn commit_eager(&self, model: &Model, d: &mut Draft, h: &MxArray, ids: &[u32]) -> Result<()> {
        let at = d.len();
        let m = ids.len();
        if m == 0 || h.shape_at(0)? as usize != m {
            return Err(bad(format!(
                "commit of {m} ids with {:?} hiddens",
                h.shape()?.as_ref()
            )));
        }
        if at + m > d.cap {
            return Err(bad(format!(
                "commit to {} past the {} rows a draft holds",
                at + m,
                d.cap
            )));
        }
        let tok = MxArray::from_uint32(ids, &[m as i64])?;
        let e = model.weights().token_embd().rows(&tok)?;
        let x = self.eh(&e, h)?;
        let (xn, kv) = self.latent(&x, at)?;
        let iw = self.indexer_weights()?;
        let mark = d.index.mark();
        self.indexer.update(iw, &xn, at, &mut d.index)?;
        if let Err(e) = d.kv.write(&kv, at) {
            d.index.restore(mark)?;
            return Err(e);
        }
        Ok(())
    }

    /// One draft row at the end of `d` from `h [1, 1, d]` (a trunk or MTP
    /// output) and `emb [1, 1, d]` (the next token's embedding):
    /// `(h_mtp [1, 1, d], logits [1, vocab])`. On error `d` is as it was.
    pub fn draft(
        &self,
        model: &Model,
        d: &mut Draft,
        h: &MxArray,
        emb: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        self.draft_with_flush(model, d, h, emb, true, true)
    }

    /// Like [`Self::draft`], leaving deferred KV/indexer updates unevaluated so
    /// multi-depth draft chains sync once after all depth steps.
    pub fn draft_lazy(
        &self,
        model: &Model,
        d: &mut Draft,
        h: &MxArray,
        emb: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        self.draft_with_flush(model, d, h, emb, false, true)
    }

    /// Like [`Self::draft_lazy`], skipping `d.index.update` when `persist_state`
    /// is false (last draft step before `settle()`).
    pub fn draft_lazy_with_persist(
        &self,
        model: &Model,
        d: &mut Draft,
        h: &MxArray,
        emb: &MxArray,
        persist_state: bool,
    ) -> Result<(MxArray, MxArray)> {
        self.draft_with_flush(model, d, h, emb, false, persist_state)
    }

    fn draft_with_flush(
        &self,
        model: &Model,
        d: &mut Draft,
        h: &MxArray,
        emb: &MxArray,
        flush: bool,
        persist_state: bool,
    ) -> Result<(MxArray, MxArray)> {
        if self.cuda_cache.is_some() && super::cuda_forward::cuda_fast_enabled() {
            return super::cuda_forward::mtp_draft_cuda(
                self,
                model,
                d,
                h,
                emb,
                flush,
                persist_state,
            );
        }
        let _scope = flush.then(super::stats::DeferScope::enter);
        let at = d.len();
        if at >= d.cap {
            return Err(bad(format!("draft row {at} past the {} rows held", d.cap)));
        }
        let x = self.eh(&emb.reshape(&[1, self.dim])?, &h.reshape(&[1, self.dim])?)?;
        let w = &self.w.attn;
        let p = self.mla.project(w, &x, at + 1)?;
        let prev_held = d.index.held();
        let fast_rb = persist_state && d.index.tail().rollback_slack() >= 1;
        let mark = (persist_state && !fast_rb).then(|| d.index.mark());
        let call = Call {
            x: &p.x,
            qr: &p.qr,
            start: at,
            kind: RowKind::Decode,
        };
        let idx = if persist_state {
            self.indexer
                .select(self.indexer_weights()?, call, &mut d.index)?
        } else {
            self.indexer
                .select_readonly(self.indexer_weights()?, call, &mut d.index)?
        };
        if let Err(e) = d.kv.write(&p.kv, at) {
            if let Some(m) = mark {
                d.index.restore(m)?;
            } else if fast_rb {
                d.index.rollback_push(at, prev_held)?;
            }
            return Err(e);
        }
        let out = self.finish_draft(model, d, &x, &p, &idx, flush);
        if out.is_err() {
            d.kv.truncate(at)?;
            if let Some(m) = mark {
                d.index.restore(m)?;
            } else if fast_rb {
                d.index.rollback_push(at, prev_held)?;
            }
        }
        out
    }

    /// Batched draft step over `B = drafts.len()` active lanes sharing
    /// `eh_proj`, `mla.project_at`, `mla.finish_with_gate`, `ffn`,
    /// `shared_head_norm`, and the vocab head in a single pass.
    /// `h` and `emb` are `[B, dim]`; returns `(h_mtp [B, dim], logits [B, vocab])`.
    /// Does not flush `stats::defer`; the caller owns the enclosing `DeferScope`
    /// and evaluates once across all depth steps. On error every mutated lane is
    /// rolled back to its entry length.
    pub fn draft_batch(
        &self,
        model: &Model,
        drafts: &mut [&mut Draft],
        h: &MxArray,
        emb: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let persist = vec![true; drafts.len()];
        self.draft_batch_with_persist(model, drafts, h, emb, &persist)
    }

    /// Like [`Self::draft_batch`], skipping `d.index.update` for each lane
    /// where `persist[i]` is false (the lane's last draft step before `settle()`).
    pub fn draft_batch_with_persist(
        &self,
        model: &Model,
        drafts: &mut [&mut Draft],
        h: &MxArray,
        emb: &MxArray,
        persist: &[bool],
    ) -> Result<(MxArray, MxArray)> {
        let b = drafts.len();
        if b == 0 {
            return Err(bad("draft_batch requires at least one lane"));
        }
        if persist.len() != b {
            return Err(bad(format!(
                "draft_batch got {} persist flags for {b} lanes",
                persist.len()
            )));
        }
        if self.cuda_cache.is_some() && super::cuda_forward::cuda_fast_enabled() && b <= 65_535 {
            return super::cuda_forward::mtp_draft_batch_cuda(self, model, drafts, h, emb, persist);
        }
        let bi = b as i64;
        let h2 = h.reshape(&[bi, self.dim])?;
        let e2 = emb.reshape(&[bi, self.dim])?;
        let mut ats = Vec::with_capacity(b);
        let mut positions = Vec::with_capacity(b);
        for (i, d) in drafts.iter().enumerate() {
            let at = d.len();
            if at >= d.cap {
                return Err(bad(format!(
                    "lane {i} draft row {at} past the {} rows held",
                    d.cap
                )));
            }
            ats.push(at);
            positions.push((at + 1) as u64);
        }

        let x = self.eh(&e2, &h2)?;
        let w = &self.w.attn;
        let g = self.mla.geometry();
        let iw = self.indexer_weights()?;
        let p = self.mla.project_at(w, &x, &positions)?;

        let px_w = p.x.shape_at(1)?;
        let pqr_w = p.qr.shape_at(1)?;
        let pq_h = p.q.shape_at(1)?;
        let pq_d = p.q.shape_at(2)?;
        let pkv_w = p.kv.shape_at(1)?;

        let mut marks: Vec<Option<IndexerMark>> = Vec::with_capacity(b);
        let mut fast_rbs: Vec<Option<usize>> = Vec::with_capacity(b);
        let mut kv_written = 0usize;
        let mut attn_parts: Vec<MxArray> = Vec::with_capacity(b);
        let core_res: Result<MxArray> = (|| {
            for (i, d) in drafts.iter_mut().enumerate() {
                let at = ats[i];
                let keep_idx = persist[i];
                let lo = i as i64;
                let hi = lo + 1;
                let (px_i, pqr_i, pq_i, pkv_i) = if b == 1 {
                    (p.x.clone(), p.qr.clone(), p.q.clone(), p.kv.clone())
                } else {
                    (
                        p.x.slice(&[lo, 0], &[hi, px_w])?,
                        p.qr.slice(&[lo, 0], &[hi, pqr_w])?,
                        p.q.slice(&[lo, 0, 0], &[hi, pq_h, pq_d])?,
                        p.kv.slice(&[lo, 0], &[hi, pkv_w])?,
                    )
                };
                let fast_rb = keep_idx && d.index.tail().rollback_slack() >= 1;
                fast_rbs.push(fast_rb.then(|| d.index.held()));
                marks.push((keep_idx && !fast_rb).then(|| d.index.mark()));
                let call = Call {
                    x: &px_i,
                    qr: &pqr_i,
                    start: at,
                    kind: RowKind::Decode,
                };
                let idx = if keep_idx {
                    self.indexer.select(iw, call, &mut d.index)?
                } else {
                    self.indexer.select_readonly(iw, call, &mut d.index)?
                };
                d.kv.write(&pkv_i, at)?;
                kv_written = i + 1;
                let o_i = gather_sink_attention(
                    &pq_i,
                    d.kv.rows()?,
                    &idx,
                    g.kv_lora as i64,
                    &w.sinks,
                    g.scale,
                )?;
                attn_parts.push(o_i);
            }
            if attn_parts.len() == 1 {
                Ok(attn_parts.swap_remove(0))
            } else {
                MxArray::concatenate_many(attn_parts.iter().collect(), Some(0))
            }
        })();

        let out = core_res.and_then(|o| self.draft_tail(model, &x, &p, &o));

        if out.is_err() {
            for (j, mark) in marks.into_iter().enumerate() {
                if j < kv_written {
                    let _ = drafts[j].kv.truncate(ats[j]);
                }
                if let Some(m) = mark {
                    let _ = drafts[j].index.restore(m);
                } else if let Some(prev_held) = fast_rbs.get(j).copied().flatten()
                    && drafts[j].index.len() > ats[j]
                {
                    let _ = drafts[j].index.rollback_push(ats[j], prev_held);
                }
            }
        }
        out
    }

    /// Fused post-attention -> FFN -> shared_head_norm -> draft LM head tail.
    fn draft_tail(
        &self,
        model: &Model,
        x: &MxArray,
        p: &Projected,
        o: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let w = &self.w.attn;
        let attn_raw = self
            .mla
            .finish_raw_with_gate(w, &p.x, p.gate_lin.as_ref(), o)?;
        let (x, ffn_in) = if let Some((Some(x_after), fn_in)) = try_post_norm_add_rms_norm(
            x,
            &attn_raw,
            &w.post_norm,
            &self.w.ffn_norm,
            self.eps,
            true,
        )? {
            (x_after, fn_in)
        } else {
            let attn_out = rms_norm(&attn_raw, &w.post_norm, self.eps)?;
            let x_after = x.add(&attn_out)?;
            let fn_in = rms_norm(&x_after, &self.w.ffn_norm, self.eps)?;
            (x_after, fn_in)
        };
        let (f_raw, _) =
            self.ffn
                .forward_normed_raw(&self.w, &ffn_in, RowKind::Decode, false, None)?;
        let n = self.nextn()?;
        let h_out = if let Some((_, h)) = try_post_norm_add_rms_norm(
            &x,
            &f_raw,
            &self.w.post_ffw_norm,
            &n.shared_head_norm,
            self.eps,
            false,
        )? {
            h
        } else {
            let f_out = rms_norm(&f_raw, &self.w.post_ffw_norm, self.eps)?;
            let x_after = x.add(&f_out)?;
            rms_norm(&x_after, &n.shared_head_norm, self.eps)?
        };
        let head = self
            .draft_head
            .as_ref()
            .unwrap_or_else(|| model.weights().output());
        let logits = head_rows(&h_out, head)?;
        Ok((h_out, logits))
    }

    fn finish_draft(
        &self,
        model: &Model,
        d: &Draft,
        x: &MxArray,
        p: &Projected,
        idx: &MxArray,
        flush: bool,
    ) -> Result<(MxArray, MxArray)> {
        let g = self.mla.geometry();
        let w = &self.w.attn;
        let o =
            gather_sink_attention(&p.q, d.kv.rows()?, idx, g.kv_lora as i64, &w.sinks, g.scale)?;
        let (h, logits) = self.draft_tail(model, x, p, &o)?;
        if flush {
            super::stats::flush("hy_v4_flash MTP draft")?;
        }
        Ok((h.reshape(&[1, 1, self.dim])?, logits))
    }
}

/// A sequence: the trunk session and, with an MTP layer, its draft one row
/// behind (`lag`).
pub struct Lagged {
    trunk: Session,
    draft: Option<Draft>,
    /// The newest point a decode step left at a block row.
    held: Option<LagMark>,
}

#[derive(Clone)]
enum DraftSnap {
    Off,
    At(DraftMark),
    /// Taken while the draft was not settled: never restored.
    Unsettled,
}

/// A point of a `Lagged` to go back to.
#[derive(Clone)]
pub struct LagMark {
    trunk: Mark,
    draft: DraftSnap,
}

impl Snapshot for LagMark {
    fn len(&self) -> usize {
        self.trunk.len()
    }
}

impl LagMark {
    pub fn trunk(&self) -> &Mark {
        &self.trunk
    }

    /// The draft at the mark: `Ok(None)` without an MTP layer; an error
    /// when it was not settled there.
    pub fn draft(&self) -> Result<Option<&DraftMark>> {
        match &self.draft {
            DraftSnap::Off => Ok(None),
            DraftSnap::At(m) => Ok(Some(m)),
            DraftSnap::Unsettled => Err(bad("a mark taken while the draft was not settled")),
        }
    }
}

impl Lagged {
    pub fn new(trunk: Session, draft: Option<Draft>) -> Self {
        Self {
            trunk,
            draft,
            held: None,
        }
    }

    /// The newest point a decode step left at a block row, while the
    /// sequence still holds it.
    pub fn held(&self) -> Option<&LagMark> {
        self.held.as_ref().filter(|m| self.can_restore(m))
    }

    /// Forgets a held point past `len`.
    fn drop_held_above(&mut self, len: usize) {
        if self.held.as_ref().is_some_and(|m| m.len() > len) {
            self.held = None;
        }
    }

    /// Fills an empty sequence with a stored state of `tokens`: the trunk
    /// from `state`'s layers and the indexed layers' rows of `runs`, the
    /// draft from its MTP part. On error the sequence is empty.
    pub fn fill(
        &mut self,
        tokens: &[u32],
        state: &PrefixState,
        runs: &mut dyn Iterator<Item = Vec<(MxArray, MxArray)>>,
    ) -> Result<()> {
        if state.row != tokens.len() {
            return Err(bad(format!(
                "a state at row {} for {} tokens",
                state.row,
                tokens.len()
            )));
        }
        match (&self.draft, &state.draft) {
            (None, None) | (Some(_), Some(_)) => {}
            (Some(_), None) if state.is_media() => {
                self.draft = None;
            }
            _ => return Err(Self::mismatch()),
        }
        self.trunk.fill(tokens, &state.layers, runs)?;
        self.trunk.set_media(
            state.rope_delta,
            state.media_digests.clone(),
            state.media_prompt_len,
        );
        if let (Some(d), Some(ds)) = (self.draft.as_mut(), &state.draft)
            && let Err(e) = fill_draft(d, ds)
        {
            self.trunk.truncate(0)?;
            return Err(e);
        }
        Ok(())
    }

    pub fn trunk(&self) -> &Session {
        &self.trunk
    }

    pub fn draft(&self) -> Option<&Draft> {
        self.draft.as_ref()
    }

    pub fn parts(&mut self) -> (&mut Session, Option<&mut Draft>) {
        (&mut self.trunk, self.draft.as_mut())
    }

    pub fn drop_draft(&mut self) {
        if self.draft.take().is_some() {
            self.held = None;
        }
    }

    pub fn len(&self) -> usize {
        self.trunk.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trunk.is_empty()
    }

    pub fn tokens(&self) -> &[u32] {
        self.trunk.tokens()
    }

    pub fn nbytes(&self) -> usize {
        self.trunk.nbytes() + self.draft.as_ref().map_or(0, Draft::nbytes)
    }

    /// The draft length `truncate(len)` leaves, when it can.
    fn draft_fits(&self, len: usize) -> Result<usize> {
        let Some(d) = &self.draft else {
            return Ok(0);
        };
        let keep = len.saturating_sub(1);
        if d.len() < keep {
            return Err(bad(format!(
                "the draft holds {} rows, a trunk of {len} needs {keep}",
                d.len()
            )));
        }
        if len > 0 && d.seed(len - 1).is_none() {
            return Err(bad(format!("no seed for trunk row {}", len - 1)));
        }
        if !d.can_cut(keep) {
            return Err(bad(format!("the draft indexer cannot go back to {keep}")));
        }
        Ok(keep)
    }

    /// Whether `truncate(len)` would succeed.
    pub fn keeps(&self, len: usize, kpool: usize) -> bool {
        session_keeps(&self.trunk, len, kpool) && self.draft_fits(len).is_ok()
    }

    /// The draft cut to `trunk - 1` rows.
    pub fn settle(&mut self) -> Result<()> {
        let keep = self.trunk.len().saturating_sub(1);
        match self.draft.as_mut() {
            Some(d) if d.len() > keep => d.cut(keep),
            _ => Ok(()),
        }
    }

    fn mismatch() -> Error {
        bad("an MTP layer without a draft, or a draft without the layer")
    }

    /// One prefill chunk: the trunk rows and the MTP rows they close. On
    /// error the sequence is as it was.
    pub fn prefill(
        &mut self,
        model: &Model,
        mtp: Option<&MtpLayer>,
        ids: &[u32],
        want: Want,
        cancel: &dyn Fn(usize) -> bool,
    ) -> Result<Output> {
        let (m, d) = match (mtp, self.draft.as_mut()) {
            (None, None) => {
                return model.forward(
                    &mut self.trunk,
                    ids,
                    RowKind::Prefill,
                    want,
                    Some(cancel),
                    None,
                );
            }
            (Some(m), Some(d)) => (m, d),
            _ => return Err(Self::mismatch()),
        };
        let start = self.trunk.len();
        if d.len() != start.saturating_sub(1) {
            return Err(bad(format!(
                "a chunk at {start} with {} draft rows",
                d.len()
            )));
        }
        let mark = self.trunk.mark();
        let all = Want {
            hidden: true,
            ..want
        };
        let mut out = model.forward(
            &mut self.trunk,
            ids,
            RowKind::Prefill,
            all,
            Some(cancel),
            None,
        )?;
        let h = out
            .hidden
            .take()
            .ok_or_else(|| bad("the trunk returned no hidden rows"))?;
        let draft_mark = d.mark(start);
        let lagged = {
            let _scope = super::stats::DeferScope::enter();
            lag_chunk(m, model, d, start, ids, &h)
                .and_then(|()| super::stats::flush("hy_v4_flash MTP lag"))
        };
        if let Err(e) = lagged {
            if let Some(dm) = draft_mark {
                let _ = d.restore(&dm);
            }
            return Err(match self.trunk.restore(&mark) {
                Ok(()) => e,
                Err(r) => bad(format!(
                    "{}; the trunk could not go back: {}",
                    e.reason, r.reason
                )),
            });
        }
        if want.hidden {
            out.hidden = Some(h);
        }
        Ok(out)
    }

    /// One decode row of `token`: the MTP row it closes (none when the
    /// draft already holds it), then the trunk row. Returns the last-row
    /// logits and, with a draft, the trunk output row `[1, d]`.
    pub fn step(
        &mut self,
        model: &Model,
        mtp: Option<&MtpLayer>,
        token: u32,
    ) -> Result<(MxArray, Option<MxArray>)> {
        let (m, d) = match (mtp, self.draft.as_mut()) {
            (None, None) => {
                let l = model.forward_last(&mut self.trunk, &[token], RowKind::Decode, None)?;
                if self.trunk.len().is_multiple_of(BLOCK_ROWS) {
                    self.held = Some(self.snap());
                }
                return Ok((l, None));
            }
            (Some(m), Some(d)) => (m, d),
            _ => return Err(Self::mismatch()),
        };
        let p = self.trunk.len();
        let at = d.len();
        let fuse_cuda_commit = m.cuda_fast_active() && !super::stats::profiling();
        let _fused_scope = fuse_cuda_commit.then(super::stats::DeferScope::enter);
        let mut fused_rollback = None;
        if at + 1 == p {
            let seed = d
                .seed(at)
                .cloned()
                .ok_or_else(|| bad(format!("no seed for trunk row {at}")))?;
            if fuse_cuda_commit {
                let rb = DraftRollback::capture(d, 1, true)?;
                if let Err(e) = m.commit_lazy(model, d, &seed, &[token]) {
                    crate::array::synchronize();
                    rb.restore(d);
                    return Err(e);
                }
                fused_rollback = Some(rb);
            } else {
                let committed = {
                    let _scope = super::stats::DeferScope::enter();
                    m.commit(model, d, &seed, &[token])
                        .and_then(|()| super::stats::flush("hy_v4_flash MTP lag"))
                };
                if let Err(e) = committed {
                    let _ = d.cut(at);
                    return Err(e);
                }
            }
        } else if at != p {
            return Err(bad(format!("a decode row at {p} with {at} draft rows")));
        }
        let want = Want {
            logits: super::model::Logits::Last,
            hidden: true,
            topk: false,
        };
        let out = model
            .forward(&mut self.trunk, &[token], RowKind::Decode, want, None, None)
            .and_then(|o| {
                let h = o
                    .hidden
                    .ok_or_else(|| bad("the trunk returned no hidden row"))?;
                let l = o
                    .logits
                    .ok_or_else(|| bad("the trunk returned no logits"))?;
                Ok((l, h))
            });
        let (logits, h) = match out {
            Ok(v) => v,
            Err(e) => {
                if let Some(rb) = fused_rollback {
                    crate::array::synchronize();
                    rb.restore(d);
                } else {
                    d.cut(at)?;
                }
                return Err(e);
            }
        };
        drop(_fused_scope);
        match Seeds::copies(&h, p) {
            Ok(rows) => d.seeds.extend(rows),
            Err(e) => {
                self.trunk.truncate(p)?;
                d.cut(at)?;
                return Err(e);
            }
        }
        if self.trunk.len().is_multiple_of(BLOCK_ROWS) {
            self.held = Some(self.snap());
        }
        Ok((logits, Some(h)))
    }

    fn clear(&mut self) -> Result<()> {
        self.held = None;
        self.trunk.truncate(0)?;
        if let Some(d) = self.draft.as_mut() {
            d.cut(0)?;
            d.seeds.clear();
        }
        Ok(())
    }
}

/// The MTP rows a prefill chunk of `ids` at `start` closes, from the
/// chunk's trunk outputs `h [n, d]`; the chunk's last rows become seeds.
pub fn lag_chunk(
    m: &MtpLayer,
    model: &Model,
    d: &mut Draft,
    start: usize,
    ids: &[u32],
    h: &MxArray,
) -> Result<()> {
    let seeds = lag_chunk_inner(m, model, d, start, ids, h, false)?;
    d.seeds.extend(seeds);
    Ok(())
}

/// Like [`lag_chunk`], calling [`MtpLayer::commit_lazy`] so deferred CUDA
/// KV/indexer updates flush once across all owners in the caller's `DeferScope`.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn lag_chunk_lazy(
    m: &MtpLayer,
    model: &Model,
    d: &mut Draft,
    start: usize,
    ids: &[u32],
    h: &MxArray,
) -> Result<()> {
    let seeds = lag_chunk_inner(m, model, d, start, ids, h, true)?;
    d.seeds.extend(seeds);
    Ok(())
}

/// Like [`lag_chunk_lazy`], returning the newly copied seed rows without
/// inserting them into `d.seeds` yet so a failed shared flush cannot evict
/// older committed seeds before rollback.
pub(crate) fn lag_chunk_lazy_staged(
    m: &MtpLayer,
    model: &Model,
    d: &mut Draft,
    start: usize,
    ids: &[u32],
    h: &MxArray,
) -> Result<Vec<(usize, MxArray)>> {
    lag_chunk_inner(m, model, d, start, ids, h, true)
}

fn lag_chunk_inner(
    m: &MtpLayer,
    model: &Model,
    d: &mut Draft,
    start: usize,
    ids: &[u32],
    h: &MxArray,
    lazy: bool,
) -> Result<Vec<(usize, MxArray)>> {
    let n = ids.len();
    let l = lag(start, n);
    let seeds = Seeds::copies(h, start)?;
    if l.rows > 0 {
        let dim = h.shape_at(1)?;
        let body = (n > 1)
            .then(|| h.slice(&[0, 0], &[n as i64 - 1, dim]))
            .transpose()?;
        let hs = match (l.seed, body) {
            (true, body) => {
                let seed = d
                    .seed(l.at)
                    .ok_or_else(|| bad(format!("no seed for trunk row {}", l.at)))?;
                match body {
                    Some(b) => MxArray::concatenate(seed, &b, 0)?,
                    None => seed.clone(),
                }
            }
            (false, Some(b)) => b,
            (false, None) => return Err(bad("a lag of rows without hidden rows")),
        };
        if lazy {
            m.commit_lazy(model, d, &hs, &ids[n - l.rows..])?;
        } else {
            m.commit(model, d, &hs, &ids[n - l.rows..])?;
        }
    }
    Ok(seeds)
}

impl Seq for Lagged {
    type Snap = LagMark;

    fn len(&self) -> usize {
        self.trunk.len()
    }

    fn tokens(&self) -> &[u32] {
        self.trunk.tokens()
    }

    fn cap(&self) -> usize {
        self.trunk.cap()
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        if len == 0 {
            return self.clear();
        }
        let keep = self.draft_fits(len)?;
        self.trunk.truncate(len)?;
        if let Some(d) = self.draft.as_mut() {
            d.cut(keep)?;
            d.seeds.cut(len);
        }
        self.drop_held_above(len);
        Ok(())
    }

    fn snap(&self) -> LagMark {
        let len = self.trunk.len();
        LagMark {
            trunk: self.trunk.mark(),
            draft: match &self.draft {
                None => DraftSnap::Off,
                Some(d) => d.mark(len).map_or(DraftSnap::Unsettled, DraftSnap::At),
            },
        }
    }

    fn restore(&mut self, s: &LagMark) -> Result<()> {
        self.drop_held_above(s.len());
        let dm = match (&self.draft, &s.draft) {
            (None, DraftSnap::Off) => return self.trunk.restore(&s.trunk),
            (Some(d), DraftSnap::At(dm)) if d.can_restore(dm) => dm,
            _ => return Err(bad("the mark does not fit this sequence's draft")),
        };
        self.trunk.restore(&s.trunk)?;
        let out = match self.draft.as_mut() {
            Some(d) => d.restore(dm),
            None => Err(Self::mismatch()),
        };
        if let Err(e) = out {
            return Err(match self.clear() {
                Ok(()) => e,
                Err(c) => bad(format!(
                    "{}; the sequence could not be cleared: {}",
                    e.reason, c.reason
                )),
            });
        }
        Ok(())
    }

    fn can_restore(&self, s: &LagMark) -> bool {
        let draft = match (&self.draft, &s.draft) {
            (None, DraftSnap::Off) => true,
            (Some(d), DraftSnap::At(dm)) => d.can_restore(dm),
            _ => false,
        };
        draft && self.trunk.can_restore(&s.trunk)
    }
}

/// Runs prefill chunks on a `Lagged`: the trunk model and its MTP layer.
pub struct LagRunner<'a> {
    pub model: &'a Model,
    pub mtp: Option<&'a MtpLayer>,
}

impl Runner<Lagged> for LagRunner<'_> {
    type Out = Output;

    fn can_truncate(&self, seq: &Lagged, len: usize) -> bool {
        seq.keeps(len, self.model.cfg().indexer.kpool)
    }

    fn run(
        &self,
        seq: &mut Lagged,
        ids: &[u32],
        want: Want,
        cancel: &dyn Fn(usize) -> bool,
    ) -> Result<Output> {
        seq.prefill(self.model, self.mtp, ids, want, cancel)
    }

    fn begin_prefill(&self, prompt: &[u32], from: usize, ends: &[usize]) {
        self.model.begin_prefill_engram(prompt, from, ends);
    }

    fn end_prefill(&self) {
        self.model.clear_prefill_engram();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_kv_slab_rows_doubles_to_32k_then_steps_by_16k() {
        let cap = 262_144;
        // Initial allocation from 0.
        assert_eq!(cuda_kv_slab_rows(0, 1, cap), 4096);
        assert_eq!(cuda_kv_slab_rows(0, 4096, cap), 4096);
        assert_eq!(cuda_kv_slab_rows(0, 4097, cap), 8192);
        assert_eq!(cuda_kv_slab_rows(0, 16_385, cap), 32_768);
        assert_eq!(cuda_kv_slab_rows(0, 32_768, cap), 32_768);
        assert_eq!(cuda_kv_slab_rows(0, 32_769, cap), 49_152);
        assert_eq!(cuda_kv_slab_rows(0, 65_537, cap), 81_920);
        assert_eq!(cuda_kv_slab_rows(0, 95_000, cap), 98_304);

        // Incremental growth ladder.
        let mut held = 0;
        let expected = [
            4096, 8192, 16_384, 32_768, 49_152, 65_536, 81_920, 98_304, 114_688, 131_072,
        ];
        for &want_held in &expected {
            held = cuda_kv_slab_rows(held, held + 1, cap);
            assert_eq!(held, want_held);
        }

        // Clamps to cap cleanly.
        assert_eq!(cuda_kv_slab_rows(0, 1, 1024), 1024);
        assert_eq!(cuda_kv_slab_rows(65_536, 65_537, 70_000), 70_000);
        assert_eq!(cuda_kv_slab_rows(245_760, 260_000, cap), cap);
    }
}
