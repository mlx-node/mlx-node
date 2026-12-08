//! Sparse sink attention over cached latent rows, gather-then-cast: each
//! query row reads only the key rows its index row lists, and only those
//! gathered rows are cast to f32. One key row is both K (all columns) and
//! V (its first `v_width` columns), as in the absorbed MLA form.
//!
//! Scores are f32, the row max is floored at -1e30 and the per-head sink
//! enters the denominator only (DS `sparse_sink_attention` rule,
//! `deepseek_v41/attention.rs:316-331`).

use napi::{Error, Result};

use super::moe::RowKind;
use crate::array::{DType, MxArray};

/// Minimum query row count to prefer the NAX prefill kernel over split-K.
const PREFILL_NAX_MIN_ROWS: i64 = 16;

pub(crate) fn mla_prefill_nax_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MLX_HY4_MLA_PREFILL_NAX").as_deref() != Ok("0"))
}

pub(crate) fn mla_sliding_prefill_nax_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("MLX_HY4_SLIDING_PREFILL_NAX").as_deref() != Ok("0")
            && mla_prefill_nax_enabled()
    })
}

/// Sliding-window NAX prefill attention reading directly from a circular
/// `WindowRing` (`is_ring = true`) or linear key window (`is_ring = false`)
/// without an `[S, window]` index table. Accepts combined `q [S, H, 576]`
/// (`q_pe = None`) or split `(q [S, H, 512], q_pe = Some([S, H, 64]))`.
#[cfg(not(feature = "test-hooks"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_sliding_sink_attention_prefill(
    q: &MxArray,
    q_pe: Option<&MxArray>,
    keys: &MxArray,
    sinks: &MxArray,
    v_width: i64,
    scale: f32,
    start_pos: usize,
    is_ring: bool,
    ring_cap: usize,
    window_size: usize,
    first_key: usize,
) -> Result<Option<MxArray>> {
    try_sliding_sink_attention_prefill_inner(
        q,
        q_pe,
        keys,
        sinks,
        v_width,
        scale,
        start_pos,
        is_ring,
        ring_cap,
        window_size,
        first_key,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn try_sliding_sink_attention_prefill(
    q: &MxArray,
    q_pe: Option<&MxArray>,
    keys: &MxArray,
    sinks: &MxArray,
    v_width: i64,
    scale: f32,
    start_pos: usize,
    is_ring: bool,
    ring_cap: usize,
    window_size: usize,
    first_key: usize,
) -> Result<Option<MxArray>> {
    try_sliding_sink_attention_prefill_inner(
        q,
        q_pe,
        keys,
        sinks,
        v_width,
        scale,
        start_pos,
        is_ring,
        ring_cap,
        window_size,
        first_key,
    )
}

#[allow(clippy::too_many_arguments)]
fn try_sliding_sink_attention_prefill_inner(
    q: &MxArray,
    q_pe: Option<&MxArray>,
    keys: &MxArray,
    sinks: &MxArray,
    v_width: i64,
    scale: f32,
    start_pos: usize,
    is_ring: bool,
    ring_cap: usize,
    window_size: usize,
    first_key: usize,
) -> Result<Option<MxArray>> {
    let (Ok(vw), Ok(sp), Ok(rc), Ok(ws), Ok(fk)) = (
        i32::try_from(v_width),
        i32::try_from(start_pos),
        i32::try_from(ring_cap),
        i32::try_from(window_size),
        i32::try_from(first_key),
    ) else {
        return Ok(None);
    };
    let q_is_f16 = q.dtype()? == DType::Float16
        && match q_pe {
            Some(pe) => pe.dtype()? == DType::Float16,
            None => true,
        };
    let qf = if q_is_f16 || q.dtype()? == DType::Float32 {
        q.clone()
    } else {
        q.astype(DType::Float32)?
    };
    let qpef = match q_pe {
        Some(pe) if q_is_f16 || pe.dtype()? == DType::Float32 => Some(pe.clone()),
        Some(pe) => Some(pe.astype(DType::Float32)?),
        None => None,
    };
    let qpe_ptr = qpef
        .as_ref()
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let sf = if sinks.dtype()? == DType::Float32 {
        sinks.clone()
    } else {
        sinks.astype(DType::Float32)?
    };
    // SAFETY: all handles are live arrays owned by this call.
    let handle = unsafe {
        mlx_sys::mlx_hy4_mla_prefill_sliding_nax(
            qf.as_raw_ptr(),
            qpe_ptr,
            keys.as_raw_ptr(),
            sf.as_raw_ptr(),
            vw,
            scale,
            sp,
            is_ring,
            rc,
            ws,
            fk,
            q_is_f16,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "hy_v4_flash mla_prefill_sliding_nax",
    )?))
}

/// Byte budget of one row chunk (gathered keys + scores), DS
/// `SPARSE_CHUNK_BYTES` (`deepseek_v41/attention.rs:262`).
pub const SPARSE_CHUNK_BYTES: usize = 1 << 30;
/// Most query rows in one chunk.
const MAX_CHUNK_ROWS: usize = 256;
/// Floor of the score row max: a row with no listed key gives zeros, not NaN.
const MAX_FLOOR: f32 = -1e30;

fn bad(msg: impl std::fmt::Display) -> Error {
    Error::from_reason(format!("Hy4 sparse attention: {msg}"))
}

fn dims(x: &MxArray) -> Result<Vec<i64>> {
    Ok(x.shape()?.as_ref().to_vec())
}

/// Bytes one query row needs: `kmax` gathered rows of `d` in the cache dtype
/// (2 B) and in f32, three `[h, kmax]` f32 score temporaries, q and o.
pub fn row_bytes(kmax: usize, h: usize, d: usize) -> usize {
    kmax * d * (2 + 4) + 4 * (3 * h * kmax + 2 * h * d)
}

/// Query rows per chunk so that `per_row` bytes per row stay within `budget`.
pub fn chunk_rows(per_row: usize, budget: usize) -> usize {
    (budget / per_row.max(1)).clamp(1, MAX_CHUNK_ROWS)
}

/// The cached rows a query gathers from.
#[derive(Clone, Copy)]
pub enum KeyRows<'a> {
    /// `[n, d]` rows, read by row id.
    Whole(&'a MxArray),
    /// Each row split over two planes `[n, d0]` and `[n, d - d0]` (the paged
    /// pool's K and V planes), read by slot id and joined.
    Split(&'a MxArray, &'a MxArray),
}

impl KeyRows<'_> {
    fn width(&self) -> Result<i64> {
        match self {
            Self::Whole(k) => match dims(k)?.as_slice() {
                &[_, d] => Ok(d),
                s => Err(bad(format!("keys {s:?} must be [n, d]"))),
            },
            Self::Split(k, v) => match (dims(k)?.as_slice(), dims(v)?.as_slice()) {
                (&[n, a], &[m, b]) if n == m => Ok(a + b),
                (a, b) => Err(bad(format!(
                    "key planes {a:?} and {b:?} must be [n, d0], [n, d1]"
                ))),
            },
        }
    }

    /// Number of key rows in the backing cache table.
    fn rows(&self) -> Result<i64> {
        match self {
            Self::Whole(k) => k.shape_at(0),
            Self::Split(k, _) => k.shape_at(0),
        }
    }

    /// The rows listed by `gid [r]`, `[r, d]` in the cache dtype.
    fn gather(&self, gid: &MxArray) -> Result<MxArray> {
        match self {
            Self::Whole(k) => k.take(gid, 0),
            Self::Split(k, v) => MxArray::concatenate(&k.take(gid, 0)?, &v.take(gid, 0)?, 1),
        }
    }
}

/// `q [s, h, d]` attends the rows of `keys [n, d]` listed by `idx [s, kmax]`
/// (i32, `-1` = no key); out `[s, h, v_width]` f32. `sinks [h]`.
pub fn gather_sink_attention(
    q: &MxArray,
    keys: &MxArray,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
) -> Result<MxArray> {
    gather_sink_attention_in(q, keys, idx, v_width, sinks, scale, SPARSE_CHUNK_BYTES)
}

/// `gather_sink_attention` with row-kind dispatch (`RowKind::Prefill` uses the
/// NAX tensor-op kernel when enabled and `s >= 16`).
pub fn gather_sink_attention_for(
    q: &MxArray,
    keys: &MxArray,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    kind: RowKind,
) -> Result<MxArray> {
    gather_rows_in(
        q,
        None,
        KeyRows::Whole(keys),
        idx,
        v_width,
        sinks,
        scale,
        SPARSE_CHUNK_BYTES,
        kind,
    )
}

/// `gather_sink_attention_for` accepting split `(q_abs [s, h, v_width], q_pe [s, h, d_rope])`.
#[cfg(not(feature = "test-hooks"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_sink_attention_split_q_for(
    q: &MxArray,
    q_pe: Option<&MxArray>,
    keys: &MxArray,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    kind: RowKind,
) -> Result<MxArray> {
    gather_rows_in(
        q,
        q_pe,
        KeyRows::Whole(keys),
        idx,
        v_width,
        sinks,
        scale,
        SPARSE_CHUNK_BYTES,
        kind,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn gather_sink_attention_split_q_for(
    q: &MxArray,
    q_pe: Option<&MxArray>,
    keys: &MxArray,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    kind: RowKind,
) -> Result<MxArray> {
    gather_rows_in(
        q,
        q_pe,
        KeyRows::Whole(keys),
        idx,
        v_width,
        sinks,
        scale,
        SPARSE_CHUNK_BYTES,
        kind,
    )
}

/// `gather_sink_attention` over `keys` from either source; `idx` lists row
/// ids of `Whole` rows or slot ids of `Split` planes.
pub fn gather_sink_attention_rows(
    q: &MxArray,
    keys: KeyRows<'_>,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
) -> Result<MxArray> {
    gather_rows_in(
        q,
        None,
        keys,
        idx,
        v_width,
        sinks,
        scale,
        SPARSE_CHUNK_BYTES,
        RowKind::Decode,
    )
}

/// `gather_sink_attention_rows` with row-kind dispatch.
pub fn gather_sink_attention_rows_for(
    q: &MxArray,
    keys: KeyRows<'_>,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    kind: RowKind,
) -> Result<MxArray> {
    gather_rows_in(
        q,
        None,
        keys,
        idx,
        v_width,
        sinks,
        scale,
        SPARSE_CHUNK_BYTES,
        kind,
    )
}

/// `gather_sink_attention_rows_for` accepting split `(q_abs, q_pe)`.
#[cfg(not(feature = "test-hooks"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gather_sink_attention_rows_split_q_for(
    q: &MxArray,
    q_pe: Option<&MxArray>,
    keys: KeyRows<'_>,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    kind: RowKind,
) -> Result<MxArray> {
    gather_rows_in(
        q,
        q_pe,
        keys,
        idx,
        v_width,
        sinks,
        scale,
        SPARSE_CHUNK_BYTES,
        kind,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn gather_sink_attention_rows_split_q_for(
    q: &MxArray,
    q_pe: Option<&MxArray>,
    keys: KeyRows<'_>,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    kind: RowKind,
) -> Result<MxArray> {
    gather_rows_in(
        q,
        q_pe,
        keys,
        idx,
        v_width,
        sinks,
        scale,
        SPARSE_CHUNK_BYTES,
        kind,
    )
}

/// `gather_sink_attention` with an explicit chunk budget.
#[cfg(not(feature = "test-hooks"))]
pub(crate) fn gather_sink_attention_in(
    q: &MxArray,
    keys: &MxArray,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    budget: usize,
) -> Result<MxArray> {
    gather_rows_in(
        q,
        None,
        KeyRows::Whole(keys),
        idx,
        v_width,
        sinks,
        scale,
        budget,
        RowKind::Decode,
    )
}

/// `gather_sink_attention` with an explicit chunk budget.
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn gather_sink_attention_in(
    q: &MxArray,
    keys: &MxArray,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    budget: usize,
) -> Result<MxArray> {
    gather_rows_in(
        q,
        None,
        KeyRows::Whole(keys),
        idx,
        v_width,
        sinks,
        scale,
        budget,
        RowKind::Decode,
    )
}

/// The core of every entry above. Uses the fused Metal kernel when geometry and
/// dtypes match; otherwise falls back to the chunked MLX graph.
#[allow(clippy::too_many_arguments)]
fn gather_rows_in(
    q: &MxArray,
    q_pe: Option<&MxArray>,
    keys: KeyRows<'_>,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    budget: usize,
    kind: RowKind,
) -> Result<MxArray> {
    let (s, h, d, kmax) = validate_inputs(q, q_pe, keys, idx, v_width, sinks)?;
    let idx = if idx.dtype()? == DType::Int32 {
        idx.clone()
    } else {
        idx.astype(DType::Int32)?
    };
    if let Ok(vw) = i32::try_from(v_width) {
        let sf = if sinks.dtype()? == DType::Float32 {
            sinks.clone()
        } else {
            sinks.astype(DType::Float32)?
        };
        let (k0_ptr, k1_ptr) = match keys {
            KeyRows::Whole(k) => (k.as_raw_ptr(), std::ptr::null_mut()),
            KeyRows::Split(k, v) => (k.as_raw_ptr(), v.as_raw_ptr()),
        };
        if kind == RowKind::Prefill && s >= PREFILL_NAX_MIN_ROWS && mla_prefill_nax_enabled() {
            let q_is_f16 = q.dtype()? == DType::Float16
                && match q_pe {
                    Some(pe) => pe.dtype()? == DType::Float16,
                    None => true,
                };
            let qn = if q_is_f16 || q.dtype()? == DType::Float32 {
                q.clone()
            } else {
                q.astype(DType::Float32)?
            };
            let qpen = match q_pe {
                Some(pe) if q_is_f16 || pe.dtype()? == DType::Float32 => Some(pe.clone()),
                Some(pe) => Some(pe.astype(DType::Float32)?),
                None => None,
            };
            let qpe_ptr = qpen
                .as_ref()
                .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
            // SAFETY: all handles are live arrays owned by this call; k1_ptr/qpe_ptr may be null.
            let handle = unsafe {
                mlx_sys::mlx_hy4_mla_prefill_nax(
                    qn.as_raw_ptr(),
                    qpe_ptr,
                    k0_ptr,
                    k1_ptr,
                    idx.as_raw_ptr(),
                    sf.as_raw_ptr(),
                    vw,
                    scale,
                    q_is_f16,
                )
            };
            if !handle.is_null() {
                return MxArray::from_handle(handle, "hy_v4_flash mla_prefill_nax");
            }
        }
        let qf = if q.dtype()? == DType::Float32 {
            q.clone()
        } else {
            q.astype(DType::Float32)?
        };
        let qpef = match q_pe {
            Some(pe) if pe.dtype()? == DType::Float32 => Some(pe.clone()),
            Some(pe) => Some(pe.astype(DType::Float32)?),
            None => None,
        };
        let q_whole = match &qpef {
            Some(pe) => MxArray::concatenate(&qf, pe, -1)?,
            None => qf.clone(),
        };
        // SAFETY: all handles are live arrays owned by this call; k1_ptr is null for Whole.
        let handle = unsafe {
            mlx_sys::mlx_hy4_mla_sink_attention(
                q_whole.as_raw_ptr(),
                k0_ptr,
                k1_ptr,
                idx.as_raw_ptr(),
                sf.as_raw_ptr(),
                vw,
                scale,
            )
        };
        if !handle.is_null() {
            return MxArray::from_handle(handle, "hy_v4_flash mla_sink_attention");
        }
        return gather_rows_mlx(
            &q_whole, keys, &idx, s, h, d, kmax, v_width, sinks, scale, budget,
        );
    }
    let qf = if q.dtype()? == DType::Float32 {
        q.clone()
    } else {
        q.astype(DType::Float32)?
    };
    let qpef = match q_pe {
        Some(pe) if pe.dtype()? == DType::Float32 => Some(pe.clone()),
        Some(pe) => Some(pe.astype(DType::Float32)?),
        None => None,
    };
    let q_whole = match &qpef {
        Some(pe) => MxArray::concatenate(&qf, pe, -1)?,
        None => qf,
    };
    gather_rows_mlx(
        &q_whole, keys, &idx, s, h, d, kmax, v_width, sinks, scale, budget,
    )
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn gather_rows_reference(
    q: &MxArray,
    keys: KeyRows<'_>,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
) -> Result<MxArray> {
    let (s, h, d, kmax) = validate_inputs(q, None, keys, idx, v_width, sinks)?;
    let idx = idx.astype(DType::Int32)?;
    gather_rows_mlx(
        q,
        keys,
        &idx,
        s,
        h,
        d,
        kmax,
        v_width,
        sinks,
        scale,
        SPARSE_CHUNK_BYTES,
    )
}

fn validate_inputs(
    q: &MxArray,
    q_pe: Option<&MxArray>,
    keys: KeyRows<'_>,
    idx: &MxArray,
    v_width: i64,
    sinks: &MxArray,
) -> Result<(i64, i64, i64, i64)> {
    let &[s, h, qd] = dims(q)?.as_slice() else {
        return Err(bad(format!(
            "queries must be [s, h, d], got {:?}",
            dims(q)?
        )));
    };
    let d = match q_pe {
        Some(pe) => {
            let &[ps, ph, rd] = dims(pe)?.as_slice() else {
                return Err(bad(format!(
                    "q_pe must be [s, h, d_rope], got {:?}",
                    dims(pe)?
                )));
            };
            if ps != s || ph != h || rd <= 0 || qd != v_width {
                return Err(bad(format!(
                    "split queries [{s}, {h}, {qd}] + [{ps}, {ph}, {rd}] incompatible with v_width {v_width}"
                )));
            }
            qd + rd
        }
        None => qd,
    };
    let kd = keys.width()?;
    if kd != d {
        return Err(bad(format!("keys of width {kd} for queries of width {d}")));
    }
    let &[is, kmax] = dims(idx)?.as_slice() else {
        return Err(bad(format!(
            "index must be [s, kmax], got {:?}",
            dims(idx)?
        )));
    };
    if is != s || kmax <= 0 || s <= 0 {
        return Err(bad(format!("index [{is}, {kmax}] for {s} query rows")));
    }
    if v_width <= 0 || v_width > d {
        return Err(bad(format!("value width {v_width} of key width {d}")));
    }
    if dims(sinks)?.as_slice() != [h] {
        return Err(bad(format!("sinks {:?} for {h} heads", dims(sinks)?)));
    }
    Ok((s, h, d, kmax))
}

#[allow(clippy::too_many_arguments)]
fn gather_rows_mlx(
    q: &MxArray,
    keys: KeyRows<'_>,
    idx: &MxArray,
    s: i64,
    h: i64,
    d: i64,
    kmax: i64,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    budget: usize,
) -> Result<MxArray> {
    let rows = chunk_rows(row_bytes(kmax as usize, h as usize, d as usize), budget) as i64;
    let neg_inf = MxArray::from_float32(&[f32::NEG_INFINITY], &[1])?;
    let floor = MxArray::from_float32(&[MAX_FLOOR], &[1])?;
    let zero = MxArray::from_int32(&[0], &[1])?;
    let zf = MxArray::from_float32(&[0.0], &[1])?;
    let sink = sinks.astype(DType::Float32)?.reshape(&[1, h, 1])?;
    let mut outs = Vec::new();
    let mut lo = 0;
    while lo < s {
        let hi = (lo + rows).min(s);
        let mut ic = idx.slice(&[lo, 0], &[hi, kmax])?;
        let mut qc = q.slice(&[lo, 0, 0], &[hi, h, d])?.astype(DType::Float32)?;
        // a 1-row chunk would take split-K (matmul.cpp:972), which rounds a
        // row unlike the same row of a taller chunk; pad it with a keyless row
        let pad = hi - lo == 1;
        if pad {
            let none = MxArray::from_int32(&vec![-1; kmax as usize], &[1, kmax])?;
            ic = MxArray::concatenate(&ic, &none, 0)?;
            let zq = MxArray::zeros(&[1, h, d], Some(DType::Float32))?;
            qc = MxArray::concatenate(&qc, &zq, 0)?;
        }
        let c = if pad { 2 } else { hi - lo };
        let gid = ic.maximum(&zero)?.reshape(&[c * kmax])?;
        let listed = ic.greater_equal(&zero)?;
        let valid = listed.reshape(&[c, 1, kmax])?;
        // unlisted ids read slot 0, which may hold another request's
        // non-finite row; zero it so `0 · NaN` never reaches the output
        let g = listed.reshape(&[c, kmax, 1])?.where_(
            &keys
                .gather(&gid)?
                .astype(DType::Float32)?
                .reshape(&[c, kmax, d])?,
            &zf,
        )?;
        let sc = qc.matmul(&g.transpose(Some(&[0, 2, 1]))?)?;
        let sc = valid.where_(&sc, &neg_inf)?.mul_scalar(f64::from(scale))?;
        let m = sc.max(Some(&[-1]), Some(true))?.maximum(&floor)?;
        let p = sc.sub(&m)?.exp()?;
        let den = p.sum(Some(&[-1]), Some(true))?.add(&sink.sub(&m)?.exp()?)?;
        let v = g.slice(&[0, 0, 0], &[c, kmax, v_width])?;
        let o = p.matmul(&v)?.div(&den)?;
        let o = if pad {
            o.slice(&[0, 0, 0], &[1, h, v_width])?
        } else {
            o
        };
        if rows < s {
            super::stats::eval(&[&o], "hy_v4_flash sparse attention chunk")?;
        }
        outs.push(o);
        lo = hi;
    }
    match outs.len() {
        1 => Ok(outs.swap_remove(0)),
        _ => MxArray::concatenate_many(outs.iter().collect(), Some(0)),
    }
}

/// Zero-copy DFly2 dual-source MLA attention over optional cached target KV
/// (`keys` + `idx [1 or s, kmax]`) plus local block KV (`blk_kv [blk_len, 576]`,
/// f16 or f32, `1 <= blk_len <= 16`).
///
/// When `causal` is false, every query row attends all `blk_kv[0..blk_len]`
/// (bidirectional block). When `causal` is true, query row `r` attends
/// `blk_kv[0..=r]` (clamped to `blk_len`).
///
/// Returns `Ok(None)` when Metal is unavailable or shapes/dtypes are unsupported.
#[allow(clippy::too_many_arguments)]
pub fn try_dfly2_mla_attention(
    q: &MxArray,
    target: Option<(KeyRows<'_>, &MxArray)>,
    blk_kv: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    causal: bool,
) -> Result<Option<MxArray>> {
    let Ok(vw) = i32::try_from(v_width) else {
        return Ok(None);
    };
    let qf = if q.dtype()? == DType::Float32 {
        q.clone()
    } else {
        q.astype(DType::Float32)?
    };
    let blkf = if matches!(blk_kv.dtype()?, DType::Float16 | DType::Float32) {
        blk_kv.clone()
    } else {
        blk_kv.astype(DType::Float32)?
    };
    let sf = if sinks.dtype()? == DType::Float32 {
        sinks.clone()
    } else {
        sinks.astype(DType::Float32)?
    };
    let idx_owned: Option<MxArray> = match target {
        Some((_, idx)) => Some(if idx.dtype()? == DType::Int32 {
            idx.clone()
        } else {
            idx.astype(DType::Int32)?
        }),
        None => None,
    };
    let (k0_ptr, k1_ptr) = match target {
        Some((KeyRows::Whole(k), _)) => (k.as_raw_ptr(), std::ptr::null_mut()),
        Some((KeyRows::Split(k, v), _)) => (k.as_raw_ptr(), v.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let idx_ptr = idx_owned
        .as_ref()
        .map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    // SAFETY: all handles are live arrays owned by this call; target pointers may be null.
    let handle = unsafe {
        mlx_sys::mlx_hy4_dfly2_mla_attention(
            qf.as_raw_ptr(),
            k0_ptr,
            k1_ptr,
            idx_ptr,
            blkf.as_raw_ptr(),
            sf.as_raw_ptr(),
            vw,
            scale,
            causal,
        )
    };
    if handle.is_null() {
        return Ok(None);
    }
    Ok(Some(MxArray::from_handle(
        handle,
        "hy_v4_flash dfly2_mla_attention",
    )?))
}

/// Dual-source DFly2 MLA attention: dispatches to the zero-copy Metal kernel
/// (`try_dfly2_mla_attention`) when supported, and falls back to the pure-MLX
/// f32 implementation otherwise.
#[allow(clippy::too_many_arguments)]
pub fn dfly2_mla_attention(
    q: &MxArray,
    target: Option<(KeyRows<'_>, &MxArray)>,
    blk_kv: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    causal: bool,
) -> Result<MxArray> {
    if let Some(out) = try_dfly2_mla_attention(q, target, blk_kv, v_width, sinks, scale, causal)? {
        return Ok(out);
    }
    dfly2_mla_attention_mlx(q, target, blk_kv, v_width, sinks, scale, causal)
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn dfly2_mla_attention_reference(
    q: &MxArray,
    target: Option<(KeyRows<'_>, &MxArray)>,
    blk_kv: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    causal: bool,
) -> Result<MxArray> {
    dfly2_mla_attention_mlx(q, target, blk_kv, v_width, sinks, scale, causal)
}

#[allow(clippy::too_many_arguments)]
fn dfly2_mla_attention_mlx(
    q: &MxArray,
    target: Option<(KeyRows<'_>, &MxArray)>,
    blk_kv: &MxArray,
    v_width: i64,
    sinks: &MxArray,
    scale: f32,
    causal: bool,
) -> Result<MxArray> {
    let &[s, h, d] = dims(q)?.as_slice() else {
        return Err(bad(format!(
            "dfly2 queries must be [s, h, d], got {:?}",
            dims(q)?
        )));
    };
    let &[blk_len, blk_d] = dims(blk_kv)?.as_slice() else {
        return Err(bad(format!(
            "dfly2 blk_kv must be [blk_len, d], got {:?}",
            dims(blk_kv)?
        )));
    };
    if s <= 0 || h <= 0 || blk_len <= 0 || blk_d != d {
        return Err(bad(format!(
            "dfly2 invalid shapes q [{s}, {h}, {d}], blk_kv [{blk_len}, {blk_d}]"
        )));
    }
    if v_width <= 0 || v_width > d {
        return Err(bad(format!("dfly2 value width {v_width} of key width {d}")));
    }
    if dims(sinks)?.as_slice() != [h] {
        return Err(bad(format!("dfly2 sinks {:?} for {h} heads", dims(sinks)?)));
    }

    let neg_inf = MxArray::from_float32(&[f32::NEG_INFINITY], &[1])?;
    let floor = MxArray::from_float32(&[MAX_FLOOR], &[1])?;
    let zero = MxArray::from_int32(&[0], &[1])?;
    let zf = MxArray::from_float32(&[0.0], &[1])?;
    let sink = sinks.astype(DType::Float32)?.reshape(&[1, h, 1])?;

    let blk_f = blk_kv.astype(DType::Float32)?;
    let col_ids: Vec<i32> = (0..blk_len as i32).collect();
    let c_arr = MxArray::from_int32(&col_ids, &[1, blk_len])?;

    // Validate optional target and pre-gather once when `idx` is shared `[1, kmax]`.
    enum TargetPlan<'a> {
        None,
        Shared {
            g: MxArray,     // [1, kmax, d] f32 (NaN-safe)
            v: MxArray,     // [1, kmax, v_width] f32
            valid: MxArray, // [1, 1, kmax] bool
            kmax: i64,
        },
        PerRow {
            keys: KeyRows<'a>,
            idx: MxArray, // [s, kmax] i32
            n_keys_arr: MxArray,
            kmax: i64,
        },
    }

    let plan = match target {
        Some((keys, idx)) => {
            let &[idx_rows, kmax] = dims(idx)?.as_slice() else {
                return Err(bad(format!(
                    "dfly2 idx must be [1 or s, kmax], got {:?}",
                    dims(idx)?
                )));
            };
            if (idx_rows != 1 && idx_rows != s) || kmax < 0 {
                return Err(bad(format!(
                    "dfly2 idx [{idx_rows}, {kmax}] for {s} query rows"
                )));
            }
            if kmax == 0 {
                TargetPlan::None
            } else {
                let kd = keys.width()?;
                if kd != d {
                    return Err(bad(format!(
                        "dfly2 target keys width {kd} != query width {d}"
                    )));
                }
                let n_keys = keys.rows()?;
                if n_keys <= 0 {
                    return Err(bad("dfly2 target keys empty with kmax > 0"));
                }
                let idx_i32 = if idx.dtype()? == DType::Int32 {
                    idx.clone()
                } else {
                    idx.astype(DType::Int32)?
                };
                let n_keys_arr = MxArray::from_int32(&[n_keys as i32], &[1])?;
                if idx_rows == 1 {
                    let listed = idx_i32
                        .greater_equal(&zero)?
                        .logical_and(&idx_i32.less(&n_keys_arr)?)?;
                    let gid = listed.where_(&idx_i32, &zero)?.reshape(&[kmax])?;
                    let g = listed.reshape(&[1, kmax, 1])?.where_(
                        &keys
                            .gather(&gid)?
                            .astype(DType::Float32)?
                            .reshape(&[1, kmax, d])?,
                        &zf,
                    )?;
                    let v = g.slice(&[0, 0, 0], &[1, kmax, v_width])?;
                    let valid = listed.reshape(&[1, 1, kmax])?;
                    TargetPlan::Shared { g, v, valid, kmax }
                } else {
                    TargetPlan::PerRow {
                        keys,
                        idx: idx_i32,
                        n_keys_arr,
                        kmax,
                    }
                }
            }
        }
        None => TargetPlan::None,
    };

    let target_kmax = match &plan {
        TargetPlan::None => 0,
        TargetPlan::Shared { kmax, .. } | TargetPlan::PerRow { kmax, .. } => *kmax,
    };
    let total_k = target_kmax + blk_len;
    let rows_per_chunk = chunk_rows(
        row_bytes(total_k as usize, h as usize, d as usize),
        SPARSE_CHUNK_BYTES,
    ) as i64;

    let mut outs = Vec::new();
    let mut lo = 0i64;
    while lo < s {
        let hi = (lo + rows_per_chunk).min(s);
        let c = hi - lo;
        let qc = q.slice(&[lo, 0, 0], &[hi, h, d])?.astype(DType::Float32)?;

        let row_ids: Vec<i32> = (lo as i32..hi as i32).collect();
        let r_arr = MxArray::from_int32(&row_ids, &[c, 1])?;
        let blk_mask = if causal {
            c_arr.less_equal(&r_arr)?
        } else {
            c_arr.greater_equal(&zero)?.broadcast_to(&[c, blk_len])?
        };
        // Zero masked future blk_kv rows before matmul so NaN in future slots
        // cannot leak through `0 * NaN`.
        let blk_safe = if causal {
            blk_mask.reshape(&[c, blk_len, 1])?.where_(
                &blk_f
                    .reshape(&[1, blk_len, d])?
                    .broadcast_to(&[c, blk_len, d])?,
                &zf,
            )?
        } else {
            blk_f.reshape(&[1, blk_len, d])?
        };
        let blk_valid = blk_mask.reshape(&[c, 1, blk_len])?;
        let sc_blk = qc.matmul(&blk_safe.transpose(Some(&[0, 2, 1]))?)?;
        let v_blk = blk_safe.slice(&[0, 0, 0], &[blk_safe.shape_at(0)?, blk_len, v_width])?;

        let o = match &plan {
            TargetPlan::None => {
                // Scale BEFORE masking so `scale == 0.0` or `scale < 0.0` never
                // turns masked `-inf` scores into `NaN` or `+inf`.
                let sc = blk_valid.where_(&sc_blk.mul_scalar(f64::from(scale))?, &neg_inf)?;
                // Include `sink` in the row max so dominant sinks never overflow FP32 exp.
                let m = sc
                    .max(Some(&[-1]), Some(true))?
                    .maximum(&floor)?
                    .maximum(&sink)?;
                let p = sc.sub(&m)?.exp()?;
                let den = p.sum(Some(&[-1]), Some(true))?.add(&sink.sub(&m)?.exp()?)?;
                p.matmul(&v_blk)?.div(&den)?
            }
            TargetPlan::Shared { g, v, valid, kmax } => {
                let sc_tgt = qc.matmul(&g.transpose(Some(&[0, 2, 1]))?)?;
                let sc_raw = MxArray::concatenate(&sc_tgt, &sc_blk, -1)?;
                let all_valid =
                    MxArray::concatenate(&valid.broadcast_to(&[c, 1, *kmax])?, &blk_valid, 2)?;
                let sc = all_valid.where_(&sc_raw.mul_scalar(f64::from(scale))?, &neg_inf)?;
                let m = sc
                    .max(Some(&[-1]), Some(true))?
                    .maximum(&floor)?
                    .maximum(&sink)?;
                let p = sc.sub(&m)?.exp()?;
                let den = p.sum(Some(&[-1]), Some(true))?.add(&sink.sub(&m)?.exp()?)?;
                let p_tgt = p.slice(&[0, 0, 0], &[c, h, *kmax])?;
                let p_blk = p.slice(&[0, 0, *kmax], &[c, h, *kmax + blk_len])?;
                p_tgt.matmul(v)?.add(&p_blk.matmul(&v_blk)?)?.div(&den)?
            }
            TargetPlan::PerRow {
                keys,
                idx,
                n_keys_arr,
                kmax,
            } => {
                let ic = idx.slice(&[lo, 0], &[hi, *kmax])?;
                let listed = ic
                    .greater_equal(&zero)?
                    .logical_and(&ic.less(n_keys_arr)?)?;
                let gid = listed.where_(&ic, &zero)?.reshape(&[c * *kmax])?;
                let g = listed.reshape(&[c, *kmax, 1])?.where_(
                    &keys
                        .gather(&gid)?
                        .astype(DType::Float32)?
                        .reshape(&[c, *kmax, d])?,
                    &zf,
                )?;
                let v_tgt = g.slice(&[0, 0, 0], &[c, *kmax, v_width])?;
                let sc_tgt = qc.matmul(&g.transpose(Some(&[0, 2, 1]))?)?;
                let sc_raw = MxArray::concatenate(&sc_tgt, &sc_blk, -1)?;
                let all_valid =
                    MxArray::concatenate(&listed.reshape(&[c, 1, *kmax])?, &blk_valid, 2)?;
                let sc = all_valid.where_(&sc_raw.mul_scalar(f64::from(scale))?, &neg_inf)?;
                let m = sc
                    .max(Some(&[-1]), Some(true))?
                    .maximum(&floor)?
                    .maximum(&sink)?;
                let p = sc.sub(&m)?.exp()?;
                let den = p.sum(Some(&[-1]), Some(true))?.add(&sink.sub(&m)?.exp()?)?;
                let p_tgt = p.slice(&[0, 0, 0], &[c, h, *kmax])?;
                let p_blk = p.slice(&[0, 0, *kmax], &[c, h, *kmax + blk_len])?;
                p_tgt
                    .matmul(&v_tgt)?
                    .add(&p_blk.matmul(&v_blk)?)?
                    .div(&den)?
            }
        };
        if rows_per_chunk < s {
            super::stats::eval(&[&o], "hy_v4_flash dfly2 sparse attention chunk")?;
        }
        outs.push(o);
        lo = hi;
    }

    match outs.len() {
        1 => Ok(outs.swap_remove(0)),
        _ => MxArray::concatenate_many(outs.iter().collect(), Some(0)),
    }
}
