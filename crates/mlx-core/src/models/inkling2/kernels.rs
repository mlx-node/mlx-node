//! Safe Rust wrappers for Inkling-2-Mini Metal `Custom` primitives:
//! - `inkling2_paged_attention` (INT8 32-token KTM & BF16 vLLM, relative bias + natural-log LSE, varlen)
//! - `inkling2_paged_prefill_attention` (in-place G=3 D=128 MPP prefill with SWA skip, zero-bias `q8q` fast path, portable fallback)
//! - `inkling2_gate_sink` (`O * sigmoid(gate) * sigmoid(lse - sink)`)
//! - `inkling2_situ` (SiTU activation with optional per-expert `outer_scale`)
//! - `inkling2_loop_blend_rms_norm` (FP32 no-FMA loop blend + sublayer RMSNorm)
//! - `inkling2_sconv_k4` (static & dynamic global causal k=4 ShortConv returning `(y, history_out)`)

use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};

/// On-cache KV dtype wire code (matches `mlx_paged_ops.h::KvDtype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Inkling2KvDtype {
    Bf16 = 1,
    Int8 = 3,
}

/// One speculative verification tree node row passed to Inkling2 Metal attention & ShortConv
/// kernels (`[T, 2]` `UInt32` array where word0 = `ancestors`, word1 = `(depth << 16) | parent`).
///
/// Matches Splash `SplashTreeRow`: rows MUST be in topological order (parent index < child index),
/// with row 0 as the anchor (`depth = 0`, `ancestors = 1`, `parent = u16::MAX`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Inkling2TreeRow {
    /// Bitmask of row indices on the path from root (row 0) to this row, **including this row itself**
    /// (`bit r` set iff row `r` is on the root-to-node path).
    pub ancestors: u32,
    /// Parent row index (`u16::MAX` for root row 0).
    pub parent: u16,
    /// Tree depth relative to the lane anchor (`0` for root row 0).
    pub depth: u16,
}

/// Pack `&[Inkling2TreeRow]` into a contiguous `[T, 2]` `UInt32` MLX array
/// (`word0 = ancestors`, `word1 = (u32::from(depth) << 16) | u32::from(parent)`).
pub fn encode_inkling2_tree_rows(rows: &[Inkling2TreeRow]) -> Result<MxArray> {
    if rows.is_empty() || rows.len() > 16 {
        return Err(Error::from_reason(format!(
            "encode_inkling2_tree_rows: expected 1..=16 rows, got {}",
            rows.len()
        )));
    }
    let mut packed = Vec::with_capacity(rows.len() * 2);
    for row in rows {
        packed.push(row.ancestors);
        packed.push((u32::from(row.depth) << 16) | u32::from(row.parent));
    }
    MxArray::from_uint32(&packed, &[rows.len() as i64, 2])
}

/// Cached Metal availability (static hardware capability, avoids per-op FFI calls on the hot path).
#[inline]
pub(crate) fn metal_is_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // SAFETY: nullary FFI query of static runtime capability.
        unsafe { mlx_sys::mlx_metal_is_available() }
    })
}

/// Cached Metal NAX (Apple10/M5+) availability (static hardware capability).
#[cfg(target_os = "macos")]
#[inline]
pub(crate) fn metal_is_nax_available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // SAFETY: nullary FFI query of static runtime capability.
        unsafe { mlx_sys::mlx_metal_is_nax_available() }
    })
}

/// Returns true when the G=3, D=128 Inkling2 in-place MPP prefill pipelines build on this GPU.
pub fn inkling2_paged_prefill_mpp_supported() -> bool {
    #[cfg(test)]
    {
        // Tests may toggle thread-local fault hooks (`mlx_inkling2_paged_prefill_test_set_force_no_swa`);
        // the C++ side already caches the underlying hardware/library probes.
        // SAFETY: nullary FFI query that catches internally.
        unsafe { mlx_sys::mlx_inkling2_paged_prefill_mpp_supported() }
    }
    #[cfg(not(test))]
    {
        static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            // SAFETY: nullary FFI query that catches internally.
            unsafe { mlx_sys::mlx_inkling2_paged_prefill_mpp_supported() }
        })
    }
}

/// Inkling-2-Mini varlen relative-bias + LSE paged attention (head_size = 128) with optional
/// on-the-fly `r_for_rel @ rel_bias_w^T`, optional fused gate+sink epilogue, optional speculative
/// verify `tree_rows` (`[T, 2]` `UInt32`), and optional precomputed `live_blocks` count.
///
/// When `want_lse == false`, skips LSE buffer allocation and DRAM write (returns `None`).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_paged_attention_ex_tree(
    q: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    block_table: &MxArray,
    seq_lens: &MxArray,
    cu_seqlens_q: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    rel_bias: Option<&MxArray>,
    rel_bias_w: Option<&MxArray>,
    gate_sink: Option<(&MxArray, &MxArray)>,
    want_lse: bool,
    scale: f32,
    sliding_window: i32,
    rel_extent: i32,
    block_size: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    head_size: i32,
    kv_dtype: Inkling2KvDtype,
    score_scales: Option<&MxArray>,
    tree_rows: Option<&MxArray>,
    live_blocks: Option<i32>,
) -> Result<(MxArray, Option<MxArray>)> {
    let (gate_ptr, sink_ptr) = match gate_sink {
        Some((g, s)) => (g.as_raw_ptr(), s.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let mut out_attn = std::ptr::null_mut();
    let mut out_lse = std::ptr::null_mut();
    let out_lse_ptr = if want_lse {
        &mut out_lse as *mut *mut mlx_sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    // SAFETY: all input pointers are live `MxArray` handles; optional pointers may be null.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_paged_attention_forward(
            q.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            block_table.as_raw_ptr(),
            seq_lens.as_raw_ptr(),
            cu_seqlens_q.as_raw_ptr(),
            k_scale.as_raw_ptr(),
            v_scale.as_raw_ptr(),
            rel_bias.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            rel_bias_w.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            gate_ptr,
            sink_ptr,
            scale,
            sliding_window,
            rel_extent,
            block_size,
            num_q_heads,
            num_kv_heads,
            head_size,
            kv_dtype as u8,
            score_scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            live_blocks.unwrap_or(-1),
            &mut out_attn,
            out_lse_ptr,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_paged_attention_forward failed (invalid contract or Metal unavailable)",
        ));
    }
    let attn = MxArray::from_handle(out_attn, "inkling2_paged_attention.out")?;
    let lse = if want_lse {
        Some(MxArray::from_handle(
            out_lse,
            "inkling2_paged_attention.lse",
        )?)
    } else {
        None
    };
    Ok((attn, lse))
}

/// Inkling-2-Mini varlen relative-bias + LSE paged attention (head_size = 128) with optional
/// on-the-fly `r_for_rel @ rel_bias_w^T` (`rel_bias_w = Some([rel_extent, 16] F32)` and
/// `rel_bias = Some(r_for_rel [T, H, 16] F32)`) and optional fused gate+sink epilogue.
///
/// When `want_lse == false`, skips LSE buffer allocation and DRAM write (returns `None`).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_paged_attention_ex(
    q: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    block_table: &MxArray,
    seq_lens: &MxArray,
    cu_seqlens_q: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    rel_bias: Option<&MxArray>,
    rel_bias_w: Option<&MxArray>,
    gate_sink: Option<(&MxArray, &MxArray)>,
    want_lse: bool,
    scale: f32,
    sliding_window: i32,
    rel_extent: i32,
    block_size: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    head_size: i32,
    kv_dtype: Inkling2KvDtype,
    score_scales: Option<&MxArray>,
) -> Result<(MxArray, Option<MxArray>)> {
    inkling2_paged_attention_ex_tree(
        q,
        k_pool,
        v_pool,
        block_table,
        seq_lens,
        cu_seqlens_q,
        k_scale,
        v_scale,
        rel_bias,
        rel_bias_w,
        gate_sink,
        want_lse,
        scale,
        sliding_window,
        rel_extent,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_size,
        kv_dtype,
        score_scales,
        None,
        None,
    )
}

/// Inkling-2-Mini varlen relative-bias + natural-log LSE paged attention (head_size = 128).
///
/// Supports INT8 32-token KTM (`k_pool [nb, H_kv, 32, 128]`, `v_pool [nb, H_kv, 128, 32]`,
/// `k_scale/v_scale [nb, H_kv, 32]`) and BF16 vLLM (`k_pool [nb, H_kv, 16, bs, 8]`,
/// `v_pool [nb, H_kv, 128, bs]`, `bs` in `{16, 32}`).
///
/// Returns `(out [total_q, num_q_heads, 128] bf16, lse [total_q, num_q_heads] f32)`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_paged_attention(
    q: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    block_table: &MxArray,
    seq_lens: &MxArray,
    cu_seqlens_q: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    rel_bias: Option<&MxArray>,
    scale: f32,
    sliding_window: i32,
    rel_extent: i32,
    block_size: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    head_size: i32,
    kv_dtype: Inkling2KvDtype,
    score_scales: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    let (attn, lse) = inkling2_paged_attention_ex(
        q,
        k_pool,
        v_pool,
        block_table,
        seq_lens,
        cu_seqlens_q,
        k_scale,
        v_scale,
        rel_bias,
        None,
        None,
        true,
        scale,
        sliding_window,
        rel_extent,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_size,
        kv_dtype,
        score_scales,
    )?;
    let lse = lse.ok_or_else(|| Error::from_reason("inkling2_paged_attention missing lse"))?;
    Ok((attn, lse))
}

/// Inkling-2-Mini in-place MPP paged prefill / verify attention (G=3, D=128) with optional
/// on-the-fly `r_for_rel @ rel_bias_w^T`, optional fused gate+sink epilogue, optional LSE,
/// optional speculative verify `tree_rows` (`[T, 2]` `UInt32`), and optional precomputed
/// `live_blocks` count.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_paged_prefill_attention_ex_tree(
    q: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    block_table: &MxArray,
    workspace: &MxArray,
    rel_bias: Option<&MxArray>,
    rel_bias_w: Option<&MxArray>,
    gate_sink: Option<(&MxArray, &MxArray)>,
    want_lse: bool,
    committed_tokens: i32,
    splits: i32,
    max_splits: i32,
    block_size: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    head_size: i32,
    sliding_window: i32,
    rel_extent: i32,
    kv_dtype: Inkling2KvDtype,
    int8_queries: bool,
    scale: f32,
    tree_rows: Option<&MxArray>,
    live_blocks: Option<i32>,
) -> Result<(MxArray, Option<MxArray>, MxArray)> {
    let (gate_ptr, sink_ptr) = match gate_sink {
        Some((g, s)) => (g.as_raw_ptr(), s.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    let mut out_attn = std::ptr::null_mut();
    let mut out_lse = std::ptr::null_mut();
    let mut out_ws = std::ptr::null_mut();
    let out_lse_ptr = if want_lse {
        &mut out_lse as *mut *mut mlx_sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    // SAFETY: all input pointers are live `MxArray` handles; optional pointers may be null.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_paged_prefill_attention_forward(
            q.as_raw_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            k_scale.as_raw_ptr(),
            v_scale.as_raw_ptr(),
            block_table.as_raw_ptr(),
            workspace.as_raw_ptr(),
            rel_bias.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            rel_bias_w.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            gate_ptr,
            sink_ptr,
            committed_tokens,
            splits,
            max_splits,
            block_size,
            num_q_heads,
            num_kv_heads,
            head_size,
            sliding_window,
            rel_extent,
            kv_dtype as u8,
            int8_queries,
            scale,
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            live_blocks.unwrap_or(-1),
            &mut out_attn,
            out_lse_ptr,
            &mut out_ws,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_paged_prefill_attention_forward failed",
        ));
    }
    let attn = MxArray::from_handle(out_attn, "inkling2_paged_prefill.out")?;
    let lse = if want_lse {
        Some(MxArray::from_handle(out_lse, "inkling2_paged_prefill.lse")?)
    } else {
        None
    };
    let ws = MxArray::from_handle(out_ws, "inkling2_paged_prefill.workspace")?;
    Ok((attn, lse, ws))
}

/// Inkling-2-Mini in-place MPP paged prefill / verify attention (G=3, D=128) with optional
/// on-the-fly `r_for_rel @ rel_bias_w^T`, optional fused gate+sink epilogue, and optional LSE.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_paged_prefill_attention_ex(
    q: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    block_table: &MxArray,
    workspace: &MxArray,
    rel_bias: Option<&MxArray>,
    rel_bias_w: Option<&MxArray>,
    gate_sink: Option<(&MxArray, &MxArray)>,
    want_lse: bool,
    committed_tokens: i32,
    splits: i32,
    max_splits: i32,
    block_size: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    head_size: i32,
    sliding_window: i32,
    rel_extent: i32,
    kv_dtype: Inkling2KvDtype,
    int8_queries: bool,
    scale: f32,
) -> Result<(MxArray, Option<MxArray>, MxArray)> {
    inkling2_paged_prefill_attention_ex_tree(
        q,
        k_pool,
        v_pool,
        k_scale,
        v_scale,
        block_table,
        workspace,
        rel_bias,
        rel_bias_w,
        gate_sink,
        want_lse,
        committed_tokens,
        splits,
        max_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_size,
        sliding_window,
        rel_extent,
        kv_dtype,
        int8_queries,
        scale,
        None,
        None,
    )
}

/// Inkling-2-Mini in-place MPP paged prefill / verify attention (G=3, D=128) with SWA page skip,
/// relative bias + zero-bias fast path (including `q8q` INT8 queries on Apple10/M5+),
/// and portable non-MPP fallback.
///
/// Returns `(out [rows, num_q_heads, 128] bf16, lse [rows, num_q_heads] f32, workspace')`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_paged_prefill_attention(
    q: &MxArray,
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    block_table: &MxArray,
    workspace: &MxArray,
    rel_bias: Option<&MxArray>,
    committed_tokens: i32,
    splits: i32,
    max_splits: i32,
    block_size: i32,
    num_q_heads: i32,
    num_kv_heads: i32,
    head_size: i32,
    sliding_window: i32,
    rel_extent: i32,
    kv_dtype: Inkling2KvDtype,
    int8_queries: bool,
    scale: f32,
) -> Result<(MxArray, MxArray, MxArray)> {
    let (attn, lse, ws) = inkling2_paged_prefill_attention_ex(
        q,
        k_pool,
        v_pool,
        k_scale,
        v_scale,
        block_table,
        workspace,
        rel_bias,
        None,
        None,
        true,
        committed_tokens,
        splits,
        max_splits,
        block_size,
        num_q_heads,
        num_kv_heads,
        head_size,
        sliding_window,
        rel_extent,
        kv_dtype,
        int8_queries,
        scale,
    )?;
    let lse = lse.ok_or_else(|| Error::from_reason("inkling2_paged_prefill missing lse"))?;
    Ok((attn, lse, ws))
}

/// Fused Inkling2 gate + sink epilogue: `Y = O * sigmoid(gate) * sigmoid(lse - sink)`.
pub fn inkling2_gate_sink(
    o: &MxArray,
    gate: &MxArray,
    lse: &MxArray,
    sink: &MxArray,
) -> Result<MxArray> {
    // SAFETY: all input pointers are live `MxArray` handles.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_gate_sink(
            o.as_raw_ptr(),
            gate.as_raw_ptr(),
            lse.as_raw_ptr(),
            sink.as_raw_ptr(),
        )
    };
    MxArray::from_handle(ptr, "inkling2_gate_sink")
}

/// Fused Inkling2 SiTU activation: `softcap(gate * s, gate_cap) * sigmoid(gate * s) * softcap(up * s, up_cap)`
/// with optional per-expert `outer_scale[expert_indices]`.
pub fn inkling2_situ(
    gate_up: &MxArray,
    outer_scale: Option<(&MxArray, &MxArray)>,
    gate_softcap: f32,
    up_softcap: f32,
    interleaved: bool,
) -> Result<MxArray> {
    let (scale_ptr, idx_ptr) = match outer_scale {
        Some((s, i)) => (s.as_raw_ptr(), i.as_raw_ptr()),
        None => (std::ptr::null_mut(), std::ptr::null_mut()),
    };
    // SAFETY: input handles are live; optional pointers are paired null or non-null.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_situ(
            gate_up.as_raw_ptr(),
            scale_ptr,
            idx_ptr,
            gate_softcap,
            up_softcap,
            interleaved,
        )
    };
    MxArray::from_handle(ptr, "inkling2_situ")
}

/// Fused Inkling2 FP32 no-FMA loop blend `(1 - tanh(forget)) * dest + tanh(gain) * msg`
/// followed by sublayer RMSNorm -> `out_dtype` (`BFloat16` or `Float32`).
pub fn inkling2_loop_blend_rms_norm(
    dest: &MxArray,
    msg: &MxArray,
    gain_raw: &MxArray,
    forget_raw: &MxArray,
    norm_weight: &MxArray,
    eps: f32,
    out_dtype: DType,
) -> Result<MxArray> {
    let output_f32 = match out_dtype {
        DType::Float32 => true,
        DType::BFloat16 => false,
        other => {
            return Err(Error::from_reason(format!(
                "inkling2_loop_blend_rms_norm: unsupported out_dtype {other:?}"
            )));
        }
    };
    // SAFETY: all input pointers are live `MxArray` handles.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_loop_blend_rms_norm(
            dest.as_raw_ptr(),
            msg.as_raw_ptr(),
            gain_raw.as_raw_ptr(),
            forget_raw.as_raw_ptr(),
            norm_weight.as_raw_ptr(),
            eps,
            output_f32,
        )
    };
    MxArray::from_handle(ptr, "inkling2_loop_blend_rms_norm")
}

/// Fused Inkling2 causal k=4 ShortConv (static when `dyn_taps` is `None`, dynamic global when `Some`,
/// tree-causal when `tree_rows` is `Some`). Returns `(y [T, C], updated_history [3, C])`.
pub fn inkling2_sconv_k4_tree(
    x: &MxArray,
    weight: &MxArray,
    history_in: &MxArray,
    dyn_taps: Option<&MxArray>,
    tree_rows: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    let mut out_y = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    // SAFETY: all input pointers are live; optional pointers may be null.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_sconv_k4(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            history_in.as_raw_ptr(),
            dyn_taps.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            &mut out_y,
            &mut out_hist,
        )
    };
    if !ok {
        return Err(Error::from_reason("mlx_inkling2_sconv_k4 failed"));
    }
    let y = MxArray::from_handle(out_y, "inkling2_sconv_k4.y")?;
    let hist = MxArray::from_handle(out_hist, "inkling2_sconv_k4.history")?;
    Ok((y, hist))
}

/// Fused Inkling2 causal k=4 ShortConv (static when `dyn_taps` is `None`, dynamic global when `Some`).
/// Returns `(y [T, C], updated_history [3, C])`.
pub fn inkling2_sconv_k4(
    x: &MxArray,
    weight: &MxArray,
    history_in: &MxArray,
    dyn_taps: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    inkling2_sconv_k4_tree(x, weight, history_in, dyn_taps, None)
}

/// Fused Inkling2 strided Q & R L2-clip + optional global `tau` -> `(Q [T, H, D], R [T, H, d_rel] F32)`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_qr_clip(
    q_in: &MxArray,
    r_in: &MxArray,
    q_clip: &MxArray,
    rel_clip: &MxArray,
    tau: Option<&MxArray>,
    num_heads: usize,
    head_dim: usize,
    d_rel: usize,
    qk_thresh: f32,
    rel_thresh: f32,
    eps: f32,
    q_out_dtype: DType,
    r_round_bf16: bool,
) -> Result<(MxArray, MxArray)> {
    let output_f32 = match q_out_dtype {
        DType::Float32 => true,
        DType::BFloat16 => false,
        other => {
            return Err(Error::from_reason(format!(
                "inkling2_qr_clip: unsupported q_out_dtype {other:?}"
            )));
        }
    };
    let mut out_q = std::ptr::null_mut();
    let mut out_r = std::ptr::null_mut();
    // SAFETY: all input handles are live; `tau` may be null.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_qr_clip(
            q_in.as_raw_ptr(),
            r_in.as_raw_ptr(),
            q_clip.as_raw_ptr(),
            rel_clip.as_raw_ptr(),
            tau.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            num_heads as u32,
            head_dim as u32,
            d_rel as u32,
            qk_thresh,
            rel_thresh,
            eps,
            output_f32,
            r_round_bf16,
            &mut out_q,
            &mut out_r,
        )
    };
    if !ok {
        return Err(Error::from_reason("mlx_inkling2_qr_clip failed"));
    }
    let q = MxArray::from_handle(out_q, "inkling2_qr_clip.q")?;
    let r = MxArray::from_handle(out_r, "inkling2_qr_clip.r")?;
    Ok((q, r))
}

/// Fused Inkling2 single/ragged static/dynamic k=4 K+V ShortConv + K L2-clip + V RMSNorm
/// with optional speculative verify `tree_rows` (`[T, 2]` `UInt32`).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_sconv_k4_kv_prep_tree(
    k_in: &MxArray,
    v_in: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    cu_seqlens: Option<&MxArray>,
    k_hists: &[&MxArray],
    v_hists: &[&MxArray],
    num_seqs: usize,
    packed_hist: bool,
    num_kv_heads: usize,
    head_dim: usize,
    qk_thresh: f32,
    v_eps: f32,
    l2_eps: f32,
    tree_rows: Option<&MxArray>,
) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
    let expected_h = if packed_hist { 1 } else { num_seqs };
    if num_seqs == 0 || k_hists.len() != expected_h || v_hists.len() != expected_h {
        return Err(Error::from_reason(
            "inkling2_sconv_k4_kv_prep: history slice count mismatch",
        ));
    }
    let k_ptrs: Vec<*mut mlx_sys::mlx_array> = k_hists.iter().map(|a| a.as_raw_ptr()).collect();
    let v_ptrs: Vec<*mut mlx_sys::mlx_array> = v_hists.iter().map(|a| a.as_raw_ptr()).collect();
    let mut out_k = std::ptr::null_mut();
    let mut out_v = std::ptr::null_mut();
    let mut out_kh = std::ptr::null_mut();
    let mut out_vh = std::ptr::null_mut();
    // SAFETY: all input pointers live through the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_sconv_k4_kv_prep(
            k_in.as_raw_ptr(),
            v_in.as_raw_ptr(),
            k_weight.as_raw_ptr(),
            v_weight.as_raw_ptr(),
            dyn_k.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            dyn_v.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            cu_seqlens.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            k_ptrs.as_ptr(),
            v_ptrs.as_ptr(),
            num_seqs as u32,
            packed_hist,
            num_kv_heads as u32,
            head_dim as u32,
            qk_thresh,
            v_eps,
            l2_eps,
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            &mut out_k,
            &mut out_v,
            &mut out_kh,
            &mut out_vh,
        )
    };
    if !ok {
        return Err(Error::from_reason("mlx_inkling2_sconv_k4_kv_prep failed"));
    }
    Ok((
        MxArray::from_handle(out_k, "inkling2_sconv_k4_kv_prep.k")?,
        MxArray::from_handle(out_v, "inkling2_sconv_k4_kv_prep.v")?,
        MxArray::from_handle(out_kh, "inkling2_sconv_k4_kv_prep.k_hist")?,
        MxArray::from_handle(out_vh, "inkling2_sconv_k4_kv_prep.v_hist")?,
    ))
}

/// Fused Inkling2 single/ragged static/dynamic k=4 K+V ShortConv + K L2-clip + V RMSNorm.
///
/// Supports 1..=4 unstacked `[3, kv_dim]` histories per stream (zero `stack` overhead!) or
/// packed `[N, 3, kv_dim]` histories when `packed_hist == true`.
/// Returns `(k_cur [T, H_kv, head_dim], v_cur [T, H_kv, head_dim], k_hist_out, v_hist_out)`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_sconv_k4_kv_prep(
    k_in: &MxArray,
    v_in: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    cu_seqlens: Option<&MxArray>,
    k_hists: &[&MxArray],
    v_hists: &[&MxArray],
    num_seqs: usize,
    packed_hist: bool,
    num_kv_heads: usize,
    head_dim: usize,
    qk_thresh: f32,
    v_eps: f32,
    l2_eps: f32,
) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
    inkling2_sconv_k4_kv_prep_tree(
        k_in,
        v_in,
        k_weight,
        v_weight,
        dyn_k,
        dyn_v,
        cu_seqlens,
        k_hists,
        v_hists,
        num_seqs,
        packed_hist,
        num_kv_heads,
        head_dim,
        qk_thresh,
        v_eps,
        l2_eps,
        None,
    )
}

/// Fused Inkling2 single/ragged static/dynamic k=4 K+V ShortConv + K L2-clip + V RMSNorm +
/// in-place PagedKVWrite (INT8-KTM & BF16) with optional speculative verify `tree_rows`.
///
/// `kv_mode`: `0` = INT8-KTM, `1` = BF16 vLLM (x=8), `2` = BF16 values_token_major.
/// Returns `(k_pool', v_pool', k_scale', v_scale', k_hist_out, v_hist_out)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn inkling2_sconv_k4_kv_prep_paged_tree(
    k_in: &MxArray,
    v_in: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    cu_seqlens: Option<&MxArray>,
    k_hists: &[&MxArray],
    v_hists: &[&MxArray],
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    slot_mapping: &MxArray,
    num_seqs: usize,
    packed_hist: bool,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    kv_mode: u32,
    qk_thresh: f32,
    v_eps: f32,
    l2_eps: f32,
    tree_rows: Option<&MxArray>,
) -> Result<(MxArray, MxArray, MxArray, MxArray, MxArray, MxArray)> {
    let expected_h = if packed_hist { 1 } else { num_seqs };
    if num_seqs == 0 || k_hists.len() != expected_h || v_hists.len() != expected_h {
        return Err(Error::from_reason(
            "inkling2_sconv_k4_kv_prep_paged: history slice count mismatch",
        ));
    }
    let k_ptrs: Vec<*mut mlx_sys::mlx_array> = k_hists.iter().map(|a| a.as_raw_ptr()).collect();
    let v_ptrs: Vec<*mut mlx_sys::mlx_array> = v_hists.iter().map(|a| a.as_raw_ptr()).collect();
    let mut out_kp = std::ptr::null_mut();
    let mut out_vp = std::ptr::null_mut();
    let mut out_ks = std::ptr::null_mut();
    let mut out_vs = std::ptr::null_mut();
    let mut out_kh = std::ptr::null_mut();
    let mut out_vh = std::ptr::null_mut();
    // SAFETY: all input pointers live through the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_sconv_k4_kv_prep_paged(
            k_in.as_raw_ptr(),
            v_in.as_raw_ptr(),
            k_weight.as_raw_ptr(),
            v_weight.as_raw_ptr(),
            dyn_k.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            dyn_v.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            cu_seqlens.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            k_ptrs.as_ptr(),
            v_ptrs.as_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            k_scale.as_raw_ptr(),
            v_scale.as_raw_ptr(),
            slot_mapping.as_raw_ptr(),
            num_seqs as u32,
            packed_hist,
            num_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            kv_mode,
            qk_thresh,
            v_eps,
            l2_eps,
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            &mut out_kp,
            &mut out_vp,
            &mut out_ks,
            &mut out_vs,
            &mut out_kh,
            &mut out_vh,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_sconv_k4_kv_prep_paged failed",
        ));
    }
    Ok((
        MxArray::from_handle(out_kp, "inkling2_sconv_k4_kv_prep_paged.k_pool")?,
        MxArray::from_handle(out_vp, "inkling2_sconv_k4_kv_prep_paged.v_pool")?,
        MxArray::from_handle(out_ks, "inkling2_sconv_k4_kv_prep_paged.k_scale")?,
        MxArray::from_handle(out_vs, "inkling2_sconv_k4_kv_prep_paged.v_scale")?,
        MxArray::from_handle(out_kh, "inkling2_sconv_k4_kv_prep_paged.k_hist")?,
        MxArray::from_handle(out_vh, "inkling2_sconv_k4_kv_prep_paged.v_hist")?,
    ))
}

/// 40-core parallel fusion: `inkling2_qr_clip` (`num_q_heads` warps/tok) +
/// `inkling2_sconv_k4_kv_prep_paged` (`2 * num_kv_heads` warps/tok) in ONE single Metal
/// dispatch & ONE MLX graph op (`40` TGs at `M=1` = 100% M5 Max core occupancy!).
///
/// Returns `(q_out, r_out, k_pool', v_pool', k_scale', v_scale', k_hist_out, v_hist_out)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn inkling2_qr_clip_sconv_k4_kv_prep_paged_tree(
    q_in: &MxArray,
    r_in: &MxArray,
    q_clip: &MxArray,
    rel_clip: &MxArray,
    tau: Option<&MxArray>,
    k_in: &MxArray,
    v_in: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    cu_seqlens: Option<&MxArray>,
    k_hists: &[&MxArray],
    v_hists: &[&MxArray],
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    slot_mapping: &MxArray,
    num_seqs: usize,
    packed_hist: bool,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    block_size: usize,
    kv_mode: u32,
    qk_thresh: f32,
    rel_thresh: f32,
    v_eps: f32,
    l2_eps: f32,
    r_round_bf16: bool,
    tree_rows: Option<&MxArray>,
) -> Result<(
    MxArray,
    MxArray,
    MxArray,
    MxArray,
    MxArray,
    MxArray,
    MxArray,
    MxArray,
)> {
    let expected_h = if packed_hist { 1 } else { num_seqs };
    if num_seqs == 0 || k_hists.len() != expected_h || v_hists.len() != expected_h {
        return Err(Error::from_reason(
            "inkling2_qr_clip_sconv_k4_kv_prep_paged_tree: history slice count mismatch",
        ));
    }
    let k_ptrs: Vec<*mut mlx_sys::mlx_array> = k_hists.iter().map(|a| a.as_raw_ptr()).collect();
    let v_ptrs: Vec<*mut mlx_sys::mlx_array> = v_hists.iter().map(|a| a.as_raw_ptr()).collect();
    let mut out_q = std::ptr::null_mut();
    let mut out_r = std::ptr::null_mut();
    let mut out_kp = std::ptr::null_mut();
    let mut out_vp = std::ptr::null_mut();
    let mut out_ks = std::ptr::null_mut();
    let mut out_vs = std::ptr::null_mut();
    let mut out_kh = std::ptr::null_mut();
    let mut out_vh = std::ptr::null_mut();
    // SAFETY: all input pointers live through the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_qr_clip_sconv_k4_kv_prep_paged(
            q_in.as_raw_ptr(),
            r_in.as_raw_ptr(),
            q_clip.as_raw_ptr(),
            rel_clip.as_raw_ptr(),
            tau.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            k_in.as_raw_ptr(),
            v_in.as_raw_ptr(),
            k_weight.as_raw_ptr(),
            v_weight.as_raw_ptr(),
            dyn_k.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            dyn_v.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            cu_seqlens.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            k_ptrs.as_ptr(),
            v_ptrs.as_ptr(),
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            k_scale.as_raw_ptr(),
            v_scale.as_raw_ptr(),
            slot_mapping.as_raw_ptr(),
            num_seqs as u32,
            packed_hist,
            num_q_heads as u32,
            num_kv_heads as u32,
            head_dim as u32,
            d_rel as u32,
            block_size as u32,
            kv_mode,
            qk_thresh,
            rel_thresh,
            v_eps,
            l2_eps,
            r_round_bf16,
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            &mut out_q,
            &mut out_r,
            &mut out_kp,
            &mut out_vp,
            &mut out_ks,
            &mut out_vs,
            &mut out_kh,
            &mut out_vh,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_qr_clip_sconv_k4_kv_prep_paged failed",
        ));
    }
    Ok((
        MxArray::from_handle(out_q, "inkling2_qr_clip_sconv_k4_kv_prep_paged.q")?,
        MxArray::from_handle(out_r, "inkling2_qr_clip_sconv_k4_kv_prep_paged.r")?,
        MxArray::from_handle(out_kp, "inkling2_qr_clip_sconv_k4_kv_prep_paged.k_pool")?,
        MxArray::from_handle(out_vp, "inkling2_qr_clip_sconv_k4_kv_prep_paged.v_pool")?,
        MxArray::from_handle(out_ks, "inkling2_qr_clip_sconv_k4_kv_prep_paged.k_scale")?,
        MxArray::from_handle(out_vs, "inkling2_qr_clip_sconv_k4_kv_prep_paged.v_scale")?,
        MxArray::from_handle(out_kh, "inkling2_qr_clip_sconv_k4_kv_prep_paged.k_hist")?,
        MxArray::from_handle(out_vh, "inkling2_qr_clip_sconv_k4_kv_prep_paged.v_hist")?,
    ))
}

/// Fused Inkling2 single/ragged static/dynamic k=4 K+V ShortConv + K L2-clip + V RMSNorm +
/// in-place PagedKVWrite (INT8-KTM & BF16), writing directly into the paged Metal KV pools
/// with ZERO intermediate `[T, H_kv, head_dim]` DRAM roundtrip.
///
/// `kv_mode`: `0` = INT8-KTM, `1` = BF16 vLLM (x=8), `2` = BF16 values_token_major.
/// Returns `(k_pool', v_pool', k_scale', v_scale', k_hist_out, v_hist_out)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn inkling2_sconv_k4_kv_prep_paged(
    k_in: &MxArray,
    v_in: &MxArray,
    k_weight: &MxArray,
    v_weight: &MxArray,
    dyn_k: Option<&MxArray>,
    dyn_v: Option<&MxArray>,
    cu_seqlens: Option<&MxArray>,
    k_hists: &[&MxArray],
    v_hists: &[&MxArray],
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    slot_mapping: &MxArray,
    num_seqs: usize,
    packed_hist: bool,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    kv_mode: u32,
    qk_thresh: f32,
    v_eps: f32,
    l2_eps: f32,
) -> Result<(MxArray, MxArray, MxArray, MxArray, MxArray, MxArray)> {
    inkling2_sconv_k4_kv_prep_paged_tree(
        k_in,
        v_in,
        k_weight,
        v_weight,
        dyn_k,
        dyn_v,
        cu_seqlens,
        k_hists,
        v_hists,
        k_pool,
        v_pool,
        k_scale,
        v_scale,
        slot_mapping,
        num_seqs,
        packed_hist,
        num_kv_heads,
        head_dim,
        block_size,
        kv_mode,
        qk_thresh,
        v_eps,
        l2_eps,
        None,
    )
}

/// In-place paged KV slot compaction for speculative tree path commit
/// (`src_slots[i] -> dst_slots[i]` sequentially in ascending order across all 3 KV modes).
///
/// `kv_mode`: `0` = INT8-KTM, `1` = BF16 vLLM (x=8), `2` = BF16 values_token_major.
/// Returns `(k_pool', v_pool', k_scale', v_scale')`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_paged_kv_path_commit(
    k_pool: &MxArray,
    v_pool: &MxArray,
    k_scale: &MxArray,
    v_scale: &MxArray,
    src_slots: &MxArray,
    dst_slots: &MxArray,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    kv_mode: u32,
) -> Result<(MxArray, MxArray, MxArray, MxArray)> {
    let mut out_kp = std::ptr::null_mut();
    let mut out_vp = std::ptr::null_mut();
    let mut out_ks = std::ptr::null_mut();
    let mut out_vs = std::ptr::null_mut();
    // SAFETY: all input handles remain live for the duration of the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_paged_kv_path_commit(
            k_pool.as_raw_ptr(),
            v_pool.as_raw_ptr(),
            k_scale.as_raw_ptr(),
            v_scale.as_raw_ptr(),
            src_slots.as_raw_ptr(),
            dst_slots.as_raw_ptr(),
            num_kv_heads as u32,
            head_dim as u32,
            block_size as u32,
            kv_mode,
            &mut out_kp,
            &mut out_vp,
            &mut out_ks,
            &mut out_vs,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_paged_kv_path_commit failed",
        ));
    }
    Ok((
        MxArray::from_handle(out_kp, "inkling2_paged_kv_path_commit.k_pool")?,
        MxArray::from_handle(out_vp, "inkling2_paged_kv_path_commit.v_pool")?,
        MxArray::from_handle(out_ks, "inkling2_paged_kv_path_commit.k_scale")?,
        MxArray::from_handle(out_vs, "inkling2_paged_kv_path_commit.v_scale")?,
    ))
}

/// Fused Inkling2 Block AttnRes over `1..=8` source `[T, D]` tensors (+ optional `addend` on last
/// source) with `queries [Q, D]` FP32 and optional fused sublayer RMSNorm (`norm_weight`).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_block_attn_res(
    sources: &[&MxArray],
    addend: Option<&MxArray>,
    queries: &MxArray,
    norm_weight: Option<&MxArray>,
    attn_res_eps: f32,
    norm_eps: f32,
    squeeze_q1: bool,
    out_dtype: DType,
) -> Result<MxArray> {
    if sources.is_empty() || sources.len() > 8 {
        return Err(Error::from_reason(format!(
            "inkling2_block_attn_res: expected 1..=8 sources, got {}",
            sources.len()
        )));
    }
    let output_f32 = match out_dtype {
        DType::Float32 => true,
        DType::BFloat16 => false,
        other => {
            return Err(Error::from_reason(format!(
                "inkling2_block_attn_res: unsupported out_dtype {other:?}"
            )));
        }
    };
    let mut ptrs = [std::ptr::null_mut(); 8];
    for (i, s) in sources.iter().enumerate() {
        ptrs[i] = s.as_raw_ptr();
    }
    // SAFETY: `ptrs[..sources.len()]` and optional pointers are valid live handles.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_block_attn_res(
            ptrs.as_ptr(),
            sources.len() as u32,
            addend.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            queries.as_raw_ptr(),
            norm_weight.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            attn_res_eps,
            norm_eps,
            squeeze_q1,
            output_f32,
        )
    };
    MxArray::from_handle(ptr, "inkling2_block_attn_res")
}

/// Fused Inkling2 `[rms_norm(dest, eps), rms_norm(msg, eps)]` -> `[T, 2*D]` or `[S, T, 2*D]`.
pub fn inkling2_pair_rms_norm(
    dest: &MxArray,
    msg: &MxArray,
    eps: f32,
    out_dtype: DType,
) -> Result<MxArray> {
    let output_f32 = match out_dtype {
        DType::Float32 => true,
        DType::BFloat16 => false,
        other => {
            return Err(Error::from_reason(format!(
                "inkling2_pair_rms_norm: unsupported out_dtype {other:?} (expected Float32 or BFloat16)"
            )));
        }
    };
    // SAFETY: both handles are live.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_pair_rms_norm(dest.as_raw_ptr(), msg.as_raw_ptr(), eps, output_f32)
    };
    MxArray::from_handle(ptr, "inkling2_pair_rms_norm")
}

/// Coalesced exact-FP32 MoE router projection `x [T, D] (BF16/F32) @ weight^T [D, E] (F32) -> [T, E] F32`.
/// Avoids MLX's slow M=8/32 64x64-padded FP32 `steel_matmul` on small-M decode/verify!
pub fn inkling2_moe_router_proj(x: &MxArray, weight_f32: &MxArray) -> Result<MxArray> {
    // SAFETY: both handles are live.
    let ptr =
        unsafe { mlx_sys::mlx_inkling2_moe_router_proj(x.as_raw_ptr(), weight_f32.as_raw_ptr()) };
    MxArray::from_handle(ptr, "inkling2_moe_router_proj")
}

/// Fused pair RMSNorm + coalesced exact-FP32 LoopController down projection:
/// `h[s, t, r] = [rms_norm(dest[s, t]), rms_norm(msg[s, t])] @ down_w[s, r]^T`.
/// Supports 2D single-stream (`S=1`) and 3D multi-stream (`S=3`, with `dest` broadcast or 3D).
pub fn inkling2_loop_ctrl_down(
    dest: &MxArray,
    msg: &MxArray,
    down_w: &MxArray,
    eps: f32,
) -> Result<MxArray> {
    // SAFETY: all input handles are live.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_loop_ctrl_down(
            dest.as_raw_ptr(),
            msg.as_raw_ptr(),
            down_w.as_raw_ptr(),
            eps,
        )
    };
    MxArray::from_handle(ptr, "inkling2_loop_ctrl_down")
}

/// Fused coalesced exact-FP32 LoopController up projection (`h @ gain_forget_w`)
/// + no-FMA FP32 blend `(1 - tanh(forget)) * dest + tanh(gain) * msg`
/// + sublayer RMSNorm -> `out_dtype` (`BFloat16` or `Float32`).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_loop_ctrl_up_blend_norm(
    h: &MxArray,
    gain_forget_w: &MxArray,
    dest: &MxArray,
    msg: &MxArray,
    norm_weight: &MxArray,
    eps: f32,
    out_dtype: DType,
) -> Result<MxArray> {
    let output_f32 = match out_dtype {
        DType::Float32 => true,
        DType::BFloat16 => false,
        other => {
            return Err(Error::from_reason(format!(
                "inkling2_loop_ctrl_up_blend_norm: unsupported out_dtype {other:?}"
            )));
        }
    };
    // SAFETY: all input handles are live.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_loop_ctrl_up_blend_norm(
            h.as_raw_ptr(),
            gain_forget_w.as_raw_ptr(),
            dest.as_raw_ptr(),
            msg.as_raw_ptr(),
            norm_weight.as_raw_ptr(),
            eps,
            output_f32,
        )
    };
    MxArray::from_handle(ptr, "inkling2_loop_ctrl_up_blend_norm")
}

/// End-to-end fused single-stream LoopController (`down + fused atomic up_blend_norm`) in 1 MLX
/// primitive with persistent per-stream scratch and slice-free `msg_stream_offset` indexing into
/// a batched cross-pass `[total_q, T, D]` buffer (or `0` for 2D `[T, D]` `msg`).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_loop_ctrl_fused_single_at(
    dest: &MxArray,
    msg: &MxArray,
    msg_stream_offset: usize,
    down_w: &MxArray,
    gain_forget_w: &MxArray,
    norm_weight: &MxArray,
    attn_res_eps: f32,
    norm_eps: f32,
    out_dtype: DType,
) -> Result<MxArray> {
    let output_f32 = match out_dtype {
        DType::Float32 => true,
        DType::BFloat16 => false,
        other => {
            return Err(Error::from_reason(format!(
                "inkling2_loop_ctrl_fused_single: unsupported out_dtype {other:?}"
            )));
        }
    };
    let offset_u32 = u32::try_from(msg_stream_offset).map_err(|_| {
        Error::from_reason("inkling2_loop_ctrl_fused_single: msg_stream_offset exceeds u32::MAX")
    })?;
    let mut out_0 = std::ptr::null_mut();
    // SAFETY: all input handles are live through the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_loop_ctrl_fused(
            dest.as_raw_ptr(),
            msg.as_raw_ptr(),
            down_w.as_raw_ptr(),
            gain_forget_w.as_raw_ptr(),
            norm_weight.as_raw_ptr(),
            attn_res_eps,
            norm_eps,
            output_f32,
            false,
            offset_u32,
            &mut out_0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_loop_ctrl_fused (single) failed",
        ));
    }
    MxArray::from_handle(out_0, "inkling2_loop_ctrl_fused.out0")
}

/// End-to-end fused single-stream LoopController (`down + fused atomic up_blend_norm`) in 1 MLX
/// primitive with persistent per-stream scratch.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_loop_ctrl_fused_single(
    dest: &MxArray,
    msg: &MxArray,
    down_w: &MxArray,
    gain_forget_w: &MxArray,
    norm_weight: &MxArray,
    attn_res_eps: f32,
    norm_eps: f32,
    out_dtype: DType,
) -> Result<MxArray> {
    inkling2_loop_ctrl_fused_single_at(
        dest,
        msg,
        0,
        down_w,
        gain_forget_w,
        norm_weight,
        attn_res_eps,
        norm_eps,
        out_dtype,
    )
}

/// End-to-end fused 3-stream Q/K/V LoopController (`down + fused atomic up_blend_norm_split3`)
/// in 1 MLX primitive with slice-free `msg_stream_offset` indexing into a batched cross-pass
/// `[total_q, T, D]` buffer, returning 3 direct contiguous `[T, D]` outputs `(x_q, x_k, x_v)`
/// with ZERO slice/squeeze view nodes and persistent per-stream scratch.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_loop_ctrl_fused_qkv_at(
    dest: &MxArray,
    msg: &MxArray,
    msg_stream_offset: usize,
    down_w: &MxArray,
    gain_forget_w: &MxArray,
    norm_weight: &MxArray,
    attn_res_eps: f32,
    norm_eps: f32,
    out_dtype: DType,
) -> Result<(MxArray, MxArray, MxArray)> {
    let output_f32 = match out_dtype {
        DType::Float32 => true,
        DType::BFloat16 => false,
        other => {
            return Err(Error::from_reason(format!(
                "inkling2_loop_ctrl_fused_qkv: unsupported out_dtype {other:?}"
            )));
        }
    };
    let offset_u32 = u32::try_from(msg_stream_offset).map_err(|_| {
        Error::from_reason("inkling2_loop_ctrl_fused_qkv: msg_stream_offset exceeds u32::MAX")
    })?;
    let mut out_0 = std::ptr::null_mut();
    let mut out_1 = std::ptr::null_mut();
    let mut out_2 = std::ptr::null_mut();
    // SAFETY: all input handles are live through the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_loop_ctrl_fused(
            dest.as_raw_ptr(),
            msg.as_raw_ptr(),
            down_w.as_raw_ptr(),
            gain_forget_w.as_raw_ptr(),
            norm_weight.as_raw_ptr(),
            attn_res_eps,
            norm_eps,
            output_f32,
            true,
            offset_u32,
            &mut out_0,
            &mut out_1,
            &mut out_2,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_loop_ctrl_fused (qkv) failed",
        ));
    }
    let x_q = MxArray::from_handle(out_0, "inkling2_loop_ctrl_fused.q")?;
    let x_k = MxArray::from_handle(out_1, "inkling2_loop_ctrl_fused.k")?;
    let x_v = MxArray::from_handle(out_2, "inkling2_loop_ctrl_fused.v")?;
    Ok((x_q, x_k, x_v))
}

/// End-to-end fused 3-stream Q/K/V LoopController (`down + fused atomic up_blend_norm_split3`)
/// in 1 MLX primitive returning 3 direct contiguous `[T, D]` outputs `(x_q, x_k, x_v)` with ZERO
/// slice/squeeze view nodes and persistent per-stream scratch.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_loop_ctrl_fused_qkv(
    dest: &MxArray,
    msg: &MxArray,
    down_w: &MxArray,
    gain_forget_w: &MxArray,
    norm_weight: &MxArray,
    attn_res_eps: f32,
    norm_eps: f32,
    out_dtype: DType,
) -> Result<(MxArray, MxArray, MxArray)> {
    inkling2_loop_ctrl_fused_qkv_at(
        dest,
        msg,
        0,
        down_w,
        gain_forget_w,
        norm_weight,
        attn_res_eps,
        norm_eps,
        out_dtype,
    )
}

/// Fused `o_proj` (Sym-Q8_0 when `scales.is_some()`, else BF16), static k=4 ragged ShortConv,
/// optional FP32 residual epilogue, and optional pre-conv rollback tape in 1 MLX primitive.
///
/// Accepts `y` as either 2D `[T, K]` or 3D `[T, H, D]` BF16 (zero reshape op needed!).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_oproj_sconv_k4_ragged_tree(
    y: &MxArray,
    weight: &MxArray,
    scales: Option<&MxArray>,
    conv_weight: &MxArray,
    cu_seqlens: Option<&MxArray>,
    res_a: Option<&MxArray>,
    hists: &[&MxArray],
    num_seqs: usize,
    packed_hist: bool,
    tree_rows: Option<&MxArray>,
    emit_tape: bool,
) -> Result<(MxArray, MxArray, Option<MxArray>)> {
    let expected_h = if packed_hist { 1 } else { num_seqs };
    if num_seqs == 0 || hists.len() != expected_h {
        return Err(Error::from_reason(
            "inkling2_oproj_sconv_k4_ragged: history slice count mismatch",
        ));
    }
    let num_seqs_u32 = u32::try_from(num_seqs).map_err(|_| {
        Error::from_reason("inkling2_oproj_sconv_k4_ragged: num_seqs exceeds u32::MAX")
    })?;
    let h_ptrs: Vec<*mut mlx_sys::mlx_array> = hists.iter().map(|a| a.as_raw_ptr()).collect();
    let mut out_y = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    let mut out_tape = std::ptr::null_mut();
    let out_tape_ptr = if emit_tape {
        &mut out_tape as *mut *mut mlx_sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    // SAFETY: all input handles are live through the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_oproj_sconv_k4_ragged(
            y.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            conv_weight.as_raw_ptr(),
            cu_seqlens.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            res_a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            h_ptrs.as_ptr(),
            num_seqs_u32,
            packed_hist,
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            &mut out_y,
            &mut out_hist,
            out_tape_ptr,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_oproj_sconv_k4_ragged failed",
        ));
    }
    let y_out = MxArray::from_handle(out_y, "inkling2_oproj_sconv_k4_ragged.y")?;
    let h_out = MxArray::from_handle(out_hist, "inkling2_oproj_sconv_k4_ragged.history")?;
    let tape_out = if emit_tape {
        Some(MxArray::from_handle(
            out_tape,
            "inkling2_oproj_sconv_k4_ragged.tape",
        )?)
    } else {
        None
    };
    Ok((y_out, h_out, tape_out))
}

/// Fused `o_proj` (Sym-Q8_0 when `scales.is_some()`, else BF16), static k=4 ragged ShortConv,
/// optional FP32 residual epilogue, Q=1 MLP Block AttnRes (+ optional FFN RMSNorm) over
/// `[frozen_sources..., y_out]`, and optional pre-conv rollback tape in 1 MLX primitive.
///
/// Accepts `y` as either 2D `[T, K]` or 3D `[T, H, D]` BF16 (zero reshape op needed!).
/// Returns `(y_out [T, D] BF16, hist_out, attn_res_out [T, D], Option<tape_out [T, D] BF16>)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn inkling2_oproj_sconv_k4_ragged_attn_res_tree(
    y: &MxArray,
    weight: &MxArray,
    scales: Option<&MxArray>,
    conv_weight: &MxArray,
    cu_seqlens: Option<&MxArray>,
    res_a: Option<&MxArray>,
    hists: &[&MxArray],
    num_seqs: usize,
    packed_hist: bool,
    tree_rows: Option<&MxArray>,
    frozen_sources: &[&MxArray],
    query: &MxArray,
    norm_weight: Option<&MxArray>,
    attn_res_eps: f32,
    norm_eps: f32,
    attn_res_out_dtype: DType,
    emit_tape: bool,
) -> Result<(MxArray, MxArray, MxArray, Option<MxArray>)> {
    let expected_h = if packed_hist { 1 } else { num_seqs };
    if num_seqs == 0 || hists.len() != expected_h || hists.len() > 4 {
        return Err(Error::from_reason(
            "inkling2_oproj_sconv_k4_ragged_attn_res: history slice count mismatch",
        ));
    }
    if frozen_sources.len() > 7 {
        return Err(Error::from_reason(format!(
            "inkling2_oproj_sconv_k4_ragged_attn_res: expected 0..=7 frozen sources, got {}",
            frozen_sources.len()
        )));
    }
    let attn_res_output_f32 = match attn_res_out_dtype {
        DType::Float32 => true,
        DType::BFloat16 => false,
        other => {
            return Err(Error::from_reason(format!(
                "inkling2_oproj_sconv_k4_ragged_attn_res: unsupported attn_res_out_dtype {other:?}"
            )));
        }
    };
    let num_seqs_u32 = u32::try_from(num_seqs).map_err(|_| {
        Error::from_reason("inkling2_oproj_sconv_k4_ragged_attn_res: num_seqs exceeds u32::MAX")
    })?;
    let mut h_ptrs = [std::ptr::null_mut(); 4];
    for (i, h) in hists.iter().enumerate() {
        h_ptrs[i] = h.as_raw_ptr();
    }
    let mut f_ptrs = [std::ptr::null_mut(); 7];
    for (i, s) in frozen_sources.iter().enumerate() {
        f_ptrs[i] = s.as_raw_ptr();
    }
    let frozen_ptr = if frozen_sources.is_empty() {
        std::ptr::null()
    } else {
        f_ptrs.as_ptr()
    };
    let mut out_y = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    let mut out_attn_res = std::ptr::null_mut();
    let mut out_tape = std::ptr::null_mut();
    let out_tape_ptr = if emit_tape {
        &mut out_tape as *mut *mut mlx_sys::mlx_array
    } else {
        std::ptr::null_mut()
    };
    // SAFETY: all input handles are live through the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_oproj_sconv_k4_ragged_attn_res(
            y.as_raw_ptr(),
            weight.as_raw_ptr(),
            scales.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            conv_weight.as_raw_ptr(),
            cu_seqlens.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            res_a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            h_ptrs.as_ptr(),
            num_seqs_u32,
            packed_hist,
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            frozen_ptr,
            frozen_sources.len() as u32,
            query.as_raw_ptr(),
            norm_weight.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            attn_res_eps,
            norm_eps,
            attn_res_output_f32,
            &mut out_y,
            &mut out_hist,
            &mut out_attn_res,
            out_tape_ptr,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_oproj_sconv_k4_ragged_attn_res failed",
        ));
    }
    let y_out = MxArray::from_handle(out_y, "inkling2_oproj_sconv_k4_ragged_attn_res.y")?;
    let h_out = MxArray::from_handle(out_hist, "inkling2_oproj_sconv_k4_ragged_attn_res.history")?;
    let ar_out = MxArray::from_handle(
        out_attn_res,
        "inkling2_oproj_sconv_k4_ragged_attn_res.attn_res",
    )?;
    let tape_out = if emit_tape {
        Some(MxArray::from_handle(
            out_tape,
            "inkling2_oproj_sconv_k4_ragged_attn_res.tape",
        )?)
    } else {
        None
    };
    Ok((y_out, h_out, ar_out, tape_out))
}

/// Fused Inkling2 multi-sequence ragged causal k=4 ShortConv with optional FP32 residual epilogue
/// (`res_a` + optional `res_b` + `conv_out`) and optional speculative verify `tree_rows`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_sconv_k4_ragged_tree(
    x: &MxArray,
    weight: &MxArray,
    dyn_taps: Option<&MxArray>,
    cu_seqlens: Option<&MxArray>,
    res_a: Option<&MxArray>,
    res_b: Option<&MxArray>,
    hists: &[&MxArray],
    num_seqs: usize,
    packed_hist: bool,
    tree_rows: Option<&MxArray>,
) -> Result<(MxArray, MxArray)> {
    let expected_h = if packed_hist { 1 } else { num_seqs };
    if num_seqs == 0 || hists.len() != expected_h {
        return Err(Error::from_reason(
            "inkling2_sconv_k4_ragged: history slice count mismatch",
        ));
    }
    let num_seqs_u32 = u32::try_from(num_seqs)
        .map_err(|_| Error::from_reason("inkling2_sconv_k4_ragged: num_seqs exceeds u32::MAX"))?;
    let h_ptrs: Vec<*mut mlx_sys::mlx_array> = hists.iter().map(|a| a.as_raw_ptr()).collect();
    let mut out_y = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    // SAFETY: all input pointers live through the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_sconv_k4_ragged(
            x.as_raw_ptr(),
            weight.as_raw_ptr(),
            dyn_taps.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            cu_seqlens.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            res_a.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            res_b.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            h_ptrs.as_ptr(),
            num_seqs_u32,
            packed_hist,
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            &mut out_y,
            &mut out_hist,
        )
    };
    if !ok {
        return Err(Error::from_reason("mlx_inkling2_sconv_k4_ragged failed"));
    }
    let y = MxArray::from_handle(out_y, "inkling2_sconv_k4_ragged.y")?;
    let h = MxArray::from_handle(out_hist, "inkling2_sconv_k4_ragged.history")?;
    Ok((y, h))
}

/// Fused Inkling2 multi-sequence ragged causal k=4 ShortConv with optional FP32 residual epilogue
/// (`res_a` + optional `res_b` + `conv_out`).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_sconv_k4_ragged(
    x: &MxArray,
    weight: &MxArray,
    dyn_taps: Option<&MxArray>,
    cu_seqlens: Option<&MxArray>,
    res_a: Option<&MxArray>,
    res_b: Option<&MxArray>,
    hists: &[&MxArray],
    num_seqs: usize,
    packed_hist: bool,
) -> Result<(MxArray, MxArray)> {
    inkling2_sconv_k4_ragged_tree(
        x,
        weight,
        dyn_taps,
        cu_seqlens,
        res_a,
        res_b,
        hists,
        num_seqs,
        packed_hist,
        None,
    )
}

/// Fused Inkling2 MoE router: `sigmoid(logits) + bias` -> exact top-K (`int32`) with smaller-index
/// tie-break -> normalized weights `* route_scale` (with optional `down_scale` folded in!).
pub fn inkling2_moe_route(
    logits: &MxArray,
    bias: Option<&MxArray>,
    down_scale: Option<&MxArray>,
    top_k: usize,
    route_scale: f32,
) -> Result<(MxArray, MxArray)> {
    let mut out_idx = std::ptr::null_mut();
    let mut out_w = std::ptr::null_mut();
    // SAFETY: all input pointers are live; optional pointers may be null.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_moe_route(
            logits.as_raw_ptr(),
            bias.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            down_scale.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            top_k as u32,
            route_scale,
            &mut out_idx,
            &mut out_w,
        )
    };
    if !ok {
        return Err(Error::from_reason("mlx_inkling2_moe_route failed"));
    }
    let indices = MxArray::from_handle(out_idx, "inkling2_moe_route.indices")?;
    let weights = MxArray::from_handle(out_w, "inkling2_moe_route.weights")?;
    Ok((indices, weights))
}

/// Fused Inkling2 MoE combine: optional `inv_order` unsort + FP32 weighted sum -> `[T, D]`.
pub fn inkling2_moe_combine(
    down_out: &MxArray,
    weights: &MxArray,
    inv_order: Option<&MxArray>,
    out_dtype: DType,
) -> Result<MxArray> {
    let output_f32 = match out_dtype {
        DType::Float32 => true,
        DType::BFloat16 => false,
        other => {
            return Err(Error::from_reason(format!(
                "inkling2_moe_combine: unsupported out_dtype {other:?}"
            )));
        }
    };
    // SAFETY: all input pointers are live; `inv_order` may be null.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_moe_combine(
            down_out.as_raw_ptr(),
            weights.as_raw_ptr(),
            inv_order.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            output_f32,
        )
    };
    MxArray::from_handle(ptr, "inkling2_moe_combine")
}

/// Fused Inkling2 vocab slice `[:out_cols]` + optional bias + `cap * tanh(x / cap)` -> `[T, out_cols]` F32.
pub fn inkling2_lm_head_softcap(
    logits: &MxArray,
    bias: Option<&MxArray>,
    out_cols: usize,
    softcap: f32,
    bias_round_bf16: bool,
) -> Result<MxArray> {
    // SAFETY: all input pointers are live; `bias` may be null.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_lm_head_softcap(
            logits.as_raw_ptr(),
            bias.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            out_cols as u32,
            softcap,
            bias_round_bf16,
        )
    };
    MxArray::from_handle(ptr, "inkling2_lm_head_softcap")
}

/// Fused Inkling2 vocab slice `[:out_cols]` + optional bias + `cap * tanh(x / cap)` + 2-stage
/// GPU argmax -> `[T]` Int32 (zero `[T, V]` logits DRAM write!).
pub fn inkling2_lm_head_softcap_argmax(
    logits: &MxArray,
    bias: Option<&MxArray>,
    out_cols: usize,
    softcap: f32,
    bias_round_bf16: bool,
) -> Result<MxArray> {
    // SAFETY: all input pointers are live; `bias` may be null.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_lm_head_softcap_argmax(
            logits.as_raw_ptr(),
            bias.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            out_cols as u32,
            softcap,
            bias_round_bf16,
        )
    };
    MxArray::from_handle(ptr, "inkling2_lm_head_softcap_argmax")
}

/// Fused Inkling2 DSpark Markov RNN gate (`[N, 3*R]` + optional `[N, 3*R]` ctx + `[N, R]` state)
/// -> `(next_state [N, R] BF16, latent [N, R] BF16)`.
pub fn inkling2_markov_gate(
    raw: &MxArray,
    ctx: Option<&MxArray>,
    state: &MxArray,
) -> Result<(MxArray, MxArray)> {
    let mut out_state = std::ptr::null_mut();
    let mut out_latent = std::ptr::null_mut();
    // SAFETY: all input pointers are live; `ctx` may be null; output pointers are valid stack locals.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_markov_gate(
            raw.as_raw_ptr(),
            ctx.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            state.as_raw_ptr(),
            &mut out_state,
            &mut out_latent,
        )
    };
    if !ok {
        return Err(Error::from_reason("mlx_inkling2_markov_gate failed"));
    }
    let next_state = MxArray::from_handle(out_state, "inkling2_markov_gate.next_state")?;
    let latent = MxArray::from_handle(out_latent, "inkling2_markov_gate.latent")?;
    Ok((next_state, latent))
}

/// Fused Inkling2 Q8_0 (group_size=32) folded Markov head + `fold_bias` + `base_logits` + softcap
/// -> `[B, out_cols]` FP32 (zero `[B, V]` intermediate bias DRAM write/read!).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_markov_fold_softcap(
    latent: &MxArray,
    fold_w_q8: &MxArray,
    fold_scales: &MxArray,
    fold_biases: Option<&MxArray>,
    fold_bias: &MxArray,
    base_logits: &MxArray,
    out_cols: usize,
    softcap: f32,
) -> Result<MxArray> {
    // SAFETY: all input handles are live; `fold_biases` may be null.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_markov_fold_softcap(
            latent.as_raw_ptr(),
            fold_w_q8.as_raw_ptr(),
            fold_scales.as_raw_ptr(),
            fold_biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            fold_bias.as_raw_ptr(),
            base_logits.as_raw_ptr(),
            out_cols as u32,
            softcap,
        )
    };
    MxArray::from_handle(ptr, "inkling2_markov_fold_softcap")
}

/// Fused Inkling2 Q8_0 (group_size=32) folded Markov head + `fold_bias` + `base_logits` + softcap
/// + 2-stage GPU argmax -> `[B]` Int32 (zero `[B, V]` intermediate DRAM traffic!).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_markov_fold_softcap_argmax(
    latent: &MxArray,
    fold_w_q8: &MxArray,
    fold_scales: &MxArray,
    fold_biases: Option<&MxArray>,
    fold_bias: &MxArray,
    base_logits: &MxArray,
    out_cols: usize,
    softcap: f32,
) -> Result<MxArray> {
    // SAFETY: all input handles are live; `fold_biases` may be null.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_markov_fold_softcap_argmax(
            latent.as_raw_ptr(),
            fold_w_q8.as_raw_ptr(),
            fold_scales.as_raw_ptr(),
            fold_biases.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            fold_bias.as_raw_ptr(),
            base_logits.as_raw_ptr(),
            out_cols as u32,
            softcap,
        )
    };
    MxArray::from_handle(ptr, "inkling2_markov_fold_softcap_argmax")
}

/// Coalesced single-pass BF16 linear `x [M, K] @ w [N, K]^T -> [M, N] BF16` (`1 <= M <= 32`,
/// `K % 4 == 0`), 100% 0-ULP batch-size invariant across every `M` in `1..=32`.
pub fn inkling2_bf16_linear(x: &MxArray, w: &MxArray) -> Result<MxArray> {
    // SAFETY: both input handles are live.
    let ptr = unsafe { mlx_sys::mlx_inkling2_bf16_linear(x.as_raw_ptr(), w.as_raw_ptr()) };
    MxArray::from_handle(ptr, "inkling2_bf16_linear")
}

/// Fused single-pass BF16 `lm_head` + softcap + 2-stage GPU argmax -> `[M]` Int32 (`1 <= M <= 32`,
/// `K % 4 == 0`, zero `[M, V]` logits DRAM write, 0-ULP batch-size invariant across `M in 1..=32`).
pub fn inkling2_bf16_lm_head_softcap_argmax(
    x: &MxArray,
    w: &MxArray,
    out_cols: usize,
    softcap: f32,
) -> Result<MxArray> {
    // SAFETY: both input handles are live.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_bf16_lm_head_softcap_argmax(
            x.as_raw_ptr(),
            w.as_raw_ptr(),
            out_cols as u32,
            softcap,
        )
    };
    MxArray::from_handle(ptr, "inkling2_bf16_lm_head_softcap_argmax")
}

/// Fused single-pass Symmetric Q8_0 (native Float16 scales, zero biases) `lm_head` + softcap +
/// 2-stage GPU argmax -> `[M]` Int32 (`1 <= M <= 32`, `K % 32 == 0`, 0-ULP batch-size invariant).
pub fn inkling2_lm_head_q8_softcap_argmax(
    x: &MxArray,
    w_q8: &MxArray,
    scales_f16: &MxArray,
    out_cols: usize,
    softcap: f32,
) -> Result<MxArray> {
    // SAFETY: all input handles are live.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_lm_head_q8_softcap_argmax(
            x.as_raw_ptr(),
            w_q8.as_raw_ptr(),
            scales_f16.as_raw_ptr(),
            out_cols as u32,
            softcap,
        )
    };
    MxArray::from_handle(ptr, "inkling2_lm_head_q8_softcap_argmax")
}

/// Single-pass Symmetric Q8_0 (native Float16 scales, zero biases) `lm_head` -> `[M, out_cols]`
/// BF16 (when `out_dtype == BFloat16`) OR FP32 (+ optional softcap when `softcap > 0`).
pub fn inkling2_lm_head_q8_bf16(
    x: &MxArray,
    w_q8: &MxArray,
    scales_f16: &MxArray,
    out_cols: usize,
    softcap: f32,
    out_dtype: DType,
) -> Result<MxArray> {
    let output_f32 = out_dtype == DType::Float32;
    // SAFETY: all input handles are live.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_lm_head_q8_bf16(
            x.as_raw_ptr(),
            w_q8.as_raw_ptr(),
            scales_f16.as_raw_ptr(),
            out_cols as u32,
            softcap,
            output_f32,
        )
    };
    MxArray::from_handle(ptr, "inkling2_lm_head_q8_bf16")
}

/// Single-pass Symmetric Q8_0 (native Float16 scales, zero biases) dense linear (`1 <= M <= 32`,
/// `K % 32 == 0`, 0-ULP batch-size invariant across `M in 1..=32`) -> `[M, N]` BF16/F32.
pub fn inkling2_q8_sym_matmul_bf16(
    x: &MxArray,
    w_q8: &MxArray,
    scales_f16: &MxArray,
    out_dtype: DType,
) -> Result<MxArray> {
    let output_f32 = out_dtype == DType::Float32;
    // SAFETY: all input handles are live.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_q8_sym_matmul_bf16(
            x.as_raw_ptr(),
            w_q8.as_raw_ptr(),
            scales_f16.as_raw_ptr(),
            output_f32,
        )
    };
    MxArray::from_handle(ptr, "inkling2_q8_sym_matmul_bf16")
}

/// Single-pass Symmetric Q8_0 dense linear + fused exact-BF16 tail projection (`w_aux_bf16 [N_aux, K]`)
/// -> `(out_main [M, N], out_aux [M, N_aux] BF16)` in ONE Metal dispatch (`1 <= M <= 32`, `K % 32 == 0`).
pub fn inkling2_q8_sym_matmul_bf16_with_aux(
    x: &MxArray,
    w_q8: &MxArray,
    scales_f16: &MxArray,
    w_aux_bf16: &MxArray,
    out_dtype: DType,
) -> Result<(MxArray, MxArray)> {
    let output_f32 = out_dtype == DType::Float32;
    let mut out_main = std::ptr::null_mut();
    let mut out_aux = std::ptr::null_mut();
    // SAFETY: all input handles are live.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_q8_sym_matmul_bf16_with_aux(
            x.as_raw_ptr(),
            w_q8.as_raw_ptr(),
            scales_f16.as_raw_ptr(),
            w_aux_bf16.as_raw_ptr(),
            output_f32,
            &mut out_main,
            &mut out_aux,
        )
    };
    if !ok {
        return Err(Error::from_reason(
            "mlx_inkling2_q8_sym_matmul_bf16_with_aux failed",
        ));
    }
    let main_arr = MxArray::from_handle(out_main, "inkling2_q8_sym_matmul_bf16_with_aux.main")?;
    let aux_arr = MxArray::from_handle(out_aux, "inkling2_q8_sym_matmul_bf16_with_aux.aux")?;
    Ok((main_arr, aux_arr))
}

/// MoE expert weight quantization mode wire code (matches `mlx_inkling2_grouped_moe*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Inkling2MoeQuantMode {
    Nvfp4 = 0,
    Q8 = 1,
    Mxfp8 = 2,
    Q5k = 3,
}

/// Check whether Inkling2 grouped/fused NVFP4/Q8_0/MXFP8/Q5_K MoE Metal kernels are available for `rows`.
pub fn inkling2_grouped_moe_available(rows: usize) -> bool {
    #[cfg(target_os = "macos")]
    {
        u32::try_from(rows).is_ok_and(|r| unsafe { mlx_sys::mlx_inkling2_grouped_moe_available(r) })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = rows;
        false
    }
}

/// Grouped/fused Inkling2 MoE forward with independent `gu_quant_mode` (`Nvfp4`, `Q8`, `Mxfp8`, `Q5k`)
/// and `dn_quant_mode` (`Nvfp4`, `Q8`, `Mxfp8`).
///
/// Executes:
/// - `T == 1`: zero-gather fused `m1_gate_up_situ` -> `m1_down_combine` (2 dispatches!)
/// - `T >= 2`: GPU `group` -> indirect `gather` -> indirect hybrid SIMD/NAX `gate_up+SiTU`
///   -> indirect hybrid SIMD/NAX `down` -> `combine` (zero host sync, reads each active expert ONCE!).
#[allow(clippy::too_many_arguments)]
pub fn inkling2_grouped_moe(
    x: &MxArray,
    top_k_indices: &MxArray,
    gamma: &MxArray,
    gu_w: &MxArray,
    gu_s: &MxArray,
    gu_aux: Option<&MxArray>,
    dn_w: &MxArray,
    dn_s: &MxArray,
    dn_aux: Option<&MxArray>,
    gu_quant_mode: Inkling2MoeQuantMode,
    dn_quant_mode: Inkling2MoeQuantMode,
    interleaved_gate_up: bool,
    gate_softcap: f32,
    up_softcap: f32,
    round_bf16_before_situ: bool,
) -> Result<MxArray> {
    // SAFETY: all non-null array handles are valid and live for the duration of the FFI call.
    let ptr = unsafe {
        mlx_sys::mlx_inkling2_grouped_moe(
            x.as_raw_ptr(),
            top_k_indices.as_raw_ptr(),
            gamma.as_raw_ptr(),
            gu_w.as_raw_ptr(),
            gu_s.as_raw_ptr(),
            gu_aux.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            dn_w.as_raw_ptr(),
            dn_s.as_raw_ptr(),
            dn_aux.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            gu_quant_mode as u32,
            dn_quant_mode as u32,
            interleaved_gate_up,
            gate_softcap,
            up_softcap,
            round_bf16_before_situ,
        )
    };
    MxArray::from_handle(ptr, "inkling2_grouped_moe")
}

/// End-to-end fused `1 <= T <= 32` Inkling2 MoE forward with optional speculative verify `tree_rows`:
/// `route+group -> direct-gather gate_up+SiTU -> down -> combine+post_conv+residual (+ optional tape)`.
///
/// Returns `(y [T, D] BF16, hist_out [3, D] or [N, 3, D] BF16, Option<tape_out [T, D] BF16>)`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_grouped_moe_fused_tree(
    x: &MxArray,
    router_input: &MxArray,
    router_bias: Option<&MxArray>,
    down_outer_scale: Option<&MxArray>,
    gu_w: &MxArray,
    gu_s: &MxArray,
    gu_aux: Option<&MxArray>,
    dn_w: &MxArray,
    dn_s: &MxArray,
    dn_aux: Option<&MxArray>,
    post_conv_w: &MxArray,
    residual: Option<&MxArray>,
    cu_seqlens: &[usize],
    hists: &[&MxArray],
    num_seqs: usize,
    packed_hist: bool,
    top_k: usize,
    route_scale: f32,
    gu_quant_mode: Inkling2MoeQuantMode,
    dn_quant_mode: Inkling2MoeQuantMode,
    interleaved_gate_up: bool,
    gate_softcap: f32,
    up_softcap: f32,
    round_bf16_before_situ: bool,
    emit_tape: bool,
    router_input_is_weight: bool,
    tree_rows: Option<&MxArray>,
) -> Result<(MxArray, MxArray, Option<MxArray>)> {
    let expected_h = if packed_hist { 1 } else { num_seqs };
    if num_seqs == 0 || hists.len() != expected_h {
        return Err(Error::from_reason(
            "inkling2_grouped_moe_fused: history slice count mismatch",
        ));
    }
    let x_shape = x.shape()?;
    if x_shape.len() != 2 || x_shape[0] <= 0 {
        return Err(Error::from_reason(
            "inkling2_grouped_moe_fused: x must be 2D with positive rows",
        ));
    }
    let total_rows = usize::try_from(x_shape[0])
        .map_err(|_| Error::from_reason("inkling2_grouped_moe_fused: invalid row count"))?;
    if cu_seqlens.len() != num_seqs + 1
        || cu_seqlens.first() != Some(&0)
        || cu_seqlens.last() != Some(&total_rows)
        || !cu_seqlens.windows(2).all(|w| w[1] > w[0])
    {
        return Err(Error::from_reason(format!(
            "inkling2_grouped_moe_fused: invalid cu_seqlens {cu_seqlens:?} for num_seqs={num_seqs}, rows={total_rows}"
        )));
    }
    let cu_seqlens_i32: Vec<i32> = cu_seqlens
        .iter()
        .map(|&v| {
            i32::try_from(v).map_err(|_| {
                Error::from_reason("inkling2_grouped_moe_fused: cu_seqlens value exceeds i32::MAX")
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let cu_seqlens_len_u32 = u32::try_from(cu_seqlens_i32.len()).map_err(|_| {
        Error::from_reason("inkling2_grouped_moe_fused: cu_seqlens.len() exceeds u32::MAX")
    })?;
    let num_seqs_u32 = u32::try_from(num_seqs)
        .map_err(|_| Error::from_reason("inkling2_grouped_moe_fused: num_seqs exceeds u32::MAX"))?;
    let num_hists_u32 = u32::try_from(hists.len()).map_err(|_| {
        Error::from_reason("inkling2_grouped_moe_fused: hists.len() exceeds u32::MAX")
    })?;
    let top_k_u32 = u32::try_from(top_k)
        .map_err(|_| Error::from_reason("inkling2_grouped_moe_fused: top_k exceeds u32::MAX"))?;
    let hist_ptrs: Vec<*mut mlx_sys::mlx_array> = hists.iter().map(|h| h.as_raw_ptr()).collect();
    let mut out_y = std::ptr::null_mut();
    let mut out_hist = std::ptr::null_mut();
    let mut out_tape = std::ptr::null_mut();
    // SAFETY: `hist_ptrs.len() == num_hists_u32 as usize == expected_h`,
    // `cu_seqlens_i32.len() == cu_seqlens_len_u32 as usize == num_seqs + 1`, and all non-null
    // handles remain live for the duration of the FFI call.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_grouped_moe_fused(
            x.as_raw_ptr(),
            router_input.as_raw_ptr(),
            router_bias.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            down_outer_scale.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            gu_w.as_raw_ptr(),
            gu_s.as_raw_ptr(),
            gu_aux.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            dn_w.as_raw_ptr(),
            dn_s.as_raw_ptr(),
            dn_aux.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            post_conv_w.as_raw_ptr(),
            residual.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            cu_seqlens_i32.as_ptr(),
            cu_seqlens_len_u32,
            hist_ptrs.as_ptr(),
            num_hists_u32,
            num_seqs_u32,
            packed_hist,
            top_k_u32,
            route_scale,
            gu_quant_mode as u32,
            dn_quant_mode as u32,
            interleaved_gate_up,
            gate_softcap,
            up_softcap,
            round_bf16_before_situ,
            emit_tape,
            router_input_is_weight,
            tree_rows.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr),
            &mut out_y,
            &mut out_hist,
            &mut out_tape,
        )
    };
    if !ok {
        return Err(Error::from_reason("mlx_inkling2_grouped_moe_fused failed"));
    }
    let y = MxArray::from_handle(out_y, "inkling2_grouped_moe_fused.y")?;
    let hist = MxArray::from_handle(out_hist, "inkling2_grouped_moe_fused.hist")?;
    let tape = if emit_tape {
        Some(MxArray::from_handle(
            out_tape,
            "inkling2_grouped_moe_fused.tape",
        )?)
    } else {
        None
    };
    Ok((y, hist, tape))
}

/// End-to-end fused `1 <= T <= 32` Inkling2 MoE forward:
/// `route+group -> direct-gather gate_up+SiTU -> down -> combine+post_conv+residual (+ optional tape)`.
///
/// Returns `(y [T, D] BF16, hist_out [3, D] or [N, 3, D] BF16, Option<tape_out [T, D] BF16>)`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_grouped_moe_fused(
    x: &MxArray,
    router_input: &MxArray,
    router_bias: Option<&MxArray>,
    down_outer_scale: Option<&MxArray>,
    gu_w: &MxArray,
    gu_s: &MxArray,
    gu_aux: Option<&MxArray>,
    dn_w: &MxArray,
    dn_s: &MxArray,
    dn_aux: Option<&MxArray>,
    post_conv_w: &MxArray,
    residual: Option<&MxArray>,
    cu_seqlens: &[usize],
    hists: &[&MxArray],
    num_seqs: usize,
    packed_hist: bool,
    top_k: usize,
    route_scale: f32,
    gu_quant_mode: Inkling2MoeQuantMode,
    dn_quant_mode: Inkling2MoeQuantMode,
    interleaved_gate_up: bool,
    gate_softcap: f32,
    up_softcap: f32,
    round_bf16_before_situ: bool,
    emit_tape: bool,
    router_input_is_weight: bool,
) -> Result<(MxArray, MxArray, Option<MxArray>)> {
    inkling2_grouped_moe_fused_tree(
        x,
        router_input,
        router_bias,
        down_outer_scale,
        gu_w,
        gu_s,
        gu_aux,
        dn_w,
        dn_s,
        dn_aux,
        post_conv_w,
        residual,
        cu_seqlens,
        hists,
        num_seqs,
        packed_hist,
        top_k,
        route_scale,
        gu_quant_mode,
        dn_quant_mode,
        interleaved_gate_up,
        gate_softcap,
        up_softcap,
        round_bf16_before_situ,
        emit_tape,
        router_input_is_weight,
        None,
    )
}

/// Batched `k=4` ShortConv rollback tape commit on Metal (1 MLX primitive for up to `128`
/// streams, chunked into <= 8-stream concurrent dispatches inside one command encoder).
///
/// Reads potentially strided `hists_in[s]` (`[3, C]` BF16) and `rows_in[s]` (`[T, C]` BF16)
/// directly and writes contiguous `[3, C]` BF16 rolling histories for every stream:
/// - Tree mode (`accepted_nodes = Some(idx)`): commits `[keep]` arbitrary Int32 node indices
///   (including empty `len == 0` paths).
/// - Linear / contiguous mode (`accepted_nodes = None`): commits prefix `0..contiguous_keep`.
///
/// Returns `Ok(None)` when Metal is unavailable or inputs fall outside the fast-path contract
/// so callers fall back cleanly per stream.
pub fn inkling2_commit_short_conv_tapes(
    hists_in: &[&MxArray],
    rows_in: &[&MxArray],
    accepted_nodes: Option<&MxArray>,
    contiguous_keep: usize,
) -> Result<Option<Vec<MxArray>>> {
    let n = hists_in.len();
    if !metal_is_available() || n == 0 || n != rows_in.len() || n > 128 {
        return Ok(None);
    }
    let keep_i32 = if accepted_nodes.is_some() {
        0
    } else {
        match i32::try_from(contiguous_keep) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        }
    };
    let h_ptrs: Vec<*mut mlx_sys::mlx_array> = hists_in.iter().map(|a| a.as_raw_ptr()).collect();
    let r_ptrs: Vec<*mut mlx_sys::mlx_array> = rows_in.iter().map(|a| a.as_raw_ptr()).collect();
    let nodes_ptr = accepted_nodes.map_or(std::ptr::null_mut(), MxArray::as_raw_ptr);
    let mut out_ptrs: Vec<*mut mlx_sys::mlx_array> = vec![std::ptr::null_mut(); n];

    // SAFETY: `h_ptrs`, `r_ptrs`, and `out_ptrs` all have length `n` and all input handles live
    // for the duration of the FFI call; `nodes_ptr` may be null.
    let ok = unsafe {
        mlx_sys::mlx_inkling2_commit_short_conv_tapes(
            h_ptrs.as_ptr(),
            r_ptrs.as_ptr(),
            n,
            nodes_ptr,
            keep_i32,
            out_ptrs.as_mut_ptr(),
        )
    };
    if !ok || out_ptrs.iter().any(|p| p.is_null()) {
        for ptr in out_ptrs {
            if !ptr.is_null() {
                // SAFETY: non-null handles allocated by `mlx_inkling2_commit_short_conv_tapes`.
                unsafe { mlx_sys::mlx_array_delete(ptr) };
            }
        }
        return Ok(None);
    }

    let mut outs = Vec::with_capacity(n);
    for (idx, ptr) in out_ptrs.iter_mut().enumerate() {
        let handle = std::mem::replace(ptr, std::ptr::null_mut());
        match MxArray::from_handle(handle, "inkling2_commit_short_conv_tapes") {
            Ok(arr) => outs.push(arr),
            Err(err) => {
                for &rem in &out_ptrs[idx + 1..] {
                    if !rem.is_null() {
                        // SAFETY: unowned non-null handles still allocated by FFI.
                        unsafe { mlx_sys::mlx_array_delete(rem) };
                    }
                }
                return Err(err);
            }
        }
    }
    Ok(Some(outs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::inkling2::attn_res::apply_sublayer_rms_norm;
    use crate::models::inkling2::moe::situ_activation;
    use crate::models::inkling2::short_conv::{dynamic_short_conv, static_short_conv};
    use crate::nn::Activations;
    use mlx_paged_attn::metal::MetalDtype;
    use mlx_paged_attn::prefill_plan::{self, Pass};
    use mlx_paged_attn::{LayerKVPool, PageLayout, PagedAttentionConfig};

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn next_f32(&mut self) -> f32 {
            (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f32() * scale).collect()
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .fold(0.0_f32, |m, (x, y)| m.max((x - y).abs()))
    }

    fn gpu_paged_available() -> bool {
        crate::engine::persistence::paged_kv_backend_available()
    }

    #[cfg(target_os = "macos")]
    fn metal_available() -> bool {
        unsafe { mlx_sys::mlx_metal_is_available() }
    }

    #[test]
    fn inkling2_gate_sink_matches_mlx_reference() {
        if !gpu_paged_available() {
            return;
        }
        let mut rng = Rng(0x101);
        let (t, h, d) = (9usize, 24usize, 128usize);
        let o_f32 =
            MxArray::from_float32(&rng.vec(t * h * d, 1.5), &[t as i64, h as i64, d as i64])
                .unwrap();
        let g_f32 =
            MxArray::from_float32(&rng.vec(t * h * d, 3.0), &[t as i64, h as i64, d as i64])
                .unwrap();
        let mut lse_v = rng.vec(t * h, 5.0);
        lse_v[3] = f32::NEG_INFINITY; // edge case: empty window -> sink scale 0
        let lse = MxArray::from_float32(&lse_v, &[t as i64, h as i64]).unwrap();
        let sink_f32 = MxArray::from_float32(&rng.vec(t * h, 2.0), &[t as i64, h as i64]).unwrap();

        // BFloat16 has 7 mantissa bits: 1 ULP is 2^-8 (~0.00391) in [0.5, 1.0)
        // and 2^-7 (~0.00781) in [1.0, 2.0), so allow 1 ULP for cross-GPU fast-math exp.
        for (dtype, tol) in [(DType::BFloat16, 1e-2_f32), (DType::Float32, 1e-6_f32)] {
            let o = o_f32.astype(dtype).unwrap();
            let g = g_f32.astype(dtype).unwrap();
            let sink = sink_f32.astype(dtype).unwrap();

            // Pure-MLX reference
            let sink_scale =
                Activations::sigmoid(&lse.sub(&sink.astype(DType::Float32).unwrap()).unwrap())
                    .unwrap()
                    .expand_dims(-1)
                    .unwrap();
            let gate_scale = Activations::sigmoid(&g.astype(DType::Float32).unwrap()).unwrap();
            let ref_out = o
                .astype(DType::Float32)
                .unwrap()
                .mul(&gate_scale)
                .unwrap()
                .mul(&sink_scale)
                .unwrap()
                .astype(dtype)
                .unwrap();

            let got = inkling2_gate_sink(&o, &g, &lse, &sink).unwrap();
            let diff = max_abs_diff(&got.to_float32().unwrap(), &ref_out.to_float32().unwrap());
            assert!(diff <= tol, "gate_sink {dtype:?} max_diff={diff} > {tol}");
        }
    }

    #[test]
    fn inkling2_situ_matches_mlx_reference_split_interleaved_and_scaled() {
        if !gpu_paged_available() {
            return;
        }
        let mut rng = Rng(0x202);
        let (rows, inter, num_exp) = (16usize, 1152usize, 128usize);
        let gu_vals = rng.vec(rows * 2 * inter, 12.0); // large values to exercise softcap + un-softcapped sigmoid
        let outer_vals = rng
            .vec(num_exp, 0.5)
            .into_iter()
            .map(|v| v.abs() + 0.1)
            .collect::<Vec<_>>();
        let idx_vals: Vec<i32> = (0..rows).map(|i| ((i * 7 + 3) % num_exp) as i32).collect();

        let gu_f32 =
            MxArray::from_float32(&gu_vals, &[rows as i64, 1, (2 * inter) as i64]).unwrap();
        let outer = MxArray::from_float32(&outer_vals, &[num_exp as i64]).unwrap();
        let idx = MxArray::from_int32(&idx_vals, &[rows as i64]).unwrap();

        for interleaved in [false, true] {
            for with_scale in [false, true] {
                // BFloat16 has 7 mantissa bits: 1 ULP scales with |x| (e.g. 2^-8 at 0.5,
                // 2^-6 at 2.0), so allow ~1-2 BF16 ULP for fast-math tanh/sigmoid.
                for (dtype, tol) in [(DType::BFloat16, 2e-2_f32), (DType::Float32, 1e-5_f32)] {
                    let gu = gu_f32.astype(dtype).unwrap();
                    // Reference
                    let mut ref_gu = gu.astype(DType::Float32).unwrap();
                    if with_scale {
                        let gs = outer
                            .take(&idx, 0)
                            .unwrap()
                            .reshape(&[rows as i64, 1, 1])
                            .unwrap();
                        ref_gu = ref_gu.mul(&gs).unwrap();
                    }
                    let (g_ref, u_ref) = if interleaved {
                        let paired = ref_gu.reshape(&[rows as i64, 1, inter as i64, 2]).unwrap();
                        (
                            paired
                                .slice(&[0, 0, 0, 0], &[rows as i64, 1, inter as i64, 1])
                                .unwrap()
                                .squeeze(Some(&[-1]))
                                .unwrap(),
                            paired
                                .slice(&[0, 0, 0, 1], &[rows as i64, 1, inter as i64, 2])
                                .unwrap()
                                .squeeze(Some(&[-1]))
                                .unwrap(),
                        )
                    } else {
                        (
                            ref_gu
                                .slice(&[0, 0, 0], &[rows as i64, 1, inter as i64])
                                .unwrap(),
                            ref_gu
                                .slice(&[0, 0, inter as i64], &[rows as i64, 1, (2 * inter) as i64])
                                .unwrap(),
                        )
                    };
                    let ref_out = situ_activation(&g_ref, &u_ref, 4.0, 25.0)
                        .unwrap()
                        .astype(dtype)
                        .unwrap();

                    let got = inkling2_situ(
                        &gu,
                        with_scale.then_some((&outer, &idx)),
                        4.0,
                        25.0,
                        interleaved,
                    )
                    .unwrap();
                    let diff =
                        max_abs_diff(&got.to_float32().unwrap(), &ref_out.to_float32().unwrap());
                    assert!(
                        diff <= tol,
                        "situ interleaved={interleaved} scaled={with_scale} {dtype:?} diff={diff} > {tol}"
                    );
                }
            }
        }
    }

    #[test]
    fn inkling2_loop_blend_rms_norm_matches_mlx_reference() {
        if !gpu_paged_available() {
            return;
        }
        let mut rng = Rng(0x303);
        let (t, d) = (8usize, 2304usize);
        let dest = MxArray::from_float32(&rng.vec(t * d, 2.0), &[t as i64, d as i64]).unwrap();
        let msg = MxArray::from_float32(&rng.vec(t * d, 2.0), &[t as i64, d as i64]).unwrap();
        let gain_raw = MxArray::from_float32(&rng.vec(t * d, 3.0), &[t as i64, d as i64]).unwrap();
        let forget_raw =
            MxArray::from_float32(&rng.vec(t * d, 3.0), &[t as i64, d as i64]).unwrap();
        let weight = MxArray::from_float32(&rng.vec(d, 1.0), &[d as i64]).unwrap();

        // Reference FP32 blend + sublayer RMSNorm
        let g = gain_raw.tanh().unwrap();
        let f = forget_raw.tanh().unwrap();
        let one_minus_f = MxArray::scalar_float(1.0).unwrap().sub(&f).unwrap();
        let blended = one_minus_f
            .mul(&dest)
            .unwrap()
            .add(&g.mul(&msg).unwrap())
            .unwrap();

        // BFloat16 has 7 mantissa bits: allow ~1-2 BF16 ULP for fast-math tanh/rsqrt.
        for (dtype, tol) in [(DType::BFloat16, 2e-2_f32), (DType::Float32, 1e-5_f32)] {
            let ref_out = apply_sublayer_rms_norm(&blended, &weight, 1e-6, dtype).unwrap();
            let got = inkling2_loop_blend_rms_norm(
                &dest,
                &msg,
                &gain_raw,
                &forget_raw,
                &weight,
                1e-6,
                dtype,
            )
            .unwrap();
            let diff = max_abs_diff(&got.to_float32().unwrap(), &ref_out.to_float32().unwrap());
            assert!(
                diff <= tol,
                "loop_blend_rms_norm {dtype:?} diff={diff} > {tol}"
            );
        }
    }

    #[test]
    fn inkling2_sconv_k4_static_and_dynamic_match_mlx_reference() {
        if !gpu_paged_available() {
            return;
        }
        let mut rng = Rng(0x404);
        let (c_static, n_kv, head_dim) = (2304usize, 8usize, 128usize);
        let c_dyn = n_kv * head_dim;

        for seq_len in [1usize, 2, 8, 37] {
            // Static
            let x = MxArray::from_float32(
                &rng.vec(seq_len * c_static, 1.5),
                &[seq_len as i64, c_static as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let w =
                MxArray::from_float32(&rng.vec(c_static * 4, 0.5), &[c_static as i64, 4]).unwrap();
            let h0 = MxArray::from_float32(&rng.vec(3 * c_static, 1.5), &[3, c_static as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            let mut ref_h = h0.clone();
            let ref_y = static_short_conv(&x, &w, &mut ref_h).unwrap();
            let (got_y, got_h) = inkling2_sconv_k4(&x, &w, &h0, None).unwrap();
            let dy = max_abs_diff(&got_y.to_float32().unwrap(), &ref_y.to_float32().unwrap());
            let dh = max_abs_diff(&got_h.to_float32().unwrap(), &ref_h.to_float32().unwrap());
            assert!(dy <= 1e-3, "static sconv T={seq_len} y diff={dy}");
            assert!(dh == 0.0, "static sconv T={seq_len} hist diff={dh}");

            // Dynamic global
            let xd = MxArray::from_float32(
                &rng.vec(seq_len * c_dyn, 1.5),
                &[seq_len as i64, c_dyn as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let wd = MxArray::from_float32(&rng.vec(c_dyn * 4, 0.5), &[c_dyn as i64, 4]).unwrap();
            let hd0 = MxArray::from_float32(&rng.vec(3 * c_dyn, 1.5), &[3, c_dyn as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let dyn_taps = MxArray::from_float32(
                &rng.vec(seq_len * n_kv * 4, 0.4),
                &[seq_len as i64, n_kv as i64, 4],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

            let mut ref_hd = hd0.clone();
            let ref_yd = dynamic_short_conv(&xd, &wd, &dyn_taps, &mut ref_hd).unwrap();
            let (got_yd, got_hd) = inkling2_sconv_k4(&xd, &wd, &hd0, Some(&dyn_taps)).unwrap();
            let dyd = max_abs_diff(&got_yd.to_float32().unwrap(), &ref_yd.to_float32().unwrap());
            let dhd = max_abs_diff(&got_hd.to_float32().unwrap(), &ref_hd.to_float32().unwrap());
            assert!(dyd <= 1e-3, "dynamic sconv T={seq_len} y diff={dyd}");
            assert!(dhd == 0.0, "dynamic sconv T={seq_len} hist diff={dhd}");
        }
    }

    /// Reference FP64/FP32 attention with causal mask, optional SWA, relative bias for `d < rel_extent`,
    /// returning `(out [total_q, H, D], lse [total_q, H])`.
    #[allow(clippy::too_many_arguments)]
    fn ref_varlen_attention(
        q: &[f32],
        seq_k: &[Vec<f32>],
        seq_v: &[Vec<f32>],
        cu_seqlens_q: &[i32],
        seq_lens: &[i32],
        rel_bias: &[f32],
        rel_extent: usize,
        sliding_window: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        scale: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let total_q = *cu_seqlens_q.last().unwrap() as usize;
        let group = num_q_heads / num_kv_heads;
        let mut out = vec![0.0_f32; total_q * num_q_heads * head_dim];
        let mut lse = vec![f32::NEG_INFINITY; total_q * num_q_heads];

        for seq_idx in 0..seq_lens.len() {
            let q_start = cu_seqlens_q[seq_idx] as usize;
            let q_end = cu_seqlens_q[seq_idx + 1] as usize;
            let q_len = q_end - q_start;
            let ctx = seq_lens[seq_idx] as usize;
            let k_all = &seq_k[seq_idx];
            let v_all = &seq_v[seq_idx];

            for q_pos_in_seq in 0..q_len {
                let q_row = q_start + q_pos_in_seq;
                let eff_ctx = ctx - q_len + q_pos_in_seq + 1;
                let q_pos = eff_ctx - 1;
                let lower = if sliding_window > 0 && eff_ctx > sliding_window {
                    eff_ctx - sliding_window
                } else {
                    0
                };
                for h in 0..num_q_heads {
                    let kv_h = h / group;
                    let q_base = (q_row * num_q_heads + h) * head_dim;
                    let mut scores = Vec::with_capacity(eff_ctx - lower);
                    let mut m = f64::NEG_INFINITY;
                    for k_pos in lower..eff_ctx {
                        let k_base = (k_pos * num_kv_heads + kv_h) * head_dim;
                        let mut dot = 0.0_f64;
                        for d in 0..head_dim {
                            dot += f64::from(q[q_base + d]) * f64::from(k_all[k_base + d]);
                        }
                        let mut s = dot * f64::from(scale);
                        let dist = q_pos - k_pos;
                        if rel_extent > 0 && dist < rel_extent {
                            s += f64::from(rel_bias[(q_row * num_q_heads + h) * rel_extent + dist]);
                        }
                        m = m.max(s);
                        scores.push(s);
                    }
                    let mut sum_exp = 0.0_f64;
                    let mut weights = Vec::with_capacity(scores.len());
                    for s in &scores {
                        let w = (s - m).exp();
                        sum_exp += w;
                        weights.push(w);
                    }
                    lse[q_row * num_q_heads + h] = (m + sum_exp.ln()) as f32;
                    for d in 0..head_dim {
                        let mut acc = 0.0_f64;
                        for (idx, &w) in weights.iter().enumerate() {
                            let k_pos = lower + idx;
                            let v_base = (k_pos * num_kv_heads + kv_h) * head_dim;
                            acc += (w / sum_exp) * f64::from(v_all[v_base + d]);
                        }
                        out[q_base + d] = acc as f32;
                    }
                }
            }
        }
        (out, lse)
    }

    struct TestPool {
        _pool: LayerKVPool,
        k_pool: MxArray,
        v_pool: MxArray,
        k_scale: MxArray,
        v_scale: MxArray,
    }

    fn build_pool(
        kv_dtype: Inkling2KvDtype,
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_blocks: usize,
    ) -> TestPool {
        let layout = match kv_dtype {
            Inkling2KvDtype::Int8 => PageLayout {
                keys_token_major: true,
                ..PageLayout::default()
            },
            Inkling2KvDtype::Bf16 => PageLayout::default(),
        };
        let metal_dtype = match kv_dtype {
            Inkling2KvDtype::Int8 => MetalDtype::Int8,
            Inkling2KvDtype::Bf16 => MetalDtype::BFloat16,
        };
        let cfg = PagedAttentionConfig {
            block_size: block_size as u32,
            gpu_memory_mb: 512,
            head_size: head_dim as u32,
            num_kv_heads: num_kv_heads as u32,
            num_layers: 1,
            max_seq_len: Some((num_blocks * block_size) as u32),
            max_batch_size: Some(4),
        };
        let pool = LayerKVPool::new_with_layout(
            cfg,
            num_blocks as u32,
            num_blocks as u32,
            metal_dtype,
            layout,
        )
        .unwrap();
        // Fill spare sentinel blocks (`0` and `num_blocks - 1`) with 0xFF (NaN in BF16 and F32
        // scales) so any evicted SWA read or out-of-bounds block read fails loudly; fill active
        // blocks with finite non-zero sentinel bytes (0x42 = BF16 ~0.008 / INT8 66, finite) so
        // unwritten tail slots still catch masking bugs without triggering `0.0 * NaN = NaN` on
        // in-place BF16 MPP device reads (matching `paged_prefill_attention.rs`).
        let (kb, vb) = pool.block_blob_bytes().unwrap();
        let k_nan = vec![0xffu8; kb as usize];
        let v_nan = vec![0xffu8; vb as usize];
        let k_fin = vec![0x42u8; kb as usize];
        let v_fin = vec![0x42u8; vb as usize];
        let uploads: Vec<_> = (0..num_blocks as u32)
            .map(|b| {
                let is_spare = b == 0 || b == (num_blocks - 1) as u32;
                let (ks, vs) = if is_spare {
                    (k_nan.as_slice(), v_nan.as_slice())
                } else {
                    (k_fin.as_slice(), v_fin.as_slice())
                };
                (b, vec![(ks, vs)])
            })
            .collect();
        pool.write_blocks_all_layers(&uploads).unwrap();

        let k_pool = MxArray::from_handle(pool.key_cache_array_raw(0).unwrap(), "k_pool").unwrap();
        let v_pool =
            MxArray::from_handle(pool.value_cache_array_raw(0).unwrap(), "v_pool").unwrap();
        let (k_scale, v_scale) = match kv_dtype {
            Inkling2KvDtype::Int8 => (
                MxArray::from_handle(pool.key_scale_array_raw(0).unwrap(), "k_scale").unwrap(),
                MxArray::from_handle(pool.value_scale_array_raw(0).unwrap(), "v_scale").unwrap(),
            ),
            Inkling2KvDtype::Bf16 => (
                MxArray::from_float32(&[1.0], &[1]).unwrap(),
                MxArray::from_float32(&[1.0], &[1]).unwrap(),
            ),
        };
        TestPool {
            _pool: pool,
            k_pool,
            v_pool,
            k_scale,
            v_scale,
        }
    }

    fn store_kv(
        pool: &mut TestPool,
        k: &MxArray,
        v: &MxArray,
        slots: &[i64],
        block_size: usize,
        num_kv_heads: usize,
        head_dim: usize,
        kv_dtype: Inkling2KvDtype,
    ) {
        let slot_arr = MxArray::from_int64(slots, &[slots.len() as i64]).unwrap();
        let mut outs = [std::ptr::null_mut(); 4];
        let ok = unsafe {
            mlx_sys::mlx_paged_kv_write_forward(
                pool.k_pool.as_raw_ptr(),
                pool.v_pool.as_raw_ptr(),
                k.as_raw_ptr(),
                v.as_raw_ptr(),
                slot_arr.as_raw_ptr(),
                pool.k_scale.as_raw_ptr(),
                pool.v_scale.as_raw_ptr(),
                block_size as i32,
                num_kv_heads as i32,
                head_dim as i32,
                kv_dtype as u8,
                false,
                &mut outs[0],
                &mut outs[1],
                &mut outs[2],
                &mut outs[3],
            )
        };
        assert!(ok, "mlx_paged_kv_write_forward failed for {kv_dtype:?}");
        pool.k_pool = MxArray::from_handle(outs[0], "kp").unwrap();
        pool.v_pool = MxArray::from_handle(outs[1], "vp").unwrap();
        pool.k_scale = MxArray::from_handle(outs[2], "ks").unwrap();
        pool.v_scale = MxArray::from_handle(outs[3], "vs").unwrap();
        MxArray::eval_arrays(&[&pool.k_pool, &pool.v_pool, &pool.k_scale, &pool.v_scale]).unwrap();
    }

    #[test]
    fn inkling2_paged_decode_varlen_bf16_and_int8_ktm_parity() {
        if !gpu_paged_available() {
            return;
        }
        let num_q_heads = 6usize;
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let rel_extent = 1024usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        // Test matrix:
        // - V1 short ctx (ctx <= 512) and V2 long ctx (ctx = 1200 > 1024 crossing both SWA & rel_extent!)
        // - Global (sliding_window=0 -> tests d >= 1024 zero-bias path!) and SWA (sliding_window=1024)
        // - Multi-sequence varlen batch (seq 0: decode q=1, seq 1: DSpark verify q=8, seq 2: q=3)
        // - Both BF16 (bs=16 & bs=32) and INT8 32-token KTM!
        let cases: &[(&str, Inkling2KvDtype, usize, &[i32], &[i32], usize, DType)] = &[
            (
                "bf16_bs16_v1_varlen_global",
                Inkling2KvDtype::Bf16,
                16,
                &[97, 260, 45],
                &[0, 1, 9, 12],
                0,
                DType::BFloat16,
            ),
            (
                "bf16_bs32_v2_global_cross1024",
                Inkling2KvDtype::Bf16,
                32,
                &[1200, 1050],
                &[0, 8, 9],
                0,
                DType::Float32,
            ),
            (
                "bf16_bs32_v2_swa1024",
                Inkling2KvDtype::Bf16,
                32,
                &[1200, 1050],
                &[0, 8, 9],
                1024,
                DType::BFloat16,
            ),
            (
                "int8_ktm_v1_varlen_global",
                Inkling2KvDtype::Int8,
                32,
                &[97, 260, 45],
                &[0, 1, 9, 12],
                0,
                DType::BFloat16,
            ),
            (
                "int8_ktm_v2_global_cross1024",
                Inkling2KvDtype::Int8,
                32,
                &[1200, 1050],
                &[0, 8, 9],
                0,
                DType::Float32,
            ),
            (
                "int8_ktm_v2_swa1024",
                Inkling2KvDtype::Int8,
                32,
                &[1200, 1050],
                &[0, 8, 9],
                1024,
                DType::BFloat16,
            ),
        ];

        for &(label, kv_dtype, bs, seq_lens, cu_q, swa, bias_dtype) in cases {
            let mut rng = Rng(0x5050 + bs as u64 + swa as u64 + kv_dtype as u64);
            let num_seqs = seq_lens.len();
            let total_q = *cu_q.last().unwrap() as usize;
            let max_blocks = seq_lens
                .iter()
                .map(|&s| (s as usize).div_ceil(bs))
                .max()
                .unwrap();
            let total_used_blocks: usize =
                seq_lens.iter().map(|&s| (s as usize).div_ceil(bs)).sum();
            let num_blocks = total_used_blocks + 2; // +2 spare NaN blocks

            let mut pool = build_pool(kv_dtype, bs, num_kv_heads, head_dim, num_blocks);
            let mut block_table_flat = vec![(num_blocks - 1) as i32; num_seqs * max_blocks];
            let mut next_phys = total_used_blocks; // reverse-allocate physical blocks
            let mut seq_k_ref = Vec::with_capacity(num_seqs);
            let mut seq_v_ref = Vec::with_capacity(num_seqs);

            for (s_idx, &ctx) in seq_lens.iter().enumerate() {
                let ctx_u = ctx as usize;
                let nb_s = ctx_u.div_ceil(bs);
                let mut slots = Vec::with_capacity(ctx_u);
                for lb in 0..nb_s {
                    next_phys -= 1;
                    let phys = next_phys + 1; // avoid block 0 (leave 0 as NaN sentinel)
                    block_table_flat[s_idx * max_blocks + lb] = phys as i32;
                }
                for tok in 0..ctx_u {
                    let phys = block_table_flat[s_idx * max_blocks + tok / bs] as usize;
                    slots.push((phys * bs + tok % bs) as i64);
                }
                let k_arr = MxArray::from_float32(
                    &rng.vec(ctx_u * num_kv_heads * head_dim, 0.4),
                    &[ctx_u as i64, num_kv_heads as i64, head_dim as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let v_arr = MxArray::from_float32(
                    &rng.vec(ctx_u * num_kv_heads * head_dim, 0.4),
                    &[ctx_u as i64, num_kv_heads as i64, head_dim as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                seq_k_ref.push(k_arr.to_float32().unwrap().to_vec());
                seq_v_ref.push(v_arr.to_float32().unwrap().to_vec());
                store_kv(
                    &mut pool,
                    &k_arr,
                    &v_arr,
                    &slots,
                    bs,
                    num_kv_heads,
                    head_dim,
                    kv_dtype,
                );
            }

            let q_arr = MxArray::from_float32(
                &rng.vec(total_q * num_q_heads * head_dim, 0.4),
                &[total_q as i64, num_q_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let rel_bias_arr = MxArray::from_float32(
                &rng.vec(total_q * num_q_heads * rel_extent, 0.5),
                &[total_q as i64, num_q_heads as i64, rel_extent as i64],
            )
            .unwrap()
            .astype(bias_dtype)
            .unwrap();
            let bt_arr =
                MxArray::from_int32(&block_table_flat, &[num_seqs as i64, max_blocks as i64])
                    .unwrap();
            let sl_arr = MxArray::from_int32(seq_lens, &[num_seqs as i64]).unwrap();
            let cu_arr = MxArray::from_int32(cu_q, &[cu_q.len() as i64]).unwrap();

            let (got_out, got_lse) = inkling2_paged_attention(
                &q_arr,
                &pool.k_pool,
                &pool.v_pool,
                &bt_arr,
                &sl_arr,
                &cu_arr,
                &pool.k_scale,
                &pool.v_scale,
                Some(&rel_bias_arr),
                scale,
                swa as i32,
                rel_extent as i32,
                bs as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                kv_dtype,
                None,
            )
            .unwrap();

            let (ref_out, ref_lse) = ref_varlen_attention(
                &q_arr.to_float32().unwrap(),
                &seq_k_ref,
                &seq_v_ref,
                cu_q,
                seq_lens,
                &rel_bias_arr.to_float32().unwrap(),
                rel_extent,
                swa,
                num_q_heads,
                num_kv_heads,
                head_dim,
                scale,
            );

            let got_out_v = got_out.to_float32().unwrap();
            let got_lse_v = got_lse.to_float32().unwrap();
            assert!(
                got_out_v.iter().all(|v| v.is_finite()),
                "{label}: non-finite out"
            );
            assert!(
                got_lse_v.iter().all(|v| v.is_finite()),
                "{label}: non-finite lse"
            );

            let out_diff = max_abs_diff(&got_out_v, &ref_out);
            let lse_diff = max_abs_diff(&got_lse_v, &ref_lse);
            let (out_tol, lse_tol) = match kv_dtype {
                Inkling2KvDtype::Bf16 => (1e-3_f32, 2e-3_f32),
                Inkling2KvDtype::Int8 => (2e-2_f32, 5e-2_f32),
            };
            assert!(
                out_diff <= out_tol,
                "{label}: out max_diff={out_diff} > {out_tol}"
            );
            assert!(
                lse_diff <= lse_tol,
                "{label}: lse max_diff={lse_diff} > {lse_tol}"
            );
        }
    }

    #[test]
    fn inkling2_paged_prefill_mpp_ktm_q8_q8q_bf16_swa_and_global_parity() {
        if !gpu_paged_available() {
            return;
        }
        let num_q_heads = 6usize;
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let rel_extent = 1024usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let mpp_ok = inkling2_paged_prefill_mpp_supported();
        let apple10 = unsafe { mlx_sys::mlx_gpu_architecture_gen() } >= 17;
        eprintln!("inkling2 MPP supported={mpp_ok}, apple10(q8q)={apple10}");

        // Cases cover:
        // - SWA=1024 at committed=1500, rows=40 (first 14 pages completely skipped; we even poison
        //   evicted pages with NaN in block_table/pool to PROVE tile skip never touches them!)
        // - Global (swa=0) at committed=1500, rows=40 (pages 0..14 take ZERO-BIAS fast path,
        //   pages 15..48 take rel_bias path!)
        // - Both INT8 KTM q8 (BF16 queries) and q8q (INT8 queries on M5+/Apple10)
        // - BF16 vLLM pool (bs=16 & bs=32)
        // - Multiple splits (splits=1, splits=4)
        let cases: &[(
            &str,
            Inkling2KvDtype,
            usize,
            usize,
            usize,
            usize,
            usize,
            bool,
        )] = &[
            (
                "ktm_q8_swa1024_skip",
                Inkling2KvDtype::Int8,
                32,
                1500,
                40,
                1024,
                4,
                false,
            ),
            (
                "ktm_q8_global_cross1024",
                Inkling2KvDtype::Int8,
                32,
                1500,
                40,
                0,
                4,
                false,
            ),
            (
                "ktm_q8q_global_cross1024",
                Inkling2KvDtype::Int8,
                32,
                1500,
                40,
                0,
                4,
                true,
            ),
            (
                "ktm_q8_verify8_swa1024",
                Inkling2KvDtype::Int8,
                32,
                1200,
                8,
                1024,
                8,
                false,
            ),
            (
                "bf16_bs16_swa1024_skip",
                Inkling2KvDtype::Bf16,
                16,
                1500,
                40,
                1024,
                4,
                false,
            ),
            (
                "bf16_bs32_global_cross1024",
                Inkling2KvDtype::Bf16,
                32,
                1500,
                40,
                0,
                4,
                false,
            ),
        ];

        for &(label, kv_dtype, bs, committed, rows, swa, splits, int8_queries) in cases {
            let mut rng = Rng(0x7070 + bs as u64 + swa as u64 + (int8_queries as u64) * 17);
            let total_tokens = committed + rows;
            let used_blocks = total_tokens.div_ceil(bs);
            let num_blocks = used_blocks + 2; // spare NaN blocks at 0 and used_blocks+1

            let mut pool = build_pool(kv_dtype, bs, num_kv_heads, head_dim, num_blocks);
            let mut table: Vec<i32> = (0..used_blocks)
                .map(|lb| (used_blocks - lb) as i32)
                .collect();
            let slots: Vec<i64> = (0..total_tokens)
                .map(|t| (table[t / bs] as usize * bs + t % bs) as i64)
                .collect();

            let k_arr = MxArray::from_float32(
                &rng.vec(total_tokens * num_kv_heads * head_dim, 0.35),
                &[total_tokens as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let v_arr = MxArray::from_float32(
                &rng.vec(total_tokens * num_kv_heads * head_dim, 0.35),
                &[total_tokens as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            store_kv(
                &mut pool,
                &k_arr,
                &v_arr,
                &slots,
                bs,
                num_kv_heads,
                head_dim,
                kv_dtype,
            );

            // For SWA cases, repoint completely evicted blocks (strictly before
            // `committed + 1 - swa`) to block 0 (filled with 0xFF NaNs) to prove
            // the SWA tile skip never reads evicted pages!
            if swa > 0 && committed + 1 > swa {
                let first_needed_page = (committed + 1 - swa) / 32;
                let first_needed_block = first_needed_page * (32 / bs);
                for entry in table.iter_mut().take(first_needed_block) {
                    *entry = 0;
                }
            }

            let q_arr = MxArray::from_float32(
                &rng.vec(rows * num_q_heads * head_dim, 0.35),
                &[rows as i64, num_q_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let rel_bias_arr = MxArray::from_float32(
                &rng.vec(rows * num_q_heads * rel_extent, 0.5),
                &[rows as i64, num_q_heads as i64, rel_extent as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let bt_arr = MxArray::from_int32(&table, &[table.len() as i64]).unwrap();
            let pass = if rows <= 8 {
                Pass::Verify
            } else {
                Pass::Prefill
            };
            let ws_floats = prefill_plan::workspace_floats(
                rows as u32,
                splits as u32,
                num_q_heads as u32,
                head_dim as u32,
            );
            let workspace = MxArray::zeros(&[ws_floats as i64], Some(DType::Float32)).unwrap();

            let (got_out, got_lse, _ws_out) = inkling2_paged_prefill_attention(
                &q_arr,
                &pool.k_pool,
                &pool.v_pool,
                &pool.k_scale,
                &pool.v_scale,
                &bt_arr,
                &workspace,
                Some(&rel_bias_arr),
                committed as i32,
                splits as i32,
                pass.max_splits() as i32,
                bs as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                swa as i32,
                rel_extent as i32,
                kv_dtype,
                int8_queries,
                scale,
            )
            .unwrap();

            let (ref_out, ref_lse) = ref_varlen_attention(
                &q_arr.to_float32().unwrap(),
                &[k_arr.to_float32().unwrap().to_vec()],
                &[v_arr.to_float32().unwrap().to_vec()],
                &[0, rows as i32],
                &[total_tokens as i32],
                &rel_bias_arr.to_float32().unwrap(),
                rel_extent,
                swa,
                num_q_heads,
                num_kv_heads,
                head_dim,
                scale,
            );

            let got_out_v = got_out.to_float32().unwrap();
            let got_lse_v = got_lse.to_float32().unwrap();
            assert!(
                got_out_v.iter().all(|v| v.is_finite()),
                "{label}: non-finite out"
            );
            assert!(
                got_lse_v.iter().all(|v| v.is_finite()),
                "{label}: non-finite lse"
            );

            let out_diff = max_abs_diff(&got_out_v, &ref_out);
            let lse_diff = max_abs_diff(&got_lse_v, &ref_lse);
            let (out_tol, lse_tol) = match (kv_dtype, int8_queries) {
                (Inkling2KvDtype::Bf16, _) => (1e-3_f32, 2e-3_f32),
                (Inkling2KvDtype::Int8, false) => (2e-2_f32, 5e-2_f32),
                (Inkling2KvDtype::Int8, true) => (2.5e-2_f32, 6e-2_f32),
            };
            assert!(
                out_diff <= out_tol,
                "{label}: out max_diff={out_diff} > {out_tol}"
            );
            assert!(
                lse_diff <= lse_tol,
                "{label}: lse max_diff={lse_diff} > {lse_tol}"
            );
        }
    }

    #[test]
    fn inkling2_qr_clip_and_strided_gate_sink_match_reference() {
        if !gpu_paged_available() {
            return;
        }
        use crate::models::inkling2::attention::l2_clip;
        let mut rng = Rng(0x6060);
        let (t, h, hd, dr) = (8usize, 24usize, 128usize, 16usize);
        let q_dim = h * hd;
        let r_dim = h * dr;
        let total_cols = q_dim + r_dim + q_dim + 2048;

        // Pack into a fused QRGKV-like [T, 8600] buffer and slice strided views!
        let packed = MxArray::from_float32(
            &rng.vec(t * total_cols, 4.0),
            &[t as i64, total_cols as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let q_view = packed.slice(&[0, 0], &[t as i64, q_dim as i64]).unwrap();
        let r_view = packed
            .slice(&[0, q_dim as i64], &[t as i64, (q_dim + r_dim) as i64])
            .unwrap();
        let g_view = packed
            .slice(
                &[0, (q_dim + r_dim) as i64],
                &[t as i64, (q_dim + r_dim + q_dim) as i64],
            )
            .unwrap();

        let q_clip =
            MxArray::from_float32(&rng.vec(q_dim, 1.5), &[1, h as i64, hd as i64]).unwrap();
        let r_clip =
            MxArray::from_float32(&rng.vec(r_dim, 1.5), &[1, h as i64, dr as i64]).unwrap();
        let tau = MxArray::from_float32(
            &[1.0, 1.05, 1.12, 1.2, 1.0, 1.03, 1.18, 1.25],
            &[t as i64, 1, 1],
        )
        .unwrap();
        let qk_thresh = 22.627416997969522_f64;
        let rel_thresh = 8.0_f64;

        for use_tau in [false, true] {
            let (got_q, got_r) = inkling2_qr_clip(
                &q_view,
                &r_view,
                &q_clip,
                &r_clip,
                use_tau.then_some(&tau),
                h,
                hd,
                dr,
                qk_thresh as f32,
                rel_thresh as f32,
                1e-6,
                DType::BFloat16,
                true,
            )
            .unwrap();

            let q_3d = q_view.reshape(&[t as i64, h as i64, hd as i64]).unwrap();
            let r_3d = r_view.reshape(&[t as i64, h as i64, dr as i64]).unwrap();
            let mut ref_q = l2_clip(&q_3d, Some(&q_clip), qk_thresh, DType::BFloat16).unwrap();
            let ref_r_bf = l2_clip(&r_3d, Some(&r_clip), rel_thresh, DType::BFloat16).unwrap();
            let ref_r = if use_tau {
                ref_q = ref_q
                    .astype(DType::Float32)
                    .unwrap()
                    .mul(&tau)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                ref_r_bf.astype(DType::Float32).unwrap().mul(&tau).unwrap()
            } else {
                ref_r_bf.astype(DType::Float32).unwrap()
            };

            let dq = max_abs_diff(&got_q.to_float32().unwrap(), &ref_q.to_float32().unwrap());
            let dr_diff = max_abs_diff(&got_r.to_float32().unwrap(), &ref_r.to_float32().unwrap());
            assert!(dq <= 1e-2, "qr_clip use_tau={use_tau} q diff={dq}");
            assert!(
                dr_diff <= 1e-4,
                "qr_clip use_tau={use_tau} r diff={dr_diff}"
            );
        }

        // Also verify zero-copy strided gate in inkling2_gate_sink
        let o = MxArray::from_float32(&rng.vec(t * q_dim, 1.5), &[t as i64, h as i64, hd as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let lse = MxArray::from_float32(&rng.vec(t * h, 4.0), &[t as i64, h as i64]).unwrap();
        let sink = MxArray::from_float32(&rng.vec(t * h, 2.0), &[t as i64, h as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let got_gs = inkling2_gate_sink(&o, &g_view, &lse, &sink).unwrap();
        let g_contig = g_view.reshape(&[t as i64, h as i64, hd as i64]).unwrap();
        let ref_gs = inkling2_gate_sink(&o, &g_contig, &lse, &sink).unwrap();
        assert_eq!(
            max_abs_diff(&got_gs.to_float32().unwrap(), &ref_gs.to_float32().unwrap()),
            0.0,
            "strided gate_sink must be bit-identical to contiguous"
        );
    }

    #[test]
    fn inkling2_sconv_k4_kv_prep_and_ragged_match_reference() {
        if !gpu_paged_available() {
            return;
        }
        use crate::models::inkling2::attention::l2_clip;
        use crate::nn::normalization::rms_norm_unscaled;
        let mut rng = Rng(0x7070);
        let (n_kv, hd) = (8usize, 128usize);
        let kv_dim = n_kv * hd;
        let qk_thresh = 22.627416997969522_f64;

        // Test N=1 and N=4 ragged (with variable lengths [1, 8, 3, 5]), both static and dynamic,
        // and strided K/V views from a packed [T, 8600] tensor!
        for cu_vec in [vec![0i32, 8], vec![0i32, 1, 9, 12, 17]] {
            let num_seqs = cu_vec.len() - 1;
            let total_t = *cu_vec.last().unwrap() as usize;
            let cu_arr = MxArray::from_int32(&cu_vec, &[cu_vec.len() as i64]).unwrap();

            let packed_cols = 6528 + 2 * kv_dim;
            let packed = MxArray::from_float32(
                &rng.vec(total_t * packed_cols, 3.0),
                &[total_t as i64, packed_cols as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let k_view = packed
                .slice(&[0, 6528], &[total_t as i64, (6528 + kv_dim) as i64])
                .unwrap();
            let v_view = packed
                .slice(
                    &[0, (6528 + kv_dim) as i64],
                    &[total_t as i64, packed_cols as i64],
                )
                .unwrap();

            let kw = MxArray::from_float32(&rng.vec(kv_dim * 4, 0.4), &[kv_dim as i64, 4]).unwrap();
            let vw = MxArray::from_float32(&rng.vec(kv_dim * 4, 0.4), &[kv_dim as i64, 4]).unwrap();
            let dk = MxArray::from_float32(
                &rng.vec(total_t * n_kv * 4, 0.3),
                &[total_t as i64, n_kv as i64, 4],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let dv = MxArray::from_float32(
                &rng.vec(total_t * n_kv * 4, 0.3),
                &[total_t as i64, n_kv as i64, 4],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

            let k_hists: Vec<MxArray> = (0..num_seqs)
                .map(|_| {
                    MxArray::from_float32(&rng.vec(3 * kv_dim, 2.0), &[3, kv_dim as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap()
                })
                .collect();
            let v_hists: Vec<MxArray> = (0..num_seqs)
                .map(|_| {
                    MxArray::from_float32(&rng.vec(3 * kv_dim, 2.0), &[3, kv_dim as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap()
                })
                .collect();
            let kh_refs: Vec<&MxArray> = k_hists.iter().collect();
            let vh_refs: Vec<&MxArray> = v_hists.iter().collect();

            for is_dyn in [false, true] {
                let (got_k, got_v, got_kh, got_vh) = inkling2_sconv_k4_kv_prep(
                    &k_view,
                    &v_view,
                    &kw,
                    &vw,
                    is_dyn.then_some(&dk),
                    is_dyn.then_some(&dv),
                    (num_seqs > 1).then_some(&cu_arr),
                    &kh_refs,
                    &vh_refs,
                    num_seqs,
                    false,
                    n_kv,
                    hd,
                    qk_thresh as f32,
                    1e-6,
                    1e-6,
                )
                .unwrap();

                // Reference per-sequence
                let mut ref_k_parts = Vec::new();
                let mut ref_v_parts = Vec::new();
                let mut ref_kh_parts = Vec::new();
                let mut ref_vh_parts = Vec::new();
                for s in 0..num_seqs {
                    let st = cu_vec[s] as i64;
                    let en = cu_vec[s + 1] as i64;
                    let ks = k_view.slice(&[st, 0], &[en, kv_dim as i64]).unwrap();
                    let vs = v_view.slice(&[st, 0], &[en, kv_dim as i64]).unwrap();
                    let mut kh = k_hists[s].clone();
                    let mut vh = v_hists[s].clone();
                    let (kc, vc) = if is_dyn {
                        let dks = dk.slice(&[st, 0, 0], &[en, n_kv as i64, 4]).unwrap();
                        let dvs = dv.slice(&[st, 0, 0], &[en, n_kv as i64, 4]).unwrap();
                        (
                            dynamic_short_conv(&ks, &kw, &dks, &mut kh).unwrap(),
                            dynamic_short_conv(&vs, &vw, &dvs, &mut vh).unwrap(),
                        )
                    } else {
                        (
                            static_short_conv(&ks, &kw, &mut kh).unwrap(),
                            static_short_conv(&vs, &vw, &mut vh).unwrap(),
                        )
                    };
                    let len = en - st;
                    let k3 = kc.reshape(&[len, n_kv as i64, hd as i64]).unwrap();
                    let v3 = vc.reshape(&[len, n_kv as i64, hd as i64]).unwrap();
                    ref_k_parts.push(l2_clip(&k3, None, qk_thresh, DType::BFloat16).unwrap());
                    ref_v_parts.push(
                        rms_norm_unscaled(&v3.astype(DType::Float32).unwrap(), 1e-6)
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap(),
                    );
                    ref_kh_parts.push(kh);
                    ref_vh_parts.push(vh);
                }
                let rk = MxArray::concatenate_many(ref_k_parts.iter().collect(), Some(0)).unwrap();
                let rv = MxArray::concatenate_many(ref_v_parts.iter().collect(), Some(0)).unwrap();
                let rkh = if num_seqs == 1 {
                    ref_kh_parts[0].clone()
                } else {
                    MxArray::stack(ref_kh_parts.iter().collect(), Some(0)).unwrap()
                };
                let rvh = if num_seqs == 1 {
                    ref_vh_parts[0].clone()
                } else {
                    MxArray::stack(ref_vh_parts.iter().collect(), Some(0)).unwrap()
                };
                assert!(
                    max_abs_diff(&got_k.to_float32().unwrap(), &rk.to_float32().unwrap()) <= 2e-2,
                    "kv_prep N={num_seqs} dyn={is_dyn} k mismatch"
                );
                assert!(
                    max_abs_diff(&got_v.to_float32().unwrap(), &rv.to_float32().unwrap()) <= 2e-2,
                    "kv_prep N={num_seqs} dyn={is_dyn} v mismatch"
                );
                assert_eq!(
                    max_abs_diff(&got_kh.to_float32().unwrap(), &rkh.to_float32().unwrap()),
                    0.0
                );
                assert_eq!(
                    max_abs_diff(&got_vh.to_float32().unwrap(), &rvh.to_float32().unwrap()),
                    0.0
                );
            }

            // Test sconv_k4_ragged with residual epilogue (res_a + res_b + conv_out)
            let c_post = 2304usize;
            let x_post = MxArray::from_float32(
                &rng.vec(total_t * c_post, 1.5),
                &[total_t as i64, c_post as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let w_post =
                MxArray::from_float32(&rng.vec(c_post * 4, 0.4), &[c_post as i64, 4]).unwrap();
            let res_a = MxArray::from_float32(
                &rng.vec(total_t * c_post, 1.5),
                &[total_t as i64, c_post as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let res_b = MxArray::from_float32(
                &rng.vec(total_t * c_post, 1.5),
                &[total_t as i64, c_post as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let p_hists: Vec<MxArray> = (0..num_seqs)
                .map(|_| {
                    MxArray::from_float32(&rng.vec(3 * c_post, 1.5), &[3, c_post as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap()
                })
                .collect();
            let ph_refs: Vec<&MxArray> = p_hists.iter().collect();
            let (got_y, got_h) = inkling2_sconv_k4_ragged(
                &x_post,
                &w_post,
                None,
                (num_seqs > 1).then_some(&cu_arr),
                Some(&res_a),
                Some(&res_b),
                &ph_refs,
                num_seqs,
                false,
            )
            .unwrap();

            let mut ref_y_parts = Vec::new();
            let mut ref_h_parts = Vec::new();
            for s in 0..num_seqs {
                let st = cu_vec[s] as i64;
                let en = cu_vec[s + 1] as i64;
                let xs = x_post.slice(&[st, 0], &[en, c_post as i64]).unwrap();
                let mut hs = p_hists[s].clone();
                let ys = static_short_conv(&xs, &w_post, &mut hs).unwrap();
                ref_y_parts.push(ys);
                ref_h_parts.push(hs);
            }
            let conv_ref =
                MxArray::concatenate_many(ref_y_parts.iter().collect(), Some(0)).unwrap();
            let ref_y = res_a
                .astype(DType::Float32)
                .unwrap()
                .add(&res_b.astype(DType::Float32).unwrap())
                .unwrap()
                .add(&conv_ref.astype(DType::Float32).unwrap())
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let ref_h = if num_seqs == 1 {
                ref_h_parts[0].clone()
            } else {
                MxArray::stack(ref_h_parts.iter().collect(), Some(0)).unwrap()
            };
            assert!(
                max_abs_diff(&got_y.to_float32().unwrap(), &ref_y.to_float32().unwrap()) <= 2e-2,
                "sconv_k4_ragged residual N={num_seqs} mismatch"
            );
            assert_eq!(
                max_abs_diff(&got_h.to_float32().unwrap(), &ref_h.to_float32().unwrap()),
                0.0
            );
        }
    }

    #[test]
    fn inkling2_block_attn_res_and_pair_rms_norm_match_reference() {
        if !gpu_paged_available() {
            return;
        }
        use crate::models::inkling2::attn_res::ATTN_RES_EPS;
        use crate::nn::normalization::rms_norm_unscaled;
        let mut rng = Rng(0x8080);
        let (t, d) = (6usize, 2304usize);

        let srcs: Vec<MxArray> = (0..5)
            .map(|_| {
                MxArray::from_float32(&rng.vec(t * d, 1.5), &[t as i64, d as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
            })
            .collect();
        let addend = MxArray::from_float32(&rng.vec(t * d, 1.0), &[t as i64, d as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let inv_sqrt_d = 1.0_f32 / (d as f32).sqrt();

        for (k, q, with_addend, with_norm) in [
            (1usize, 1usize, false, true),
            (5, 1, false, true),
            (4, 3, false, true),
            (2, 4, false, false),
            (3, 1, true, true),
            (3, 3, true, false),
        ] {
            let q_vals: Vec<f32> = rng
                .vec(q * d, 1.0)
                .into_iter()
                .map(|v| v * inv_sqrt_d)
                .collect();
            let queries = MxArray::from_float32(&q_vals, &[q as i64, d as i64]).unwrap();
            let nw = MxArray::from_float32(&rng.vec(q * d, 1.0), &[q as i64, d as i64]).unwrap();

            let src_refs: Vec<&MxArray> = srcs[..k].iter().collect();
            let out_dtype = if with_norm {
                DType::BFloat16
            } else {
                DType::Float32
            };
            let got = inkling2_block_attn_res(
                &src_refs,
                with_addend.then_some(&addend),
                &queries,
                with_norm.then_some(&nw),
                ATTN_RES_EPS,
                1e-6,
                q == 1,
                out_dtype,
            )
            .unwrap();

            // Reference
            let last_eff = if with_addend {
                srcs[k - 1]
                    .astype(DType::Float32)
                    .unwrap()
                    .add(&addend.astype(DType::Float32).unwrap())
                    .unwrap()
            } else {
                srcs[k - 1].clone()
            };
            let mut ref_srcs: Vec<&MxArray> = srcs[..k - 1].iter().collect();
            ref_srcs.push(&last_eff);
            // Exact CPU FP64 reference (MLX FP32 matmul on Apple10/M5 uses TF32 tensor ops with ~2e-3 error).
            let mut src_f64: Vec<Vec<f64>> = Vec::new();
            for s in &ref_srcs {
                src_f64.push(
                    s.to_float32()
                        .unwrap()
                        .iter()
                        .map(|&x| f64::from(x))
                        .collect(),
                );
            }
            let nw_f64: Vec<f64> = nw
                .to_float32()
                .unwrap()
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let mut cpu_ref = vec![0.0_f32; q * t * d];
            for tok in 0..t {
                let mut v_norm = Vec::with_capacity(k);
                for src in src_f64.iter().take(k) {
                    let row_s = &src[tok * d..(tok + 1) * d];
                    let ms: f64 = row_s.iter().map(|x| x * x).sum::<f64>() / (d as f64);
                    let ir = 1.0 / (ms + f64::from(ATTN_RES_EPS)).sqrt();
                    v_norm.push(row_s.iter().map(|&x| x * ir).collect::<Vec<f64>>());
                }
                for qi in 0..q {
                    let mut probs = vec![0.0_f64; k];
                    if k == 1 {
                        probs[0] = 1.0;
                    } else {
                        let mut sc = vec![0.0_f64; k];
                        let mut mx = f64::NEG_INFINITY;
                        for si in 0..k {
                            let dot: f64 = (0..d)
                                .map(|j| f64::from(q_vals[qi * d + j]) * v_norm[si][j])
                                .sum();
                            sc[si] = dot;
                            mx = mx.max(dot);
                        }
                        let exps: Vec<f64> = sc.iter().map(|&x| (x - mx).exp()).collect();
                        let den: f64 = exps.iter().sum();
                        for si in 0..k {
                            probs[si] = exps[si] / den;
                        }
                    }
                    let mut mix_row = vec![0.0_f64; d];
                    for j in 0..d {
                        let mut acc = 0.0_f64;
                        for si in 0..k {
                            acc += probs[si] * v_norm[si][j];
                        }
                        mix_row[j] = acc;
                    }
                    if with_norm {
                        let ms: f64 = mix_row.iter().map(|x| x * x).sum::<f64>() / (d as f64);
                        let ir = 1.0 / (ms + 1e-6_f64).sqrt();
                        for j in 0..d {
                            cpu_ref[(qi * t + tok) * d + j] =
                                (mix_row[j] * ir * nw_f64[qi * d + j]) as f32;
                        }
                    } else {
                        for j in 0..d {
                            cpu_ref[(qi * t + tok) * d + j] = mix_row[j] as f32;
                        }
                    }
                }
            }

            let got_v = got.to_float32().unwrap();
            let diff = max_abs_diff(&got_v, &cpu_ref);
            let tol = if with_norm { 2e-2 } else { 1e-5 };
            assert!(
                diff <= tol,
                "block_attn_res K={k} Q={q} add={with_addend} norm={with_norm} diff={diff} > {tol}"
            );
        }

        // Test inkling2_pair_rms_norm (S=1 and S=3 with broadcast dest + 3D strided loop_blend_rms_norm!)
        let dest_1 = MxArray::from_float32(&rng.vec(t * d, 1.5), &[t as i64, d as i64]).unwrap();
        let msgs_4 =
            MxArray::from_float32(&rng.vec(4 * t * d, 1.5), &[4, t as i64, d as i64]).unwrap();
        let msgs_3 = msgs_4.slice(&[0, 0, 0], &[3, t as i64, d as i64]).unwrap();
        let pair_3 =
            inkling2_pair_rms_norm(&dest_1, &msgs_3, ATTN_RES_EPS, DType::Float32).unwrap();
        let pair_3_bf16 =
            inkling2_pair_rms_norm(&dest_1, &msgs_3, ATTN_RES_EPS, DType::BFloat16).unwrap();
        let pair_bf16_diff = max_abs_diff(
            &pair_3_bf16.to_float32().unwrap(),
            &pair_3
                .astype(DType::BFloat16)
                .unwrap()
                .to_float32()
                .unwrap(),
        );
        assert!(
            pair_bf16_diff <= 1e-6,
            "pair_rms_norm_bf16 mismatch diff={pair_bf16_diff}"
        );

        // Test coalesced exact-FP32 inkling2_moe_router_proj across M=1, 4, 8, 32 against exact FP32 CPU dot
        // (Metal-only kernel; CUDA uses fused `moe_forward_cuda`).
        if crate::engine::persistence::compiled_forward_backend_available() {
            let w_vals = rng.vec(128 * 256, 0.4);
            let w_router = MxArray::from_float32(&w_vals, &[128, 256]).unwrap();
            for &m in &[1i64, 4, 8, 32] {
                let x_r = MxArray::from_float32(&rng.vec(m as usize * 256, 0.8), &[m, 256])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let got_r = inkling2_moe_router_proj(&x_r, &w_router).unwrap();
                let x_f32 = x_r.to_float32().unwrap();
                let mut ref_cpu = vec![0.0_f32; m as usize * 128];
                for r in 0..m as usize {
                    for e in 0..128 {
                        let mut sum = 0.0_f64;
                        for c in 0..256 {
                            sum += f64::from(x_f32[r * 256 + c]) * f64::from(w_vals[e * 256 + c]);
                        }
                        ref_cpu[r * 128 + e] = sum as f32;
                    }
                }
                let r_diff = max_abs_diff(&got_r.to_float32().unwrap(), &ref_cpu);
                assert!(r_diff <= 1e-4, "moe_router_proj M={m} diff={r_diff}");
            }
        }
        assert_eq!(
            pair_3.shape().unwrap().as_ref(),
            &[3, t as i64, (2 * d) as i64]
        );
        let dh_ref = rms_norm_unscaled(&dest_1, ATTN_RES_EPS).unwrap();
        for s in 0..3 {
            let ms = msgs_3
                .slice(&[s, 0, 0], &[s + 1, t as i64, d as i64])
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap();
            let mh_ref = rms_norm_unscaled(&ms, ATTN_RES_EPS).unwrap();
            let ref_p = MxArray::concatenate(&dh_ref, &mh_ref, -1).unwrap();
            let got_p = pair_3
                .slice(&[s, 0, 0], &[s + 1, t as i64, (2 * d) as i64])
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap();
            let diff = max_abs_diff(&got_p.to_float32().unwrap(), &ref_p.to_float32().unwrap());
            assert!(diff <= 1e-5, "pair_rms_norm S=3 stream={s} diff={diff}");
        }

        // Test 3D strided inkling2_loop_blend_rms_norm with gf_3 [3, T, 2D] sliced without copy!
        let gf_3 =
            MxArray::from_float32(&rng.vec(3 * t * 2 * d, 2.0), &[3, t as i64, (2 * d) as i64])
                .unwrap();
        let gain_3 = gf_3.slice(&[0, 0, 0], &[3, t as i64, d as i64]).unwrap();
        let forget_3 = gf_3
            .slice(&[0, 0, d as i64], &[3, t as i64, (2 * d) as i64])
            .unwrap();
        let w_3 = MxArray::from_float32(&rng.vec(3 * d, 1.0), &[3, d as i64]).unwrap();
        let got_blend_3 = inkling2_loop_blend_rms_norm(
            &dest_1,
            &msgs_3,
            &gain_3,
            &forget_3,
            &w_3,
            1e-6,
            DType::BFloat16,
        )
        .unwrap();
        assert_eq!(
            got_blend_3.shape().unwrap().as_ref(),
            &[3, t as i64, d as i64]
        );
        for s in 0..3 {
            let ms = msgs_3
                .slice(&[s, 0, 0], &[s + 1, t as i64, d as i64])
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap();
            let gs = gain_3
                .slice(&[s, 0, 0], &[s + 1, t as i64, d as i64])
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap();
            let fs = forget_3
                .slice(&[s, 0, 0], &[s + 1, t as i64, d as i64])
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap();
            let ws = w_3
                .slice(&[s, 0], &[s + 1, d as i64])
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap();
            let ref_s =
                inkling2_loop_blend_rms_norm(&dest_1, &ms, &gs, &fs, &ws, 1e-6, DType::BFloat16)
                    .unwrap();
            let got_s = got_blend_3
                .slice(&[s, 0, 0], &[s + 1, t as i64, d as i64])
                .unwrap()
                .squeeze(Some(&[0]))
                .unwrap();
            assert_eq!(
                max_abs_diff(&got_s.to_float32().unwrap(), &ref_s.to_float32().unwrap()),
                0.0,
                "3D strided loop_blend_rms_norm stream={s} must be bit-exact"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_moe_route_and_combine_match_reference_including_ties_and_sort() {
        if !metal_available() {
            return;
        }
        let mut rng = Rng(0x9090);
        let (t, e, k, d) = (10usize, 128usize, 8usize, 2304usize);
        let mut logits_v = rng.vec(t * e, 3.0);
        // Inject exact score ties on row 0 across different lanes (indices 5, 37, 69, 101)!
        for &idx in &[5usize, 37, 69, 101] {
            logits_v[idx] = 2.5;
        }
        let mut bias_v = rng.vec(e, 0.2);
        for &idx in &[5usize, 37, 69, 101] {
            bias_v[idx] = 0.5;
        }
        let down_scale_v: Vec<f32> = rng.vec(e, 0.5).into_iter().map(|v| v.abs() + 0.1).collect();

        let logits = MxArray::from_float32(&logits_v, &[t as i64, e as i64]).unwrap();
        let bias = MxArray::from_float32(&bias_v, &[e as i64]).unwrap();
        let down_scale = MxArray::from_float32(&down_scale_v, &[e as i64]).unwrap();

        let (got_idx, got_w) =
            inkling2_moe_route(&logits, Some(&bias), Some(&down_scale), k, 8.0).unwrap();
        assert_eq!(got_idx.dtype().unwrap(), DType::Int32);
        assert_eq!(got_w.dtype().unwrap(), DType::Float32);

        // Reference router
        let probs = Activations::sigmoid(&logits).unwrap();
        let sel = probs.add(&bias).unwrap();
        let ref_idx = sel
            .negative()
            .unwrap()
            .argsort(Some(-1))
            .unwrap()
            .slice_axis(1, 0, k as i64)
            .unwrap();
        let ps = probs.take_along_axis(&ref_idx, -1).unwrap();
        let den = ps
            .sum(Some(&[-1]), Some(true))
            .unwrap()
            .add_scalar(1e-20)
            .unwrap();
        let ds_g = down_scale.take(&ref_idx, 0).unwrap();
        let ref_w = ps
            .div(&den)
            .unwrap()
            .mul_scalar(8.0)
            .unwrap()
            .mul(&ds_g)
            .unwrap();

        assert_eq!(
            got_idx.to_int32().unwrap().as_ref(),
            ref_idx
                .astype(DType::Int32)
                .unwrap()
                .to_int32()
                .unwrap()
                .as_ref(),
            "moe_route indices & tie-break mismatch"
        );
        let dw = max_abs_diff(&got_w.to_float32().unwrap(), &ref_w.to_float32().unwrap());
        assert!(dw <= 1e-5, "moe_route weights max_diff={dw}");

        // Test moe_combine (both unsorted and sorted with uint32 inv_order)
        let down_unsorted =
            MxArray::from_float32(&rng.vec(t * k * d, 1.5), &[t as i64, k as i64, 1, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
        let ref_comb = down_unsorted
            .reshape(&[t as i64, k as i64, d as i64])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .mul(&got_w.expand_dims(-1).unwrap())
            .unwrap()
            .sum(Some(&[1]), Some(false))
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        let got_comb_unsorted =
            inkling2_moe_combine(&down_unsorted, &got_w, None, DType::BFloat16).unwrap();
        assert!(
            max_abs_diff(
                &got_comb_unsorted.to_float32().unwrap(),
                &ref_comb.to_float32().unwrap()
            ) <= 1e-2
        );

        let flat_idx = got_idx.reshape(&[-1]).unwrap();
        let order = flat_idx.argsort(Some(-1)).unwrap();
        let inv = order.argsort(Some(-1)).unwrap();
        let down_sorted = down_unsorted
            .reshape(&[(t * k) as i64, 1, d as i64])
            .unwrap()
            .take(&order, 0)
            .unwrap();
        let got_comb_sorted =
            inkling2_moe_combine(&down_sorted, &got_w, Some(&inv), DType::BFloat16).unwrap();
        assert_eq!(
            max_abs_diff(
                &got_comb_sorted.to_float32().unwrap(),
                &got_comb_unsorted.to_float32().unwrap()
            ),
            0.0,
            "sorted moe_combine must be bit-identical to unsorted"
        );
    }

    #[test]
    fn inkling2_lm_head_softcap_and_argmax_match_reference() {
        if !gpu_paged_available() {
            return;
        }
        let mut rng = Rng(0xa0a0);
        let (t, padded_v, unpadded_v) = (4usize, 4096usize, 4003usize);
        let mut lv = rng.vec(t * padded_v, 25.0);
        // Row 0: place a huge value in padded tail (must be ignored!) and a saturation tie at idx 50 & 3000!
        lv[unpadded_v + 5] = 999.0;
        lv[50] = 400.0;
        lv[3000] = 500.0; // both saturate 30*tanh(x/30) to 30.0f -> tie must pick smaller idx 50!
        let logits = MxArray::from_float32(&lv, &[t as i64, padded_v as i64]).unwrap();
        let bias = MxArray::from_float32(&rng.vec(padded_v, 5.0), &[1, padded_v as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // 1. Target lm_head mode (no bias)
        let got_sc = inkling2_lm_head_softcap(&logits, None, unpadded_v, 30.0, false).unwrap();
        let ref_sc = logits
            .slice(&[0, 0], &[t as i64, unpadded_v as i64])
            .unwrap()
            .mul_scalar(1.0 / 30.0)
            .unwrap()
            .tanh()
            .unwrap()
            .mul_scalar(30.0)
            .unwrap();
        assert!(max_abs_diff(&got_sc.to_float32().unwrap(), &ref_sc.to_float32().unwrap()) <= 1e-5);
        let got_am =
            inkling2_lm_head_softcap_argmax(&logits, None, unpadded_v, 30.0, false).unwrap();
        let ref_am = ref_sc
            .argmax(-1, Some(false))
            .unwrap()
            .astype(DType::Int32)
            .unwrap();
        assert_eq!(
            got_am.to_int32().unwrap().as_ref(),
            ref_am.to_int32().unwrap().as_ref()
        );
        assert_eq!(got_am.to_int32().unwrap()[0], 50);

        // 2. DSpark Markov mode (BF16 base + BF16 bias with BF16 round + softcap + argmax)
        let base_bf = logits.astype(DType::BFloat16).unwrap();
        let got_m_sc =
            inkling2_lm_head_softcap(&base_bf, Some(&bias), unpadded_v, 30.0, true).unwrap();
        let ref_m_sum = base_bf
            .astype(DType::Float32)
            .unwrap()
            .add(&bias.astype(DType::Float32).unwrap())
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .slice(&[0, 0], &[t as i64, unpadded_v as i64])
            .unwrap()
            .astype(DType::Float32)
            .unwrap();
        let ref_m_sc = ref_m_sum
            .mul_scalar(1.0 / 30.0)
            .unwrap()
            .tanh()
            .unwrap()
            .mul_scalar(30.0)
            .unwrap();
        assert!(
            max_abs_diff(
                &got_m_sc.to_float32().unwrap(),
                &ref_m_sc.to_float32().unwrap()
            ) <= 1e-5
        );
        let got_m_am =
            inkling2_lm_head_softcap_argmax(&base_bf, Some(&bias), unpadded_v, 30.0, true).unwrap();
        let ref_m_am = ref_m_sc
            .argmax(-1, Some(false))
            .unwrap()
            .astype(DType::Int32)
            .unwrap();
        assert_eq!(
            got_m_am.to_int32().unwrap().as_ref(),
            ref_m_am.to_int32().unwrap().as_ref()
        );
    }

    #[test]
    fn inkling2_stage2_kernels_handle_non_contiguous_inputs_without_clobber() {
        if !gpu_paged_available() {
            return;
        }
        let mut rng = Rng(0xc10b);

        // 1. sconv_k4_kv_prep with strided (non-contiguous) k_hist / v_hist views (the exact
        //    DSpark `StreamShortConvTape::commit_prefix` layout from fused `qrgkv`!).
        let (t, n_kv, hd) = (8usize, 8usize, 128usize);
        let kv_dim = n_kv * hd;
        let fused_cols = 8600usize;
        let big = MxArray::from_float32(
            &rng.vec(t * fused_cols, 1.0),
            &[t as i64, fused_cols as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let k_in = big
            .slice(&[0, 6552], &[t as i64, (6552 + kv_dim) as i64])
            .unwrap();
        let v_in = big
            .slice(&[0, 7576], &[t as i64, (7576 + kv_dim) as i64])
            .unwrap();
        // Non-contiguous `[3, kv_dim]` histories sliced directly out of `big` (row stride = 8600!)
        let kh_nc = big.slice(&[1, 6552], &[4, (6552 + kv_dim) as i64]).unwrap();
        let vh_nc = big.slice(&[2, 7576], &[5, (7576 + kv_dim) as i64]).unwrap();
        // Contiguous copies via reshape/astype roundtrip for reference
        let kh_c = MxArray::from_float32(&kh_nc.to_float32().unwrap(), &[3, kv_dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let vh_c = MxArray::from_float32(&vh_nc.to_float32().unwrap(), &[3, kv_dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let kw = MxArray::from_float32(&rng.vec(kv_dim * 4, 0.2), &[kv_dim as i64, 4]).unwrap();
        let vw = MxArray::from_float32(&rng.vec(kv_dim * 4, 0.2), &[kv_dim as i64, 4]).unwrap();
        let (k_got, v_got, kh_got, vh_got) = inkling2_sconv_k4_kv_prep(
            &k_in,
            &v_in,
            &kw,
            &vw,
            None,
            None,
            None,
            &[&kh_nc],
            &[&vh_nc],
            1,
            false,
            n_kv,
            hd,
            22.627417,
            1e-6,
            1e-6,
        )
        .unwrap();
        let (k_ref, v_ref, kh_ref, vh_ref) = inkling2_sconv_k4_kv_prep(
            &k_in,
            &v_in,
            &kw,
            &vw,
            None,
            None,
            None,
            &[&kh_c],
            &[&vh_c],
            1,
            false,
            n_kv,
            hd,
            22.627417,
            1e-6,
            1e-6,
        )
        .unwrap();
        assert_eq!(
            max_abs_diff(&k_got.to_float32().unwrap(), &k_ref.to_float32().unwrap()),
            0.0
        );
        assert_eq!(
            max_abs_diff(&v_got.to_float32().unwrap(), &v_ref.to_float32().unwrap()),
            0.0
        );
        assert_eq!(
            max_abs_diff(&kh_got.to_float32().unwrap(), &kh_ref.to_float32().unwrap()),
            0.0
        );
        assert_eq!(
            max_abs_diff(&vh_got.to_float32().unwrap(), &vh_ref.to_float32().unwrap()),
            0.0
        );

        // 2. block_attn_res with transposed (non-contiguous) queries & norm_weight
        let (rows, dim) = (4usize, 256usize);
        let s0 = MxArray::from_float32(&rng.vec(rows * dim, 1.0), &[rows as i64, dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let s1 = MxArray::from_float32(&rng.vec(rows * dim, 1.0), &[rows as i64, dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let q_t = MxArray::from_float32(&rng.vec(3 * dim, 0.1), &[dim as i64, 3]).unwrap();
        let q_nc = q_t.transpose(None).unwrap(); // [3, dim] non-contiguous!
        let q_c = MxArray::from_float32(&q_nc.to_float32().unwrap(), &[3, dim as i64]).unwrap();
        let nw_t = MxArray::from_float32(&rng.vec(3 * dim, 1.0), &[dim as i64, 3]).unwrap();
        let nw_nc = nw_t.transpose(None).unwrap();
        let nw_c = MxArray::from_float32(&nw_nc.to_float32().unwrap(), &[3, dim as i64]).unwrap();
        let out_nc = inkling2_block_attn_res(
            &[&s0, &s1],
            None,
            &q_nc,
            Some(&nw_nc),
            1e-6,
            1e-6,
            false,
            DType::BFloat16,
        )
        .unwrap();
        let out_c = inkling2_block_attn_res(
            &[&s0, &s1],
            None,
            &q_c,
            Some(&nw_c),
            1e-6,
            1e-6,
            false,
            DType::BFloat16,
        )
        .unwrap();
        assert_eq!(
            max_abs_diff(&out_nc.to_float32().unwrap(), &out_c.to_float32().unwrap()),
            0.0
        );

        // 3. sconv_k4_ragged with non-contiguous transposed history
        let h_t = MxArray::from_float32(&rng.vec(3 * dim, 1.0), &[dim as i64, 3])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let h_nc = h_t.transpose(None).unwrap();
        let h_c = MxArray::from_float32(&h_nc.to_float32().unwrap(), &[3, dim as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let w_s = MxArray::from_float32(&rng.vec(dim * 4, 0.2), &[dim as i64, 4]).unwrap();
        let (ry_nc, rh_nc) =
            inkling2_sconv_k4_ragged(&s0, &w_s, None, None, Some(&s1), None, &[&h_nc], 1, false)
                .unwrap();
        let (ry_c, rh_c) =
            inkling2_sconv_k4_ragged(&s0, &w_s, None, None, Some(&s1), None, &[&h_c], 1, false)
                .unwrap();
        assert_eq!(
            max_abs_diff(&ry_nc.to_float32().unwrap(), &ry_c.to_float32().unwrap()),
            0.0
        );
        assert_eq!(
            max_abs_diff(&rh_nc.to_float32().unwrap(), &rh_c.to_float32().unwrap()),
            0.0
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_markov_gate_matches_reference() {
        if !metal_available() {
            return;
        }
        use crate::models::inkling2::dspark::markov_gate;

        let mut rng = Rng(0x909);
        let rank = 256usize;
        for rows in [1usize, 4usize] {
            let rec = MxArray::from_float32(
                &rng.vec(rows * 3 * rank, 1.5),
                &[rows as i64, (3 * rank) as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let ctx = MxArray::from_float32(
                &rng.vec(rows * 3 * rank, 1.5),
                &[rows as i64, (3 * rank) as i64],
            )
            .unwrap();
            let state =
                MxArray::from_float32(&rng.vec(rows * rank, 1.0), &[rows as i64, rank as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();

            // Reference: `raw = f32(rec) + ctx` -> `markov_gate(&raw, &state, rank)`
            let raw = rec.astype(DType::Float32).unwrap().add(&ctx).unwrap();
            let (ref_state, ref_lat) = markov_gate(&raw, &state, rank as i64).unwrap();

            // Fused with ctx
            let (got_state, got_lat) = inkling2_markov_gate(&rec, Some(&ctx), &state).unwrap();
            assert_eq!(
                max_abs_diff(
                    &got_state.to_float32().unwrap(),
                    &ref_state.to_float32().unwrap()
                ),
                0.0,
                "markov_gate fused state mismatch (rows={rows})"
            );
            assert_eq!(
                max_abs_diff(
                    &got_lat.to_float32().unwrap(),
                    &ref_lat.to_float32().unwrap()
                ),
                0.0,
                "markov_gate fused latent mismatch (rows={rows})"
            );

            // Without ctx (pre-summed raw)
            let (got_state2, got_lat2) = inkling2_markov_gate(&raw, None, &state).unwrap();
            assert_eq!(
                max_abs_diff(
                    &got_state2.to_float32().unwrap(),
                    &ref_state.to_float32().unwrap()
                ),
                0.0,
                "markov_gate raw state mismatch (rows={rows})"
            );
            assert_eq!(
                max_abs_diff(
                    &got_lat2.to_float32().unwrap(),
                    &ref_lat.to_float32().unwrap()
                ),
                0.0,
                "markov_gate raw latent mismatch (rows={rows})"
            );

            // Non-contiguous strided ctx (slice from wider [rows, 2, 3*rank] tensor)
            let wide_ctx = MxArray::concatenate(&ctx, &ctx, -1).unwrap();
            let strided_ctx = wide_ctx
                .slice(&[0, 0], &[rows as i64, (3 * rank) as i64])
                .unwrap();
            let (got_state3, got_lat3) =
                inkling2_markov_gate(&rec, Some(&strided_ctx), &state).unwrap();
            assert_eq!(
                max_abs_diff(
                    &got_state3.to_float32().unwrap(),
                    &ref_state.to_float32().unwrap()
                ),
                0.0,
                "markov_gate strided ctx state mismatch (rows={rows})"
            );
            assert_eq!(
                max_abs_diff(
                    &got_lat3.to_float32().unwrap(),
                    &ref_lat.to_float32().unwrap()
                ),
                0.0,
                "markov_gate strided ctx latent mismatch (rows={rows})"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_grouped_moe_nvfp4_and_q8_match_reference() {
        if !metal_available() {
            return;
        }
        use crate::models::quantized_linear::{
            DEFAULT_QUANT_MODE, MXFP8_MODE, NVFP4_MODE, QuantizedSwitchLinear,
        };

        let mut rng = Rng(0x2026_0303);
        let e = 16usize;
        let top_k = 4usize;
        let d = 256usize;
        let inter = 128usize;
        let gate_cap = 4.0_f32;
        let up_cap = 25.0_f32;

        // Build NVFP4 weights (uint32 [E, N, K/8], uint8 scales [E, N, K/16], f32 outer [E])
        let nv_gu_w_f32 = MxArray::from_float32(
            &rng.vec(e * 2 * inter * d, 0.5),
            &[e as i64, (2 * inter) as i64, d as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let nv_dn_w_f32 = MxArray::from_float32(
            &rng.vec(e * d * inter, 0.5),
            &[e as i64, d as i64, inter as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();
        let quantize_tensor = |w: &MxArray,
                               group_size: i32,
                               bits: i32,
                               mode: &std::ffi::CStr|
         -> (MxArray, MxArray, Option<MxArray>) {
            let mut out_q = std::ptr::null_mut();
            let mut out_s = std::ptr::null_mut();
            let mut out_b = std::ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_quantize(
                    w.as_raw_ptr(),
                    group_size,
                    bits,
                    mode.as_ptr(),
                    &mut out_q,
                    &mut out_s,
                    &mut out_b,
                )
            };
            assert!(ok, "mlx_quantize failed for {mode:?}");
            let q = MxArray::from_handle(out_q, "q").unwrap();
            let s = MxArray::from_handle(out_s, "s").unwrap();
            let b = if out_b.is_null() {
                None
            } else {
                Some(MxArray::from_handle(out_b, "b").unwrap())
            };
            (q, s, b)
        };

        let (nv_gu_w, nv_gu_s, _) = quantize_tensor(&nv_gu_w_f32, 16, 4, c"nvfp4");
        let (nv_dn_w, nv_dn_s, _) = quantize_tensor(&nv_dn_w_f32, 16, 4, c"nvfp4");
        let nv_gu_outer_vals: Vec<f32> = (0..e).map(|i| 0.5 + 0.05 * i as f32).collect();
        let nv_gu_outer = MxArray::from_float32(&nv_gu_outer_vals, &[e as i64]).unwrap();
        let nv_gu_lin = QuantizedSwitchLinear::new(
            nv_gu_w.clone(),
            nv_gu_s.clone(),
            None,
            16,
            4,
            NVFP4_MODE.to_string(),
        )
        .with_outer_scale(nv_gu_outer.clone());
        let nv_dn_lin = QuantizedSwitchLinear::new(
            nv_dn_w.clone(),
            nv_dn_s.clone(),
            None,
            16,
            4,
            NVFP4_MODE.to_string(),
        );

        // Build Q8_0 affine weights (BF16 sidecars, matching Inkling-2-Mini blk.20..23)
        let (q8_gu_w, q8_gu_s, q8_gu_b_opt) = quantize_tensor(&nv_gu_w_f32, 32, 8, c"affine");
        let (q8_dn_w, q8_dn_s, q8_dn_b_opt) = quantize_tensor(&nv_dn_w_f32, 32, 8, c"affine");
        let q8_gu_s = q8_gu_s.astype(DType::BFloat16).unwrap();
        let q8_gu_b = q8_gu_b_opt.unwrap().astype(DType::BFloat16).unwrap();
        let q8_dn_s = q8_dn_s.astype(DType::BFloat16).unwrap();
        let q8_dn_b = q8_dn_b_opt.unwrap().astype(DType::BFloat16).unwrap();
        let q8_gu_lin = QuantizedSwitchLinear::new(
            q8_gu_w.clone(),
            q8_gu_s.clone(),
            Some(q8_gu_b.clone()),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let q8_dn_lin = QuantizedSwitchLinear::new(
            q8_dn_w.clone(),
            q8_dn_s.clone(),
            Some(q8_dn_b.clone()),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );

        // Build exact symmetric Q8_0 weights (native Float16 scales, biases == None,
        // matching compacted Inkling-2-Mini GGUF blk.20..23)
        let q8s_gu_s = q8_gu_s.astype(DType::Float16).unwrap();
        let q8s_dn_s = q8_dn_s.astype(DType::Float16).unwrap();
        let q8s_gu_b_ref = q8s_gu_s
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let q8s_dn_b_ref = q8s_dn_s
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let mut q8s_gu_lin = QuantizedSwitchLinear::new(
            q8_gu_w.clone(),
            q8s_gu_s.clone(),
            Some(q8s_gu_b_ref),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let mut q8s_dn_lin = QuantizedSwitchLinear::new(
            q8_dn_w.clone(),
            q8s_dn_s.clone(),
            Some(q8s_dn_b_ref),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(q8s_gu_lin.try_compact_symmetric_q8_f16().unwrap());
        assert!(q8s_dn_lin.try_compact_symmetric_q8_f16().unwrap());
        assert!(q8s_gu_lin.is_symmetric_q8() && q8s_gu_lin.get_biases().is_none());
        assert!(q8s_dn_lin.is_symmetric_q8() && q8s_dn_lin.get_biases().is_none());

        // Build MXFP8 weights (E4M3FN uint32 [E, N, K/4] + UE8M0 uint8 scales [E, N, K/32],
        // matching SafeTensors Inkling-2-Mini L20..23)
        let (mx_gu_w, mx_gu_s, _) = quantize_tensor(&nv_gu_w_f32, 32, 8, c"mxfp8");
        let (mx_dn_w, mx_dn_s, _) = quantize_tensor(&nv_dn_w_f32, 32, 8, c"mxfp8");
        let mx_gu_lin = QuantizedSwitchLinear::new(
            mx_gu_w.clone(),
            mx_gu_s.clone(),
            None,
            32,
            8,
            MXFP8_MODE.to_string(),
        );
        let mx_dn_lin = QuantizedSwitchLinear::new(
            mx_dn_w.clone(),
            mx_dn_s.clone(),
            None,
            32,
            8,
            MXFP8_MODE.to_string(),
        );

        for &rows in &[1usize, 4, 5, 6, 8, 16, 32, 64, 128] {
            if rows <= 32 {
                assert!(
                    inkling2_grouped_moe_available(rows),
                    "M={rows} grouped MoE must be available on both NAX and non-NAX Metal"
                );
            }
            if !inkling2_grouped_moe_available(rows) {
                continue;
            }
            let x = MxArray::from_float32(&rng.vec(rows * d, 0.8), &[rows as i64, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();

            // Construct valid distinct top_k expert IDs per token (with deliberate expert reuse across rows!)
            let mut idx_vec = Vec::with_capacity(rows * top_k);
            let mut gam_vec = Vec::with_capacity(rows * top_k);
            for r in 0..rows {
                // Force hot experts 0..4 to hit >4 rows when rows >= 8 (exercising NAX path)
                // AND sparse experts to hit 1..4 rows (exercising SIMD QMV path)!
                let base = if r % 3 == 0 { 0 } else { (r * 3) % (e - top_k) };
                for k in 0..top_k {
                    idx_vec.push((base + k) as i32);
                    gam_vec.push(0.25 + 0.1 * k as f32);
                }
            }
            let topk = MxArray::from_int32(&idx_vec, &[rows as i64, top_k as i64]).unwrap();
            let gamma = MxArray::from_float32(&gam_vec, &[rows as i64, top_k as i64]).unwrap();

            // Reference helper using MLX gather_qmm + inkling2_situ + inkling2_moe_combine
            let run_ref = |gu: &QuantizedSwitchLinear,
                           dn: &QuantizedSwitchLinear,
                           interleaved: bool|
             -> Vec<f32> {
                let x_4d = x.reshape(&[rows as i64, 1, 1, d as i64]).unwrap();
                let gu_out = gu.forward_without_outer_scale(&x_4d, &topk, false).unwrap();
                let outer_arg = gu.outer_scale().map(|s| (s, &topk));
                let act = inkling2_situ(&gu_out, outer_arg, gate_cap, up_cap, interleaved).unwrap();
                let dn_out = dn.forward_without_outer_scale(&act, &topk, false).unwrap();
                let comb = inkling2_moe_combine(&dn_out, &gamma, None, DType::BFloat16).unwrap();
                comb.to_float32().unwrap().as_ref().to_vec()
            };

            let err_stats = |a: &[f32], b: &[f32]| -> (f32, f32, f32) {
                let mut max_abs = 0.0_f32;
                let mut max_rel = 0.0_f32;
                let mut sum_sq = 0.0_f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    let abs_e = (x - y).abs();
                    let denom = x.abs().max(y.abs()).max(1.0_f32);
                    max_abs = max_abs.max(abs_e);
                    max_rel = max_rel.max(abs_e / denom);
                    sum_sq += f64::from(abs_e) * f64::from(abs_e);
                }
                let rmse = (sum_sq / a.len().max(1) as f64).sqrt() as f32;
                (max_abs, max_rel, rmse)
            };

            for &interleaved in &[false, true] {
                // 1. NVFP4 parity (split & interleaved)
                let ref_nv = run_ref(&nv_gu_lin, &nv_dn_lin, interleaved);
                let got_nv = inkling2_grouped_moe(
                    &x,
                    &topk,
                    &gamma,
                    &nv_gu_w,
                    &nv_gu_s,
                    Some(&nv_gu_outer),
                    &nv_dn_w,
                    &nv_dn_s,
                    None,
                    Inkling2MoeQuantMode::Nvfp4,
                    Inkling2MoeQuantMode::Nvfp4,
                    interleaved,
                    gate_cap,
                    up_cap,
                    true,
                )
                .unwrap()
                .to_float32()
                .unwrap();
                let (abs_nv, rel_nv, rmse_nv) = err_stats(got_nv.as_ref(), &ref_nv);
                eprintln!(
                    "  [grouped_moe NVFP4 il={interleaved} M={rows:3}] max_abs={abs_nv:.5}, max_rel={rel_nv:.5}, rmse={rmse_nv:.6}"
                );
                assert!(
                    rmse_nv <= 0.01 && rel_nv <= 0.05,
                    "NVFP4 grouped MoE mismatch at il={interleaved} M={rows}: max_abs={abs_nv}, max_rel={rel_nv}, rmse={rmse_nv}"
                );

                // 2. Q8_0 parity (split & interleaved)
                let ref_q8 = run_ref(&q8_gu_lin, &q8_dn_lin, interleaved);
                let got_q8 = inkling2_grouped_moe(
                    &x,
                    &topk,
                    &gamma,
                    &q8_gu_w,
                    &q8_gu_s,
                    Some(&q8_gu_b),
                    &q8_dn_w,
                    &q8_dn_s,
                    Some(&q8_dn_b),
                    Inkling2MoeQuantMode::Q8,
                    Inkling2MoeQuantMode::Q8,
                    interleaved,
                    gate_cap,
                    up_cap,
                    true,
                )
                .unwrap()
                .to_float32()
                .unwrap();
                let (abs_q8, rel_q8, rmse_q8) = err_stats(got_q8.as_ref(), &ref_q8);
                eprintln!(
                    "  [grouped_moe Q8_0  il={interleaved} M={rows:3}] max_abs={abs_q8:.5}, max_rel={rel_q8:.5}, rmse={rmse_q8:.6}"
                );
                assert!(
                    rmse_q8 <= 0.01 && rel_q8 <= 0.05,
                    "Q8_0 grouped MoE mismatch at il={interleaved} M={rows}: max_abs={abs_q8}, max_rel={rel_q8}, rmse={rmse_q8}"
                );

                // 2b. Q8_0 symmetric F16 scales (zero biases, split & interleaved)
                let ref_q8s = run_ref(&q8s_gu_lin, &q8s_dn_lin, interleaved);
                let got_q8s = inkling2_grouped_moe(
                    &x,
                    &topk,
                    &gamma,
                    &q8_gu_w,
                    &q8s_gu_s,
                    None,
                    &q8_dn_w,
                    &q8s_dn_s,
                    None,
                    Inkling2MoeQuantMode::Q8,
                    Inkling2MoeQuantMode::Q8,
                    interleaved,
                    gate_cap,
                    up_cap,
                    true,
                )
                .unwrap()
                .to_float32()
                .unwrap();
                let (abs_q8s, rel_q8s, rmse_q8s) = err_stats(got_q8s.as_ref(), &ref_q8s);
                eprintln!(
                    "  [grouped_moe Q8SYM il={interleaved} M={rows:3}] max_abs={abs_q8s:.5}, max_rel={rel_q8s:.5}, rmse={rmse_q8s:.6}"
                );
                assert!(
                    rmse_q8s <= 0.01 && rel_q8s <= 0.05,
                    "Q8_0 symmetric grouped MoE mismatch at il={interleaved} M={rows}: max_abs={abs_q8s}, max_rel={rel_q8s}, rmse={rmse_q8s}"
                );

                // 3. MXFP8 parity (split & interleaved, M <= 32)
                if rows <= 32 {
                    let ref_mx = run_ref(&mx_gu_lin, &mx_dn_lin, interleaved);
                    let got_mx = inkling2_grouped_moe(
                        &x,
                        &topk,
                        &gamma,
                        &mx_gu_w,
                        &mx_gu_s,
                        None,
                        &mx_dn_w,
                        &mx_dn_s,
                        None,
                        Inkling2MoeQuantMode::Mxfp8,
                        Inkling2MoeQuantMode::Mxfp8,
                        interleaved,
                        gate_cap,
                        up_cap,
                        true,
                    )
                    .unwrap()
                    .to_float32()
                    .unwrap();
                    let (abs_mx, rel_mx, rmse_mx) = err_stats(got_mx.as_ref(), &ref_mx);
                    eprintln!(
                        "  [grouped_moe MXFP8 il={interleaved} M={rows:3}] max_abs={abs_mx:.5}, max_rel={rel_mx:.5}, rmse={rmse_mx:.6}"
                    );
                    assert!(
                        rmse_mx <= 0.01 && rel_mx <= 0.05,
                        "MXFP8 grouped MoE mismatch at il={interleaved} M={rows}: max_abs={abs_mx}, max_rel={rel_mx}, rmse={rmse_mx}"
                    );
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_grouped_moe_fused_matches_unfused_bit_exact() {
        if !inkling2_grouped_moe_available(1) {
            return;
        }
        let mut rng = Rng(0xB0E5_F05E);
        let d = 128usize;
        let inter = 128usize;
        let e = 16usize;
        let top_k = 4usize;
        let gate_cap = 4.0_f32;
        let up_cap = 25.0_f32;
        let route_scale = 8.0_f32;

        let gu_w_f32 = MxArray::from_float32(
            &rng.vec(e * (2 * inter) * d, 0.3),
            &[e as i64, (2 * inter) as i64, d as i64],
        )
        .unwrap();
        let dn_w_f32 = MxArray::from_float32(
            &rng.vec(e * d * inter, 0.3),
            &[e as i64, d as i64, inter as i64],
        )
        .unwrap();

        let quantize_tensor = |w: &MxArray, gs: i32, bits: i32, mode: &std::ffi::CStr| {
            let mut out_q = std::ptr::null_mut();
            let mut out_s = std::ptr::null_mut();
            let mut out_b = std::ptr::null_mut();
            unsafe {
                mlx_sys::mlx_quantize(
                    w.as_raw_ptr(),
                    gs,
                    bits,
                    mode.as_ptr(),
                    &mut out_q,
                    &mut out_s,
                    &mut out_b,
                );
            }
            let q = MxArray::from_handle(out_q, "q").unwrap();
            let s = MxArray::from_handle(out_s, "s").unwrap();
            let b = if out_b.is_null() {
                None
            } else {
                Some(MxArray::from_handle(out_b, "b").unwrap())
            };
            (q, s, b)
        };

        let (nv_gu_w, nv_gu_s, _) = quantize_tensor(&gu_w_f32, 16, 4, c"nvfp4");
        let (nv_dn_w, nv_dn_s, _) = quantize_tensor(&dn_w_f32, 16, 4, c"nvfp4");
        let nv_gu_outer = MxArray::from_float32(
            &(0..e).map(|i| 0.5 + 0.05 * i as f32).collect::<Vec<_>>(),
            &[e as i64],
        )
        .unwrap();
        let nv_dn_outer = MxArray::from_float32(
            &(0..e).map(|i| 0.7 + 0.03 * i as f32).collect::<Vec<_>>(),
            &[e as i64],
        )
        .unwrap();

        let (q8_gu_w, q8_gu_s, q8_gu_b_opt) = quantize_tensor(&gu_w_f32, 32, 8, c"affine");
        let (q8_dn_w, q8_dn_s, q8_dn_b_opt) = quantize_tensor(&dn_w_f32, 32, 8, c"affine");
        let q8_gu_s = q8_gu_s.astype(DType::BFloat16).unwrap();
        let q8_gu_b = q8_gu_b_opt.unwrap().astype(DType::BFloat16).unwrap();
        let q8_dn_s = q8_dn_s.astype(DType::BFloat16).unwrap();
        let q8_dn_b = q8_dn_b_opt.unwrap().astype(DType::BFloat16).unwrap();

        let q8s_gu_s = q8_gu_s.astype(DType::Float16).unwrap();
        let q8s_dn_s = q8_dn_s.astype(DType::Float16).unwrap();

        let (mx_gu_w, mx_gu_s, _) = quantize_tensor(&gu_w_f32, 32, 8, c"mxfp8");
        let (mx_dn_w, mx_dn_s, _) = quantize_tensor(&dn_w_f32, 32, 8, c"mxfp8");

        let router_w = MxArray::from_float32(&rng.vec(e * d, 0.2), &[e as i64, d as i64]).unwrap();
        let router_bias = MxArray::from_float32(&rng.vec(e, 0.25), &[e as i64]).unwrap();
        let post_conv_w = MxArray::from_float32(&rng.vec(d * 4, 0.35), &[d as i64, 4]).unwrap();

        // Test (rows, cu_seqlens) covering M=1, M=4 (4x1 AR), M=5, M=6, M=8 (1x8 verify),
        // M=16 (4x4 verify), M=32 (4x8 verify)
        let cases: &[(usize, &[usize])] = &[
            (1, &[0, 1]),
            (4, &[0, 1, 2, 3, 4]),
            (5, &[0, 2, 5]),
            (6, &[0, 3, 6]),
            (8, &[0, 8]),
            (16, &[0, 4, 8, 12, 16]),
            (32, &[0, 8, 16, 24, 32]),
        ];

        for &(rows, cu) in cases {
            assert!(
                inkling2_grouped_moe_available(rows),
                "M={rows} fused MoE must be available on both NAX and non-NAX Metal"
            );
            let num_seqs = cu.len() - 1;
            let x = MxArray::from_float32(&rng.vec(rows * d, 0.8), &[rows as i64, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let logits = inkling2_moe_router_proj(&x, &router_w).unwrap();
            let res = MxArray::from_float32(&rng.vec(rows * d, 0.6), &[rows as i64, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let cu_i32: Vec<i32> = cu.iter().map(|&v| v as i32).collect();
            let cu_arr = MxArray::from_int32(&cu_i32, &[cu_i32.len() as i64]).unwrap();
            let hists: Vec<MxArray> = (0..num_seqs)
                .map(|_| {
                    MxArray::from_float32(&rng.vec(3 * d, 0.5), &[3, d as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap()
                })
                .collect();
            let h_refs: Vec<&MxArray> = hists.iter().collect();

            let full_modes = matches!(rows, 1 | 8 | 32);
            let modes: &[(Inkling2MoeQuantMode, bool)] = if full_modes {
                &[
                    (Inkling2MoeQuantMode::Nvfp4, false),
                    (Inkling2MoeQuantMode::Q8, false),
                    (Inkling2MoeQuantMode::Q8, true),
                    (Inkling2MoeQuantMode::Mxfp8, false),
                ]
            } else if rows == 4 {
                &[
                    (Inkling2MoeQuantMode::Nvfp4, false),
                    (Inkling2MoeQuantMode::Q8, true),
                    (Inkling2MoeQuantMode::Mxfp8, false),
                ]
            } else {
                &[(Inkling2MoeQuantMode::Q8, true)]
            };
            let interleaved_list: &[bool] = if full_modes { &[false, true] } else { &[false] };

            for &(quant_mode, sym_q8) in modes {
                let (gu_w, gu_s, gu_aux, dn_w, dn_s, dn_aux, dn_outer) = match (quant_mode, sym_q8)
                {
                    (Inkling2MoeQuantMode::Nvfp4, _) => (
                        &nv_gu_w,
                        &nv_gu_s,
                        Some(&nv_gu_outer),
                        &nv_dn_w,
                        &nv_dn_s,
                        None,
                        Some(&nv_dn_outer),
                    ),
                    (Inkling2MoeQuantMode::Q8, false) => (
                        &q8_gu_w,
                        &q8_gu_s,
                        Some(&q8_gu_b),
                        &q8_dn_w,
                        &q8_dn_s,
                        Some(&q8_dn_b),
                        None,
                    ),
                    (Inkling2MoeQuantMode::Q8, true) => {
                        (&q8_gu_w, &q8s_gu_s, None, &q8_dn_w, &q8s_dn_s, None, None)
                    }
                    (Inkling2MoeQuantMode::Mxfp8, _) => {
                        (&mx_gu_w, &mx_gu_s, None, &mx_dn_w, &mx_dn_s, None, None)
                    }
                    (Inkling2MoeQuantMode::Q5k, _) => unreachable!(),
                };

                for &interleaved in interleaved_list {
                    // Unfused reference: inkling2_moe_route -> inkling2_grouped_moe -> inkling2_sconv_k4_ragged
                    let (topk, gamma) = inkling2_moe_route(
                        &logits,
                        Some(&router_bias),
                        dn_outer,
                        top_k,
                        route_scale,
                    )
                    .unwrap();
                    let moe_ref = inkling2_grouped_moe(
                        &x,
                        &topk,
                        &gamma,
                        gu_w,
                        gu_s,
                        gu_aux,
                        dn_w,
                        dn_s,
                        dn_aux,
                        quant_mode,
                        quant_mode,
                        interleaved,
                        gate_cap,
                        up_cap,
                        true,
                    )
                    .unwrap();
                    let (y_ref, hist_ref) = inkling2_sconv_k4_ragged(
                        &moe_ref,
                        &post_conv_w,
                        None,
                        if num_seqs > 1 { Some(&cu_arr) } else { None },
                        Some(&res),
                        None,
                        &h_refs,
                        num_seqs,
                        false,
                    )
                    .unwrap();

                    let rw_tape_pairs: &[(bool, bool)] = if rows == 8
                        && matches!(quant_mode, Inkling2MoeQuantMode::Q8)
                        && sym_q8
                        && !interleaved
                    {
                        &[(false, false), (false, true), (true, false), (true, true)]
                    } else if rows == 4 {
                        &[(false, false), (true, false), (true, true)]
                    } else {
                        &[(false, false), (true, true)]
                    };
                    for &(router_is_weight, emit_tape) in rw_tape_pairs {
                        let router_in = if router_is_weight { &router_w } else { &logits };
                        let (y_got, hist_got, tape_got) = inkling2_grouped_moe_fused(
                            &x,
                            router_in,
                            Some(&router_bias),
                            dn_outer,
                            gu_w,
                            gu_s,
                            gu_aux,
                            dn_w,
                            dn_s,
                            dn_aux,
                            &post_conv_w,
                            Some(&res),
                            cu,
                            &h_refs,
                            num_seqs,
                            false,
                            top_k,
                            route_scale,
                            quant_mode,
                            quant_mode,
                            interleaved,
                            gate_cap,
                            up_cap,
                            true,
                            emit_tape,
                            router_is_weight,
                        )
                        .unwrap();

                        assert_eq!(
                            y_got.to_float32().unwrap().as_ref(),
                            y_ref.to_float32().unwrap().as_ref(),
                            "fused MoE y mismatch (mode={quant_mode:?}, sym_q8={sym_q8}, rw={router_is_weight}, il={interleaved}, rows={rows}, emit_tape={emit_tape})"
                        );
                        assert_eq!(
                            hist_got.to_float32().unwrap().as_ref(),
                            hist_ref.to_float32().unwrap().as_ref(),
                            "fused MoE hist mismatch (mode={quant_mode:?}, sym_q8={sym_q8}, rw={router_is_weight}, il={interleaved}, rows={rows}, emit_tape={emit_tape})"
                        );
                        if emit_tape {
                            let tape_arr = tape_got.expect("tape must be returned");
                            assert_eq!(
                                tape_arr.to_float32().unwrap().as_ref(),
                                moe_ref.to_float32().unwrap().as_ref(),
                                "fused MoE tape mismatch (mode={quant_mode:?}, sym_q8={sym_q8}, rw={router_is_weight}, il={interleaved}, rows={rows})"
                            );
                        } else {
                            assert!(tape_got.is_none());
                        }
                    }

                    // Batch-size invariance: row 0 of M>1 (seq 0) MUST match M=1 bit-for-bit!
                    if rows > 1 {
                        let x0 = x.slice(&[0, 0], &[1, d as i64]).unwrap();
                        let r0 = res.slice(&[0, 0], &[1, d as i64]).unwrap();
                        let (y0, _, _) = inkling2_grouped_moe_fused(
                            &x0,
                            &router_w,
                            Some(&router_bias),
                            dn_outer,
                            gu_w,
                            gu_s,
                            gu_aux,
                            dn_w,
                            dn_s,
                            dn_aux,
                            &post_conv_w,
                            Some(&r0),
                            &[0, 1],
                            &[&hists[0]],
                            1,
                            false,
                            top_k,
                            route_scale,
                            quant_mode,
                            quant_mode,
                            interleaved,
                            gate_cap,
                            up_cap,
                            true,
                            false,
                            true,
                        )
                        .unwrap();
                        assert_eq!(
                            &y_ref.to_float32().unwrap()[..d],
                            y0.to_float32().unwrap().as_ref(),
                            "batch-size invariance failed between M=1 and M={rows} (mode={quant_mode:?}, sym_q8={sym_q8}, il={interleaved})"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_loop_ctrl_down_and_up_blend_norm_match_exact_cpu_reference() {
        if !metal_available() {
            return;
        }
        use crate::models::inkling2::attn_res::{
            ATTN_RES_EPS, LoopController, LoopLayerControllers,
        };

        let mut rng = Rng(0x9191);
        let d = 2304usize;
        let rank = 64usize;
        let norm_eps = 1e-6_f32;

        // Exact FP64 CPU reference for one stream `[T, D]`.
        let cpu_loop_ctrl_stream = |dest: &[f32],
                                    msg: &[f32],
                                    down_w: &[f32],
                                    gf_w: &[f32],
                                    nw: &[f32],
                                    t: usize|
         -> (Vec<f32>, Vec<f32>) {
            let mut h_ref = vec![0.0_f32; t * rank];
            let mut out_ref = vec![0.0_f32; t * d];
            for row in 0..t {
                let d_row = &dest[row * d..(row + 1) * d];
                let m_row = &msg[row * d..(row + 1) * d];
                let sq_d: f64 = d_row.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                let sq_m: f64 = m_row.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                let inv_d = 1.0 / (sq_d / (d as f64) + f64::from(ATTN_RES_EPS)).sqrt();
                let inv_m = 1.0 / (sq_m / (d as f64) + f64::from(ATTN_RES_EPS)).sqrt();
                for r in 0..rank {
                    let wr = &down_w[r * 2 * d..(r + 1) * 2 * d];
                    let mut acc = 0.0_f64;
                    for j in 0..d {
                        acc += (f64::from(d_row[j]) * inv_d) * f64::from(wr[j]);
                        acc += (f64::from(m_row[j]) * inv_m) * f64::from(wr[d + j]);
                    }
                    h_ref[row * rank + r] = acc as f32;
                }
                let mut blended = vec![0.0_f64; d];
                let mut sum_sq = 0.0_f64;
                for j in 0..d {
                    let mut g_raw = 0.0_f64;
                    let mut f_raw = 0.0_f64;
                    for r in 0..rank {
                        let hv = f64::from(h_ref[row * rank + r]);
                        g_raw += hv * f64::from(gf_w[j * rank + r]);
                        f_raw += hv * f64::from(gf_w[(d + j) * rank + r]);
                    }
                    let g = g_raw.clamp(-20.0, 20.0).tanh();
                    let f = f_raw.clamp(-20.0, 20.0).tanh();
                    let b = (1.0 - f) * f64::from(d_row[j]) + g * f64::from(m_row[j]);
                    blended[j] = b;
                    sum_sq += b * b;
                }
                let inv_rms = 1.0 / (sum_sq / (d as f64) + f64::from(norm_eps)).sqrt();
                for j in 0..d {
                    out_ref[row * d + j] = (blended[j] * inv_rms * f64::from(nw[j])) as f32;
                }
            }
            (h_ref, out_ref)
        };

        // Test S=1 (MLP) across T in {1, 4, 8, 9, 32} and both F32 + BF16 outputs.
        let down_1_v = rng.vec(rank * 2 * d, 0.05);
        let gf_1_v = rng.vec(2 * d * rank, 0.05);
        let nw_1_v = rng.vec(d, 1.0);
        let down_1 = MxArray::from_float32(&down_1_v, &[rank as i64, (2 * d) as i64]).unwrap();
        let gf_1 = MxArray::from_float32(&gf_1_v, &[(2 * d) as i64, rank as i64]).unwrap();
        let nw_1 = MxArray::from_float32(&nw_1_v, &[d as i64]).unwrap();

        for &t in &[1usize, 4, 8, 9, 32] {
            let dest_v = rng.vec(t * d, 1.2);
            let msg_v = rng.vec(t * d, 1.2);
            let dest = MxArray::from_float32(&dest_v, &[t as i64, d as i64]).unwrap();
            let msg = MxArray::from_float32(&msg_v, &[t as i64, d as i64]).unwrap();

            let h_got = inkling2_loop_ctrl_down(&dest, &msg, &down_1, ATTN_RES_EPS).unwrap();
            assert_eq!(h_got.shape().unwrap().as_ref(), &[t as i64, rank as i64]);
            let y_f32 = inkling2_loop_ctrl_up_blend_norm(
                &h_got,
                &gf_1,
                &dest,
                &msg,
                &nw_1,
                norm_eps,
                DType::Float32,
            )
            .unwrap();
            let y_bf16 = inkling2_loop_ctrl_up_blend_norm(
                &h_got,
                &gf_1,
                &dest,
                &msg,
                &nw_1,
                norm_eps,
                DType::BFloat16,
            )
            .unwrap();

            let (h_ref, y_ref) =
                cpu_loop_ctrl_stream(&dest_v, &msg_v, &down_1_v, &gf_1_v, &nw_1_v, t);
            let h_diff = max_abs_diff(&h_got.to_float32().unwrap(), &h_ref);
            assert!(h_diff <= 1e-5, "loop_ctrl_down S=1 T={t} h_diff={h_diff}");
            let y_diff = max_abs_diff(&y_f32.to_float32().unwrap(), &y_ref);
            assert!(
                y_diff <= 1e-5,
                "loop_ctrl_up_blend_norm S=1 T={t} y_diff={y_diff}"
            );
            let y_bf16_v = y_bf16.to_float32().unwrap();
            let y_f32_to_bf16 = y_f32.astype(DType::BFloat16).unwrap().to_float32().unwrap();
            assert_eq!(
                y_bf16_v.as_ref(),
                y_f32_to_bf16.as_ref(),
                "loop_ctrl_up_blend_norm BF16 must be bit-exact vs F32->BF16 for T={t}"
            );

            // Bit-exact (0-ULP) batch-size invariance: row 0 of T>1 MUST match T=1 bit-for-bit!
            if t > 1 {
                let d0 = dest.slice(&[0, 0], &[1, d as i64]).unwrap();
                let m0 = msg.slice(&[0, 0], &[1, d as i64]).unwrap();
                let h0 = inkling2_loop_ctrl_down(&d0, &m0, &down_1, ATTN_RES_EPS).unwrap();
                let y0 = inkling2_loop_ctrl_up_blend_norm(
                    &h0,
                    &gf_1,
                    &d0,
                    &m0,
                    &nw_1,
                    norm_eps,
                    DType::Float32,
                )
                .unwrap();
                assert_eq!(
                    &h_got.to_float32().unwrap()[..rank],
                    h0.to_float32().unwrap().as_ref(),
                    "loop_ctrl_down row 0 must be bit-exact between T=1 and T={t}"
                );
                assert_eq!(
                    &y_f32.to_float32().unwrap()[..d],
                    y0.to_float32().unwrap().as_ref(),
                    "loop_ctrl_up_blend_norm row 0 must be bit-exact between T=1 and T={t}"
                );
            }
        }

        // Test S=3 (Q/K/V) with BOTH S_dest=1 broadcast (SWA) AND S_dest=3 (Global) + sliced msgs[0..3] from [4, T, D]!
        let down_3_v = rng.vec(3 * rank * 2 * d, 0.05);
        let gf_3_v = rng.vec(3 * 2 * d * rank, 0.05);
        let nw_1b_v = rng.vec(d, 1.0);
        let nw_3_v = rng.vec(3 * d, 1.0);
        let down_3 = MxArray::from_float32(&down_3_v, &[3, rank as i64, (2 * d) as i64]).unwrap();
        let gf_3 = MxArray::from_float32(&gf_3_v, &[3, (2 * d) as i64, rank as i64]).unwrap();
        let nw_1b = MxArray::from_float32(&nw_1b_v, &[d as i64]).unwrap();
        let nw_3 = MxArray::from_float32(&nw_3_v, &[3, d as i64]).unwrap();

        for &t in &[1usize, 8usize] {
            let msgs_4_v = rng.vec(4 * t * d, 1.2);
            let msgs_4 = MxArray::from_float32(&msgs_4_v, &[4, t as i64, d as i64]).unwrap();
            let msgs_3 = msgs_4.slice(&[0, 0, 0], &[3, t as i64, d as i64]).unwrap();

            // SWA: broadcast dest [T, D] and norm_weight [D]
            let dest_b_v = rng.vec(t * d, 1.2);
            let dest_b = MxArray::from_float32(&dest_b_v, &[t as i64, d as i64]).unwrap();
            let h_swa = inkling2_loop_ctrl_down(&dest_b, &msgs_3, &down_3, ATTN_RES_EPS).unwrap();
            let y_swa = inkling2_loop_ctrl_up_blend_norm(
                &h_swa,
                &gf_3,
                &dest_b,
                &msgs_3,
                &nw_1b,
                norm_eps,
                DType::Float32,
            )
            .unwrap();
            let h_swa_v = h_swa.to_float32().unwrap();
            let y_swa_v = y_swa.to_float32().unwrap();
            for s in 0..3 {
                let (hr, yr) = cpu_loop_ctrl_stream(
                    &dest_b_v,
                    &msgs_4_v[s * t * d..(s + 1) * t * d],
                    &down_3_v[s * rank * 2 * d..(s + 1) * rank * 2 * d],
                    &gf_3_v[s * rank * 2 * d..(s + 1) * rank * 2 * d],
                    &nw_1b_v,
                    t,
                );
                let hd = max_abs_diff(&h_swa_v[s * t * rank..(s + 1) * t * rank], &hr);
                let yd = max_abs_diff(&y_swa_v[s * t * d..(s + 1) * t * d], &yr);
                assert!(hd <= 1e-5, "SWA S=3 T={t} stream={s} h_diff={hd}");
                assert!(yd <= 1e-5, "SWA S=3 T={t} stream={s} y_diff={yd}");
            }

            // Global: 3-stream dest [3, T, D] and norm_weight [3, D]
            let dest_g_v = rng.vec(3 * t * d, 1.2);
            let dest_g = MxArray::from_float32(&dest_g_v, &[3, t as i64, d as i64]).unwrap();
            let h_glb = inkling2_loop_ctrl_down(&dest_g, &msgs_3, &down_3, ATTN_RES_EPS).unwrap();
            let y_glb = inkling2_loop_ctrl_up_blend_norm(
                &h_glb,
                &gf_3,
                &dest_g,
                &msgs_3,
                &nw_3,
                norm_eps,
                DType::Float32,
            )
            .unwrap();
            let h_glb_v = h_glb.to_float32().unwrap();
            let y_glb_v = y_glb.to_float32().unwrap();
            for s in 0..3 {
                let (hr, yr) = cpu_loop_ctrl_stream(
                    &dest_g_v[s * t * d..(s + 1) * t * d],
                    &msgs_4_v[s * t * d..(s + 1) * t * d],
                    &down_3_v[s * rank * 2 * d..(s + 1) * rank * 2 * d],
                    &gf_3_v[s * rank * 2 * d..(s + 1) * rank * 2 * d],
                    &nw_3_v[s * d..(s + 1) * d],
                    t,
                );
                let hd = max_abs_diff(&h_glb_v[s * t * rank..(s + 1) * t * rank], &hr);
                let yd = max_abs_diff(&y_glb_v[s * t * d..(s + 1) * t * d], &yr);
                assert!(hd <= 1e-5, "Global S=3 T={t} stream={s} h_diff={hd}");
                assert!(yd <= 1e-5, "Global S=3 T={t} stream={s} y_diff={yd}");
            }
        }

        // End-to-end LoopLayerControllers packing test (verifies LoopController::new + LoopLayerControllers::new layout)
        let make_ctrl = |rng: &mut Rng| {
            let dw =
                MxArray::from_float32(&rng.vec(rank * 2 * d, 0.05), &[rank as i64, (2 * d) as i64])
                    .unwrap();
            let gw =
                MxArray::from_float32(&rng.vec(d * rank, 0.05), &[d as i64, rank as i64]).unwrap();
            let fw =
                MxArray::from_float32(&rng.vec(d * rank, 0.05), &[d as i64, rank as i64]).unwrap();
            LoopController::new(dw, gw, fw).unwrap()
        };
        let msg_q = MxArray::from_float32(&rng.vec(4 * d, 0.05), &[4, d as i64]).unwrap();
        let ctrls = LoopLayerControllers::new(
            msg_q,
            make_ctrl(&mut rng),
            make_ctrl(&mut rng),
            make_ctrl(&mut rng),
            make_ctrl(&mut rng),
        )
        .unwrap();
        let t_e2e = 8usize;
        let dest_e2e =
            MxArray::from_float32(&rng.vec(t_e2e * d, 1.0), &[t_e2e as i64, d as i64]).unwrap();
        let msgs_e2e =
            MxArray::from_float32(&rng.vec(3 * t_e2e * d, 1.0), &[3, t_e2e as i64, d as i64])
                .unwrap();
        let (xq, xk, xv) = ctrls
            .forward_qkv_fused_rms_norm(&dest_e2e, &msgs_e2e, &nw_1b, norm_eps, DType::Float32)
            .unwrap();
        let ref_q = ctrls
            .q_ctrl
            .forward_fused_rms_norm_with_hats(
                &dest_e2e,
                &msgs_e2e
                    .slice(&[0, 0, 0], &[1, t_e2e as i64, d as i64])
                    .unwrap()
                    .squeeze(Some(&[0]))
                    .unwrap(),
                None,
                None,
                &nw_1b,
                norm_eps,
                DType::Float32,
            )
            .unwrap();
        let ref_k = ctrls
            .k_ctrl
            .forward_fused_rms_norm_with_hats(
                &dest_e2e,
                &msgs_e2e
                    .slice(&[1, 0, 0], &[2, t_e2e as i64, d as i64])
                    .unwrap()
                    .squeeze(Some(&[0]))
                    .unwrap(),
                None,
                None,
                &nw_1b,
                norm_eps,
                DType::Float32,
            )
            .unwrap();
        let ref_v = ctrls
            .v_ctrl
            .forward_fused_rms_norm_with_hats(
                &dest_e2e,
                &msgs_e2e
                    .slice(&[2, 0, 0], &[3, t_e2e as i64, d as i64])
                    .unwrap()
                    .squeeze(Some(&[0]))
                    .unwrap(),
                None,
                None,
                &nw_1b,
                norm_eps,
                DType::Float32,
            )
            .unwrap();
        // MLX FP32 matmul on M5 uses TF32 (~1e-3), so compare within 5e-3 for end-to-end layout check.
        assert!(max_abs_diff(&xq.to_float32().unwrap(), &ref_q.to_float32().unwrap()) <= 5e-3);
        assert!(max_abs_diff(&xk.to_float32().unwrap(), &ref_k.to_float32().unwrap()) <= 5e-3);
        assert!(max_abs_diff(&xv.to_float32().unwrap(), &ref_v.to_float32().unwrap()) <= 5e-3);

        // Native BF16 LoopController weight path (used by SafeTensors): verify BF16 weights produce
        // identical FP32 accumulation to casting BF16 weights -> FP32 (0-ULP bit-exact!) for S=1 and S=3.
        let down_1_bf16 = down_1.astype(DType::BFloat16).unwrap();
        let gf_1_bf16 = gf_1.astype(DType::BFloat16).unwrap();
        let down_1_f32_from_bf16 = down_1_bf16.astype(DType::Float32).unwrap();
        let gf_1_f32_from_bf16 = gf_1_bf16.astype(DType::Float32).unwrap();
        for &t in &[1usize, 4, 8, 16] {
            let dest = MxArray::from_float32(&rng.vec(t * d, 1.2), &[t as i64, d as i64]).unwrap();
            let msg = MxArray::from_float32(&rng.vec(t * d, 1.2), &[t as i64, d as i64]).unwrap();
            let h_bf16 = inkling2_loop_ctrl_down(&dest, &msg, &down_1_bf16, ATTN_RES_EPS).unwrap();
            let h_f32 =
                inkling2_loop_ctrl_down(&dest, &msg, &down_1_f32_from_bf16, ATTN_RES_EPS).unwrap();
            assert_eq!(
                h_bf16.to_float32().unwrap().as_ref(),
                h_f32.to_float32().unwrap().as_ref(),
                "BF16 loop_ctrl_down S=1 T={t} must match FP32-cast weights bit-for-bit"
            );
            let y_bf16_w = inkling2_loop_ctrl_up_blend_norm(
                &h_bf16,
                &gf_1_bf16,
                &dest,
                &msg,
                &nw_1,
                norm_eps,
                DType::BFloat16,
            )
            .unwrap();
            let y_f32_w = inkling2_loop_ctrl_up_blend_norm(
                &h_f32,
                &gf_1_f32_from_bf16,
                &dest,
                &msg,
                &nw_1,
                norm_eps,
                DType::BFloat16,
            )
            .unwrap();
            assert_eq!(
                y_bf16_w.to_float32().unwrap().as_ref(),
                y_f32_w.to_float32().unwrap().as_ref(),
                "BF16 loop_ctrl_up_blend_norm S=1 T={t} must match FP32-cast weights bit-for-bit"
            );
        }

        let down_3_bf16 = down_3.astype(DType::BFloat16).unwrap();
        let gf_3_bf16 = gf_3.astype(DType::BFloat16).unwrap();
        let down_3_f32_from_bf16 = down_3_bf16.astype(DType::Float32).unwrap();
        let gf_3_f32_from_bf16 = gf_3_bf16.astype(DType::Float32).unwrap();
        let dest_g8 = MxArray::from_float32(&rng.vec(3 * 8 * d, 1.0), &[3, 8, d as i64]).unwrap();
        let msgs_g8 = MxArray::from_float32(&rng.vec(3 * 8 * d, 1.0), &[3, 8, d as i64]).unwrap();
        let h3_bf16 =
            inkling2_loop_ctrl_down(&dest_g8, &msgs_g8, &down_3_bf16, ATTN_RES_EPS).unwrap();
        let h3_f32 =
            inkling2_loop_ctrl_down(&dest_g8, &msgs_g8, &down_3_f32_from_bf16, ATTN_RES_EPS)
                .unwrap();
        assert_eq!(
            h3_bf16.to_float32().unwrap().as_ref(),
            h3_f32.to_float32().unwrap().as_ref(),
            "BF16 loop_ctrl_down S=3 T=8 must match FP32-cast weights bit-for-bit"
        );
        let y3_bf16 = inkling2_loop_ctrl_up_blend_norm(
            &h3_bf16,
            &gf_3_bf16,
            &dest_g8,
            &msgs_g8,
            &nw_3,
            norm_eps,
            DType::Float32,
        )
        .unwrap();
        let y3_f32 = inkling2_loop_ctrl_up_blend_norm(
            &h3_f32,
            &gf_3_f32_from_bf16,
            &dest_g8,
            &msgs_g8,
            &nw_3,
            norm_eps,
            DType::Float32,
        )
        .unwrap();
        assert_eq!(
            y3_bf16.to_float32().unwrap().as_ref(),
            y3_f32.to_float32().unwrap().as_ref(),
            "BF16 loop_ctrl_up_blend_norm S=3 T=8 must match FP32-cast weights bit-for-bit"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_markov_fold_softcap_and_argmax_match_dequant_ref() {
        if !metal_available() {
            return;
        }
        let mut rng = Rng(0x2026_C0DE);
        let softcap = 30.0_f32;
        for &(batch, rank, vocab_unpadded, vocab_padded, sidecar_dt) in &[
            (1usize, 256usize, 4099usize, 4128usize, DType::BFloat16),
            (4usize, 256usize, 4099usize, 4128usize, DType::BFloat16),
            (5usize, 256usize, 517usize, 544usize, DType::Float16),
            (2usize, 64usize, 513usize, 544usize, DType::Float32),
            (2usize, 512usize, 513usize, 544usize, DType::BFloat16),
        ] {
            let lat_v = rng.vec(batch * rank, 0.75);
            let w_v = rng.vec(vocab_unpadded * rank, 0.35);
            let fb_v = rng.vec(vocab_unpadded, 0.5);
            let base_v = rng.vec(batch * vocab_padded, 1.5);

            let latent = MxArray::from_float32(&lat_v, &[batch as i64, rank as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let w_src = MxArray::from_float32(&w_v, &[vocab_unpadded as i64, rank as i64])
                .unwrap()
                .astype(sidecar_dt)
                .unwrap();

            let mut out_q = std::ptr::null_mut();
            let mut out_s = std::ptr::null_mut();
            let mut out_b = std::ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_quantize(
                    w_src.as_raw_ptr(),
                    32,
                    8,
                    c"affine".as_ptr(),
                    &mut out_q,
                    &mut out_s,
                    &mut out_b,
                )
            };
            assert!(ok, "mlx_quantize affine Q8_0 failed");
            let w_q = MxArray::from_handle(out_q, "q").unwrap();
            let scales = MxArray::from_handle(out_s, "s").unwrap();
            let biases = MxArray::from_handle(out_b, "b").unwrap();

            let fold_bias = MxArray::from_float32(&fb_v, &[1, vocab_unpadded as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            // Exercise a strided slice of a `[batch, 2, vocab_padded]` tensor (matching `propose_blocks_batched`).
            let base_logits_contig =
                MxArray::from_float32(&base_v, &[batch as i64, vocab_padded as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
            let base_logits = if batch > 1 {
                let zeros = MxArray::zeros(
                    &[batch as i64, 1, vocab_padded as i64],
                    Some(DType::BFloat16),
                )
                .unwrap();
                let stacked = MxArray::concatenate(
                    &zeros,
                    &base_logits_contig
                        .reshape(&[batch as i64, 1, vocab_padded as i64])
                        .unwrap(),
                    1,
                )
                .unwrap();
                stacked
                    .slice(&[0, 1, 0], &[batch as i64, 2, vocab_padded as i64])
                    .unwrap()
                    .squeeze(Some(&[1]))
                    .unwrap()
            } else {
                base_logits_contig
            };

            // Exact CPU FP32 reference matching the fused Q8_0 8-lane tree reduction + BF16 rounding path.
            let q_u32 = w_q.to_uint32().unwrap();
            let s_f32 = scales.astype(DType::Float32).unwrap().to_float32().unwrap();
            let b_f32 = biases.astype(DType::Float32).unwrap().to_float32().unwrap();
            let lat_f32 = latent.astype(DType::Float32).unwrap().to_float32().unwrap();
            let fb_f32 = fold_bias
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let base_f32 = base_logits
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let to_bf16 = |x: f32| -> f32 {
                let bits = x.to_bits();
                let lsb = (bits >> 16) & 1;
                let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
                f32::from_bits(rounded)
            };
            let bf16_ulp = |x: f32| -> f32 {
                let bits = x.abs().to_bits() & 0xffff_0000;
                let next = f32::from_bits(bits.wrapping_add(0x0001_0000));
                (next - f32::from_bits(bits)).max(1e-4)
            };
            let n_groups = rank / 32;
            let row_u32_stride = rank / 4;
            let mut ref_l = vec![0.0_f32; batch * vocab_unpadded];
            let mut ref_tol = vec![1e-4_f32; batch * vocab_unpadded];
            let mut ref_am = vec![0_i32; batch];
            for b in 0..batch {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_i = -1_i32;
                let lat_row = &lat_f32[b * rank..(b + 1) * rank];
                let base_row = &base_f32[b * vocab_padded..(b + 1) * vocab_padded];
                for v in 0..vocab_unpadded {
                    let mut lane_acc = [0.0_f32; 8];
                    for g in 0..n_groups {
                        let sc = s_f32[v * n_groups + g];
                        let bi = b_f32[v * n_groups + g];
                        let mut q_dot = 0.0_f32;
                        let mut s4 = [0.0_f32; 4];
                        for u in 0..8 {
                            let packed = q_u32[v * row_u32_stride + g * 8 + u];
                            let mut d4 = 0.0_f32;
                            for byte_i in 0..4 {
                                let q = ((packed >> (byte_i * 8)) & 0xff) as f32;
                                let x = lat_row[g * 32 + u * 4 + byte_i];
                                d4 += q * x;
                                s4[byte_i] += x;
                            }
                            q_dot += d4;
                        }
                        let x_sum = (s4[0] + s4[1]) + (s4[2] + s4[3]);
                        lane_acc[g & 7] += sc * q_dot + bi * x_sum;
                    }
                    // Match `simd_shuffle_down(4/2/1)` reduction order.
                    let l0 = (lane_acc[0] + lane_acc[4]) + (lane_acc[2] + lane_acc[6]);
                    let l1 = (lane_acc[1] + lane_acc[5]) + (lane_acc[3] + lane_acc[7]);
                    let dot_val = l0 + l1;
                    let dot_bf16 = to_bf16(dot_val);
                    let bias_v = to_bf16(dot_bf16 + fb_f32[v]);
                    let summed = to_bf16(base_row[v] + bias_v);
                    let val = softcap * (summed / softcap).tanh();
                    let idx = b * vocab_unpadded + v;
                    ref_l[idx] = val;
                    // If `dot_val` is within 1e-4 of a BF16 half-ULP midpoint, a 1-FP32-ULP
                    // difference in `dot(float4)` can flip `bfloat(dot_val)` by 1 BF16 ULP.
                    let half_ulp = 0.5 * bf16_ulp(dot_val);
                    if ((dot_val - dot_bf16).abs() - half_ulp).abs() <= 1e-4 {
                        ref_tol[idx] = (bf16_ulp(dot_val) + bf16_ulp(summed)).max(1e-3);
                    }
                    if best_i < 0 || val > best_v {
                        best_v = val;
                        best_i = v as i32;
                    }
                }
                ref_am[b] = best_i;
            }

            let got_logits = inkling2_markov_fold_softcap(
                &latent,
                &w_q,
                &scales,
                Some(&biases),
                &fold_bias,
                &base_logits,
                vocab_unpadded,
                softcap,
            )
            .unwrap();
            let got_argmax = inkling2_markov_fold_softcap_argmax(
                &latent,
                &w_q,
                &scales,
                Some(&biases),
                &fold_bias,
                &base_logits,
                vocab_unpadded,
                softcap,
            )
            .unwrap();

            let got_l = got_logits.to_float32().unwrap();
            assert_eq!(got_l.len(), ref_l.len());
            for (idx, (&g, (&r, &tol))) in got_l.iter().zip(ref_l.iter().zip(&ref_tol)).enumerate()
            {
                let d = (g - r).abs();
                assert!(
                    d <= tol,
                    "markov_fold_softcap (B={batch}, R={rank}, dt={sidecar_dt:?}) idx={idx} got={g} ref={r} diff={d} tol={tol}"
                );
            }
            // Also verify argmax matches `got_logits.argmax(-1)` bit-for-bit!
            let from_logits_am = got_logits
                .argmax(-1, Some(false))
                .unwrap()
                .to_int32()
                .unwrap();
            let got_am = got_argmax.to_int32().unwrap();
            assert_eq!(
                got_am.as_ref(),
                from_logits_am.as_ref(),
                "markov_fold_softcap_argmax != markov_fold_softcap.argmax (B={batch}, R={rank})"
            );
            assert_eq!(
                got_am.as_ref(),
                ref_am.as_slice(),
                "markov_fold_softcap_argmax != exact CPU Q8 reference argmax (B={batch}, R={rank})"
            );
        }

        // Exact smaller-index tie-break check when all logits are equal
        let batch = 2usize;
        let rank = 256usize;
        let vocab = 128usize;
        let latent = MxArray::zeros(&[batch as i64, rank as i64], Some(DType::BFloat16)).unwrap();
        let w_zero = MxArray::zeros(&[vocab as i64, rank as i64], Some(DType::BFloat16)).unwrap();
        let mut out_q = std::ptr::null_mut();
        let mut out_s = std::ptr::null_mut();
        let mut out_b = std::ptr::null_mut();
        assert!(unsafe {
            mlx_sys::mlx_quantize(
                w_zero.as_raw_ptr(),
                32,
                8,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            )
        });
        let w_q = MxArray::from_handle(out_q, "q").unwrap();
        let scales = MxArray::from_handle(out_s, "s").unwrap();
        let biases = MxArray::from_handle(out_b, "b").unwrap();
        let fold_bias = MxArray::zeros(&[1, vocab as i64], Some(DType::BFloat16)).unwrap();
        let mut base_vals = vec![1.0_f32; batch * vocab];
        base_vals[17] = 5.0;
        base_vals[91] = 5.0; // tie at 17 vs 91 -> must choose 17
        base_vals[vocab + 64] = 7.0;
        base_vals[vocab + 100] = 7.0; // tie at 64 vs 100 -> must choose 64
        let base_logits = MxArray::from_float32(&base_vals, &[batch as i64, vocab as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let tie_am = inkling2_markov_fold_softcap_argmax(
            &latent,
            &w_q,
            &scales,
            Some(&biases),
            &fold_bias,
            &base_logits,
            vocab,
            softcap,
        )
        .unwrap()
        .to_int32()
        .unwrap();
        assert_eq!(tie_am.as_ref(), &[17, 64]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_bf16_linear_and_lm_head_argmax_match_ref_and_batch_invariant() {
        if !metal_available() {
            return;
        }
        let mut rng = Rng(0xBF16_1234);
        let k = 2304usize;
        let n = 517usize;
        let out_cols = 509usize;
        let softcap = 30.0_f32;

        let w = MxArray::from_float32(&rng.vec(n * k, 0.25), &[n as i64, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let w_f32_t = w.astype(DType::Float32).unwrap().transpose(None).unwrap();

        let x_all = MxArray::from_float32(&rng.vec(32 * k, 0.6), &[32, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let x0 = x_all.slice(&[0, 0], &[1, k as i64]).unwrap();
        let y0 = inkling2_bf16_linear(&x0, &w).unwrap().to_float32().unwrap();
        let am0 = inkling2_bf16_lm_head_softcap_argmax(&x0, &w, out_cols, softcap)
            .unwrap()
            .to_int32()
            .unwrap();

        for &m in &[1usize, 2, 4, 5, 6, 7, 8, 16, 20, 32] {
            let x = x_all.slice(&[0, 0], &[m as i64, k as i64]).unwrap();
            let got = inkling2_bf16_linear(&x, &w).unwrap();
            let got_f32 = got.to_float32().unwrap();

            // 1. Accuracy vs FP32 matmul reference -> BF16
            let ref_bf16 = x
                .astype(DType::Float32)
                .unwrap()
                .matmul(&w_f32_t)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap()
                .to_float32()
                .unwrap();
            let diff = max_abs_diff(got_f32.as_ref(), ref_bf16.as_ref());
            assert!(
                diff <= 0.125,
                "bf16_linear M={m} max_abs_diff={diff} vs FP32->BF16 ref"
            );

            // 2. 0-ULP batch-size invariance: row 0 at M MUST match M=1 bit-for-bit!
            assert_eq!(
                &got_f32.as_ref()[..n],
                y0.as_ref(),
                "bf16_linear row 0 not 0-ULP invariant between M=1 and M={m}"
            );

            // 3. Fused BF16 lm_head + softcap + argmax MUST match `bf16_linear` -> `lm_head_softcap_argmax` bit-for-bit!
            let got_am = inkling2_bf16_lm_head_softcap_argmax(&x, &w, out_cols, softcap)
                .unwrap()
                .to_int32()
                .unwrap();
            let ref_am = inkling2_lm_head_softcap_argmax(&got, None, out_cols, softcap, false)
                .unwrap()
                .to_int32()
                .unwrap();
            assert_eq!(
                got_am.as_ref(),
                ref_am.as_ref(),
                "bf16_lm_head_softcap_argmax mismatch at M={m}"
            );
            assert_eq!(
                got_am[0], am0[0],
                "bf16_lm_head_softcap_argmax row 0 not invariant between M=1 and M={m}"
            );
        }

        // Also test K % 8 == 4 tail path (e.g. K = 260)
        let k_tail = 260usize;
        let wt = MxArray::from_float32(&rng.vec(64 * k_tail, 0.3), &[64, k_tail as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let xt = MxArray::from_float32(&rng.vec(8 * k_tail, 0.5), &[8, k_tail as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let yt1 = inkling2_bf16_linear(&xt.slice(&[0, 0], &[1, k_tail as i64]).unwrap(), &wt)
            .unwrap()
            .to_float32()
            .unwrap();
        let yt8 = inkling2_bf16_linear(&xt, &wt)
            .unwrap()
            .to_float32()
            .unwrap();
        assert_eq!(&yt8.as_ref()[..64], yt1.as_ref());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_q8_sym_kernels_match_mlx_ref_0ulp_and_batch_invariant() {
        if !metal_available() {
            return;
        }
        use crate::models::quantized_linear::{DEFAULT_QUANT_MODE, QuantizedLinear};

        let mut rng = Rng(0x5180_9A2B);
        let softcap = 30.0_f32;

        // Build exact symmetric Q8_0 weights (`w_u32` storing `q_u8 = (q_i8 as u8) ^ 0x80`,
        // native Float16 `scales`, `biases = scales * -128.0` in F16) covering BOTH
        // K = 2304 (72 groups, exact Inkling2 hidden dim) AND K = 96 (3 groups, non-multiple of 8).
        for &(k, n, out_cols, aux_n) in
            &[(2304usize, 517usize, 509usize, 24usize), (96, 67, 61, 32)]
        {
            let n_groups = k / 32;
            let row_u32 = k / 4;
            let mut w_seed = 0x5180_9A2Bu64 ^ (k as u64);
            let mut next_u8 = || -> u32 {
                w_seed = w_seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((w_seed >> 32) & 0xff) as u32
            };
            let mut w_u32 = vec![0u32; n * row_u32];
            for word in &mut w_u32 {
                // Exercise all 256 byte values 0..=255 including 0 (-128), 128 (0), 255 (+127).
                let b0 = next_u8();
                let b1 = next_u8();
                let b2 = next_u8();
                let b3 = next_u8();
                *word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            // Pin row 0 first 64 words to every exact byte value 0..=255 to prove 0-ULP coverage!
            for (idx, word) in w_u32.iter_mut().enumerate().take(64.min(row_u32)) {
                let base = (idx * 4) as u32;
                *word = base | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24);
            }
            let scales_f32_src = rng.vec(n * n_groups, 0.02);
            let scales_f16 = MxArray::from_float32(&scales_f32_src, &[n as i64, n_groups as i64])
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let biases_f16 = scales_f16
                .mul_scalar(-128.0)
                .unwrap()
                .astype(DType::Float16)
                .unwrap();
            let w_q8 = MxArray::from_uint32(&w_u32, &[n as i64, row_u32 as i64]).unwrap();

            // Verify QuantizedLinear symmetric Q8_0 compaction drops biases & retains exact FP32 dequant!
            let mut ql = QuantizedLinear::new(
                w_q8.clone(),
                scales_f16.clone(),
                Some(biases_f16.clone()),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            );
            assert!(ql.try_compact_symmetric_q8_f16().unwrap());
            assert!(ql.is_symmetric_q8());
            assert!(ql.get_biases().is_none());
            assert_eq!(ql.get_scales().dtype().unwrap(), DType::Float16);
            let deq_after = ql.dequantized_weight().unwrap().to_float32().unwrap();

            // Exact FP32 MLX dequant reference (using F32-cast F16 sidecars, matching MLX's
            // `promote_types(bf16, f16) -> f32` dequant arithmetic) proves `w ^ 0x80808080u`
            // is 0-ULP bit-exact to `int(u8) - 128` for EVERY byte 0..=255!
            let ql_f32_ref = QuantizedLinear::new(
                w_q8.clone(),
                scales_f16.astype(DType::Float32).unwrap(),
                Some(biases_f16.astype(DType::Float32).unwrap()),
                None,
                32,
                8,
                DEFAULT_QUANT_MODE.to_string(),
            );
            let deq_f32_ref = ql_f32_ref
                .dequantized_weight()
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(deq_after.as_ref(), deq_f32_ref.as_ref());
            let sc_vals = scales_f16
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            for r in 0..n.min(4) {
                for g in 0..n_groups {
                    let s = sc_vals[r * n_groups + g];
                    for u in 0..8 {
                        let word = w_u32[r * row_u32 + g * 8 + u];
                        let xor_word = word ^ 0x8080_8080u32;
                        for byte_i in 0..4 {
                            let q_u8 = ((word >> (byte_i * 8)) & 0xff) as i32;
                            let q_i8 = ((xor_word >> (byte_i * 8)) & 0xff) as i8;
                            assert_eq!(q_i8 as i32, q_u8 - 128);
                            let expected = s * (q_i8 as f32);
                            let got = deq_f32_ref[r * k + g * 32 + u * 4 + byte_i];
                            assert_eq!(
                                (got - expected).abs(),
                                0.0,
                                "0-ULP dequant mismatch at r={r} g={g} u={u} b={byte_i}"
                            );
                        }
                    }
                }
            }

            let w_aux = MxArray::from_float32(&rng.vec(aux_n * k, 0.2), &[aux_n as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let w_aux_f32_t = w_aux
                .astype(DType::Float32)
                .unwrap()
                .transpose(None)
                .unwrap();

            let x_all = MxArray::from_float32(&rng.vec(32 * k, 0.5), &[32, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let x0 = x_all.slice(&[0, 0], &[1, k as i64]).unwrap();
            let y0_bf16 = inkling2_q8_sym_matmul_bf16(&x0, &w_q8, &scales_f16, DType::BFloat16)
                .unwrap()
                .to_float32()
                .unwrap();
            let (ym0, ya0) = inkling2_q8_sym_matmul_bf16_with_aux(
                &x0,
                &w_q8,
                &scales_f16,
                &w_aux,
                DType::BFloat16,
            )
            .unwrap();
            let ym0_v = ym0.to_float32().unwrap();
            let ya0_v = ya0.to_float32().unwrap();
            assert_eq!(ym0_v.as_ref(), y0_bf16.as_ref());
            let lm0_am =
                inkling2_lm_head_q8_softcap_argmax(&x0, &w_q8, &scales_f16, out_cols, softcap)
                    .unwrap()
                    .to_int32()
                    .unwrap();

            for &m in &[1usize, 4, 8, 9, 16, 17, 32] {
                let x = x_all.slice(&[0, 0], &[m as i64, k as i64]).unwrap();
                let mlx_ref_f32 = ql.forward_keep_f32(&x).unwrap().to_float32().unwrap();

                // 1. `inkling2_q8_sym_matmul_bf16` (F32 & BF16) vs MLX `quantized_matmul` + 0-ULP M invariance!
                let got_f32 = inkling2_q8_sym_matmul_bf16(&x, &w_q8, &scales_f16, DType::Float32)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let diff_f32 = max_abs_diff(got_f32.as_ref(), mlx_ref_f32.as_ref());
                assert!(
                    diff_f32 <= 1e-4,
                    "q8_sym_matmul F32 K={k} M={m} max_abs_diff={diff_f32} vs MLX quantized_matmul"
                );
                let got_bf16 = inkling2_q8_sym_matmul_bf16(&x, &w_q8, &scales_f16, DType::BFloat16)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                assert_eq!(
                    &got_bf16.as_ref()[..n],
                    y0_bf16.as_ref(),
                    "q8_sym_matmul row 0 not 0-ULP invariant between M=1 and M={m} (K={k})"
                );

                // 2. Fused BF16 aux tail matches exact Q8 main + exact BF16 aux & 0-ULP M invariance!
                let (got_m, got_a) = inkling2_q8_sym_matmul_bf16_with_aux(
                    &x,
                    &w_q8,
                    &scales_f16,
                    &w_aux,
                    DType::BFloat16,
                )
                .unwrap();
                let got_m_v = got_m.to_float32().unwrap();
                let got_a_v = got_a.to_float32().unwrap();
                assert_eq!(got_m_v.as_ref(), got_bf16.as_ref());
                assert_eq!(
                    &got_a_v.as_ref()[..aux_n],
                    ya0_v.as_ref(),
                    "q8_sym_matmul aux row 0 not 0-ULP invariant between M=1 and M={m}"
                );
                let ref_aux = x
                    .astype(DType::Float32)
                    .unwrap()
                    .matmul(&w_aux_f32_t)
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
                    .to_float32()
                    .unwrap();
                let aux_diff = max_abs_diff(got_a_v.as_ref(), ref_aux.as_ref());
                assert!(
                    aux_diff <= 0.0625,
                    "q8_sym_matmul aux K={k} M={m} max_abs_diff={aux_diff}"
                );

                // 3. `inkling2_lm_head_q8_bf16` (BF16 & FP32+softcap) + `inkling2_lm_head_q8_softcap_argmax`!
                let lm_bf16 = inkling2_lm_head_q8_bf16(
                    &x,
                    &w_q8,
                    &scales_f16,
                    out_cols,
                    0.0,
                    DType::BFloat16,
                )
                .unwrap()
                .to_float32()
                .unwrap();
                for r in 0..m {
                    assert_eq!(
                        &lm_bf16.as_ref()[r * out_cols..(r + 1) * out_cols],
                        &got_bf16.as_ref()[r * n..r * n + out_cols],
                        "lm_head_q8_bf16 != q8_sym_matmul slice at K={k} M={m} r={r}"
                    );
                }
                let lm_sc_f32 = inkling2_lm_head_q8_bf16(
                    &x,
                    &w_q8,
                    &scales_f16,
                    out_cols,
                    softcap,
                    DType::Float32,
                )
                .unwrap();
                let ref_am = lm_sc_f32
                    .argmax(-1, Some(false))
                    .unwrap()
                    .to_int32()
                    .unwrap();
                let got_am =
                    inkling2_lm_head_q8_softcap_argmax(&x, &w_q8, &scales_f16, out_cols, softcap)
                        .unwrap()
                        .to_int32()
                        .unwrap();
                assert_eq!(
                    got_am.as_ref(),
                    ref_am.as_ref(),
                    "lm_head_q8_softcap_argmax mismatch at K={k} M={m}"
                );
                assert_eq!(
                    got_am[0], lm0_am[0],
                    "lm_head_q8_softcap_argmax row 0 not 0-ULP invariant between M=1 and M={m}"
                );
            }

            // Multi-M-tile NAX invariance (e.g. M=65 = 2 full 32-row tiles + 1-row tail,
            // covering cold-tier prefix tails M=38 vs M=672 with 0-ULP invariance!).
            if unsafe { mlx_sys::mlx_metal_is_nax_available() } {
                let x_big = MxArray::from_float32(&rng.vec(65 * k, 0.5), &[65, k as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let (m_big, a_big) = inkling2_q8_sym_matmul_bf16_with_aux(
                    &x_big,
                    &w_q8,
                    &scales_f16,
                    &w_aux,
                    DType::BFloat16,
                )
                .unwrap();
                let m_big_v = m_big.to_float32().unwrap();
                let a_big_v = a_big.to_float32().unwrap();
                let x_tail = x_big.slice(&[64, 0], &[65, k as i64]).unwrap();
                let (m_tail, a_tail) = inkling2_q8_sym_matmul_bf16_with_aux(
                    &x_tail,
                    &w_q8,
                    &scales_f16,
                    &w_aux,
                    DType::BFloat16,
                )
                .unwrap();
                assert_eq!(
                    &m_big_v.as_ref()[64 * n..65 * n],
                    m_tail.to_float32().unwrap().as_ref(),
                    "q8_sym_matmul NAX multi-tile tail row 64 not 0-ULP invariant (K={k})"
                );
                assert_eq!(
                    &a_big_v.as_ref()[64 * aux_n..65 * aux_n],
                    a_tail.to_float32().unwrap().as_ref(),
                    "q8_sym_matmul NAX aux multi-tile tail row 64 not 0-ULP invariant (K={k})"
                );
            }
        }

        // Wide-N (`N = 3104 > 3072`) 0-ULP invariance check covering the `nax_m8_n32` (`M <= 8`)
        // vs `nax_bf16` (`M > 8`) split (with fused BF16 aux tail).
        {
            let k = 128usize;
            let n = 3104usize;
            let aux_n = 24usize;
            let n_groups = k / 32;
            let row_u32 = k / 4;
            let mut w_u32 = vec![0u32; n * row_u32];
            for (idx, slot) in w_u32.iter_mut().enumerate() {
                let b0 = ((idx * 17 + 3) & 0xff) as u32;
                let b1 = ((idx * 31 + 7) & 0xff) as u32;
                let b2 = ((idx * 47 + 11) & 0xff) as u32;
                let b3 = ((idx * 61 + 19) & 0xff) as u32;
                *slot = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            let w_q8 = MxArray::from_uint32(&w_u32, &[n as i64, row_u32 as i64]).unwrap();
            let sc_f16 = MxArray::from_float32(
                &rng.vec(n * n_groups, 0.02)
                    .into_iter()
                    .map(|v| v.abs() + 0.002)
                    .collect::<Vec<_>>(),
                &[n as i64, n_groups as i64],
            )
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
            let w_aux = MxArray::from_float32(&rng.vec(aux_n * k, 0.2), &[aux_n as i64, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let x16 = MxArray::from_float32(&rng.vec(16 * k, 0.5), &[16, k as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let x1 = x16.slice(&[0, 0], &[1, k as i64]).unwrap();
            let x8 = x16.slice(&[0, 0], &[8, k as i64]).unwrap();
            let (m1, a1) =
                inkling2_q8_sym_matmul_bf16_with_aux(&x1, &w_q8, &sc_f16, &w_aux, DType::BFloat16)
                    .unwrap();
            let (m8, a8) =
                inkling2_q8_sym_matmul_bf16_with_aux(&x8, &w_q8, &sc_f16, &w_aux, DType::BFloat16)
                    .unwrap();
            let (m16, a16) =
                inkling2_q8_sym_matmul_bf16_with_aux(&x16, &w_q8, &sc_f16, &w_aux, DType::BFloat16)
                    .unwrap();
            let m1_v = m1.to_float32().unwrap();
            let a1_v = a1.to_float32().unwrap();
            let m8_v = m8.to_float32().unwrap();
            let a8_v = a8.to_float32().unwrap();
            let m16_v = m16.to_float32().unwrap();
            let a16_v = a16.to_float32().unwrap();
            assert_eq!(&m8_v.as_ref()[..n], m1_v.as_ref(), "wide-N M=8 vs M=1");
            assert_eq!(&m16_v.as_ref()[..n], m1_v.as_ref(), "wide-N M=16 vs M=1");
            assert_eq!(
                &a8_v.as_ref()[..aux_n],
                a1_v.as_ref(),
                "wide-N aux M=8 vs M=1"
            );
            assert_eq!(
                &a16_v.as_ref()[..aux_n],
                a1_v.as_ref(),
                "wide-N aux M=16 vs M=1"
            );
        }

        // Exact smaller-index tie-break check when all weights are zero (`q_u8 = 128` -> `q_i8 = 0`)
        let w_zero = MxArray::from_uint32(&vec![0x8080_8080u32; 128 * 8], &[128, 8]).unwrap();
        let sc_one = MxArray::from_float32(&vec![1.0f32; 128], &[128, 1])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let x_tie = MxArray::from_float32(&vec![1.0f32; 20 * 32], &[20, 32])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let am_tie = inkling2_lm_head_q8_softcap_argmax(&x_tie, &w_zero, &sc_one, 128, softcap)
            .unwrap()
            .to_int32()
            .unwrap();
        assert_eq!(am_tie.as_ref(), &[0i32; 20]);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_grouped_moe_fused_rejects_mismatched_history_slice() {
        let dummy = MxArray::zeros(&[1, 64], Some(DType::BFloat16)).unwrap();
        let dummy_u32 = MxArray::zeros(&[1, 1, 1], Some(DType::Uint32)).unwrap();
        let dummy_u8 = MxArray::zeros(&[1, 1, 1], Some(DType::Uint8)).unwrap();
        let dummy_post = MxArray::zeros(&[64, 4], Some(DType::BFloat16)).unwrap();
        let hist = MxArray::zeros(&[3, 64], Some(DType::BFloat16)).unwrap();

        // Empty history slice for num_seqs=1 (unpacked) -> Err (must never read past slice)
        let res_empty = inkling2_grouped_moe_fused(
            &dummy,
            &dummy,
            None,
            None,
            &dummy_u32,
            &dummy_u8,
            None,
            &dummy_u32,
            &dummy_u8,
            None,
            &dummy_post,
            None,
            &[0, 1],
            &[],
            1,
            false,
            1,
            1.0,
            Inkling2MoeQuantMode::Nvfp4,
            Inkling2MoeQuantMode::Nvfp4,
            false,
            0.0,
            0.0,
            false,
            false,
            false,
        );
        assert!(res_empty.is_err());

        // Short history slice (1 hist for num_seqs=3 unpacked) -> Err
        let res_short = inkling2_grouped_moe_fused(
            &dummy,
            &dummy,
            None,
            None,
            &dummy_u32,
            &dummy_u8,
            None,
            &dummy_u32,
            &dummy_u8,
            None,
            &dummy_post,
            None,
            &[0, 1, 2, 3],
            &[&hist],
            3,
            false,
            1,
            1.0,
            Inkling2MoeQuantMode::Nvfp4,
            Inkling2MoeQuantMode::Nvfp4,
            false,
            0.0,
            0.0,
            false,
            false,
            false,
        );
        assert!(res_short.is_err());

        // Empty history slice for packed_hist=true -> Err
        let res_packed_empty = inkling2_grouped_moe_fused(
            &dummy,
            &dummy,
            None,
            None,
            &dummy_u32,
            &dummy_u8,
            None,
            &dummy_u32,
            &dummy_u8,
            None,
            &dummy_post,
            None,
            &[0, 1, 2],
            &[],
            2,
            true,
            1,
            1.0,
            Inkling2MoeQuantMode::Nvfp4,
            Inkling2MoeQuantMode::Nvfp4,
            false,
            0.0,
            0.0,
            false,
            false,
            false,
        );
        assert!(res_packed_empty.is_err());

        // Excess history slice (2 hists for packed_hist=true) -> Err
        let res_packed_excess = inkling2_grouped_moe_fused(
            &dummy,
            &dummy,
            None,
            None,
            &dummy_u32,
            &dummy_u8,
            None,
            &dummy_u32,
            &dummy_u8,
            None,
            &dummy_post,
            None,
            &[0, 1, 2],
            &[&hist, &hist],
            2,
            true,
            1,
            1.0,
            Inkling2MoeQuantMode::Nvfp4,
            Inkling2MoeQuantMode::Nvfp4,
            false,
            0.0,
            0.0,
            false,
            false,
            false,
        );
        assert!(res_packed_excess.is_err());

        // Invalid ragged `cu_seqlens` (non-zero start, overlapping/non-increasing, OOB end,
        // short end, wrong length) must all be rejected before GPU dispatch.
        let x4 = MxArray::zeros(&[4, 64], Some(DType::BFloat16)).unwrap();
        let logits4 = MxArray::zeros(&[4, 2], Some(DType::Float32)).unwrap();
        for (bad_cu, n_seqs) in [
            (&[1usize, 4][..], 1usize), // non-zero start
            (&[0, 2, 2, 4][..], 3),     // zero-length sequence
            (&[0, 3, 2, 4][..], 3),     // overlapping / decreasing offsets
            (&[0, 2, 5][..], 2),        // end exceeds T=4 (would OOB on GPU)
            (&[0, 2, 3][..], 2),        // end < T=4
            (&[0, 4][..], 2),           // length != num_seqs + 1
            (&[0, 1, 2, 3, 4][..], 2),  // length != num_seqs + 1
        ] {
            let hists_vec: Vec<&MxArray> = vec![&hist; n_seqs];
            let res = inkling2_grouped_moe_fused(
                &x4,
                &logits4,
                None,
                None,
                &dummy_u32,
                &dummy_u8,
                None,
                &dummy_u32,
                &dummy_u8,
                None,
                &dummy_post,
                None,
                bad_cu,
                &hists_vec,
                n_seqs,
                false,
                1,
                1.0,
                Inkling2MoeQuantMode::Nvfp4,
                Inkling2MoeQuantMode::Nvfp4,
                false,
                0.0,
                0.0,
                false,
                false,
                false,
            );
            assert!(
                res.is_err(),
                "expected Err for invalid cu_seqlens={bad_cu:?} (num_seqs={n_seqs}, T=4)"
            );
        }
    }

    #[test]
    fn inkling2_sconv_k4_kv_prep_paged_matches_unfused_bit_exact() {
        if !gpu_paged_available() {
            return;
        }
        let mut rng = Rng(0x5C0B_9A6E_D123_4567);
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let kv_dim = num_kv_heads * head_dim;
        let num_blocks = 8usize;

        for &(kv_mode, block_size, is_dynamic) in &[
            (0u32, 32usize, false), // INT8-KTM Local static
            (0u32, 32usize, true),  // INT8-KTM Global dynamic
            (1u32, 16usize, false), // BF16 vLLM bs=16 Local static
            (1u32, 32usize, true),  // BF16 vLLM bs=32 Global dynamic
            (2u32, 32usize, false), // BF16 vt bs=32 Local static
        ] {
            for &(num_seqs, lens) in &[(1usize, &[5usize][..]), (4usize, &[3, 1, 4, 2][..])] {
                let total_t: usize = lens.iter().sum();
                // Strided k_in/v_in (simulating slices of `fused_qrgkv`)!
                let wide_stride = kv_dim * 2 + 64;
                let wide = MxArray::from_float32(
                    &rng.vec(total_t * wide_stride, 0.7),
                    &[total_t as i64, wide_stride as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let k_in = wide
                    .slice(&[0, 32], &[total_t as i64, 32 + kv_dim as i64])
                    .unwrap();
                let v_in = wide
                    .slice(
                        &[0, 32 + kv_dim as i64],
                        &[total_t as i64, 32 + 2 * kv_dim as i64],
                    )
                    .unwrap();
                let kw =
                    MxArray::from_float32(&rng.vec(kv_dim * 4, 0.5), &[kv_dim as i64, 4]).unwrap();
                let vw =
                    MxArray::from_float32(&rng.vec(kv_dim * 4, 0.5), &[kv_dim as i64, 4]).unwrap();
                let dyn_k = is_dynamic.then(|| {
                    MxArray::from_float32(
                        &rng.vec(total_t * num_kv_heads * 4, 0.3),
                        &[total_t as i64, num_kv_heads as i64, 4],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
                });
                let dyn_v = is_dynamic.then(|| {
                    MxArray::from_float32(
                        &rng.vec(total_t * num_kv_heads * 4, 0.3),
                        &[total_t as i64, num_kv_heads as i64, 4],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap()
                });
                let mut cu_vals = vec![0i32];
                for &l in lens {
                    cu_vals.push(cu_vals.last().copied().unwrap() + l as i32);
                }
                let cu_arr = (num_seqs > 1)
                    .then(|| MxArray::from_int32(&cu_vals, &[cu_vals.len() as i64]).unwrap());
                let k_hists: Vec<MxArray> = (0..num_seqs)
                    .map(|_| {
                        MxArray::from_float32(&rng.vec(3 * kv_dim, 0.4), &[3, kv_dim as i64])
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap()
                    })
                    .collect();
                let v_hists: Vec<MxArray> = (0..num_seqs)
                    .map(|_| {
                        MxArray::from_float32(&rng.vec(3 * kv_dim, 0.4), &[3, kv_dim as i64])
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap()
                    })
                    .collect();
                let kh_refs: Vec<&MxArray> = k_hists.iter().collect();
                let vh_refs: Vec<&MxArray> = v_hists.iter().collect();

                // Include one negative padding slot (-1) to verify skip behavior!
                let mut slots: Vec<i64> = (0..total_t).map(|i| (i * 3 + 5) as i64).collect();
                if total_t >= 3 {
                    slots[1] = -1;
                }
                let slot_mapping = MxArray::from_int64(&slots, &[total_t as i64]).unwrap();

                let make_pools = || -> (MxArray, MxArray, MxArray, MxArray) {
                    if kv_mode == 0 {
                        let kp = MxArray::zeros(
                            &[
                                num_blocks as i64,
                                num_kv_heads as i64,
                                block_size as i64,
                                head_dim as i64,
                            ],
                            Some(DType::Int8),
                        )
                        .unwrap();
                        let vp = MxArray::zeros(
                            &[
                                num_blocks as i64,
                                num_kv_heads as i64,
                                head_dim as i64,
                                block_size as i64,
                            ],
                            Some(DType::Int8),
                        )
                        .unwrap();
                        let ks = MxArray::zeros(
                            &[num_blocks as i64, num_kv_heads as i64, block_size as i64],
                            Some(DType::Float32),
                        )
                        .unwrap();
                        let vs = MxArray::zeros(
                            &[num_blocks as i64, num_kv_heads as i64, block_size as i64],
                            Some(DType::Float32),
                        )
                        .unwrap();
                        (kp, vp, ks, vs)
                    } else if kv_mode == 1 {
                        let kp = MxArray::zeros(
                            &[
                                num_blocks as i64,
                                num_kv_heads as i64,
                                (head_dim / 8) as i64,
                                block_size as i64,
                                8,
                            ],
                            Some(DType::BFloat16),
                        )
                        .unwrap();
                        let vp = MxArray::zeros(
                            &[
                                num_blocks as i64,
                                num_kv_heads as i64,
                                head_dim as i64,
                                block_size as i64,
                            ],
                            Some(DType::BFloat16),
                        )
                        .unwrap();
                        let ks = MxArray::ones(&[1], Some(DType::Float32)).unwrap();
                        let vs = MxArray::ones(&[1], Some(DType::Float32)).unwrap();
                        (kp, vp, ks, vs)
                    } else {
                        let kp = MxArray::zeros(
                            &[
                                num_blocks as i64,
                                num_kv_heads as i64,
                                block_size as i64,
                                head_dim as i64,
                            ],
                            Some(DType::BFloat16),
                        )
                        .unwrap();
                        let vp = MxArray::zeros(
                            &[
                                num_blocks as i64,
                                num_kv_heads as i64,
                                block_size as i64,
                                head_dim as i64,
                            ],
                            Some(DType::BFloat16),
                        )
                        .unwrap();
                        let ks = MxArray::ones(&[1], Some(DType::Float32)).unwrap();
                        let vs = MxArray::ones(&[1], Some(DType::Float32)).unwrap();
                        (kp, vp, ks, vs)
                    }
                };

                // Reference: separate `inkling2_sconv_k4_kv_prep` + `mlx_paged_kv_write_forward`
                let (ref_kp0, ref_vp0, ref_ks0, ref_vs0) = make_pools();
                let (ref_k, ref_v, ref_kh, ref_vh) = inkling2_sconv_k4_kv_prep(
                    &k_in,
                    &v_in,
                    &kw,
                    &vw,
                    dyn_k.as_ref(),
                    dyn_v.as_ref(),
                    cu_arr.as_ref(),
                    &kh_refs,
                    &vh_refs,
                    num_seqs,
                    false,
                    num_kv_heads,
                    head_dim,
                    22.627417,
                    1e-6,
                    1e-6,
                )
                .unwrap();
                let mut r_kp = std::ptr::null_mut();
                let mut r_vp = std::ptr::null_mut();
                let mut r_ks = std::ptr::null_mut();
                let mut r_vs = std::ptr::null_mut();
                let kv_dtype_u8 = if kv_mode == 0 {
                    Inkling2KvDtype::Int8 as u8
                } else {
                    Inkling2KvDtype::Bf16 as u8
                };
                let ok = unsafe {
                    mlx_sys::mlx_paged_kv_write_forward(
                        ref_kp0.as_raw_ptr(),
                        ref_vp0.as_raw_ptr(),
                        ref_k.as_raw_ptr(),
                        ref_v.as_raw_ptr(),
                        slot_mapping.as_raw_ptr(),
                        ref_ks0.as_raw_ptr(),
                        ref_vs0.as_raw_ptr(),
                        block_size as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        kv_dtype_u8,
                        kv_mode == 2,
                        &mut r_kp,
                        &mut r_vp,
                        &mut r_ks,
                        &mut r_vs,
                    )
                };
                assert!(ok, "reference mlx_paged_kv_write_forward failed");
                let ref_kp = MxArray::from_handle(r_kp, "ref_kp").unwrap();
                let ref_vp = MxArray::from_handle(r_vp, "ref_vp").unwrap();
                let ref_ks = MxArray::from_handle(r_ks, "ref_ks").unwrap();
                let ref_vs = MxArray::from_handle(r_vs, "ref_vs").unwrap();

                // Fused: single `inkling2_sconv_k4_kv_prep_paged`
                let (f_kp0, f_vp0, f_ks0, f_vs0) = make_pools();
                let (f_kp, f_vp, f_ks, f_vs, f_kh, f_vh) = inkling2_sconv_k4_kv_prep_paged(
                    &k_in,
                    &v_in,
                    &kw,
                    &vw,
                    dyn_k.as_ref(),
                    dyn_v.as_ref(),
                    cu_arr.as_ref(),
                    &kh_refs,
                    &vh_refs,
                    &f_kp0,
                    &f_vp0,
                    &f_ks0,
                    &f_vs0,
                    &slot_mapping,
                    num_seqs,
                    false,
                    num_kv_heads,
                    head_dim,
                    block_size,
                    kv_mode,
                    22.627417,
                    1e-6,
                    1e-6,
                )
                .unwrap();

                // Verify 0-ULP bit-exact equality on histories AND every pool/scale byte!
                assert_eq!(
                    f_kh.astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    ref_kh
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    "k_hist mismatch (kv_mode={kv_mode}, bs={block_size}, dyn={is_dynamic}, seqs={num_seqs})"
                );
                assert_eq!(
                    f_vh.astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    ref_vh
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    "v_hist mismatch (kv_mode={kv_mode}, bs={block_size}, dyn={is_dynamic}, seqs={num_seqs})"
                );
                assert_eq!(
                    f_kp.astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    ref_kp
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    "k_pool mismatch (kv_mode={kv_mode}, bs={block_size}, dyn={is_dynamic}, seqs={num_seqs})"
                );
                assert_eq!(
                    f_vp.astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    ref_vp
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    "v_pool mismatch (kv_mode={kv_mode}, bs={block_size}, dyn={is_dynamic}, seqs={num_seqs})"
                );
                if kv_mode == 0 {
                    assert_eq!(
                        f_ks.to_float32().unwrap().as_ref(),
                        ref_ks.to_float32().unwrap().as_ref(),
                        "k_scale mismatch"
                    );
                    assert_eq!(
                        f_vs.to_float32().unwrap().as_ref(),
                        ref_vs.to_float32().unwrap().as_ref(),
                        "v_scale mismatch"
                    );
                }
            }
        }
    }

    #[test]
    fn inkling2_paged_attention_fused_gate_sink_and_otf_rel_bias_parity() {
        if !gpu_paged_available() {
            return;
        }
        let mut rng = Rng(0xA77E_514C_BEEF_CAFE);
        let num_q_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let rel_extent = 1024usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        // Exercise BOTH V1 (ctx <= 512) and V2 (ctx > 512) on INT8-KTM and BF16 (bs=16, bs=32)!
        for &(kv_dtype, block_size, ctx_len, q_len) in &[
            (Inkling2KvDtype::Int8, 32usize, 128usize, 4usize),
            (Inkling2KvDtype::Int8, 32usize, 640usize, 8usize),
            (Inkling2KvDtype::Bf16, 16usize, 128usize, 4usize),
            (Inkling2KvDtype::Bf16, 32usize, 640usize, 4usize),
        ] {
            let needed_blocks = ctx_len.div_ceil(block_size);
            let num_blocks = needed_blocks + 2; // block 0 and last block are NaN sentinels
            let k_all = MxArray::from_float32(
                &rng.vec(ctx_len * num_kv_heads * head_dim, 0.35),
                &[ctx_len as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let v_all = MxArray::from_float32(
                &rng.vec(ctx_len * num_kv_heads * head_dim, 0.35),
                &[ctx_len as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let mut pool = build_pool(kv_dtype, block_size, num_kv_heads, head_dim, num_blocks);
            let slots: Vec<i64> = (0..ctx_len).map(|i| (block_size + i) as i64).collect();
            store_kv(
                &mut pool,
                &k_all,
                &v_all,
                &slots,
                block_size,
                num_kv_heads,
                head_dim,
                kv_dtype,
            );
            let (k_pool, v_pool, k_scale, v_scale) = (
                pool.k_pool.clone(),
                pool.v_pool.clone(),
                pool.k_scale.clone(),
                pool.v_scale.clone(),
            );

            let q = MxArray::from_float32(
                &rng.vec(q_len * num_q_heads * head_dim, 0.5),
                &[q_len as i64, num_q_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let r_for_rel = MxArray::from_float32(
                &rng.vec(q_len * num_q_heads * 16, 0.3),
                &[q_len as i64, num_q_heads as i64, 16],
            )
            .unwrap();
            let rel_bias_w =
                MxArray::from_float32(&rng.vec(rel_extent * 16, 0.2), &[rel_extent as i64, 16])
                    .unwrap();
            let rel_bias_t = rel_bias_w.transpose(None).unwrap();
            let rel_bias_precomp = r_for_rel.matmul(&rel_bias_t).unwrap();

            // Zero-copy strided gate & sink sliced from wider [T, q_dim + H + 64] BF16 buffer!
            let q_dim = num_q_heads * head_dim;
            let wide_cols = q_dim + num_q_heads + 64;
            // Wide [-12, +12] gate/sink range stresses sigmoid precision & catches `-ffast-math` reassociation!
            let wide = MxArray::from_float32(
                &rng.vec(q_len * wide_cols, 12.0),
                &[q_len as i64, wide_cols as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let gate_strided = wide
                .slice(&[0, 32], &[q_len as i64, (32 + q_dim) as i64])
                .unwrap();
            let sink_strided = wide
                .slice(
                    &[0, (32 + q_dim) as i64],
                    &[q_len as i64, (32 + q_dim + num_q_heads) as i64],
                )
                .unwrap();

            let bt_vals: Vec<i32> = (1..=(needed_blocks as i32)).collect();
            let bt_2d = MxArray::from_int32(&bt_vals, &[1, bt_vals.len() as i64]).unwrap();
            let seq_lens = MxArray::from_int32(&[ctx_len as i32], &[1]).unwrap();
            let cu_q = MxArray::from_int32(&[0, q_len as i32], &[2]).unwrap();

            // 1. Reference unfused: paged_attention (precomp rel_bias) + inkling2_gate_sink
            let (ref_o, ref_lse) = inkling2_paged_attention(
                &q,
                &k_pool,
                &v_pool,
                &bt_2d,
                &seq_lens,
                &cu_q,
                &k_scale,
                &v_scale,
                Some(&rel_bias_precomp),
                scale,
                0,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                kv_dtype,
                None,
            )
            .unwrap();
            let ref_y = inkling2_gate_sink(&ref_o, &gate_strided, &ref_lse, &sink_strided).unwrap();
            let ref_y_f32 = ref_y.astype(DType::Float32).unwrap().to_float32().unwrap();

            // 2. Fused gate_sink ONLY (with precomp rel_bias) -> MUST be 0-ULP BIT-EXACT!
            let (fused_gs_y, no_lse) = inkling2_paged_attention_ex(
                &q,
                &k_pool,
                &v_pool,
                &bt_2d,
                &seq_lens,
                &cu_q,
                &k_scale,
                &v_scale,
                Some(&rel_bias_precomp),
                None,
                Some((&gate_strided, &sink_strided)),
                false,
                scale,
                0,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                kv_dtype,
                None,
            )
            .unwrap();
            assert!(no_lse.is_none());
            let fused_gs_f32 = fused_gs_y
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            assert_eq!(
                fused_gs_f32.as_ref(),
                ref_y_f32.as_ref(),
                "fused gate_sink must be 0-ULP bit-exact (dtype={kv_dtype:?}, bs={block_size}, ctx={ctx_len})"
            );

            // 3. Fused gate_sink + on-the-fly `r_for_rel @ rel_bias_w^T` -> matches reference tightly!
            let (fused_both_y, _) = inkling2_paged_attention_ex(
                &q,
                &k_pool,
                &v_pool,
                &bt_2d,
                &seq_lens,
                &cu_q,
                &k_scale,
                &v_scale,
                Some(&r_for_rel),
                Some(&rel_bias_w),
                Some((&gate_strided, &sink_strided)),
                false,
                scale,
                0,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                kv_dtype,
                None,
            )
            .unwrap();
            let fused_both_f32 = fused_both_y
                .astype(DType::Float32)
                .unwrap()
                .to_float32()
                .unwrap();
            let diff = max_abs_diff(fused_both_f32.as_ref(), ref_y_f32.as_ref());
            assert!(
                diff <= 1e-2,
                "fused gate_sink + OTF rel_bias max_abs_diff={diff} (dtype={kv_dtype:?}, bs={block_size}, ctx={ctx_len})"
            );

            // 4. Also test MPP prefill kernel with fused gate_sink + OTF rel_bias when supported!
            if inkling2_paged_prefill_mpp_supported() {
                let bt_1d = MxArray::from_int32(&bt_vals, &[bt_vals.len() as i64]).unwrap();
                let ws_floats = mlx_paged_attn::prefill_plan::workspace_floats(
                    q_len as u32,
                    2,
                    num_q_heads as u32,
                    head_dim as u32,
                );
                let ws0 = MxArray::zeros(&[ws_floats as i64], Some(DType::Float32)).unwrap();
                let (pref_o, pref_lse, ws1) = inkling2_paged_prefill_attention(
                    &q,
                    &k_pool,
                    &v_pool,
                    &k_scale,
                    &v_scale,
                    &bt_1d,
                    &ws0,
                    Some(&rel_bias_precomp),
                    (ctx_len - q_len) as i32,
                    2,
                    32,
                    block_size as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    0,
                    rel_extent as i32,
                    kv_dtype,
                    false,
                    scale,
                )
                .unwrap();
                let pref_ref_y =
                    inkling2_gate_sink(&pref_o, &gate_strided, &pref_lse, &sink_strided)
                        .unwrap()
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap();

                let (pref_fused_gs, no_lse, ws2) = inkling2_paged_prefill_attention_ex(
                    &q,
                    &k_pool,
                    &v_pool,
                    &k_scale,
                    &v_scale,
                    &bt_1d,
                    &ws1,
                    Some(&rel_bias_precomp),
                    None,
                    Some((&gate_strided, &sink_strided)),
                    false,
                    (ctx_len - q_len) as i32,
                    2,
                    32,
                    block_size as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    0,
                    rel_extent as i32,
                    kv_dtype,
                    false,
                    scale,
                )
                .unwrap();
                assert!(no_lse.is_none());
                assert_eq!(
                    pref_fused_gs
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    pref_ref_y.as_ref(),
                    "MPP prefill fused gate_sink must be 0-ULP bit-exact (dtype={kv_dtype:?}, bs={block_size}, ctx={ctx_len})"
                );

                let (pref_fused_both, _, _) = inkling2_paged_prefill_attention_ex(
                    &q,
                    &k_pool,
                    &v_pool,
                    &k_scale,
                    &v_scale,
                    &bt_1d,
                    &ws2,
                    Some(&r_for_rel),
                    Some(&rel_bias_w),
                    Some((&gate_strided, &sink_strided)),
                    false,
                    (ctx_len - q_len) as i32,
                    2,
                    32,
                    block_size as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    0,
                    rel_extent as i32,
                    kv_dtype,
                    false,
                    scale,
                )
                .unwrap();
                let pref_diff = max_abs_diff(
                    pref_fused_both
                        .astype(DType::Float32)
                        .unwrap()
                        .to_float32()
                        .unwrap()
                        .as_ref(),
                    pref_ref_y.as_ref(),
                );
                assert!(
                    pref_diff <= 1e-2,
                    "MPP prefill fused gate_sink + OTF rel_bias max_abs_diff={pref_diff}"
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_inkling2_grouped_moe_repeated_expert_ids_over_32_routes() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        use crate::models::quantized_linear::{
            DEFAULT_QUANT_MODE, MXFP8_MODE, QuantizedSwitchLinear,
        };

        let mut rng = Rng(0x5EED_6464_u64);
        let rows = 32usize;
        let top_k = 2usize;
        let e = 8usize;
        let d = 128usize;
        let i_dim = 128usize;
        let n2 = 2 * i_dim;
        let gate_cap = 30.0_f32;
        let up_cap = 30.0_f32;

        let gu_f =
            MxArray::from_float32(&rng.vec(e * n2 * d, 0.25), &[e as i64, n2 as i64, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
        let dn_f = MxArray::from_float32(
            &rng.vec(e * d * i_dim, 0.25),
            &[e as i64, d as i64, i_dim as i64],
        )
        .unwrap()
        .astype(DType::BFloat16)
        .unwrap();

        let quantize_tensor = |w: &MxArray,
                               group_size: i32,
                               bits: i32,
                               mode: &std::ffi::CStr|
         -> (MxArray, MxArray, Option<MxArray>) {
            let mut out_q = std::ptr::null_mut();
            let mut out_s = std::ptr::null_mut();
            let mut out_b = std::ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_quantize(
                    w.as_raw_ptr(),
                    group_size,
                    bits,
                    mode.as_ptr(),
                    &mut out_q,
                    &mut out_s,
                    &mut out_b,
                )
            };
            assert!(ok, "mlx_quantize failed for {mode:?}");
            let q = MxArray::from_handle(out_q, "q").unwrap();
            let s = MxArray::from_handle(out_s, "s").unwrap();
            let b = if out_b.is_null() {
                None
            } else {
                Some(MxArray::from_handle(out_b, "b").unwrap())
            };
            (q, s, b)
        };

        let (q8_gu_w, q8_gu_s, _) = quantize_tensor(&gu_f, 32, 8, c"affine");
        let (q8_dn_w, q8_dn_s, _) = quantize_tensor(&dn_f, 32, 8, c"affine");
        let q8_gu_s_f16 = q8_gu_s.astype(DType::Float16).unwrap();
        let q8_dn_s_f16 = q8_dn_s.astype(DType::Float16).unwrap();
        let q8_gu_b_f16 = q8_gu_s_f16
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let q8_dn_b_f16 = q8_dn_s_f16
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let mut q8_gu_lin = QuantizedSwitchLinear::new(
            q8_gu_w.clone(),
            q8_gu_s_f16.clone(),
            Some(q8_gu_b_f16),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let mut q8_dn_lin = QuantizedSwitchLinear::new(
            q8_dn_w.clone(),
            q8_dn_s_f16.clone(),
            Some(q8_dn_b_f16),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(q8_gu_lin.try_compact_symmetric_q8_f16().unwrap());
        assert!(q8_dn_lin.try_compact_symmetric_q8_f16().unwrap());

        let (mx_gu_w, mx_gu_s, _) = quantize_tensor(&gu_f, 32, 8, c"mxfp8");
        let (mx_dn_w, mx_dn_s, _) = quantize_tensor(&dn_f, 32, 8, c"mxfp8");
        let mx_gu_lin = QuantizedSwitchLinear::new(
            mx_gu_w.clone(),
            mx_gu_s.clone(),
            None,
            32,
            8,
            MXFP8_MODE.to_string(),
        );
        let mx_dn_lin = QuantizedSwitchLinear::new(
            mx_dn_w.clone(),
            mx_dn_s.clone(),
            None,
            32,
            8,
            MXFP8_MODE.to_string(),
        );

        let x = MxArray::from_float32(&rng.vec(rows * d, 0.8), &[rows as i64, d as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

        // Repeated expert ID 0 on every route: expert 0 receives 64 > 32 routes in a 32-row batch!
        // Both NAX and non-NAX SIMD-only paths must place all 64 routes into the SIMD tile list
        // instead of dropping tiles into an unlaunched NAX list.
        let idx_vec = vec![0_i32; rows * top_k];
        let gam_vec: Vec<f32> = (0..rows * top_k)
            .map(|k| if k % 2 == 0 { 0.6 } else { 0.4 })
            .collect();
        let topk = MxArray::from_int32(&idx_vec, &[rows as i64, top_k as i64]).unwrap();
        let gamma = MxArray::from_float32(&gam_vec, &[rows as i64, top_k as i64]).unwrap();

        assert!(inkling2_grouped_moe_available(rows));

        let run_ref = |gu: &QuantizedSwitchLinear, dn: &QuantizedSwitchLinear| -> Vec<f32> {
            let x_4d = x.reshape(&[rows as i64, 1, 1, d as i64]).unwrap();
            let gu_out = gu.forward_without_outer_scale(&x_4d, &topk, false).unwrap();
            let act = inkling2_situ(&gu_out, None, gate_cap, up_cap, false).unwrap();
            let dn_out = dn.forward_without_outer_scale(&act, &topk, false).unwrap();
            let comb = inkling2_moe_combine(&dn_out, &gamma, None, DType::BFloat16).unwrap();
            comb.to_float32().unwrap().as_ref().to_vec()
        };

        let ref_q8 = run_ref(&q8_gu_lin, &q8_dn_lin);
        let got_q8 = inkling2_grouped_moe(
            &x,
            &topk,
            &gamma,
            &q8_gu_w,
            &q8_gu_s_f16,
            None,
            &q8_dn_w,
            &q8_dn_s_f16,
            None,
            Inkling2MoeQuantMode::Q8,
            Inkling2MoeQuantMode::Q8,
            false,
            gate_cap,
            up_cap,
            false,
        )
        .unwrap()
        .to_float32()
        .unwrap()
        .as_ref()
        .to_vec();
        let q8_diff = max_abs_diff(&got_q8, &ref_q8);
        assert!(
            q8_diff <= 0.15,
            "Q8 repeated-expert (>32 routes) max_abs_diff={q8_diff}"
        );

        let ref_mx = run_ref(&mx_gu_lin, &mx_dn_lin);
        let got_mx = inkling2_grouped_moe(
            &x,
            &topk,
            &gamma,
            &mx_gu_w,
            &mx_gu_s,
            None,
            &mx_dn_w,
            &mx_dn_s,
            None,
            Inkling2MoeQuantMode::Mxfp8,
            Inkling2MoeQuantMode::Mxfp8,
            false,
            gate_cap,
            up_cap,
            false,
        )
        .unwrap()
        .to_float32()
        .unwrap()
        .as_ref()
        .to_vec();
        let mx_diff = max_abs_diff(&got_mx, &ref_mx);
        assert!(
            mx_diff <= 0.15,
            "MXFP8 repeated-expert (>32 routes) max_abs_diff={mx_diff}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_grouped_moe_q5k_gate_up_q8_down_matches_reference() {
        if !inkling2_grouped_moe_available(1) {
            return;
        }
        use crate::models::quantized_linear::{DEFAULT_QUANT_MODE, QuantizedSwitchLinear};

        let mut rng = Rng(0x05CA_1E05);
        let d = 512usize; // 2 super-blocks of 256 (16 sub-blocks of 32)
        let inter = 128usize;
        let e = 16usize;
        let top_k = 4usize;
        let gate_cap = 4.0_f32;
        let up_cap = 25.0_f32;
        let route_scale = 8.0_f32;

        // Quantize realistic zero-centered weights (~Uniform[-0.15, 0.15]) into RowMajor Q5_K:
        //   gu_w: [E, 2*I, (D/32)*5] uint32 (5-bit codes packed LSB-first)
        //   gu_s: [E, 2*I, (D/32)*2] uint8  ((sc, m) pairs in 0..63)
        //   gu_b: [E, 2*I, (D/256)*2] float16 ((d, dmin) per 256-elem super-block)
        let n2 = 2 * inter;
        let n_groups = d / 32;
        let n_super = d / 256;
        let mut q5_w = vec![0u32; e * n2 * n_groups * 5];
        let mut q5_s = vec![0u8; e * n2 * n_groups * 2];
        let mut q5_b = vec![0.0_f32; e * n2 * n_super * 2];

        for row in 0..(e * n2) {
            for sb in 0..n_super {
                let d_val = 0.00015 + (rng.next_u64() % 10) as f32 * 0.00002;
                let dmin_val = d_val * 15.5;
                q5_b[(row * n_super + sb) * 2] = d_val;
                q5_b[(row * n_super + sb) * 2 + 1] = dmin_val;
                for u in 0..8usize {
                    let g = sb * 8 + u;
                    let sc = 10u8 + (rng.next_u64() % 45) as u8;
                    let m = sc; // zero-centered: d*sc*15.5 - dmin*m == 0
                    q5_s[(row * n_groups + g) * 2] = sc;
                    q5_s[(row * n_groups + g) * 2 + 1] = m;

                    let mut words = [0u32; 5];
                    for i in 0..32usize {
                        let code = (rng.next_u64() & 31) as u32;
                        let bit = i * 5;
                        let wi = bit / 32;
                        let bo = bit % 32;
                        words[wi] |= code << bo;
                        if bo + 5 > 32 {
                            words[wi + 1] |= code >> (32 - bo);
                        }
                    }
                    let base = (row * n_groups + g) * 5;
                    q5_w[base..base + 5].copy_from_slice(&words);
                }
            }
        }

        let gu_w =
            MxArray::from_uint32(&q5_w, &[e as i64, n2 as i64, (n_groups * 5) as i64]).unwrap();
        let gu_s =
            MxArray::from_uint8(&q5_s, &[e as i64, n2 as i64, (n_groups * 2) as i64]).unwrap();
        let gu_b = MxArray::from_float32(&q5_b, &[e as i64, n2 as i64, (n_super * 2) as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let q5k_gu_lin = QuantizedSwitchLinear::new(
            gu_w.clone(),
            gu_s.clone(),
            Some(gu_b.clone()),
            32,
            5,
            "q5k".to_string(),
        );

        // Quantize Q8_0 down_proj (both symmetric Float16 and affine BF16)
        let dn_w_f32 = MxArray::from_float32(
            &rng.vec(e * d * inter, 0.3),
            &[e as i64, d as i64, inter as i64],
        )
        .unwrap();
        let mut out_q = std::ptr::null_mut();
        let mut out_s = std::ptr::null_mut();
        let mut out_b = std::ptr::null_mut();
        unsafe {
            mlx_sys::mlx_quantize(
                dn_w_f32.as_raw_ptr(),
                32,
                8,
                c"affine".as_ptr(),
                &mut out_q,
                &mut out_s,
                &mut out_b,
            );
        }
        let dn_w = MxArray::from_handle(out_q, "dn_q").unwrap();
        let dn_s_bf16 = MxArray::from_handle(out_s, "dn_s")
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let dn_b_bf16 = MxArray::from_handle(out_b, "dn_b")
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let dn_s_f16 = dn_s_bf16.astype(DType::Float16).unwrap();
        let dn_b_sym = dn_s_f16
            .astype(DType::Float32)
            .unwrap()
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();

        let q8_dn_aff = QuantizedSwitchLinear::new(
            dn_w.clone(),
            dn_s_bf16.clone(),
            Some(dn_b_bf16.clone()),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        let mut q8_dn_sym = QuantizedSwitchLinear::new(
            dn_w.clone(),
            dn_s_f16.clone(),
            Some(dn_b_sym),
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(q8_dn_sym.try_compact_symmetric_q8_f16().unwrap());

        let router_w = MxArray::from_float32(&rng.vec(e * d, 0.2), &[e as i64, d as i64]).unwrap();
        let router_bias = MxArray::from_float32(&rng.vec(e, 0.25), &[e as i64]).unwrap();
        let post_conv_w = MxArray::from_float32(&rng.vec(d * 4, 0.35), &[d as i64, 4]).unwrap();

        let err_stats = |a: &[f32], b: &[f32]| -> (f32, f32, f32) {
            let mut max_abs = 0.0_f32;
            let mut max_rel = 0.0_f32;
            let mut sum_sq = 0.0_f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let abs_e = (x - y).abs();
                let denom = x.abs().max(y.abs()).max(1.0_f32);
                max_abs = max_abs.max(abs_e);
                max_rel = max_rel.max(abs_e / denom);
                sum_sq += f64::from(abs_e) * f64::from(abs_e);
            }
            let rmse = (sum_sq / a.len().max(1) as f64).sqrt() as f32;
            (max_abs, max_rel, rmse)
        };

        let cases: &[(usize, &[usize])] = &[
            (1, &[0, 1]),
            (4, &[0, 1, 2, 3, 4]),
            (8, &[0, 8]),
            (16, &[0, 4, 8, 12, 16]),
            (32, &[0, 8, 16, 24, 32]),
        ];

        for &(rows, cu) in cases {
            assert!(inkling2_grouped_moe_available(rows));
            let num_seqs = cu.len() - 1;
            let x = MxArray::from_float32(&rng.vec(rows * d, 0.7), &[rows as i64, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let logits = inkling2_moe_router_proj(&x, &router_w).unwrap();
            let (topk, gamma) =
                inkling2_moe_route(&logits, Some(&router_bias), None, top_k, route_scale).unwrap();
            let res = MxArray::from_float32(&rng.vec(rows * d, 0.5), &[rows as i64, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let cu_i32: Vec<i32> = cu.iter().map(|&v| v as i32).collect();
            let cu_arr = MxArray::from_int32(&cu_i32, &[cu_i32.len() as i64]).unwrap();
            let hists: Vec<MxArray> = (0..num_seqs)
                .map(|_| {
                    MxArray::from_float32(&rng.vec(3 * d, 0.4), &[3, d as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap()
                })
                .collect();
            let h_refs: Vec<&MxArray> = hists.iter().collect();

            for &sym_dn in &[true, false] {
                let (dn_lin, dn_s, dn_aux) = if sym_dn {
                    (&q8_dn_sym, &dn_s_f16, None)
                } else {
                    (&q8_dn_aff, &dn_s_bf16, Some(&dn_b_bf16))
                };

                for &interleaved in &[false, true] {
                    // 1. Exact FP32 Q5_K reference (matches llama.cpp / q5k_qmv_fast without BF16 weight staging)
                    //    + MLX K-quant Q5_K gather_qmm reference
                    let x_4d = x.reshape(&[rows as i64, 1, 1, d as i64]).unwrap();
                    let gu_out = q5k_gu_lin
                        .forward_without_outer_scale(&x_4d, &topk, false)
                        .unwrap();
                    let act = inkling2_situ(&gu_out, None, gate_cap, up_cap, interleaved).unwrap();
                    let dn_out = dn_lin
                        .forward_without_outer_scale(&act, &topk, false)
                        .unwrap();
                    let ref_moe =
                        inkling2_moe_combine(&dn_out, &gamma, None, DType::BFloat16).unwrap();

                    // Exact FP32 Q5_K gate_up -> BF16 -> inkling2_situ -> dn_lin -> combine
                    let x_f = x.to_float32().unwrap();
                    let topk_i = topk.to_int32().unwrap();
                    let mut exact_gu = vec![0.0_f32; rows * top_k * n2];
                    for r in 0..rows {
                        let xr = &x_f[r * d..(r + 1) * d];
                        for slot in 0..top_k {
                            let ex = topk_i[r * top_k + slot] as usize;
                            for col in 0..n2 {
                                let row_idx = ex * n2 + col;
                                let mut acc = 0.0_f32;
                                for sb in 0..n_super {
                                    let d_v =
                                        half::f16::from_f32(q5_b[(row_idx * n_super + sb) * 2])
                                            .to_f32();
                                    let dm_v =
                                        half::f16::from_f32(q5_b[(row_idx * n_super + sb) * 2 + 1])
                                            .to_f32();
                                    for u in 0..8 {
                                        let g = sb * 8 + u;
                                        let sc = q5_s[(row_idx * n_groups + g) * 2] as f32;
                                        let m = q5_s[(row_idx * n_groups + g) * 2 + 1] as f32;
                                        let s = d_v * sc;
                                        let b = -(dm_v * m);
                                        let base = (row_idx * n_groups + g) * 5;
                                        let w = &q5_w[base..base + 5];
                                        for i in 0..32 {
                                            let bit = i * 5;
                                            let wi = bit / 32;
                                            let bo = bit % 32;
                                            let mut code = (w[wi] >> bo) & 31;
                                            if bo + 5 > 32 {
                                                code |= (w[wi + 1] << (32 - bo)) & 31;
                                            }
                                            acc += (s * code as f32 + b) * xr[g * 32 + i];
                                        }
                                    }
                                }
                                exact_gu[(r * top_k + slot) * n2 + col] = acc;
                            }
                        }
                    }
                    let exact_gu_arr = MxArray::from_float32(
                        &exact_gu,
                        &[rows as i64, top_k as i64, 1, n2 as i64],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                    let exact_act =
                        inkling2_situ(&exact_gu_arr, None, gate_cap, up_cap, interleaved).unwrap();
                    let exact_dn = dn_lin
                        .forward_without_outer_scale(&exact_act, &topk, false)
                        .unwrap();
                    let exact_moe =
                        inkling2_moe_combine(&exact_dn, &gamma, None, DType::BFloat16).unwrap();

                    // 2. Grouped MoE (`Q5k` gate_up + `Q8` down) vs exact FP32 Q5_K & MLX K-quant reference
                    let got_moe = inkling2_grouped_moe(
                        &x,
                        &topk,
                        &gamma,
                        &gu_w,
                        &gu_s,
                        Some(&gu_b),
                        &dn_w,
                        dn_s,
                        dn_aux,
                        Inkling2MoeQuantMode::Q5k,
                        Inkling2MoeQuantMode::Q8,
                        interleaved,
                        gate_cap,
                        up_cap,
                        true,
                    )
                    .unwrap();
                    let got_v = got_moe.to_float32().unwrap();
                    let exact_v = exact_moe.to_float32().unwrap();
                    let ref_v = ref_moe.to_float32().unwrap();
                    let (ex_abs, ex_rel, ex_rmse) = err_stats(got_v.as_ref(), exact_v.as_ref());
                    let (mlx_abs, mlx_rel, mlx_rmse) = err_stats(got_v.as_ref(), ref_v.as_ref());
                    eprintln!(
                        "  [grouped_moe Q5K+Q8 sym={sym_dn} il={interleaved} M={rows:2}] vs_exact(abs={ex_abs:.5}, rel={ex_rel:.5}, rmse={ex_rmse:.6}) | vs_mlx_kq(abs={mlx_abs:.5}, rel={mlx_rel:.5}, rmse={mlx_rmse:.6})"
                    );
                    assert!(
                        ex_rmse <= 0.005 && ex_rel <= 0.02,
                        "Q5_K+Q8 grouped MoE vs exact FP32 mismatch (sym={sym_dn}, il={interleaved}, M={rows}): max_abs={ex_abs}, max_rel={ex_rel}, rmse={ex_rmse}"
                    );
                    // MLX K-quant gather_qmm stages Q5_K weights through BF16 (dequantize_to<bfloat16_t>),
                    // so it carries ~0.5% BF16 weight rounding noise (~0.03 RMSE at route_scale=8).
                    assert!(
                        mlx_rmse <= 0.05 && mlx_rel <= 0.25,
                        "Q5_K+Q8 grouped MoE vs MLX K-quant mismatch (sym={sym_dn}, il={interleaved}, M={rows}): max_abs={mlx_abs}, max_rel={mlx_rel}, rmse={mlx_rmse}"
                    );

                    // 3. Fused MoE (`Q5k` gate_up + `Q8` down) bit-exact vs unfused grouped MoE + sconv
                    let (y_ref, hist_ref) = inkling2_sconv_k4_ragged(
                        &got_moe,
                        &post_conv_w,
                        None,
                        if num_seqs > 1 { Some(&cu_arr) } else { None },
                        Some(&res),
                        None,
                        &h_refs,
                        num_seqs,
                        false,
                    )
                    .unwrap();
                    let (y_got, hist_got, tape_got) = inkling2_grouped_moe_fused(
                        &x,
                        &router_w,
                        Some(&router_bias),
                        None,
                        &gu_w,
                        &gu_s,
                        Some(&gu_b),
                        &dn_w,
                        dn_s,
                        dn_aux,
                        &post_conv_w,
                        Some(&res),
                        cu,
                        &h_refs,
                        num_seqs,
                        false,
                        top_k,
                        route_scale,
                        Inkling2MoeQuantMode::Q5k,
                        Inkling2MoeQuantMode::Q8,
                        interleaved,
                        gate_cap,
                        up_cap,
                        true,
                        true,
                        true,
                    )
                    .unwrap();
                    assert_eq!(
                        y_got.to_float32().unwrap().as_ref(),
                        y_ref.to_float32().unwrap().as_ref(),
                        "Q5_K+Q8 fused y mismatch (sym={sym_dn}, il={interleaved}, M={rows})"
                    );
                    assert_eq!(
                        hist_got.to_float32().unwrap().as_ref(),
                        hist_ref.to_float32().unwrap().as_ref(),
                        "Q5_K+Q8 fused hist mismatch (sym={sym_dn}, il={interleaved}, M={rows})"
                    );
                    assert_eq!(
                        tape_got.unwrap().to_float32().unwrap().as_ref(),
                        got_moe.to_float32().unwrap().as_ref(),
                        "Q5_K+Q8 fused tape mismatch (sym={sym_dn}, il={interleaved}, M={rows})"
                    );

                    // 4. M=1 vs M>1 batch-size bit-exact invariance!
                    if rows > 1 {
                        let x0 = x.slice(&[0, 0], &[1, d as i64]).unwrap();
                        let r0 = res.slice(&[0, 0], &[1, d as i64]).unwrap();
                        let (y0, _, _) = inkling2_grouped_moe_fused(
                            &x0,
                            &router_w,
                            Some(&router_bias),
                            None,
                            &gu_w,
                            &gu_s,
                            Some(&gu_b),
                            &dn_w,
                            dn_s,
                            dn_aux,
                            &post_conv_w,
                            Some(&r0),
                            &[0, 1],
                            &[&hists[0]],
                            1,
                            false,
                            top_k,
                            route_scale,
                            Inkling2MoeQuantMode::Q5k,
                            Inkling2MoeQuantMode::Q8,
                            interleaved,
                            gate_cap,
                            up_cap,
                            true,
                            false,
                            true,
                        )
                        .unwrap();
                        assert_eq!(
                            &y_got.to_float32().unwrap()[..d],
                            y0.to_float32().unwrap().as_ref(),
                            "Q5_K+Q8 M=1 vs M={rows} batch invariance failed (sym={sym_dn}, il={interleaved})"
                        );
                    }
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn test_inkling2_q8_sym_chunk_boundary_fp16_scale_parity() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        use crate::models::inkling2::attention;
        use crate::models::quantized_linear::{DEFAULT_QUANT_MODE, LinearProj, QuantizedLinear};

        let mut rng = Rng(0x1024_9600_u64);
        let k = 128usize;
        let n = 64usize;
        let n_groups = k / 32;
        let row_u32 = k / 4;

        // Include exact non-BF16 FP16 scale 257/32768 (which BF16 truncation shifts by ~0.5%)
        // across every group of row 0, and varied FP16 scales on remaining rows.
        let mut scales_vec = Vec::with_capacity(n * n_groups);
        for r in 0..n {
            for g in 0..n_groups {
                if r == 0 {
                    scales_vec.push(257.0_f32 / 32768.0_f32);
                } else {
                    scales_vec.push(0.005 + ((r * 13 + g * 7) % 100) as f32 * 0.00031);
                }
            }
        }
        let scales_f16 = MxArray::from_float32(&scales_vec, &[n as i64, n_groups as i64])
            .unwrap()
            .astype(DType::Float16)
            .unwrap();
        let biases_f16 = scales_f16
            .mul_scalar(-128.0)
            .unwrap()
            .astype(DType::Float16)
            .unwrap();

        let mut w_u32 = vec![0u32; n * row_u32];
        for (idx, slot) in w_u32.iter_mut().enumerate() {
            if idx < row_u32 {
                // Row 0: packed code 131 (signed +3) everywhere so exact dot = 3 * (257/32768) * sum(x)
                *slot = 0x8383_8383u32;
            } else {
                let b0 = ((idx * 17 + 3) & 0xff) as u32;
                let b1 = ((idx * 31 + 7) & 0xff) as u32;
                let b2 = ((idx * 47 + 11) & 0xff) as u32;
                let b3 = ((idx * 61 + 19) & 0xff) as u32;
                *slot = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
        let w_q8 = MxArray::from_uint32(&w_u32, &[n as i64, row_u32 as i64]).unwrap();

        let mut ql = QuantizedLinear::new(
            w_q8,
            scales_f16,
            Some(biases_f16),
            None,
            32,
            8,
            DEFAULT_QUANT_MODE.to_string(),
        );
        assert!(ql.try_compact_symmetric_q8_f16().unwrap());
        let proj = LinearProj::Quantized(ql);

        // Build 2048 rows of BF16 activations (row 0 = all 1.0 -> exact FP16-scale output on col 0 is
        // 128 * 3 * (257/32768) = 3.01171875, BF16=3.015625; BF16-truncated scale 256/32768 gives 3.0!).
        let mut x_vals = rng.vec(2048 * k, 0.5);
        for v in &mut x_vals[..k] {
            *v = 1.0;
        }
        let x_2048 = MxArray::from_float32(&x_vals, &[2048, k as i64])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
        let x_1504 = x_2048.slice(&[0, 0], &[1504, k as i64]).unwrap();
        let x_960 = x_2048.slice(&[0, 0], &[960, k as i64]).unwrap();

        let y_960 = attention::forward_linear_proj_fast(&proj, &x_960)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let y_1504_prefix = attention::forward_linear_proj_fast(&proj, &x_1504)
            .unwrap()
            .slice(&[0, 0], &[960, n as i64])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();
        let y_2048_prefix = attention::forward_linear_proj_fast(&proj, &x_2048)
            .unwrap()
            .slice(&[0, 0], &[960, n as i64])
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap();

        // Exact FP16 scale preservation on row 0, col 0: 128 * 3 * (257/32768) = 3.01171875 -> bf16 3.015625
        // (truncating FP16 scale to BF16 gives 3.000000 and fails this check!).
        assert_eq!(
            y_960[0], 3.015625_f32,
            "M=960 must preserve exact FP16 scale"
        );
        assert_eq!(
            y_1504_prefix[0], 3.015625_f32,
            "M=1504 must preserve exact FP16 scale"
        );
        assert_eq!(
            y_2048_prefix[0], 3.015625_f32,
            "M=2048 must preserve exact FP16 scale"
        );

        // Prefix [0..960) must be bit-exact across M=960, M=1504, and M=2048 chunks!
        assert_eq!(
            y_960.as_ref(),
            y_1504_prefix.as_ref(),
            "Q8 prefix [0..960) diverged between M=960 and M=1504 chunks"
        );
        assert_eq!(
            y_960.as_ref(),
            y_2048_prefix.as_ref(),
            "Q8 prefix [0..960) diverged between M=960 and M=2048 chunks"
        );
    }

    #[test]
    fn test_inkling2_paged_kv_path_commit_strided_and_lazy_bounds() {
        if !gpu_paged_available() {
            return;
        }

        let nb = 2usize;
        let num_kv_heads = 2usize;
        let block_size = 4usize;
        let head_dim = 8usize;
        let kv_mode = 2u32; // BF16 values_token_major: [nb, nkv, bs, hd]
        let pool_capacity = (nb * block_size) as i64; // 8 slots (0..8)
        let pool_shape = [
            nb as i64,
            num_kv_heads as i64,
            block_size as i64,
            head_dim as i64,
        ];
        let total_elems = nb * num_kv_heads * block_size * head_dim;

        let make_pools = || -> (MxArray, MxArray, MxArray, Vec<f32>, Vec<f32>) {
            let mut k_vals = vec![0.0_f32; total_elems];
            let mut v_vals = vec![0.0_f32; total_elems];
            for b in 0..nb {
                for h in 0..num_kv_heads {
                    for t in 0..block_size {
                        let slot = b * block_size + t;
                        for d in 0..head_dim {
                            let idx = ((b * num_kv_heads + h) * block_size + t) * head_dim + d;
                            // Small integers 1..=128 and -128..=-1 are exact in BF16.
                            let val = (slot * 16 + h * 8 + d + 1) as f32;
                            k_vals[idx] = val;
                            v_vals[idx] = -val;
                        }
                    }
                }
            }
            let k_pool = MxArray::from_float32(&k_vals, &pool_shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let v_pool = MxArray::from_float32(&v_vals, &pool_shape)
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let dummy_scale = MxArray::zeros(&[1], Some(DType::Float32)).unwrap();
            k_pool.eval();
            v_pool.eval();
            dummy_scale.eval();
            (k_pool, v_pool, dummy_scale, k_vals, v_vals)
        };

        let slot_slice = |buf: &[f32], slot: usize, h: usize| -> Vec<f32> {
            let b = slot / block_size;
            let t = slot % block_size;
            let start = ((b * num_kv_heads + h) * block_size + t) * head_dim;
            buf[start..start + head_dim].to_vec()
        };

        // (a) Evaluated strided 1D `dst_slots` view with stride 2 where backing[1] = 0 (in-range)
        //     while logical[1] = backing[2] = pool_capacity + 5 (out-of-range) -> FFI returns false.
        {
            let (k_pool, v_pool, dummy_scale, _, _) = make_pools();
            let src_slots = MxArray::from_int64(&[1, 3], &[2]).unwrap();
            let dst_backing = MxArray::from_int64(&[0, 0, pool_capacity + 5, 0], &[2, 2]).unwrap();
            let dst_strided = dst_backing
                .slice(&[0, 0], &[2, 1])
                .unwrap()
                .squeeze(Some(&[1]))
                .unwrap();
            dst_strided.eval();
            assert!(
                dst_strided.is_available(),
                "evaluated strided dst_slots must be host-available"
            );
            assert_eq!(
                unsafe { mlx_sys::mlx_array_get_data_size(dst_strided.as_raw_ptr()) },
                3,
                "dst_strided must remain a stride-2 view over the backing buffer"
            );

            let mut out_kp = std::ptr::null_mut();
            let mut out_vp = std::ptr::null_mut();
            let mut out_ks = std::ptr::null_mut();
            let mut out_vs = std::ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_inkling2_paged_kv_path_commit(
                    k_pool.as_raw_ptr(),
                    v_pool.as_raw_ptr(),
                    dummy_scale.as_raw_ptr(),
                    dummy_scale.as_raw_ptr(),
                    src_slots.as_raw_ptr(),
                    dst_strided.as_raw_ptr(),
                    num_kv_heads as u32,
                    head_dim as u32,
                    block_size as u32,
                    kv_mode,
                    &mut out_kp,
                    &mut out_vp,
                    &mut out_ks,
                    &mut out_vs,
                )
            };
            assert!(
                !ok,
                "FFI must reject strided dst_slots whose logical element exceeds pool capacity"
            );
            assert!(out_kp.is_null());
            assert!(out_vp.is_null());
            assert!(out_ks.is_null());
            assert!(out_vs.is_null());
        }

        // (b) Lazy/unevaluated `dst_slots` and eager mixed valid + out-of-range batches are
        //     rejected atomically (`ok == false`, null outputs), leaving both pools 100% untouched.
        {
            let assert_rejected_and_untouched =
                |src_slots: &MxArray, dst_slots: &MxArray, label: &str| {
                    let (k_pool, v_pool, dummy_scale, orig_k, orig_v) = make_pools();
                    let mut out_kp = std::ptr::null_mut();
                    let mut out_vp = std::ptr::null_mut();
                    let mut out_ks = std::ptr::null_mut();
                    let mut out_vs = std::ptr::null_mut();
                    let ok = unsafe {
                        mlx_sys::mlx_inkling2_paged_kv_path_commit(
                            k_pool.as_raw_ptr(),
                            v_pool.as_raw_ptr(),
                            dummy_scale.as_raw_ptr(),
                            dummy_scale.as_raw_ptr(),
                            src_slots.as_raw_ptr(),
                            dst_slots.as_raw_ptr(),
                            num_kv_heads as u32,
                            head_dim as u32,
                            block_size as u32,
                            kv_mode,
                            &mut out_kp,
                            &mut out_vp,
                            &mut out_ks,
                            &mut out_vs,
                        )
                    };
                    assert!(!ok, "{label}: FFI must reject commit");
                    assert!(out_kp.is_null(), "{label}: out_kp must be null");
                    assert!(out_vp.is_null(), "{label}: out_vp must be null");
                    assert!(out_ks.is_null(), "{label}: out_ks must be null");
                    assert!(out_vs.is_null(), "{label}: out_vs must be null");

                    let got_k = k_pool.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let got_v = v_pool.astype(DType::Float32).unwrap().to_float32().unwrap();
                    for slot in 0..(nb * block_size) {
                        for h in 0..num_kv_heads {
                            assert_eq!(
                                slot_slice(got_k.as_ref(), slot, h),
                                slot_slice(&orig_k, slot, h),
                                "{label}: k_pool mutated at slot={slot}, h={h}"
                            );
                            assert_eq!(
                                slot_slice(got_v.as_ref(), slot, h),
                                slot_slice(&orig_v, slot, h),
                                "{label}: v_pool mutated at slot={slot}, h={h}"
                            );
                        }
                    }
                };

            // (b1) Lazy GPU-produced `dst_slots` (mixed valid + OOB).
            let src_slots = MxArray::from_int64(&[6, 5], &[2]).unwrap();
            let dst_base = MxArray::from_int64(&[2, pool_capacity + 3], &[2]).unwrap();
            let dst_zero = MxArray::from_int64(&[0, 0], &[2]).unwrap();
            let dst_lazy = dst_base.add(&dst_zero).unwrap();
            assert!(
                !dst_lazy.is_available(),
                "lazy GPU-produced dst_slots must not be available before eval"
            );
            assert_rejected_and_untouched(&src_slots, &dst_lazy, "lazy mixed dst_slots");

            // (b2) Eager mixed valid + OOB `dst_slots`: src=[6, 5], dst=[2, pool_capacity + 3].
            let src_eager_1 = MxArray::from_int64(&[6, 5], &[2]).unwrap();
            let dst_eager_1 = MxArray::from_int64(&[2, pool_capacity + 3], &[2]).unwrap();
            assert!(src_eager_1.is_available());
            assert!(dst_eager_1.is_available());
            assert_rejected_and_untouched(
                &src_eager_1,
                &dst_eager_1,
                "eager mixed valid + OOB dst_slots",
            );

            // (b3) Eager mixed OOB `src_slots` + valid entry: src=[pool_capacity + 1, 5], dst=[2, 3].
            let src_eager_2 = MxArray::from_int64(&[pool_capacity + 1, 5], &[2]).unwrap();
            let dst_eager_2 = MxArray::from_int64(&[2, 3], &[2]).unwrap();
            assert!(src_eager_2.is_available());
            assert!(dst_eager_2.is_available());
            assert_rejected_and_untouched(
                &src_eager_2,
                &dst_eager_2,
                "eager mixed OOB src_slots + valid",
            );
        }

        // (c) Valid strided 1D `src_slots`/`dst_slots` views (with OOB poison values in the
        //     skipped stride-2 gaps, covering both zero and non-zero view offsets) -> copies
        //     exact logical strided slots into their destinations.
        {
            let (k_pool, v_pool, dummy_scale, orig_k, orig_v) = make_pools();
            let src_backing = MxArray::from_int64(&[7, 999, 5, 888], &[2, 2]).unwrap();
            let src_strided = src_backing
                .slice(&[0, 0], &[2, 1])
                .unwrap()
                .squeeze(Some(&[1]))
                .unwrap();
            src_strided.eval();

            let dst_backing = MxArray::from_int64(&[777, 1, 666, 3], &[2, 2]).unwrap();
            let dst_strided = dst_backing
                .slice(&[0, 1], &[2, 2])
                .unwrap()
                .squeeze(Some(&[1]))
                .unwrap();
            dst_strided.eval();

            assert!(src_strided.is_available());
            assert!(dst_strided.is_available());
            assert_eq!(
                unsafe { mlx_sys::mlx_array_get_data_size(src_strided.as_raw_ptr()) },
                3
            );
            assert_eq!(
                unsafe { mlx_sys::mlx_array_get_data_size(dst_strided.as_raw_ptr()) },
                3
            );

            let (kp_out, vp_out, _, _) = inkling2_paged_kv_path_commit(
                &k_pool,
                &v_pool,
                &dummy_scale,
                &dummy_scale,
                &src_strided,
                &dst_strided,
                num_kv_heads,
                head_dim,
                block_size,
                kv_mode,
            )
            .unwrap();
            let got_k = kp_out.astype(DType::Float32).unwrap().to_float32().unwrap();
            let got_v = vp_out.astype(DType::Float32).unwrap().to_float32().unwrap();

            for slot in 0..(nb * block_size) {
                let expected_src = match slot {
                    1 => 7,
                    3 => 5,
                    _ => slot,
                };
                for h in 0..num_kv_heads {
                    assert_eq!(
                        slot_slice(got_k.as_ref(), slot, h),
                        slot_slice(&orig_k, expected_src, h),
                        "strided valid test k_pool mismatch at slot={slot}, h={h}"
                    );
                    assert_eq!(
                        slot_slice(got_v.as_ref(), slot, h),
                        slot_slice(&orig_v, expected_src, h),
                        "strided valid test v_pool mismatch at slot={slot}, h={h}"
                    );
                }
            }
        }
    }

    #[test]
    fn inkling2_commit_short_conv_tapes_metal_matches_reference_prefix_and_tree() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        use crate::models::inkling2::short_conv::StreamShortConvTape;

        let mut rng = Rng(0x7a9e_c0de);
        let t = 8usize;
        let keeps = [0usize, 1, 2, 3, 5, 8];
        let tree_paths: [&[u32]; 5] = [&[], &[5], &[2, 7], &[1, 4, 6], &[0, 2, 3, 5, 6, 7, 1]];

        for &(batch, c) in &[
            (96usize, 1024usize),
            (96, 2304),
            (96, 13),
            (1, 13),
            (9, 1024),
        ] {
            let mut tapes = Vec::with_capacity(batch);
            for _ in 0..batch {
                let hist = MxArray::from_float32(&rng.vec(3 * c, 3.0), &[3, c as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let rows = MxArray::from_float32(&rng.vec(t * c, 3.0), &[t as i64, c as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                tapes.push(StreamShortConvTape {
                    hist_before: hist,
                    rows,
                });
            }
            let h_refs: Vec<&MxArray> = tapes.iter().map(|st| &st.hist_before).collect();
            let r_refs: Vec<&MxArray> = tapes.iter().map(|st| &st.rows).collect();

            for &keep in &keeps {
                let outs = inkling2_commit_short_conv_tapes(&h_refs, &r_refs, None, keep)
                    .unwrap()
                    .expect("Metal batched commit_prefix should dispatch");
                assert_eq!(outs.len(), batch);
                for (s, (tape, got)) in tapes.iter().zip(outs.iter()).enumerate() {
                    let want = tape.commit_prefix(keep).unwrap();
                    assert_eq!(got.shape().unwrap().as_ref(), &[3, c as i64]);
                    assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                    let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let wv = want.astype(DType::Float32).unwrap().to_float32().unwrap();
                    assert_eq!(
                        gv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        wv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "prefix mismatch batch={batch} c={c} keep={keep} stream={s}"
                    );
                }
            }

            for &path in &tree_paths {
                let path_i32: Vec<i32> = path.iter().map(|&n| n as i32).collect();
                let nodes_arr = MxArray::from_int32(&path_i32, &[path_i32.len() as i64]).unwrap();
                let outs = inkling2_commit_short_conv_tapes(&h_refs, &r_refs, Some(&nodes_arr), 0)
                    .unwrap()
                    .expect("Metal batched commit_tree should dispatch");
                assert_eq!(outs.len(), batch);
                for (s, (tape, got)) in tapes.iter().zip(outs.iter()).enumerate() {
                    let want = tape.commit_tree(path, false).unwrap();
                    assert_eq!(got.shape().unwrap().as_ref(), &[3, c as i64]);
                    assert_eq!(got.dtype().unwrap(), DType::BFloat16);
                    let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let wv = want.astype(DType::Float32).unwrap().to_float32().unwrap();
                    assert_eq!(
                        gv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        wv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "tree mismatch batch={batch} c={c} path={path:?} stream={s}"
                    );
                }
            }
        }
    }

    #[test]
    fn inkling2_commit_short_conv_tapes_metal_handles_strided_transposed_and_lazy_inputs() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        use crate::models::inkling2::short_conv::StreamShortConvTape;

        let mut rng = Rng(0x57ad_1d01);
        let t = 8usize;
        let c = 1024usize;
        let batch = 11usize; // exercises full 8-stream chunk + 3-stream tail chunk

        let mut tapes = Vec::with_capacity(batch);
        for s in 0..batch {
            let (hist, rows) = match s % 4 {
                0 => {
                    // Aligned 2D strided slices (matches fused `qrgkv` slice layout: vec8 fast path).
                    let h_big =
                        MxArray::from_float32(&rng.vec(3 * (c + 256), 2.0), &[3, (c + 256) as i64])
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap();
                    let r_big = MxArray::from_float32(
                        &rng.vec(t * (c + 256), 2.0),
                        &[t as i64, (c + 256) as i64],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                    (
                        h_big.slice(&[0, 128], &[3, (128 + c) as i64]).unwrap(),
                        r_big
                            .slice(&[0, 128], &[t as i64, (128 + c) as i64])
                            .unwrap(),
                    )
                }
                1 => {
                    // Misaligned 2D strided slices (offset & stride not 16B-aligned -> scalar strided).
                    let h_big =
                        MxArray::from_float32(&rng.vec(3 * (c + 5), 2.0), &[3, (c + 5) as i64])
                            .unwrap()
                            .astype(DType::BFloat16)
                            .unwrap();
                    let r_big = MxArray::from_float32(
                        &rng.vec(t * (c + 5), 2.0),
                        &[t as i64, (c + 5) as i64],
                    )
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                    (
                        h_big.slice(&[0, 3], &[3, (3 + c) as i64]).unwrap(),
                        r_big.slice(&[0, 3], &[t as i64, (3 + c) as i64]).unwrap(),
                    )
                }
                2 => {
                    // Transposed non-contiguous inputs (`strides(1) != 1` -> copy_gpu fallback).
                    let h_t = MxArray::from_float32(&rng.vec(c * 3, 2.0), &[c as i64, 3])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap()
                        .transpose(None)
                        .unwrap();
                    let r_t = MxArray::from_float32(&rng.vec(c * t, 2.0), &[c as i64, t as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap()
                        .transpose(None)
                        .unwrap();
                    (h_t, r_t)
                }
                _ => {
                    // Lazy GPU-produced inputs (verifies RAW barrier tracking in the same CB).
                    let h_base = MxArray::from_float32(&rng.vec(3 * c, 2.0), &[3, c as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                    let r_base = MxArray::from_float32(&rng.vec(t * c, 2.0), &[t as i64, c as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap();
                    let z_h = MxArray::zeros(&[3, c as i64], Some(DType::BFloat16)).unwrap();
                    let z_r = MxArray::zeros(&[t as i64, c as i64], Some(DType::BFloat16)).unwrap();
                    (h_base.add(&z_h).unwrap(), r_base.add(&z_r).unwrap())
                }
            };
            tapes.push(StreamShortConvTape {
                hist_before: hist,
                rows,
            });
        }

        let h_refs: Vec<&MxArray> = tapes.iter().map(|st| &st.hist_before).collect();
        let r_refs: Vec<&MxArray> = tapes.iter().map(|st| &st.rows).collect();

        // Lazy non-contiguous `accepted_nodes` (sliced stride-2 view over a GPU-produced Int32 array).
        let path: [u32; 4] = [0, 3, 5, 7];
        let backing = MxArray::from_int32(&[0, 99, 3, 88, 5, 77, 7, 66], &[4, 2]).unwrap();
        let lazy_backing = backing
            .add(&MxArray::zeros(&[4, 2], Some(DType::Int32)).unwrap())
            .unwrap();
        let strided_nodes = lazy_backing
            .slice(&[0, 0], &[4, 1])
            .unwrap()
            .squeeze(Some(&[1]))
            .unwrap();

        let outs = inkling2_commit_short_conv_tapes(&h_refs, &r_refs, Some(&strided_nodes), 0)
            .unwrap()
            .expect("Metal batched commit with mixed layouts should dispatch");
        assert_eq!(outs.len(), batch);
        for (s, (tape, got)) in tapes.iter().zip(outs.iter()).enumerate() {
            let want = tape.commit_tree(&path, false).unwrap();
            let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
            let wv = want.astype(DType::Float32).unwrap().to_float32().unwrap();
            assert_eq!(
                gv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                wv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "mixed-layout tree mismatch stream={s}"
            );
        }

        for keep in [0usize, 1, 2, 5, 8] {
            let outs = inkling2_commit_short_conv_tapes(&h_refs, &r_refs, None, keep)
                .unwrap()
                .expect("Metal batched prefix commit with mixed layouts should dispatch");
            for (s, (tape, got)) in tapes.iter().zip(outs.iter()).enumerate() {
                let want = tape.commit_prefix(keep).unwrap();
                let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                let wv = want.astype(DType::Float32).unwrap().to_float32().unwrap();
                assert_eq!(
                    gv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    wv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    "mixed-layout prefix mismatch keep={keep} stream={s}"
                );
            }
        }
    }

    #[test]
    fn inkling2_short_conv_tape_48_visits_metal_end_to_end_prefix_and_tree() {
        if !unsafe { mlx_sys::mlx_metal_is_available() } {
            return;
        }
        use crate::models::inkling2::short_conv::{
            Inkling2ShortConvState, Inkling2ShortConvTape, StreamShortConvTape,
        };

        let mut rng = Rng(0x4848_1920);
        let num_visits = 48usize;
        let kv_dim = 1024usize;
        let hidden = 2304usize;
        let t = 8usize;

        let mut tape = Inkling2ShortConvTape::new(num_visits);
        let base_state =
            Inkling2ShortConvState::new(num_visits, 4, kv_dim, hidden, DType::BFloat16).unwrap();

        for visit in tape.visits.iter_mut().take(num_visits) {
            let mk = |rng: &mut Rng, c: usize| -> StreamShortConvTape {
                let hist_before = MxArray::from_float32(&rng.vec(3 * c, 2.0), &[3, c as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                let rows = MxArray::from_float32(&rng.vec(t * c, 2.0), &[t as i64, c as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
                StreamShortConvTape { hist_before, rows }
            };
            visit.k = Some(mk(&mut rng, kv_dim));
            visit.v = Some(mk(&mut rng, kv_dim));
            visit.attn_post = Some(mk(&mut rng, hidden));
            visit.mlp_post = Some(mk(&mut rng, hidden));
        }

        // Prefix commits across all 192 streams (96 C=1024 + 96 C=2304).
        for keep in [0usize, 1, 2, 3, 5, 8] {
            let mut state = base_state.clone();
            tape.commit_prefix(keep, &mut state).unwrap();
            for v in 0..num_visits {
                for (name, st, got) in [
                    ("k", tape.visits[v].k.as_ref().unwrap(), &state.visits[v].k),
                    ("v", tape.visits[v].v.as_ref().unwrap(), &state.visits[v].v),
                    (
                        "attn_post",
                        tape.visits[v].attn_post.as_ref().unwrap(),
                        &state.visits[v].attn_post,
                    ),
                    (
                        "mlp_post",
                        tape.visits[v].mlp_post.as_ref().unwrap(),
                        &state.visits[v].mlp_post,
                    ),
                ] {
                    let want = st.commit_prefix(keep).unwrap();
                    let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let wv = want.astype(DType::Float32).unwrap().to_float32().unwrap();
                    assert_eq!(
                        gv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        wv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "48-visit prefix mismatch keep={keep} visit={v} stream={name}"
                    );
                }
            }
        }

        // Tree commits across all 192 streams (empty, len 1, 2, 3, 7).
        for path in [
            &[][..],
            &[4][..],
            &[1, 6][..],
            &[0, 3, 7][..],
            &[0, 1, 2, 4, 5, 6, 7][..],
        ] {
            let mut state = base_state.clone();
            tape.commit_tree(path, false, &mut state).unwrap();
            for v in 0..num_visits {
                for (name, st, got) in [
                    ("k", tape.visits[v].k.as_ref().unwrap(), &state.visits[v].k),
                    ("v", tape.visits[v].v.as_ref().unwrap(), &state.visits[v].v),
                    (
                        "attn_post",
                        tape.visits[v].attn_post.as_ref().unwrap(),
                        &state.visits[v].attn_post,
                    ),
                    (
                        "mlp_post",
                        tape.visits[v].mlp_post.as_ref().unwrap(),
                        &state.visits[v].mlp_post,
                    ),
                ] {
                    let want = st.commit_tree(path, false).unwrap();
                    let gv = got.astype(DType::Float32).unwrap().to_float32().unwrap();
                    let wv = want.astype(DType::Float32).unwrap().to_float32().unwrap();
                    assert_eq!(
                        gv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        wv.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                        "48-visit tree mismatch path={path:?} visit={v} stream={name}"
                    );
                }
            }
        }

        // Bounds errors must match reference path identically.
        let mut err_state = base_state.clone();
        assert!(tape.commit_prefix(t + 1, &mut err_state).is_err());
        assert!(
            tape.commit_tree(&[0, t as u32], false, &mut err_state)
                .is_err()
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_paged_prefill_no_swa_never_drops_sliding_window() {
        if !gpu_paged_available() {
            return;
        }
        unsafe extern "C" {
            fn mlx_inkling2_paged_prefill_test_set_force_no_swa(disable: bool);
            fn mlx_inkling2_paged_prefill_test_split_guard(
                is_int8_cache: bool,
                int8_queries: bool,
                use_r16: bool,
                has_window: bool,
                swa_split_supported: bool,
            ) -> i32;
        }

        struct ForceNoSwaGuard;
        impl Drop for ForceNoSwaGuard {
            fn drop(&mut self) {
                // SAFETY: thread-local test hook reset.
                unsafe { mlx_inkling2_paged_prefill_test_set_force_no_swa(false) };
            }
        }

        // 1. Direct guard check: INT8 sliding-window prefill MUST select `_swa` when supported
        //    and MUST fail closed (-1) when `_swa` is unavailable — NEVER silently selecting the
        //    unwindowed (`NoWindow=true`) kernel!
        for use_r16 in [false, true] {
            for int8_q in [false, true] {
                assert_eq!(
                    unsafe {
                        mlx_inkling2_paged_prefill_test_split_guard(
                            true, int8_q, use_r16, true, false,
                        )
                    },
                    -1,
                    "INT8 SWA without _swa pipeline must refuse unwindowed dispatch (r16={use_r16}, q8q={int8_q})"
                );
                assert_eq!(
                    unsafe {
                        mlx_inkling2_paged_prefill_test_split_guard(
                            true, int8_q, use_r16, true, true,
                        )
                    },
                    1,
                    "INT8 SWA with _swa pipeline must dispatch _swa kernel (r16={use_r16}, q8q={int8_q})"
                );
                assert_eq!(
                    unsafe {
                        mlx_inkling2_paged_prefill_test_split_guard(
                            true, int8_q, use_r16, false, false,
                        )
                    },
                    0,
                    "INT8 global (no window) may dispatch non-_swa kernel (r16={use_r16}, q8q={int8_q})"
                );
            }
            // BF16 split kernel handles sliding-window dynamically (`NoWindow=false`).
            assert_eq!(
                unsafe {
                    mlx_inkling2_paged_prefill_test_split_guard(false, false, use_r16, true, false)
                },
                0,
                "BF16 SWA split kernel supports runtime sliding window (r16={use_r16})"
            );
        }

        // 2. End-to-end GPU fallback check: force `_swa` probe failure on this thread and verify
        //    `inkling2_paged_prefill_mpp_supported()` reports `false` and
        //    `inkling2_paged_prefill_attention` cleanly falls back to window-aware attention
        //    matching `ref_varlen_attention` (output & LSE) on `ctx > window` with NaN-poisoned
        //    evicted pages!
        let _guard = ForceNoSwaGuard;
        unsafe { mlx_inkling2_paged_prefill_test_set_force_no_swa(true) };
        assert!(
            !inkling2_paged_prefill_mpp_supported(),
            "inkling2_paged_prefill_mpp_supported must return false when _swa split is unavailable"
        );

        let num_q_heads = 6usize;
        let num_kv_heads = 2usize;
        let head_dim = 128usize;
        let rel_extent = 1024usize;
        let bs = 32usize;
        let swa = 1024usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        for &(committed, rows, splits, int8_queries) in &[
            (1500usize, 40usize, 1usize, false),
            (1500usize, 40usize, 4usize, true),
            (1200usize, 8usize, 4usize, false),
        ] {
            let mut rng = Rng(0x5AA0 + committed as u64 + rows as u64 + splits as u64);
            let total_tokens = committed + rows;
            let used_blocks = total_tokens.div_ceil(bs);
            let num_blocks = used_blocks + 2;
            let mut pool = build_pool(
                Inkling2KvDtype::Int8,
                bs,
                num_kv_heads,
                head_dim,
                num_blocks,
            );
            let mut table: Vec<i32> = (0..used_blocks)
                .map(|lb| (used_blocks - lb) as i32)
                .collect();
            let slots: Vec<i64> = (0..total_tokens)
                .map(|t| (table[t / bs] as usize * bs + t % bs) as i64)
                .collect();

            let k_arr = MxArray::from_float32(
                &rng.vec(total_tokens * num_kv_heads * head_dim, 0.35),
                &[total_tokens as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let v_arr = MxArray::from_float32(
                &rng.vec(total_tokens * num_kv_heads * head_dim, 0.35),
                &[total_tokens as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            store_kv(
                &mut pool,
                &k_arr,
                &v_arr,
                &slots,
                bs,
                num_kv_heads,
                head_dim,
                Inkling2KvDtype::Int8,
            );

            // Poison all evicted blocks (< first needed window block) with block 0 NaNs to prove
            // the window-aware fallback enforces the sliding-window mask and ignores evicted KV!
            let first_needed_block = (committed + 1 - swa) / bs;
            for entry in table.iter_mut().take(first_needed_block) {
                *entry = 0;
            }

            let q_arr = MxArray::from_float32(
                &rng.vec(rows * num_q_heads * head_dim, 0.35),
                &[rows as i64, num_q_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let rel_bias_arr = MxArray::from_float32(
                &rng.vec(rows * num_q_heads * rel_extent, 0.5),
                &[rows as i64, num_q_heads as i64, rel_extent as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let bt_arr = MxArray::from_int32(&table, &[table.len() as i64]).unwrap();
            let pass = if rows <= 8 {
                Pass::Verify
            } else {
                Pass::Prefill
            };
            let ws_floats = prefill_plan::workspace_floats(
                rows as u32,
                splits as u32,
                num_q_heads as u32,
                head_dim as u32,
            );
            let workspace = MxArray::zeros(&[ws_floats as i64], Some(DType::Float32)).unwrap();

            let (got_out, got_lse, _) = inkling2_paged_prefill_attention(
                &q_arr,
                &pool.k_pool,
                &pool.v_pool,
                &pool.k_scale,
                &pool.v_scale,
                &bt_arr,
                &workspace,
                Some(&rel_bias_arr),
                committed as i32,
                splits as i32,
                pass.max_splits() as i32,
                bs as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                swa as i32,
                rel_extent as i32,
                Inkling2KvDtype::Int8,
                int8_queries,
                scale,
            )
            .unwrap();

            let (ref_out, ref_lse) = ref_varlen_attention(
                &q_arr.to_float32().unwrap(),
                &[k_arr.to_float32().unwrap().to_vec()],
                &[v_arr.to_float32().unwrap().to_vec()],
                &[0, rows as i32],
                &[total_tokens as i32],
                &rel_bias_arr.to_float32().unwrap(),
                rel_extent,
                swa,
                num_q_heads,
                num_kv_heads,
                head_dim,
                scale,
            );
            let got_out_v = got_out.to_float32().unwrap();
            let got_lse_v = got_lse.to_float32().unwrap();
            assert!(
                got_out_v.iter().all(|v| v.is_finite()),
                "no-swa fallback produced non-finite output (rows={rows}, splits={splits})"
            );
            assert!(
                got_lse_v.iter().all(|v| v.is_finite()),
                "no-swa fallback produced non-finite lse (rows={rows}, splits={splits})"
            );
            let out_diff = max_abs_diff(&got_out_v, &ref_out);
            let lse_diff = max_abs_diff(&got_lse_v, &ref_lse);
            assert!(
                out_diff <= 2.5e-2,
                "no-swa fallback out_diff={out_diff} > 2.5e-2 (rows={rows}, splits={splits}, q8q={int8_queries})"
            );
            assert!(
                lse_diff <= 6e-2,
                "no-swa fallback lse_diff={lse_diff} > 6e-2 (rows={rows}, splits={splits}, q8q={int8_queries})"
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_loop_ctrl_fused_atomic_split_stress_bit_exact() {
        if !metal_available() {
            return;
        }
        const ATTN_RES_EPS: f32 = 1e-6;
        let norm_eps = 1e-6_f32;
        let rank = 64usize;
        let mut rng = Rng(0x100B_C7A1);

        // Exercise both D=256 (8 D-tiles) and realistic D=2304 (72 D-tiles -> heavy concurrent
        // multi-TG `split_arrive_last` contention!) across 64 back-to-back iterations reusing the
        // persistent per-stream scratch (`h`, `blended`, `partial_sq`, `counters`).
        for &d in &[256usize, 2304usize] {
            let down_1 =
                MxArray::from_float32(&rng.vec(rank * 2 * d, 0.05), &[rank as i64, (2 * d) as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
            let gf_1 =
                MxArray::from_float32(&rng.vec(2 * d * rank, 0.05), &[(2 * d) as i64, rank as i64])
                    .unwrap()
                    .astype(DType::BFloat16)
                    .unwrap();
            let nw_1 = MxArray::from_float32(&rng.vec(d, 1.0), &[d as i64]).unwrap();

            let down_3 = MxArray::from_float32(
                &rng.vec(3 * rank * 2 * d, 0.05),
                &[3, rank as i64, (2 * d) as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let gf_3 = MxArray::from_float32(
                &rng.vec(3 * 2 * d * rank, 0.05),
                &[3, (2 * d) as i64, rank as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let nw_3 = MxArray::from_float32(&rng.vec(3 * d, 1.0), &[3, d as i64]).unwrap();

            let t_schedule = [1usize, 8, 16, 32];
            for iter in 0..64usize {
                let t = t_schedule[iter % t_schedule.len()];
                let out_dtype = if iter % 2 == 0 {
                    DType::BFloat16
                } else {
                    DType::Float32
                };

                // A. Single-stream (`inkling2_loop_ctrl_up_blend_norm_{bf16,f32}`)
                let dest_1 =
                    MxArray::from_float32(&rng.vec(t * d, 1.2), &[t as i64, d as i64]).unwrap();
                let msg_1 =
                    MxArray::from_float32(&rng.vec(t * d, 1.2), &[t as i64, d as i64]).unwrap();
                let got_1 = inkling2_loop_ctrl_fused_single(
                    &dest_1,
                    &msg_1,
                    &down_1,
                    &gf_1,
                    &nw_1,
                    ATTN_RES_EPS,
                    norm_eps,
                    out_dtype,
                )
                .unwrap();
                let ref_h1 =
                    inkling2_loop_ctrl_down(&dest_1, &msg_1, &down_1, ATTN_RES_EPS).unwrap();
                let ref_1 = inkling2_loop_ctrl_up_blend_norm(
                    &ref_h1, &gf_1, &dest_1, &msg_1, &nw_1, norm_eps, out_dtype,
                )
                .unwrap();
                let got_1_bits: Vec<u32> = got_1
                    .to_float32()
                    .unwrap()
                    .as_ref()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect();
                let ref_1_bits: Vec<u32> = ref_1
                    .to_float32()
                    .unwrap()
                    .as_ref()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect();
                assert_eq!(
                    got_1_bits, ref_1_bits,
                    "LoopCtrlFused single mismatch at D={d} iter={iter} T={t} dtype={out_dtype:?}"
                );

                // B. Split3 QKV (`inkling2_loop_ctrl_up_blend_norm_split3_{bf16,f32}`) with
                //    non-zero `msg_stream_offset` into a batched `[8, T, D]` cross-pass buffer!
                let stream_off = if iter % 3 == 0 { 4usize } else { 0usize };
                let dest_3 = if iter % 4 == 0 {
                    // Broadcast S_dest = 1 (SWA style)
                    MxArray::from_float32(&rng.vec(t * d, 1.2), &[t as i64, d as i64]).unwrap()
                } else {
                    // Full 3-stream dest (Global style)
                    MxArray::from_float32(&rng.vec(3 * t * d, 1.2), &[3, t as i64, d as i64])
                        .unwrap()
                };
                let msgs_8 =
                    MxArray::from_float32(&rng.vec(8 * t * d, 1.2), &[8, t as i64, d as i64])
                        .unwrap();
                let msgs_3 = msgs_8
                    .slice(
                        &[stream_off as i64, 0, 0],
                        &[(stream_off + 3) as i64, t as i64, d as i64],
                    )
                    .unwrap();
                let (gq, gk, gv) = inkling2_loop_ctrl_fused_qkv_at(
                    &dest_3,
                    &msgs_8,
                    stream_off,
                    &down_3,
                    &gf_3,
                    &nw_3,
                    ATTN_RES_EPS,
                    norm_eps,
                    out_dtype,
                )
                .unwrap();
                let ref_h3 =
                    inkling2_loop_ctrl_down(&dest_3, &msgs_3, &down_3, ATTN_RES_EPS).unwrap();
                let ref_3 = inkling2_loop_ctrl_up_blend_norm(
                    &ref_h3, &gf_3, &dest_3, &msgs_3, &nw_3, norm_eps, out_dtype,
                )
                .unwrap();
                let ref_3_v = ref_3.to_float32().unwrap();
                for (s_idx, got_s) in [gq, gk, gv].iter().enumerate() {
                    let got_bits: Vec<u32> = got_s
                        .to_float32()
                        .unwrap()
                        .as_ref()
                        .iter()
                        .map(|x| x.to_bits())
                        .collect();
                    let ref_bits: Vec<u32> = ref_3_v[s_idx * t * d..(s_idx + 1) * t * d]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect();
                    assert_eq!(
                        got_bits, ref_bits,
                        "LoopCtrlFused split3 stream={s_idx} mismatch at D={d} iter={iter} T={t} off={stream_off} dtype={out_dtype:?}"
                    );
                }

                // C. Single-stream (`inkling2_loop_ctrl_fused_single_at`) with non-zero
                //    `msg_stream_offset` into the same batched `[8, T, D]` cross-pass buffer!
                let single_off = (stream_off + 3) % 8;
                let msg_s1 = msgs_8
                    .slice(
                        &[single_off as i64, 0, 0],
                        &[(single_off + 1) as i64, t as i64, d as i64],
                    )
                    .unwrap()
                    .squeeze(Some(&[0]))
                    .unwrap();
                let got_s1 = inkling2_loop_ctrl_fused_single_at(
                    &dest_1,
                    &msgs_8,
                    single_off,
                    &down_1,
                    &gf_1,
                    &nw_1,
                    ATTN_RES_EPS,
                    norm_eps,
                    out_dtype,
                )
                .unwrap();
                let ref_hs1 =
                    inkling2_loop_ctrl_down(&dest_1, &msg_s1, &down_1, ATTN_RES_EPS).unwrap();
                let ref_s1 = inkling2_loop_ctrl_up_blend_norm(
                    &ref_hs1, &gf_1, &dest_1, &msg_s1, &nw_1, norm_eps, out_dtype,
                )
                .unwrap();
                let got_s1_bits: Vec<u32> = got_s1
                    .to_float32()
                    .unwrap()
                    .as_ref()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect();
                let ref_s1_bits: Vec<u32> = ref_s1
                    .to_float32()
                    .unwrap()
                    .as_ref()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect();
                assert_eq!(
                    got_s1_bits, ref_s1_bits,
                    "LoopCtrlFused single_at mismatch at D={d} iter={iter} T={t} off={single_off} dtype={out_dtype:?}"
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn inkling2_grouped_moe_unified_nax_m16_accuracy() {
        if !inkling2_grouped_moe_available(16) {
            return;
        }
        // Exercises `use_unified_m16` (`D % 256 == 0, I % 128 == 0, M in 9..=32`) for BOTH
        // NVFP4 and Sym-Q8_0 (split & interleaved) at M=16 and M=32 with forced high-skew
        // routing covering `r = 0`, `r = 1..=3` (SIMD light), `r = 4..=16` (NAX heavy single
        // tile with padding rows), AND `r = 17..=32` (multi-tile: 16+1, 16+2, 16+9, 16+16)!
        let mut rng = Rng(0xD256_1128_0016);
        let d = 256usize;
        let inter = 128usize;
        let e = 16usize;
        let top_k = 4usize;
        let gate_cap = 4.0_f32;
        let up_cap = 25.0_f32;
        let route_scale = 8.0_f32;

        let gu_w_f32 = MxArray::from_float32(
            &rng.vec(e * (2 * inter) * d, 0.25),
            &[e as i64, (2 * inter) as i64, d as i64],
        )
        .unwrap();
        let dn_w_f32 = MxArray::from_float32(
            &rng.vec(e * d * inter, 0.25),
            &[e as i64, d as i64, inter as i64],
        )
        .unwrap();

        let quantize_tensor = |w: &MxArray, gs: i32, bits: i32, mode: &std::ffi::CStr| {
            let mut out_q = std::ptr::null_mut();
            let mut out_s = std::ptr::null_mut();
            let mut out_b = std::ptr::null_mut();
            unsafe {
                mlx_sys::mlx_quantize(
                    w.as_raw_ptr(),
                    gs,
                    bits,
                    mode.as_ptr(),
                    &mut out_q,
                    &mut out_s,
                    &mut out_b,
                );
            }
            let q = MxArray::from_handle(out_q, "q").unwrap();
            let s = MxArray::from_handle(out_s, "s").unwrap();
            let b = if out_b.is_null() {
                None
            } else {
                Some(MxArray::from_handle(out_b, "b").unwrap())
            };
            (q, s, b)
        };

        let (nv_gu_w, nv_gu_s, _) = quantize_tensor(&gu_w_f32, 16, 4, c"nvfp4");
        let (nv_dn_w, nv_dn_s, _) = quantize_tensor(&dn_w_f32, 16, 4, c"nvfp4");
        let nv_gu_outer = MxArray::from_float32(
            &(0..e).map(|i| 0.55 + 0.04 * i as f32).collect::<Vec<_>>(),
            &[e as i64],
        )
        .unwrap();
        let nv_dn_outer = MxArray::from_float32(
            &(0..e).map(|i| 0.72 + 0.025 * i as f32).collect::<Vec<_>>(),
            &[e as i64],
        )
        .unwrap();

        let (q8_gu_w, q8_gu_s, _) = quantize_tensor(&gu_w_f32, 32, 8, c"affine");
        let (q8_dn_w, q8_dn_s, _) = quantize_tensor(&dn_w_f32, 32, 8, c"affine");
        let q8s_gu_s = q8_gu_s.astype(DType::Float16).unwrap();
        let q8s_dn_s = q8_dn_s.astype(DType::Float16).unwrap();

        let router_bias = MxArray::from_float32(&rng.vec(e, 0.05), &[e as i64]).unwrap();
        let post_conv_w = MxArray::from_float32(&rng.vec(d * 4, 0.35), &[d as i64, 4]).unwrap();

        let bf16_ulp_dist = |a: f32, b: f32| -> u32 {
            let ord = |x: f32| -> u16 {
                let bits = half::bf16::from_f32(x).to_bits();
                if (bits & 0x8000) != 0 {
                    !bits
                } else {
                    bits ^ 0x8000
                }
            };
            u32::from(ord(a).abs_diff(ord(b)))
        };

        let build_skewed_logits = |rows: usize| -> (MxArray, Vec<usize>) {
            let mut logits = vec![-10.0_f32; rows * e];
            let mut counts = vec![0usize; e];
            for row in 0..rows {
                let chosen: [usize; 4] = if rows == 16 {
                    let s0 = 0usize; // r = 16 (full NAX tile)
                    let s1 = if row < 11 { 1 } else { 2 }; // r = 11 (NAX), r = 5 (NAX)
                    let s2 = match row {
                        0..4 => 3, // r = 4 (NAX)
                        4..7 => 4, // r = 3 (SIMD)
                        7..9 => 5, // r = 2 (SIMD)
                        9 => 6,    // r = 1 (SIMD)
                        _ => 7,    // r = 6 (NAX)
                    };
                    let s3 = match row {
                        0..3 => 8, // r = 3 (SIMD)
                        3..5 => 9, // r = 2 (SIMD)
                        5 => 10,   // r = 1 (SIMD)
                        _ => 11,   // r = 10 (NAX)
                    };
                    [s0, s1, s2, s3]
                } else {
                    // rows == 32: hits r = 0, 1, 2, 3, 4, 5, 7, 13, 17(16+1), 18(16+2), 25(16+9), 32(16+16)!
                    let s0 = 0usize; // r = 32 (2x16 full NAX)
                    let s1 = if row < 25 { 1 } else { 2 }; // r = 25 (16+9 NAX+NAX), r = 7 (NAX)
                    let s2 = if row < 18 {
                        3 // r = 18 (16 NAX + 2 SIMD tail!)
                    } else if row < 31 {
                        4 // r = 13 (NAX)
                    } else {
                        5 // r = 1 (SIMD)
                    };
                    let s3 = match row {
                        0..17 => 6,  // r = 17 (16 NAX + 1 SIMD tail!)
                        17..21 => 7, // r = 4 (NAX)
                        21..24 => 8, // r = 3 (SIMD)
                        24..26 => 9, // r = 2 (SIMD)
                        26 => 10,    // r = 1 (SIMD)
                        _ => 11,     // r = 5 (NAX)
                    };
                    [s0, s1, s2, s3]
                };
                for (slot_idx, &exp) in chosen.iter().enumerate() {
                    logits[row * e + exp] = 6.0 - 0.3 * (slot_idx as f32) + 0.01 * (row as f32);
                    counts[exp] += 1;
                }
            }
            assert!(counts.contains(&0), "need unused expert");
            assert!(counts.iter().any(|&c| (1..=3).contains(&c)), "need r=1..3");
            assert!(
                counts.iter().any(|&c| (4..=16).contains(&c)),
                "need r=4..16"
            );
            if rows == 32 {
                assert!(
                    counts
                        .iter()
                        .any(|&c| c > 16 && (1..=3).contains(&(c % 16))),
                    "M=32 must test multi-tile NAX+SIMD tail: {counts:?}"
                );
                assert!(
                    counts
                        .iter()
                        .any(|&c| c > 16 && (4..=15).contains(&(c % 16))),
                    "M=32 must test multi-tile NAX+NAX tail: {counts:?}"
                );
                assert!(
                    counts.contains(&32),
                    "M=32 must test full 2x16 multi-tile expert: {counts:?}"
                );
            }
            let arr = MxArray::from_float32(&logits, &[rows as i64, e as i64]).unwrap();
            (arr, counts)
        };

        let cases: &[(usize, &[usize])] = &[(16, &[0, 4, 8, 12, 16]), (32, &[0, 8, 16, 24, 32])];

        for &(rows, cu) in cases {
            let num_seqs = cu.len() - 1;
            let x = MxArray::from_float32(&rng.vec(rows * d, 0.5), &[rows as i64, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let (logits, _counts) = build_skewed_logits(rows);
            let res = MxArray::from_float32(&rng.vec(rows * d, 0.5), &[rows as i64, d as i64])
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
            let cu_i32: Vec<i32> = cu.iter().map(|&v| v as i32).collect();
            let cu_arr = MxArray::from_int32(&cu_i32, &[cu_i32.len() as i64]).unwrap();
            let hists: Vec<MxArray> = (0..num_seqs)
                .map(|_| {
                    MxArray::from_float32(&rng.vec(3 * d, 0.4), &[3, d as i64])
                        .unwrap()
                        .astype(DType::BFloat16)
                        .unwrap()
                })
                .collect();
            let h_refs: Vec<&MxArray> = hists.iter().collect();

            for &(quant_mode, sym_q8) in &[
                (Inkling2MoeQuantMode::Nvfp4, false),
                (Inkling2MoeQuantMode::Q8, true),
            ] {
                let (gu_w, gu_s, gu_aux, dn_w, dn_s, dn_aux, dn_outer) = match quant_mode {
                    Inkling2MoeQuantMode::Nvfp4 => (
                        &nv_gu_w,
                        &nv_gu_s,
                        Some(&nv_gu_outer),
                        &nv_dn_w,
                        &nv_dn_s,
                        None,
                        Some(&nv_dn_outer),
                    ),
                    Inkling2MoeQuantMode::Q8 => {
                        (&q8_gu_w, &q8s_gu_s, None, &q8_dn_w, &q8s_dn_s, None, None)
                    }
                    _ => unreachable!(),
                };

                let (topk, gamma) =
                    inkling2_moe_route(&logits, Some(&router_bias), dn_outer, top_k, route_scale)
                        .unwrap();

                for &interleaved in &[false, true] {
                    // 1. Independent M=1 SIMD reference (row-by-row; M=1 never runs unified_nax_m16!)
                    let mut m1_rows = Vec::with_capacity(rows);
                    for row in 0..rows {
                        let xr = x
                            .slice(&[row as i64, 0], &[(row + 1) as i64, d as i64])
                            .unwrap();
                        let kr = topk
                            .slice(&[row as i64, 0], &[(row + 1) as i64, top_k as i64])
                            .unwrap();
                        let gr = gamma
                            .slice(&[row as i64, 0], &[(row + 1) as i64, top_k as i64])
                            .unwrap();
                        let mr = inkling2_grouped_moe(
                            &xr,
                            &kr,
                            &gr,
                            gu_w,
                            gu_s,
                            gu_aux,
                            dn_w,
                            dn_s,
                            dn_aux,
                            quant_mode,
                            quant_mode,
                            interleaved,
                            gate_cap,
                            up_cap,
                            true,
                        )
                        .unwrap();
                        m1_rows.push(mr);
                    }
                    let m1_refs: Vec<&MxArray> = m1_rows.iter().collect();
                    let moe_simd_ref = MxArray::concatenate_many(m1_refs, Some(0)).unwrap();
                    let (y_simd_ref, hist_simd_ref) = inkling2_sconv_k4_ragged(
                        &moe_simd_ref,
                        &post_conv_w,
                        None,
                        Some(&cu_arr),
                        Some(&res),
                        None,
                        &h_refs,
                        num_seqs,
                        false,
                    )
                    .unwrap();

                    // 2. Unified m16 via `inkling2_grouped_moe` AND `inkling2_grouped_moe_fused`
                    let moe_grouped = inkling2_grouped_moe(
                        &x,
                        &topk,
                        &gamma,
                        gu_w,
                        gu_s,
                        gu_aux,
                        dn_w,
                        dn_s,
                        dn_aux,
                        quant_mode,
                        quant_mode,
                        interleaved,
                        gate_cap,
                        up_cap,
                        true,
                    )
                    .unwrap();
                    let (y_grouped, hist_grouped) = inkling2_sconv_k4_ragged(
                        &moe_grouped,
                        &post_conv_w,
                        None,
                        Some(&cu_arr),
                        Some(&res),
                        None,
                        &h_refs,
                        num_seqs,
                        false,
                    )
                    .unwrap();
                    let (y_fused, hist_fused, tape_fused) = inkling2_grouped_moe_fused(
                        &x,
                        &logits,
                        Some(&router_bias),
                        dn_outer,
                        gu_w,
                        gu_s,
                        gu_aux,
                        dn_w,
                        dn_s,
                        dn_aux,
                        &post_conv_w,
                        Some(&res),
                        cu,
                        &h_refs,
                        num_seqs,
                        false,
                        top_k,
                        route_scale,
                        quant_mode,
                        quant_mode,
                        interleaved,
                        gate_cap,
                        up_cap,
                        true,
                        true,
                        false,
                    )
                    .unwrap();
                    let tape_fused = tape_fused.expect("tape requested");

                    // 2a. `grouped_moe_fused` MUST be 0-ULP bit-exact vs `grouped_moe` + `sconv`.
                    assert_eq!(
                        y_fused.to_float32().unwrap().as_ref(),
                        y_grouped.to_float32().unwrap().as_ref(),
                        "unified_m16 fused vs grouped y mismatch (mode={quant_mode:?}, sym={sym_q8}, il={interleaved}, M={rows})"
                    );
                    assert_eq!(
                        hist_fused.to_float32().unwrap().as_ref(),
                        hist_grouped.to_float32().unwrap().as_ref(),
                        "unified_m16 fused vs grouped hist mismatch (mode={quant_mode:?}, sym={sym_q8}, il={interleaved}, M={rows})"
                    );
                    assert_eq!(
                        tape_fused.to_float32().unwrap().as_ref(),
                        moe_grouped.to_float32().unwrap().as_ref(),
                        "unified_m16 fused vs grouped tape mismatch (mode={quant_mode:?}, sym={sym_q8}, il={interleaved}, M={rows})"
                    );

                    // 2b. Compare unified_m16 outputs (`tape`, `y`, `hist`) against independent M=1 SIMD ref!
                    for (tensor_name, got_arr, ref_arr) in [
                        ("tape", &tape_fused, &moe_simd_ref),
                        ("y", &y_fused, &y_simd_ref),
                        ("hist", &hist_fused, &hist_simd_ref),
                    ] {
                        let gv = got_arr.to_float32().unwrap();
                        let rv = ref_arr.to_float32().unwrap();
                        assert!(
                            gv.iter().all(|v| v.is_finite()),
                            "unified_m16 produced non-finite {tensor_name} (mode={quant_mode:?}, il={interleaved}, M={rows})"
                        );
                        let mut max_abs = 0.0_f32;
                        let mut max_rel = 0.0_f32;
                        let mut max_ulp = 0u32;
                        let mut max_near_zero_abs = 0.0_f32;
                        let mut sum_sq = 0.0_f64;
                        let max_ref = rv.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                        let ulp_floor = (0.1 * max_ref).max(0.25);
                        for (&a, &b) in gv.iter().zip(rv.iter()) {
                            let ae = (a - b).abs();
                            max_abs = max_abs.max(ae);
                            let denom = a.abs().max(b.abs()).max(1.0_f32);
                            max_rel = max_rel.max(ae / denom);
                            sum_sq += f64::from(ae) * f64::from(ae);
                            if b.abs() >= ulp_floor {
                                max_ulp = max_ulp.max(bf16_ulp_dist(a, b));
                            } else {
                                max_near_zero_abs = max_near_zero_abs.max(ae);
                            }
                        }
                        let rmse = (sum_sq / gv.len().max(1) as f64).sqrt() as f32;
                        eprintln!(
                            "  [unified_m16 {quant_mode:?} il={interleaved} M={rows:2} {tensor_name:4}] max_ref={max_ref:.4} max_abs={max_abs:.5} max_rel={max_rel:.5} rmse={rmse:.6} max_bf16_ulp={max_ulp}"
                        );
                        assert!(
                            max_ulp <= 2
                                && max_near_zero_abs <= 0.02
                                && max_abs <= 0.02
                                && max_rel <= 0.02
                                && rmse <= 0.005,
                            "unified_m16 {tensor_name} accuracy exceeded bound (mode={quant_mode:?}, sym={sym_q8}, il={interleaved}, M={rows}): max_abs={max_abs}, max_rel={max_rel}, rmse={rmse}, max_bf16_ulp={max_ulp}, near_zero={max_near_zero_abs}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn inkling2_paged_attention_mixed_width_one_token_lane_batch_invariant() {
        if !gpu_paged_available() {
            return;
        }
        let num_q_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 32usize;
        let rel_extent = 1024usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        // Real Inkling-2-Mini geometry (`head_dim = 128`, `block_size = 32`, `group = 3`,
        // `num_kv_heads = 8`, `num_q_heads = 24`) across both BF16 and INT8-KTM KV pools,
        // global (`swa = 0`) and sliding-window (`swa = 128`), and both short (Scalar V1 +
        // TC splits=1) and long (Scalar V2 + TC Split-K splits>1) contexts.
        // Verifies true per-lane dispatch: BOTH the 1-token AR lane AND the 4-token speculative
        // lane stay 0-ULP bit-for-bit identical in BOTH attention output AND LSE (`write_lse=true`)
        // whether executed solo or mixed together in either lane order.
        let mut cases: Vec<(Inkling2KvDtype, usize, usize, usize, bool)> = vec![
            (Inkling2KvDtype::Bf16, 0, 96, 160, true),
            (Inkling2KvDtype::Int8, 0, 96, 160, true),
            (Inkling2KvDtype::Bf16, 128, 96, 160, true),
            (Inkling2KvDtype::Int8, 128, 96, 160, true),
            (Inkling2KvDtype::Bf16, 0, 640, 640, false),
            (Inkling2KvDtype::Int8, 0, 640, 640, false),
        ];
        if crate::accelerator::cuda_ops_available() {
            // Cross-regime on CUDA: short 1-token AR lane (Scalar V1, <=512) beside a long
            // 4-token speculative lane (TC Split-K, >512) must keep both lanes bit-exact to solo!
            cases.push((Inkling2KvDtype::Bf16, 0, 96, 640, false));
            cases.push((Inkling2KvDtype::Int8, 0, 96, 640, false));
        }

        for &(kv_dtype, swa, ctx_ar, ctx_spec, check_cpu_ref) in &cases {
            let mut rng = Rng(0xBADC_0FFE
                + (kv_dtype as u64) * 97
                + swa as u64
                + ctx_ar as u64 * 13
                + ctx_spec as u64 * 31);
            let nb_ar = ctx_ar.div_ceil(block_size);
            let nb_spec = ctx_spec.div_ceil(block_size);
            let max_blocks = nb_ar.max(nb_spec);
            let num_blocks = nb_ar + nb_spec + 2; // block 0 and last block are NaN sentinels

            let mut pool = build_pool(kv_dtype, block_size, num_kv_heads, head_dim, num_blocks);
            let bt_ar: Vec<i32> = (1..=(nb_ar as i32)).collect();
            let bt_spec: Vec<i32> =
                ((nb_ar as i32 + 1)..=(nb_ar as i32 + nb_spec as i32)).collect();

            let mut populate_lane = |ctx: usize, bt: &[i32]| -> (Vec<f32>, Vec<f32>) {
                let mut slots = Vec::with_capacity(ctx);
                for tok in 0..ctx {
                    let phys = bt[tok / block_size] as usize;
                    slots.push((phys * block_size + tok % block_size) as i64);
                }
                let k_arr = MxArray::from_float32(
                    &rng.vec(ctx * num_kv_heads * head_dim, 0.4),
                    &[ctx as i64, num_kv_heads as i64, head_dim as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let v_arr = MxArray::from_float32(
                    &rng.vec(ctx * num_kv_heads * head_dim, 0.4),
                    &[ctx as i64, num_kv_heads as i64, head_dim as i64],
                )
                .unwrap()
                .astype(DType::BFloat16)
                .unwrap();
                let k_ref = k_arr.to_float32().unwrap().to_vec();
                let v_ref = v_arr.to_float32().unwrap().to_vec();
                store_kv(
                    &mut pool,
                    &k_arr,
                    &v_arr,
                    &slots,
                    block_size,
                    num_kv_heads,
                    head_dim,
                    kv_dtype,
                );
                (k_ref, v_ref)
            };
            let (_k_ar, _v_ar) = populate_lane(ctx_ar, &bt_ar);
            let (k_spec, v_spec) = populate_lane(ctx_spec, &bt_spec);

            let q_ar = MxArray::from_float32(
                &rng.vec(num_q_heads * head_dim, 0.45),
                &[1, num_q_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let q_spec = MxArray::from_float32(
                &rng.vec(4 * num_q_heads * head_dim, 0.45),
                &[4, num_q_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let rel_ar = MxArray::from_float32(
                &rng.vec(num_q_heads * rel_extent, 0.5),
                &[1, num_q_heads as i64, rel_extent as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let rel_spec = MxArray::from_float32(
                &rng.vec(4 * num_q_heads * rel_extent, 0.5),
                &[4, num_q_heads as i64, rel_extent as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

            // 1a. Solo 1-token autoregressive lane (write_lse = true).
            let mut bt_ar_solo_flat = vec![(num_blocks - 1) as i32; max_blocks];
            bt_ar_solo_flat[..nb_ar].copy_from_slice(&bt_ar);
            let bt_ar_solo =
                MxArray::from_int32(&bt_ar_solo_flat, &[1, max_blocks as i64]).unwrap();
            let sl_ar_solo = MxArray::from_int32(&[ctx_ar as i32], &[1]).unwrap();
            let cu_ar_solo = MxArray::from_int32(&[0, 1], &[2]).unwrap();
            let (solo_ar_out, solo_ar_lse) = inkling2_paged_attention(
                &q_ar,
                &pool.k_pool,
                &pool.v_pool,
                &bt_ar_solo,
                &sl_ar_solo,
                &cu_ar_solo,
                &pool.k_scale,
                &pool.v_scale,
                Some(&rel_ar),
                scale,
                swa as i32,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                kv_dtype,
                None,
            )
            .unwrap();
            let solo_ar_out_bits: Vec<u32> = solo_ar_out
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let solo_ar_lse_bits: Vec<u32> = solo_ar_lse
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();

            // 1b. Solo 4-token speculative lane (write_lse = true).
            let mut bt_spec_solo_flat = vec![(num_blocks - 1) as i32; max_blocks];
            bt_spec_solo_flat[..nb_spec].copy_from_slice(&bt_spec);
            let bt_spec_solo =
                MxArray::from_int32(&bt_spec_solo_flat, &[1, max_blocks as i64]).unwrap();
            let sl_spec_solo = MxArray::from_int32(&[ctx_spec as i32], &[1]).unwrap();
            let cu_spec_solo = MxArray::from_int32(&[0, 4], &[2]).unwrap();
            let (solo_spec_out, solo_spec_lse) = inkling2_paged_attention(
                &q_spec,
                &pool.k_pool,
                &pool.v_pool,
                &bt_spec_solo,
                &sl_spec_solo,
                &cu_spec_solo,
                &pool.k_scale,
                &pool.v_scale,
                Some(&rel_spec),
                scale,
                swa as i32,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                kv_dtype,
                None,
            )
            .unwrap();
            let solo_spec_out_bits: Vec<u32> = solo_spec_out
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let solo_spec_lse_bits: Vec<u32> = solo_spec_lse
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();

            // 2. Mixed batch: [1-token AR lane, 4-token speculative lane] AND reversed order
            //    [4-token speculative lane, 1-token AR lane].
            //    BOTH directions must be 0-ULP bit-exact for BOTH attention output AND LSE!
            for ar_first in [true, false] {
                let (q_mix, rel_mix, seq_lens_mix, cu_mix, ar_row, spec_row, bt_mix_flat) =
                    if ar_first {
                        let mut bt = vec![(num_blocks - 1) as i32; 2 * max_blocks];
                        bt[..nb_ar].copy_from_slice(&bt_ar);
                        bt[max_blocks..max_blocks + nb_spec].copy_from_slice(&bt_spec);
                        (
                            MxArray::concatenate_many(vec![&q_ar, &q_spec], Some(0)).unwrap(),
                            MxArray::concatenate_many(vec![&rel_ar, &rel_spec], Some(0)).unwrap(),
                            [ctx_ar as i32, ctx_spec as i32],
                            [0, 1, 5],
                            0usize,
                            1usize,
                            bt,
                        )
                    } else {
                        let mut bt = vec![(num_blocks - 1) as i32; 2 * max_blocks];
                        bt[..nb_spec].copy_from_slice(&bt_spec);
                        bt[max_blocks..max_blocks + nb_ar].copy_from_slice(&bt_ar);
                        (
                            MxArray::concatenate_many(vec![&q_spec, &q_ar], Some(0)).unwrap(),
                            MxArray::concatenate_many(vec![&rel_spec, &rel_ar], Some(0)).unwrap(),
                            [ctx_spec as i32, ctx_ar as i32],
                            [0, 4, 5],
                            4usize,
                            0usize,
                            bt,
                        )
                    };
                let bt_mix = MxArray::from_int32(&bt_mix_flat, &[2, max_blocks as i64]).unwrap();
                let sl_mix = MxArray::from_int32(&seq_lens_mix, &[2]).unwrap();
                let cu_mix_arr = MxArray::from_int32(&cu_mix, &[3]).unwrap();

                let (mix_out, mix_lse) = inkling2_paged_attention(
                    &q_mix,
                    &pool.k_pool,
                    &pool.v_pool,
                    &bt_mix,
                    &sl_mix,
                    &cu_mix_arr,
                    &pool.k_scale,
                    &pool.v_scale,
                    Some(&rel_mix),
                    scale,
                    swa as i32,
                    rel_extent as i32,
                    block_size as i32,
                    num_q_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    kv_dtype,
                    None,
                )
                .unwrap();

                let out_stride = num_q_heads * head_dim;
                let lse_stride = num_q_heads;
                let mix_out_f32 = mix_out.to_float32().unwrap();
                let mix_lse_f32 = mix_lse.to_float32().unwrap();

                let ar_out_bits: Vec<u32> = mix_out_f32
                    [ar_row * out_stride..(ar_row + 1) * out_stride]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let ar_lse_bits: Vec<u32> = mix_lse_f32
                    [ar_row * lse_stride..(ar_row + 1) * lse_stride]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    ar_out_bits, solo_ar_out_bits,
                    "1-token lane output must be 0-ULP bit-exact solo vs mixed with 4-token lane \
                     (dtype={kv_dtype:?}, swa={swa}, ctx_ar={ctx_ar}, ctx_spec={ctx_spec}, ar_first={ar_first})"
                );
                assert_eq!(
                    ar_lse_bits, solo_ar_lse_bits,
                    "1-token lane LSE must be 0-ULP bit-exact solo vs mixed with 4-token lane \
                     (dtype={kv_dtype:?}, swa={swa}, ctx_ar={ctx_ar}, ctx_spec={ctx_spec}, ar_first={ar_first})"
                );

                let spec_out_bits: Vec<u32> = mix_out_f32
                    [spec_row * out_stride..(spec_row + 4) * out_stride]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                let spec_lse_bits: Vec<u32> = mix_lse_f32
                    [spec_row * lse_stride..(spec_row + 4) * lse_stride]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(
                    spec_out_bits, solo_spec_out_bits,
                    "4-token speculative lane output must be 0-ULP bit-exact solo vs mixed with 1-token lane \
                     (dtype={kv_dtype:?}, swa={swa}, ctx_ar={ctx_ar}, ctx_spec={ctx_spec}, ar_first={ar_first})"
                );
                assert_eq!(
                    spec_lse_bits, solo_spec_lse_bits,
                    "4-token speculative lane LSE must be 0-ULP bit-exact solo vs mixed with 1-token lane \
                     (dtype={kv_dtype:?}, swa={swa}, ctx_ar={ctx_ar}, ctx_spec={ctx_spec}, ar_first={ar_first})"
                );
            }

            // 3. Homogeneous speculative verify (`span >= 4` on every active lane, plus an
            //    inactive `span == 0` lane) must stay 0-ULP bit-exact with solo 4-token verify
            //    and match CPU reference on short cases.
            let mut bt_spec_only = vec![(num_blocks - 1) as i32; 2 * max_blocks];
            bt_spec_only[..nb_spec].copy_from_slice(&bt_spec);
            bt_spec_only[max_blocks..max_blocks + nb_ar].copy_from_slice(&bt_ar);
            let bt_hom = MxArray::from_int32(&bt_spec_only, &[2, max_blocks as i64]).unwrap();
            let sl_hom = MxArray::from_int32(&[ctx_spec as i32, ctx_ar as i32], &[2]).unwrap();
            let cu_hom = MxArray::from_int32(&[0, 4, 4], &[3]).unwrap();
            let (hom_out, hom_lse) = inkling2_paged_attention(
                &q_spec,
                &pool.k_pool,
                &pool.v_pool,
                &bt_hom,
                &sl_hom,
                &cu_hom,
                &pool.k_scale,
                &pool.v_scale,
                Some(&rel_spec),
                scale,
                swa as i32,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                kv_dtype,
                None,
            )
            .unwrap();
            let hom_out_f32 = hom_out.to_float32().unwrap();
            let hom_lse_f32 = hom_lse.to_float32().unwrap();
            let hom_out_bits: Vec<u32> = hom_out_f32.iter().map(|v| v.to_bits()).collect();
            let hom_lse_bits: Vec<u32> = hom_lse_f32.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                hom_out_bits, solo_spec_out_bits,
                "homogeneous span>=4 with inactive peer output must match solo 4-token bit-for-bit \
                 (dtype={kv_dtype:?}, swa={swa}, ctx_ar={ctx_ar}, ctx_spec={ctx_spec})"
            );
            assert_eq!(
                hom_lse_bits, solo_spec_lse_bits,
                "homogeneous span>=4 with inactive peer LSE must match solo 4-token bit-for-bit \
                 (dtype={kv_dtype:?}, swa={swa}, ctx_ar={ctx_ar}, ctx_spec={ctx_spec})"
            );
            if check_cpu_ref {
                let (ref_spec_out, ref_spec_lse) = ref_varlen_attention(
                    &q_spec.to_float32().unwrap(),
                    &[k_spec],
                    &[v_spec],
                    &[0, 4],
                    &[ctx_spec as i32],
                    &rel_spec.to_float32().unwrap(),
                    rel_extent,
                    swa,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    scale,
                );
                let (out_tol, lse_tol) = match kv_dtype {
                    Inkling2KvDtype::Bf16 => (1e-2_f32, 1e-2_f32),
                    Inkling2KvDtype::Int8 => (2.5e-2_f32, 5e-2_f32),
                };
                let hom_out_diff = max_abs_diff(&hom_out_f32, &ref_spec_out);
                let hom_lse_diff = max_abs_diff(&hom_lse_f32, &ref_spec_lse);
                assert!(
                    hom_out_diff <= out_tol,
                    "homogeneous span>=4 with inactive peer out_diff={hom_out_diff} > {out_tol} (dtype={kv_dtype:?}, swa={swa})"
                );
                assert!(
                    hom_lse_diff <= lse_tol,
                    "homogeneous span>=4 with inactive peer lse_diff={hom_lse_diff} > {lse_tol} (dtype={kv_dtype:?}, swa={swa})"
                );
            }
        }
    }

    #[test]
    fn inkling2_paged_attention_cuda_tc_varlen_masks_nonfinite_v_without_nan_leak() {
        if !crate::accelerator::cuda_ops_available() {
            return;
        }
        let num_q_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 32usize;
        let rel_extent = 1024usize;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let span = 4usize;

        // Helper: populate a BF16 pool, optionally poison specific V token slots with NaN/+Inf,
        // run 4-token varlen attention (hitting CUDA TC varlen `ink2_paged_prefill_tc_cuda`),
        // and verify every row that cannot attend to the poisoned slots stays finite and matches
        // both the CPU reference and the clean GPU output.
        let run_bf16_case = |seed: u64,
                             ctx: usize,
                             swa: usize,
                             poison_toks: &[usize],
                             clean_rows: &[usize],
                             nan_rows: &[usize],
                             label: &str| {
            let mut rng = Rng(seed);
            let nb = ctx.div_ceil(block_size);
            let num_blocks = nb + 2;
            let bt: Vec<i32> = (1..=(nb as i32)).collect();
            let mut slots = Vec::with_capacity(ctx);
            for tok in 0..ctx {
                let phys = bt[tok / block_size] as usize;
                slots.push((phys * block_size + tok % block_size) as i64);
            }

            let k_arr = MxArray::from_float32(
                &rng.vec(ctx * num_kv_heads * head_dim, 0.4),
                &[ctx as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let v_clean_arr = MxArray::from_float32(
                &rng.vec(ctx * num_kv_heads * head_dim, 0.4),
                &[ctx as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let k_ref = k_arr.to_float32().unwrap().to_vec();
            let v_clean_ref = v_clean_arr.to_float32().unwrap().to_vec();

            let mut v_poisoned = v_clean_ref.clone();
            for &tok in poison_toks {
                for kh in 0..num_kv_heads {
                    let base = (tok * num_kv_heads + kh) * head_dim;
                    for d in 0..head_dim {
                        v_poisoned[base + d] = if d % 2 == 0 { f32::NAN } else { f32::INFINITY };
                    }
                }
            }
            let v_poison_arr = MxArray::from_float32(
                &v_poisoned,
                &[ctx as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();

            let mut clean_pool = build_pool(
                Inkling2KvDtype::Bf16,
                block_size,
                num_kv_heads,
                head_dim,
                num_blocks,
            );
            store_kv(
                &mut clean_pool,
                &k_arr,
                &v_clean_arr,
                &slots,
                block_size,
                num_kv_heads,
                head_dim,
                Inkling2KvDtype::Bf16,
            );
            let mut poison_pool = build_pool(
                Inkling2KvDtype::Bf16,
                block_size,
                num_kv_heads,
                head_dim,
                num_blocks,
            );
            store_kv(
                &mut poison_pool,
                &k_arr,
                &v_poison_arr,
                &slots,
                block_size,
                num_kv_heads,
                head_dim,
                Inkling2KvDtype::Bf16,
            );

            let q = MxArray::from_float32(
                &rng.vec(span * num_q_heads * head_dim, 0.45),
                &[span as i64, num_q_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let rel = MxArray::from_float32(
                &rng.vec(span * num_q_heads * rel_extent, 0.5),
                &[span as i64, num_q_heads as i64, rel_extent as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let bt_arr = MxArray::from_int32(&bt, &[1, nb as i64]).unwrap();
            let sl_arr = MxArray::from_int32(&[ctx as i32], &[1]).unwrap();
            let cu_arr = MxArray::from_int32(&[0, span as i32], &[2]).unwrap();

            let (clean_out, clean_lse) = inkling2_paged_attention(
                &q,
                &clean_pool.k_pool,
                &clean_pool.v_pool,
                &bt_arr,
                &sl_arr,
                &cu_arr,
                &clean_pool.k_scale,
                &clean_pool.v_scale,
                Some(&rel),
                scale,
                swa as i32,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                Inkling2KvDtype::Bf16,
                None,
            )
            .unwrap();
            let (poison_out, poison_lse) = inkling2_paged_attention(
                &q,
                &poison_pool.k_pool,
                &poison_pool.v_pool,
                &bt_arr,
                &sl_arr,
                &cu_arr,
                &poison_pool.k_scale,
                &poison_pool.v_scale,
                Some(&rel),
                scale,
                swa as i32,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                Inkling2KvDtype::Bf16,
                None,
            )
            .unwrap();

            let clean_out_f32 = clean_out.to_float32().unwrap();
            let poison_out_f32 = poison_out.to_float32().unwrap();
            let clean_lse_f32 = clean_lse.to_float32().unwrap();
            let poison_lse_f32 = poison_lse.to_float32().unwrap();
            let (ref_out, ref_lse) = ref_varlen_attention(
                &q.to_float32().unwrap(),
                &[k_ref],
                &[v_clean_ref],
                &[0, span as i32],
                &[ctx as i32],
                &rel.to_float32().unwrap(),
                rel_extent,
                swa,
                num_q_heads,
                num_kv_heads,
                head_dim,
                scale,
            );

            let out_stride = num_q_heads * head_dim;
            let lse_stride = num_q_heads;
            for &row in clean_rows {
                let p_slice = &poison_out_f32[row * out_stride..(row + 1) * out_stride];
                let c_slice = &clean_out_f32[row * out_stride..(row + 1) * out_stride];
                let r_slice = &ref_out[row * out_stride..(row + 1) * out_stride];
                assert!(
                    p_slice.iter().all(|v| v.is_finite()),
                    "{label}: masked non-finite V leaked into row {row}"
                );
                let ref_diff = max_abs_diff(p_slice, r_slice);
                let gpu_diff = max_abs_diff(p_slice, c_slice);
                assert!(
                    ref_diff <= 1e-2,
                    "{label}: row {row} ref_diff={ref_diff} > 1e-2"
                );
                assert!(
                    gpu_diff <= 1e-2,
                    "{label}: row {row} gpu_diff={gpu_diff} > 1e-2"
                );
                let p_lse = &poison_lse_f32[row * lse_stride..(row + 1) * lse_stride];
                let c_lse = &clean_lse_f32[row * lse_stride..(row + 1) * lse_stride];
                let r_lse = &ref_lse[row * lse_stride..(row + 1) * lse_stride];
                assert!(
                    p_lse.iter().all(|v| v.is_finite()),
                    "{label}: non-finite LSE leaked into row {row}"
                );
                assert!(max_abs_diff(p_lse, c_lse) <= 1e-4);
                assert!(max_abs_diff(p_lse, r_lse) <= 1e-2);
            }
            for &row in nan_rows {
                let p_slice = &poison_out_f32[row * out_stride..(row + 1) * out_stride];
                assert!(
                    p_slice.iter().any(|v| v.is_nan()),
                    "{label}: unmasked row {row} attending to NaN V slot must propagate NaN"
                );
            }
        };

        // 1. Causal masking: 4-token varlen query at positions 92..=95; future slot 95 holds
        //    NaN / +Inf in BF16 V. Earlier rows 0..=2 cannot attend to 95 and must stay finite
        //    and match the exact reference; row 3 attends to 95 and propagates NaN.
        run_bf16_case(
            0xC0DE_0001,
            96,
            0,
            &[95],
            &[0, 1, 2],
            &[3],
            "bf16-causal-future-v-nan",
        );

        // 2a. Sliding-window masking (swa = 128, ctx = 148, queries 144..=147): boundary tile
        //     lb=0 loads tokens 0..64 where tokens 0..=16 are expired for all 4 queries.
        //     Poisoned expired slots 5 and 10 must not corrupt any visible query row 0..=3.
        run_bf16_case(
            0xC0DE_0002,
            148,
            128,
            &[5, 10],
            &[0, 1, 2, 3],
            &[],
            "bf16-swa-expired-boundary-all-rows",
        );

        // 2b. Sliding-window partial boundary (swa = 128, ctx = 131, queries 127..=130):
        //     token 0 is visible ONLY to row 0 (pos=127) and expired for rows 1..=3 (pos=128..=130).
        //     Also exercises `cta_max_q_pos - k_start >= sliding_window` when `cta_min_q_pos`
        //     itself has no expired tokens in the tile!
        run_bf16_case(
            0xC0DE_0003,
            131,
            128,
            &[0],
            &[1, 2, 3],
            &[0],
            "bf16-swa-expired-boundary-partial-rows",
        );

        // 3. INT8 KTM `v_scale` masking: non-finite `v_scale` on a causally-masked future slot
        //    (pos=95) or an expired SWA slot (pos=5, swa=128, ctx=148) must not inject NaN into
        //    earlier/visible query rows via `0.0 * NaN` in `p_frag`.
        for &(ctx, swa, poison_tok, clean_rows) in &[
            (96usize, 0usize, 95usize, &[0usize, 1, 2][..]),
            (148usize, 128usize, 5usize, &[0usize, 1, 2, 3][..]),
        ] {
            let mut rng = Rng(0xC0DE_1000 + ctx as u64 + swa as u64);
            let nb = ctx.div_ceil(block_size);
            let num_blocks = nb + 2;
            let bt: Vec<i32> = (1..=(nb as i32)).collect();
            let mut slots = Vec::with_capacity(ctx);
            for tok in 0..ctx {
                let phys = bt[tok / block_size] as usize;
                slots.push((phys * block_size + tok % block_size) as i64);
            }
            let k_arr = MxArray::from_float32(
                &rng.vec(ctx * num_kv_heads * head_dim, 0.4),
                &[ctx as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let v_arr = MxArray::from_float32(
                &rng.vec(ctx * num_kv_heads * head_dim, 0.4),
                &[ctx as i64, num_kv_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let mut pool = build_pool(
                Inkling2KvDtype::Int8,
                block_size,
                num_kv_heads,
                head_dim,
                num_blocks,
            );
            store_kv(
                &mut pool,
                &k_arr,
                &v_arr,
                &slots,
                block_size,
                num_kv_heads,
                head_dim,
                Inkling2KvDtype::Int8,
            );
            let mut poisoned_v_scale = pool.v_scale.to_float32().unwrap().to_vec();
            let phys = bt[poison_tok / block_size] as usize;
            let off = poison_tok % block_size;
            for kh in 0..num_kv_heads {
                let idx = (phys * num_kv_heads + kh) * block_size + off;
                poisoned_v_scale[idx] = if kh % 2 == 0 { f32::NAN } else { f32::INFINITY };
            }
            let poisoned_v_scale_arr = MxArray::from_float32(
                &poisoned_v_scale,
                &[num_blocks as i64, num_kv_heads as i64, block_size as i64],
            )
            .unwrap();

            let q = MxArray::from_float32(
                &rng.vec(span * num_q_heads * head_dim, 0.45),
                &[span as i64, num_q_heads as i64, head_dim as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let rel = MxArray::from_float32(
                &rng.vec(span * num_q_heads * rel_extent, 0.5),
                &[span as i64, num_q_heads as i64, rel_extent as i64],
            )
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap();
            let bt_arr = MxArray::from_int32(&bt, &[1, nb as i64]).unwrap();
            let sl_arr = MxArray::from_int32(&[ctx as i32], &[1]).unwrap();
            let cu_arr = MxArray::from_int32(&[0, span as i32], &[2]).unwrap();

            let (clean_out, _) = inkling2_paged_attention(
                &q,
                &pool.k_pool,
                &pool.v_pool,
                &bt_arr,
                &sl_arr,
                &cu_arr,
                &pool.k_scale,
                &pool.v_scale,
                Some(&rel),
                scale,
                swa as i32,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                Inkling2KvDtype::Int8,
                None,
            )
            .unwrap();
            let (poison_out, _) = inkling2_paged_attention(
                &q,
                &pool.k_pool,
                &pool.v_pool,
                &bt_arr,
                &sl_arr,
                &cu_arr,
                &pool.k_scale,
                &poisoned_v_scale_arr,
                Some(&rel),
                scale,
                swa as i32,
                rel_extent as i32,
                block_size as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                Inkling2KvDtype::Int8,
                None,
            )
            .unwrap();
            let clean_f32 = clean_out.to_float32().unwrap();
            let poison_f32 = poison_out.to_float32().unwrap();
            let out_stride = num_q_heads * head_dim;
            for &row in clean_rows {
                let p_slice = &poison_f32[row * out_stride..(row + 1) * out_stride];
                let c_slice = &clean_f32[row * out_stride..(row + 1) * out_stride];
                assert!(
                    p_slice.iter().all(|v| v.is_finite()),
                    "int8 masked v_scale NaN leaked into row {row} (ctx={ctx}, swa={swa})"
                );
                let p_bits: Vec<u32> = p_slice.iter().map(|v| v.to_bits()).collect();
                let c_bits: Vec<u32> = c_slice.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    p_bits, c_bits,
                    "int8 masked v_scale NaN must leave visible row {row} bit-exact (ctx={ctx}, swa={swa})"
                );
            }
        }
    }
}
