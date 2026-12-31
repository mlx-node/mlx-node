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
    #[cfg(any(test, feature = "test-hooks"))]
    {
        // Tests may toggle thread-local fault hooks (`mlx_inkling2_paged_prefill_test_set_force_no_swa`);
        // the C++ side already caches the underlying hardware/library probes.
        // SAFETY: nullary FFI query that catches internally.
        unsafe { mlx_sys::mlx_inkling2_paged_prefill_mpp_supported() }
    }
    #[cfg(not(any(test, feature = "test-hooks")))]
    {
        static SUPPORTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            // SAFETY: nullary FFI query that catches internally.
            unsafe { mlx_sys::mlx_inkling2_paged_prefill_mpp_supported() }
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn inkling2_paged_attention_ex_tree_validated(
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
    block_table_validated: bool,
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
        if block_table_validated {
            mlx_sys::mlx_inkling2_paged_attention_forward_validated(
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
                true,
                &mut out_attn,
                out_lse_ptr,
            )
        } else {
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
        }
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
    inkling2_paged_attention_ex_tree_validated(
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
        tree_rows,
        live_blocks,
        false,
    )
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

#[allow(clippy::too_many_arguments)]
pub(super) fn inkling2_paged_prefill_attention_ex_tree_validated(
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
    block_table_validated: bool,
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
        if block_table_validated {
            mlx_sys::mlx_inkling2_paged_prefill_attention_forward_validated(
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
                true,
                &mut out_attn,
                out_lse_ptr,
                &mut out_ws,
            )
        } else {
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
        }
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
    inkling2_paged_prefill_attention_ex_tree_validated(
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
        tree_rows,
        live_blocks,
        false,
    )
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
