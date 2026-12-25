//! Backend-neutral in-place KV cache row-store & ring-window tail-store facades.

mod cuda;
mod metal;

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::accelerator::{ActiveBackend, active_backend};
use crate::array::MxArray;

/// Write 2 KV tensors (`[K, V]`) at `offsets` in place into preallocated cache buffers.
/// Returns `Ok(Some([new_k_buf, new_v_buf]))` when the GPU primitive ran, or `Ok(None)`
/// on CPU / unsupported geometry so the caller falls back to `slice_update`.
#[inline]
pub(crate) fn store_kv_pair(
    dst_k: &MxArray,
    dst_v: &MxArray,
    src_k: &MxArray,
    src_v: &MxArray,
    offset: i32,
) -> Result<Option<(MxArray, MxArray)>> {
    match active_backend() {
        ActiveBackend::MetalGpu | ActiveBackend::CudaGpu => {
            let dst = [dst_k.as_raw_ptr(), dst_v.as_raw_ptr()];
            let src = [src_k.as_raw_ptr(), src_v.as_raw_ptr()];
            let offsets = [offset; 2];
            let mut out = [std::ptr::null_mut(); 2];
            let ok = unsafe {
                sys::mlx_kv_store_rows(
                    2,
                    dst.as_ptr(),
                    src.as_ptr(),
                    offsets.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            if ok && !out[0].is_null() && !out[1].is_null() {
                Ok(Some((
                    MxArray::from_handle(out[0], "kv_store_rows:keys")?,
                    MxArray::from_handle(out[1], "kv_store_rows:values")?,
                )))
            } else {
                Ok(None)
            }
        }
        ActiveBackend::Cpu => Ok(None),
    }
}

/// Write a single 2D `[cap, D]` table slice `[add, D]` at `offset` in place
/// into a preallocated cache buffer without COW copies or mutating sibling
/// `Arc<MxHandle>` clones.
#[inline]
pub(crate) fn store_rows_2d(dst: &MxArray, src: &MxArray, offset: i32) -> Result<Option<MxArray>> {
    match active_backend() {
        ActiveBackend::MetalGpu | ActiveBackend::CudaGpu => {
            let cap = dst.shape_at(0)?;
            let dim = dst.shape_at(1)?;
            let add = src.shape_at(0)?;
            let dst4 = dst.reshape(&[1, 1, cap, dim])?;
            let src4 = src.reshape(&[1, 1, add, dim])?;
            let dst_ptrs = [dst4.as_raw_ptr()];
            let src_ptrs = [src4.as_raw_ptr()];
            let offsets = [offset];
            let mut out = [std::ptr::null_mut()];
            let ok = unsafe {
                sys::mlx_kv_store_rows(
                    1,
                    dst_ptrs.as_ptr(),
                    src_ptrs.as_ptr(),
                    offsets.as_ptr(),
                    out.as_mut_ptr(),
                )
            };
            if ok && !out[0].is_null() {
                let updated = MxArray::from_handle(out[0], "kv_store_rows:index_keys")?;
                Ok(Some(updated.reshape(&[cap, dim])?))
            } else {
                Ok(None)
            }
        }
        ActiveBackend::Cpu => Ok(None),
    }
}

/// Write multiple 2D `[cap_i, D_i]` table slices `[add_i, D_i]` at `offsets[i]`
/// in place in ONE batched `sys::mlx_kv_store_rows` primitive dispatch across
/// all slabs (e.g. `3 * B` `(K, V, K_idx)` slabs in batched MTP commit).
///
/// Returns `Ok(Some(updated_2d_slabs))` when the batched GPU primitive ran,
/// or `Ok(None)` on CPU / unsupported backend / empty / `> 256` slabs so the
/// caller falls back cleanly to per-slab writes.
#[inline]
pub(crate) fn store_rows_2d_batch(
    entries: &[(&MxArray, &MxArray, i32)],
) -> Result<Option<Vec<MxArray>>> {
    if entries.is_empty() || entries.len() > 256 {
        return Ok(None);
    }
    match active_backend() {
        ActiveBackend::MetalGpu | ActiveBackend::CudaGpu => {
            let n = entries.len();
            let mut dims = Vec::with_capacity(n);
            let mut dst4s = Vec::with_capacity(n);
            let mut src4s = Vec::with_capacity(n);
            let mut offsets = Vec::with_capacity(n);
            for &(dst, src, offset) in entries {
                let cap = dst.shape_at(0)?;
                let dim = dst.shape_at(1)?;
                let add = src.shape_at(0)?;
                dims.push((cap, dim));
                dst4s.push(dst.reshape(&[1, 1, cap, dim])?);
                src4s.push(src.reshape(&[1, 1, add, dim])?);
                offsets.push(offset);
            }
            let dst_ptrs: Vec<*mut sys::mlx_array> =
                dst4s.iter().map(MxArray::as_raw_ptr).collect();
            let src_ptrs: Vec<*mut sys::mlx_array> =
                src4s.iter().map(MxArray::as_raw_ptr).collect();
            let mut out_ptrs = vec![std::ptr::null_mut(); n];
            let ok = unsafe {
                sys::mlx_kv_store_rows(
                    n as i32,
                    dst_ptrs.as_ptr(),
                    src_ptrs.as_ptr(),
                    offsets.as_ptr(),
                    out_ptrs.as_mut_ptr(),
                )
            };
            if ok && out_ptrs.iter().all(|p| !p.is_null()) {
                // Wrap every owned C++ handle before reshaping so an error
                // midway through never leaks subsequent raw handles.
                let mut wrapped = Vec::with_capacity(n);
                for (idx, ptr) in out_ptrs.iter().copied().enumerate() {
                    match MxArray::from_handle(ptr, "kv_store_rows:batch_2d") {
                        Ok(arr) => wrapped.push(arr),
                        Err(err) => {
                            for &rem in &out_ptrs[idx + 1..] {
                                if !rem.is_null() {
                                    unsafe { sys::mlx_array_delete(rem) };
                                }
                            }
                            return Err(err);
                        }
                    }
                }
                let mut results = Vec::with_capacity(n);
                for (arr, (cap, dim)) in wrapped.into_iter().zip(dims) {
                    results.push(arr.reshape(&[cap, dim])?);
                }
                Ok(Some(results))
            } else {
                for ptr in out_ptrs {
                    if !ptr.is_null() {
                        unsafe { sys::mlx_array_delete(ptr) };
                    }
                }
                Ok(None)
            }
        }
        ActiveBackend::Cpu => Ok(None),
    }
}

/// Write new K/V rows into the compiled draft ring-window tail in place.
/// `window` holds `[full_k, full_v, view_k, view_v]`.
#[inline]
pub(crate) fn store_window_tail(
    window: &[MxArray],
    keys: &MxArray,
    values: &MxArray,
) -> Result<Option<Vec<MxArray>>> {
    let [full_k, full_v, view_k, view_v] = window else {
        return Err(Error::from_reason(
            "compiled draft window expects full K/V and two views",
        ));
    };
    let window = [full_k, full_v, view_k, view_v];
    match active_backend() {
        ActiveBackend::MetalGpu => metal::store_window_tail(window, keys, values),
        ActiveBackend::CudaGpu => cuda::store_window_tail(window, keys, values),
        ActiveBackend::Cpu => Ok(None),
    }
}

/// Write new batched `[N, H, T, D]` K/V rows into `N` compiled draft
/// ring-window tails in ONE GPU dispatch (`windows` holds `4 * N` arrays:
/// `[full_k_0, full_v_0, view_k_0, view_v_0, ...]`).
#[inline]
pub(crate) fn store_window_tail_batched(
    windows: &[MxArray],
    block_keys: &MxArray,
    block_values: &MxArray,
    n: usize,
) -> Result<Option<Vec<MxArray>>> {
    match active_backend() {
        ActiveBackend::MetalGpu => {
            metal::store_window_tail_batched(windows, block_keys, block_values, n)
        }
        ActiveBackend::CudaGpu => {
            cuda::store_window_tail_batched(windows, block_keys, block_values, n)
        }
        ActiveBackend::Cpu => Ok(None),
    }
}

/// Fused CUDA QK-Norm + non-traditional partial RoPE + in-place KV cache store.
///
/// Inputs `q_in` (`[B, T, Hq, D]`), `k_in` / `v_in` (`[B, T, Hkv, D]`),
/// `q_norm_w` / `k_norm_w` (`[D]`), and preallocated cache buffers
/// `k_cache` / `v_cache` (`[B, Hkv, cap, D]`) must all be BF16.
///
/// Returns `Ok(Some((q_out, new_k_cache, new_v_cache)))` where `q_out` is
/// `[B, Hq, T, D]` (SDPA layout) and `new_k_cache` / `new_v_cache` alias the
/// updated cache buffers, or `Ok(None)` on non-CUDA / unsupported geometry so
/// the caller falls back to the unfused path.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn qk_norm_rope_kv_store(
    q_in: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    k_cache: &MxArray,
    v_cache: &MxArray,
    eps: f32,
    rope_dims: i32,
    rope_base: f32,
    rope_scale: f32,
    offset: i32,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::qk_norm_rope_kv_store(
            q_in, k_in, v_in, q_norm_w, k_norm_w, k_cache, v_cache, eps, rope_dims, rope_base,
            rope_scale, offset,
        ),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Tree-RoPE variant of fused CUDA QK-Norm + non-traditional partial RoPE +
/// in-place KV cache store. RoPE position for token `t` is `offset + depths[t]`,
/// while KV store writes at slot `offset + t`.
#[inline]
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn qk_norm_rope_kv_store_tree(
    q_in: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    k_cache: &MxArray,
    v_cache: &MxArray,
    depths: &MxArray,
    eps: f32,
    rope_dims: i32,
    rope_base: f32,
    rope_scale: f32,
    offset: i32,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::qk_norm_rope_kv_store_tree(
            q_in, k_in, v_in, q_norm_w, k_norm_w, k_cache, v_cache, depths, eps, rope_dims,
            rope_base, rope_scale, offset,
        ),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Explicit-positions variant of fused CUDA QK-Norm + non-traditional partial RoPE +
/// in-place KV cache store. RoPE position for `(b, t)` is `positions[b, t]` (`int32[B, T]`),
/// while KV store writes at slot `offset + t`. When `precise_f32` is `true`, QK RMSNorm
/// runs in FP32 with FP32 weights before casting back to BF16.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn qk_norm_rope_kv_store_positions(
    q_in: &MxArray,
    k_in: &MxArray,
    v_in: &MxArray,
    q_norm_w: &MxArray,
    k_norm_w: &MxArray,
    k_cache: &MxArray,
    v_cache: &MxArray,
    positions: &MxArray,
    offset: i32,
    eps: f32,
    rope_dims: i32,
    rope_base: f32,
    rope_scale: f32,
    precise_f32: bool,
) -> Result<Option<(MxArray, MxArray, MxArray)>> {
    match active_backend() {
        ActiveBackend::CudaGpu => cuda::qk_norm_rope_kv_store_positions(
            q_in,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            k_cache,
            v_cache,
            positions,
            offset,
            eps,
            rope_dims,
            rope_base,
            rope_scale,
            precise_f32,
        ),
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}

/// Race-free in-place CUDA KV cache row compaction for tree acceptance (`keep <= 16`).
/// Copies `cache[:, :, base_offset + accepted_nodes[r], :] -> cache[:, :, base_offset + r, :]`
/// for both K and V, returning aliased cache handles.
#[inline]
#[allow(dead_code)]
pub(crate) fn kv_compact_rows(
    k_cache: &MxArray,
    v_cache: &MxArray,
    base_offset: i32,
    accepted_nodes: &MxArray,
) -> Result<Option<(MxArray, MxArray)>> {
    match active_backend() {
        ActiveBackend::CudaGpu => {
            cuda::kv_compact_rows(k_cache, v_cache, base_offset, accepted_nodes)
        }
        ActiveBackend::MetalGpu | ActiveBackend::Cpu => Ok(None),
    }
}
