//! Generic `mlx::core::compile` bridge.
//!
//! [`invoke_compiled_graph`] registers a Rust graph builder under a stable
//! `fn_id` and calls its compiled form. The first invoke for an id traces the
//! builder on tracer arrays (fusion + tape recording); later invokes on the
//! same thread replay the fused tape with fresh inputs and never run Rust
//! code again — per-cycle graph construction collapses to one FFI call plus
//! `compile_replace` in C++.
//!
//! Builder contract (traced once per `fn_id`/shape-signature):
//! - MUST be a pure function of `inputs` — no `eval`/`item`/`to_*` reads, no
//!   mutation of outside state, no host-integer reads that vary per call
//!   (pass such values as array inputs instead).
//! - MUST return exactly `n_outputs` arrays.
//! - Captured non-input arrays (weights) become tape constants: materialize
//!   them BEFORE the first invoke or their producer chains bake into the
//!   tape and recompute every call.
//!
//! With `shapeless = true`, input *shapes* leave the cache key — only valid
//! when no traced node bakes a shape-derived host int (see `mlx/compile.cpp`
//! `CompilerCache::find`). `MLX_DISABLE_COMPILE` (MLX built-in) and any
//! caller-side kill-switch keep an eager fallback path.

use std::ffi::c_void;

use mlx_sys as sys;
use napi::bindgen_prelude::*;

use crate::array::MxArray;

pub type BuilderFn<'a> = dyn FnMut(&[MxArray]) -> Result<Vec<MxArray>> + 'a;

struct BuilderCtx<'a> {
    builder: &'a mut BuilderFn<'a>,
    err: Option<String>,
}

unsafe extern "C" fn builder_trampoline(
    ctx: *mut c_void,
    inputs: *const *const sys::mlx_array,
    n_inputs: usize,
    outputs: *mut *mut sys::mlx_array,
    n_outputs: usize,
) -> bool {
    let ctx = unsafe { &mut *(ctx as *mut BuilderCtx<'_>) };
    // Wrap each traced input: the C++ side allocated owning copies for the
    // builder, so `from_handle` ownership is correct. Null input = FFI bug.
    let mut wrapped = Vec::with_capacity(n_inputs);
    for i in 0..n_inputs {
        let ptr = unsafe { *inputs.add(i) };
        if ptr.is_null() {
            ctx.err = Some("compiled graph builder received a null input".into());
            return false;
        }
        // const-cast is safe: the copies are exclusively owned by this call.
        match MxArray::from_handle(ptr as *mut sys::mlx_array, "compiled graph input") {
            Ok(a) => wrapped.push(a),
            Err(e) => {
                ctx.err = Some(format!("compiled graph input wrap failed: {e}"));
                return false;
            }
        }
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (ctx.builder)(&wrapped)));
    let out = match result {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            ctx.err = Some(format!("{e}"));
            return false;
        }
        Err(_) => {
            ctx.err = Some("compiled graph builder panicked".into());
            return false;
        }
    };
    if out.len() != n_outputs {
        ctx.err = Some(format!(
            "compiled graph builder produced {} outputs, expected {n_outputs}",
            out.len()
        ));
        return false;
    }
    for (i, arr) in out.iter().enumerate() {
        // Owning handle copy: `mlx_array_clone_handle` bumps the shared
        // ArrayDesc refcount without adding a graph node, so the tape keeps
        // the array alive after `out` drops the Rust-side handles.
        let ptr = unsafe { sys::mlx_array_clone_handle(arr.handle.0) };
        if ptr.is_null() {
            ctx.err = Some("compiled graph output clone failed".into());
            return false;
        }
        unsafe { *outputs.add(i) = ptr };
    }
    true
}

/// Invoke the compiled graph registered under `fn_id`, tracing `builder` on
/// first call. `inputs` are borrowed; `builder` runs at most once per
/// (fn_id, dtype/shape-signature) on this thread.
///
/// Returns `None` when the FFI reports failure (no Metal device, builder
/// error, arity mismatch) — callers fall back to their eager path. Builder
/// errors are returned as `Err` so genuine graph bugs surface.
fn invoke_compiled_graph_impl(
    fn_id: u64,
    inputs: &[&MxArray],
    n_outputs: usize,
    shapeless: bool,
    no_fuse: bool,
    builder: &mut BuilderFn<'_>,
) -> Result<Option<Vec<MxArray>>> {
    let input_ptrs: Vec<*const sys::mlx_array> =
        inputs.iter().map(|a| a.as_raw_ptr() as *const _).collect();
    let mut output_ptrs: Vec<*mut sys::mlx_array> = vec![std::ptr::null_mut(); n_outputs];
    let mut ctx = BuilderCtx { builder, err: None };
    let ok = unsafe {
        sys::mlx_compiled_graph_invoke_with_mode(
            fn_id,
            Some(builder_trampoline),
            &mut ctx as *mut BuilderCtx<'_> as *mut c_void,
            input_ptrs.as_ptr(),
            input_ptrs.len(),
            output_ptrs.as_mut_ptr(),
            output_ptrs.len(),
            shapeless,
            no_fuse,
        )
    };
    if !ok {
        return match ctx.err {
            Some(msg) => Err(Error::from_reason(format!(
                "compiled graph {fn_id:#x} builder failed: {msg}"
            ))),
            None => Ok(None),
        };
    }
    let mut out = Vec::with_capacity(n_outputs);
    for ptr in output_ptrs {
        if ptr.is_null() {
            return Err(Error::from_reason(format!(
                "compiled graph {fn_id:#x} returned a null output"
            )));
        }
        out.push(MxArray::from_handle(ptr, "compiled graph output")?);
    }
    Ok(Some(out))
}

pub fn invoke_compiled_graph(
    fn_id: u64,
    inputs: &[&MxArray],
    n_outputs: usize,
    shapeless: bool,
    builder: &mut BuilderFn<'_>,
) -> Result<Option<Vec<MxArray>>> {
    invoke_compiled_graph_impl(fn_id, inputs, n_outputs, shapeless, false, builder)
}

/// Invoke with an explicit fusion mode for this graph only.
pub fn invoke_compiled_graph_with_mode(
    fn_id: u64,
    inputs: &[&MxArray],
    n_outputs: usize,
    shapeless: bool,
    no_fuse: bool,
    builder: &mut BuilderFn<'_>,
) -> Result<Option<Vec<MxArray>>> {
    invoke_compiled_graph_impl(fn_id, inputs, n_outputs, shapeless, no_fuse, builder)
}

/// Erase every cached compiled-graph entry whose fn_id matches `value` under
/// `mask`. Compiled tapes retain their captured constants (model weights), so
/// models must erase their ids on drop or a reload keeps stale weights
/// resident for the process lifetime.
pub fn erase_compiled_graphs_matching(mask: u64, value: u64) {
    unsafe { sys::mlx_compiled_graph_erase_matching(mask, value) }
}

/// Primitive nodes in the graph of `outputs` that depend on none of `inputs`,
/// as (count, comma-separated names). On a compiled replay these are lazy
/// constants baked into the tape, recomputed by every replay.
#[cfg(any(test, feature = "test-hooks"))]
#[allow(dead_code)]
pub fn input_free_ops(outputs: &[&MxArray], inputs: &[&MxArray]) -> (usize, String) {
    let outs: Vec<*const sys::mlx_array> =
        outputs.iter().map(|a| a.as_raw_ptr() as *const _).collect();
    let ins: Vec<*const sys::mlx_array> =
        inputs.iter().map(|a| a.as_raw_ptr() as *const _).collect();
    let mut names = vec![0u8; 4096];
    let count = unsafe {
        sys::mlx_graph_count_input_free_ops(
            outs.as_ptr(),
            outs.len(),
            ins.as_ptr(),
            ins.len(),
            names.as_mut_ptr() as *mut std::ffi::c_char,
            names.len(),
        )
    };
    let end = names.iter().position(|&b| b == 0).unwrap_or(names.len());
    (count, String::from_utf8_lossy(&names[..end]).into_owned())
}
