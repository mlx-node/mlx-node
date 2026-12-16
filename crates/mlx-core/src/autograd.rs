// Automatic differentiation using MLX's value_and_grad
//
// This module provides a high-level Rust interface to MLX's autograd system.
// It allows computing gradients of scalar loss functions with respect to
// multiple input parameters.
//
// ## Design Pattern
//
// MLX's `value_and_grad` requires a pure function that takes arrays as inputs
// and returns a scalar loss. For stateful models like Qwen3, we:
//
// 1. Extract all trainable parameters into a flat list
// 2. Create a loss function closure that:
//    - Receives parameter values from MLX
//    - Temporarily updates model state
//    - Computes forward pass and loss
//    - Returns scalar loss
// 3. MLX autograd computes gradients w.r.t. all parameters
// 4. Map gradients back to parameter names
//
// ## Usage Example
//
// ```rust
// // 1. Define loss function that takes parameters and returns scalar
// let loss_fn = |params: &[MxArray]| -> Result<MxArray> {
//     // Update model with params
//     // Compute forward pass
//     // Return scalar loss
// };
//
// // 2. Compute value and gradients
// let (loss_value, gradients) = value_and_grad(&param_arrays, loss_fn)?;
// ```

use crate::array::MxArray;
use mlx_sys as sys;
use napi::bindgen_prelude::*;
use std::ffi::c_void;
use tracing::error;

/// Context passed to the loss function callback
///
/// This struct holds all the data needed by the loss function, including:
/// - Closure for computing loss given parameters
/// - Error storage for propagating Rust errors through C FFI
struct LossFunctionContext {
    /// User-provided loss function closure (FnMut to allow multiple calls if needed)
    loss_fn: Option<Box<dyn FnMut(&[MxArray]) -> Result<MxArray>>>,
    /// Error message if loss function fails
    error: Option<String>,
}

/// External C callback function for MLX autograd
///
/// This is the function pointer passed to `mlx_value_and_gradients`.
/// It receives parameter handles from MLX and must return a scalar loss handle.
///
/// # Safety
/// This function is called from C++, so we must be careful with error handling.
/// Any panics would cross FFI boundary which is UB.
extern "C-unwind" fn loss_function_callback(
    inputs: *const *mut sys::mlx_array,
    input_count: usize,
    context: *mut c_void,
) -> *mut sys::mlx_array {
    // Convert context pointer back to our struct
    let context_ptr = context as *mut LossFunctionContext;

    // Safety: context must be valid LossFunctionContext pointer
    let context_ref = unsafe {
        if context_ptr.is_null() {
            error!("loss_function_callback: null context pointer");
            return std::ptr::null_mut();
        }
        &mut *context_ptr
    };

    // Convert input handles to MxArray slice
    let input_slice = unsafe {
        if inputs.is_null() || input_count == 0 {
            error!("loss_function_callback: invalid inputs");
            context_ref.error = Some("Invalid input handles".to_string());
            return std::ptr::null_mut();
        }
        std::slice::from_raw_parts(inputs, input_count)
    };

    // Create MxArray wrappers from handles
    // CRITICAL: These handles are created by C++ (new array) for this callback
    // We create MxArray wrappers for convenient API access, but we must NOT take ownership!
    // C++ will delete these handles after the callback returns. We use std::mem::forget below.
    let mut param_arrays = Vec::with_capacity(input_count);
    for &handle in input_slice {
        match MxArray::from_handle(handle, "autograd_input") {
            Ok(arr) => param_arrays.push(arr),
            Err(e) => {
                error!("loss_function_callback: failed to create array: {:?}", e);
                context_ref.error = Some(format!("Failed to create array: {:?}", e));
                return std::ptr::null_mut();
            }
        }
    }

    // Call user's loss function
    let result = if let Some(ref mut loss_fn) = context_ref.loss_fn {
        loss_fn(&param_arrays)
    } else {
        error!("loss_function_callback: no loss function");
        context_ref.error = Some("Loss function not available".to_string());
        return std::ptr::null_mut();
    };

    // CRITICAL: Prevent param_arrays from being dropped!
    // The input handles are owned by C++ which will delete them after this callback returns.
    // If we let param_arrays drop, it will try to delete already-deleted handles → double-free!
    std::mem::forget(param_arrays);

    match result {
        Ok(loss_array) => {
            // Extract handle from loss array
            let handle = loss_array.handle.0;

            // CRITICAL: Prevent Drop from freeing the handle!
            // MLX needs to access this handle after we return it.
            // The handle will be managed by MLX's autograd system.
            std::mem::forget(loss_array);

            handle
        }
        Err(e) => {
            error!("loss_function_callback: loss function error: {:?}", e);
            context_ref.error = Some(format!("{:?}", e));
            std::ptr::null_mut()
        }
    }
}

/// Compute value and gradients of a scalar loss function
///
/// This is the main entry point for automatic differentiation. It takes:
/// - `params`: Trainable parameters (must be leaves in computation graph)
/// - `loss_fn`: Function that computes scalar loss from parameters
///
/// Returns:
/// - `(loss_value, gradients)`: Scalar loss and gradient for each parameter
///
/// # Example
///
/// ```no_run
/// # use mlx_core::array::MxArray;
/// # use mlx_core::autograd::value_and_grad;
/// # let param1 = MxArray::zeros(&[1], None).unwrap();
/// # let param2 = MxArray::zeros(&[1], None).unwrap();
/// # let param3 = MxArray::zeros(&[1], None).unwrap();
/// let params = vec![&param1, &param2, &param3];
/// let (loss, grads) = value_and_grad(params, |p| {
///     // Compute forward pass using p[0], p[1], p[2]
///     // Return scalar loss
///     Ok(p[0].clone())
/// }).unwrap();
/// ```
pub fn value_and_grad<F>(params: Vec<&MxArray>, loss_fn: F) -> Result<(MxArray, Vec<MxArray>)>
where
    F: FnMut(&[MxArray]) -> Result<MxArray> + 'static,
{
    if params.is_empty() {
        return Err(Error::from_reason(
            "value_and_grad: params cannot be empty".to_string(),
        ));
    }

    // Extract handles from parameters
    let input_handles: Vec<*mut sys::mlx_array> = params.iter().map(|p| p.handle.0).collect();
    let input_count = input_handles.len();

    // Allocate space for outputs
    let mut loss_handle = std::ptr::null_mut();
    let mut grad_handles: Vec<*mut sys::mlx_array> = vec![std::ptr::null_mut(); input_count];

    // Create context with loss function
    let mut context = Box::new(LossFunctionContext {
        loss_fn: Some(Box::new(loss_fn)),
        error: None,
    });
    let context_ptr = &mut *context as *mut LossFunctionContext as *mut c_void;

    // Call MLX autograd
    let num_grads = unsafe {
        sys::mlx_value_and_gradients(
            loss_function_callback,
            context_ptr,
            input_handles.as_ptr(),
            input_count,
            &mut loss_handle,
            grad_handles.as_mut_ptr(),
        )
    };

    // Check for errors
    if let Some(error) = context.error {
        return Err(Error::from_reason(format!(
            "value_and_grad: loss function failed: {}",
            error
        )));
    }

    if num_grads == 0 || loss_handle.is_null() {
        return Err(Error::from_reason(
            "value_and_grad: MLX autograd failed (returned 0)".to_string(),
        ));
    }

    if num_grads != input_count {
        return Err(Error::from_reason(format!(
            "value_and_grad: expected {} gradients, got {}",
            input_count, num_grads
        )));
    }

    // Convert handles to MxArrays
    let loss_value = MxArray::from_handle(loss_handle, "autograd_loss")?;

    let gradients: Result<Vec<MxArray>> = grad_handles
        .into_iter()
        .enumerate()
        .map(|(i, handle)| MxArray::from_handle(handle, &format!("autograd_grad_{}", i)))
        .collect();

    Ok((loss_value, gradients?))
}

// ============================================================================
// Gradient Checkpointing
// ============================================================================

/// Context for the layer function callback used by checkpoint
struct LayerFunctionContext {
    layer_fn: Option<Box<dyn FnMut(&[MxArray]) -> Result<Vec<MxArray>>>>,
    error: Option<String>,
}

/// External C callback for checkpoint layer function
///
/// Takes input arrays, calls the Rust layer function, writes output arrays.
/// Returns number of outputs written.
extern "C-unwind" fn layer_function_callback(
    inputs: *const *mut sys::mlx_array,
    input_count: usize,
    outputs: *mut *mut sys::mlx_array,
    max_outputs: usize,
    context: *mut c_void,
) -> usize {
    let context_ptr = context as *mut LayerFunctionContext;
    let context_ref = unsafe {
        if context_ptr.is_null() {
            error!("layer_function_callback: null context pointer");
            return 0;
        }
        &mut *context_ptr
    };

    // Convert input handles to MxArray
    let input_slice = unsafe {
        if inputs.is_null() || input_count == 0 {
            context_ref.error = Some("Invalid input handles".to_string());
            return 0;
        }
        std::slice::from_raw_parts(inputs, input_count)
    };

    let mut param_arrays = Vec::with_capacity(input_count);
    for &handle in input_slice {
        match MxArray::from_handle(handle, "checkpoint_input") {
            Ok(arr) => param_arrays.push(arr),
            Err(e) => {
                context_ref.error = Some(format!("Failed to create array: {:?}", e));
                return 0;
            }
        }
    }

    // Call user's layer function
    let result = if let Some(ref mut layer_fn) = context_ref.layer_fn {
        layer_fn(&param_arrays)
    } else {
        context_ref.error = Some("Layer function not available".to_string());
        return 0;
    };

    // CRITICAL: Don't drop param_arrays — C++ owns these handles
    std::mem::forget(param_arrays);

    match result {
        Ok(output_arrays) => {
            if output_arrays.len() > max_outputs {
                context_ref.error = Some(format!(
                    "Layer returned {} outputs but max is {}",
                    output_arrays.len(),
                    max_outputs
                ));
                return 0;
            }

            let count = output_arrays.len();
            let output_slice = unsafe { std::slice::from_raw_parts_mut(outputs, max_outputs) };

            for (i, arr) in output_arrays.into_iter().enumerate() {
                let handle = arr.handle.0;
                std::mem::forget(arr); // MLX takes ownership
                output_slice[i] = handle;
            }

            count
        }
        Err(e) => {
            context_ref.error = Some(format!("{:?}", e));
            0
        }
    }
}

/// Collects checkpoint context pointers that must survive until the backward pass.
///
/// During `checkpoint_apply`, contexts are allocated via `Box::into_raw` so the C++
/// callback pointer stays valid through MLX's backward recomputation. After
/// `value_and_grad` + eval completes, call `reclaim()` to free them all.
///
/// Create one per `value_and_grad` call, pass it through the forward functions,
/// and reclaim after eval.
pub struct CheckpointContexts {
    contexts: Vec<*mut LayerFunctionContext>,
}

impl Default for CheckpointContexts {
    fn default() -> Self {
        Self::new()
    }
}

impl CheckpointContexts {
    pub fn new() -> Self {
        Self {
            contexts: Vec::new(),
        }
    }

    /// Reclaim all checkpoint contexts. Call after value_and_grad + eval completes
    /// (when the MLX computation graph has been freed and no callbacks reference them).
    pub fn reclaim(&mut self) {
        for ptr in self.contexts.drain(..) {
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }
}

impl Drop for CheckpointContexts {
    fn drop(&mut self) {
        self.reclaim();
    }
}

/// Apply a function with gradient checkpointing.
///
/// Wraps the given layer function with MLX's `checkpoint()` transform, which
/// discards intermediate activations during the forward pass and recomputes
/// them during backward. This reduces memory from O(num_layers) to O(1) for
/// intermediate states.
///
/// # Arguments
/// * `inputs` - Input arrays (typically `[hidden_states, param1, param2, ...]`)
/// * `layer_fn` - Function implementing the layer forward pass
/// * `contexts` - Collector for checkpoint context pointers (reclaimed after eval)
///
/// # Returns
/// Output arrays from the layer function, annotated with checkpoint metadata
/// so MLX autograd knows to recompute during backward.
pub fn checkpoint_apply<F>(
    inputs: Vec<&MxArray>,
    layer_fn: F,
    contexts: &mut CheckpointContexts,
) -> Result<Vec<MxArray>>
where
    F: FnMut(&[MxArray]) -> Result<Vec<MxArray>> + 'static,
{
    if inputs.is_empty() {
        return Err(Error::from_reason(
            "checkpoint_apply: inputs cannot be empty",
        ));
    }

    let input_handles: Vec<*mut sys::mlx_array> = inputs.iter().map(|p| p.handle.0).collect();
    let input_count = input_handles.len();

    const MAX_OUTPUTS: usize = 16;
    let mut output_handles: Vec<*mut sys::mlx_array> = vec![std::ptr::null_mut(); MAX_OUTPUTS];

    let context = Box::new(LayerFunctionContext {
        layer_fn: Some(Box::new(layer_fn)),
        error: None,
    });
    // Box::into_raw so the context survives until MLX's backward pass
    // re-invokes the callback. Tracked in `contexts` for later reclamation.
    let context_ptr = Box::into_raw(context);
    contexts.contexts.push(context_ptr);

    let num_outputs = unsafe {
        sys::mlx_checkpoint_apply(
            layer_function_callback,
            context_ptr as *mut c_void,
            input_handles.as_ptr(),
            input_count,
            output_handles.as_mut_ptr(),
            MAX_OUTPUTS,
        )
    };

    // Read error from context (still valid — reclaimed later via contexts.reclaim())
    let context_ref = unsafe { &*context_ptr };
    if let Some(ref error) = context_ref.error {
        return Err(Error::from_reason(format!(
            "checkpoint_apply: layer function failed: {}",
            error
        )));
    }

    if num_outputs == 0 {
        return Err(Error::from_reason(
            "checkpoint_apply: MLX checkpoint failed (returned 0)".to_string(),
        ));
    }

    let outputs: Result<Vec<MxArray>> = output_handles[..num_outputs]
        .iter()
        .map(|&handle| MxArray::from_handle(handle, "checkpoint_output"))
        .collect();

    outputs
}

/// Returns true when executing inside an MLX gradient trace (`value_and_grad`, `vjp`, etc.).
#[inline]
pub fn in_grad_tracing() -> bool {
    unsafe { sys::mlx_in_grad_tracing() }
}
