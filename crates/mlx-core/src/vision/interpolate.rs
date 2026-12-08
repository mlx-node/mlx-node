/**
 * Bilinear Interpolation
 *
 * Used for resizing position embeddings and images.
 * GPU-accelerated implementation that avoids CPU roundtrips.
 */
use crate::array::{DType, MxArray};
use napi::bindgen_prelude::*;

/// Bilinear interpolation for 2D spatial data (GPU-accelerated)
///
/// Performs bilinear interpolation on an array whose first two dimensions
/// are spatial (height, width). Supports extra trailing dimensions.
/// All computation stays on GPU for maximum performance.
///
/// # Arguments
/// * `image` - Input array of shape [H, W, ...] where H and W are spatial dimensions
/// * `new_height` - Target height
/// * `new_width` - Target width
///
/// # Returns
/// * Interpolated array of shape [new_height, new_width, ...]
pub fn bilinear_interpolate(image: &MxArray, new_height: i64, new_width: i64) -> Result<MxArray> {
    let shape = image.shape()?;
    if shape.len() < 2 {
        return Err(Error::new(
            Status::InvalidArg,
            "bilinear_interpolate requires at least 2D input",
        ));
    }

    let h_in = shape[0];
    let w_in = shape[1];

    // Handle edge case
    if new_height == h_in && new_width == w_in {
        return Ok(image.clone());
    }

    // Use GPU implementation (handles 1x1 cleanly with align_corners=false)
    bilinear_interpolate_gpu(image, h_in, w_in, new_height, new_width, &shape)
}

/// GPU-based bilinear interpolation
///
/// Computes bilinear interpolation entirely on GPU using MLX operations.
/// This avoids the CPU roundtrip of the naive implementation.
fn bilinear_interpolate_gpu(
    image: &MxArray,
    h_in: i64,
    w_in: i64,
    new_height: i64,
    new_width: i64,
    shape: &[i64],
) -> Result<MxArray> {
    let orig_dtype = image.dtype()?;

    // Compute source coordinates for each output position
    // Using align_corners=false style: (i + 0.5) * h_in / new_height - 0.5

    // Create output coordinate grids
    let y_out = MxArray::arange(0.0, new_height as f64, Some(1.0), Some(DType::Float32))?; // [new_h]
    let x_out = MxArray::arange(0.0, new_width as f64, Some(1.0), Some(DType::Float32))?; // [new_w]

    // Compute source coordinates using align_corners=false formula and clamp to [0, dim - 1]
    // matching PyTorch F.interpolate(mode="bilinear", align_corners=False)
    let zero = MxArray::zeros(&[], Some(DType::Float32))?;
    let h_max = MxArray::full(&[], Either::A((h_in - 1) as f64), Some(DType::Float32))?;
    let w_max = MxArray::full(&[], Either::A((w_in - 1) as f64), Some(DType::Float32))?;

    let y_src = y_out
        .add_scalar(0.5)?
        .mul_scalar(h_in as f64 / new_height as f64)?
        .sub_scalar(0.5)?
        .maximum(&zero)?
        .minimum(&h_max)?; // [new_h]

    let x_src = x_out
        .add_scalar(0.5)?
        .mul_scalar(w_in as f64 / new_width as f64)?
        .sub_scalar(0.5)?
        .maximum(&zero)?
        .minimum(&w_max)?; // [new_w]

    // Floor indices are already within [0, dim - 1]
    let y0_f = y_src.floor()?; // [new_h]
    let x0_f = x_src.floor()?; // [new_w]

    // Compute fractional weights (guaranteed within [0, 1] since y_src is clamped)
    let wy = y_src.sub(&y0_f)?; // [new_h]
    let wx = x_src.sub(&x0_f)?; // [new_w]

    // Compute ceil indices and clamp
    let y1_f = y0_f.add_scalar(1.0)?.minimum(&h_max)?;
    let x1_f = x0_f.add_scalar(1.0)?.minimum(&w_max)?;

    // Convert to int32 for indexing
    let y0 = y0_f.astype(DType::Int32)?; // [new_h]
    let y1 = y1_f.astype(DType::Int32)?; // [new_h]
    let x0 = x0_f.astype(DType::Int32)?; // [new_w]
    let x1 = x1_f.astype(DType::Int32)?; // [new_w]

    // Flatten the image for efficient gathering: [h*w, ...]
    let extra_dims: Vec<i64> = shape[2..].to_vec();
    let flat_spatial = h_in * w_in;
    let mut flat_shape = vec![flat_spatial];
    flat_shape.extend(&extra_dims);
    let image_flat = image.reshape(&flat_shape)?; // [h*w, ...]

    // Compute linear indices for all 4 corners of each output pixel
    // For position (i, j), we need: y0[i]*w + x0[j], y0[i]*w + x1[j], y1[i]*w + x0[j], y1[i]*w + x1[j]

    // Expand dimensions for broadcasting:
    // y0, y1: [new_h] -> [new_h, 1]
    // x0, x1: [new_w] -> [1, new_w]
    let y0_exp = y0.expand_dims(1)?; // [new_h, 1]
    let y1_exp = y1.expand_dims(1)?; // [new_h, 1]
    let x0_exp = x0.expand_dims(0)?; // [1, new_w]
    let x1_exp = x1.expand_dims(0)?; // [1, new_w]

    // Compute y * w_in for each row index
    let w_in_arr = MxArray::full(&[], Either::A(w_in as f64), Some(DType::Int32))?;
    let y0_times_w = y0_exp.mul(&w_in_arr)?; // [new_h, 1]
    let y1_times_w = y1_exp.mul(&w_in_arr)?; // [new_h, 1]

    // Compute linear indices: idx = y * w + x
    // Broadcasting: [new_h, 1] + [1, new_w] -> [new_h, new_w]
    let idx_00 = y0_times_w.add(&x0_exp)?; // [new_h, new_w]
    let idx_01 = y0_times_w.add(&x1_exp)?; // [new_h, new_w]
    let idx_10 = y1_times_w.add(&x0_exp)?; // [new_h, new_w]
    let idx_11 = y1_times_w.add(&x1_exp)?; // [new_h, new_w]

    // Flatten indices for take operation
    let num_output = new_height * new_width;
    let idx_00_flat = idx_00.reshape(&[num_output])?;
    let idx_01_flat = idx_01.reshape(&[num_output])?;
    let idx_10_flat = idx_10.reshape(&[num_output])?;
    let idx_11_flat = idx_11.reshape(&[num_output])?;

    // Gather the 4 corner values for each output position
    // image_flat: [h*w, ...], indices: [new_h*new_w]
    // Result: [new_h*new_w, ...]
    let v00 = image_flat.take(&idx_00_flat, 0)?;
    let v01 = image_flat.take(&idx_01_flat, 0)?;
    let v10 = image_flat.take(&idx_10_flat, 0)?;
    let v11 = image_flat.take(&idx_11_flat, 0)?;

    // Compute weights for bilinear blending
    // Need to expand weights to broadcast with channel dimension
    // wy: [new_h], wx: [new_w]
    // We need weights shaped [new_h*new_w, 1, 1, ...] to broadcast with [new_h*new_w, ...]

    // First create 2D weight grids
    let wy_exp = wy.expand_dims(1)?; // [new_h, 1]
    let wx_exp = wx.expand_dims(0)?; // [1, new_w]

    // Broadcast to [new_h, new_w]
    let wy_2d = wy_exp.broadcast_to(&[new_height, new_width])?;
    let wx_2d = wx_exp.broadcast_to(&[new_height, new_width])?;

    // Flatten to [new_h*new_w]
    let wy_flat = wy_2d.reshape(&[num_output])?;
    let wx_flat = wx_2d.reshape(&[num_output])?;

    // For extra dimensions, expand the weights
    // v00, v01, v10, v11 have shape [new_h*new_w, ...] where ... are extra dims
    // weights need shape [new_h*new_w, 1, 1, ...] to broadcast
    let num_extra = extra_dims.len();
    let mut wy_final = wy_flat;
    let mut wx_final = wx_flat;

    for _ in 0..num_extra {
        wy_final = wy_final.expand_dims(-1)?;
        wx_final = wx_final.expand_dims(-1)?;
    }

    // Compute 1 - wy and 1 - wx
    let one_minus_wy = wy_final.mul_scalar(-1.0)?.add_scalar(1.0)?;
    let one_minus_wx = wx_final.mul_scalar(-1.0)?.add_scalar(1.0)?;

    // Bilinear blend: result = v00*(1-wy)*(1-wx) + v01*(1-wy)*wx + v10*wy*(1-wx) + v11*wy*wx
    let w00 = one_minus_wy.mul(&one_minus_wx)?;
    let w01 = one_minus_wy.mul(&wx_final)?;
    let w10 = wy_final.mul(&one_minus_wx)?;
    let w11 = wy_final.mul(&wx_final)?;

    let term00 = v00.mul(&w00)?;
    let term01 = v01.mul(&w01)?;
    let term10 = v10.mul(&w10)?;
    let term11 = v11.mul(&w11)?;

    let result_flat = term00.add(&term01)?.add(&term10)?.add(&term11)?;
    let result_flat = if result_flat.dtype()? != orig_dtype {
        result_flat.astype(orig_dtype)?
    } else {
        result_flat
    };

    // Reshape to final output shape: [new_height, new_width, ...]
    let mut result_shape = vec![new_height, new_width];
    result_shape.extend(&extra_dims);
    result_flat.reshape(&result_shape)
}
