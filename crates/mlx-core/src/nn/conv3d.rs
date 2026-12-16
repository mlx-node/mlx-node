use crate::array::MxArray;
use mlx_sys as sys;
use napi::bindgen_prelude::*;

/// Functional 3D convolution in MLX NDHWC layout.
///
/// * `input`: `[batch, depth, height, width, in_channels]`
/// * `weight`: `[out_channels, k_d, k_h, k_w, in_channels / groups]`
/// * `stride`: `[stride_d, stride_h, stride_w]`
/// * `padding`: `[padding_d, padding_h, padding_w]`
/// * `dilation`: `[dilation_d, dilation_h, dilation_w]`
/// * `groups`: number of channel groups (`>= 1`)
pub fn conv3d(
    input: &MxArray,
    weight: &MxArray,
    stride: [i32; 3],
    padding: [i32; 3],
    dilation: [i32; 3],
    groups: i32,
) -> Result<MxArray> {
    if groups <= 0 {
        return Err(Error::new(
            Status::InvalidArg,
            format!("conv3d: groups must be > 0, got {}", groups),
        ));
    }
    if stride.iter().any(|&s| s <= 0) {
        return Err(Error::new(
            Status::InvalidArg,
            format!("conv3d: stride values must be > 0, got {:?}", stride),
        ));
    }
    if padding.iter().any(|&p| p < 0) {
        return Err(Error::new(
            Status::InvalidArg,
            format!("conv3d: padding values must be >= 0, got {:?}", padding),
        ));
    }
    if dilation.iter().any(|&d| d <= 0) {
        return Err(Error::new(
            Status::InvalidArg,
            format!("conv3d: dilation values must be > 0, got {:?}", dilation),
        ));
    }
    let input_ndim = input.ndim()?;
    if input_ndim != 5 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "conv3d: input must be 5D [N, D, H, W, C], got {}D",
                input_ndim
            ),
        ));
    }
    let weight_ndim = weight.ndim()?;
    if weight_ndim != 5 {
        return Err(Error::new(
            Status::InvalidArg,
            format!(
                "conv3d: weight must be 5D [O, kD, kH, kW, I/groups], got {}D",
                weight_ndim
            ),
        ));
    }

    let handle = unsafe {
        sys::mlx_conv3d(
            input.handle.0,
            weight.handle.0,
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2],
            dilation[0],
            dilation[1],
            dilation[2],
            groups,
        )
    };
    MxArray::from_handle(handle, "conv3d")
}

/// 3D Convolution layer (internal Rust layer).
///
/// Stores weights in MLX NDHWC layout `[out_channels, k_d, k_h, k_w, in_channels / groups]`
/// and an optional 1D bias `[out_channels]`.
#[derive(Clone)]
pub struct Conv3d {
    weight: MxArray,
    bias: Option<MxArray>,
    stride: [i32; 3],
    padding: [i32; 3],
    dilation: [i32; 3],
    groups: i32,
}

impl Conv3d {
    /// Create a `Conv3d` layer from weights already in MLX layout
    /// `[out_channels, k_d, k_h, k_w, in_channels / groups]`.
    pub fn from_weights(
        weight: &MxArray,
        bias: Option<&MxArray>,
        stride: [i32; 3],
        padding: [i32; 3],
        dilation: [i32; 3],
        groups: i32,
    ) -> Result<Self> {
        if groups <= 0 {
            return Err(Error::new(
                Status::InvalidArg,
                format!("Conv3d: groups must be > 0, got {}", groups),
            ));
        }
        if stride.iter().any(|&s| s <= 0) {
            return Err(Error::new(
                Status::InvalidArg,
                format!("Conv3d: stride values must be > 0, got {:?}", stride),
            ));
        }
        if padding.iter().any(|&p| p < 0) {
            return Err(Error::new(
                Status::InvalidArg,
                format!("Conv3d: padding values must be >= 0, got {:?}", padding),
            ));
        }
        if dilation.iter().any(|&d| d <= 0) {
            return Err(Error::new(
                Status::InvalidArg,
                format!("Conv3d: dilation values must be > 0, got {:?}", dilation),
            ));
        }

        let weight_shape = weight.shape()?;
        if weight_shape.len() != 5 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Conv3d: weight must be 5D [O, kD, kH, kW, I/groups], got shape {:?}",
                    weight_shape.as_ref()
                ),
            ));
        }
        if let Some(b) = bias {
            let bias_shape = b.shape()?;
            if bias_shape.len() != 1 || bias_shape[0] != weight_shape[0] {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!(
                        "Conv3d: bias must have shape [{}], got {:?}",
                        weight_shape[0],
                        bias_shape.as_ref()
                    ),
                ));
            }
        }

        Ok(Self {
            weight: weight.clone(),
            bias: bias.cloned(),
            stride,
            padding,
            dilation,
            groups,
        })
    }

    /// Create a `Conv3d` layer from PyTorch NCDHW weights `[O, I/groups, kD, kH, kW]`,
    /// transposing to MLX NDHWC weight layout `[O, kD, kH, kW, I/groups]`.
    pub fn from_pytorch_weights(
        weight_ncdhw: &MxArray,
        bias: Option<&MxArray>,
        stride: [i32; 3],
        padding: [i32; 3],
        dilation: [i32; 3],
        groups: i32,
    ) -> Result<Self> {
        let shape = weight_ncdhw.shape()?;
        if shape.len() != 5 {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "Conv3d: PyTorch weight must be 5D [O, I/groups, kD, kH, kW], got shape {:?}",
                    shape.as_ref()
                ),
            ));
        }
        // [O, I, D, H, W] -> [O, D, H, W, I]
        let weight_ndhwc = weight_ncdhw.transpose(Some(&[0, 2, 3, 4, 1]))?;
        Self::from_weights(&weight_ndhwc, bias, stride, padding, dilation, groups)
    }

    /// Forward pass without adding bias.
    ///
    /// Input shape: `[batch, depth, height, width, in_channels]` (NDHWC)
    /// Output shape: `[batch, out_depth, out_height, out_width, out_channels]` (NDHWC)
    pub fn forward_without_bias(&self, input_ndhwc: &MxArray) -> Result<MxArray> {
        conv3d(
            input_ndhwc,
            &self.weight,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
    }

    /// Forward pass: applies 3D convolution and adds optional bias.
    ///
    /// Input shape: `[batch, depth, height, width, in_channels]` (NDHWC)
    /// Output shape: `[batch, out_depth, out_height, out_width, out_channels]` (NDHWC)
    pub fn forward(&self, input_ndhwc: &MxArray) -> Result<MxArray> {
        let output = self.forward_without_bias(input_ndhwc)?;
        if let Some(ref b) = self.bias {
            output.add(b)
        } else {
            Ok(output)
        }
    }

    pub fn weight(&self) -> &MxArray {
        &self.weight
    }

    pub fn bias(&self) -> Option<&MxArray> {
        self.bias.as_ref()
    }

    pub fn stride(&self) -> [i32; 3] {
        self.stride
    }

    pub fn padding(&self) -> [i32; 3] {
        self.padding
    }

    pub fn dilation(&self) -> [i32; 3] {
        self.dilation
    }

    pub fn groups(&self) -> i32 {
        self.groups
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::conv2d::conv2d_forward;

    #[test]
    fn test_conv3d_hand_computed_values() {
        // 1x3x3x3x1 input with values 1..=27 and 1x3x3x3x1 kernel with values 0.5 * (1..=27).
        // Exact dot product = 0.5 * sum_{k=1}^{27} k^2 = 0.5 * (27 * 28 * 55 / 6) = 3465.0.
        let input_data: Vec<f32> = (1..=27).map(|v| v as f32).collect();
        let weight_data: Vec<f32> = (1..=27).map(|v| (v as f32) * 0.5).collect();

        let input = MxArray::from_float32(&input_data, &[1, 3, 3, 3, 1]).unwrap();
        let weight = MxArray::from_float32(&weight_data, &[1, 3, 3, 3, 1]).unwrap();

        let out = conv3d(&input, &weight, [1, 1, 1], [0, 0, 0], [1, 1, 1], 1).unwrap();
        assert_eq!(out.shape().unwrap().as_ref(), &[1, 1, 1, 1, 1]);
        let vals = out.to_float32_vec().unwrap();
        assert_eq!(vals.len(), 1);
        assert!(
            (vals[0] - 3465.0).abs() < 1e-3,
            "expected 3465.0, got {}",
            vals[0]
        );

        // Also verify Conv3d::from_pytorch_weights ([O, I, D, H, W] -> [O, D, H, W, I]) + bias
        // with asymmetric coordinates so any axis transposition error is caught.
        let mut asym_input = vec![0.0f32; 27];
        for d in 0..3 {
            for h in 0..3 {
                for w in 0..3 {
                    asym_input[d * 9 + h * 3 + w] = (100 * d + 10 * h + w + 1) as f32;
                }
            }
        }
        let x = MxArray::from_float32(&asym_input, &[1, 3, 3, 3, 1]).unwrap();

        // PyTorch layout [O=2, I=1, D=3, H=3, W=3]
        let mut w_ncdhw = vec![0.0f32; 2 * 27];
        let idx = |o: usize, d: usize, h: usize, w: usize| o * 27 + d * 9 + h * 3 + w;
        // out channel 0: d=0, h=1, w=2 -> selects x[0, 0, 1, 2, 0] = 13.0
        w_ncdhw[idx(0, 0, 1, 2)] = 1.0;
        // out channel 1: +2 at (d=2, h=0, w=1) -> 202, -1 at (d=1, h=2, w=0) -> 121 => 283.0
        w_ncdhw[idx(1, 2, 0, 1)] = 2.0;
        w_ncdhw[idx(1, 1, 2, 0)] = -1.0;

        let w_pt = MxArray::from_float32(&w_ncdhw, &[2, 1, 3, 3, 3]).unwrap();
        let bias = MxArray::from_float32(&[0.5, -3.0], &[2]).unwrap();

        let layer =
            Conv3d::from_pytorch_weights(&w_pt, Some(&bias), [1, 1, 1], [0, 0, 0], [1, 1, 1], 1)
                .unwrap();
        let y = layer.forward(&x).unwrap();
        assert_eq!(y.shape().unwrap().as_ref(), &[1, 1, 1, 1, 2]);
        let y_vals = y.to_float32_vec().unwrap();
        assert!(
            (y_vals[0] - 13.5).abs() < 1e-4,
            "expected 13.5, got {}",
            y_vals[0]
        );
        assert!(
            (y_vals[1] - 280.0).abs() < 1e-4,
            "expected 280.0, got {}",
            y_vals[1]
        );
    }

    #[test]
    fn test_conv3d_t1_causal_pad_matches_conv2d_last_temporal_slice() {
        // For T=1 input with causal left-padding (2, 0) along T and kT=3:
        // padded T positions 0 and 1 are zero, so only the last temporal kernel slice
        // W[:, 2, :, :, :] contributes, matching 2D convolution on the single frame.
        let batch = 1i64;
        let h = 4i64;
        let w = 5i64;
        let c_in = 3i64;
        let c_out = 4i64;
        let kt = 3i64;
        let kh = 3i64;
        let kw = 3i64;

        let x_data: Vec<f32> = (0..(batch * h * w * c_in))
            .map(|i| ((i as f32) * 0.17 - 1.3).sin())
            .collect();
        let w_data: Vec<f32> = (0..(c_out * kt * kh * kw * c_in))
            .map(|i| ((i as f32) * 0.11 + 0.5).cos() * 0.3)
            .collect();
        let b_data: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.25 - 0.5).collect();

        let x_ndhwc = MxArray::from_float32(&x_data, &[batch, 1, h, w, c_in]).unwrap();
        let w_3d = MxArray::from_float32(&w_data, &[c_out, kt, kh, kw, c_in]).unwrap();
        let bias = MxArray::from_float32(&b_data, &[c_out]).unwrap();

        // Causal left-pad (2, 0) on temporal axis (axis 1)
        let x_padded = x_ndhwc.pad(&[0, 0, 2, 0, 0, 0, 0, 0, 0, 0], 0.0).unwrap();
        let conv3d_layer =
            Conv3d::from_weights(&w_3d, Some(&bias), [1, 1, 1], [0, 1, 1], [1, 1, 1], 1).unwrap();
        let out_3d = conv3d_layer.forward(&x_padded).unwrap();
        assert_eq!(out_3d.shape().unwrap().as_ref(), &[batch, 1, h, w, c_out]);

        // Reference 2D conv with last temporal slice W[:, 2, :, :, :]
        let x_nhwc = x_ndhwc.reshape(&[batch, h, w, c_in]).unwrap();
        let w_2d = w_3d
            .slice_axis(1, 2, 3)
            .unwrap()
            .reshape(&[c_out, kh, kw, c_in])
            .unwrap();
        let out_2d =
            conv2d_forward(&x_nhwc, &w_2d, Some(&bias), (1, 1), (1, 1), (1, 1), 1).unwrap();
        assert_eq!(out_2d.shape().unwrap().as_ref(), &[batch, h, w, c_out]);

        let vals_3d = out_3d
            .reshape(&[batch, h, w, c_out])
            .unwrap()
            .to_float32_vec()
            .unwrap();
        let vals_2d = out_2d.to_float32_vec().unwrap();
        assert_eq!(vals_3d.len(), vals_2d.len());
        for (idx, (&a, &b)) in vals_3d.iter().zip(vals_2d.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "mismatch at index {}: conv3d={} vs conv2d={}",
                idx,
                a,
                b
            );
        }
    }
}
