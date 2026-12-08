//! Explicit state for causal NLC convolutions. State belongs to a stream, not weights.
use crate::array::MxArray;
use crate::nn::{Conv1d, conv_transpose1d::ConvTranspose1d};
use napi::{Error, Result};

// History arrays are immutable: each convolution step replaces the handle.
#[derive(Default, Clone)]
pub struct ConvState {
    pub history: Option<MxArray>,
}

/// Dense (`groups == 1`) causal convolutions run as one GEMM over the K
/// shifted input taps instead of MLX's convolution kernels, which are
/// several times slower on the decoder's short, wide activations (T of 8 to
/// a few thousand, hundreds of channels). The GEMM reduces in a different
/// order, so results agree with the convolution to float32 GEMM tolerance,
/// not bit for bit; depthwise convolutions keep the convolution kernel.
pub struct CausalConv1d {
    conv: Conv1d,
    /// `[K * I, O]` weight for the tap GEMM (dense convolutions only).
    gemm_weight: Option<MxArray>,
    bias: Option<MxArray>,
    kernel: i64,
    dilation: i64,
    history_len: i64,
}

impl CausalConv1d {
    /// Construct a `CausalConv1d` without forcing an immediate GPU eval of the
    /// transposed `gemm_weight`. Callers loading many convolutions (e.g.
    /// `CodecDecoder::load`) can collect [`Self::gemm_weight_ref`] handles and
    /// materialize all of them in a single `MxArray::eval_arrays` batch.
    pub fn new_deferred(
        weight: &MxArray,
        bias: Option<&MxArray>,
        dilation: u32,
        groups: u32,
    ) -> Result<Self> {
        let shape = weight.shape()?;
        if shape.len() != 3 || dilation == 0 || groups == 0 {
            return Err(Error::from_reason("Invalid causal convolution geometry"));
        }
        let (out_channels, kernel, in_channels) = (shape[0], shape[1], shape[2]);
        let gemm_weight = (groups == 1)
            .then(|| {
                weight
                    .transpose(Some(&[1, 2, 0]))?
                    .reshape(&[kernel * in_channels, out_channels])
            })
            .transpose()?;
        Ok(Self {
            conv: Conv1d::from_weights(
                weight,
                bias,
                Some(1),
                Some(0),
                Some(dilation),
                Some(groups),
            )?,
            gemm_weight,
            bias: bias.cloned(),
            kernel,
            dilation: i64::from(dilation),
            history_len: (kernel - 1) * i64::from(dilation),
        })
    }

    pub fn new(
        weight: &MxArray,
        bias: Option<&MxArray>,
        dilation: u32,
        groups: u32,
    ) -> Result<Self> {
        let layer = Self::new_deferred(weight, bias, dilation, groups)?;
        if let Some(gemm_weight) = &layer.gemm_weight {
            gemm_weight.eval();
        }
        Ok(layer)
    }

    /// Borrow the pre-repacked GEMM weight (when dense) for batched evaluation.
    pub fn gemm_weight_ref(&self) -> Option<&MxArray> {
        self.gemm_weight.as_ref()
    }

    /// Borrow the optional bias vector `[out_channels]` for fusing into a
    /// downstream activation (e.g. `bias_snake_beta` / `add_bias_residual_snake_beta`).
    pub fn bias(&self) -> Option<&MxArray> {
        self.bias.as_ref()
    }

    /// Trailing inputs that fix the last `outputs` outputs and the history
    /// bit for bit, whatever came before them (an empty state included).
    pub fn inputs_for(&self, outputs: i64) -> i64 {
        outputs + self.history_len
    }

    /// Streaming causal convolution step omitting bias addition so callers can
    /// fuse bias with a downstream activation or residual add.
    pub fn step_without_bias(&self, input: &MxArray, state: &mut ConvState) -> Result<MxArray> {
        let shape = input.shape()?;
        let (batch, n, channels) = (shape[0], shape[1], shape[2]);
        if n == 0 {
            return Err(Error::from_reason(
                "Causal convolution requires nonempty input",
            ));
        }
        let Some(gemm_weight) = &self.gemm_weight else {
            let x = match &state.history {
                Some(history) => MxArray::concatenate_many(vec![history, input], Some(1))?,
                None if self.history_len == 0 => input.clone(),
                None => input.pad(&[0, 0, self.history_len as i32, 0, 0, 0], 0.)?,
            };
            if self.history_len > 0 {
                state.history = Some(x.slice_axis(1, n, n + self.history_len)?.deep_copy()?);
            }
            return self.conv.forward_without_bias(&x);
        };
        // Tap j of output t reads x[t + j * dilation]; stacking the K shifted
        // views along the channel axis gives the `[B * n, K * I]` GEMM operand.
        let columns = if self.kernel == 1 {
            input.reshape(&[batch * n, channels])?
        } else {
            let mut out_columns = std::ptr::null_mut();
            let mut out_next_history = std::ptr::null_mut();
            let ok = unsafe {
                mlx_sys::mlx_causal_im2col(
                    input.handle.0,
                    state
                        .history
                        .as_ref()
                        .map_or(std::ptr::null_mut(), |h| h.handle.0),
                    self.kernel as i32,
                    self.dilation as i32,
                    &mut out_columns,
                    &mut out_next_history,
                )
            };
            if ok && !out_columns.is_null() && !out_next_history.is_null() {
                state.history = Some(MxArray::from_handle(
                    out_next_history,
                    "causal_im2col:next_history",
                )?);
                MxArray::from_handle(out_columns, "causal_im2col:columns")?
            } else {
                if !out_columns.is_null() {
                    unsafe { mlx_sys::mlx_array_delete(out_columns) };
                }
                if !out_next_history.is_null() {
                    unsafe { mlx_sys::mlx_array_delete(out_next_history) };
                }
                let x = match &state.history {
                    Some(history) => MxArray::concatenate_many(vec![history, input], Some(1))?,
                    None if self.history_len == 0 => input.clone(),
                    None => input.pad(&[0, 0, self.history_len as i32, 0, 0, 0], 0.)?,
                };
                if self.history_len > 0 {
                    state.history = Some(x.slice_axis(1, n, n + self.history_len)?.deep_copy()?);
                }
                let taps = (0..self.kernel)
                    .map(|tap| x.slice_axis(1, tap * self.dilation, tap * self.dilation + n))
                    .collect::<Result<Vec<_>>>()?;
                MxArray::concatenate_many(taps.iter().collect(), Some(2))?
                    .reshape(&[batch * n, self.kernel * channels])?
            }
        };
        let out_channels = gemm_weight.shape_at(1)?;
        columns
            .matmul(gemm_weight)?
            .reshape(&[batch, n, out_channels])
    }

    pub fn step(&self, input: &MxArray, state: &mut ConvState) -> Result<MxArray> {
        let output = self.step_without_bias(input, state)?;
        match &self.bias {
            Some(bias) => output.add(bias),
            None => Ok(output),
        }
    }
}

/// Transposed convolutions with `kernel == stride` (zero overlap) or
/// `kernel == 2 * stride` (every codec upsampler) run as one GEMM plus a fused
/// overlap-add of the two half-kernel windows. MLX lowers transposed
/// convolutions to its input-dilated fallback kernel, which is the slowest path
/// for these shapes; the GEMM agrees with it to float32 rounding. Other
/// geometries keep the convolution kernel.
pub struct CausalTransposeConv1d {
    conv: ConvTranspose1d,
    /// `[I, K * O]` weight for the GEMM formulation (`K == S` or `K == 2 * S`).
    gemm_weight: Option<MxArray>,
}

impl CausalTransposeConv1d {
    /// Construct a `CausalTransposeConv1d` without forcing an immediate GPU
    /// eval of `gemm_weight` so loaders can batch all weight evals at once.
    pub fn new_deferred(weight: MxArray, bias: Option<MxArray>, stride: i32) -> Result<Self> {
        let shape = weight.shape()?;
        let s = i64::from(stride);
        let gemm_weight = (shape.len() == 3 && (shape[1] == s || shape[1] == 2 * s))
            .then(|| {
                weight
                    .transpose(Some(&[2, 1, 0]))?
                    .reshape(&[shape[2], shape[1] * shape[0]])
            })
            .transpose()?;
        Ok(Self {
            conv: ConvTranspose1d::from_weights(weight, bias, stride)?,
            gemm_weight,
        })
    }

    pub fn new(weight: MxArray, bias: Option<MxArray>, stride: i32) -> Result<Self> {
        let layer = Self::new_deferred(weight, bias, stride)?;
        if let Some(gemm_weight) = &layer.gemm_weight {
            gemm_weight.eval();
        }
        Ok(layer)
    }

    /// Borrow the pre-repacked GEMM weight (when `K == stride` or `K == 2 * stride`)
    /// for batched evaluation during model load.
    pub fn gemm_weight_ref(&self) -> Option<&MxArray> {
        self.gemm_weight.as_ref()
    }

    /// Borrow the optional bias vector `[out_channels]`.
    pub fn bias(&self) -> Option<&MxArray> {
        self.conv.bias()
    }

    /// Trailing inputs that fix the last `outputs` emitted samples and the
    /// overlap tail bit for bit, whatever came before them.
    pub fn inputs_for(&self, outputs: i64) -> i64 {
        (outputs + i64::from(self.conv.kernel) - 1) / i64::from(self.conv.stride)
    }

    pub fn step(&self, input: &MxArray, state: &mut ConvState) -> Result<MxArray> {
        let shape = input.shape()?;
        let (batch, frames, channels) = (shape[0], shape[1], shape[2]);
        if frames == 0 {
            return Err(Error::from_reason(
                "Causal transposed convolution requires nonempty input",
            ));
        }
        let stride = i64::from(self.conv.stride);
        let kernel = i64::from(self.conv.kernel);
        let emit = frames * stride;

        if let Some(gemm_weight) = &self.gemm_weight {
            if kernel == stride {
                // Zero-overlap single-GEMM fast path (`K == stride`).
                let out_channels = gemm_weight.shape_at(1)? / stride;
                let y = input
                    .reshape(&[batch * frames, channels])?
                    .matmul(gemm_weight)?
                    .reshape(&[batch, emit, out_channels])?;
                return self.conv.add_bias(y);
            }
            if kernel == 2 * stride {
                let out_channels = gemm_weight.shape_at(1)? / (2 * stride);
                // y[b, t, h, j, o] is tap h * stride + j of frame t.
                let y = input
                    .reshape(&[batch * frames, channels])?
                    .matmul(gemm_weight)?
                    .reshape(&[batch, frames, 2, stride, out_channels])?;
                let mut out_emit = std::ptr::null_mut();
                let mut out_tail = std::ptr::null_mut();
                let ok = unsafe {
                    mlx_sys::mlx_causal_transpose_overlap_add(
                        y.handle.0,
                        state
                            .history
                            .as_ref()
                            .map_or(std::ptr::null_mut(), |h| h.handle.0),
                        self.conv
                            .bias()
                            .map_or(std::ptr::null_mut(), |b| b.handle.0),
                        &mut out_emit,
                        &mut out_tail,
                    )
                };
                if ok && !out_emit.is_null() && !out_tail.is_null() {
                    state.history = Some(MxArray::from_handle(
                        out_tail,
                        "causal_transpose_overlap_add:tail",
                    )?);
                    return MxArray::from_handle(out_emit, "causal_transpose_overlap_add:emit");
                }
                if !out_emit.is_null() {
                    unsafe { mlx_sys::mlx_array_delete(out_emit) };
                }
                if !out_tail.is_null() {
                    unsafe { mlx_sys::mlx_array_delete(out_tail) };
                }

                // Portable head-only tail fallback (never pads tail to full emit length).
                let y0 = y
                    .slice_axis(2, 0, 1)?
                    .reshape(&[batch, emit, out_channels])?;
                let y1 = y
                    .slice_axis(2, 1, 2)?
                    .reshape(&[batch, emit, out_channels])?;
                let next_tail = y1.slice_axis(1, emit - stride, emit)?.deep_copy()?;
                let emitted = if frames == 1 {
                    match &state.history {
                        Some(tail) => y0.add(tail)?,
                        None => y0,
                    }
                } else {
                    let prev_y1 = y1.slice_axis(1, 0, emit - stride)?;
                    match &state.history {
                        Some(tail) => y0.add(&MxArray::concatenate(tail, &prev_y1, 1)?)?,
                        None => {
                            let head = y0.slice_axis(1, 0, stride)?;
                            let body = y0.slice_axis(1, stride, emit)?.add(&prev_y1)?;
                            MxArray::concatenate(&head, &body, 1)?
                        }
                    }
                };
                state.history = Some(next_tail);
                return self.conv.add_bias(emitted);
            }
        }

        let overlap = kernel - stride;
        let mut output = self.conv.forward_without_bias(input)?;
        if let Some(tail) = &state.history {
            let length = output.shape_at(1)?;
            if length == overlap {
                output = output.add(tail)?;
            } else {
                let head = output.slice_axis(1, 0, overlap)?.add(tail)?;
                let rest = output.slice_axis(1, overlap, length)?;
                output = MxArray::concatenate(&head, &rest, 1)?;
            }
        }
        if overlap > 0 {
            state.history = Some(output.slice_axis(1, emit, emit + overlap)?.deep_copy()?);
        }
        // Bias is added only once, after overlap accumulation. Final overlap is the
        // causal right trim; it is discarded on end, never emitted as extra audio.
        self.conv.add_bias(output.slice_axis(1, 0, emit)?)
    }
}
