//! Qwen speech tokenizer decoder; explicit per-stream state throughout.
use super::{
    config::CodecConfig,
    transformer::{AttentionState, Decoder},
    weights::Weights,
};
use crate::{
    array::{DType, MxArray},
    nn::{
        Activations, Conv1d, LayerNorm, Linear,
        causal_conv::{CausalConv1d, CausalTransposeConv1d, ConvState},
    },
};
use napi::{Error, Result};
use std::{collections::HashMap, sync::atomic::AtomicBool};

/// The decoder is an F32 architecture: half-precision weights run slower
/// (bf16 conv/SDPA kernels) and measurably degrade output (~34 dB SNR loss,
/// PR-204 audit #5). Fail loudly instead of silently degrading.
#[doc(hidden)]
pub fn check_decoder_dtype(tensors: &HashMap<String, MxArray>) -> Result<()> {
    for (name, tensor) in tensors {
        if name.starts_with("decoder.") && tensor.dtype()? != DType::Float32 {
            return Err(Error::from_reason(format!(
                "Codec decoder tensor {name} must be float32 (got {:?})",
                tensor.dtype()?
            )));
        }
    }
    Ok(())
}

pub fn conv(w: &Weights, prefix: &str, stride: u32, dilation: u32, groups: u32) -> Result<Conv1d> {
    let (weight, bias) = w.conv(prefix, false)?;
    Conv1d::from_weights(
        &weight,
        bias.as_ref(),
        Some(stride),
        Some(0),
        Some(dilation),
        Some(groups),
    )
}
fn causal(w: &Weights, prefix: &str, dilation: u32, groups: u32) -> Result<CausalConv1d> {
    let (weight, bias) = w.conv(prefix, false)?;
    CausalConv1d::new_deferred(&weight, bias.as_ref(), dilation, groups)
}
fn transpose(w: &Weights, prefix: &str, stride: i32) -> Result<CausalTransposeConv1d> {
    let (weight, bias) = w.conv(prefix, true)?;
    CausalTransposeConv1d::new_deferred(weight, bias, stride)
}

pub fn codebook(w: &Weights, prefix: &str) -> Result<MxArray> {
    let sum = w.get(&format!("{prefix}.embedding_sum"))?;
    let usage = w.get(&format!("{prefix}.cluster_usage"))?;
    let size = usage.shape()?[0];
    sum.div(&usage.clip(Some(1e-5), None)?.reshape(&[size, 1])?)
}

#[doc(hidden)]
pub enum Codebooks {
    Single(MxArray),
    /// Multi-book RVQ concatenated along axis 0 (`[count * size, dim]`) with
    /// precomputed `[1, 1, count]` int32 index offsets so `decode` collapses
    /// `4 * count` sequential slice/reshape/take/add ops into 3 ops.
    Stacked {
        table: MxArray,
        offsets: MxArray,
        count: usize,
    },
    Separate(Vec<MxArray>),
}

#[doc(hidden)]
pub struct Rvq {
    pub books: Codebooks,
    pub output: Conv1d,
}
impl Rvq {
    #[doc(hidden)]
    pub fn from_books(books: Vec<MxArray>, output: Conv1d) -> Result<Self> {
        let codebooks = match books.len() {
            0 => return Err(Error::from_reason("Empty RVQ")),
            1 => Codebooks::Single(
                books
                    .into_iter()
                    .next()
                    .ok_or_else(|| Error::from_reason("Empty RVQ"))?,
            ),
            count => {
                let first_rows = books[0].shape_at(0)?;
                let first_dim = books[0].shape_at(1)?;
                let uniform = books.iter().all(|b| {
                    b.shape_at(0).ok() == Some(first_rows) && b.shape_at(1).ok() == Some(first_dim)
                }) && (count as i64)
                    .checked_mul(first_rows)
                    .is_some_and(|total| total <= i64::from(i32::MAX));
                if uniform {
                    let table = MxArray::concatenate_many(books.iter().collect(), Some(0))?;
                    let offset_vals: Vec<i32> =
                        (0..count).map(|i| (i as i64 * first_rows) as i32).collect();
                    let offsets = MxArray::from_int32(&offset_vals, &[1, 1, count as i64])?;
                    Codebooks::Stacked {
                        table,
                        offsets,
                        count,
                    }
                } else {
                    Codebooks::Separate(books)
                }
            }
        };
        Ok(Self {
            books: codebooks,
            output,
        })
    }

    fn load(w: &Weights, prefix: &str, count: usize) -> Result<Self> {
        let books = (0..count)
            .map(|i| codebook(w, &format!("{prefix}.vq.layers.{i}._codebook")))
            .collect::<Result<Vec<_>>>()?;
        Self::from_books(books, conv(w, &format!("{prefix}.output_proj"), 1, 1, 1)?)
    }

    #[doc(hidden)]
    pub fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        match &self.books {
            Codebooks::Single(book) => out.push(book),
            Codebooks::Stacked { table, offsets, .. } => {
                out.push(table);
                out.push(offsets);
            }
            Codebooks::Separate(books) => out.extend(books.iter()),
        }
    }

    #[doc(hidden)]
    pub fn decode(&self, codes: &MxArray, start: usize) -> Result<MxArray> {
        let sum = match &self.books {
            Codebooks::Single(book) => {
                let shape = codes.shape()?;
                let ids = codes
                    .slice_axis(2, start as i64, (start + 1) as i64)?
                    .reshape(&[shape[0], shape[1]])?;
                book.take(&ids, 0)?
            }
            Codebooks::Stacked {
                table,
                offsets,
                count,
            } => {
                let ids = codes
                    .slice_axis(2, start as i64, (start + *count) as i64)?
                    .add(offsets)?;
                table.take(&ids, 0)?.sum(Some(&[2]), Some(false))?
            }
            Codebooks::Separate(books) => {
                let shape = codes.shape()?;
                let mut acc = None;
                for (index, book) in books.iter().enumerate() {
                    let ids = codes
                        .slice_axis(2, (start + index) as i64, (start + index + 1) as i64)?
                        .reshape(&[shape[0], shape[1]])?;
                    let x = book.take(&ids, 0)?;
                    acc = Some(match acc {
                        Some(prev) => MxArray::add(&prev, &x)?,
                        None => x,
                    });
                }
                acc.ok_or_else(|| Error::from_reason("Empty RVQ"))?
            }
        };
        self.output.forward(&sum)
    }
}

fn is_float_dtype(dt: DType) -> bool {
    matches!(dt, DType::Float16 | DType::BFloat16 | DType::Float32)
}

fn exp_dtype(dt: DType) -> DType {
    if is_float_dtype(dt) {
        dt
    } else {
        DType::Float32
    }
}

/// MLX binary promotion when at least one operand is floating-point (or both
/// promote into a floating op): equal float dtypes stay equal,
/// `(Float16, BFloat16)` promotes to `Float32`, anything with `Float32`
/// promotes to `Float32`, and float + integer keeps that float dtype.
fn promote_float_dtypes(a: DType, b: DType) -> DType {
    match (a, b) {
        (DType::Float32, _) | (_, DType::Float32) => DType::Float32,
        (DType::Float16, DType::BFloat16) | (DType::BFloat16, DType::Float16) => DType::Float32,
        (DType::Float16, _) | (_, DType::Float16) => DType::Float16,
        (DType::BFloat16, _) | (_, DType::BFloat16) => DType::BFloat16,
        _ => DType::Float32,
    }
}

#[doc(hidden)]
pub struct Snake {
    pub alpha: MxArray,
    pub inv_beta: MxArray,
    pub param_dtype: DType,
}
impl Snake {
    #[doc(hidden)]
    pub fn from_raw(raw_alpha: &MxArray, raw_beta: &MxArray) -> Result<Self> {
        // Always compute `exp(raw_alpha)` and `1 / (exp(raw_beta) + 1e-9)` in
        // Float32 so FP16 checkpoints with negative `raw_beta` (e.g. `-12.0`,
        // where `1 / exp(-12) ≈ 1.63e5 > 65504`) cannot overflow `inv_beta` to
        // `+inf` and turn `0 * inf` into `NaN` at zero activations. Preserve
        // the original promoted parameter dtype (`param_dtype`) so mixed-dtype
        // activations (e.g. FP16 `x` with FP32 `alpha`/`beta`) promote to the
        // same output dtype as the unfused MLX graph instead of narrowing to
        // `x.dtype()`.
        let alpha_dt = raw_alpha.dtype()?;
        let beta_dt = raw_beta.dtype()?;
        let param_dtype = promote_float_dtypes(exp_dtype(alpha_dt), exp_dtype(beta_dt));
        let raw_alpha_f32 = if alpha_dt == DType::Float32 {
            raw_alpha.reshape(&[-1])?
        } else {
            raw_alpha.reshape(&[-1])?.astype(DType::Float32)?
        };
        let raw_beta_f32 = if beta_dt == DType::Float32 {
            raw_beta.reshape(&[-1])?
        } else {
            raw_beta.reshape(&[-1])?.astype(DType::Float32)?
        };
        let alpha = raw_alpha_f32.exp()?;
        let inv_beta = raw_beta_f32.exp()?.add_scalar(1e-9)?.reciprocal()?;
        Ok(Self {
            alpha,
            inv_beta,
            param_dtype,
        })
    }
    fn load(w: &Weights, prefix: &str) -> Result<Self> {
        Self::from_raw(
            &w.get(&format!("{prefix}.alpha"))?,
            &w.get(&format!("{prefix}.beta"))?,
        )
    }
    #[doc(hidden)]
    pub fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let x_dt = x.dtype()?;
        let out_dt = promote_float_dtypes(x_dt, self.param_dtype);
        if out_dt == x_dt {
            Activations::snake_beta(x, &self.alpha, &self.inv_beta)
        } else {
            Activations::snake_beta(&x.astype(out_dt)?, &self.alpha, &self.inv_beta)
        }
    }
    #[doc(hidden)]
    pub fn forward_with_bias(&self, x: &MxArray, bias: Option<&MxArray>) -> Result<MxArray> {
        let Some(bias) = bias else {
            return self.forward(x);
        };
        let x_dt = x.dtype()?;
        let b_dt = bias.dtype()?;
        if is_float_dtype(x_dt) || is_float_dtype(b_dt) {
            let sum_dt = promote_float_dtypes(x_dt, b_dt);
            let out_dt = promote_float_dtypes(sum_dt, self.param_dtype);
            if out_dt == sum_dt {
                return Activations::bias_snake_beta(x, bias, &self.alpha, &self.inv_beta);
            }
        }
        let z = x.add(bias)?;
        let out_dt = promote_float_dtypes(z.dtype()?, self.param_dtype);
        Activations::snake_beta(&z.astype(out_dt)?, &self.alpha, &self.inv_beta)
    }
    #[doc(hidden)]
    pub fn forward_with_bias_residual(
        &self,
        x: &MxArray,
        bias: Option<&MxArray>,
        residual: &MxArray,
    ) -> Result<(MxArray, MxArray)> {
        let x_dt = x.dtype()?;
        let r_dt = residual.dtype()?;
        let b_dt = match bias {
            Some(b) => Some(b.dtype()?),
            None => None,
        };
        if is_float_dtype(x_dt) || is_float_dtype(r_dt) || b_dt.is_some_and(is_float_dtype) {
            let mut sum_dt = x_dt;
            if let Some(b_dt) = b_dt
                && (is_float_dtype(sum_dt) || is_float_dtype(b_dt))
            {
                sum_dt = promote_float_dtypes(sum_dt, b_dt);
            }
            sum_dt = promote_float_dtypes(sum_dt, r_dt);
            let out_dt = promote_float_dtypes(sum_dt, self.param_dtype);
            if out_dt == sum_dt {
                return Activations::add_bias_residual_snake_beta(
                    x,
                    bias,
                    residual,
                    &self.alpha,
                    &self.inv_beta,
                );
            }
        }
        let h = match bias {
            Some(b) => x.add(b)?.add(residual)?,
            None => x.add(residual)?,
        };
        let out_dt = promote_float_dtypes(h.dtype()?, self.param_dtype);
        let y = Activations::snake_beta(&h.astype(out_dt)?, &self.alpha, &self.inv_beta)?;
        Ok((h, y))
    }
    #[doc(hidden)]
    pub fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.alpha);
        out.push(&self.inv_beta);
    }
}
#[doc(hidden)]
pub struct Residual {
    pub first: Snake,
    pub conv1: CausalConv1d,
    pub second: Snake,
    pub conv2: CausalConv1d,
}
#[derive(Default, Clone)]
#[doc(hidden)]
pub struct ResidualState {
    pub first: ConvState,
    pub second: ConvState,
}
impl Residual {
    fn load(w: &Weights, prefix: &str, dilation: u32) -> Result<Self> {
        Ok(Self {
            first: Snake::load(w, &format!("{prefix}.act1"))?,
            conv1: causal(w, &format!("{prefix}.conv1.conv"), dilation, 1)?,
            second: Snake::load(w, &format!("{prefix}.act2"))?,
            conv2: causal(w, &format!("{prefix}.conv2.conv"), 1, 1)?,
        })
    }
    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.first.collect_derived(out);
        if let Some(w) = self.conv1.gemm_weight_ref() {
            out.push(w);
        }
        self.second.collect_derived(out);
        if let Some(w) = self.conv2.gemm_weight_ref() {
            out.push(w);
        }
    }
}
#[doc(hidden)]
pub struct DecoderBlock {
    pub act: Snake,
    pub up: CausalTransposeConv1d,
    pub residuals: Vec<Residual>,
}
#[derive(Clone)]
#[doc(hidden)]
pub struct BlockState {
    pub up: ConvState,
    pub residuals: Vec<ResidualState>,
}
impl DecoderBlock {
    #[doc(hidden)]
    pub fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.act.collect_derived(out);
        if let Some(w) = self.up.gemm_weight_ref() {
            out.push(w);
        }
        for res in &self.residuals {
            res.collect_derived(out);
        }
    }
    /// Run one decoder block taking `act_in = self.act(prev_x)` and fusing the
    /// final residual's `conv2.bias + residual + next_snake` into one dispatch,
    /// returning `next_snake(block_output)`.
    #[doc(hidden)]
    pub fn step_fused(
        &self,
        act_in: &MxArray,
        state: &mut BlockState,
        next_snake: &Snake,
    ) -> Result<MxArray> {
        let mut x = self.up.step(act_in, &mut state.up)?;
        if self.residuals.is_empty() {
            return next_snake.forward(&x);
        }
        let mut res_act = self.residuals[0].first.forward(&x)?;
        let last_idx = self.residuals.len() - 1;
        for (idx, (res, res_state)) in self.residuals.iter().zip(&mut state.residuals).enumerate() {
            let h1 = res
                .conv1
                .step_without_bias(&res_act, &mut res_state.first)?;
            let a2 = res.second.forward_with_bias(&h1, res.conv1.bias())?;
            let h2 = res.conv2.step_without_bias(&a2, &mut res_state.second)?;
            let following_snake = if idx < last_idx {
                &self.residuals[idx + 1].first
            } else {
                next_snake
            };
            let (next_x, fused_act) =
                following_snake.forward_with_bias_residual(&h2, res.conv2.bias(), &x)?;
            x = next_x;
            if idx < last_idx {
                res_act = fused_act;
            } else {
                return Ok(fused_act);
            }
        }
        unreachable!("non-empty residuals loop always returns on last_idx")
    }
}
#[doc(hidden)]
pub struct ConvNext {
    depthwise: CausalConv1d,
    norm: LayerNorm,
    first: Linear,
    second: Linear,
    gamma: MxArray,
}
impl ConvNext {
    fn load(w: &Weights, prefix: &str, dim: i64, eps: f64) -> Result<Self> {
        Ok(Self {
            depthwise: causal(w, &format!("{prefix}.dwconv.conv"), 1, dim as u32)?,
            norm: w.norm(&format!("{prefix}.norm"), eps)?,
            first: w.linear(&format!("{prefix}.pwconv1"))?,
            second: w.linear(&format!("{prefix}.pwconv2"))?,
            gamma: w.get(&format!("{prefix}.gamma"))?,
        })
    }
    fn step(&self, x: &MxArray, state: &mut ConvState) -> Result<MxArray> {
        let h = self.norm.forward(&self.depthwise.step(x, state)?)?;
        x.add(
            &self
                .second
                .forward(&Activations::gelu_exact(&self.first.forward(&h)?)?)?
                .mul(&self.gamma)?,
        )
    }
}

pub struct CodecDecoder {
    pub config: CodecConfig,
    #[doc(hidden)]
    pub semantic: Rvq,
    #[doc(hidden)]
    pub acoustic: Rvq,
    #[doc(hidden)]
    pub pre: CausalConv1d,
    #[doc(hidden)]
    pub transformer: Decoder,
    #[doc(hidden)]
    pub input: Linear,
    #[doc(hidden)]
    pub output: Linear,
    #[doc(hidden)]
    pub upsample: Vec<(CausalTransposeConv1d, ConvNext)>,
    #[doc(hidden)]
    pub initial: CausalConv1d,
    #[doc(hidden)]
    pub blocks: Vec<DecoderBlock>,
    #[doc(hidden)]
    pub final_act: Snake,
    #[doc(hidden)]
    pub final_conv: CausalConv1d,
}
pub struct CodecState {
    pre: ConvState,
    #[doc(hidden)]
    pub transformer: Vec<AttentionState>,
    upsample: Vec<(ConvState, ConvState)>,
    initial: ConvState,
    blocks: Vec<BlockState>,
    final_conv: ConvState,
}
impl CodecState {
    /// Reuse immutable convolution history while isolating mutable KV buffers.
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            pre: self.pre.clone(),
            transformer: self
                .transformer
                .iter()
                .map(|state| {
                    Ok(AttentionState {
                        kv: state.kv.fork_with_extra_capacity(state.kv.growth_step())?,
                        position: state.position,
                    })
                })
                .collect::<Result<_>>()?,
            upsample: self.upsample.clone(),
            initial: self.initial.clone(),
            blocks: self.blocks.clone(),
            final_conv: self.final_conv.clone(),
        })
    }

    fn retained(&self) -> Vec<&MxArray> {
        let mut arrays = Vec::new();
        arrays.extend(self.pre.history.as_ref());
        for state in &self.transformer {
            arrays.extend(state.kv.keys_ref());
            arrays.extend(state.kv.values_ref());
        }
        for (up, next) in &self.upsample {
            arrays.extend(up.history.as_ref());
            arrays.extend(next.history.as_ref());
        }
        arrays.extend(self.initial.history.as_ref());
        for block in &self.blocks {
            arrays.extend(block.up.history.as_ref());
            for residual in &block.residuals {
                arrays.extend(residual.first.history.as_ref());
                arrays.extend(residual.second.history.as_ref());
            }
        }
        arrays.extend(self.final_conv.history.as_ref());
        arrays
    }

    /// Allocated bytes of the retained state, including unused KV rows.
    pub fn nbytes(&self) -> u64 {
        self.retained().iter().map(|x| x.nbytes() as u64).sum()
    }

    /// Materialize every retained tail, including histories not needed by the
    /// most recent PCM output, so a prepared prefix retains no growing graph.
    #[doc(hidden)]
    pub fn eval(&self) -> Result<()> {
        MxArray::eval_arrays(&self.retained())
    }

    /// Submit the same materialization without waiting, so the next chunk's
    /// graph build overlaps the GPU eval. The final `eval` still performs the
    /// one synchronous wait.
    fn eval_async(&self) {
        MxArray::async_eval_arrays(&self.retained());
    }
}
impl CodecDecoder {
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn load(w: &Weights, config: CodecConfig) -> Result<Self> {
        let codec = Self::load_deferred(w, config)?;
        let mut derived = Vec::new();
        codec.collect_derived(&mut derived);
        super::weights::eval_chunks(&derived)?;
        Ok(codec)
    }

    pub(super) fn load_deferred(w: &Weights, config: CodecConfig) -> Result<Self> {
        let c = &config.decoder_config;
        for rvq in ["rvq_first", "rvq_rest"] {
            let (weight, _) = w.conv(&format!("decoder.quantizer.{rvq}.output_proj"), false)?;
            if weight.shape()?.as_ref() != [c.codebook_dim, 1, c.codebook_dim / 2] {
                return Err(Error::from_reason(
                    "Codec projection shape differs from configuration",
                ));
            }
        }
        check_decoder_dtype(&w.tensors)?;
        let (initial, _) = w.conv("decoder.decoder.0.conv", false)?;
        if initial.shape()?[0] != c.decoder_dim || initial.shape()?[2] != c.latent_dim {
            return Err(Error::from_reason(
                "Codec decoder width differs from configuration",
            ));
        }
        let transformer = Decoder::load_deferred(
            w,
            "decoder.pre_transformer",
            &c.transformer,
            false,
            true,
            true,
        )?;
        let upsample = c
            .upsampling_ratios
            .iter()
            .enumerate()
            .map(|(i, &rate)| {
                Ok((
                    transpose(w, &format!("decoder.upsample.{i}.0.conv"), rate)?,
                    ConvNext::load(
                        w,
                        &format!("decoder.upsample.{i}.1"),
                        c.latent_dim,
                        c.convnext_norm_eps,
                    )?,
                ))
            })
            .collect::<Result<_>>()?;
        let blocks = c
            .upsample_rates
            .iter()
            .enumerate()
            .map(|(i, &rate)| {
                let p = format!("decoder.decoder.{}.block", i + 1);
                // DAC residual dilation schedule is part of this tokenizer architecture.
                let residuals = c
                    .residual_dilations
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(j, d)| Residual::load(w, &format!("{p}.{}", j + 2), d))
                    .collect::<Result<_>>()?;
                Ok(DecoderBlock {
                    act: Snake::load(w, &format!("{p}.0"))?,
                    up: transpose(w, &format!("{p}.1.conv"), rate)?,
                    residuals,
                })
            })
            .collect::<Result<_>>()?;
        let last = c.upsample_rates.len() + 1;
        Ok(Self {
            semantic: Rvq::load(w, "decoder.quantizer.rvq_first", c.num_semantic_quantizers)?,
            acoustic: Rvq::load(
                w,
                "decoder.quantizer.rvq_rest",
                c.num_quantizers - c.num_semantic_quantizers,
            )?,
            pre: causal(w, "decoder.pre_conv.conv", 1, 1)?,
            transformer,
            input: w.linear("decoder.pre_transformer.input_proj")?,
            output: w.linear("decoder.pre_transformer.output_proj")?,
            upsample,
            initial: causal(w, "decoder.decoder.0.conv", 1, 1)?,
            blocks,
            final_act: Snake::load(w, &format!("decoder.decoder.{last}"))?,
            final_conv: causal(w, &format!("decoder.decoder.{}.conv", last + 1), 1, 1)?,
            config,
        })
    }

    #[doc(hidden)]
    pub fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        self.semantic.collect_derived(out);
        self.acoustic.collect_derived(out);
        if let Some(w) = self.pre.gemm_weight_ref() {
            out.push(w);
        }
        self.transformer.collect_derived(out);
        for (up, next) in &self.upsample {
            if let Some(w) = up.gemm_weight_ref() {
                out.push(w);
            }
            if let Some(w) = next.depthwise.gemm_weight_ref() {
                out.push(w);
            }
        }
        if let Some(w) = self.initial.gemm_weight_ref() {
            out.push(w);
        }
        for block in &self.blocks {
            block.collect_derived(out);
        }
        self.final_act.collect_derived(out);
        if let Some(w) = self.final_conv.gemm_weight_ref() {
            out.push(w);
        }
    }
    pub fn state(&self) -> CodecState {
        CodecState {
            pre: ConvState::default(),
            transformer: self.transformer.state(),
            upsample: self
                .upsample
                .iter()
                .map(|_| (ConvState::default(), ConvState::default()))
                .collect(),
            initial: ConvState::default(),
            blocks: self
                .blocks
                .iter()
                .map(|b| BlockState {
                    up: ConvState::default(),
                    residuals: b
                        .residuals
                        .iter()
                        .map(|_| ResidualState::default())
                        .collect(),
                })
                .collect(),
            final_conv: ConvState::default(),
        }
    }
    /// Codes use [batch, frames, codebooks]; the count is independent of code values.
    pub fn step(&self, codes: &MxArray, state: &mut CodecState) -> Result<MxArray> {
        let frames = self.frames(codes, state)?;
        let x = self.conv_stack(&frames, state)?;
        if x.shape()?[1] != codes.shape_at(1)? * self.config.decode_upsample_rate as i64 {
            return Err(Error::from_reason(
                "Codec output length differs from configured upsample rate",
            ));
        }
        x.reshape(&[-1])
    }
    /// Quantizer, pre-conv and transformer: one latent frame per code frame.
    fn frames(&self, codes: &MxArray, state: &mut CodecState) -> Result<MxArray> {
        let shape = codes.shape()?;
        if shape.len() != 3
            || shape[2] != self.config.decoder_config.num_quantizers as i64
            || shape[1] == 0
        {
            return Err(Error::from_reason("Invalid speech codec token shape"));
        }
        let x = self.semantic.decode(codes, 0)?.add(
            &self
                .acoustic
                .decode(codes, self.config.decoder_config.num_semantic_quantizers)?,
        )?;
        let x = self.pre.step(&x, &mut state.pre)?;
        let x = self
            .transformer
            .forward(&self.input.forward(&x)?, &mut state.transformer)?;
        self.output.forward(&x)
    }
    fn conv_stack(&self, frames: &MxArray, state: &mut CodecState) -> Result<MxArray> {
        let mut x = frames.clone();
        for ((up, next), (up_state, next_state)) in self.upsample.iter().zip(&mut state.upsample) {
            x = next.step(&up.step(&x, up_state)?, next_state)?;
        }
        let init_nobias = self.initial.step_without_bias(&x, &mut state.initial)?;
        let first_snake = self
            .blocks
            .first()
            .map_or(&self.final_act, |block| &block.act);
        let mut next_act = first_snake.forward_with_bias(&init_nobias, self.initial.bias())?;
        for (idx, (block, block_state)) in self.blocks.iter().zip(&mut state.blocks).enumerate() {
            let after_block_snake = self
                .blocks
                .get(idx + 1)
                .map_or(&self.final_act, |next_block| &next_block.act);
            next_act = block.step_fused(&next_act, block_state, after_block_snake)?;
        }
        self.final_conv
            .step(&next_act, &mut state.final_conv)?
            .clip(Some(-1.), Some(1.))
    }
    /// Trailing latent frames that fix every conv-stack history bit for bit,
    /// walked back from the final convolution through each layer's geometry.
    #[doc(hidden)]
    pub fn conv_stack_frames(&self) -> i64 {
        let mut n = self.final_conv.inputs_for(0);
        for block in self.blocks.iter().rev() {
            for residual in block.residuals.iter().rev() {
                n = residual.conv1.inputs_for(residual.conv2.inputs_for(n));
            }
            n = block.up.inputs_for(n);
        }
        n = self.initial.inputs_for(n);
        for (up, next) in self.upsample.iter().rev() {
            n = up.inputs_for(next.depthwise.inputs_for(n));
        }
        n
    }
    #[cfg(any(test, feature = "test-hooks"))]
    #[cfg_attr(not(feature = "test-hooks"), allow(dead_code))]
    #[doc(hidden)]
    pub fn decode(&self, codes: &MxArray) -> Result<MxArray> {
        self.step(codes, &mut self.state())
    }

    /// Prepare a reusable reference prefix without retaining its PCM or a
    /// reference-length decoder graph. One codec frame bounds temporary memory.
    /// `step` must stay per-frame: multi-frame shapes change conv/GEMM tiling
    /// and are not bit-identical to the 1-frame loop (chunked runs verified
    /// against this loop diverge in sample 0). Frames before the last
    /// `conv_stack_frames` skip the conv stack, which then starts from an
    /// empty state and still ends with the same bits. The history
    /// materialization is submitted asynchronously so each frame's graph build
    /// overlaps the GPU eval of the previous one, then the final `eval`
    /// performs the one synchronous wait that bounds retained state and
    /// surfaces eval errors.
    pub fn prepare_prefix(&self, codes: &MxArray, cancelled: &AtomicBool) -> Result<CodecState> {
        let mut state = self.state();
        let count = codes.shape_at(1)?;
        let tail = count - self.conv_stack_frames();
        for frame in 0..count {
            super::check_cancelled(cancelled)?;
            let frames = self.frames(&codes.slice_axis(1, frame, frame + 1)?, &mut state)?;
            if frame >= tail {
                let _ = self.conv_stack(&frames, &mut state)?;
            }
            state.eval_async();
        }
        super::check_cancelled(cancelled)?;
        for layer_state in &mut state.transformer {
            layer_state.kv.compact()?;
        }
        state.eval()?;
        Ok(state)
    }
}
