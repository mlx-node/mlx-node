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
fn check_decoder_dtype(tensors: &HashMap<String, MxArray>) -> Result<()> {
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

enum Codebooks {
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

struct Rvq {
    books: Codebooks,
    output: Conv1d,
}
impl Rvq {
    fn from_books(books: Vec<MxArray>, output: Conv1d) -> Result<Self> {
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

    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        match &self.books {
            Codebooks::Single(book) => out.push(book),
            Codebooks::Stacked { table, offsets, .. } => {
                out.push(table);
                out.push(offsets);
            }
            Codebooks::Separate(books) => out.extend(books.iter()),
        }
    }

    fn decode(&self, codes: &MxArray, start: usize) -> Result<MxArray> {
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

struct Snake {
    alpha: MxArray,
    inv_beta: MxArray,
    param_dtype: DType,
}
impl Snake {
    fn from_raw(raw_alpha: &MxArray, raw_beta: &MxArray) -> Result<Self> {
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
    fn forward(&self, x: &MxArray) -> Result<MxArray> {
        let x_dt = x.dtype()?;
        let out_dt = promote_float_dtypes(x_dt, self.param_dtype);
        if out_dt == x_dt {
            Activations::snake_beta(x, &self.alpha, &self.inv_beta)
        } else {
            Activations::snake_beta(&x.astype(out_dt)?, &self.alpha, &self.inv_beta)
        }
    }
    fn forward_with_bias(&self, x: &MxArray, bias: Option<&MxArray>) -> Result<MxArray> {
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
    fn forward_with_bias_residual(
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
    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
        out.push(&self.alpha);
        out.push(&self.inv_beta);
    }
}
struct Residual {
    first: Snake,
    conv1: CausalConv1d,
    second: Snake,
    conv2: CausalConv1d,
}
#[derive(Default, Clone)]
struct ResidualState {
    first: ConvState,
    second: ConvState,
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
struct DecoderBlock {
    act: Snake,
    up: CausalTransposeConv1d,
    residuals: Vec<Residual>,
}
#[derive(Clone)]
struct BlockState {
    up: ConvState,
    residuals: Vec<ResidualState>,
}
impl DecoderBlock {
    fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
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
    fn step_fused(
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
struct ConvNext {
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
    semantic: Rvq,
    acoustic: Rvq,
    pre: CausalConv1d,
    transformer: Decoder,
    input: Linear,
    output: Linear,
    upsample: Vec<(CausalTransposeConv1d, ConvNext)>,
    initial: CausalConv1d,
    blocks: Vec<DecoderBlock>,
    final_act: Snake,
    final_conv: CausalConv1d,
}
pub struct CodecState {
    pre: ConvState,
    transformer: Vec<AttentionState>,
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
    fn eval(&self) -> Result<()> {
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
    #[cfg(test)]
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

    pub(super) fn collect_derived<'a>(&'a self, out: &mut Vec<&'a MxArray>) {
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
    fn conv_stack_frames(&self) -> i64 {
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
    #[cfg(test)]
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

#[cfg(test)]
mod tests {
    use super::super::weights::eval_chunks;
    use super::*;

    #[test]
    fn decoder_dtype_guard_rejects_half_weights() {
        let tensors = |decoder_dtype: DType| {
            HashMap::from([
                (
                    "decoder.pre_transformer.input_proj.weight".to_string(),
                    MxArray::from_float32(&[0.; 4], &[2, 2])
                        .unwrap()
                        .astype(decoder_dtype)
                        .unwrap(),
                ),
                (
                    "decoder.decoder.0.conv.weight".to_string(),
                    MxArray::from_float32(&[0.; 8], &[2, 2, 2])
                        .unwrap()
                        .astype(decoder_dtype)
                        .unwrap(),
                ),
                // The encoder is a separate family with its own checks.
                (
                    "encoder.encoder.0.conv.weight".to_string(),
                    MxArray::from_float32(&[0.; 4], &[2, 2]).unwrap(),
                ),
            ])
        };
        check_decoder_dtype(&tensors(DType::Float32)).unwrap();
        let err = check_decoder_dtype(&tensors(DType::BFloat16)).unwrap_err();
        assert!(err.reason.contains("must be float32"), "{err:?}");
    }

    /// `prepare_prefix` must retain bit-identical state: async-evaluating the
    /// histories between frames and skipping the conv stack before its tail
    /// cannot change the continuation's PCM bits.
    #[test]
    #[ignore = "Requires a Qwen3-TTS checkpoint in TTS_TEST_MODEL"]
    fn prepare_prefix_matches_per_frame() {
        use super::super::config::{CodecConfig, read_json};
        use super::super::weights::Weights;
        use std::path::Path;

        let root = Path::new(&std::env::var("TTS_TEST_MODEL").unwrap()).join("speech_tokenizer");
        let weights = Weights::load(&root).unwrap();
        let config: CodecConfig = read_json(&root.join("config.json")).unwrap();
        let codec = CodecDecoder::load(&weights, config).unwrap();
        let groups = codec.config.decoder_config.num_quantizers as i64;
        // 19 prefix frames fill the state; 4 continuation frames decode
        // through it so history differences surface in the PCM bits.
        let values: Vec<i32> = (0..23 * groups)
            .map(|i| ((i * 37 + 11) % 1024) as i32)
            .collect();
        let codes = MxArray::from_int32(&values, &[1, 23, groups]).unwrap();
        let prefix = codes.slice_axis(1, 0, 19).unwrap();
        let continuation = codes.slice_axis(1, 19, 23).unwrap();
        assert!(codec.conv_stack_frames() < 19);
        let prepared = codec
            .prepare_prefix(&prefix, &AtomicBool::new(false))
            .unwrap();
        let mut legacy = codec.state();
        for frame in 0..19i64 {
            let _ = codec
                .step(
                    &prefix.slice_axis(1, frame, frame + 1).unwrap(),
                    &mut legacy,
                )
                .unwrap();
            legacy.eval().unwrap();
        }
        let decode = |mut state: CodecState| {
            codec
                .step(&continuation, &mut state)
                .unwrap()
                .to_float32()
                .unwrap()
        };
        let a = decode(prepared.fork().unwrap());
        let b = decode(legacy);
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "sample {i}: prepared prefix changed PCM bits"
            );
        }
    }

    #[test]
    fn stacked_rvq_decode_matches_per_book_loop() -> Result<()> {
        let make = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.173).sin() * 0.5)
                .collect();
            MxArray::from_float32(&data, shape).unwrap()
        };
        let count = 15usize;
        let vocab = 64i64;
        let dim = 32i64;
        let out_dim = 48i64;
        let books: Vec<MxArray> = (0..count)
            .map(|i| make(&[vocab, dim], (i as f32 + 1.0) * 3.1))
            .collect();
        let proj_w = make(&[out_dim, 1, dim], 7.0);
        let proj_b = make(&[out_dim], 1.5);
        let out_conv =
            Conv1d::from_weights(&proj_w, Some(&proj_b), Some(1), Some(0), Some(1), Some(1))?;

        let stacked = Rvq::from_books(books.clone(), out_conv)?;
        let mut derived = Vec::new();
        stacked.collect_derived(&mut derived);
        eval_chunks(&derived)?;
        assert!(matches!(stacked.books, Codebooks::Stacked { .. }));

        let separate = Rvq {
            books: Codebooks::Separate(books),
            output: Conv1d::from_weights(
                &proj_w,
                Some(&proj_b),
                Some(1),
                Some(0),
                Some(1),
                Some(1),
            )?,
        };

        for (b, t) in [(1i64, 1i64), (1, 8), (2, 5)] {
            let total_groups = (count + 1) as i64;
            let vals: Vec<i32> = (0..b * t * total_groups)
                .map(|i| ((i * 29 + 7) % vocab) as i32)
                .collect();
            let codes = MxArray::from_int32(&vals, &[b, t, total_groups])?;
            let got = stacked.decode(&codes, 1)?.to_float32_vec()?;
            let want = separate.decode(&codes, 1)?.to_float32_vec()?;
            assert_eq!(got.len(), want.len());
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "stacked RVQ mismatch b={b} t={t}: max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn fused_snake_residual_conv_stack_matches_unfused_reference() -> Result<()> {
        let make = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.23).sin() * 0.35)
                .collect();
            MxArray::from_float32(&data, shape).unwrap()
        };
        let make_snake = |ch: i64, seed: f32| -> Result<(Snake, MxArray, MxArray)> {
            let raw_a = make(&[ch], seed);
            let raw_b = make(&[ch], seed + 1.7);
            let snake = Snake::from_raw(&raw_a, &raw_b)?;
            let alpha = raw_a.reshape(&[-1])?.exp()?;
            let beta = raw_b.reshape(&[-1])?.exp()?.add_scalar(1e-9)?;
            Ok((snake, alpha, beta))
        };
        let unfused_snake = |x: &MxArray, alpha: &MxArray, beta: &MxArray| -> Result<MxArray> {
            x.add(&x.mul(alpha)?.sin()?.square()?.div(beta)?)
        };

        // 2 blocks: ch 16 -> up(stride=2) -> ch 8 (3 dilations 1,3,9) -> up(stride=2) -> ch 4 (3 dilations 1,3,9) -> final_conv -> 1
        let initial =
            CausalConv1d::new_deferred(&make(&[16, 3, 12], 0.5), Some(&make(&[16], 0.9)), 1, 1)?;
        let (b0_act, b0_a, b0_b) = make_snake(16, 1.0)?;
        let b0_up =
            CausalTransposeConv1d::new_deferred(make(&[8, 4, 16], 2.0), Some(make(&[8], 2.5)), 2)?;
        let mut b0_res = Vec::new();
        let mut b0_res_ref = Vec::new();
        for (j, &dil) in [1u32, 3, 9].iter().enumerate() {
            let s = 3.0 + j as f32 * 2.0;
            let (f, fa, fb) = make_snake(8, s)?;
            let c1 = CausalConv1d::new_deferred(
                &make(&[8, 3, 8], s + 0.3),
                Some(&make(&[8], s + 0.5)),
                dil,
                1,
            )?;
            let (sec, sa, sb) = make_snake(8, s + 0.8)?;
            let c2 = CausalConv1d::new_deferred(
                &make(&[8, 1, 8], s + 1.1),
                Some(&make(&[8], s + 1.3)),
                1,
                1,
            )?;
            b0_res.push(Residual {
                first: f,
                conv1: c1,
                second: sec,
                conv2: c2,
            });
            b0_res_ref.push((fa, fb, sa, sb));
        }

        let (b1_act, b1_a, b1_b) = make_snake(8, 10.0)?;
        let b1_up =
            CausalTransposeConv1d::new_deferred(make(&[4, 4, 8], 11.0), Some(make(&[4], 11.5)), 2)?;
        let mut b1_res = Vec::new();
        let mut b1_res_ref = Vec::new();
        for (j, &dil) in [1u32, 3, 9].iter().enumerate() {
            let s = 12.0 + j as f32 * 2.0;
            let (f, fa, fb) = make_snake(4, s)?;
            let c1 = CausalConv1d::new_deferred(
                &make(&[4, 3, 4], s + 0.3),
                Some(&make(&[4], s + 0.5)),
                dil,
                1,
            )?;
            let (sec, sa, sb) = make_snake(4, s + 0.8)?;
            let c2 = CausalConv1d::new_deferred(
                &make(&[4, 1, 4], s + 1.1),
                Some(&make(&[4], s + 1.3)),
                1,
                1,
            )?;
            b1_res.push(Residual {
                first: f,
                conv1: c1,
                second: sec,
                conv2: c2,
            });
            b1_res_ref.push((fa, fb, sa, sb));
        }

        let (final_act, fin_a, fin_b) = make_snake(4, 20.0)?;
        let final_conv =
            CausalConv1d::new_deferred(&make(&[1, 3, 4], 21.0), Some(&make(&[1], 21.5)), 1, 1)?;

        let blocks = vec![
            DecoderBlock {
                act: b0_act,
                up: b0_up,
                residuals: b0_res,
            },
            DecoderBlock {
                act: b1_act,
                up: b1_up,
                residuals: b1_res,
            },
        ];
        let block_refs = [(b0_a, b0_b, b0_res_ref), (b1_a, b1_b, b1_res_ref)];

        // Materialize all deferred weights in one batch.
        let mut derived = Vec::new();
        if let Some(w) = initial.gemm_weight_ref() {
            derived.push(w);
        }
        for blk in &blocks {
            blk.collect_derived(&mut derived);
        }
        final_act.collect_derived(&mut derived);
        if let Some(w) = final_conv.gemm_weight_ref() {
            derived.push(w);
        }
        eval_chunks(&derived)?;

        let input = make(&[1, 8, 12], 30.0);
        let new_states = || {
            (
                ConvState::default(),
                blocks
                    .iter()
                    .map(|b| BlockState {
                        up: ConvState::default(),
                        residuals: b
                            .residuals
                            .iter()
                            .map(|_| ResidualState::default())
                            .collect(),
                    })
                    .collect::<Vec<_>>(),
                ConvState::default(),
            )
        };
        let (mut f_init, mut f_blocks, mut f_fin) = new_states();
        let (mut r_init, mut r_blocks, mut r_fin) = new_states();

        let mut at = 0i64;
        for chunk in [1i64, 1, 2, 4] {
            let x_chunk = input.slice_axis(1, at, at + chunk)?;
            at += chunk;

            // Fused path
            let init_nb = initial.step_without_bias(&x_chunk, &mut f_init)?;
            let mut next_act = blocks[0].act.forward_with_bias(&init_nb, initial.bias())?;
            for (idx, (blk, st)) in blocks.iter().zip(&mut f_blocks).enumerate() {
                let after = blocks.get(idx + 1).map_or(&final_act, |nb| &nb.act);
                next_act = blk.step_fused(&next_act, st, after)?;
            }
            let fused_out = final_conv
                .step(&next_act, &mut f_fin)?
                .clip(Some(-1.), Some(1.))?
                .to_float32_vec()?;

            // Unfused reference path
            let mut rx = initial.step(&x_chunk, &mut r_init)?;
            for ((blk, st), (ba, bb, res_refs)) in blocks.iter().zip(&mut r_blocks).zip(&block_refs)
            {
                rx = blk.up.step(&unfused_snake(&rx, ba, bb)?, &mut st.up)?;
                for ((res, rst), (fa, fb, sa, sb)) in
                    blk.residuals.iter().zip(&mut st.residuals).zip(res_refs)
                {
                    let h = res
                        .conv1
                        .step(&unfused_snake(&rx, fa, fb)?, &mut rst.first)?;
                    rx = rx.add(
                        &res.conv2
                            .step(&unfused_snake(&h, sa, sb)?, &mut rst.second)?,
                    )?;
                }
            }
            let ref_out = final_conv
                .step(&unfused_snake(&rx, &fin_a, &fin_b)?, &mut r_fin)?
                .clip(Some(-1.), Some(1.))?
                .to_float32_vec()?;

            assert_eq!(fused_out.len(), ref_out.len());
            let max_diff = fused_out
                .iter()
                .zip(&ref_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "chunk={chunk}: fused conv_stack diverged from unfused by {max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn fp16_snake_beta_negative_beta_avoids_reciprocal_overflow_and_nan() -> Result<()> {
        // For FP16 `raw_beta = -12.0`, `exp(-12) ≈ 6.144e-6`, whose FP16
        // reciprocal overflows 65504 to `+inf`, turning `0 * inf` into `NaN`
        // at `x = 0`. `Snake::from_raw` must compute `alpha` and `inv_beta` in
        // Float32 so all three Snake paths stay finite and exact at zero.
        let ch = 4usize;
        let raw_alpha_f16 = MxArray::from_float32(&[-0.5, 0.0, -1.0, -0.25], &[ch as i64])?
            .astype(DType::Float16)?;
        let raw_beta_f16 =
            MxArray::from_float32(&[-12.0; 4], &[ch as i64])?.astype(DType::Float16)?;
        let snake = Snake::from_raw(&raw_alpha_f16, &raw_beta_f16)?;
        assert_eq!(snake.alpha.dtype()?, DType::Float32);
        assert_eq!(snake.inv_beta.dtype()?, DType::Float32);
        let inv_beta_vals = snake.inv_beta.to_float32_vec()?;
        assert!(
            inv_beta_vals.iter().all(|v| v.is_finite() && *v > 65504.0),
            "Float32 inv_beta should preserve >FP16-max finite value (~1.63e5), got {inv_beta_vals:?}"
        );

        let a_ref = raw_alpha_f16.to_float32_vec()?;
        let b_ref = raw_beta_f16.to_float32_vec()?;
        let ref_snake_f16 = |z_vals: &[f32], shape: &[i64]| -> Result<Vec<f32>> {
            let out_f32: Vec<f32> = z_vals
                .iter()
                .enumerate()
                .map(|(idx, &z)| {
                    let c = idx % ch;
                    let a = f64::from(a_ref[c]).exp();
                    let b = f64::from(b_ref[c]).exp() + 1e-9;
                    let s = (f64::from(z) * a).sin();
                    (f64::from(z) + (s * s) / b) as f32
                })
                .collect();
            MxArray::from_float32(&out_f32, shape)?
                .astype(DType::Float16)?
                .to_float32_vec()
        };

        let row_vals = [0.0f32, 1e-4, -1e-4, 1e-3, 0.5];
        let shape = [1i64, row_vals.len() as i64, ch as i64];
        let x_data: Vec<f32> = row_vals
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, ch))
            .collect();
        let x_f16 = MxArray::from_float32(&x_data, &shape)?.astype(DType::Float16)?;
        let x_q = x_f16.to_float32_vec()?;

        let assert_fp16_close = |label: &str, got: &[f32], want: &[f32], z_in: &[f32]| {
            assert_eq!(got.len(), want.len(), "{label}: length mismatch");
            for i in 0..got.len() {
                assert!(
                    got[i].is_finite(),
                    "{label}[{i}]: non-finite output {} (z={})",
                    got[i],
                    z_in[i]
                );
                if z_in[i] == 0.0 {
                    assert_eq!(got[i], 0.0, "{label}[{i}]: expected exact 0.0 at z=0");
                }
                let tol = 1e-4f32.max(want[i].abs() * 2e-3);
                assert!(
                    (got[i] - want[i]).abs() <= tol,
                    "{label}[{i}] (z={}): got {} want {} (tol={tol})",
                    z_in[i],
                    got[i],
                    want[i]
                );
            }
        };

        // 1. forward
        let y = snake.forward(&x_f16)?;
        assert_eq!(y.dtype()?, DType::Float16);
        let y_vals = y.to_float32_vec()?;
        let y_ref = ref_snake_f16(&x_q, &shape)?;
        assert_fp16_close("forward", &y_vals, &y_ref, &x_q);

        // 2. forward_with_bias (exercises z = 0 both at x = 0 and cancellation x = -bias)
        let bias_f16 = MxArray::from_float32(&[0.0, 1e-4, -1e-4, 0.0], &[ch as i64])?
            .astype(DType::Float16)?;
        let yb = snake.forward_with_bias(&x_f16, Some(&bias_f16))?;
        assert_eq!(yb.dtype()?, DType::Float16);
        let z_bias = x_f16.add(&bias_f16)?.to_float32_vec()?;
        let yb_ref = ref_snake_f16(&z_bias, &shape)?;
        assert_fp16_close("forward_with_bias", &yb.to_float32_vec()?, &yb_ref, &z_bias);

        // 3. forward_with_bias_residual (both with and without bias)
        let res_data: Vec<f32> = [0.0f32, -1e-4, 1e-4, -1e-3, 0.0]
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, ch))
            .collect();
        let res_f16 = MxArray::from_float32(&res_data, &shape)?.astype(DType::Float16)?;
        for (label, opt_bias) in [
            ("forward_with_bias_residual(some)", Some(&bias_f16)),
            ("forward_with_bias_residual(none)", None),
        ] {
            let (h, yr) = snake.forward_with_bias_residual(&x_f16, opt_bias, &res_f16)?;
            assert_eq!(h.dtype()?, DType::Float16);
            assert_eq!(yr.dtype()?, DType::Float16);
            let h_q = h.to_float32_vec()?;
            let x_plus_b = match opt_bias {
                Some(b) => x_f16.add(b)?,
                None => x_f16.clone(),
            };
            let expected_h = x_plus_b.add(&res_f16)?.to_float32_vec()?;
            assert_eq!(h_q, expected_h, "{label}: residual sum mismatch");
            let yr_ref = ref_snake_f16(&h_q, &shape)?;
            assert_fp16_close(label, &yr.to_float32_vec()?, &yr_ref, &h_q);
        }
        Ok(())
    }

    #[test]
    fn fp16_snake_beta_preserves_per_op_bias_and_residual_rounding() -> Result<()> {
        // In FP16, 1.0 has 1 ULP = 2^-10 and an even LSB, so `f16(1.0 + 2^-11) == 1.0`.
        // Adding `residual = -1.0` after rounding `x + bias` to FP16 cancels to exact 0.0;
        // keeping `x + bias` unrounded in F32 leaves `2^-11`, which `raw_beta = -12.0`
        // (`inv_beta ≈ 1.63e5`) amplifies into a non-zero activation (~0.039).
        let half_ulp = 1.0_f32 / 2048.0; // 2^-11 (exact in FP16)
        let one_ulp = 1.0_f32 / 1024.0; // 2^-10 (exact in FP16)
        let two_ulp = 1.0_f32 / 512.0; // 2^-9  (exact in FP16)

        let raw_alpha =
            MxArray::from_float32(&[0.0, 0.0, -3.0, -4.0], &[4])?.astype(DType::Float16)?;
        let raw_beta =
            MxArray::from_float32(&[-12.0, -12.0, -3.0, -4.0], &[4])?.astype(DType::Float16)?;
        let snake = Snake::from_raw(&raw_alpha, &raw_beta)?;

        let x = MxArray::from_float32(&[1.0, 1.0 + one_ulp, 0.5, -1.0], &[1, 1, 4])?
            .astype(DType::Float16)?;
        let bias = MxArray::from_float32(&[half_ulp, half_ulp, half_ulp, -half_ulp], &[4])?
            .astype(DType::Float16)?;
        let residual = MxArray::from_float32(&[-1.0, -(1.0 + two_ulp), -0.25, 0.75], &[1, 1, 4])?
            .astype(DType::Float16)?;

        let (h, y) = snake.forward_with_bias_residual(&x, Some(&bias), &residual)?;
        let ref_h = x.add(&bias)?.add(&residual)?;
        let ref_y = snake.forward(&ref_h)?;

        let h_vals = h.to_float32_vec()?;
        let y_vals = y.to_float32_vec()?;
        let ref_h_vals = ref_h.to_float32_vec()?;
        let ref_y_vals = ref_y.to_float32_vec()?;

        // Lane 0 (round-to-even down) and lane 1 (round-to-even up) both cancel to exact 0.0.
        assert_eq!(
            h_vals[0], 0.0,
            "lane 0 h must cancel to 0.0 after FP16 bias rounding"
        );
        assert_eq!(y_vals[0], 0.0, "lane 0 y must be 0.0 at cancellation lane");
        assert_eq!(
            h_vals[1], 0.0,
            "lane 1 h must cancel to 0.0 after FP16 bias rounding"
        );
        assert_eq!(y_vals[1], 0.0, "lane 1 y must be 0.0 at cancellation lane");
        assert_eq!(
            h_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_h_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "fused h must match unfused (x + bias) + residual bit-for-bit"
        );
        assert_eq!(
            y_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_y_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "fused y must match unfused SnakeBeta((x + bias) + residual) bit-for-bit"
        );

        // `forward_with_bias` (and the fused Metal `bias_snake_beta` kernel)
        // must round `x + bias` to FP16 before SnakeBeta: with `alpha = pi`
        // (`sin(pi * 1.0)^2 == 0`), an unrounded `1.0 + 2^-11` produces
        // `y ≈ 1.383` instead of `1.0`.
        let pi_ln = std::f32::consts::PI.ln();
        let bias_snake = Snake::from_raw(
            &MxArray::from_float32(&[pi_ln, pi_ln, -2.0, -3.0], &[4])?,
            &MxArray::from_float32(&[-12.0, -12.0, -2.0, -3.0], &[4])?,
        )?;
        let yb_fused =
            Activations::bias_snake_beta(&x, &bias, &bias_snake.alpha, &bias_snake.inv_beta)?;
        assert_eq!(yb_fused.dtype()?, DType::Float16);
        assert_eq!(
            yb_fused.to_float32_vec()?[0],
            1.0,
            "lane 0 Metal bias_snake_beta must round 1.0 + 2^-11 to 1.0 before sin(pi * z)"
        );
        let yb = bias_snake.forward_with_bias(&x, Some(&bias))?;
        let ref_yb = bias_snake.forward(&x.add(&bias)?)?;
        assert_eq!(yb.dtype()?, DType::Float32);
        assert_eq!(ref_yb.dtype()?, DType::Float32);
        let yb_vals = yb.to_float32_vec()?;
        let ref_yb_vals = ref_yb.to_float32_vec()?;
        assert_eq!(
            yb_vals[0], 1.0,
            "lane 0 bias_snake_beta must round 1.0 + 2^-11 to 1.0 before sin(pi * z)"
        );
        assert_eq!(
            yb_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_yb_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "mixed-dtype forward_with_bias must match unfused SnakeBeta(x + bias) bit-for-bit"
        );
        Ok(())
    }

    #[test]
    fn mixed_precision_snake_beta_preserves_param_dtype_promotion() -> Result<()> {
        // FP16 `x = [1.5, 0.0]` with FP32 `raw_alpha = [0.0]`, `raw_beta = [-12.0]`:
        // `1.5 + sin(1.5)^2 / (exp(-12) + 1e-9) ≈ 161,916 > 65504` (FP16 max).
        // Unfused MLX promotes the output with the FP32 parameters to finite FP32
        // (~161,916) instead of narrowing back to FP16 `+inf`, while keeping
        // residual stream `h` in FP16 when `x`, `bias`, and `residual` are FP16.
        let raw_alpha = MxArray::from_float32(&[0.0], &[1])?;
        let raw_beta = MxArray::from_float32(&[-12.0], &[1])?;
        let snake = Snake::from_raw(&raw_alpha, &raw_beta)?;
        assert_eq!(snake.param_dtype, DType::Float32);

        let ref_alpha = raw_alpha.reshape(&[-1])?.exp()?;
        let ref_beta = raw_beta.reshape(&[-1])?.exp()?.add_scalar(1e-9)?;
        let unfused_snake = |z: &MxArray| -> Result<MxArray> {
            z.add(&z.mul(&ref_alpha)?.sin()?.square()?.div(&ref_beta)?)
        };

        let assert_matches_ref = |label: &str, got: &MxArray, want: &MxArray| -> Result<()> {
            assert_eq!(got.dtype()?, DType::Float32, "{label}: output dtype");
            assert_eq!(want.dtype()?, DType::Float32, "{label}: ref dtype");
            let gv = got.to_float32_vec()?;
            let wv = want.to_float32_vec()?;
            assert_eq!(gv.len(), wv.len(), "{label}: len");
            assert!(
                gv[0].is_finite() && (gv[0] - 161_915.6).abs() < 50.0,
                "{label}: expected finite ~161916 at x=1.5 (not FP16 +inf), got {}",
                gv[0]
            );
            assert_eq!(gv[1], 0.0, "{label}: expected exact 0.0 at x=0.0");
            for (i, (g, w)) in gv.iter().zip(&wv).enumerate() {
                let tol = 1e-4f32.max(w.abs() * 1e-5);
                assert!(
                    (g - w).abs() <= tol,
                    "{label}[{i}]: got {g} want {w} (tol={tol})"
                );
            }
            Ok(())
        };

        // 1. forward
        let x_f16 = MxArray::from_float32(&[1.5, 0.0], &[1, 2, 1])?.astype(DType::Float16)?;
        let y_fwd = snake.forward(&x_f16)?;
        assert_matches_ref("forward", &y_fwd, &unfused_snake(&x_f16)?)?;

        // 2. forward_with_bias (Some and None)
        let x_pre_bias =
            MxArray::from_float32(&[1.25, -0.25], &[1, 2, 1])?.astype(DType::Float16)?;
        let bias_f16 = MxArray::from_float32(&[0.25], &[1])?.astype(DType::Float16)?;
        let y_bias = snake.forward_with_bias(&x_pre_bias, Some(&bias_f16))?;
        assert_matches_ref(
            "forward_with_bias(some)",
            &y_bias,
            &unfused_snake(&x_pre_bias.add(&bias_f16)?)?,
        )?;
        let y_nobias = snake.forward_with_bias(&x_f16, None)?;
        assert_matches_ref(
            "forward_with_bias(none)",
            &y_nobias,
            &unfused_snake(&x_f16)?,
        )?;

        // 3. forward_with_bias_residual (Some and None): `h` must stay FP16, `y` must promote to FP32.
        let x_res_in = MxArray::from_float32(&[0.75, -0.5], &[1, 2, 1])?.astype(DType::Float16)?;
        let res_f16 = MxArray::from_float32(&[0.5, 0.25], &[1, 2, 1])?.astype(DType::Float16)?;
        let (h_some, y_some) =
            snake.forward_with_bias_residual(&x_res_in, Some(&bias_f16), &res_f16)?;
        let ref_h_some = x_res_in.add(&bias_f16)?.add(&res_f16)?;
        assert_eq!(h_some.dtype()?, DType::Float16, "h must stay FP16");
        assert_eq!(ref_h_some.dtype()?, DType::Float16);
        assert_eq!(
            h_some.to_float32_vec()?,
            ref_h_some.to_float32_vec()?,
            "forward_with_bias_residual(some): h mismatch"
        );
        assert_matches_ref(
            "forward_with_bias_residual(some)",
            &y_some,
            &unfused_snake(&ref_h_some)?,
        )?;

        let x_res_nobias =
            MxArray::from_float32(&[1.0, -0.25], &[1, 2, 1])?.astype(DType::Float16)?;
        let (h_none, y_none) = snake.forward_with_bias_residual(&x_res_nobias, None, &res_f16)?;
        let ref_h_none = x_res_nobias.add(&res_f16)?;
        assert_eq!(h_none.dtype()?, DType::Float16, "h(none) must stay FP16");
        assert_eq!(
            h_none.to_float32_vec()?,
            ref_h_none.to_float32_vec()?,
            "forward_with_bias_residual(none): h mismatch"
        );
        assert_matches_ref(
            "forward_with_bias_residual(none)",
            &y_none,
            &unfused_snake(&ref_h_none)?,
        )?;

        // 4. Cross-half promotion: FP16 `x` + BF16 params -> Float32 output, matching MLX.
        let bf16_alpha = MxArray::from_float32(&[0.0], &[1])?.astype(DType::BFloat16)?;
        let bf16_beta = MxArray::from_float32(&[-12.0], &[1])?.astype(DType::BFloat16)?;
        let bf16_snake = Snake::from_raw(&bf16_alpha, &bf16_beta)?;
        assert_eq!(bf16_snake.param_dtype, DType::BFloat16);
        let y_cross = bf16_snake.forward(&x_f16)?;
        let ref_cross_a = bf16_alpha.reshape(&[-1])?.exp()?;
        let ref_cross_b = bf16_beta.reshape(&[-1])?.exp()?.add_scalar(1e-9)?;
        let ref_cross = x_f16.add(
            &x_f16
                .mul(&ref_cross_a)?
                .sin()?
                .square()?
                .div(&ref_cross_b)?,
        )?;
        assert_eq!(y_cross.dtype()?, DType::Float32);
        assert_eq!(ref_cross.dtype()?, DType::Float32);
        let y_cross_vals = y_cross.to_float32_vec()?;
        let ref_cross_vals = ref_cross.to_float32_vec()?;
        assert!(y_cross_vals[0].is_finite() && y_cross_vals[0] > 150_000.0);
        assert_eq!(y_cross_vals[1], 0.0);
        assert!(
            (y_cross_vals[0] - ref_cross_vals[0]).abs() <= ref_cross_vals[0].abs() * 1e-2,
            "FP16 x + BF16 params mismatch: got {} want {}",
            y_cross_vals[0],
            ref_cross_vals[0]
        );
        Ok(())
    }

    #[test]
    fn mixed_dtype_snake_beta_preserves_mlx_promotion_for_bias_and_residual() -> Result<()> {
        // In BF16, 1.0 has 1 ULP = 2^-7, so `-1.0 + 2^-10` rounds to `-1.0` if
        // narrowed to BF16 before adding to `x = 1.0`. Normal MLX promotion for
        // BF16 `x` + FP32 `bias` promotes to Float32, keeping `2^-10` intact.
        let delta = 1.0_f32 / 1024.0; // 2^-10
        let raw_alpha = MxArray::from_float32(&[0.0, 0.0, -1.5, -2.0], &[4])?;
        let raw_beta = MxArray::from_float32(&[-10.0, -10.0, -2.0, -3.0], &[4])?;
        let snake = Snake::from_raw(&raw_alpha, &raw_beta)?;

        let x_bf16 =
            MxArray::from_float32(&[1.0, 1.0, 0.5, -0.25], &[1, 1, 4])?.astype(DType::BFloat16)?;
        let bias_f32 = MxArray::from_float32(&[-1.0 + delta, -1.0, 0.25, 0.125], &[4])?;

        // Mixed-dtype fused fallbacks use MLX's compiled `sin` (`metal::sin`)
        // whereas `snake.forward` uses the custom Metal kernel's
        // `metal::precise::sin`, which can differ by up to 2 F32 ULPs on M1/M2.
        let assert_f32_ulps = |got: &[f32], want: &[f32], label: &str| {
            assert_eq!(got.len(), want.len(), "{label}: len");
            for (idx, (&a, &b)) in got.iter().zip(want).enumerate() {
                assert!(a.is_finite() && b.is_finite(), "{label}[{idx}]: finite");
                let ulps = if a == 0.0 && b == 0.0 {
                    0
                } else {
                    assert_eq!(
                        a.is_sign_negative(),
                        b.is_sign_negative(),
                        "{label}[{idx}]: sign mismatch ({a} vs {b})"
                    );
                    (i64::from(a.to_bits()) - i64::from(b.to_bits())).abs()
                };
                assert!(
                    ulps <= 2,
                    "{label}[{idx}]: {a} ({:#010x}) vs {b} ({:#010x}) differs by {ulps} ULPs",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        };

        // 1. forward_with_bias: BF16 x + FP32 bias -> Float32 output with nonzero cancellation lane.
        let yb = snake.forward_with_bias(&x_bf16, Some(&bias_f32))?;
        let ref_yb = snake.forward(&x_bf16.add(&bias_f32)?)?;
        assert_eq!(yb.dtype()?, DType::Float32);
        assert_eq!(ref_yb.dtype()?, DType::Float32);
        let yb_vals = yb.to_float32_vec()?;
        let ref_yb_vals = ref_yb.to_float32_vec()?;
        assert!(
            yb_vals[0] > delta,
            "lane 0 must preserve FP32 2^-10 residual into SnakeBeta instead of cancelling to 0, got {}",
            yb_vals[0]
        );
        assert_eq!(yb_vals[1], 0.0, "lane 1 exact cancellation must stay 0.0");
        assert_f32_ulps(&yb_vals, &ref_yb_vals, "mixed-dtype forward_with_bias");

        // 2. forward_with_bias_residual with BF16 x + FP32 bias + BF16 residual (and FP32 residual).
        let res_bf16 =
            MxArray::from_float32(&[0.0, 0.0, -0.125, 0.5], &[1, 1, 4])?.astype(DType::BFloat16)?;
        let res_f32 = MxArray::from_float32(&[0.0, 0.0, -0.125 + delta, 0.5], &[1, 1, 4])?;
        for (label, opt_bias, res) in [
            ("bf16_x + f32_bias + bf16_res", Some(&bias_f32), &res_bf16),
            ("bf16_x + f32_bias + f32_res", Some(&bias_f32), &res_f32),
            (
                "bf16_x + no_bias + f32_res",
                None,
                &MxArray::from_float32(&[-1.0 + delta, -1.0, 0.25, 0.125], &[1, 1, 4])?,
            ),
        ] {
            let (h, y) = snake.forward_with_bias_residual(&x_bf16, opt_bias, res)?;
            let ref_h = match opt_bias {
                Some(b) => x_bf16.add(b)?.add(res)?,
                None => x_bf16.add(res)?,
            };
            let ref_y = snake.forward(&ref_h)?;
            assert_eq!(h.dtype()?, DType::Float32, "{label}: h dtype");
            assert_eq!(y.dtype()?, DType::Float32, "{label}: y dtype");
            let h_vals = h.to_float32_vec()?;
            let y_vals = y.to_float32_vec()?;
            let ref_h_vals = ref_h.to_float32_vec()?;
            let ref_y_vals = ref_y.to_float32_vec()?;
            assert_eq!(
                h_vals[0], delta,
                "{label}: lane 0 h must preserve exact FP32 2^-10"
            );
            assert!(
                y_vals[0] > delta,
                "{label}: lane 0 y must reflect nonzero 2^-10 fed into SnakeBeta, got {}",
                y_vals[0]
            );
            assert_eq!(
                h_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_h_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: fused h must match unfused graph bit-for-bit"
            );
            assert_f32_ulps(&y_vals, &ref_y_vals, label);
        }

        // 3. BF16 x + BF16 bias + FP32 residual: `x + bias` still rounds in BF16
        //    before promoting to FP32 for `+ residual`.
        let half_ulp_bf16 = 1.0_f32 / 256.0; // 2^-8
        let bias_bf16 = MxArray::from_float32(&[half_ulp_bf16, 0.0, 0.25, -0.25], &[4])?
            .astype(DType::BFloat16)?;
        let cancel_res_f32 = MxArray::from_float32(&[-1.0, -1.0 + delta, 0.125, 0.5], &[1, 1, 4])?;
        let (h_mix, y_mix) =
            snake.forward_with_bias_residual(&x_bf16, Some(&bias_bf16), &cancel_res_f32)?;
        let ref_h_mix = x_bf16.add(&bias_bf16)?.add(&cancel_res_f32)?;
        let ref_y_mix = snake.forward(&ref_h_mix)?;
        assert_eq!(h_mix.dtype()?, DType::Float32);
        assert_eq!(y_mix.dtype()?, DType::Float32);
        let h_mix_vals = h_mix.to_float32_vec()?;
        let y_mix_vals = y_mix.to_float32_vec()?;
        assert_eq!(
            h_mix_vals[0], 0.0,
            "lane 0 BF16 (1.0 + 2^-8) rounds to 1.0 before FP32 -1.0 -> exact 0.0"
        );
        assert_eq!(
            h_mix_vals[1], delta,
            "lane 1 BF16 1.0 + FP32 (-1.0 + 2^-10) promotes to FP32 2^-10"
        );
        assert_eq!(
            h_mix_vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_h_mix
                .to_float32_vec()?
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_f32_ulps(
            &y_mix_vals,
            &ref_y_mix.to_float32_vec()?,
            "bf16_x + bf16_bias + f32_res",
        );
        Ok(())
    }

    #[test]
    fn prepare_prefix_compacts_codec_kv_buffers_and_preserves_continuation_bits() -> Result<()> {
        use super::super::config::{CodecConfig, DecoderConfig, TransformerConfig};

        let make = |shape: &[i64], seed: f32| -> MxArray {
            let n: i64 = shape.iter().product();
            let data: Vec<f32> = (0..n)
                .map(|i| ((i as f32 + seed) * 0.19).sin() * 0.25)
                .collect();
            MxArray::from_float32(&data, shape).unwrap()
        };
        let make_norm = |dim: i64, seed: f32| -> MxArray {
            let data: Vec<f32> = (0..dim)
                .map(|i| 0.9 + ((i as f32 + seed) * 0.11).cos() * 0.1)
                .collect();
            MxArray::from_float32(&data, &[dim]).unwrap()
        };

        let window = 4usize;
        let t_cfg = TransformerConfig {
            hidden_size: 8,
            intermediate_size: 8,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 4,
            hidden_act: "silu".to_string(),
            rms_norm_eps: 1e-6,
            rope_theta: 1e4,
            max_position_embeddings: 64,
            attention_bias: false,
            sliding_window: Some(window),
        };
        let mut t_weights = HashMap::new();
        for l in 0..t_cfg.num_hidden_layers {
            let p = format!("pre.layers.{l}");
            let s = (l as f32 + 1.0) * 10.0;
            t_weights.insert(format!("{p}.input_layernorm.weight"), make_norm(8, s));
            t_weights.insert(
                format!("{p}.post_attention_layernorm.weight"),
                make_norm(8, s + 1.0),
            );
            for (proj, idx) in [
                ("self_attn.q_proj", 2.0),
                ("self_attn.k_proj", 3.0),
                ("self_attn.v_proj", 4.0),
                ("self_attn.o_proj", 5.0),
                ("mlp.gate_proj", 6.0),
                ("mlp.up_proj", 7.0),
                ("mlp.down_proj", 8.0),
            ] {
                t_weights.insert(format!("{p}.{proj}.weight"), make(&[8, 8], s + idx));
            }
            t_weights.insert(
                format!("{p}.self_attn_layer_scale.scale"),
                make_norm(8, s + 9.0),
            );
            t_weights.insert(format!("{p}.mlp_layer_scale.scale"), make_norm(8, s + 10.0));
        }
        t_weights.insert("pre.norm.weight".into(), make_norm(8, 30.0));
        let tw = Weights::from_tensors_for_test(t_weights);
        let transformer = Decoder::load(&tw, "pre", &t_cfg, false, true)?;

        let make_rvq = |seed: f32| -> Result<Rvq> {
            let book = make(&[16, 4], seed);
            let proj = Conv1d::from_weights(
                &make(&[8, 1, 4], seed + 1.0),
                Some(&make(&[8], seed + 2.0)),
                Some(1),
                Some(0),
                Some(1),
                Some(1),
            )?;
            Rvq::from_books(vec![book], proj)
        };
        let block = DecoderBlock {
            act: Snake::from_raw(&make(&[4], 40.0), &make(&[4], 41.0))?,
            up: CausalTransposeConv1d::new_deferred(
                make(&[4, 4, 4], 42.0),
                Some(make(&[4], 43.0)),
                2,
            )?,
            residuals: vec![Residual {
                first: Snake::from_raw(&make(&[4], 44.0), &make(&[4], 45.0))?,
                conv1: CausalConv1d::new_deferred(
                    &make(&[4, 3, 4], 46.0),
                    Some(&make(&[4], 47.0)),
                    1,
                    1,
                )?,
                second: Snake::from_raw(&make(&[4], 48.0), &make(&[4], 49.0))?,
                conv2: CausalConv1d::new_deferred(
                    &make(&[4, 1, 4], 50.0),
                    Some(&make(&[4], 51.0)),
                    1,
                    1,
                )?,
            }],
        };
        let codec = CodecDecoder {
            config: CodecConfig {
                model_type: "qwen3_tts_tokenizer_12hz".to_string(),
                input_sample_rate: 24000,
                output_sample_rate: 24000,
                decode_upsample_rate: 2,
                encode_downsample_rate: 2,
                encoder_valid_num_quantizers: 2,
                decoder_config: DecoderConfig {
                    transformer: t_cfg.clone(),
                    latent_dim: 8,
                    codebook_dim: 8,
                    decoder_dim: 4,
                    num_quantizers: 2,
                    num_semantic_quantizers: 1,
                    upsample_rates: vec![2],
                    upsampling_ratios: vec![],
                    residual_dilations: vec![1],
                    convnext_norm_eps: 1e-6,
                },
                encoder_config: None,
            },
            semantic: make_rvq(1.0)?,
            acoustic: make_rvq(5.0)?,
            pre: CausalConv1d::new_deferred(
                &make(&[8, 3, 8], 10.0),
                Some(&make(&[8], 11.0)),
                1,
                1,
            )?,
            transformer,
            input: Linear::from_weights(&make(&[8, 8], 12.0), None)?,
            output: Linear::from_weights(&make(&[8, 8], 13.0), None)?,
            upsample: vec![],
            initial: CausalConv1d::new_deferred(
                &make(&[4, 3, 8], 14.0),
                Some(&make(&[4], 15.0)),
                1,
                1,
            )?,
            blocks: vec![block],
            final_act: Snake::from_raw(&make(&[4], 52.0), &make(&[4], 53.0))?,
            final_conv: CausalConv1d::new_deferred(
                &make(&[1, 3, 4], 54.0),
                Some(&make(&[1], 55.0)),
                1,
                1,
            )?,
        };
        let mut derived = Vec::new();
        codec.collect_derived(&mut derived);
        eval_chunks(&derived)?;

        // 7 prefix frames > window (4), followed by 3 continuation frames.
        let vals: Vec<i32> = (0..10 * 2).map(|i| (i * 7 + 3) % 16).collect();
        let codes = MxArray::from_int32(&vals, &[1, 10, 2])?;
        let prefix = codes.slice_axis(1, 0, 7)?;
        let continuation = codes.slice_axis(1, 7, 10)?;

        let prepared = codec.prepare_prefix(&prefix, &AtomicBool::new(false))?;
        let expected_rows = (window - 1) as i64;
        let expected_kv_bytes = (t_cfg.num_key_value_heads * expected_rows * t_cfg.head_dim)
            as usize
            * DType::Float32.byte_size();
        for (i, layer_state) in prepared.transformer.iter().enumerate() {
            assert_eq!(
                layer_state.kv.get_offset(),
                expected_rows as i32,
                "layer {i}: offset must be window - 1"
            );
            assert_eq!(
                layer_state.kv.capacity()?,
                expected_rows,
                "layer {i}: prepared prefix KV must be compacted to offset rows"
            );
            assert_eq!(
                layer_state.kv.keys_ref().unwrap().nbytes(),
                expected_kv_bytes,
                "layer {i}: compacted keys nbytes mismatch"
            );
            assert_eq!(
                layer_state.kv.values_ref().unwrap().nbytes(),
                expected_kv_bytes,
                "layer {i}: compacted values nbytes mismatch"
            );
        }

        // Uncompacted per-frame reference retains step (256) zero rows per layer.
        let mut legacy = codec.state();
        for frame in 0..7i64 {
            let _ = codec.step(&prefix.slice_axis(1, frame, frame + 1)?, &mut legacy)?;
            legacy.eval()?;
        }
        assert!(
            prepared.nbytes() < legacy.nbytes(),
            "compacted prepared prefix ({}) must use fewer bytes than uncompacted ({})",
            prepared.nbytes(),
            legacy.nbytes()
        );

        let ref_pcm = codec.step(&continuation, &mut legacy)?.to_float32_vec()?;

        // Fork twice: first fork mutates/evicts state; second fork must still match bit-for-bit.
        for run in 0..2 {
            let mut forked = prepared.fork()?;
            for layer_state in &forked.transformer {
                assert_eq!(
                    layer_state.kv.capacity()?,
                    expected_rows + layer_state.kv.growth_step() as i64,
                    "run {run}: forked KV should pre-allocate growth_step rows in one op"
                );
            }
            let got_pcm = codec.step(&continuation, &mut forked)?.to_float32_vec()?;
            assert_eq!(
                got_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "run {run}: compacted+forked continuation must match legacy bit-for-bit"
            );
            // Mutate the fork heavily before checking the second fork.
            let _ = codec.step(&prefix, &mut forked)?;
            forked.eval()?;
        }
        Ok(())
    }
}
