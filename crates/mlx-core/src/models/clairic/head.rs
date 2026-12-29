//! Inference-only port of Cloudflare's `ClairicHead` / MLX `TypedHead` (lexical readout).
//!
//! Matches upstream `clairic_runtime/mlx_engine.py::TypedHead` and
//! `clairic_runtime/model.py::ClairicHead` (`forward_lexical` and `answer_slot_states`).

use crate::{
    array::{DType, MxArray, scaled_dot_product_attention},
    nn::Activations,
};
use mlx_clairic::{
    typed_decode::{
        DecodedOutputs, argmax_and_softmax_max, argmax_f32, argmax_f64, decode_record,
        log_softmax_f64, split_3d, split_chunks,
    },
    typed_prompt::EncodedRecord,
};
use mlx_tokenizer::Tokenizer;
use napi::{Either, Error, Result};
use serde_json::{Map, Value};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

pub use mlx_clairic::head_config::*;

/// Compiled-graph id for the fused `gelu_exact` used by Clairic head blocks.
/// Pure elementwise function with no captured weights, so a single process-wide
/// id is safe and nothing needs to be erased on drop.
const GELU_EXACT_FN_ID: u64 = 0xC1A1_21C0_0000_0001;

/// Outputs produced by [`ClairicHead::forward`], matching the keys of `TypedHead.forward`.
pub struct HeadOutputs {
    /// Null logits for every field query: `[Q]`.
    pub null: MxArray,
    /// Boundary trim logits for input tokens: `[T, 2, 8]`.
    pub trim: Option<MxArray>,
    /// Span pointer scores for text fields: `[N_text, T, 64]`.
    pub text: Option<MxArray>,
    /// BIO tag scores for `text_list` fields: `[N_tags, T, 3]`.
    pub tags: Option<MxArray>,
    /// Lexical number logits: `[N_num, 151]`.
    pub number: Option<MxArray>,
    /// 3-digit group logits for number fields: `[N_num, 10, 1000]`.
    pub number_groups: Option<MxArray>,
    /// Span copy pointer scores for number fields: `[N_num, T, 64]`.
    pub number_copy: Option<MxArray>,
    /// Copy gate logits for number fields: `[N_num]`.
    pub number_copy_gate: Option<MxArray>,
    /// Lexical date logits: `[N_date, 484]`.
    pub date: Option<MxArray>,
    /// Lexical time logits: `[N_time, 144]`.
    pub time: Option<MxArray>,
    /// Estimate histogram bin logits: `[N_est, bins]`.
    pub estimate: Option<MxArray>,
    /// Estimate within-bin offset logits: `[N_est, bins]`.
    pub estimate_offset: Option<MxArray>,
    /// Estimate below/above overflow logits: `[N_est, 2]`.
    pub estimate_overflow: Option<MxArray>,
    /// Untempered lexical number logits for estimates: `[N_est, 151]`.
    pub estimate_number_raw: Option<MxArray>,
    /// Spread-tempered lexical number logits for estimates: `[N_est, 151]`.
    pub estimate_number: Option<MxArray>,
    /// Lexical vs histogram blend gate logits for estimates: `[N_est]`.
    pub estimate_gate: Option<MxArray>,
    /// Lexical number logits for `number_list` items: `[N_nl, S_nl, 151]`.
    pub number_list: Option<MxArray>,
    /// End-of-list logits for `number_list` items: `[N_nl, S_nl]`.
    pub number_list_end: Option<MxArray>,
    /// 3-digit group logits for `number_list` items: `[N_nl, S_nl, 10, 1000]`.
    pub number_list_groups: Option<MxArray>,
    /// Lexical date logits for `date_list` items: `[N_dl, S_dl, 484]`.
    pub date_list: Option<MxArray>,
    /// End-of-list logits for `date_list` items: `[N_dl, S_dl]`.
    pub date_list_end: Option<MxArray>,
}

mod prepared_memory_vis {
    use crate::array::MxArray;

    /// Precomputed prompt cross-attention memory, normalized prefix tokens, and
    /// projected cross-attention K/V tensors shared across [`super::ClairicHead::forward_prepared`]
    /// and [`super::ClairicHead::answer_slot_states_prepared`].
    pub struct ClairicPreparedMemory {
        #[cfg(not(feature = "test-hooks"))]
        pub(crate) memory: MxArray,
        #[cfg(feature = "test-hooks")]
        #[doc(hidden)]
        pub memory: MxArray,
        pub(crate) token_normed: MxArray,
        pub(crate) memory_kv: Vec<(MxArray, MxArray)>,
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use prepared_memory_vis::ClairicPreparedMemory;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use prepared_memory_vis::ClairicPreparedMemory;

/// Loaded Clairic lexical typed head evaluated in FP32 on MLX.
pub struct ClairicHead {
    config: ClairicHeadConfig,
    weights: HashMap<String, MxArray>,
    /// Weight-derived tensors and static index tables baked once at load time.
    derived: HashMap<String, MxArray>,
}

struct TypedOutputs {
    number: MxArray,
    date: MxArray,
    time: MxArray,
}

impl ClairicHead {
    /// Load `clair_head_config.json` and `clair_head.safetensors` from `dir`.
    pub fn load(dir: &Path, expected_hidden_size: i64, round_bf16: bool) -> Result<Self> {
        let config = ClairicHeadConfig::load(dir).map_err(super::to_napi_err)?;
        let weights =
            crate::utils::safetensors::load_safetensors_lazy(dir.join("clair_head.safetensors"))?;
        Self::from_weights(config, weights, expected_hidden_size, round_bf16)
    }

    /// Construct and validate a [`ClairicHead`] from an explicit config and tensor map.
    ///
    /// When `round_bf16` is `true`, mirrors upstream `TypedHead.__init__`: every float
    /// weight except `length_bias` is rounded through `BFloat16 -> Float32`, while
    /// `length_bias` is widened directly to `Float32`.
    pub fn from_weights(
        config: ClairicHeadConfig,
        weights: HashMap<String, MxArray>,
        expected_hidden_size: i64,
        round_bf16: bool,
    ) -> Result<Self> {
        config
            .validate(expected_hidden_size)
            .map_err(super::to_napi_err)?;
        let shapes = Self::expected_shapes(&config);
        let expected: HashSet<&str> = shapes.iter().map(|(k, _)| k.as_str()).collect();

        for (name, shape) in &shapes {
            let weight = weights.get(name).ok_or_else(|| {
                Error::from_reason(format!("Missing Clairic head tensor: {name}"))
            })?;
            let actual_shape = weight.shape()?;
            let dtype = weight.dtype()?;
            if actual_shape.as_ref() != shape.as_slice()
                || !matches!(dtype, DType::Float32 | DType::Float16 | DType::BFloat16)
            {
                return Err(Error::from_reason(format!(
                    "Invalid Clairic head tensor shape or dtype for {name}: got shape {:?}, dtype {:?}, expected {:?}",
                    actual_shape.as_ref(),
                    dtype,
                    shape
                )));
            }
        }
        if let Some(extra) = weights.keys().find(|k| !expected.contains(k.as_str())) {
            return Err(Error::from_reason(format!(
                "Unexpected Clairic head tensor: {extra}"
            )));
        }

        let mut converted: HashMap<String, MxArray> = HashMap::with_capacity(weights.len());
        for (name, tensor) in weights {
            let widened = if round_bf16 && name != "length_bias" {
                tensor.astype(DType::BFloat16)?.astype(DType::Float32)?
            } else {
                tensor.astype(DType::Float32)?
            };
            converted.insert(name, widened);
        }
        {
            let refs: Vec<&MxArray> = converted.values().collect();
            MxArray::eval_arrays(&refs)?;
        }

        let mut head = Self {
            config,
            weights: converted,
            derived: HashMap::new(),
        };
        head.bake_derived()?;
        Ok(head)
    }

    /// Return the parsed head configuration.
    pub fn config(&self) -> &ClairicHeadConfig {
        &self.config
    }

    /// Total byte size of loaded head weights and baked derived tensors.
    pub fn nbytes(&self) -> u64 {
        self.weights
            .values()
            .chain(self.derived.values())
            .map(|a| a.nbytes() as u64)
            .sum()
    }

    fn expected_shapes(c: &ClairicHeadConfig) -> Vec<(String, Vec<i64>)> {
        let mut out: Vec<(String, Vec<i64>)> = Vec::new();
        fn norm(out: &mut Vec<(String, Vec<i64>)>, prefix: &str, width: i64) {
            out.push((format!("{prefix}.weight"), vec![width]));
            out.push((format!("{prefix}.bias"), vec![width]));
        }
        fn linear(
            out: &mut Vec<(String, Vec<i64>)>,
            prefix: &str,
            input: i64,
            output: i64,
            bias: bool,
        ) {
            out.push((format!("{prefix}.weight"), vec![output, input]));
            if bias {
                out.push((format!("{prefix}.bias"), vec![output]));
            }
        }
        fn attention(out: &mut Vec<(String, Vec<i64>)>, prefix: &str, width: i64) {
            out.push((format!("{prefix}.in_proj_weight"), vec![3 * width, width]));
            out.push((format!("{prefix}.in_proj_bias"), vec![3 * width]));
            linear(out, &format!("{prefix}.out_proj"), width, width, true);
        }

        let h = c.hidden_size;
        let w = c.route_width;
        let p = c.pointer_width;
        let b = c.bins;
        let r = c.slot_rank;

        out.push(("slot_route_scale".into(), vec![ROUTE_KIND_COUNT]));
        norm(&mut out, "norm", h);
        norm(&mut out, "token_norm", h);
        linear(&mut out, "null", h, 1, true);
        linear(&mut out, "span_query", h, 2 * p, true);
        linear(&mut out, "span_key", h, 2 * p, true);
        out.push(("length_bias".into(), vec![MAX_SPAN]));
        linear(&mut out, "tag_query", h, 2 * p, true);
        linear(&mut out, "tag_key", h, p, true);
        out.push(("tag_bias".into(), vec![2]));
        linear(&mut out, "trim", h, 2 * TRIM_CLASSES, true);

        linear(&mut out, "route_in", h, w, false);
        out.push(("kind_embedding.weight".into(), vec![KIND_EMBEDDING_ROWS, w]));
        linear(&mut out, "memory_in", h, w, false);
        for i in 0..c.route_layers {
            let prefix = format!("route_layers.{i}");
            for n in ["norm1", "norm2", "norm3"] {
                norm(&mut out, &format!("{prefix}.{n}"), w);
            }
            attention(&mut out, &format!("{prefix}.self_attn"), w);
            attention(&mut out, &format!("{prefix}.multihead_attn"), w);
            linear(&mut out, &format!("{prefix}.linear1"), w, 4 * w, true);
            linear(&mut out, &format!("{prefix}.linear2"), 4 * w, w, true);
        }
        norm(&mut out, "route_norm", w);
        linear(&mut out, "route_out", w, h, true);
        out.push(("route_gate".into(), vec![]));

        out.push(("digit_rows".into(), vec![10, h]));
        out.push(("month_rows".into(), vec![12, h]));
        out.push(("sign_rows".into(), vec![2, h]));
        out.push(("lexical_scale".into(), vec![3]));
        linear(&mut out, "slot_down", h, (DIGIT_SLOTS + 2) * r, false);
        out.push(("slot_up".into(), vec![DIGIT_SLOTS, r, 10]));
        out.push(("month_up".into(), vec![r, 12]));
        out.push(("sign_up".into(), vec![r, 2]));
        linear(
            &mut out,
            "slot_residual",
            w,
            DIGIT_SLOTS * 10 + 12 + 2,
            true,
        );
        out.push(("residual_gate".into(), vec![]));
        linear(&mut out, "exponent", h, EXPONENT_CLASSES, true);

        linear(&mut out, "item_end", h, 1, true);
        linear(&mut out, "bins", h, b, true);
        linear(&mut out, "offset", h, b, true);
        linear(&mut out, "overflow", h, 2, true);
        linear(&mut out, "estimate_gate", h, 1, true);
        linear(&mut out, "estimate_spread", h, 1 + LEXICAL_DIGITS, true);

        linear(&mut out, "number_group_down", h, GROUP_RANK, true);
        linear(
            &mut out,
            "number_group_up",
            GROUP_RANK,
            NUMBER_GROUPS * GROUP_CLASSES,
            true,
        );
        linear(&mut out, "copy_query", h, 2 * p, true);
        linear(&mut out, "copy_gate", h, 1, true);

        out
    }

    /// Pre-slice and transpose attention Q/K/V projections, pre-normalize lexical
    /// rows, bake scalar gates/scales, and materialize static calendar index tables.
    fn bake_derived(&mut self) -> Result<()> {
        let mut inserts: Vec<(String, MxArray)> = Vec::new();
        let w = self.config.route_width;

        inserts.push((
            "route_gate_sigmoid".into(),
            Activations::sigmoid(self.w("route_gate")?)?,
        ));
        inserts.push((
            "residual_gate_sigmoid".into(),
            Activations::sigmoid(self.w("residual_gate")?)?,
        ));
        let scale = self
            .w("lexical_scale")?
            .clip(None, Some(100.0_f64.ln()))?
            .exp()?;
        inserts.push(("lexical_scale_0".into(), scale.slice_axis(0, 0, 1)?));
        inserts.push(("lexical_scale_1".into(), scale.slice_axis(0, 1, 2)?));
        inserts.push(("lexical_scale_2".into(), scale.slice_axis(0, 2, 3)?));

        inserts.push((
            "digit_rows_unit_t".into(),
            Self::normalize(self.w("digit_rows")?)?.transpose(None)?,
        ));
        inserts.push((
            "month_rows_unit_t".into(),
            Self::normalize(self.w("month_rows")?)?.transpose(None)?,
        ));
        inserts.push((
            "sign_rows_unit_t".into(),
            Self::normalize(self.w("sign_rows")?)?.transpose(None)?,
        ));
        inserts.push((
            "slot_route_scale_tanh".into(),
            self.w("slot_route_scale")?.tanh()?,
        ));

        for i in 0..self.config.route_layers {
            for attn in ["self_attn", "multihead_attn"] {
                let prefix = format!("route_layers.{i}.{attn}");
                let weight = self.w(&format!("{prefix}.in_proj_weight"))?;
                let bias = self.w(&format!("{prefix}.in_proj_bias"))?;
                for (part, tag) in [(0i64, "q"), (1i64, "k"), (2i64, "v")] {
                    let start = part * w;
                    let end = (part + 1) * w;
                    let pw = weight.slice_axis(0, start, end)?.transpose(None)?;
                    let pb = bias.slice_axis(0, start, end)?;
                    inserts.push((format!("{prefix}.{tag}_w"), pw));
                    inserts.push((format!("{prefix}.{tag}_b"), pb));
                }
            }
        }

        // Static calendar composition indices matching `model.py:1027-1049`.
        for pos in 0..YEAR_DIGITS as usize {
            let divisor = 10_i32.pow((YEAR_DIGITS as u32) - 1 - (pos as u32));
            let idx: Vec<i32> = (YEAR_LOW..=YEAR_HIGH)
                .map(|year| (year / divisor) % 10)
                .collect();
            inserts.push((
                format!("year_index.{pos}"),
                MxArray::from_int32(&idx, &[idx.len() as i64])?,
            ));
        }
        for (name, range) in [("day", 1i32..32), ("hour", 0i32..24), ("sixty", 0i32..60)] {
            let tens: Vec<i32> = range.clone().map(|v| v / 10).collect();
            let ones: Vec<i32> = range.map(|v| v % 10).collect();
            inserts.push((
                format!("{name}_tens"),
                MxArray::from_int32(&tens, &[tens.len() as i64])?,
            ));
            inserts.push((
                format!("{name}_ones"),
                MxArray::from_int32(&ones, &[ones.len() as i64])?,
            ));
        }

        // Pre-transpose all 2D `.weight` tensors used by `linear()` once at load
        // time so inference avoids rebuilding transpose graph nodes per call.
        for (key, weight) in &self.weights {
            if key.ends_with(".weight") && weight.ndim()? == 2 {
                let t_key = format!("{key}_t");
                if !self.derived.contains_key(&t_key) {
                    inserts.push((t_key, weight.transpose(None)?));
                }
            }
        }

        let refs: Vec<&MxArray> = inserts.iter().map(|(_, a)| a).collect();
        MxArray::eval_arrays(&refs)?;
        self.derived.extend(inserts);
        Ok(())
    }

    fn w(&self, name: &str) -> Result<&MxArray> {
        self.weights
            .get(name)
            .ok_or_else(|| Error::from_reason(format!("Missing Clairic head weight: {name}")))
    }

    fn d(&self, name: &str) -> Result<&MxArray> {
        self.derived
            .get(name)
            .ok_or_else(|| Error::from_reason(format!("Missing Clairic derived tensor: {name}")))
    }

    fn linear(&self, name: &str, x: &MxArray) -> Result<MxArray> {
        let y = if let Some(weight_t) = self.derived.get(&format!("{name}.weight_t")) {
            x.matmul(weight_t)?
        } else {
            let weight = self.w(&format!("{name}.weight"))?;
            x.matmul(&weight.transpose(None)?)?
        };
        match self.weights.get(&format!("{name}.bias")) {
            Some(bias) => y.add(bias),
            None => Ok(y),
        }
    }

    fn norm(&self, name: &str, x: &MxArray) -> Result<MxArray> {
        let weight = self.w(&format!("{name}.weight"))?;
        let bias = self.w(&format!("{name}.bias"))?;
        // SAFETY: `x`, `weight`, and `bias` are live `MxArray`s validated at load time
        // (1D FP32 weight and bias of matching width), and `from_handle` checks for null.
        let handle = unsafe {
            mlx_sys::mlx_fast_layer_norm(
                x.as_raw_ptr(),
                weight.as_raw_ptr(),
                bias.as_raw_ptr(),
                1e-5_f32,
            )
        };
        MxArray::from_handle(handle, "fast_layer_norm")
    }

    fn normalize(x: &MxArray) -> Result<MxArray> {
        let denom = x
            .mul(x)?
            .sum(Some(&[-1]), Some(true))?
            .sqrt()?
            .clip(Some(1e-12), None)?;
        x.div(&denom)
    }

    fn gelu_exact(x: &MxArray) -> Result<MxArray> {
        let mut builder = |inputs: &[MxArray]| -> Result<Vec<MxArray>> {
            let x = &inputs[0];
            let erf = x.mul_scalar(std::f64::consts::FRAC_1_SQRT_2)?.erf()?;
            Ok(vec![x.mul(&erf.add_scalar(1.0)?)?.mul_scalar(0.5)?])
        };
        match crate::compiled_graph::invoke_compiled_graph(
            GELU_EXACT_FN_ID,
            &[x],
            1,
            true,
            &mut builder,
        )? {
            Some(mut out) => Ok(out.remove(0)),
            None => Activations::gelu_exact(x),
        }
    }

    fn project_part(&self, prefix: &str, tag: &str, x: &MxArray) -> Result<MxArray> {
        let batch = x.shape_at(0)?;
        let seq = x.shape_at(1)?;
        let heads = self.config.route_heads;
        let head_dim = self.config.route_width / heads;
        let y = x
            .matmul(self.d(&format!("{prefix}.{tag}_w"))?)?
            .add(self.d(&format!("{prefix}.{tag}_b"))?)?;
        y.reshape(&[batch, seq, heads, head_dim])?
            .transpose(Some(&[0, 2, 1, 3]))
    }

    fn attention(
        &self,
        prefix: &str,
        queries: &MxArray,
        keys: &MxArray,
        values: &MxArray,
        mask: Option<&MxArray>,
    ) -> Result<MxArray> {
        let batch = queries.shape_at(0)?;
        let q_len = queries.shape_at(2)?;
        let head_dim = queries.shape_at(3)?;
        let k_batch = keys.shape_at(0)?;
        let (k_bcast, v_bcast) = if k_batch != batch {
            let k_shape = keys.shape()?;
            let v_shape = values.shape()?;
            let k_target = [batch, k_shape[1], k_shape[2], k_shape[3]];
            let v_target = [batch, v_shape[1], v_shape[2], v_shape[3]];
            (
                Some(keys.broadcast_to(&k_target)?),
                Some(values.broadcast_to(&v_target)?),
            )
        } else {
            (None, None)
        };
        let keys_ref = k_bcast.as_ref().unwrap_or(keys);
        let values_ref = v_bcast.as_ref().unwrap_or(values);
        let scale = 1.0 / (head_dim as f64).sqrt();
        let out = scaled_dot_product_attention(queries, keys_ref, values_ref, scale, mask)?;
        let out = out.transpose(Some(&[0, 2, 1, 3]))?.reshape(&[
            batch,
            q_len,
            self.config.route_width,
        ])?;
        self.linear(&format!("{prefix}.out_proj"), &out)
    }

    fn compute_token_norm_and_memory(
        &self,
        hidden: &MxArray,
        stop: i64,
    ) -> Result<(MxArray, MxArray)> {
        if hidden.ndim()? != 2 || hidden.shape_at(1)? != self.config.hidden_size {
            return Err(Error::from_reason(
                "Invalid hidden tensor shape for ClairicHead::memory",
            ));
        }
        let tokens = hidden.shape_at(0)?;
        if stop <= 0 || stop > tokens {
            return Err(Error::from_reason(format!(
                "Invalid Clairic memory stop={stop} for hidden length {tokens}"
            )));
        }
        let sliced = hidden.slice_axis(0, 0, stop)?;
        let prefix = if sliced.dtype()? == DType::Float32 {
            sliced
        } else {
            sliced.astype(DType::Float32)?
        };
        let token_normed = self.norm("token_norm", &prefix)?;
        let memory = self.linear("memory_in", &token_normed)?.expand_dims(0)?;
        Ok((token_normed, memory))
    }

    /// Compute the prompt cross-attention memory tensor `[1, stop, route_width]` in FP32.
    ///
    /// Matches `model.py:1156` (`memory_in(token_norm(hidden[:stop].float())).unsqueeze(0)`)
    /// and the input stage of `mlx_engine.py::_memory`.
    pub fn memory(&self, hidden: &MxArray, stop: i64) -> Result<MxArray> {
        let (_token_normed, mem) = self.compute_token_norm_and_memory(hidden, stop)?;
        mem.eval();
        Ok(mem)
    }

    /// Precompute `token_norm`, prompt cross-attention `memory`, and projected
    /// cross-attention K/V tensors once without forcing a premature GPU sync,
    /// for reuse across [`Self::forward_prepared`] and
    /// [`Self::answer_slot_states_prepared`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn prepare_memory(
        &self,
        hidden: &MxArray,
        stop: i64,
    ) -> Result<ClairicPreparedMemory> {
        self.prepare_memory_inner(hidden, stop)
    }

    /// Precompute `token_norm`, prompt cross-attention `memory`, and projected
    /// cross-attention K/V tensors once without forcing a premature GPU sync,
    /// for reuse across [`Self::forward_prepared`] and
    /// [`Self::answer_slot_states_prepared`].
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn prepare_memory(&self, hidden: &MxArray, stop: i64) -> Result<ClairicPreparedMemory> {
        self.prepare_memory_inner(hidden, stop)
    }

    fn prepare_memory_inner(&self, hidden: &MxArray, stop: i64) -> Result<ClairicPreparedMemory> {
        let (token_normed, memory) = self.compute_token_norm_and_memory(hidden, stop)?;
        let memory_kv = self.project_memory_kv(&memory)?;
        Ok(ClairicPreparedMemory {
            memory,
            token_normed,
            memory_kv,
        })
    }

    fn validate_prepared_memory(
        &self,
        prepared: &ClairicPreparedMemory,
        stop: i64,
        require_token_normed: bool,
    ) -> Result<()> {
        if prepared.memory.ndim()? != 3
            || prepared.memory.shape_at(0)? != 1
            || prepared.memory.shape_at(1)? != stop
            || prepared.memory.shape_at(2)? != self.config.route_width
        {
            return Err(Error::from_reason(format!(
                "Invalid Clairic prepared memory shape {:?}; expected [1, {stop}, {}]",
                prepared.memory.shape()?.as_ref(),
                self.config.route_width
            )));
        }
        if prepared.memory_kv.len() != self.config.route_layers {
            return Err(Error::from_reason(format!(
                "Invalid Clairic prepared memory_kv layer count {}; expected {}",
                prepared.memory_kv.len(),
                self.config.route_layers
            )));
        }
        if require_token_normed
            && (prepared.token_normed.ndim()? != 2
                || prepared.token_normed.shape_at(0)? != stop
                || prepared.token_normed.shape_at(1)? != self.config.hidden_size)
        {
            return Err(Error::from_reason(format!(
                "Invalid Clairic prepared token_normed shape {:?}; expected [{stop}, {}]",
                prepared.token_normed.shape()?.as_ref(),
                self.config.hidden_size
            )));
        }
        Ok(())
    }

    fn normalize_memory_arg(&self, memory: &MxArray, stop: i64) -> Result<MxArray> {
        let mem = match memory.ndim()? {
            2 => memory.expand_dims(0)?,
            3 => memory.clone(),
            other => {
                return Err(Error::from_reason(format!(
                    "Invalid Clairic memory rank {other}; expected 2 or 3"
                )));
            }
        };
        if mem.shape_at(0)? != 1
            || mem.shape_at(1)? != stop
            || mem.shape_at(2)? != self.config.route_width
        {
            return Err(Error::from_reason(format!(
                "Invalid Clairic memory shape {:?}; expected [1, {stop}, {}]",
                mem.shape()?.as_ref(),
                self.config.route_width
            )));
        }
        if mem.dtype()? != DType::Float32 {
            mem.astype(DType::Float32)
        } else {
            Ok(mem)
        }
    }

    fn project_memory_kv(&self, memory: &MxArray) -> Result<Vec<(MxArray, MxArray)>> {
        let mut projected = Vec::with_capacity(self.config.route_layers);
        for layer in 0..self.config.route_layers {
            let prefix = format!("route_layers.{layer}.multihead_attn");
            let k = self.project_part(&prefix, "k", memory)?;
            let v = self.project_part(&prefix, "v", memory)?;
            projected.push((k, v));
        }
        Ok(projected)
    }

    fn route_layers(
        &self,
        mut queries: MxArray,
        memory_kv: &[(MxArray, MxArray)],
        self_attn_mask: Option<&MxArray>,
    ) -> Result<MxArray> {
        for (layer, (keys, values)) in memory_kv.iter().enumerate() {
            let prefix = format!("route_layers.{layer}");
            let x = self.norm(&format!("{prefix}.norm1"), &queries)?;
            let sa_prefix = format!("{prefix}.self_attn");
            let sq = self.project_part(&sa_prefix, "q", &x)?;
            let sk = self.project_part(&sa_prefix, "k", &x)?;
            let sv = self.project_part(&sa_prefix, "v", &x)?;
            queries = queries.add(&self.attention(&sa_prefix, &sq, &sk, &sv, self_attn_mask)?)?;

            let x = self.norm(&format!("{prefix}.norm2"), &queries)?;
            let ca_prefix = format!("{prefix}.multihead_attn");
            let cq = self.project_part(&ca_prefix, "q", &x)?;
            queries = queries.add(&self.attention(&ca_prefix, &cq, keys, values, None)?)?;

            let x = self.norm(&format!("{prefix}.norm3"), &queries)?;
            let ff = Self::gelu_exact(&self.linear(&format!("{prefix}.linear1"), &x)?)?;
            queries = queries.add(&self.linear(&format!("{prefix}.linear2"), &ff)?)?;
        }
        Ok(queries)
    }

    fn span_scores(start: &MxArray, end: &MxArray, length_bias: &MxArray) -> Result<MxArray> {
        let q = start.shape_at(0)?;
        let tokens = end.shape_at(1)?;
        let width = length_bias.shape_at(0)?;
        if tokens == 0 {
            return MxArray::zeros(&[q, 0, width], Some(DType::Float32));
        }
        let neg_inf = MxArray::full(
            &[q, width - 1],
            Either::A(f64::NEG_INFINITY),
            Some(DType::Float32),
        )?;
        let padded = MxArray::concatenate(end, &neg_inf, 1)?;
        let row_idx = MxArray::arange(0.0, tokens as f64, Some(1.0), Some(DType::Int32))?
            .reshape(&[tokens, 1])?;
        let col_idx = MxArray::arange(0.0, width as f64, Some(1.0), Some(DType::Int32))?
            .reshape(&[1, width])?;
        let index = row_idx.add(&col_idx)?;
        let gathered_end = padded.take(&index, 1)?;
        start.expand_dims(2)?.add(&gathered_end)?.add(length_bias)
    }

    fn two_digits(&self, slots: &MxArray, name: &str) -> Result<MxArray> {
        let s0 = slots.slice_axis(1, 0, 1)?.squeeze(Some(&[1]))?;
        let s1 = slots.slice_axis(1, 1, 2)?.squeeze(Some(&[1]))?;
        let tens = s0.take(self.d(&format!("{name}_tens"))?, 1)?;
        let ones = s1.take(self.d(&format!("{name}_ones"))?, 1)?;
        tens.add(&ones)
    }

    fn compose_years(&self, year_slots: &MxArray) -> Result<MxArray> {
        let mut inside: Option<MxArray> = None;
        for pos in 0..YEAR_DIGITS {
            let slot = year_slots
                .slice_axis(1, pos, pos + 1)?
                .squeeze(Some(&[1]))?;
            let term = slot.take(self.d(&format!("year_index.{pos}"))?, 1)?;
            inside = Some(match inside {
                Some(acc) => acc.add(&term)?,
                None => term,
            });
        }
        let inside = inside.ok_or_else(|| Error::from_reason("YEAR_DIGITS must be > 0"))?;
        let total = year_slots
            .logsumexp(Some(&[-1]), Some(false))?
            .sum(Some(&[-1]), Some(false))?;
        let gap = inside
            .logsumexp(Some(&[-1]), Some(false))?
            .sub(&total)?
            .clip(None, Some(-1e-6))?;
        // Accurate `-expm1(gap)` on `(-inf, -1e-6]`:
        // For `gap > -0.05`, the 4-term Taylor series `-gap * (1 + gap*(1/2 + gap*(1/6 + gap/24)))`
        // has truncation error < 3e-9 (well below f32 ULP) and avoids cancellation in `1 - exp(gap)`.
        // For `gap <= -0.05`, `1.0 - exp(gap)` has full f32 precision.
        let threshold = MxArray::scalar_float(-0.05)?;
        let small = gap.greater(&threshold)?;
        let poly = gap
            .div_scalar(24.0)?
            .add_scalar(1.0 / 6.0)?
            .mul(&gap)?
            .add_scalar(0.5)?
            .mul(&gap)?
            .add_scalar(1.0)?
            .mul(&gap.negative()?)?;
        let one_minus_exp = gap.exp()?.negative()?.add_scalar(1.0)?;
        let neg_expm1 = small.where_(&poly, &one_minus_exp)?;
        let outside = total.add(&neg_expm1.log()?)?.expand_dims(1)?;
        MxArray::concatenate(&inside, &outside, -1)
    }

    fn typed_logits(&self, raw: &MxArray, routed: &MxArray) -> Result<(MxArray, MxArray, MxArray)> {
        let count = raw.shape_at(0)?;
        let r = self.config.slot_rank;
        let unit = Self::normalize(raw)?;
        let down = self
            .linear("slot_down", raw)?
            .reshape(&[count, DIGIT_SLOTS + 2, r])?;

        let digit_prior = unit.matmul(self.d("digit_rows_unit_t")?)?.expand_dims(1)?;
        let month_prior = unit.matmul(self.d("month_rows_unit_t")?)?;
        let sign_prior = unit.matmul(self.d("sign_rows_unit_t")?)?;

        let residual = self
            .d("residual_gate_sigmoid")?
            .mul(&self.linear("slot_residual", routed)?)?;
        let mut res_parts = residual
            .split_sections(&[DIGIT_SLOTS * 10, DIGIT_SLOTS * 10 + 12], -1)?
            .into_iter();
        let next = |it: &mut std::vec::IntoIter<MxArray>| -> Result<MxArray> {
            it.next()
                .ok_or_else(|| Error::from_reason("split_sections under-produced"))
        };
        let digit_residual = next(&mut res_parts)?.reshape(&[count, DIGIT_SLOTS, 10])?;
        let month_residual = next(&mut res_parts)?;
        let sign_residual = next(&mut res_parts)?;

        // einsum("nsr,srd->nsd", down[:, :DIGIT_SLOTS], slot_up)
        let down_digits = down
            .slice_axis(1, 0, DIGIT_SLOTS)?
            .transpose(Some(&[1, 0, 2]))?;
        let digit_low_rank = down_digits
            .matmul(self.w("slot_up")?)?
            .transpose(Some(&[1, 0, 2]))?;

        let down_month = down
            .slice_axis(1, DIGIT_SLOTS, DIGIT_SLOTS + 1)?
            .squeeze(Some(&[1]))?;
        let month_low_rank = down_month.matmul(self.w("month_up")?)?;

        let down_sign = down
            .slice_axis(1, DIGIT_SLOTS + 1, DIGIT_SLOTS + 2)?
            .squeeze(Some(&[1]))?;
        let sign_low_rank = down_sign.matmul(self.w("sign_up")?)?;

        let digits = self
            .d("lexical_scale_0")?
            .mul(&digit_prior)?
            .add(&digit_low_rank)?
            .add(&digit_residual)?;
        let months = self
            .d("lexical_scale_1")?
            .mul(&month_prior)?
            .add(&month_low_rank)?
            .add(&month_residual)?;
        let signs = self
            .d("lexical_scale_2")?
            .mul(&sign_prior)?
            .add(&sign_low_rank)?
            .add(&sign_residual)?;

        Ok((digits, months, signs))
    }

    fn typed_outputs(
        &self,
        raw: &MxArray,
        states: &MxArray,
        routed: &MxArray,
    ) -> Result<TypedOutputs> {
        let (digits, months, signs) = self.typed_logits(raw, routed)?;
        let count = raw.shape_at(0)?;

        let num_digits = digits
            .slice_axis(1, 0, NUMBER_DIGITS)?
            .reshape(&[count, NUMBER_DIGITS * 10])?;
        let exp_logits = self.linear("exponent", states)?;
        let number = MxArray::concatenate_many(vec![&signs, &exp_logits, &num_digits], Some(-1))?;

        let year_slots = digits.slice_axis(1, YEAR_SLOT, YEAR_SLOT + YEAR_DIGITS)?;
        let year_digits_flat = year_slots.reshape(&[count, YEAR_DIGITS * 10])?;
        let year_composed = self.compose_years(&year_slots)?;
        let day_slots = digits.slice_axis(1, DAY_SLOT, DAY_SLOT + 2)?;
        let days = self.two_digits(&day_slots, "day")?;
        let date = MxArray::concatenate_many(
            vec![&year_digits_flat, &year_composed, &months, &days],
            Some(-1),
        )?;

        let hour_slots = digits.slice_axis(1, HOUR_SLOT, HOUR_SLOT + 2)?;
        let min_slots = digits.slice_axis(1, MINUTE_SLOT, MINUTE_SLOT + 2)?;
        let sec_slots = digits.slice_axis(1, SECOND_SLOT, SECOND_SLOT + 2)?;
        let hours = self.two_digits(&hour_slots, "hour")?;
        let mins = self.two_digits(&min_slots, "sixty")?;
        let secs = self.two_digits(&sec_slots, "sixty")?;
        let time = MxArray::concatenate_many(vec![&hours, &mins, &secs], Some(-1))?;

        Ok(TypedOutputs { number, date, time })
    }

    fn group_scores(&self, states: &MxArray) -> Result<MxArray> {
        let count = states.shape_at(0)?;
        let hidden = Self::gelu_exact(&self.linear("number_group_down", states)?)?;
        self.linear("number_group_up", &hidden)?
            .reshape(&[count, NUMBER_GROUPS, GROUP_CLASSES])
    }

    fn temper_number(logits: &MxArray, spread: &MxArray) -> Result<MxArray> {
        let count = logits.shape_at(0)?;
        let sign = logits.slice_axis(1, 0, 2)?;
        let exponent = logits.slice_axis(1, 2, 2 + EXPONENT_CLASSES)?;
        let slots = logits
            .slice_axis(1, 2 + EXPONENT_CLASSES, NUMBER_WIDTH)?
            .reshape(&[count, NUMBER_DIGITS, 10])?;
        let temperature = spread
            .div_scalar(ESTIMATE_SPREAD_LIMIT)?
            .tanh()?
            .mul_scalar(ESTIMATE_SPREAD_LIMIT)?
            .exp()?;
        let exp_temp = temperature.slice_axis(1, 0, 1)?;
        let digit_temp = temperature
            .slice_axis(1, 1, 1 + LEXICAL_DIGITS)?
            .expand_dims(2)?;
        let head_slots = slots.slice_axis(1, 0, LEXICAL_DIGITS)?.div(&digit_temp)?;
        let tail_slots = slots.slice_axis(1, LEXICAL_DIGITS, NUMBER_DIGITS)?;
        let tempered_slots = MxArray::concatenate(&head_slots, &tail_slots, 1)?
            .reshape(&[count, NUMBER_DIGITS * 10])?;
        let tempered_exp = exponent.div(&exp_temp)?;
        MxArray::concatenate_many(vec![&sign, &tempered_exp, &tempered_slots], Some(-1))
    }

    fn take_rows(values: &MxArray, rows: &[i64]) -> Result<MxArray> {
        let idx_i32: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
        let idx = MxArray::from_int32(&idx_i32, &[idx_i32.len() as i64])?;
        values.take(&idx, 0)
    }

    fn pointer_scores(
        &self,
        query_name: &str,
        selected: &MxArray,
        tokens: &MxArray,
    ) -> Result<MxArray> {
        let p = self.config.pointer_width;
        let scale = 1.0 / (p as f64).sqrt();
        let mut q_parts = self
            .linear(query_name, selected)?
            .split_sections(&[p], -1)?
            .into_iter();
        let mut k_parts = self
            .linear("span_key", tokens)?
            .split_sections(&[p], -1)?
            .into_iter();
        let next = |it: &mut std::vec::IntoIter<MxArray>| -> Result<MxArray> {
            it.next()
                .ok_or_else(|| Error::from_reason("split_sections under-produced"))
        };
        let q_start = next(&mut q_parts)?;
        let q_end = next(&mut q_parts)?;
        let k_start = next(&mut k_parts)?;
        let k_end = next(&mut k_parts)?;
        let start = q_start
            .matmul(&k_start.transpose(None)?)?
            .mul_scalar(scale)?;
        let end = q_end.matmul(&k_end.transpose(None)?)?.mul_scalar(scale)?;
        Self::span_scores(&start, &end, self.w("length_bias")?)
    }

    fn validate_forward_inputs(
        &self,
        hidden: &MxArray,
        input_start: i64,
        stop: i64,
        views: &PredictionViews,
    ) -> Result<i64> {
        if hidden.ndim()? != 2 || hidden.shape_at(1)? != self.config.hidden_size {
            return Err(Error::from_reason(
                "Invalid hidden tensor shape for ClairicHead::forward",
            ));
        }
        let tokens_len = hidden.shape_at(0)?;
        if stop <= 0 || stop > tokens_len || input_start < 0 || input_start > stop {
            return Err(Error::from_reason(format!(
                "Invalid Clairic token range start={input_start}, stop={stop}, hidden_len={tokens_len}"
            )));
        }
        if views.query_positions.is_empty() {
            return Err(Error::from_reason(
                "ClairicHead::forward requires at least one query position",
            ));
        }
        Ok(tokens_len)
    }

    /// Run the full lexical typed-head forward pass (`mlx_engine.py::TypedHead.forward`).
    pub fn forward(
        &self,
        hidden: &MxArray,
        input_start: i64,
        stop: i64,
        views: &PredictionViews,
        memory: &MxArray,
    ) -> Result<HeadOutputs> {
        let tokens_len = self.validate_forward_inputs(hidden, input_start, stop, views)?;
        let mem = self.normalize_memory_arg(memory, stop)?;
        let memory_kv = self.project_memory_kv(&mem)?;
        self.forward_impl(
            hidden,
            tokens_len,
            input_start,
            stop,
            views,
            &memory_kv,
            None,
        )
    }

    /// Run the lexical typed-head forward pass reusing precomputed `token_norm`
    /// states and projected cross-attention K/V tensors from [`Self::prepare_memory`].
    #[cfg(not(feature = "test-hooks"))]
    pub(crate) fn forward_prepared(
        &self,
        hidden: &MxArray,
        input_start: i64,
        stop: i64,
        views: &PredictionViews,
        prepared: &ClairicPreparedMemory,
    ) -> Result<HeadOutputs> {
        self.forward_prepared_inner(hidden, input_start, stop, views, prepared)
    }

    /// Run the lexical typed-head forward pass reusing precomputed `token_norm`
    /// states and projected cross-attention K/V tensors from [`Self::prepare_memory`].
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    pub fn forward_prepared(
        &self,
        hidden: &MxArray,
        input_start: i64,
        stop: i64,
        views: &PredictionViews,
        prepared: &ClairicPreparedMemory,
    ) -> Result<HeadOutputs> {
        self.forward_prepared_inner(hidden, input_start, stop, views, prepared)
    }

    fn forward_prepared_inner(
        &self,
        hidden: &MxArray,
        input_start: i64,
        stop: i64,
        views: &PredictionViews,
        prepared: &ClairicPreparedMemory,
    ) -> Result<HeadOutputs> {
        let tokens_len = self.validate_forward_inputs(hidden, input_start, stop, views)?;
        self.validate_prepared_memory(prepared, stop, true)?;
        self.forward_impl(
            hidden,
            tokens_len,
            input_start,
            stop,
            views,
            &prepared.memory_kv,
            Some(&prepared.token_normed),
        )
    }

    fn forward_impl(
        &self,
        hidden: &MxArray,
        tokens_len: i64,
        input_start: i64,
        stop: i64,
        views: &PredictionViews,
        memory_kv: &[(MxArray, MxArray)],
        precomputed_token_normed: Option<&MxArray>,
    ) -> Result<HeadOutputs> {
        let count = views.query_positions.len();

        // Validate row indices and list item shapes before building flat positions/kinds.
        let group_rows: [&[i64]; 8] = [
            &views.text_rows,
            &views.tags_rows,
            &views.number_rows,
            &views.date_rows,
            &views.time_rows,
            &views.estimate_rows,
            &views.number_list_rows,
            &views.date_list_rows,
        ];
        for (group_idx, rows) in group_rows.iter().enumerate() {
            for &r in *rows {
                if r < 0 || (r as usize) >= count {
                    return Err(Error::from_reason(format!(
                        "Clairic view row index {r} out of range for group {} (queries={count})",
                        ROUTE_KINDS[group_idx]
                    )));
                }
            }
        }

        let validate_items = |label: &str, rows_len: usize, items: &[Vec<i64>]| -> Result<usize> {
            if rows_len == 0 {
                return Ok(0);
            }
            if items.len() != rows_len {
                return Err(Error::from_reason(format!(
                    "{label}_items row count {} does not match {label}_rows length {rows_len}",
                    items.len()
                )));
            }
            let width = items[0].len();
            if width == 0 {
                return Err(Error::from_reason(format!(
                    "{label}_items must have at least 1 slot per row"
                )));
            }
            for row in items {
                if row.len() != width {
                    return Err(Error::from_reason(format!(
                        "{label}_items rows must be rectangular (expected {width}, got {})",
                        row.len()
                    )));
                }
            }
            Ok(width)
        };
        let nl_slots = validate_items(
            "number_list",
            views.number_list_rows.len(),
            &views.number_list_items,
        )?;
        let dl_slots = validate_items(
            "date_list",
            views.date_list_rows.len(),
            &views.date_list_items,
        )?;

        let nl_size = views.number_list_rows.len() * nl_slots;
        let dl_size = views.date_list_rows.len() * dl_slots;
        let total_positions = count + nl_size + dl_size;

        let mut positions: Vec<i32> = Vec::with_capacity(total_positions);
        for &p in &views.query_positions {
            if p < 0 || p >= tokens_len {
                return Err(Error::from_reason(format!(
                    "Clairic query position {p} out of range [0, {tokens_len})"
                )));
            }
            positions.push(p as i32);
        }
        if !views.number_list_rows.is_empty() {
            for row in &views.number_list_items {
                for &p in row {
                    if p < 0 || p >= tokens_len {
                        return Err(Error::from_reason(format!(
                            "Clairic number_list item position {p} out of range [0, {tokens_len})"
                        )));
                    }
                    positions.push(p as i32);
                }
            }
        }
        if !views.date_list_rows.is_empty() {
            for row in &views.date_list_items {
                for &p in row {
                    if p < 0 || p >= tokens_len {
                        return Err(Error::from_reason(format!(
                            "Clairic date_list item position {p} out of range [0, {tokens_len})"
                        )));
                    }
                    positions.push(p as i32);
                }
            }
        }

        let mut kinds: Vec<i32> = vec![0; total_positions];
        for (group_idx, rows) in group_rows.iter().enumerate() {
            for &r in *rows {
                kinds[r as usize] = group_idx as i32;
            }
        }
        let mut kind_offset = count;
        if nl_size > 0 {
            let nl_kind = ROUTE_KIND_COUNT as i32;
            for k in &mut kinds[kind_offset..kind_offset + nl_size] {
                *k = nl_kind;
            }
            kind_offset += nl_size;
        }
        if dl_size > 0 {
            let dl_kind = (ROUTE_KIND_COUNT + 1) as i32;
            for k in &mut kinds[kind_offset..kind_offset + dl_size] {
                *k = dl_kind;
            }
        }

        let hidden_f32 = if hidden.dtype()? == DType::Float32 {
            hidden.clone()
        } else {
            hidden.astype(DType::Float32)?
        };

        let pos_arr = MxArray::from_int32(&positions, &[total_positions as i64])?;
        let kind_arr = MxArray::from_int32(&kinds, &[total_positions as i64])?;

        let raw = hidden_f32.take(&pos_arr, 0)?;
        let normed_raw = self.norm("norm", &raw)?;
        let kind_emb = self.w("kind_embedding.weight")?.take(&kind_arr, 0)?;
        let route_queries = self
            .linear("route_in", &normed_raw)?
            .add(&kind_emb)?
            .expand_dims(0)?;
        let routed = self
            .route_layers(route_queries, memory_kv, None)?
            .squeeze(Some(&[0]))?;
        let routed = self.norm("route_norm", &routed)?;
        let states = normed_raw.add(
            &self
                .d("route_gate_sigmoid")?
                .mul(&self.linear("route_out", &routed)?)?,
        )?;

        let count_i64 = count as i64;
        let field_states = states.slice_axis(0, 0, count_i64)?;
        let field_raw = raw.slice_axis(0, 0, count_i64)?;
        let field_routed = routed.slice_axis(0, 0, count_i64)?;

        let null = self.linear("null", &field_states)?.squeeze(Some(&[-1]))?;

        let has_text = !views.text_rows.is_empty();
        let has_tags = !views.tags_rows.is_empty();
        let has_numbers = !views.number_rows.is_empty();

        let mut trim = None;
        let tokens = if has_text || has_tags || has_numbers {
            let tok = match precomputed_token_normed {
                Some(normed) => normed.slice_axis(0, input_start, stop)?,
                None => {
                    let sliced = hidden_f32.slice_axis(0, input_start, stop)?;
                    self.norm("token_norm", &sliced)?
                }
            };
            if has_text || has_tags {
                let tok_len = tok.shape_at(0)?;
                trim = Some(
                    self.linear("trim", &tok)?
                        .reshape(&[tok_len, 2, TRIM_CLASSES])?,
                );
            }
            Some(tok)
        } else {
            None
        };

        let (number_copy, number_copy_gate) = if has_numbers {
            let tok = tokens
                .as_ref()
                .ok_or_else(|| Error::from_reason("Internal error: missing token_norm states"))?;
            let number_states = Self::take_rows(&field_states, &views.number_rows)?;
            let copy = self.pointer_scores("copy_query", &number_states, tok)?;
            let gate = self
                .linear("copy_gate", &number_states)?
                .squeeze(Some(&[-1]))?;
            (Some(copy), Some(gate))
        } else {
            (None, None)
        };

        let text = if has_text {
            let tok = tokens
                .as_ref()
                .ok_or_else(|| Error::from_reason("Internal error: missing token_norm states"))?;
            let text_states = Self::take_rows(&field_states, &views.text_rows)?;
            Some(self.pointer_scores("span_query", &text_states, tok)?)
        } else {
            None
        };

        let tags = if has_tags {
            let tok = tokens
                .as_ref()
                .ok_or_else(|| Error::from_reason("Internal error: missing token_norm states"))?;
            let p = self.config.pointer_width;
            let scale = 1.0 / (p as f64).sqrt();
            let tag_states = Self::take_rows(&field_states, &views.tags_rows)?;
            let mut q_parts = self
                .linear("tag_query", &tag_states)?
                .split_sections(&[p], -1)?
                .into_iter();
            let q_begin = q_parts
                .next()
                .ok_or_else(|| Error::from_reason("split_sections under-produced"))?;
            let q_inside = q_parts
                .next()
                .ok_or_else(|| Error::from_reason("split_sections under-produced"))?;
            let keys_t = self.linear("tag_key", tok)?.transpose(None)?;
            let tag_bias = self.w("tag_bias")?;
            let b0 = tag_bias.slice_axis(0, 0, 1)?;
            let b1 = tag_bias.slice_axis(0, 1, 2)?;
            let begin = q_begin.matmul(&keys_t)?.mul_scalar(scale)?.add(&b0)?;
            let inside = q_inside.matmul(&keys_t)?.mul_scalar(scale)?.add(&b1)?;
            let outside = MxArray::zeros(begin.shape()?.as_ref(), Some(DType::Float32))?;
            Some(MxArray::stack(vec![&outside, &begin, &inside], Some(-1))?)
        } else {
            None
        };

        let mut number = None;
        let mut number_groups = None;
        let mut date = None;
        let mut time = None;
        let typed_total = views.number_rows.len() + views.date_rows.len() + views.time_rows.len();
        if typed_total > 0 {
            let mut selected: Vec<i64> = Vec::with_capacity(typed_total);
            selected.extend_from_slice(&views.number_rows);
            selected.extend_from_slice(&views.date_rows);
            selected.extend_from_slice(&views.time_rows);
            let typed = self.typed_outputs(
                &Self::take_rows(&field_raw, &selected)?,
                &Self::take_rows(&field_states, &selected)?,
                &Self::take_rows(&field_routed, &selected)?,
            )?;
            let mut off = 0i64;
            let n_len = views.number_rows.len() as i64;
            if n_len > 0 {
                number = Some(typed.number.slice_axis(0, off, off + n_len)?);
                number_groups =
                    Some(self.group_scores(&Self::take_rows(&field_states, &views.number_rows)?)?);
                off += n_len;
            }
            let d_len = views.date_rows.len() as i64;
            if d_len > 0 {
                date = Some(typed.date.slice_axis(0, off, off + d_len)?);
                off += d_len;
            }
            let t_len = views.time_rows.len() as i64;
            if t_len > 0 {
                time = Some(typed.time.slice_axis(0, off, off + t_len)?);
            }
        }

        let (
            estimate,
            estimate_offset,
            estimate_overflow,
            estimate_number_raw,
            estimate_number,
            estimate_gate,
        ) = if !views.estimate_rows.is_empty() {
            let est_states = Self::take_rows(&field_states, &views.estimate_rows)?;
            let est_raw = Self::take_rows(&field_raw, &views.estimate_rows)?;
            let est_routed = Self::take_rows(&field_routed, &views.estimate_rows)?;
            let est_bins = self.linear("bins", &est_states)?;
            let est_off = self.linear("offset", &est_states)?;
            let est_ovf = self.linear("overflow", &est_states)?;
            let num_raw = self
                .typed_outputs(&est_raw, &est_states, &est_routed)?
                .number;
            let spread = self.linear("estimate_spread", &est_states)?;
            let num_tempered = Self::temper_number(&num_raw, &spread)?;
            let gate = self
                .linear("estimate_gate", &est_states)?
                .squeeze(Some(&[-1]))?;
            (
                Some(est_bins),
                Some(est_off),
                Some(est_ovf),
                Some(num_raw),
                Some(num_tempered),
                Some(gate),
            )
        } else {
            (None, None, None, None, None, None)
        };

        let mut list_offset = count_i64;
        let (number_list, number_list_end, number_list_groups) = if nl_size > 0 {
            let rows = views.number_list_rows.len() as i64;
            let slots = nl_slots as i64;
            let size = nl_size as i64;
            let item_states = states.slice_axis(0, list_offset, list_offset + size)?;
            let item_raw = raw.slice_axis(0, list_offset, list_offset + size)?;
            let item_routed = routed.slice_axis(0, list_offset, list_offset + size)?;
            list_offset += size;
            let end_logits = self
                .linear("item_end", &item_states)?
                .squeeze(Some(&[-1]))?
                .reshape(&[rows, slots])?;
            let num_logits = self
                .typed_outputs(&item_raw, &item_states, &item_routed)?
                .number
                .reshape(&[rows, slots, NUMBER_WIDTH])?;
            let grp_logits = self.group_scores(&item_states)?.reshape(&[
                rows,
                slots,
                NUMBER_GROUPS,
                GROUP_CLASSES,
            ])?;
            (Some(num_logits), Some(end_logits), Some(grp_logits))
        } else {
            (None, None, None)
        };

        let (date_list, date_list_end) = if dl_size > 0 {
            let rows = views.date_list_rows.len() as i64;
            let slots = dl_slots as i64;
            let size = dl_size as i64;
            let item_states = states.slice_axis(0, list_offset, list_offset + size)?;
            let item_raw = raw.slice_axis(0, list_offset, list_offset + size)?;
            let item_routed = routed.slice_axis(0, list_offset, list_offset + size)?;
            let end_logits = self
                .linear("item_end", &item_states)?
                .squeeze(Some(&[-1]))?
                .reshape(&[rows, slots])?;
            let date_logits = self
                .typed_outputs(&item_raw, &item_states, &item_routed)?
                .date
                .reshape(&[rows, slots, DATE_WIDTH])?;
            (Some(date_logits), Some(end_logits))
        } else {
            (None, None)
        };

        Ok(HeadOutputs {
            null,
            trim,
            text,
            tags,
            number,
            number_groups,
            number_copy,
            number_copy_gate,
            date,
            time,
            estimate,
            estimate_offset,
            estimate_overflow,
            estimate_number_raw,
            estimate_number,
            estimate_gate,
            number_list,
            number_list_end,
            number_list_groups,
            date_list,
            date_list_end,
        })
    }

    fn validate_answer_slot_inputs(
        &self,
        hidden: &MxArray,
        field_queries: &[i64],
        slot_kinds: &[i64],
        slot_positions: &[Vec<i64>],
        slot_lengths: &[i64],
        stop: i64,
    ) -> Result<usize> {
        if hidden.ndim()? != 2 || hidden.shape_at(1)? != self.config.hidden_size {
            return Err(Error::from_reason("invalid answer-slot routing layout"));
        }
        let tokens = hidden.shape_at(0)?;
        let n = field_queries.len();
        if slot_kinds.len() != n || slot_positions.len() != n || slot_lengths.len() != n {
            return Err(Error::from_reason(
                "answer-slot fields, kinds and lengths must align",
            ));
        }
        if stop <= 0 || stop > tokens {
            return Err(Error::from_reason(
                "invalid answer-slot lengths or evidence boundary",
            ));
        }
        if n == 0 {
            return Ok(0);
        }
        let width = slot_positions[0].len();
        if width < 1 {
            return Err(Error::from_reason(
                "invalid answer-slot lengths or evidence boundary",
            ));
        }
        for i in 0..n {
            if slot_positions[i].len() != width {
                return Err(Error::from_reason("invalid answer-slot routing layout"));
            }
            if slot_lengths[i] < 1 || slot_lengths[i] > width as i64 {
                return Err(Error::from_reason(
                    "invalid answer-slot lengths or evidence boundary",
                ));
            }
            if field_queries[i] < 0 || field_queries[i] >= tokens {
                return Err(Error::from_reason(
                    "answer-slot query, token or kind out of range",
                ));
            }
            if slot_kinds[i] < 0 || slot_kinds[i] >= ROUTE_KIND_COUNT {
                return Err(Error::from_reason(
                    "answer-slot query, token or kind out of range",
                ));
            }
            for &p in &slot_positions[i] {
                if p < 0 || p >= tokens {
                    return Err(Error::from_reason(
                        "answer-slot query, token or kind out of range",
                    ));
                }
            }
        }
        Ok(width)
    }

    /// Correct each answer-slot hidden state by evidence routed from the prompt.
    ///
    /// Matches `mlx_engine.py::TypedHead.answer_slot_states` (`L326-353`) and
    /// `model.py::ClairicHead.answer_slot_states` (`L1162-1246`).
    #[allow(clippy::too_many_arguments)]
    pub fn answer_slot_states(
        &self,
        hidden: &MxArray,
        field_queries: &[i64],
        slot_kinds: &[i64],
        slot_positions: &[Vec<i64>],
        slot_lengths: &[i64],
        stop: i64,
        memory: &MxArray,
    ) -> Result<MxArray> {
        let width = self.validate_answer_slot_inputs(
            hidden,
            field_queries,
            slot_kinds,
            slot_positions,
            slot_lengths,
            stop,
        )?;
        if field_queries.is_empty() {
            return MxArray::zeros(&[0, 0, self.config.hidden_size], Some(DType::Float32));
        }
        let mem = self.normalize_memory_arg(memory, stop)?;
        let memory_kv = self.project_memory_kv(&mem)?;
        self.answer_slot_states_impl(
            hidden,
            field_queries,
            slot_kinds,
            slot_positions,
            slot_lengths,
            stop,
            width,
            &memory_kv,
        )
    }

    /// Correct each answer-slot hidden state reusing projected cross-attention
    /// K/V tensors from [`Self::prepare_memory`].
    #[cfg(not(feature = "test-hooks"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn answer_slot_states_prepared(
        &self,
        hidden: &MxArray,
        field_queries: &[i64],
        slot_kinds: &[i64],
        slot_positions: &[Vec<i64>],
        slot_lengths: &[i64],
        stop: i64,
        prepared: &ClairicPreparedMemory,
    ) -> Result<MxArray> {
        self.answer_slot_states_prepared_inner(
            hidden,
            field_queries,
            slot_kinds,
            slot_positions,
            slot_lengths,
            stop,
            prepared,
        )
    }

    /// Correct each answer-slot hidden state reusing projected cross-attention
    /// K/V tensors from [`Self::prepare_memory`].
    #[cfg(feature = "test-hooks")]
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn answer_slot_states_prepared(
        &self,
        hidden: &MxArray,
        field_queries: &[i64],
        slot_kinds: &[i64],
        slot_positions: &[Vec<i64>],
        slot_lengths: &[i64],
        stop: i64,
        prepared: &ClairicPreparedMemory,
    ) -> Result<MxArray> {
        self.answer_slot_states_prepared_inner(
            hidden,
            field_queries,
            slot_kinds,
            slot_positions,
            slot_lengths,
            stop,
            prepared,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn answer_slot_states_prepared_inner(
        &self,
        hidden: &MxArray,
        field_queries: &[i64],
        slot_kinds: &[i64],
        slot_positions: &[Vec<i64>],
        slot_lengths: &[i64],
        stop: i64,
        prepared: &ClairicPreparedMemory,
    ) -> Result<MxArray> {
        let width = self.validate_answer_slot_inputs(
            hidden,
            field_queries,
            slot_kinds,
            slot_positions,
            slot_lengths,
            stop,
        )?;
        if field_queries.is_empty() {
            return MxArray::zeros(&[0, 0, self.config.hidden_size], Some(DType::Float32));
        }
        self.validate_prepared_memory(prepared, stop, false)?;
        self.answer_slot_states_impl(
            hidden,
            field_queries,
            slot_kinds,
            slot_positions,
            slot_lengths,
            stop,
            width,
            &prepared.memory_kv,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn answer_slot_states_impl(
        &self,
        hidden: &MxArray,
        field_queries: &[i64],
        slot_kinds: &[i64],
        slot_positions: &[Vec<i64>],
        slot_lengths: &[i64],
        stop: i64,
        width: usize,
        memory_kv: &[(MxArray, MxArray)],
    ) -> Result<MxArray> {
        const CHUNK: usize = 256;

        let n = field_queries.len();
        let hidden_f32 = if hidden.dtype()? == DType::Float32 {
            hidden.clone()
        } else {
            hidden.astype(DType::Float32)?
        };
        let gate = self.d("route_gate_sigmoid")?;
        let slot_route_scale_tanh = self.d("slot_route_scale_tanh")?;

        let field_batch = (CHUNK / (width + 1))
            .min(262_144usize / (stop as usize))
            .max(1);
        let multi_chunk = n > field_batch;
        let mut chunks: Vec<MxArray> = Vec::with_capacity(n.div_ceil(field_batch));

        let width_i64 = width as i64;
        for first in (0..n).step_by(field_batch) {
            let last = (first + field_batch).min(n);
            let batch = last - first;
            let batch_i64 = batch as i64;

            let mut slot_pos_flat: Vec<i32> = Vec::with_capacity(batch * width);
            let mut query_pos_flat: Vec<i32> = Vec::with_capacity(batch * (width + 1));
            let mut row_kinds: Vec<i32> = Vec::with_capacity(batch);
            let mut valid_mask: Vec<f32> = Vec::with_capacity(batch * (width + 1));
            let mut gather_idx: Vec<i32> = Vec::with_capacity(batch * width);

            for row in first..last {
                let len = slot_lengths[row] as usize;
                row_kinds.push(slot_kinds[row] as i32);
                query_pos_flat.push(field_queries[row] as i32);
                for &p in &slot_positions[row] {
                    slot_pos_flat.push(p as i32);
                    query_pos_flat.push(p as i32);
                }
                // Additive attention mask matching `padding = arange(width + 1) > length`:
                // 0.0 for valid keys (`j <= len`), -inf for padded keys (`j > len`).
                for j in 0..=width {
                    valid_mask.push(if j <= len { 0.0 } else { f32::NEG_INFINITY });
                }
                let max_idx = (len - 1) as i32;
                for j in 0..width {
                    gather_idx.push((j as i32).min(max_idx));
                }
            }

            let slot_pos_arr = MxArray::from_int32(&slot_pos_flat, &[batch_i64, width_i64])?;
            let query_pos_arr = MxArray::from_int32(&query_pos_flat, &[batch_i64, width_i64 + 1])?;
            let row_kinds_arr = MxArray::from_int32(&row_kinds, &[batch_i64])?;
            let attn_mask = MxArray::from_float32(&valid_mask, &[batch_i64, 1, 1, width_i64 + 1])?;
            let gather_arr = MxArray::from_int32(&gather_idx, &[batch_i64, width_i64, 1])?;

            let gathered_q = hidden_f32.take(&query_pos_arr, 0)?;
            let queries_in = self.linear("route_in", &self.norm("norm", &gathered_q)?)?;
            let kind_emb = self
                .w("kind_embedding.weight")?
                .take(&row_kinds_arr, 0)?
                .expand_dims(1)?;
            let routed =
                self.route_layers(queries_in.add(&kind_emb)?, memory_kv, Some(&attn_mask))?;
            let slot_routed = routed.slice_axis(1, 1, width_i64 + 1)?;
            let evidence = self.linear("route_out", &self.norm("route_norm", &slot_routed)?)?;
            let scale = slot_route_scale_tanh
                .take(&row_kinds_arr, 0)?
                .reshape(&[batch_i64, 1, 1])?;
            let raw_slots = hidden_f32.take(&slot_pos_arr, 0)?;
            let corrected = raw_slots.add(&scale.mul(gate)?.mul(&evidence)?)?;
            let clamped = corrected.take_along_axis(&gather_arr, 1)?;
            if multi_chunk {
                clamped.eval();
            }
            chunks.push(clamped);
        }

        if chunks.len() == 1 {
            Ok(chunks.remove(0))
        } else {
            let refs: Vec<&MxArray> = chunks.iter().collect();
            MxArray::concatenate_many(refs, Some(0))
        }
    }
}

/// Evaluate and materialize [`HeadOutputs`] (plus optional answer-slot token IDs & log-probs)
/// into pure-Rust CPU [`DecodedOutputs`] ready for [`mlx_clairic::typed_decode::decode_record`].
pub fn decoded_outputs_from_head(
    out: &HeadOutputs,
    slot_ids: Option<Vec<Vec<u32>>>,
    slot_log_probs: Option<Vec<Vec<f32>>>,
) -> Result<DecodedOutputs> {
    let mut refs: Vec<&MxArray> = vec![&out.null];
    for arr in [
        &out.trim,
        &out.text,
        &out.tags,
        &out.number,
        &out.number_groups,
        &out.number_copy,
        &out.number_copy_gate,
        &out.date,
        &out.time,
        &out.estimate,
        &out.estimate_offset,
        &out.estimate_overflow,
        &out.estimate_number,
        &out.estimate_gate,
        &out.number_list,
        &out.number_list_end,
        &out.number_list_groups,
        &out.date_list,
        &out.date_list_end,
    ]
    .into_iter()
    .flatten()
    {
        refs.push(arr);
    }
    MxArray::eval_arrays(&refs)?;

    let mut decoded = DecodedOutputs {
        null: out.null.to_float32()?.to_vec(),
        slot_ids,
        slot_log_probs,
        ..DecodedOutputs::default()
    };

    if let Some(ref text_arr) = out.text {
        let shape = text_arr.shape()?;
        let rows = shape[0] as usize;
        let row_len = (shape[1] * shape[2]) as usize;
        let flat = text_arr.to_float32()?;
        let mut best = Vec::with_capacity(rows);
        let mut probs = Vec::with_capacity(rows);
        for r in 0..rows {
            let slice = &flat[r * row_len..(r + 1) * row_len];
            let (idx, prob) = argmax_and_softmax_max(slice);
            best.push(idx);
            probs.push(prob as f32);
        }
        decoded.text_best = Some(best);
        decoded.text_probability = Some(probs);
    }

    if let Some(ref tags_arr) = out.tags {
        let shape = tags_arr.shape()?;
        let rows = shape[0] as usize;
        let tokens = shape[1] as usize;
        let classes = shape[2] as usize;
        let flat = tags_arr.to_float32()?;
        let mut all_labels = Vec::with_capacity(rows);
        let mut all_log_probs = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row_labels = Vec::with_capacity(tokens);
            let mut sum_lp = 0.0f64;
            for t in 0..tokens {
                let base = (r * tokens + t) * classes;
                let lp = log_softmax_f64(&flat[base..base + classes]);
                let (best_c, best_lp) = argmax_f64(&lp);
                row_labels.push(best_c);
                sum_lp += best_lp;
            }
            all_labels.push(row_labels);
            all_log_probs.push(sum_lp as f32);
        }
        decoded.tags_labels = Some(all_labels);
        decoded.tags_log_probability = Some(all_log_probs);
    }

    if let Some(ref trim_arr) = out.trim {
        let shape = trim_arr.shape()?;
        let tokens = shape[0] as usize;
        let sides = shape[1] as usize;
        let classes = shape[2] as usize;
        let flat = trim_arr.to_float32()?;
        let mut trims = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let base0 = t * sides * classes;
            let base1 = base0 + classes;
            let left = argmax_f32(&flat[base0..base0 + classes]);
            let right = argmax_f32(&flat[base1..base1 + classes]);
            trims.push([left, right]);
        }
        decoded.trim_labels = Some(trims);
    }

    if let Some(ref copy_arr) = out.number_copy {
        let shape = copy_arr.shape()?;
        let rows = shape[0] as usize;
        let row_len = (shape[1] * shape[2]) as usize;
        let flat = copy_arr.to_float32()?;
        let mut best = Vec::with_capacity(rows);
        let mut probs = Vec::with_capacity(rows);
        for r in 0..rows {
            let slice = &flat[r * row_len..(r + 1) * row_len];
            let (idx, prob) = argmax_and_softmax_max(slice);
            best.push(idx);
            probs.push(prob as f32);
        }
        decoded.number_copy_best = Some(best);
        decoded.number_copy_probability = Some(probs);
    }

    if let Some(ref arr) = out.number_copy_gate {
        decoded.number_copy_gate = Some(arr.to_float32()?.to_vec());
    }
    if let Some(ref arr) = out.number {
        decoded.number = Some(extract_2d(arr)?);
    }
    if let Some(ref arr) = out.number_groups {
        let shape = arr.shape()?;
        let rows = shape[0] as usize;
        let width = (shape[1] * shape[2]) as usize;
        decoded.number_groups = Some(split_chunks(&arr.to_float32()?, rows, width));
    }
    if let Some(ref arr) = out.date {
        decoded.date = Some(extract_2d(arr)?);
    }
    if let Some(ref arr) = out.time {
        decoded.time = Some(extract_2d(arr)?);
    }
    if let Some(ref arr) = out.estimate {
        decoded.estimate = Some(extract_2d(arr)?);
    }
    if let Some(ref arr) = out.estimate_offset {
        decoded.estimate_offset = Some(extract_2d(arr)?);
    }
    if let Some(ref arr) = out.estimate_overflow {
        let rows = extract_2d(arr)?;
        decoded.estimate_overflow = Some(
            rows.into_iter()
                .map(|r| {
                    [
                        r.first().copied().unwrap_or(0.0),
                        r.get(1).copied().unwrap_or(0.0),
                    ]
                })
                .collect(),
        );
    }
    if let Some(ref arr) = out.estimate_number {
        decoded.estimate_number = Some(extract_2d(arr)?);
    }
    if let Some(ref arr) = out.estimate_gate {
        decoded.estimate_gate = Some(arr.to_float32()?.to_vec());
    }
    if let Some(ref arr) = out.number_list {
        decoded.number_list = Some(extract_3d(arr)?);
    }
    if let Some(ref arr) = out.number_list_end {
        decoded.number_list_end = Some(extract_2d(arr)?);
    }
    if let Some(ref arr) = out.number_list_groups {
        let shape = arr.shape()?;
        let rows = shape[0] as usize;
        let slots = shape[1] as usize;
        let width = (shape[2] * shape[3]) as usize;
        let flat = arr.to_float32()?;
        let mut out_3d = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row_v = Vec::with_capacity(slots);
            for s in 0..slots {
                let base = (r * slots + s) * width;
                row_v.push(flat[base..base + width].to_vec());
            }
            out_3d.push(row_v);
        }
        decoded.number_list_groups = Some(out_3d);
    }
    if let Some(ref arr) = out.date_list {
        decoded.date_list = Some(extract_3d(arr)?);
    }
    if let Some(ref arr) = out.date_list_end {
        decoded.date_list_end = Some(extract_2d(arr)?);
    }

    Ok(decoded)
}

/// Convenience entry point that converts [`HeadOutputs`] -> [`DecodedOutputs`] and runs
/// [`mlx_clairic::typed_decode::decode_record`].
pub fn decode_head_outputs(
    output: &HeadOutputs,
    record: &EncodedRecord,
    tokenizer: Option<&Tokenizer>,
    slot_ids: Option<Vec<Vec<u32>>>,
    slot_log_probs: Option<Vec<Vec<f32>>>,
) -> Result<Map<String, Value>> {
    let decoded = decoded_outputs_from_head(output, slot_ids, slot_log_probs)?;
    decode_record(&decoded, record, tokenizer, None).map_err(super::to_napi_err)
}

fn extract_2d(arr: &MxArray) -> Result<Vec<Vec<f32>>> {
    let shape = arr.shape()?;
    let rows = shape[0] as usize;
    let width = shape[1] as usize;
    Ok(split_chunks(&arr.to_float32()?, rows, width))
}

fn extract_3d(arr: &MxArray) -> Result<Vec<Vec<Vec<f32>>>> {
    let shape = arr.shape()?;
    let rows = shape[0] as usize;
    let slots = shape[1] as usize;
    let width = shape[2] as usize;
    Ok(split_3d(&arr.to_float32()?, rows, slots, width))
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
impl ClairicHead {
    pub fn test_expected_shapes(c: &ClairicHeadConfig) -> Vec<(String, Vec<i64>)> {
        Self::expected_shapes(c)
    }

    pub fn test_weight(&self, name: &str) -> Result<&MxArray> {
        self.w(name)
    }

    pub fn test_weights(&self) -> &HashMap<String, MxArray> {
        &self.weights
    }

    pub fn test_derived(&self) -> &HashMap<String, MxArray> {
        &self.derived
    }
}
