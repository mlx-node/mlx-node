use super::config::invalid;
use crate::{
    array::MxArray,
    models::{
        quant_dispatch::{self, KQuantLayout, PerLayerMode, PerLayerQuant},
        quantized_linear::LinearProj,
        rerank_checkpoint::{
            read_weights_with, validate_matrix_weights, validate_quantization, weight_formats,
        },
    },
    nn::{Embedding, Linear, RMSNorm},
};
use napi::Result;
use serde_json::Value;
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
};

pub fn canonical_key(key: &str) -> String {
    let key = key.strip_prefix("model.").unwrap_or(key);
    for (from, to) in [
        ("linear1.", "projector.0."),
        ("linear2.", "projector.2."),
        ("projector.layers.0.", "projector.0."),
        ("projector.layers.2.", "projector.2."),
    ] {
        if let Some(tail) = key.strip_prefix(from) {
            return format!("{to}{tail}");
        }
    }
    key.to_owned()
}

fn canonical_projection_key(name: &str) -> String {
    let normalized = quant_dispatch::normalize_per_layer_key(name);
    canonical_key(&format!("{normalized}.weight"))
        .trim_end_matches(".weight")
        .to_owned()
}

pub(crate) fn read_weights(dir: &Path) -> Result<HashMap<String, MxArray>> {
    read_weights_with(
        dir,
        canonical_key,
        Some(("projector.safetensors", "projector.")),
    )
}

pub struct Weights {
    pub tensors: HashMap<String, MxArray>,
    pub overrides: HashMap<String, PerLayerQuant>,
    pub default: PerLayerQuant,
    pub has_quant_config: bool,
}
impl Weights {
    pub fn new(dir: &Path, raw: &Value) -> Result<Self> {
        Self::from_tensors(read_weights(dir)?, raw)
    }
    pub fn from_tensors(tensors: HashMap<String, MxArray>, raw: &Value) -> Result<Self> {
        let block = quant_dispatch::select_quantization_block(raw)?;
        // The shared parser normalizes wrapper prefixes. Detect aliases before
        // parsing so a second spelling cannot silently replace an override.
        let mut declared = BTreeSet::new();
        if let Some(object) = block.and_then(Value::as_object) {
            for (name, value) in object {
                let module = canonical_projection_key(name);
                let is_module = matches!(module.as_str(), "embed_tokens" | "norm" | "lm_head")
                    || module.starts_with("layers.")
                    || module.starts_with("projector.");
                if is_module && !value.as_object().is_some_and(|v| v.contains_key("bits")) {
                    return Err(invalid(format!(
                        "invalid quantization declaration for {module}: expected an object with bits"
                    )));
                }
                if value.is_object() && !declared.insert(module.clone()) {
                    return Err(invalid(format!(
                        "duplicate quantization declaration for {module}"
                    )));
                }
            }
        }
        let (bits, group_size, mode, overrides) =
            quant_dispatch::parse_quant_settings(block, 4, 64)?;
        let overrides: HashMap<_, _> = overrides
            .into_iter()
            .map(|(k, v)| (canonical_projection_key(&k), v))
            // Causal-LM exports may quantize their unused vocabulary head with
            // another format. Neither that head nor its override belongs to ranking.
            .filter(|(k, _)| k != "lm_head")
            .collect();
        let default = PerLayerQuant {
            bits,
            group_size,
            mode: mode.unwrap_or(PerLayerMode::Affine),
            input_amax: None,
            layout: KQuantLayout::RowMajor,
        };
        // A declaration is part of the storage contract even when that module
        // remains dense. Unsupported declarations must not become silently active
        // only after a checkpoint starts carrying packed sidecars.
        validate_quantization(default, "default quantization")?;
        for (name, quant) in &overrides {
            validate_quantization(*quant, name)?;
        }
        let mut canonical = HashMap::new();
        for (name, tensor) in tensors {
            let key = canonical_key(&name);
            if key.starts_with("lm_head.") {
                continue;
            }
            if canonical.insert(key.clone(), tensor).is_some() {
                return Err(invalid(format!("duplicate tensor {key}")));
            }
        }
        Ok(Self {
            tensors: canonical,
            overrides,
            default,
            has_quant_config: block.is_some(),
        })
    }
    pub fn tensor(&self, key: &str) -> Result<&MxArray> {
        self.tensors
            .get(key)
            .ok_or_else(|| invalid(format!("missing tensor {key}")))
    }
    fn matrix(&self, base: &str, rows: i64, columns: i64) -> Result<()> {
        validate_matrix_weights(
            &self.tensors,
            &self.overrides,
            self.default,
            self.has_quant_config,
            base,
            rows,
            columns,
            false,
        )
    }
    pub fn linear(&self, base: &str, rows: i64, columns: i64) -> Result<LinearProj> {
        self.matrix(base, rows, columns)?;
        if self.tensors.contains_key(&format!("{base}.scales")) {
            let q = quant_dispatch::build_non_moe_ql(
                &self.tensors,
                base,
                &self.overrides,
                self.default,
                "Jina reranker",
            )?
            .ok_or_else(|| invalid(format!("invalid projection {base}")))?;
            Ok(LinearProj::Quantized(q))
        } else {
            Ok(LinearProj::Standard(Linear::from_weights(
                self.tensor(&format!("{base}.weight"))?,
                None,
            )?))
        }
    }
    fn norm_weight(&self, base: &str, dim: i64) -> Result<&MxArray> {
        if ["bias", "scales", "biases"]
            .iter()
            .any(|suffix| self.tensors.contains_key(&format!("{base}.{suffix}")))
        {
            return Err(invalid(format!("unsupported norm sidecar for {base}")));
        }
        let w = self.tensor(&format!("{base}.weight"))?;
        if w.shape()?.as_ref() != [dim] {
            return Err(invalid(format!("invalid norm shape {base}")));
        }
        quant_dispatch::ensure_dense_weight_floating(base, w)?;
        Ok(w)
    }
    pub fn norm(&self, base: &str, dim: i64, eps: f64) -> Result<RMSNorm> {
        RMSNorm::from_weight(self.norm_weight(base, dim)?, Some(eps))
    }
    /// Load and conversion share this complete, metadata-only tensor contract.
    /// Inspecting shapes and storage dtypes neither constructs random modules
    /// nor materializes/dequantizes packed checkpoint weights.
    pub fn validate_config(&self, c: &super::config::Config) -> Result<()> {
        let h = c.hidden_size;
        let d = c.head_dim;
        let inter = c.intermediate_size;
        let pd = self.output_dim("projector.0")?;
        let output = self.output_dim("projector.2")?;
        let mut matrices = vec![
            ("embed_tokens".to_owned(), c.vocab_size, h),
            ("projector.0".to_owned(), pd, h),
            ("projector.2".to_owned(), output, pd),
        ];
        let mut norms = vec![("norm".to_owned(), h)];
        for i in 0..c.num_hidden_layers {
            for (name, rows, columns) in [
                ("self_attn.q_proj", c.num_attention_heads * d, h),
                ("self_attn.k_proj", c.num_key_value_heads * d, h),
                ("self_attn.v_proj", c.num_key_value_heads * d, h),
                ("self_attn.o_proj", h, c.num_attention_heads * d),
                ("mlp.gate_proj", inter, h),
                ("mlp.up_proj", inter, h),
                ("mlp.down_proj", h, inter),
            ] {
                matrices.push((format!("layers.{i}.{name}"), rows, columns));
            }
            for (name, dim) in [
                ("input_layernorm", h),
                ("post_attention_layernorm", h),
                ("self_attn.q_norm", d),
                ("self_attn.k_norm", d),
            ] {
                norms.push((format!("layers.{i}.{name}"), dim));
            }
        }
        let mut allowed = BTreeSet::new();
        for (base, rows, columns) in &matrices {
            self.matrix(base, *rows, *columns)?;
            for suffix in ["weight", "scales", "biases"] {
                allowed.insert(format!("{base}.{suffix}"));
            }
        }
        for (base, dim) in &norms {
            self.norm_weight(base, *dim)?;
            allowed.insert(format!("{base}.weight"));
        }
        if let Some(key) = self.tensors.keys().find(|k| !allowed.contains(*k)) {
            return Err(invalid(format!("unexpected tensor {key}")));
        }
        for base in self.overrides.keys() {
            if !self.tensors.contains_key(&format!("{base}.weight")) {
                return Err(invalid(format!("unknown quantization module {base}")));
            }
        }
        Ok(())
    }
    pub fn embedding(&self, vocab: i64, hidden: i64) -> Result<Embedding> {
        self.matrix("embed_tokens", vocab, hidden)?;
        let mut e = Embedding::new_uninitialized(vocab as u32, hidden as u32)?;
        quant_dispatch::load_embedding_affine_or_bf16(
            &mut e,
            &self.tensors,
            "embed_tokens",
            &self.overrides,
            self.default,
            "Jina reranker",
        )?;
        Ok(e)
    }
    pub fn output_dim(&self, base: &str) -> Result<i64> {
        let shape = self.tensor(&format!("{base}.weight"))?.shape()?;
        if shape.len() != 2 || shape[0] <= 0 {
            return Err(invalid(format!("invalid projector {base}")));
        }
        Ok(shape[0])
    }
    pub fn formats(&self) -> Vec<&'static str> {
        weight_formats(&self.tensors, &self.overrides, self.default)
    }
}
