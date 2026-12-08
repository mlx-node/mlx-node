use std::collections::{HashMap, HashSet};

use napi::bindgen_prelude::{Error, Result};

use crate::array::{DType, MxArray};
use crate::models::quant_dispatch::{PerLayerMode, PerLayerQuant, effective_plq_for};
use crate::models::qwen3_5::Qwen3_5Config;

pub(crate) const PRISM_HADAMARD_CONFIG_KEY: &str = "prism_hadamard";
const EXPECTED_VERSION: u32 = 1;
const EXPECTED_BLOCK_SIZE: i32 = 1024;
const EXPECTED_TRANSFORM: &str = "normalized-sylvester-walsh-hadamard";
const EXPECTED_AXIS: &str = "input-last-dimension";
const EXPECTED_SIGN_MODE: &str = "explicit";
const EXPECTED_MODEL_TYPE: &str = "qwen3_5";
const EMBEDDING_WEIGHT_NAME: &str = "embedding.weight";
const LM_HEAD_PREFIX: &str = "lm_head";
const LAYERS_PREFIX: &str = "layers.";
const WEIGHT_SUFFIX: &str = ".weight";
const GDN_OUT_PROJ_SUFFIX: &str = "linear_attn.out_proj";
const PQ2_BITS: i32 = 2;
const PQ2_GROUP_SIZE: i32 = 128;
const PQ2_CODES_PER_WORD: i64 = 16;

const SUPPORTED_LAYER_PROJECTIONS: [&str; 10] = [
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
];

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrismHadamardConfig {
    pub version: u32,
    pub block_size: i32,
    pub transform: String,
    pub axis: String,
    pub sign_mode: String,
    pub weight_names: Vec<String>,
    pub inverse_weight_names: Vec<String>,
    pub sign_widths: Vec<i32>,
    pub sign_values: Vec<i32>,
    pub gdn_v_grouped: bool,
}

#[derive(Clone)]
pub struct HadamardTransform {
    pub signs: MxArray,
    pub block_size: i32,
    pub gdn_permutation: Option<(i32, i32, i32)>,
}

pub struct PrismHadamardRuntime {
    projections: HashMap<String, HadamardTransform>,
    embedding: HadamardTransform,
    signs: Vec<MxArray>,
}

fn weight_name_layer(name: &str) -> Result<Option<i32>> {
    let base = name.strip_suffix(WEIGHT_SUFFIX).ok_or_else(|| {
        Error::from_reason(format!(
            "prism_hadamard: weight name '{name}' must end with '{WEIGHT_SUFFIX}'"
        ))
    })?;
    if base == LM_HEAD_PREFIX {
        return Ok(None);
    }
    let rest = base.strip_prefix(LAYERS_PREFIX).ok_or_else(|| {
        Error::from_reason(format!(
            "prism_hadamard: unsupported weight name '{name}'; expected 'layers.<i>.<projection>.weight' or '{LM_HEAD_PREFIX}.weight'"
        ))
    })?;
    let (index, projection) = rest.split_once('.').ok_or_else(|| {
        Error::from_reason(format!(
            "prism_hadamard: unsupported weight name '{name}'; expected 'layers.<i>.<projection>.weight'"
        ))
    })?;
    if index.is_empty() || !index.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::from_reason(format!(
            "prism_hadamard: weight name '{name}' has an invalid layer index '{index}'"
        )));
    }
    let index: i32 = index.parse().map_err(|_| {
        Error::from_reason(format!(
            "prism_hadamard: weight name '{name}' layer index '{index}' is out of range"
        ))
    })?;
    if !SUPPORTED_LAYER_PROJECTIONS.contains(&projection) {
        return Err(Error::from_reason(format!(
            "prism_hadamard: unsupported projection '{projection}' in weight name '{name}'"
        )));
    }
    Ok(Some(index))
}

fn required_dim(value: i32, label: &str) -> Result<i64> {
    if value <= 0 {
        return Err(Error::from_reason(format!(
            "prism_hadamard: {label} must be positive, got {value}"
        )));
    }
    Ok(i64::from(value))
}

fn checked_product(factors: &[i64], label: &str) -> Result<i64> {
    factors.iter().try_fold(1i64, |acc, &factor| {
        acc.checked_mul(factor)
            .ok_or_else(|| Error::from_reason(format!("prism_hadamard: {label} overflows i64")))
    })
}

fn expected_matrix_shape(prefix: &str, config: &Qwen3_5Config) -> Result<(i64, i64)> {
    let hidden = required_dim(config.hidden_size, "hidden_size")?;
    if prefix == "embedding" || prefix == LM_HEAD_PREFIX {
        return Ok((required_dim(config.vocab_size, "vocab_size")?, hidden));
    }
    let rest = prefix.strip_prefix(LAYERS_PREFIX).ok_or_else(|| {
        Error::from_reason(format!(
            "prism_hadamard: unsupported transform target '{prefix}'"
        ))
    })?;
    let (index, projection) = rest.split_once('.').ok_or_else(|| {
        Error::from_reason(format!(
            "prism_hadamard: unsupported transform target '{prefix}'"
        ))
    })?;
    let layer: usize = index.parse().map_err(|_| {
        Error::from_reason(format!("prism_hadamard: invalid layer index in '{prefix}'"))
    })?;
    let is_linear = config.is_linear_layer(layer);
    let require_kind = |wanted: bool| -> Result<()> {
        if is_linear != wanted {
            return Err(Error::from_reason(format!(
                "prism_hadamard: '{prefix}' belongs to the wrong attention kind; layer {layer} has is_linear_layer={is_linear}"
            )));
        }
        Ok(())
    };
    match projection {
        "mlp.gate_proj" | "mlp.up_proj" => Ok((
            required_dim(config.intermediate_size, "intermediate_size")?,
            hidden,
        )),
        "mlp.down_proj" => Ok((
            hidden,
            required_dim(config.intermediate_size, "intermediate_size")?,
        )),
        "linear_attn.in_proj_qkv" => {
            require_kind(true)?;
            let kh = required_dim(config.linear_num_key_heads, "linear_num_key_heads")?;
            let kd = required_dim(config.linear_key_head_dim, "linear_key_head_dim")?;
            let vh = required_dim(config.linear_num_value_heads, "linear_num_value_heads")?;
            let vd = required_dim(config.linear_value_head_dim, "linear_value_head_dim")?;
            let qkv = checked_product(&[2, kh, kd], "in_proj_qkv rows")?
                .checked_add(checked_product(&[vh, vd], "in_proj_qkv rows")?)
                .ok_or_else(|| {
                    Error::from_reason("prism_hadamard: in_proj_qkv rows overflow i64")
                })?;
            Ok((qkv, hidden))
        }
        "linear_attn.in_proj_z" => {
            require_kind(true)?;
            let vh = required_dim(config.linear_num_value_heads, "linear_num_value_heads")?;
            let vd = required_dim(config.linear_value_head_dim, "linear_value_head_dim")?;
            Ok((checked_product(&[vh, vd], "in_proj_z rows")?, hidden))
        }
        "linear_attn.out_proj" => {
            require_kind(true)?;
            let vh = required_dim(config.linear_num_value_heads, "linear_num_value_heads")?;
            let vd = required_dim(config.linear_value_head_dim, "linear_value_head_dim")?;
            Ok((hidden, checked_product(&[vh, vd], "out_proj rows")?))
        }
        "self_attn.q_proj" => {
            require_kind(false)?;
            let nh = required_dim(config.num_heads, "num_heads")?;
            let hd = required_dim(config.head_dim, "head_dim")?;
            Ok((checked_product(&[2, nh, hd], "q_proj rows")?, hidden))
        }
        "self_attn.k_proj" | "self_attn.v_proj" => {
            require_kind(false)?;
            let kvh = required_dim(config.num_kv_heads, "num_kv_heads")?;
            let hd = required_dim(config.head_dim, "head_dim")?;
            Ok((checked_product(&[kvh, hd], "kv_proj rows")?, hidden))
        }
        "self_attn.o_proj" => {
            require_kind(false)?;
            let nh = required_dim(config.num_heads, "num_heads")?;
            let hd = required_dim(config.head_dim, "head_dim")?;
            Ok((hidden, checked_product(&[nh, hd], "o_proj rows")?))
        }
        _ => Err(Error::from_reason(format!(
            "prism_hadamard: unsupported transform target '{prefix}'"
        ))),
    }
}

impl PrismHadamardConfig {
    pub fn from_config(raw: &serde_json::Value) -> Result<Option<Self>> {
        if raw
            .get("text_config")
            .and_then(|v| v.get(PRISM_HADAMARD_CONFIG_KEY))
            .is_some()
        {
            return Err(Error::from_reason(
                "prism_hadamard marker must be a top-level config key; a nested text_config.prism_hadamard marker is not supported",
            ));
        }
        let model_type = raw.get("model_type").and_then(|v| v.as_str());
        if model_type == Some("prism_hadamard_qwen35") {
            return Err(Error::from_reason(
                "model_type 'prism_hadamard_qwen35' is not a supported family; load the original GGUF whose converted config.json carries a top-level 'prism_hadamard' contract",
            ));
        }
        let Some(marker) = raw.get(PRISM_HADAMARD_CONFIG_KEY) else {
            return Ok(None);
        };
        if marker.is_null() {
            return Err(Error::from_reason(
                "prism_hadamard marker must be an object, not null",
            ));
        }
        if model_type != Some(EXPECTED_MODEL_TYPE) {
            return Err(Error::from_reason(format!(
                "prism_hadamard checkpoints require model_type '{EXPECTED_MODEL_TYPE}', got {model_type:?}; the 'prism_hadamard_qwen35' pack alias is not supported"
            )));
        }
        let config: Self = serde_json::from_value(marker.clone())
            .map_err(|e| Error::from_reason(format!("Invalid prism_hadamard config: {e}")))?;
        config.validate()?;
        Ok(Some(config))
    }

    pub fn validate(&self) -> Result<()> {
        if self.version != EXPECTED_VERSION {
            return Err(Error::from_reason(format!(
                "prism_hadamard: unsupported version {}; expected {EXPECTED_VERSION}",
                self.version
            )));
        }
        if self.block_size != EXPECTED_BLOCK_SIZE {
            return Err(Error::from_reason(format!(
                "prism_hadamard: unsupported block_size {}; expected {EXPECTED_BLOCK_SIZE}",
                self.block_size
            )));
        }
        if self.transform != EXPECTED_TRANSFORM {
            return Err(Error::from_reason(format!(
                "prism_hadamard: unsupported transform '{}'; expected '{EXPECTED_TRANSFORM}'",
                self.transform
            )));
        }
        if self.axis != EXPECTED_AXIS {
            return Err(Error::from_reason(format!(
                "prism_hadamard: unsupported axis '{}'; expected '{EXPECTED_AXIS}'",
                self.axis
            )));
        }
        if self.sign_mode != EXPECTED_SIGN_MODE {
            return Err(Error::from_reason(format!(
                "prism_hadamard: unsupported sign_mode '{}'; expected '{EXPECTED_SIGN_MODE}'",
                self.sign_mode
            )));
        }
        if !self.gdn_v_grouped {
            return Err(Error::from_reason(
                "prism_hadamard: gdn_v_grouped must be true; the ungrouped layout is not supported",
            ));
        }
        if self.weight_names.is_empty() {
            return Err(Error::from_reason(
                "prism_hadamard: weight_names must not be empty",
            ));
        }
        if self.inverse_weight_names.len() != 1
            || self.inverse_weight_names[0] != EMBEDDING_WEIGHT_NAME
        {
            return Err(Error::from_reason(format!(
                "prism_hadamard: inverse_weight_names must be exactly ['{EMBEDDING_WEIGHT_NAME}'], got {:?}",
                self.inverse_weight_names
            )));
        }
        let mut seen = HashSet::new();
        for name in self.weight_names.iter().chain(&self.inverse_weight_names) {
            if !seen.insert(name.as_str()) {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: duplicate or overlapping weight name '{name}'"
                )));
            }
        }
        for name in &self.weight_names {
            weight_name_layer(name)?;
        }
        let mut widths = HashSet::new();
        let mut total: i64 = 0;
        for &width in &self.sign_widths {
            if width <= 0 {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: sign width {width} must be positive"
                )));
            }
            if width % self.block_size != 0 {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: sign width {width} is not divisible by block_size {}",
                    self.block_size
                )));
            }
            if !widths.insert(width) {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: duplicate sign width {width}"
                )));
            }
            total = total
                .checked_add(i64::from(width))
                .ok_or_else(|| Error::from_reason("prism_hadamard: sign widths overflow"))?;
        }
        let declared = i64::try_from(self.sign_values.len()).map_err(|_| {
            Error::from_reason("prism_hadamard: sign_values length is out of range")
        })?;
        if total != declared {
            return Err(Error::from_reason(format!(
                "prism_hadamard: sign widths sum to {total} but sign_values has {declared} entries"
            )));
        }
        if let Some(&value) = self.sign_values.iter().find(|&&v| v != 1 && v != -1) {
            return Err(Error::from_reason(format!(
                "prism_hadamard: sign value {value} is invalid; only +/-1 is allowed"
            )));
        }
        Ok(())
    }

    fn shared_signs(
        &self,
        width: i64,
        label: &str,
        cache: &mut HashMap<i64, MxArray>,
        owned: &mut Vec<MxArray>,
    ) -> Result<MxArray> {
        if let Some(signs) = cache.get(&width) {
            return Ok(signs.clone());
        }
        let width_i32 = i32::try_from(width).map_err(|_| {
            Error::from_reason(format!(
                "prism_hadamard: '{label}' input width {width} is out of range"
            ))
        })?;
        let mut offset = 0usize;
        let mut found = None;
        for &w in &self.sign_widths {
            if w == width_i32 {
                found = Some(offset);
                break;
            }
            offset += w as usize;
        }
        let offset = found.ok_or_else(|| {
            Error::from_reason(format!(
                "prism_hadamard: '{label}' input width {width} matches no declared sign width"
            ))
        })?;
        let end = offset + width_i32 as usize;
        let values: Vec<f32> = self.sign_values[offset..end]
            .iter()
            .map(|&v| v as f32)
            .collect();
        let mut signs = MxArray::from_float32(&values, &[width])?;
        if crate::accelerator::cuda_ops_available()
            && let Some(dev_signs) = signs.ensure_cuda_device()?
        {
            signs = dev_signs;
        }
        cache.insert(width, signs.clone());
        owned.push(signs.clone());
        Ok(signs)
    }

    fn validated_transform(
        &self,
        name: &str,
        params: &HashMap<String, MxArray>,
        config: &Qwen3_5Config,
        default_quant: PerLayerQuant,
        overrides: &HashMap<String, PerLayerQuant>,
        sign_cache: &mut HashMap<i64, MxArray>,
        sign_arrays: &mut Vec<MxArray>,
    ) -> Result<HadamardTransform> {
        let prefix = name.strip_suffix(WEIGHT_SUFFIX).ok_or_else(|| {
            Error::from_reason(format!(
                "prism_hadamard: weight name '{name}' must end with '{WEIGHT_SUFFIX}'"
            ))
        })?;
        let weight = params.get(name).ok_or_else(|| {
            Error::from_reason(format!(
                "prism_hadamard: declared weight '{name}' is absent from the checkpoint"
            ))
        })?;
        if weight.dtype()? != DType::Uint32 {
            return Err(Error::from_reason(format!(
                "prism_hadamard: declared weight '{name}' is dense {:?}; rotated weights must be packed Uint32",
                weight.dtype()?
            )));
        }
        let w_shape = weight.shape()?.to_vec();
        if w_shape.len() != 2 {
            return Err(Error::from_reason(format!(
                "prism_hadamard: declared weight '{name}' must be 2-D, got {w_shape:?}"
            )));
        }
        if w_shape.iter().any(|&axis| axis <= 0) {
            return Err(Error::from_reason(format!(
                "prism_hadamard: declared weight '{name}' has a non-positive packed axis {w_shape:?}"
            )));
        }
        let n = w_shape[0];
        let k = w_shape[1].checked_mul(PQ2_CODES_PER_WORD).ok_or_else(|| {
            Error::from_reason(format!(
                "prism_hadamard: declared weight '{name}' packed width overflows i64"
            ))
        })?;
        if k % i64::from(PQ2_GROUP_SIZE) != 0 {
            return Err(Error::from_reason(format!(
                "prism_hadamard: declared weight '{name}' logical width {k} is not a multiple of {PQ2_GROUP_SIZE}"
            )));
        }
        let (expected_n, expected_k) = expected_matrix_shape(prefix, config)?;
        if n != expected_n || k != expected_k {
            return Err(Error::from_reason(format!(
                "prism_hadamard: declared weight '{name}' has logical shape [{n}, {k}] but '{prefix}' requires [{expected_n}, {expected_k}]"
            )));
        }
        let groups = k / i64::from(PQ2_GROUP_SIZE);
        let plq = if prefix == "embedding" {
            overrides
                .get("embed_tokens")
                .copied()
                .unwrap_or(default_quant)
        } else {
            effective_plq_for(prefix, overrides, default_quant, None)
        };
        if plq.mode != PerLayerMode::Affine
            || plq.bits != PQ2_BITS
            || plq.group_size != PQ2_GROUP_SIZE
            || plq.input_amax.is_some()
        {
            return Err(Error::from_reason(format!(
                "prism_hadamard: '{prefix}' resolves to {}/{} {:?} (input_amax={:?}); rotated weights require affine {}/{}",
                plq.bits, plq.group_size, plq.mode, plq.input_amax, PQ2_BITS, PQ2_GROUP_SIZE
            )));
        }
        let scales = params.get(&format!("{prefix}.scales")).ok_or_else(|| {
            Error::from_reason(format!(
                "prism_hadamard: '{prefix}.scales' is missing for declared weight '{name}'"
            ))
        })?;
        let biases = params.get(&format!("{prefix}.biases")).ok_or_else(|| {
            Error::from_reason(format!(
                "prism_hadamard: '{prefix}.biases' is missing for declared weight '{name}'"
            ))
        })?;
        for (sidecar, label) in [(scales, "scales"), (biases, "biases")] {
            if sidecar.dtype()? != DType::Float16 {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: '{prefix}.{label}' must be Float16, got {:?}",
                    sidecar.dtype()?
                )));
            }
            let sidecar_shape = sidecar.shape()?.to_vec();
            if sidecar_shape != vec![n, groups] {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: '{prefix}.{label}' must have shape [{n}, {groups}], got {sidecar_shape:?}"
                )));
            }
        }
        if scales.has_nan_or_inf()? {
            return Err(Error::from_reason(format!(
                "prism_hadamard: '{prefix}.scales' contains non-finite values"
            )));
        }
        let sum = scales
            .astype(DType::Float32)?
            .add(&biases.astype(DType::Float32)?)?;
        let max_abs = sum.abs()?.max(None, None)?;
        max_abs.eval();
        if max_abs.item_at_float32(0)? != 0.0 {
            return Err(Error::from_reason(format!(
                "prism_hadamard: '{prefix}.biases' must equal -scales for a PQ2_0 group"
            )));
        }
        let signs = self.shared_signs(k, prefix, sign_cache, sign_arrays)?;
        let gdn_permutation = if prefix.ends_with(GDN_OUT_PROJ_SUFFIX) {
            let value_heads = config.linear_num_value_heads;
            let key_heads = config.linear_num_key_heads;
            let head_dim = config.linear_value_head_dim;
            if value_heads <= 0 || key_heads <= 0 || head_dim <= 0 || value_heads % key_heads != 0 {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: invalid GDN geometry value_heads={value_heads} key_heads={key_heads} value_head_dim={head_dim} for '{prefix}'"
                )));
            }
            if i64::from(value_heads) * i64::from(head_dim) != k {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: '{prefix}' input width {k} must equal value_heads*value_head_dim ({value_heads}*{head_dim})"
                )));
            }
            Some((value_heads / key_heads, key_heads, head_dim))
        } else {
            None
        };
        HadamardTransform::new(signs, self.block_size, gdn_permutation)
    }

    pub fn prepare(
        &self,
        params: &HashMap<String, MxArray>,
        config: &Qwen3_5Config,
        default_quant: PerLayerQuant,
        overrides: &HashMap<String, PerLayerQuant>,
    ) -> Result<PrismHadamardRuntime> {
        self.validate()?;
        if config.qwen35_gguf_gdn_layout.as_deref() != Some("tiled") {
            return Err(Error::from_reason(
                "prism_hadamard: requires qwen35_gguf_gdn_layout 'tiled'",
            ));
        }
        if config.tie_word_embeddings {
            return Err(Error::from_reason(
                "prism_hadamard: requires untied lm_head (tie_word_embeddings must be false)",
            ));
        }
        if config.n_mtp_layers > 0 {
            return Err(Error::from_reason(
                "prism_hadamard: MTP checkpoints are not supported",
            ));
        }
        let mut declared: HashSet<&str> = HashSet::new();
        for name in self.weight_names.iter().chain(&self.inverse_weight_names) {
            declared.insert(name.as_str());
            if !params.contains_key(name) {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: declared weight '{name}' is absent from the checkpoint"
                )));
            }
            if name.as_str() == EMBEDDING_WEIGHT_NAME {
                continue;
            }
            if let Some(layer) = weight_name_layer(name)?
                && layer >= config.num_layers
            {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: weight name '{name}' references layer {layer} but the model has {} layers",
                    config.num_layers
                )));
            }
        }
        for (key, value) in params {
            if key.ends_with(WEIGHT_SUFFIX)
                && value.dtype()? == DType::Uint32
                && !declared.contains(key.as_str())
            {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: packed weight '{key}' is not covered by the declared transform contract"
                )));
            }
        }
        let mut sign_cache: HashMap<i64, MxArray> = HashMap::new();
        let mut sign_arrays: Vec<MxArray> = Vec::new();
        let mut projections = HashMap::new();
        for name in &self.weight_names {
            let prefix = name.strip_suffix(WEIGHT_SUFFIX).ok_or_else(|| {
                Error::from_reason(format!(
                    "prism_hadamard: weight name '{name}' must end with '{WEIGHT_SUFFIX}'"
                ))
            })?;
            let transform = self.validated_transform(
                name,
                params,
                config,
                default_quant,
                overrides,
                &mut sign_cache,
                &mut sign_arrays,
            )?;
            projections.insert(prefix.to_string(), transform);
        }
        let embedding = self.validated_transform(
            EMBEDDING_WEIGHT_NAME,
            params,
            config,
            default_quant,
            overrides,
            &mut sign_cache,
            &mut sign_arrays,
        )?;
        Ok(PrismHadamardRuntime {
            projections,
            embedding,
            signs: sign_arrays,
        })
    }

    pub fn prepare_for_load(
        &self,
        params: &mut HashMap<String, MxArray>,
        config: &Qwen3_5Config,
        default_quant: PerLayerQuant,
        overrides: &HashMap<String, PerLayerQuant>,
        hoist_metadata: bool,
    ) -> Result<PrismHadamardRuntime> {
        let runtime = self.prepare(params, config, default_quant, overrides)?;
        if hoist_metadata {
            for prefix in runtime.projections.keys() {
                for suffix in ["scales", "biases"] {
                    let name = format!("{prefix}.{suffix}");
                    let metadata = params.get_mut(&name).ok_or_else(|| {
                        Error::from_reason(format!(
                            "prism_hadamard: validated metadata '{name}' disappeared during load"
                        ))
                    })?;
                    *metadata = metadata.astype(DType::Float32)?;
                    metadata.eval();
                }
            }
        }
        Ok(runtime)
    }
}

impl HadamardTransform {
    pub fn new(
        mut signs: MxArray,
        block_size: i32,
        gdn_permutation: Option<(i32, i32, i32)>,
    ) -> Result<Self> {
        if crate::accelerator::cuda_ops_available()
            && let Some(dev_signs) = signs.ensure_cuda_device()?
        {
            signs = dev_signs;
        }
        Ok(Self {
            signs,
            block_size,
            gdn_permutation,
        })
    }

    pub fn signs(&self) -> &MxArray {
        &self.signs
    }

    pub fn block_size(&self) -> i32 {
        self.block_size
    }

    pub fn dim(&self) -> Result<i64> {
        self.signs.shape_at(0)
    }

    pub fn is_compatible_with(&self, other: &Self) -> Result<bool> {
        if self.block_size() != other.block_size() || self.gdn_permutation != other.gdn_permutation
        {
            return Ok(false);
        }
        // Fast path: CLEF and Prism memoize one sign array per input width, so
        // equal-width projections share the exact same `MxArray` handle.
        if self.signs.as_raw_ptr() == other.signs.as_raw_ptr() {
            return Ok(true);
        }
        if self.dim()? != other.dim()? || self.signs.dtype()? != other.signs.dtype()? {
            return Ok(false);
        }
        let max_diff = self
            .signs
            .astype(DType::Float32)?
            .sub(&other.signs.astype(DType::Float32)?)?
            .abs()?
            .max(None, None)?;
        max_diff.eval();
        Ok(max_diff.item_at_float32(0)? == 0.0)
    }

    pub fn apply(&self, x: &MxArray, inverse: bool) -> Result<MxArray> {
        let shape = x.shape()?.to_vec();
        let dtype = x.dtype()?;
        if shape.is_empty() {
            return Err(Error::from_reason(
                "prism_hadamard: input must have at least one dimension",
            ));
        }
        let &last = shape.last().unwrap_or(&0);
        let sign_width = self.signs.shape_at(0)?;
        if last <= 0 || last != sign_width {
            return Err(Error::from_reason(format!(
                "prism_hadamard: input last dimension {last} must equal the sign width {sign_width}"
            )));
        }
        if last % i64::from(self.block_size) != 0 {
            return Err(Error::from_reason(format!(
                "prism_hadamard: input last dimension {last} is not divisible by block_size {}",
                self.block_size
            )));
        }
        match dtype {
            DType::Float32 | DType::Float16 | DType::BFloat16 => {}
            other => {
                return Err(Error::from_reason(format!(
                    "prism_hadamard: input dtype {other:?} must be floating-point"
                )));
            }
        }
        if inverse && self.gdn_permutation.is_some() {
            return Err(Error::from_reason(
                "prism_hadamard: inverse transform does not support a GDN permutation",
            ));
        }
        if share_hadamard_enabled()
            && let Some(cached) =
                HADAMARD_CACHE.with(|cache| cache.borrow().lookup(x, self, inverse))
        {
            return Ok(cached);
        }
        let mut y = x.astype(DType::Float32)?;
        if !inverse {
            if let Some((rep, nk, hd)) = self.gdn_permutation {
                y = y
                    .reshape(&[-1, i64::from(rep), i64::from(nk), i64::from(hd)])?
                    .transpose(Some(&[0, 2, 1, 3]))?
                    .reshape(&shape)?;
            }
            y = y.mul(&self.signs)?;
        }
        let blocked = y.reshape(&[-1, i64::from(self.block_size)])?;
        let handle = unsafe {
            mlx_sys::mlx_array_hadamard_transform(
                blocked.as_raw_ptr(),
                1.0 / (self.block_size as f32).sqrt(),
            )
        };
        y = MxArray::from_handle(handle, "prism_hadamard")?.reshape(&shape)?;
        if inverse {
            y = y.mul(&self.signs)?;
        }
        let result = y.astype(dtype)?;
        if share_hadamard_enabled() {
            HADAMARD_CACHE.with(|cache| cache.borrow_mut().store(x, self, inverse, &result));
        }
        Ok(result)
    }
}

impl PrismHadamardRuntime {
    pub fn projection(&self, prefix: &str) -> Option<HadamardTransform> {
        self.projections.get(prefix).cloned()
    }

    pub fn embedding(&self) -> HadamardTransform {
        self.embedding.clone()
    }

    pub fn arrays(&self) -> Vec<&MxArray> {
        self.signs.iter().collect()
    }

    pub fn nbytes(&self) -> u64 {
        self.signs.iter().fold(0u64, |total, signs| {
            total.saturating_add(signs.nbytes() as u64)
        })
    }
}

pub fn hoist_metadata_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MLX_BONSAI_HOIST_METADATA").as_deref() == Ok("1"))
}

fn share_hadamard_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MLX_BONSAI_SHARE_HADAMARD").as_deref() == Ok("1"))
}

type HadamardCacheKey = (usize, usize, i32, Option<(i32, i32, i32)>);

fn hadamard_cache_key(x: &MxArray, transform: &HadamardTransform) -> HadamardCacheKey {
    (
        x.as_raw_ptr() as usize,
        transform.signs.as_raw_ptr() as usize,
        transform.block_size,
        transform.gdn_permutation,
    )
}

pub struct HadamardCacheEntry {
    key: HadamardCacheKey,
    _input: MxArray,
    _signs: MxArray,
    result: MxArray,
}

#[derive(Default)]
pub struct HadamardCache {
    pub active: bool,
    pub last: Option<HadamardCacheEntry>,
}

impl HadamardCache {
    pub fn set_active(&mut self, active: bool) {
        self.last = None;
        self.active = active;
    }

    pub fn lookup(
        &self,
        x: &MxArray,
        transform: &HadamardTransform,
        inverse: bool,
    ) -> Option<MxArray> {
        if !self.active || inverse {
            return None;
        }
        let key = hadamard_cache_key(x, transform);
        self.last
            .as_ref()
            .filter(|entry| entry.key == key)
            .map(|entry| entry.result.clone())
    }

    pub fn store(
        &mut self,
        x: &MxArray,
        transform: &HadamardTransform,
        inverse: bool,
        result: &MxArray,
    ) {
        if self.active && !inverse {
            self.last = Some(HadamardCacheEntry {
                key: hadamard_cache_key(x, transform),
                _input: x.clone(),
                _signs: transform.signs.clone(),
                result: result.clone(),
            });
        }
    }
}

thread_local! {
    pub static HADAMARD_CACHE: std::cell::RefCell<HadamardCache> = std::cell::RefCell::new(HadamardCache::default());
}

pub struct HadamardDecodeScope(bool);

impl HadamardDecodeScope {
    pub fn enter(has_rotations: bool) -> Self {
        Self::with_enabled(has_rotations && share_hadamard_enabled())
    }

    pub fn with_enabled(enabled: bool) -> Self {
        if enabled {
            HADAMARD_CACHE.with(|cache| cache.borrow_mut().set_active(true));
        }
        Self(enabled)
    }
}

impl Drop for HadamardDecodeScope {
    fn drop(&mut self) {
        if self.0 {
            HADAMARD_CACHE.with(|cache| cache.borrow_mut().set_active(false));
        }
    }
}

#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub fn embedding_set_hadamard(
    embedding: &mut crate::nn::Embedding,
    transform: HadamardTransform,
) -> Result<()> {
    embedding.set_hadamard(transform)
}
