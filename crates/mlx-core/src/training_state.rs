//! Training state that lives on the model thread.
//!
//! When training is active, each model's Inner struct holds an `Option<ModelThreadTrainingState>`.
//! This stores optimizer state, gradient accumulation buffers, and cached generation results
//! (as MxArrays) that are reused between the generate and train phases of GRPO.

mod inner {
    use std::collections::HashMap;

    use napi::bindgen_prelude::*;

    use crate::array::MxArray;
    use crate::optimizers::AdamW;

    /// Training state owned by the model thread.
    ///
    /// Created when `InitTraining` command is received, destroyed when training ends.
    /// All MxArray state lives here — never crosses the thread boundary.
    pub struct ModelThreadTrainingState {
        // === Optimizer ===
        pub optimizer: Option<AdamW>,

        // === Gradient accumulation ===
        pub accumulated_gradients: Option<HashMap<String, MxArray>>,
        pub micro_step: i32,
        pub grad_accumulation_steps: i32,

        // === Step tracking ===
        pub step: i64,

        // === NaN tracking ===
        pub nan_gradient_count: u64,
        pub consecutive_nan_count: u32,

        // === Cached generation results (MxArrays reused by TrainStep) ===
        /// Prompt token arrays cached from GenerateForTraining, consumed by TrainStepGRPO.
        pub cached_prompt_tokens: Option<Vec<MxArray>>,
        /// Completion token arrays cached from GenerateForTraining.
        pub cached_completion_tokens: Option<Vec<MxArray>>,
        /// Completion logprob arrays cached from GenerateForTraining.
        pub cached_completion_logprobs: Option<Vec<MxArray>>,

        // === Config (copied from engine config on init) ===
        pub learning_rate: f64,
        pub gradient_clip_norm: Option<f64>,
        pub gradient_clip_value: Option<f64>,
        pub max_nan_gradients: i64,
        pub emergency_save_threshold: i32,
        pub verbose_nan_detection: bool,
        pub gradient_checkpointing: bool,
    }

    impl ModelThreadTrainingState {
        /// Create a new training state from engine configuration values.
        pub fn new(
            learning_rate: f64,
            grad_accumulation_steps: i32,
            gradient_clip_norm: Option<f64>,
            gradient_clip_value: Option<f64>,
            max_nan_gradients: i64,
            emergency_save_threshold: i32,
            verbose_nan_detection: bool,
            gradient_checkpointing: bool,
            optimizer: Option<AdamW>,
        ) -> Self {
            Self {
                optimizer,
                accumulated_gradients: None,
                micro_step: 0,
                grad_accumulation_steps,
                step: 0,
                nan_gradient_count: 0,
                consecutive_nan_count: 0,
                cached_prompt_tokens: None,
                cached_completion_tokens: None,
                cached_completion_logprobs: None,
                learning_rate,
                gradient_clip_norm,
                gradient_clip_value,
                max_nan_gradients,
                emergency_save_threshold,
                verbose_nan_detection,
                gradient_checkpointing,
            }
        }

        /// Clear cached generation results (called after training step consumes them).
        pub fn clear_generation_cache(&mut self) {
            self.cached_prompt_tokens = None;
            self.cached_completion_tokens = None;
            self.cached_completion_logprobs = None;
        }

        /// Serialize AdamW moment tensors + step to a SafeTensors file.
        ///
        /// Must run on the model thread — the MxArrays in optimizer state belong
        /// to the thread that created them.
        ///
        /// Format:
        /// - metadata.step: i64 as string
        /// - metadata.format: "adamw_optimizer_state"
        /// - tensor "{param}.m": first moment
        /// - tensor "{param}.v": second moment
        ///
        /// SGD (no optimizer) or empty state → no-op, returns Ok(()).
        pub fn save_optimizer_state_sync(&self, path: &str) -> Result<()> {
            let Some(opt) = self.optimizer.as_ref() else {
                return Ok(());
            };
            let step = opt.get_step();
            let keys = opt.get_state_keys();
            if keys.is_empty() {
                return Ok(());
            }
            let mut tensors: HashMap<String, MxArray> = HashMap::new();
            for key in &keys {
                if let Some(m) = opt.get_first_moment(key.clone()) {
                    tensors.insert(format!("{}.m", key), m);
                }
                if let Some(v) = opt.get_second_moment(key.clone()) {
                    tensors.insert(format!("{}.v", key), v);
                }
            }
            let metadata = serde_json::json!({
                "step": step.to_string(),
                "format": "adamw_optimizer_state",
            });
            crate::utils::safetensors::save_safetensors(path, &mut tensors, Some(metadata))
        }

        /// Restore AdamW moment tensors + step from a SafeTensors file.
        ///
        /// SGD (no optimizer) → no-op.
        ///
        /// Validation invariants (all fail loudly with actionable errors):
        /// 1. Metadata block must be present.
        /// 2. `format` metadata field must equal `"adamw_optimizer_state"`.
        /// 3. `step` metadata field must be present and parseable as i64.
        /// 4. Every tensor key must end in `.m` or `.v`.
        /// 5. Every param name must have both `.m` and `.v` tensors.
        /// 6. No tensor may contain NaN or Inf values.
        pub fn load_optimizer_state_sync(&mut self, path: &str) -> Result<()> {
            let Some(opt) = self.optimizer.as_mut() else {
                return Ok(());
            };

            let st_file = crate::utils::safetensors::SafeTensorsFile::load(path)?;

            // --- Invariant 1: metadata block required ---
            let metadata = st_file.metadata.as_ref().ok_or_else(|| {
            Error::from_reason(format!(
                "'{path}' is not a recognized AdamW optimizer state file: missing __metadata__ block"
            ))
        })?;

            // --- Invariant 2: `format` field required and must be "adamw_optimizer_state" ---
            let fmt = metadata.get("format").ok_or_else(|| {
                Error::from_reason(format!(
                    "'{path}': optimizer state file is missing required metadata field 'format'"
                ))
            })?;
            let fmt = fmt.as_str().ok_or_else(|| {
                Error::from_reason(format!(
                    "'{path}': metadata field 'format' must be a string, got {fmt}"
                ))
            })?;
            if fmt != "adamw_optimizer_state" {
                return Err(Error::from_reason(format!(
                    "'{path}': expected format=adamw_optimizer_state, got format={fmt}"
                )));
            }

            // --- Invariant 3: `step` field required and parseable as i64 ---
            let step_val = metadata.get("step").ok_or_else(|| {
                Error::from_reason(format!(
                    "'{path}': optimizer state file is missing required metadata field 'step'"
                ))
            })?;
            let step_str = step_val.as_str().ok_or_else(|| {
                Error::from_reason(format!(
                    "'{path}': metadata field 'step' must be a string, got {step_val}"
                ))
            })?;
            let step = step_str.parse::<i64>().map_err(|_| {
                Error::from_reason(format!(
                    "'{path}': metadata field 'step' is not a valid i64 integer: {step_str:?}"
                ))
            })?;

            // Load tensor data now that metadata is validated.
            let tensors = st_file.load_tensors(path)?;

            // --- Invariant 4: every tensor key must end in `.m` or `.v` and have a non-empty param name ---
            for tensor_key in tensors.keys() {
                let stripped = tensor_key
                    .strip_suffix(".m")
                    .or_else(|| tensor_key.strip_suffix(".v"));
                match stripped {
                    None => {
                        return Err(Error::from_reason(format!(
                            "'{path}': unexpected tensor key {tensor_key:?} — all keys must end in '.m' or '.v' (is this a model.safetensors file?)"
                        )));
                    }
                    Some("") => {
                        return Err(Error::from_reason(format!(
                            "'{path}': tensor key {tensor_key:?} has empty param name"
                        )));
                    }
                    Some(_) => {}
                }
            }

            // --- Invariant 5: every param must have both `.m` and `.v` ---
            let m_params: std::collections::HashSet<&str> = tensors
                .keys()
                .filter_map(|k| k.strip_suffix(".m"))
                .collect();
            let v_params: std::collections::HashSet<&str> = tensors
                .keys()
                .filter_map(|k| k.strip_suffix(".v"))
                .collect();

            let missing_v: Vec<&str> = m_params.difference(&v_params).copied().collect();
            if !missing_v.is_empty() {
                let mut keys = missing_v;
                keys.sort_unstable();
                return Err(Error::from_reason(format!(
                    "'{path}': params have '.m' but no '.v' moment: {}",
                    keys.join(", ")
                )));
            }

            let missing_m: Vec<&str> = v_params.difference(&m_params).copied().collect();
            if !missing_m.is_empty() {
                let mut keys = missing_m;
                keys.sort_unstable();
                return Err(Error::from_reason(format!(
                    "'{path}': params have '.v' but no '.m' moment: {}",
                    keys.join(", ")
                )));
            }

            // --- Invariant 6: no NaN/Inf in moment tensors (checked before mutating optimizer) ---
            for (tensor_key, array) in &tensors {
                if array.has_nan_or_inf()? {
                    return Err(Error::from_reason(format!(
                        "'{path}': tensor {tensor_key:?} contains NaN or Inf — checkpoint is corrupt"
                    )));
                }
            }

            // All invariants passed — now mutate optimizer state.
            opt.set_step(step);
            for (tensor_key, array) in &tensors {
                if let Some(param_name) = tensor_key.strip_suffix(".m") {
                    opt.set_first_moment(param_name.to_string(), array)?;
                } else if let Some(param_name) = tensor_key.strip_suffix(".v") {
                    opt.set_second_moment(param_name.to_string(), array)?;
                }
            }
            Ok(())
        }
    }
}

#[cfg(not(feature = "test-hooks"))]
pub(crate) use inner::ModelThreadTrainingState;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub use inner::ModelThreadTrainingState;
