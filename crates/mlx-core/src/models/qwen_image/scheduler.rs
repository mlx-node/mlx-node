//! Flow-matching Euler discrete scheduler for Qwen-Image.
//!
//! Exact port of `diffusers.FlowMatchEulerDiscreteScheduler` together with
//! `QwenImagePipeline.calculate_shift`, supporting both the base 50-step
//! dynamic-shifting schedule (`shift_terminal = Some(0.02)`) and the
//! LightX2V Lightning 4-step schedule (`mu = ln(3)`, `shift_terminal = None`).

use napi::bindgen_prelude::*;

use crate::array::{DType, MxArray};

use super::config::FlowMatchSchedulerConfig;

/// Linearly interpolate the dynamic shift parameter `mu` from `image_seq_len`.
///
/// Exact match to `diffusers` `pipelines/qwenimage/pipeline_qwenimage.py::calculate_shift`.
pub fn calculate_shift(
    image_seq_len: usize,
    base_seq_len: usize,
    max_seq_len: usize,
    base_shift: f64,
    max_shift: f64,
) -> f64 {
    if base_shift == max_shift || max_seq_len == base_seq_len {
        return base_shift;
    }
    let m = (max_shift - base_shift) / (max_seq_len as f64 - base_seq_len as f64);
    let b = base_shift - m * (base_seq_len as f64);
    (image_seq_len as f64) * m + b
}

/// Flow-matching Euler discrete scheduler.
#[derive(Debug, Clone)]
pub struct FlowMatchEulerDiscreteScheduler {
    config: FlowMatchSchedulerConfig,
    /// Noise schedule sigmas of length `num_inference_steps + 1`, ending with `0.0`.
    sigmas: Vec<f64>,
    /// Timesteps `sigmas[..steps] * num_train_timesteps` of length `num_inference_steps`.
    timesteps: Vec<f64>,
}

impl FlowMatchEulerDiscreteScheduler {
    /// Create a new scheduler from its configuration.
    pub fn new(config: FlowMatchSchedulerConfig) -> Self {
        Self {
            config,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
        }
    }

    /// Borrow the scheduler configuration.
    pub fn config(&self) -> &FlowMatchSchedulerConfig {
        &self.config
    }

    /// Current sigma schedule (length `num_inference_steps + 1`, last entry is `0.0`).
    pub fn sigmas(&self) -> &[f64] {
        &self.sigmas
    }

    /// Current timestep schedule (length `num_inference_steps`).
    pub fn timesteps(&self) -> &[f64] {
        &self.timesteps
    }

    /// Compute the sigma and timestep schedule for `num_inference_steps` and `image_seq_len`.
    pub fn set_timesteps(&mut self, num_inference_steps: usize, image_seq_len: usize) {
        if num_inference_steps == 0 {
            self.sigmas.clear();
            self.timesteps.clear();
            return;
        }

        // 1. Raw linear grid from 1.0 down to 1.0 / steps (matching np.linspace(1.0, 1.0 / steps, steps)).
        let mut sigmas = Vec::with_capacity(num_inference_steps + 1);
        if num_inference_steps == 1 {
            sigmas.push(1.0);
        } else {
            let start = 1.0_f64;
            let end = 1.0_f64 / (num_inference_steps as f64);
            let denom = (num_inference_steps - 1) as f64;
            for i in 0..num_inference_steps {
                let frac = (i as f64) / denom;
                sigmas.push(start + (end - start) * frac);
            }
        }

        // 2. Dynamic shifting or static shift.
        if self.config.use_dynamic_shifting {
            let mu = calculate_shift(
                image_seq_len,
                self.config.base_image_seq_len,
                self.config.max_image_seq_len,
                self.config.base_shift,
                self.config.max_shift,
            );
            let use_linear = self.config.time_shift_type == "linear";
            let e_mu = mu.exp();
            for s in &mut sigmas {
                let t = *s;
                let inv_minus_one = (1.0 / t) - 1.0;
                *s = if use_linear {
                    mu / (mu + inv_minus_one)
                } else {
                    e_mu / (e_mu + inv_minus_one)
                };
            }
        } else if (self.config.shift - 1.0).abs() > f64::EPSILON {
            let shift = self.config.shift;
            for s in &mut sigmas {
                let t = *s;
                *s = (shift * t) / (1.0 + (shift - 1.0) * t);
            }
        }

        // 3. Optional terminal stretch so the final non-zero sigma lands on `shift_terminal`.
        if let Some(terminal) = self.config.shift_terminal
            && let Some(&last_sigma) = sigmas.last()
        {
            let last_one_minus_z = 1.0 - last_sigma;
            let denom = 1.0 - terminal;
            if denom.abs() > f64::EPSILON && last_one_minus_z.abs() > f64::EPSILON {
                let scale_factor = last_one_minus_z / denom;
                for s in &mut sigmas {
                    let one_minus_z = 1.0 - *s;
                    *s = 1.0 - (one_minus_z / scale_factor);
                }
            }
        }

        // 4. Timesteps = sigmas * num_train_timesteps (before appending terminal 0.0).
        let scale = self.config.num_train_timesteps as f64;
        self.timesteps = sigmas.iter().map(|&s| s * scale).collect();

        // 5. Append terminal 0.0 sigma so sigmas.len() == steps + 1.
        sigmas.push(0.0);
        self.sigmas = sigmas;
    }

    /// Perform one FP32 Euler denoising step:
    /// `prev_sample = sample + (sigmas[step_index + 1] - sigmas[step_index]) * model_output`.
    ///
    /// Intermediate arithmetic runs in `Float32` to avoid precision loss in BF16/F16,
    /// then casts back to `sample.dtype()`.
    pub fn step(
        &self,
        model_output: &MxArray,
        step_index: usize,
        sample: &MxArray,
    ) -> Result<MxArray> {
        if step_index + 1 >= self.sigmas.len() {
            return Err(Error::from_reason(format!(
                "FlowMatchEulerDiscreteScheduler::step: step_index {} out of range for {} sigmas (call set_timesteps first)",
                step_index,
                self.sigmas.len()
            )));
        }

        let orig_dtype = sample.dtype()?;
        let dt = self.sigmas[step_index + 1] - self.sigmas[step_index];

        let sample_f32 = if orig_dtype == DType::Float32 {
            sample.clone()
        } else {
            sample.astype(DType::Float32)?
        };
        let output_f32 = if model_output.dtype()? == DType::Float32 {
            model_output.clone()
        } else {
            model_output.astype(DType::Float32)?
        };

        let delta = output_f32.mul_scalar(dt)?;
        let prev_f32 = sample_f32.add(&delta)?;

        if orig_dtype == DType::Float32 {
            Ok(prev_f32)
        } else {
            prev_f32.astype(orig_dtype)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base_50_step_schedule() {
        let mut sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchSchedulerConfig::default());
        sched.set_timesteps(50, 4096);

        let sigmas = sched.sigmas();
        let timesteps = sched.timesteps();
        assert_eq!(sigmas.len(), 51);
        assert_eq!(timesteps.len(), 50);

        assert!((sigmas[0] - 1.0).abs() < 1e-12);
        assert!((sigmas[49] - 0.02).abs() < 1e-12);
        assert_eq!(sigmas[50], 0.0);

        assert!((timesteps[0] - 1000.0).abs() < 1e-9);
        assert!((timesteps[49] - 20.0).abs() < 1e-9);

        // Strictly monotonically decreasing from 1.0 to 0.0.
        for w in sigmas.windows(2) {
            assert!(
                w[0] > w[1],
                "sigmas must strictly decrease: {} <= {}",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn test_lightning_4_step_schedule() {
        let mut sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchSchedulerConfig::lightning());
        sched.set_timesteps(4, 4096);

        let sigmas = sched.sigmas();
        let timesteps = sched.timesteps();
        assert_eq!(sigmas.len(), 5);
        assert_eq!(timesteps.len(), 4);

        // Raw t = [1.0, 0.75, 0.5, 0.25], exp(ln(3)) = 3.0 -> sigma = 3 / (3 + 1/t - 1):
        //   t = 1.00 -> 3 / 3     = 1.0
        //   t = 0.75 -> 3 / 3.333 = 0.9
        //   t = 0.50 -> 3 / 4     = 0.75
        //   t = 0.25 -> 3 / 6     = 0.5
        let expected = [1.0, 0.9, 0.75, 0.5, 0.0];
        for (got, exp) in sigmas.iter().zip(expected.iter()) {
            assert!(
                (got - exp).abs() < 1e-12,
                "sigma mismatch: got {}, expected {}",
                got,
                exp
            );
        }
        for (got, exp) in timesteps.iter().zip(expected[..4].iter()) {
            assert!(
                (got - exp * 1000.0).abs() < 1e-9,
                "timestep mismatch: got {}, expected {}",
                got,
                exp * 1000.0
            );
        }
    }

    #[test]
    fn test_calculate_shift_constant_and_linear() {
        let ln3 = 3.0_f64.ln();
        assert_eq!(calculate_shift(4096, 256, 8192, ln3, ln3), ln3);

        let mu = calculate_shift(4096, 256, 8192, 0.5, 0.9);
        let expected = 0.5 + (0.9 - 0.5) * (4096.0 - 256.0) / (8192.0 - 256.0);
        assert!((mu - expected).abs() < 1e-12);
    }

    #[test]
    fn test_step_fp32_euler_accuracy() {
        let mut sched = FlowMatchEulerDiscreteScheduler::new(FlowMatchSchedulerConfig::lightning());
        sched.set_timesteps(4, 4096);
        // step 0: dt = sigmas[1] - sigmas[0] = 0.9 - 1.0 = -0.1
        let sample = MxArray::from_float32(&[1.0, -2.0, 3.5, 0.25], &[1, 4]).unwrap();
        let velocity = MxArray::from_float32(&[2.0, 4.0, -5.0, 1.0], &[1, 4]).unwrap();

        let next = sched.step(&velocity, 0, &sample).unwrap();
        assert_eq!(next.dtype().unwrap(), DType::Float32);
        let got = next.to_float32_vec().unwrap();
        let expected = [0.8_f32, -2.4, 4.0, 0.15];
        for (g, e) in got.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 1e-6, "got {}, expected {}", g, e);
        }

        // Also verify BF16 input preserves BF16 dtype.
        let sample_bf16 = sample.astype(DType::BFloat16).unwrap();
        let velocity_bf16 = velocity.astype(DType::BFloat16).unwrap();
        let next_bf16 = sched.step(&velocity_bf16, 0, &sample_bf16).unwrap();
        assert_eq!(next_bf16.dtype().unwrap(), DType::BFloat16);
        let got_bf16 = next_bf16
            .astype(DType::Float32)
            .unwrap()
            .to_float32_vec()
            .unwrap();
        for (g, e) in got_bf16.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 2e-2, "bf16 got {}, expected {}", g, e);
        }
    }
}
