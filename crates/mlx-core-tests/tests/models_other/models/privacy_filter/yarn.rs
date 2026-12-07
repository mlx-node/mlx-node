use mlx_core::array::DType;
use mlx_core::models::privacy_filter::config::RopeParameters;
use mlx_core::models::privacy_filter::yarn::compute_yarn_freqs;

mod tests {
    use super::*;

    fn privacy_filter_params() -> RopeParameters {
        RopeParameters {
            rope_type: "yarn".into(),
            rope_theta: 150_000.0,
            factor: 32.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original_max_position_embeddings: 4096,
            truncate: false,
            mscale: 1.0,
            mscale_all_dim: 0.0,
        }
    }

    #[test]
    fn yarn_freqs_shape_and_dtype() {
        let params = privacy_filter_params();
        let freqs = compute_yarn_freqs(64, &params).unwrap();
        let shape = freqs.shape().unwrap().to_vec();
        assert_eq!(shape, vec![32]);
        assert_eq!(freqs.dtype().unwrap(), DType::Float32);
    }

    /// The highest-frequency entry (i=0) has `freq_extra[0] = theta^0 = 1`.
    /// `correction_dim(beta_fast=32) ≈ 8.09 → low = 8`, so for i=0 the ramp is
    /// clipped to 0 (i < low), `freq_mask = 1`, and the formula collapses to
    /// `freqs[0] = freq_extra[0] = 1.0` (no YaRN scaling applied to tight
    /// rotations).
    #[test]
    fn yarn_freqs_extreme_high_freq_not_scaled() {
        let params = privacy_filter_params();
        let freqs = compute_yarn_freqs(64, &params).unwrap();
        let v = freqs.to_float32().unwrap();
        assert!(
            (v[0] - 1.0).abs() < 1e-5,
            "high-freq entry should be unscaled: got {} expected ≈ 1.0",
            v[0]
        );
    }

    /// The lowest-frequency entry (i=31, head_dim=64) sits well past
    /// `high = ceil(correction_dim(beta_slow=1)) ≈ 18`, so `ramp = 1`,
    /// `freq_mask = 0`, and the formula collapses to
    /// `freqs[31] = freq_inter[31] = factor * freq_extra[31]`.
    ///
    /// For privacy-filter params:
    ///   freq_extra[31] = 150000^(62/64) ≈ 1.034e5
    ///   freqs[31]      = 32 * 1.034e5    ≈ 3.31e6
    ///
    /// This is the FULL YaRN scaling regime — low-frequency dims get their
    /// rotation period multiplied by `factor`, so they sweep `factor`× more
    /// of the unit circle when context length grows by `factor`×.
    #[test]
    fn yarn_freqs_extreme_low_freq_scaled_by_factor() {
        let params = privacy_filter_params();
        let freqs = compute_yarn_freqs(64, &params).unwrap();
        let v = freqs.to_float32().unwrap();
        let expected = 32.0_f32 * 150_000.0_f32.powf(62.0 / 64.0);
        assert!(
            (v[31] - expected).abs() / expected < 1e-3,
            "low-freq entry should be factor·freq_extra: got {} expected {}",
            v[31],
            expected
        );
    }

    /// Sanity: every freq is finite, strictly positive, and monotonically
    /// non-decreasing in i (because both `freq_extra` and `freq_inter` grow
    /// monotonically with i, and the interpolation between them is convex in
    /// `freq_mask`).
    #[test]
    fn yarn_freqs_monotonic_and_finite() {
        let params = privacy_filter_params();
        let freqs = compute_yarn_freqs(64, &params).unwrap();
        let v = freqs.to_float32().unwrap();
        let mut prev = 0.0f32;
        for (i, &f) in v.iter().enumerate() {
            assert!(f.is_finite(), "freqs[{i}] = {f} is not finite");
            assert!(f > 0.0, "freqs[{i}] = {f} must be positive");
            assert!(
                f >= prev - 1e-6,
                "freqs[{i}] = {f} broke monotonic non-decreasing (prev = {prev})"
            );
            prev = f;
        }
    }
}
