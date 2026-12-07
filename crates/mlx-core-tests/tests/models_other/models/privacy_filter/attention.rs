use mlx_core::array::{DType, MxArray};
use mlx_core::models::privacy_filter::attention::AttentionLayer;
use mlx_core::models::privacy_filter::persistence::load_from_directory;
use mlx_core::models::privacy_filter::yarn::compute_yarn_freqs;

mod tests {
    use super::*;

    fn checkpoint_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(".cache/models/privacy-filter")
    }

    /// Layer-0 forward against the real checkpoint. Verifies:
    /// 1. Output shape is `[B, T, hidden_size]`.
    /// 2. Every element is finite (no NaN / Inf escaping RoPE, banded attn,
    ///    or the bias-projected matmuls).
    #[test]
    #[ignore = "requires .cache/models/privacy-filter — run with --ignored"]
    fn forward_output_shape_and_finite() {
        let loaded = load_from_directory(&checkpoint_dir()).expect("load model");
        let freqs = compute_yarn_freqs(loaded.config.head_dim, &loaded.config.rope_parameters)
            .expect("yarn freqs");

        let layer = AttentionLayer {
            weights: &loaded.weights.layers[0].self_attn,
            config: &loaded.config,
            yarn_freqs: &freqs,
        };

        // Random hidden state in the weights' native dtype (bf16 for this
        // checkpoint) so the matmuls don't trip the f32-promotes-bf16
        // footgun.
        let hidden_dtype = loaded.weights.layers[0]
            .self_attn
            .q_proj
            .get_weight()
            .dtype()
            .unwrap();
        let hidden = MxArray::random_normal(
            &[1, 8, loaded.config.hidden_size as i64],
            0.0,
            1.0,
            Some(hidden_dtype),
        )
        .expect("random hidden");

        let band = loaded.config.band_for_layer(0);
        let seq_len = hidden.shape_at(1).expect("hidden seq_len");
        let band_mask = mlx_core::array::banded_attention::build_band_mask(seq_len, band)
            .expect("build_band_mask");
        let out = layer
            .forward(&hidden, &band_mask)
            .expect("attention forward");

        let shape = out.shape().unwrap().to_vec();
        assert_eq!(shape, vec![1, 8, loaded.config.hidden_size as i64]);

        // Finiteness check via GPU reduction (`has_nan_or_inf` already exists
        // in `array::ops`; transfers a single bool).
        // Promote to f32 first — bf16's slightly larger dynamic range
        // shouldn't be relied on for the finiteness check semantics.
        let out_f32 = out.astype(DType::Float32).unwrap();
        assert!(
            !out_f32.has_nan_or_inf().unwrap(),
            "AttentionLayer::forward produced NaN or Inf"
        );
    }

    /// Determinism: same input + same weights ⇒ same output across two
    /// calls. Guards against accidental RNG / cache reuse in any of the
    /// underlying ops.
    #[test]
    #[ignore = "requires .cache/models/privacy-filter — run with --ignored"]
    fn forward_deterministic() {
        let loaded = load_from_directory(&checkpoint_dir()).expect("load model");
        let freqs = compute_yarn_freqs(loaded.config.head_dim, &loaded.config.rope_parameters)
            .expect("yarn freqs");

        let layer = AttentionLayer {
            weights: &loaded.weights.layers[0].self_attn,
            config: &loaded.config,
            yarn_freqs: &freqs,
        };

        let hidden_dtype = loaded.weights.layers[0]
            .self_attn
            .q_proj
            .get_weight()
            .dtype()
            .unwrap();
        let hidden = MxArray::random_normal(
            &[1, 16, loaded.config.hidden_size as i64],
            0.0,
            1.0,
            Some(hidden_dtype),
        )
        .expect("random hidden");

        let band = loaded.config.band_for_layer(0);
        let seq_len = hidden.shape_at(1).expect("hidden seq_len");
        let band_mask = mlx_core::array::banded_attention::build_band_mask(seq_len, band)
            .expect("build_band_mask");
        let a = layer.forward(&hidden, &band_mask).expect("forward 1");
        let b = layer.forward(&hidden, &band_mask).expect("forward 2");

        let av = a.astype(DType::Float32).unwrap().to_float32().unwrap();
        let bv = b.astype(DType::Float32).unwrap().to_float32().unwrap();
        assert_eq!(av.len(), bv.len(), "output length mismatch");
        for (i, (x, y)) in av.iter().zip(bv.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "non-deterministic output at index {i}: {x} vs {y}"
            );
        }
    }
}
