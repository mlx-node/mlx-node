use mlx_core::array::{DType, MxArray};
use mlx_core::models::privacy_filter::experts::GptOssMlp;
use mlx_core::models::privacy_filter::persistence::load_from_directory;

mod tests {
    use super::*;

    fn checkpoint_dir() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(".cache/models/privacy-filter")
    }

    /// Layer-0 MoE forward against the real checkpoint. We deliberately
    /// keep this light — full numerical parity is C7's job. The two
    /// invariants we pin here are the ones most likely to break during
    /// refactors of the dispatch / split logic:
    ///
    /// 1. Output shape is `[B, T, hidden_size]`.
    /// 2. Output is finite (no NaN / Inf produced by clamp, sigmoid,
    ///    gather_mm, or the bias adds).
    #[test]
    #[ignore = "requires .cache/models/privacy-filter — run with --ignored"]
    fn forward_output_shape_and_finite() {
        let loaded = load_from_directory(&checkpoint_dir()).expect("load model");
        let mlp = GptOssMlp {
            weights: &loaded.weights.layers[0].mlp,
            config: &loaded.config,
        };

        // Generate hidden in the layer's native dtype (bf16) so the
        // matmuls don't trip the f32-promotes-bf16 footgun. We use the
        // gate_up_proj dtype rather than the LayerNorm one: bf16 vs
        // bf16 here, but the matmul is the one that actually cares.
        let hidden_dtype = loaded.weights.layers[0]
            .mlp
            .gate_up_proj
            .weight_ref()
            .dtype()
            .unwrap();
        let hidden = MxArray::random_normal(
            &[1, 8, loaded.config.hidden_size as i64],
            0.0,
            1.0,
            Some(hidden_dtype),
        )
        .expect("random hidden");

        let out = mlp.forward(&hidden).expect("mlp forward");
        let shape = out.shape().unwrap().to_vec();
        assert_eq!(shape, vec![1, 8, loaded.config.hidden_size as i64]);

        // Finiteness via the GPU-resident reduction (same idiom as the
        // attention test) — promotes to f32 only for the reduction.
        let out_f32 = out.astype(DType::Float32).unwrap();
        assert!(
            !out_f32.has_nan_or_inf().unwrap(),
            "GptOssMlp::forward produced NaN or Inf"
        );
    }
}
