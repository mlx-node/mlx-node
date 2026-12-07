use std::collections::BTreeMap;

use mlx_core::models::privacy_filter::config::{PrivacyFilterConfig, RopeParameters};

mod tests {
    use super::*;

    /// Build a minimal config wired up with the privacy-filter shipping
    /// shape — only the helpers under test need to be meaningful.
    fn dummy_config(layer_types: Option<Vec<String>>) -> PrivacyFilterConfig {
        PrivacyFilterConfig {
            model_type: "openai_privacy_filter".into(),
            hidden_size: 640,
            head_dim: 64,
            num_attention_heads: 14,
            num_key_value_heads: 2,
            num_hidden_layers: 8,
            num_local_experts: 128,
            num_experts_per_tok: 4,
            intermediate_size: 640,
            sliding_window: 128,
            attention_bias: true,
            rms_norm_eps: 1e-5,
            vocab_size: 200_064,
            max_position_embeddings: 4096,
            rope_parameters: RopeParameters {
                rope_type: "yarn".into(),
                rope_theta: 150000.0,
                factor: 32.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                original_max_position_embeddings: 4096,
                truncate: false,
                mscale: 1.0,
                mscale_all_dim: 0.0,
            },
            id2label: BTreeMap::new(),
            label2id: BTreeMap::new(),
            tie_word_embeddings: false,
            layer_types,
        }
    }

    /// Without an explicit override, layers must alternate starting from
    /// `sliding_attention` at idx 0 — matches both mlx-lm and HF
    /// transformers gpt-oss reference (see [`PrivacyFilterConfig::
    /// attention_type_for_layer`] for citations).
    #[test]
    fn default_layer_types_alternate_sliding_full() {
        let cfg = dummy_config(None);
        for idx in 0usize..8 {
            let expected = if idx.is_multiple_of(2) {
                "sliding_attention"
            } else {
                "full_attention"
            };
            assert_eq!(
                cfg.attention_type_for_layer(idx),
                expected,
                "layer {idx} should be {expected}"
            );
        }
    }

    /// An explicit `layer_types` array wins over the default alternation.
    #[test]
    fn explicit_layer_types_overrides_default() {
        let cfg = dummy_config(Some(vec!["full_attention".into(); 8]));
        for idx in 0..8 {
            assert_eq!(
                cfg.attention_type_for_layer(idx),
                "full_attention",
                "layer {idx} should be full_attention when overridden"
            );
        }
    }

    /// Sliding layers report `sliding_window`; full layers report a band
    /// large enough to admit every (q, k) pair for any plausible
    /// sequence length.
    #[test]
    fn band_for_full_attention_layer_is_unbounded() {
        let cfg = dummy_config(None);
        let band_sliding = cfg.band_for_layer(0);
        let band_full = cfg.band_for_layer(1);
        assert_eq!(band_sliding, 128);
        assert!(
            band_full > 100_000,
            "full-attention band should be effectively unbounded, got {band_full}"
        );
    }

    #[test]
    #[ignore = "requires .cache/models/privacy-filter/config.json — run with --ignored"]
    fn parses_real_config_json() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(".cache/models/privacy-filter/config.json");
        let json = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read config.json from {path:?}: {e}"));
        let cfg: PrivacyFilterConfig = serde_json::from_str(&json).expect("parse config.json");

        assert_eq!(cfg.model_type, "openai_privacy_filter");
        assert_eq!(cfg.hidden_size, 640);
        assert_eq!(cfg.head_dim, 64);
        assert_eq!(cfg.num_attention_heads, 14);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.num_hidden_layers, 8);
        assert_eq!(cfg.num_local_experts, 128);
        assert_eq!(cfg.num_experts_per_tok, 4);
        assert_eq!(cfg.intermediate_size, 640);
        assert_eq!(cfg.sliding_window, 128);
        assert!(cfg.attention_bias);
        assert_eq!(cfg.rope_parameters.rope_type, "yarn");
        assert_eq!(cfg.rope_parameters.factor, 32.0);
        assert_eq!(cfg.rope_parameters.original_max_position_embeddings, 4096);
        assert_eq!(cfg.rope_parameters.rope_theta, 150000.0);
        assert_eq!(cfg.id2label.len(), 33);
        assert_eq!(cfg.id2label.get("0").map(String::as_str), Some("O"));
        assert_eq!(
            cfg.id2label.get("13").map(String::as_str),
            Some("B-private_email")
        );
        assert_eq!(cfg.id2label.get("32").map(String::as_str), Some("S-secret"));
    }

    /// privacy-filter ships `factor=32` and no `mscale` / `mscale_all_dim`
    /// fields, so defaults (`1.0`, `0.0`) apply. Expected attention
    /// factor: `0.1 * 1.0 * ln(32) + 1 ≈ 1.3465735902`. The denominator
    /// `_get_mscale(32, 0.0) = 1.0`, so it has no effect.
    #[test]
    fn attention_factor_for_privacy_filter_defaults() {
        let params = RopeParameters {
            rope_type: "yarn".into(),
            rope_theta: 150000.0,
            factor: 32.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original_max_position_embeddings: 4096,
            truncate: false,
            mscale: 1.0,
            mscale_all_dim: 0.0,
        };
        let af = params.attention_factor();
        let expected = 0.1f32 * 1.0 * 32.0_f32.ln() + 1.0;
        assert!(
            (af - expected).abs() < 1e-6,
            "got {af}, expected {expected}"
        );
    }

    /// When the extrapolation factor is `1.0` (no YaRN scaling),
    /// `_get_mscale` short-circuits to `1.0` for both numerator and
    /// denominator, so the attention factor must be exactly `1.0`.
    #[test]
    fn attention_factor_returns_1_when_factor_is_1() {
        let params = RopeParameters {
            rope_type: "yarn".into(),
            rope_theta: 150000.0,
            factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            original_max_position_embeddings: 4096,
            truncate: false,
            mscale: 1.0,
            mscale_all_dim: 0.0,
        };
        assert!((params.attention_factor() - 1.0).abs() < 1e-7);
    }
}
