use mlx_core::models::privacy_filter::persistence::{
    LoadedRouter, load_from_directory, validate_bioes_labels, validate_o_at_index_zero,
};
use mlx_core::models::quantized_linear::LinearProj;

mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn validate_o_at_index_zero_accepts_canonical_ordering() {
        let labels = s(&["O", "B-name", "I-name", "E-name", "S-name"]);
        assert!(validate_o_at_index_zero(&labels).is_ok());
    }

    #[test]
    fn validate_o_at_index_zero_rejects_o_at_nonzero_index() {
        // Same labels, but the background tag is at index 2 instead of 0 —
        // exactly the kind of community-fork checkpoint that would silently
        // mis-decode under the hardcoded `O_ID == 0` assumption in viterbi.rs.
        let labels = s(&["B-name", "I-name", "O", "E-name", "S-name"]);
        let err = validate_o_at_index_zero(&labels).expect_err("expected validation failure");
        let msg = err.reason.clone();
        assert!(
            msg.contains("\"O\" at index 0"),
            "unexpected error message: {msg}"
        );
        assert!(
            msg.contains("found at index 2"),
            "unexpected error message: {msg}"
        );
    }

    #[test]
    fn validate_o_at_index_zero_rejects_missing_o() {
        let labels = s(&["B-name", "I-name", "E-name", "S-name"]);
        let err = validate_o_at_index_zero(&labels).expect_err("expected validation failure");
        assert!(
            err.reason.contains("missing the required \"O\""),
            "unexpected error message: {}",
            err.reason
        );
    }

    #[test]
    fn validate_bioes_labels_accepts_canonical() {
        let labels = s(&["O", "B-PHONE", "I-PHONE", "E-PHONE", "S-EMAIL"]);
        assert!(validate_bioes_labels(&labels).is_ok());
    }

    #[test]
    fn validate_bioes_labels_rejects_unknown_prefix() {
        // `X-PHONE` has a non-BIOES prefix; the bare `garbage` token has no
        // `-class` suffix at all. Either form would panic in viterbi.rs.
        let labels = s(&["O", "B-PHONE", "X-PHONE"]);
        let err = validate_bioes_labels(&labels).expect_err("expected validation failure");
        assert!(
            err.reason.contains("index 2") && err.reason.contains("\"X-PHONE\""),
            "unexpected error message: {}",
            err.reason
        );

        let labels = s(&["O", "garbage"]);
        let err = validate_bioes_labels(&labels).expect_err("expected validation failure");
        assert!(
            err.reason.contains("index 1") && err.reason.contains("\"garbage\""),
            "unexpected error message: {}",
            err.reason
        );
    }

    #[test]
    fn validate_bioes_labels_rejects_missing_class() {
        // `B` has no `-` separator; `B-` has an empty class.
        let labels = s(&["O", "B"]);
        let err = validate_bioes_labels(&labels).expect_err("expected validation failure");
        assert!(
            err.reason.contains("index 1") && err.reason.contains("\"B\""),
            "unexpected error message: {}",
            err.reason
        );

        let labels = s(&["O", "B-PHONE", "B-"]);
        let err = validate_bioes_labels(&labels).expect_err("expected validation failure");
        assert!(
            err.reason.contains("index 2") && err.reason.contains("\"B-\""),
            "unexpected error message: {}",
            err.reason
        );
    }

    #[test]
    #[ignore = "requires .cache/models/privacy-filter — run with --ignored"]
    fn loads_real_checkpoint() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(".cache/models/privacy-filter");
        let loaded = load_from_directory(&path).expect("load");

        assert_eq!(loaded.config.num_hidden_layers, 8);
        assert_eq!(loaded.weights.layers.len(), 8);
        assert!(loaded.quantization.is_none());

        let l0 = &loaded.weights.layers[0];
        let q_shape: Vec<i64> = l0.self_attn.q_proj.get_weight().shape().unwrap().to_vec();
        assert_eq!(q_shape, vec![896, 640]);
        let sinks_shape: Vec<i64> = l0.self_attn.sinks.shape().unwrap().to_vec();
        assert_eq!(sinks_shape, vec![14]);
        let gate_up_shape: Vec<i64> = l0.mlp.gate_up_proj.weight_ref().shape().unwrap().to_vec();
        assert_eq!(gate_up_shape, vec![128, 640, 1280]);
        let down_shape: Vec<i64> = l0.mlp.down_proj.weight_ref().shape().unwrap().to_vec();
        assert_eq!(down_shape, vec![128, 640, 640]);

        let embed_shape: Vec<i64> = loaded.weights.embed_tokens.shape().unwrap().to_vec();
        assert_eq!(embed_shape, vec![200064, 640]);
        let score_shape: Vec<i64> = loaded.weights.score_weight.shape().unwrap().to_vec();
        assert_eq!(score_shape, vec![33, 640]);

        assert_eq!(loaded.label_strs.len(), 33);
        assert_eq!(loaded.label_strs[0], "O");
        assert_eq!(loaded.label_strs[13], "B-private_email");
        assert_eq!(loaded.label_strs[32], "S-secret");
    }

    #[test]
    #[ignore = "requires .cache/models/privacy-filter-mxfp8 — run with --ignored"]
    fn loads_quantized_mxfp8_checkpoint() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(".cache/models/privacy-filter-mxfp8");
        let loaded = load_from_directory(&path).expect("load mxfp8");
        let q = loaded.quantization.expect("quantization block present");
        assert_eq!(q.defaults.mode, "mxfp8");
        assert_eq!(q.defaults.bits, 8);
        assert_eq!(q.defaults.group_size, 32);

        let l0 = &loaded.weights.layers[0];
        // q_proj is quantized — packed weight shape `[896, 640/8*8 / pack]`.
        // For 8-bit mxfp8, pack factor is 4 (u32 / 8b = 4 elements/u32),
        // so the packed last-dim is 640 / 4 = 160.
        match &l0.self_attn.q_proj {
            LinearProj::Quantized(ql) => {
                assert_eq!(ql.bits(), 8);
                assert_eq!(ql.mode(), "mxfp8");
                let shape: Vec<i64> = ql.get_weight().shape().unwrap().to_vec();
                assert_eq!(shape, vec![896, 160]);
            }
            LinearProj::Standard(_) | LinearProj::SplashTiled64Q8(_) => {
                panic!("expected mxfp8 q_proj to be quantized")
            }
        }

        // Router stays bf16 in fp-mode checkpoints.
        match &l0.mlp.router {
            LoadedRouter::Plain(_) => {}
            LoadedRouter::Quantized { .. } => panic!("router should stay bf16 in mxfp8"),
        }
    }
}
