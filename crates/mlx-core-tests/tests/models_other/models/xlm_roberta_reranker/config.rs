use mlx_core::models::xlm_roberta_reranker::config::{Options, Policy};

mod tests {
    use super::*;

    #[test]
    fn explicit_document_limit_respects_effective_context() {
        assert_eq!(
            Policy::resolve(Options::default(), 64)
                .unwrap()
                .max_document_tokens,
            8192
        );
        assert_eq!(
            Policy::resolve(
                Options {
                    max_document_tokens: Some(64),
                    ..Default::default()
                },
                64
            )
            .unwrap()
            .max_document_tokens,
            64
        );
        assert!(
            Policy::resolve(
                Options {
                    max_document_tokens: Some(65),
                    ..Default::default()
                },
                64
            )
            .is_err()
        );
    }

    #[test]
    fn policy_rejects_conflicting_or_foreign_fields() {
        assert!(
            serde_json::from_value::<Options>(serde_json::json!({"maxBlockTokens":100})).is_err()
        );
        assert!(
            Policy::resolve(
                Options {
                    max_pair_tokens: Some(8193),
                    ..Default::default()
                },
                8192
            )
            .is_err()
        );
        assert!(
            Policy::resolve(
                Options {
                    max_pair_tokens: Some(512),
                    ..Default::default()
                },
                8192
            )
            .is_err()
        );
        assert!(
            Policy::resolve(
                Options {
                    max_batch_tokens: Some(512),
                    ..Default::default()
                },
                8192
            )
            .is_err()
        );
        assert_eq!(
            Policy::resolve(Options::default(), 8192)
                .unwrap()
                .max_pair_tokens,
            8192
        );
    }
}
