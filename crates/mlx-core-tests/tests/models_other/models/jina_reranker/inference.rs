use std::path::Path;
use std::sync::atomic::AtomicBool;

use mlx_core::models::jina_reranker::config::{Options, Profile};
use mlx_core::models::jina_reranker::inference::{
    Model, RANKING_MARKERS, ResultItem, cosine, format_prompt, fuse, rank_order, sanitize_text,
};
use serde_json::{Value, json};

mod tests {
    use super::*;

    #[test]
    fn nested_markers_are_removed_at_every_boundary_without_changing_unicode() {
        for outer in RANKING_MARKERS {
            for inner in RANKING_MARKERS {
                for boundary in 0..=outer.len() {
                    let text = format!(
                        "你好🌍{}{}{}café",
                        &outer[..boundary],
                        inner,
                        &outer[boundary..]
                    );
                    assert_eq!(sanitize_text(&text), "你好🌍café");
                }
            }
        }
        let ordinary = "你好🌍 <passage>café</passage> <|embed_token| incomplete";
        assert_eq!(sanitize_text(ordinary), ordinary);
        assert_eq!(sanitize_text(""), "");
    }

    #[test]
    fn deeply_nested_markers_do_not_require_repeated_whole_input_scans() {
        let text = format!(
            "a{}<|score_token|>{}b",
            "<|embed".repeat(4096),
            "_token|>".repeat(4096)
        );
        assert_eq!(sanitize_text(&text), "ab");
    }

    #[test]
    fn equal_scores_including_signed_zero_keep_original_order() {
        let mut results = [
            ResultItem {
                index: 1,
                relevance_score: 0.0,
            },
            ResultItem {
                index: 2,
                relevance_score: -0.5,
            },
            ResultItem {
                index: 0,
                relevance_score: -0.0,
            },
            ResultItem {
                index: 3,
                relevance_score: 0.5,
            },
        ];
        results.sort_by(rank_order);
        assert_eq!(results.map(|r| r.index), [3, 0, 1, 2]);
    }

    #[test]
    fn fusion_preserves_unnormalized_queries() {
        let q = fuse(&[vec![2., 0.], vec![0., 1.]], &[1., 1.]).unwrap();
        assert_eq!(q, vec![1., 0.5]);
        assert!((cosine(&q, &[1., 0.]).unwrap() - 0.8944272).abs() < 1e-6);
        assert!(cosine(&[0., 0.], &[1., 0.]).is_err());
        assert!(fuse(&[vec![1.]], &[0.]).is_err());
    }

    #[test]
    fn profile_marker_counts_and_tail_differ() {
        let docs = vec!["document".to_string()];
        let a = format_prompt(Profile::V3, "query", &docs);
        let b = format_prompt(Profile::V35, "query", &docs);
        assert_eq!(a.matches("<|rerank_token|>").count(), 1);
        assert_eq!(b.matches("<|rerank_token|>").count(), 2);
        assert!(!a.contains("Please provide"));
        assert!(b.contains("Please provide"));
    }
}

mod golden_tests {
    use super::*;

    /// This opt-in check compares intermediate features, not just final ordering.
    #[test]
    #[ignore = "requires MLX_RERANK_GOLDEN_MODEL (checkpoint dir) and MLX_RERANK_GOLDEN_REFERENCE (reference JSON)"]
    fn golden_checkpoint_features() {
        let path = std::env::var("MLX_RERANK_GOLDEN_MODEL").expect("model directory");
        let reference = std::env::var("MLX_RERANK_GOLDEN_REFERENCE").expect("reference JSON");
        let cases: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../mlx-core/src/models/jina_reranker/golden_cases.json"
        )))
        .unwrap();
        let references: Value =
            serde_json::from_str(&std::fs::read_to_string(reference).unwrap()).unwrap();
        for (case, reference) in cases
            .as_array()
            .unwrap()
            .iter()
            .zip(references.as_array().unwrap())
        {
            let options: Options =
                serde_json::from_value(case.get("policy").cloned().unwrap_or(json!({}))).unwrap();
            let model = Model::load(Path::new(&path), options).unwrap();
            let (query, _, _) = model
                .text(
                    case["query"].as_str().unwrap(),
                    model.policy.max_query_tokens,
                    false,
                    "query",
                )
                .unwrap();
            let docs: Vec<_> = case["documents"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| {
                    model
                        .text(
                            d.as_str().unwrap(),
                            model.policy.max_document_tokens,
                            false,
                            "document",
                        )
                        .unwrap()
                        .0
                })
                .collect();
            let mut at = 0;
            for block in reference["blocks"].as_array().unwrap() {
                let count = block["documents"].as_array().unwrap().len();
                let actual = model.block(&query, &docs[at..at + count]).unwrap();
                at += count;
                assert_eq!(
                    json!(actual.tokens),
                    block["tokens"],
                    "token IDs: {}",
                    case["name"]
                );
                assert_eq!(json!(actual.positions), block["positions"]);
                assert_eq!(json!(actual.query_position), block["queryPosition"]);
                let (d, q) = model
                    .forward(&actual, &AtomicBool::new(false), &AtomicBool::new(false))
                    .unwrap();
                let weight = d
                    .iter()
                    .map(|v| (1.0 + cosine(&q, v).unwrap()) * 0.5)
                    .fold(0.0f32, f32::max);
                assert!(
                    (f64::from(weight) - block["weight"].as_f64().unwrap()).abs() <= 0.005,
                    "block fusion weight: {}",
                    case["name"]
                );
                let expected: Vec<Vec<f32>> =
                    serde_json::from_value(block["documents"].clone()).unwrap();
                let eq: Vec<f32> = serde_json::from_value(block["query"].clone()).unwrap();
                for (actual, expected) in d
                    .iter()
                    .chain(std::iter::once(&q))
                    .zip(expected.iter().chain(std::iter::once(&eq)))
                {
                    assert_eq!(actual.len(), expected.len());
                    let error = actual
                        .iter()
                        .zip(expected)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f32>()
                        .sqrt();
                    let norm = expected.iter().map(|v| v * v).sum::<f32>().sqrt();
                    assert!(
                        error / norm < 0.03,
                        "projected features diverged: {} relative L2 {}",
                        case["name"],
                        error / norm
                    );
                }
            }
        }
    }
}
