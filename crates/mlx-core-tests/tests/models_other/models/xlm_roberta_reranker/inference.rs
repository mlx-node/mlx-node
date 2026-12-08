use std::path::Path;
use std::sync::atomic::AtomicBool;

use mlx_core::array::{self, DType};
use mlx_core::models::xlm_roberta_reranker::inference::{Model, batch_end, position_ids, sigmoid};
use serde_json::{Value, json};

mod tests {
    use super::*;

    #[test]
    fn sigmoid_is_stable_and_rejects_nonfinite() {
        assert_eq!(sigmoid(0.0).unwrap(), 0.5);
        assert_eq!(sigmoid(f32::MAX).unwrap(), 1.0);
        assert_eq!(sigmoid(-f32::MAX).unwrap(), 0.0);
        assert!(sigmoid(20.0).unwrap() < 1.0);
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(sigmoid(x).is_err());
        }
        for i in -100..100 {
            assert!(sigmoid(i as f32).unwrap() <= sigmoid((i + 1) as f32).unwrap());
        }
    }

    #[test]
    fn literal_pad_only_affects_positions() {
        assert_eq!(position_ids(&[0, 52, 1, 2, 1], 1), [2, 3, 1, 4, 1]);
    }
}

mod golden_tests {
    use super::*;

    #[test]
    #[ignore = "requires pinned BGE checkpoint and independent reference artifacts; set MLX_BGE_GOLDEN_MODEL and MLX_BGE_GOLDEN_REFERENCE"]
    fn golden_checkpoint_logits() {
        let path = std::env::var("MLX_BGE_GOLDEN_MODEL").expect("model path");
        let reference = std::env::var("MLX_BGE_GOLDEN_REFERENCE").expect("reference JSON");
        let reference: Value =
            serde_json::from_str(&std::fs::read_to_string(reference).unwrap()).unwrap();
        let cases_path = std::env::var("MLX_BGE_GOLDEN_CASES").ok();
        let cases_text = cases_path
            .map(|p| std::fs::read_to_string(p).unwrap())
            .unwrap_or_else(|| {
                include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../fixtures/rerank/bge/cases.json"
                ))
                .into()
            });
        let cases: Value = serde_json::from_str(&cases_text).unwrap();
        let manifest: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/rerank/bge/manifest.json"
        )))
        .unwrap();
        let threshold = &manifest["thresholds"][if reference["backend"] == "torch" {
            "fp32"
        } else {
            "sameCheckpoint"
        }];
        let cancelled = AtomicBool::new(false);
        assert_eq!(
            cases.as_array().unwrap().len(),
            reference["cases"].as_array().unwrap().len()
        );
        for (case, expected) in cases
            .as_array()
            .unwrap()
            .iter()
            .zip(reference["cases"].as_array().unwrap())
        {
            assert_eq!(case["name"], expected["name"]);
            let model = Model::load(
                Path::new(&path),
                serde_json::from_value(case.get("policy").cloned().unwrap_or(json!({}))).unwrap(),
            )
            .unwrap();
            let prepared = model
                .prepare_for_test(
                    case["query"].as_str().unwrap().into(),
                    serde_json::from_value(case["documents"].clone()).unwrap(),
                    None,
                    case["truncate"].as_bool().unwrap_or(false),
                    &cancelled,
                    &cancelled,
                )
                .unwrap();
            assert_eq!(
                json!(prepared.input_tokens),
                expected["usage"]["inputTokens"]
            );
            assert_eq!(
                json!(prepared.prompt_tokens),
                expected["usage"]["promptTokens"]
            );
            assert_eq!(json!(prepared.truncated_query), expected["truncatedQuery"]);
            assert_eq!(
                json!(prepared.truncated_documents),
                expected["truncatedDocumentIndices"]
            );
            let mut logits = Vec::new();
            let mut start = 0;
            let mut padded_tokens = 0;
            let mut stage_max = 0.0f64;
            while start < prepared.pairs.len() {
                let end = batch_end(&prepared.pairs, start, &model.policy);
                let pairs = &prepared.pairs[start..end];
                let mut stage = 0;
                let output = model
                    .forward_observed(pairs, &cancelled, &cancelled, |x| {
                        let cls = x
                            .slice(
                                &[0, 0, 0],
                                &[pairs.len() as i64, 1, model.config.hidden_size],
                            )?
                            .astype(DType::Float32)?
                            .to_float32()?;
                        for (i, row) in cls.chunks(model.config.hidden_size as usize).enumerate() {
                            for (v, e) in row.iter().zip(
                                expected["pairs"][start + i]["stages"][stage]
                                    .as_array()
                                    .unwrap(),
                            ) {
                                stage_max =
                                    stage_max.max((f64::from(*v) - e.as_f64().unwrap()).abs());
                            }
                        }
                        stage += 1;
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(stage, model.num_layers() + 1);
                for (i, pair) in pairs.iter().enumerate() {
                    let e = &expected["pairs"][start + i];
                    assert_eq!(json!(pair.index), e["index"]);
                    assert_eq!(json!(pair.encoding.get_ids()), e["tokens"]);
                    assert_eq!(json!(pair.encoding.get_attention_mask()), e["mask"]);
                    assert_eq!(json!(pair.encoding.get_type_ids()), e["types"]);
                    assert_eq!(
                        json!(position_ids(
                            pair.encoding.get_ids(),
                            model.config.pad_token_id
                        )),
                        e["positions"]
                    );
                }
                padded_tokens += pairs.len() * pairs[0].encoding.len();
                logits.extend(output);
                start = end;
            }
            assert_eq!(json!(padded_tokens), expected["paddedTokens"]);
            let expected = expected["pairs"].as_array().unwrap();
            let mut max_logit = 0.0f64;
            let mut sum_logit = 0.0;
            let mut max_score = 0.0f64;
            let mut sum_score = 0.0;
            for (i, &actual) in logits.iter().enumerate() {
                let error = (f64::from(actual) - expected[i]["logit"].as_f64().unwrap()).abs();
                max_logit = max_logit.max(error);
                sum_logit += error;
                let error =
                    (sigmoid(actual).unwrap() - expected[i]["score"].as_f64().unwrap()).abs();
                max_score = max_score.max(error);
                sum_score += error;
                for j in 0..i {
                    let margin = expected[i]["logit"].as_f64().unwrap()
                        - expected[j]["logit"].as_f64().unwrap();
                    if margin.abs() > 2.0 * threshold["logitMaxAbs"].as_f64().unwrap() {
                        assert_eq!(
                            margin.signum(),
                            (f64::from(actual) - f64::from(logits[j])).signum()
                        );
                    }
                }
            }
            let mean_logit = sum_logit / logits.len().max(1) as f64;
            let mean_score = sum_score / logits.len().max(1) as f64;
            println!(
                "{}",
                json!({"case":case["name"],"maxLogitError":max_logit,"meanLogitError":mean_logit,"maxScoreError":max_score,"meanScoreError":mean_score,"maxStageError":stage_max})
            );
            assert!(max_logit <= threshold["logitMaxAbs"].as_f64().unwrap());
            assert!(mean_logit <= threshold["logitMeanAbs"].as_f64().unwrap());
            assert!(max_score <= threshold["scoreMaxAbs"].as_f64().unwrap());
            assert!(mean_score <= threshold["scoreMeanAbs"].as_f64().unwrap());
        }
        array::synchronize();
    }
}
