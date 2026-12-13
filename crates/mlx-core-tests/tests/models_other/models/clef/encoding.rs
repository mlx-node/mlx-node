use mlx_core::models::clef::encoding::{Request, encode, json};
use serde_json::Value;

mod tests {
    use super::*;

    #[test]
    fn ordering_rendering_and_truncation() {
        let char_tokens = |frags: &[String]| {
            Ok(frags
                .iter()
                .map(|s| s.chars().map(u32::from).collect())
                .collect::<Vec<Vec<u32>>>())
        };
        let request: Request = serde_json::from_str(r#"{"state":{"z":1e-7,"a":"你好"},"questions":{"10":{"type":"choice","criteria":{"z":null,"a":"yes"}},"2":{"type":"noul"}}}"#).unwrap();
        let encoded = encode(&request, char_tokens, 16384).unwrap();
        assert_eq!(encoded.questions[0].id, "10");
        assert_eq!(encoded.questions[1].id, "2");
        assert_eq!(encoded.questions[0].option_ids, ["a", "z"]);
        assert_eq!(json(&request.state), r#"{"a":"你好","z":1e-07}"#);
        let short = encode(&request, char_tokens, encoded.input_ids.len() - 3).unwrap();
        assert_eq!(short.input_ids.len(), encoded.input_ids.len() - 3);
        assert_eq!(short.questions[0].span.0, encoded.questions[0].span.0 - 3);
        assert!(encode(&request, char_tokens, 10).is_err());
    }

    #[test]
    fn duplicate_questions_and_media_fail_closed() {
        assert!(
            serde_json::from_str::<Request>(
                r#"{"state":"","questions":{"x":{"type":"noul"},"x":{"type":"noul"}}}"#
            )
            .is_err()
        );
        assert!(
            serde_json::from_str::<Request>(r#"{"state":"","questions":{},"images":[]}"#).is_err()
        );
    }
}

mod reference_tests {
    use super::*;

    #[test]
    fn bpe_fragments_match_cloudflare_reference_exactly() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../__test__/fixtures/clef");
        let tokenizer = tokenizers::Tokenizer::from_file(root.join("tokenizer.json")).unwrap();
        let fixtures: Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("encoding.json")).unwrap())
                .unwrap();
        for fixture in fixtures.as_array().unwrap() {
            let request: Request = serde_json::from_value(fixture["request"].clone()).unwrap();
            let actual = encode(
                &request,
                |frags| {
                    Ok(tokenizer
                        .encode_batch(frags.to_vec(), false)
                        .unwrap()
                        .iter()
                        .map(|e| e.get_ids().to_vec())
                        .collect())
                },
                fixture["max_length"].as_u64().unwrap() as usize,
            )
            .unwrap();
            let actual = serde_json::to_value(actual).unwrap();
            assert_eq!(actual["input_ids"], fixture["input_ids"]);
            assert_eq!(actual["questions"], fixture["questions"]);
        }
    }
}

#[test]
fn clef2_images_are_contiguous_and_never_truncated() {
    use mlx_core::models::clef::encoding::encode_with_images;
    let req: Request = serde_json::from_str(
        r#"{"state":"abc","images":["a","b"],"questions":{"q":{"type":"noul"}}}"#,
    )
    .unwrap();
    let tokenize = |frags: &[String]| {
        Ok(frags
            .iter()
            .map(|s| s.chars().map(u32::from).collect())
            .collect())
    };
    assert!(encode(&req, tokenize, 16384).is_err());
    let full = encode_with_images(&req, tokenize, 16384, &[1, 2]).unwrap();
    let run = [248053, 248056, 248054, 248053, 248056, 248056, 248054, 198];
    let start = full
        .input_ids
        .windows(run.len())
        .position(|w| w == run)
        .unwrap();
    assert_eq!(full.input_ids[start + run.len()], 97);
    let short = encode_with_images(&req, tokenize, full.input_ids.len() - 3, &[1, 2]).unwrap();
    assert_eq!(short.questions[0].span.0 + 3, full.questions[0].span.0);
    assert!(encode_with_images(&req, tokenize, full.input_ids.len() - 4, &[1, 2]).is_err());
}

#[test]
fn clef2_encode_with_images_rejects_count_mismatch_and_stray_image_pad() {
    use mlx_core::models::clef::encoding::encode_with_images;
    let req: Request = serde_json::from_str(
        r#"{"state":"hello <|image_pad|> world","images":["a","b"],"questions":{"q":{"type":"noul"}}}"#,
    )
    .unwrap();
    let tokenize_plain = |frags: &[String]| {
        Ok(frags
            .iter()
            .map(|s| s.chars().map(u32::from).collect())
            .collect())
    };
    let err = encode_with_images(&req, tokenize_plain, 16384, &[1]).unwrap_err();
    assert!(
        err.reason.contains("Invalid CLEF request:"),
        "expected invalid request error for image count mismatch, got: {}",
        err.reason
    );

    // Simulate a tokenizer that turned literal `<|image_pad|>` inside user text
    // into the reserved Qwen4 image placeholder ID (248056).
    let tokenize_with_stray_pad = |frags: &[String]| {
        Ok(frags
            .iter()
            .map(|s| {
                if s.contains("<|image_pad|>") {
                    vec![100, 248056, 101]
                } else {
                    s.chars().map(u32::from).collect()
                }
            })
            .collect())
    };
    let err = encode_with_images(&req, tokenize_with_stray_pad, 16384, &[1, 2]).unwrap_err();
    assert!(
        err.reason.contains("Invalid CLEF request:"),
        "expected invalid request error for stray image pad token, got: {}",
        err.reason
    );
}

#[test]
fn clef2_encode_with_images_budgeted_skips_state_when_fixed_exceeds_limit_and_enforces_budget() {
    use mlx_core::models::clef::encoding::{encode_with_images, encode_with_images_budgeted};

    let req: Request = serde_json::from_str(
        r#"{"state":"abcdefghij","images":["a"],"questions":{"q":{"type":"noul"}}}"#,
    )
    .unwrap();
    let tokenize = |frags: &[String]| {
        Ok(frags
            .iter()
            .map(|s| s.chars().map(u32::from).collect())
            .collect())
    };
    let full = encode_with_images(&req, tokenize, 16384, &[2]).unwrap();
    let fixed = full.input_ids.len() - 10; // "abcdefghij" is 10 chars

    // 1. When `fixed > max_length`, `tokenize_state` must NEVER be called.
    let mut state_called = false;
    let err = encode_with_images_budgeted(
        &req,
        tokenize,
        |_state, _budget| {
            state_called = true;
            Ok(Vec::new())
        },
        fixed - 1,
        &[2],
    )
    .unwrap_err();
    assert!(
        !state_called,
        "tokenize_state must not run when fixed > max_length"
    );
    assert!(
        err.reason
            .contains(&format!("schema requires {fixed} tokens before state")),
        "unexpected error: {}",
        err.reason
    );

    // 2. When `fixed == max_length`, `state_budget == 0`, state is skipped cleanly.
    let mut zero_budget_called = false;
    let zero = encode_with_images_budgeted(
        &req,
        tokenize,
        |_state, _budget| {
            zero_budget_called = true;
            Ok(Vec::new())
        },
        fixed,
        &[2],
    )
    .unwrap();
    assert!(!zero_budget_called);
    assert_eq!(zero.input_ids.len(), fixed);

    // 3. When `fixed < max_length`, `tokenize_state` receives exact `state_budget`
    //    and any excess tokens returned by `tokenize_state` are truncated.
    let mut seen_budget = None;
    let budgeted = encode_with_images_budgeted(
        &req,
        tokenize,
        |state, budget| {
            seen_budget = Some(budget);
            Ok(state.chars().map(u32::from).collect())
        },
        fixed + 4,
        &[2],
    )
    .unwrap();
    assert_eq!(seen_budget, Some(4));
    let expected = encode_with_images(&req, tokenize, fixed + 4, &[2]).unwrap();
    assert_eq!(budgeted.input_ids, expected.input_ids);
    assert_eq!(budgeted.questions[0].span, expected.questions[0].span);

    // 4. Stray reserved image pad token returned by `tokenize_state` is rejected.
    let err = encode_with_images_budgeted(
        &req,
        tokenize,
        |_state, _budget| Ok(vec![97, 248056, 98]),
        fixed + 4,
        &[2],
    )
    .unwrap_err();
    assert!(
        err.reason.contains("reserved image placeholder token"),
        "unexpected error: {}",
        err.reason
    );
}
