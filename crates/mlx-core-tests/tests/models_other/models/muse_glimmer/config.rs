mod tests {
    use std::path::Path;

    use mlx_core::models::muse_glimmer::config::fixtures::*;
    use mlx_core::models::muse_glimmer::config::*;
    use napi::bindgen_prelude::Result;

    fn parse(text: &str) -> Result<MuseGlimmerConfig> {
        MuseGlimmerConfig::from_json_str(&config_json(text))
    }

    /// The parser refused a float literal, so no guard of the config saw it.
    fn assert_refused_at_parse(what: &str, err: &str) {
        assert!(
            err.contains("invalid config.json: number out of range")
                && !err.contains("must be finite"),
            "{what} must be refused by the parser, got: {err}"
        );
    }

    #[test]
    fn parses_the_real_checkpoint_shape() {
        let cfg = parse(&text_config_json(52)).unwrap();
        let t = &cfg.text_config;
        assert_eq!(t.hidden_size, 6656);
        assert_eq!(t.intermediate_size, 19968);
        assert_eq!(t.num_hidden_layers, 52);
        assert_eq!(t.num_attention_heads, 32);
        assert_eq!(t.num_key_value_heads, 2);
        assert_eq!(t.head_dim, 128);
        assert_eq!(t.vocab_size, 202048);
        assert_eq!(t.sliding_window, 2048);
        assert_eq!(t.max_position_embeddings, 131072);
        assert_eq!(t.qk_scale_factor, 3.87);
        assert_eq!(t.final_logit_softcapping, 20.0);
        assert_eq!(cfg.image_token_id, 200092);
        assert_eq!(cfg.video_token_id, 200091);
        assert_eq!(cfg.out_hidden_size, 6144);
        assert_eq!(cfg.projector_hidden_size, 4096);
    }

    #[test]
    fn rejects_media_token_ids_outside_the_text_vocabulary() {
        for (field, original) in [("image_token_id", "200092"), ("video_token_id", "200091")] {
            for id in [202048, 202049] {
                let good = config_json(&text_config_json(52));
                let bad = good.replace(
                    &format!("\"{field}\":{original}"),
                    &format!("\"{field}\":{id}"),
                );
                assert_ne!(bad, good, "fixture edit missed {field}");
                let err = MuseGlimmerConfig::from_json_str(&bad)
                    .unwrap_err()
                    .to_string();
                assert!(
                    err.contains(field) && err.contains("vocab_size"),
                    "out-of-vocabulary {field}={id} was not refused by name: {err}"
                );
            }
        }
    }

    #[test]
    fn two_epsilons_are_distinct() {
        let t = parse(&text_config_json(52)).unwrap().text_config;
        assert_eq!(t.rms_norm_eps, 1e-5);
        assert_eq!(t.post_norm_eps, 1e-8);
        assert_ne!(
            t.rms_norm_eps, t.post_norm_eps,
            "the post norms use a different epsilon; collapsing them is a silent bug"
        );
    }

    #[test]
    fn full_attention_layers_are_exactly_every_fourth_counted_from_the_last() {
        let t = parse(&text_config_json(52)).unwrap().text_config;
        let full: Vec<usize> = (0..52)
            .filter(|&i| t.layer_kinds[i] == LayerKind::Full)
            .collect();
        assert_eq!(full, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]);
        assert_eq!(full.len(), 13);
        assert_eq!(
            t.layer_kinds
                .iter()
                .filter(|k| **k == LayerKind::Sliding)
                .count(),
            39
        );
    }

    #[test]
    fn nope_is_on_exactly_the_full_layers_and_returns_none() {
        let t = parse(&text_config_json(52)).unwrap().text_config;
        for i in 0..52 {
            match t.layer_kinds[i] {
                LayerKind::Full => assert_eq!(
                    t.rope_theta_for(i),
                    None,
                    "layer {i} is full_attention and must be NoPE — theta 0 means NO \
                     rotation applied, never an identity rotation"
                ),
                LayerKind::Sliding => {
                    assert_eq!(t.rope_theta_for(i), Some(500_000.0), "layer {i}")
                }
            }
        }
        assert_eq!(t.layer_rope_theta.iter().filter(|v| **v == 0.0).count(), 13);
    }

    #[test]
    fn rejects_a_layer_types_length_mismatch() {
        // 52 layers declared, 51 entries supplied.
        let bad = text_config_json(52).replace(
            "\"sliding_attention\",\"sliding_attention\",\"sliding_attention\",\"full_attention\"]",
            "\"sliding_attention\",\"sliding_attention\",\"full_attention\"]",
        );
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("layer_types"),
            "expected a layer_types arity error, got: {err}"
        );
    }

    #[test]
    fn rejects_a_nope_layer_that_is_not_full_attention() {
        // Flip layer 0 to theta 0 while leaving it sliding_attention.
        let bad = text_config_json(52).replacen("500000.0", "0", 1);
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("NoPE") || err.contains("full_attention"),
            "a theta-0 sliding layer must fail closed, got: {err}"
        );
    }

    /// The inverse of the test above, and the direction that fails OPEN if it is
    /// missing: a Full layer carrying a real theta loads fine, `rope_theta_for`
    /// returns `Some(500000.0)`, and the decoder rotates q/k on a layer the
    /// reference leaves unrotated — numerically valid, fluent, and wrong.
    #[test]
    fn rejects_a_full_attention_layer_that_is_not_nope() {
        // Give layer 3 (full_attention) the sliding layers' theta instead of 0.
        let bad = text_config_json(52).replacen(
            "500000.0,500000.0,500000.0,0,",
            "500000.0,500000.0,500000.0,500000.0,",
            1,
        );
        let err = parse(&bad).unwrap_err().to_string();
        // Pinned to wording unique to this direction. The other half's message
        // reads "layer {i} has layer_rope_theta 0 (NoPE) but layer_types says
        // …" and can never produce "is full_attention with", so this assert
        // cannot be satisfied by the theta-0-on-sliding error.
        assert!(
            err.contains("layer 3 is full_attention with layer_rope_theta 500000"),
            "a full_attention layer with a non-zero theta must fail closed, got: {err}"
        );
        assert!(
            err.contains("must be 0"),
            "the error must state the theta has to be 0, got: {err}"
        );
    }

    #[test]
    fn accepts_a_head_dim_that_is_not_hidden_size_over_heads() {
        // 32 * 128 = 4096 != 6656. head_dim is independent of hidden_size in this
        // architecture, so a "head_dim * heads == hidden_size" guard would be a
        // FALSE invariant that rejects the real checkpoint.
        let t = parse(&text_config_json(52)).unwrap().text_config;
        assert_eq!(t.head_dim, 128);
        assert_ne!(t.head_dim * t.num_attention_heads, t.hidden_size);
    }

    #[test]
    fn rejects_a_kv_head_count_that_does_not_divide_the_query_heads() {
        let bad = text_config_json(52)
            .replace("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 5");
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("num_key_value_heads"),
            "GQA requires heads % kv_heads == 0, got: {err}"
        );
    }

    #[test]
    fn effective_qk_scale_is_the_product_not_a_replacement() {
        let t = parse(&text_config_json(52)).unwrap().text_config;
        // 3.87 is applied to q ON TOP OF 1/sqrt(128). Treating 3.87 as the whole
        // scale is ~44x off; treating it as gemma's query_pre_attn_scalar
        // (scalar**-0.5) is ~7.6x off.
        let expected = 3.87f32 * (128f32).powf(-0.5);
        assert!(
            (t.effective_qk_scale() - expected).abs() < 1e-9,
            "got {}, expected {expected}",
            t.effective_qk_scale()
        );
        assert!(
            (expected - 0.342_062_9).abs() < 1e-6,
            "expected ~0.3420629, got {expected}"
        );
    }

    /// Every `#[serde(default)]` field's default equals the reference value, so
    /// no assertion on the real checkpoint can tell "read from the file" apart
    /// from "silently defaulted" — a misspelled serde name would be invisible.
    /// Feeding NON-default values is the only thing that pins the key strings.
    #[test]
    fn defaulted_fields_are_read_from_the_file_when_present() {
        let text = text_config_json(52)
            .replace("\"sliding_window\": 2048", "\"sliding_window\": 4096")
            .replace("\"post_norm_eps\": 1e-8", "\"post_norm_eps\": 2e-8")
            .replace("\"qk_scale_factor\": 3.87", "\"qk_scale_factor\": 1.5")
            .replace(
                "\"output_multiplier\": 0.19611613513818404",
                "\"output_multiplier\": 0.5",
            )
            .replace(
                "\"final_logit_softcapping\": 20.0",
                "\"final_logit_softcapping\": 30.0",
            )
            .replace(
                "\"tie_word_embeddings\": false",
                "\"tie_word_embeddings\": true",
            );
        let t = parse(&text).unwrap().text_config;
        assert_eq!(
            t.sliding_window, 4096,
            "sliding_window came from the default"
        );
        assert_eq!(t.post_norm_eps, 2e-8, "post_norm_eps came from the default");
        assert_eq!(
            t.qk_scale_factor, 1.5,
            "qk_scale_factor came from the default"
        );
        assert_eq!(
            t.output_multiplier, 0.5,
            "output_multiplier came from the default"
        );
        assert_eq!(
            t.final_logit_softcapping, 30.0,
            "final_logit_softcapping came from the default"
        );
        assert!(
            t.tie_word_embeddings,
            "tie_word_embeddings came from the default"
        );
    }

    #[test]
    fn documented_defaults_apply_when_the_fields_are_absent() {
        let t = parse(&minimal_text_config_json(52)).unwrap().text_config;
        assert_eq!(t.sliding_window, 2048);
        assert_eq!(t.post_norm_eps, 1e-8);
        assert_eq!(t.qk_scale_factor, 3.87);
        assert_eq!(t.output_multiplier, 0.196_116_13);
        assert_eq!(t.final_logit_softcapping, 20.0);
        assert!(!t.tie_word_embeddings);
        // The default must never be the *other* epsilon.
        assert_ne!(t.post_norm_eps, t.rms_norm_eps);
    }

    #[test]
    fn rejects_an_unrecognized_layer_type() {
        let bad =
            text_config_json(52).replacen("\"sliding_attention\"", "\"chunked_attention\"", 1);
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("chunked_attention"),
            "an unknown span must name itself, got: {err}"
        );
    }

    #[test]
    fn rejects_a_layer_rope_theta_length_mismatch() {
        // 52 layers declared, 51 thetas supplied. Drop the LAST theta (a NoPE 0)
        // so the surviving 51 still line up with the first 51 layer_types: the
        // arity error is then the only reachable one. Dropping an interior theta
        // shifts the tables and trips the NoPE guard instead, whose message also
        // contains the substring "layer_rope_theta" — that version of this test
        // passed even with the arity check deleted.
        let bad = text_config_json(52).replace(
            "500000.0,500000.0,500000.0,0]",
            "500000.0,500000.0,500000.0]",
        );
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("layer_rope_theta") && err.contains("entries but num_hidden_layers"),
            "expected a layer_rope_theta arity error, got: {err}"
        );
    }

    /// `max_position_embeddings` is the KV-cache seam's `max_model_len`: it caps
    /// sliding admission and IS the full group's admission bound (8192 blocks at
    /// block_size 16 for this checkpoint's 131072). There is no defensible
    /// default for a context length — inventing one silently mis-sizes every KV
    /// pool the model allocates — so the field is REQUIRED, and a missing key is
    /// a hard deserialize error rather than a resolved value. A
    /// `#[serde(default)]` here would be indistinguishable from "silently
    /// defaulted", the exact failure mode
    /// `defaulted_fields_are_read_from_the_file_when_present` exists to catch.
    #[test]
    fn requires_max_position_embeddings_with_no_default() {
        let bad = text_config_json(52).replace("\"max_position_embeddings\": 131072,", "");
        let err = parse(&bad).unwrap_err().to_string();
        // Pinned to serde's own wording, which only a genuinely required field
        // can produce. A `#[serde(default)]` mutation would instead surface the
        // `must be non-zero` guard below, whose message also names the field —
        // asserting on the field name alone would let that mutation live.
        assert!(
            err.contains("missing field `max_position_embeddings`"),
            "an absent context length must be a hard deserialize error, got: {err}"
        );
    }

    /// A 0 context length makes the seam's full-attention bound
    /// `div_ceil(0, block_size) == 0`: a full group that can admit no blocks at
    /// all. That is a startup failure with no useful message, or worse a pool
    /// sized to nothing, so refuse it here where the field has a name.
    #[test]
    fn rejects_a_zero_max_position_embeddings() {
        let bad = text_config_json(52).replace(
            "\"max_position_embeddings\": 131072",
            "\"max_position_embeddings\": 0",
        );
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("max_position_embeddings must be non-zero, got 0"),
            "a zero context length must fail closed and name the field and value, got: {err}"
        );
    }

    /// Same `u32` boundary as `sliding_window`: the seam takes `max_model_len` as
    /// a `u32`, so an out-of-range `usize` must be an error, not a truncation.
    #[test]
    fn rejects_a_max_position_embeddings_that_does_not_fit_a_u32() {
        let bad = text_config_json(52).replace(
            "\"max_position_embeddings\": 131072",
            "\"max_position_embeddings\": 5000000000",
        );
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("max_position_embeddings") && err.contains("5000000000"),
            "an out-of-u32 context length must fail closed and print the observed \
             value, got: {err}"
        );
    }

    /// `sliding_window` is the window of 39 of this decoder's 52 layers, and it
    /// leaves this module as the `AttentionKind::SlidingWindow` payload of every
    /// one of them. A 0 must not survive parsing: vLLM's disable sentinel is
    /// `sliding_window = None` (`vllm/config/model.py`, `disable_sliding_window`),
    /// and its truthiness checks read a literal 0 as "not a sliding layer", so a
    /// 0 reaching a spec would silently widen three quarters of the decoder to
    /// full attention. The seam's refusal is weaker than it looks:
    /// `KVCacheSpecError::InvalidSlidingWindow` is raised only inside
    /// `AttentionKind::sliding_window_max_admission_blocks`, so it fires at
    /// grouping time, without naming the config field — and not at all on the
    /// `KVCacheCoordinator::from_groups` path, which calls only
    /// `validate_layer_kv_cache_specs` and that function never inspects the
    /// window.
    #[test]
    fn rejects_a_zero_sliding_window() {
        let bad = text_config_json(52).replace("\"sliding_window\": 2048", "\"sliding_window\": 0");
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("sliding_window must be non-zero, got 0"),
            "a zero sliding_window must fail closed at config load and name the field \
             and the value, got: {err}"
        );
    }

    /// The window's bound is `i32::MAX`, not `u32::MAX`, and the boundary is
    /// walked rather than spot-checked because the dangerous band is exactly
    /// `[2^31, 2^32-1]` — every value there fits the `u32` the KV-cache seam
    /// stores and still arrives at a dispatch NEGATIVE, since both consumers take
    /// an `i32` (the kernel's `sliding_window` FFI argument and
    /// `create_causal_mask`'s `window_size`). Measured: 3_000_000_000 reaches
    /// `PagedWindowSlot::mask_window()` as -1_294_967_296, and a negative mask
    /// width keeps 0 of 96 cells, which the fused SDPA turns into the uniform
    /// mean of every V row — no NaN, no error, max|delta| 1.2485 against the
    /// windowed reference. Past `u32::MAX` the value truncates outright
    /// (5_000_000_000 -> 705_032_704), which the same check covers.
    ///
    /// `i32::MAX` itself must stay ACCEPTED. A window larger than the context is
    /// legal, and gemma4's "the window cannot bite" fast path decides by
    /// comparing the window against the context, which needs it representable
    /// first. So this test pins both directions.
    ///
    /// Mutations caught: reverting the guard to `u32::try_from` (2_147_483_648
    /// and 4_294_967_295 become `Ok`); tightening it below `i32::MAX`
    /// (2_147_483_647 stops parsing). Pinned to this guard's own "exceeds
    /// i32::MAX" wording, not merely to the token `sliding_window`, because the
    /// zero-window guard's message also contains that token and a loose assertion
    /// would survive deleting this one.
    #[test]
    fn bounds_the_sliding_window_at_i32_max_not_u32_max() {
        const ACCEPTED: [usize; 3] = [2048, 1 << 30, i32::MAX as usize];
        const REFUSED: [usize; 3] = [
            i32::MAX as usize + 1, // 2_147_483_648: fits a u32, arrives as i32::MIN
            u32::MAX as usize,     // 4_294_967_295: fits a u32, arrives as -1
            u32::MAX as usize + 1, // 4_294_967_296: does not even fit a u32
        ];

        for window in ACCEPTED {
            let json = text_config_json(52).replace(
                "\"sliding_window\": 2048",
                &format!("\"sliding_window\": {window}"),
            );
            let cfg = parse(&json).unwrap_or_else(|e| {
                panic!("sliding_window {window} is <= i32::MAX and must parse, got: {e}")
            });
            assert_eq!(cfg.text_config.sliding_window, window);
        }

        for window in REFUSED {
            let json = text_config_json(52).replace(
                "\"sliding_window\": 2048",
                &format!("\"sliding_window\": {window}"),
            );
            let err = parse(&json)
                .expect_err("a sliding_window past i32::MAX must fail closed at config load")
                .to_string();
            assert!(
                err.contains("exceeds i32::MAX") && err.contains(&window.to_string()),
                "the refusal must name the i32 bound and print the observed value \
                 {window}, got: {err}"
            );
        }
    }

    /// A literal negative window never reaches our code at all: `sliding_window`
    /// deserializes as `usize`, so serde refuses it before any guard runs.
    /// Recorded as a test rather than as a comment because it is the reason the
    /// guard above only has to check the UPPER bound — if the field's type ever
    /// widened to a signed one, this test goes red and the missing lower bound
    /// becomes visible instead of arriving at the kernel as a negative window.
    #[test]
    fn a_negative_sliding_window_is_refused_by_deserialization_before_any_guard() {
        let bad =
            text_config_json(52).replace("\"sliding_window\": 2048", "\"sliding_window\": -1");
        let err = parse(&bad)
            .expect_err("a negative sliding_window must not deserialize")
            .to_string();
        assert!(
            err.contains("-1"),
            "serde must reject the negative window and name it, got: {err}"
        );
    }

    #[test]
    fn rejects_a_zero_head_dim() {
        let bad = text_config_json(52).replace("\"head_dim\": 128", "\"head_dim\": 0");
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("head_dim"),
            "a zero head_dim would make effective_qk_scale infinite, got: {err}"
        );
    }

    /// A 0-layer decoder is the config-level shape that fails OPEN through every
    /// existing check: both per-layer arity checks pass against empty tables
    /// (0 == 0), the NoPE<->Full loop iterates nothing, and
    /// `compute_layer_kv_cache_specs` returns `Ok(vec![])`. The refusal that
    /// eventually fires blames GROUPING ("0 layers produced 0 full-attention
    /// group(s)") for a config field.
    ///
    /// Mutation caught: deleting the `layers == 0` guard. Note the assertion is
    /// pinned to this guard's own wording — a looser `contains("num_hidden_layers")`
    /// would stay green under the deletion, because the arity messages name the
    /// same field.
    #[test]
    fn rejects_a_zero_num_hidden_layers_because_empty_tables_agree_with_it() {
        let bad = text_config_json(0);
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("num_hidden_layers must be non-zero"),
            "a 0-layer decoder must be refused where the field has a name, got: {err}"
        );
    }

    /// `num_attention_heads: 0` is invisible to the GQA divisibility check —
    /// `0.is_multiple_of(1)` is `true` — and invisible to the KV seam, which
    /// builds its layout from `num_key_value_heads` and `head_dim` and never
    /// looks at the query heads. So it produces a perfectly valid cache for a
    /// decoder with no attention.
    ///
    /// Mutation caught: deleting the dedicated clause and relying on the
    /// divisibility check. The fixture uses `num_key_value_heads: 1` precisely so
    /// divisibility passes; with the checkpoint's 2 it would fail for the wrong
    /// reason and the mutation would survive.
    #[test]
    fn rejects_a_zero_num_attention_heads_that_divisibility_cannot_catch() {
        let bad = text_config_json(52)
            .replace("\"num_attention_heads\": 32", "\"num_attention_heads\": 0")
            .replace("\"num_key_value_heads\": 2", "\"num_key_value_heads\": 1");
        // Sanity: the mutation this test exists to catch would let this through.
        assert!(0usize.is_multiple_of(1usize));
        let err = parse(&bad).unwrap_err().to_string();
        assert!(
            err.contains("num_attention_heads must be non-zero"),
            "a 0 query-head count must be refused on its own clause, got: {err}"
        );
    }

    /// The three decoder dimensions that no other invariant reaches.
    ///
    /// `num_attention_heads` and `head_dim` have their own clauses, and the head
    /// tables catch a bad layer count -- but `hidden_size`, `intermediate_size`
    /// and `vocab_size` are checked by NOTHING today. In most families
    /// `head_dim * num_attention_heads == hidden_size` would catch a 0, and this
    /// family deliberately does NOT have that check (see the comment on the GQA
    /// clause: the real checkpoint is 32 x 128 = 4096 against a hidden_size of
    /// 6656), so the usual backstop is absent by design.
    ///
    /// Each one fails far from the config that carried it: a 0 `hidden_size` is a
    /// zero-width residual stream, a 0 `intermediate_size` is an FFN that
    /// projects to nothing, and a 0 `vocab_size` is an empty embedding and an
    /// empty logits table -- an invalid tensor construction or an unusable model,
    /// surfacing inside M1's decoder rather than at load.
    ///
    /// Mutation caught: deleting any one of the three clauses. Each field is
    /// asserted separately, so dropping one is a red test rather than a silent
    /// gap in a shared loop.
    #[test]
    fn rejects_a_zero_decoder_dimension_that_no_other_invariant_reaches() {
        for (field, original) in [
            ("hidden_size", "6656"),
            ("intermediate_size", "19968"),
            ("vocab_size", "202048"),
        ] {
            let bad = text_config_json(52).replace(
                &format!("\"{field}\": {original}"),
                &format!("\"{field}\": 0"),
            );
            assert!(
                bad.contains(&format!("\"{field}\": 0")),
                "fixture edit missed {field}; the test would pass for the wrong reason",
            );
            let err = parse(&bad).unwrap_err().to_string();
            assert!(
                err.contains(field) && err.contains("non-zero"),
                "a 0 {field} must be refused by name, got: {err}",
            );
        }
    }

    /// The two projector dimensions, which sit between the two sub-configs and
    /// are therefore reached by NEITHER validator. Both are top-level and both
    /// are required, so a 0 in either survives parsing today.
    ///
    /// The two zeros do not fail the same way. `projector_hidden_size: 0` makes
    /// fc1 emit a `[n_tokens, 0]` tensor and raises nothing at all;
    /// `out_hidden_size: 0` makes the fc1 matmul `[8, 6144] @ [0, 4096]` throw a
    /// C++ exception out of MLX across the FFI boundary, which Rust cannot catch
    /// — "fatal runtime error: Rust cannot catch foreign exceptions", SIGABRT,
    /// and nothing naming the config. A refusal here is strictly better than
    /// either.
    ///
    /// No negative case: both fields are `usize`, so serde already refuses a
    /// negative by name. And deliberately no `out_hidden_size ==
    /// vision_config.hidden_size * merge_size^2` check (1536 * 4 = 6144 here) —
    /// see the comment on the guard for why that stronger invariant is out of
    /// scope.
    ///
    /// Mutation caught: deleting either row of the guard's table. Each field is
    /// asserted by name.
    #[test]
    fn rejects_a_zero_projector_dimension_that_neither_sub_config_validator_reaches() {
        for (field, real) in [
            ("out_hidden_size", "6144"),
            ("projector_hidden_size", "4096"),
        ] {
            let good = config_json(&text_config_json(52));
            let needle = format!("\"{field}\":{real}");
            assert!(
                good.contains(&needle),
                "the fixture must spell {field} as {needle:?} for this substitution to bite"
            );
            let bad = good.replace(&needle, &format!("\"{field}\":0"));
            let err = MuseGlimmerConfig::from_json_str(&bad)
                .expect_err("a zero projector dimension must fail closed")
                .to_string();
            assert!(
                err.contains(&format!("{field} must be non-zero")),
                "the refusal must name the projector field, got: {err}"
            );
        }
    }

    /// Every f32 of the text config, none of which had any guard: the existing
    /// theta check partitions on zero-vs-nonzero and nothing else looks at a
    /// float at all.
    ///
    /// Three bad values per field. The guard refuses `-1.0` and `0` by name. The
    /// parser refuses `1e40`, which overflows an f32 — see
    /// `an_f32_overflowing_literal_is_refused_by_the_parser`.
    ///
    /// Mutation caught: dropping any single row of the guard's table (each field
    /// is asserted by name), dropping `<= 0.0` from it, and turning off
    /// serde_json's `float_roundtrip` (`1e40` then reaches the guard as `+inf`).
    /// Dropping `is_finite` is NOT caught: no literal reaches it here.
    #[test]
    fn rejects_a_non_finite_or_non_positive_float_in_the_text_config() {
        for (field, real) in [
            ("rms_norm_eps", "1e-5"),
            ("post_norm_eps", "1e-8"),
            ("qk_scale_factor", "3.87"),
            ("output_multiplier", "0.19611613513818404"),
            ("final_logit_softcapping", "20.0"),
        ] {
            // (JSON literal, how the guard prints it; None: the parser refuses it)
            for (literal, shown) in [("-1.0", Some("-1")), ("0", Some("0")), ("1e40", None)] {
                let good = text_config_json(52);
                let needle = format!("\"{field}\": {real}");
                assert!(
                    good.contains(&needle),
                    "the fixture must spell {field} as {needle:?} for this substitution \
                     to bite"
                );
                let bad = good.replace(&needle, &format!("\"{field}\": {literal}"));
                let err = parse(&bad)
                    .err()
                    .unwrap_or_else(|| {
                        panic!("{field} = {literal} must fail closed at config load")
                    })
                    .to_string();
                let Some(shown) = shown else {
                    assert_refused_at_parse(&format!("{field} = {literal}"), &err);
                    continue;
                };
                assert!(
                    err.contains(&format!(
                        "{field} must be finite and strictly positive, got {shown};"
                    )),
                    "{field} = {literal} must be refused by name and print the value the \
                     parser actually holds ({shown}), got: {err}"
                );
            }
        }
    }

    /// Who refuses a literal that overflows an f32, and why the guards test
    /// `is_finite` all the same.
    ///
    /// serde_json's `float_roundtrip` parses straight into the f32, so `1e40` is
    /// out of range for the field just as `1e400` is out of range for an f64. The
    /// parser is stricter only on that path: through a `serde_json::Value` the
    /// same literal is an ordinary f64 that becomes `+inf` when it is narrowed,
    /// silently, with the feature or without it.
    ///
    /// Measured harm of a `+inf` RoPE base: 16/1024 lanes zeroed on Metal, all
    /// NaN on CPU. For the epsilons it drives the normalized activation to zero.
    ///
    /// Mutation caught: turning off `float_roundtrip` — `1e40` then reaches the
    /// guard and the message is the guard's. The last assertion is the evidence
    /// for keeping `is_finite`: if it goes red, the parser covers both paths.
    #[test]
    fn an_f32_overflowing_literal_is_refused_by_the_parser() {
        for literal in ["1e40", "1e400"] {
            let bad = text_config_json(52).replace(
                "\"rms_norm_eps\": 1e-5",
                &format!("\"rms_norm_eps\": {literal}"),
            );
            assert!(bad.contains(literal), "the fixture must hold {literal}");
            let err = parse(&bad)
                .err()
                .unwrap_or_else(|| panic!("{literal} must fail closed at config load"))
                .to_string();
            assert_refused_at_parse(&format!("rms_norm_eps = {literal}"), &err);
        }

        let value: serde_json::Value = serde_json::from_str("1e40").unwrap();
        assert_eq!(
            serde_json::from_value::<f32>(value).unwrap(),
            f32::INFINITY,
            "a Value still narrows an overflowing literal to +inf in silence"
        );
    }

    /// The rotated half of `layer_rope_theta`, which the biconditional above it
    /// says nothing about: it partitions on zero-vs-nonzero only, so any non-zero
    /// value at all passes on a sliding layer.
    ///
    /// This is the field where the consequence was measured on real MLX, and it
    /// fails OPEN on the path that actually runs. With base -500000: the CPU
    /// kernel (`fast.cpp:463`, `exp(arange * log(base) / hd)`) gives 1024/1024
    /// NaN, but Metal (`rope.cpp:123`, `std::log2(base_)`) gives 0 NaN and
    /// 1024/1024 exact zeros — q and k come back all-zero and attention collapses
    /// to the plain causal mean of V (max|good - bad| = 1.5308 against the
    /// correct output; max|bad - causal_mean_of_V| = 1.19e-07). Finite,
    /// plausible, no error. MLX itself validates only `dims`, never the base.
    ///
    /// The parser refuses `1e40` before this clause sees it — see
    /// `an_f32_overflowing_literal_is_refused_by_the_parser`.
    ///
    /// Mutation caught: deleting the clause (`-500000.0` parses `Ok`). Pinned to this
    /// clause's own "must be finite and strictly positive" wording rather than to
    /// the token `layer_rope_theta`, which the two arity messages and both
    /// biconditional messages also contain.
    #[test]
    fn rejects_a_rope_theta_that_is_negative_or_infinite_on_a_rotated_layer() {
        // Layer 0 is sliding_attention, so it is a ROTATED layer and the
        // biconditional cannot fire on it — this clause is the only refusal.
        for (literal, shown) in [("-500000.0", Some("-500000")), ("1e40", None)] {
            let bad = text_config_json(52).replacen("500000.0", literal, 1);
            assert!(
                bad.contains(&format!("[{literal},500000.0")),
                "fixture edit missed layer 0's theta; the test would pass for the wrong \
                 reason"
            );
            let err = parse(&bad)
                .err()
                .unwrap_or_else(|| panic!("a theta of {literal} must fail closed"))
                .to_string();
            let Some(shown) = shown else {
                assert_refused_at_parse(&format!("a theta of {literal}"), &err);
                continue;
            };
            assert!(
                err.contains(&format!("layer 0 has layer_rope_theta {shown};"))
                    && err.contains("must be finite and strictly positive"),
                "a rotated layer's theta of {literal} must be refused by layer index and \
                 value, got: {err}"
            );
        }
    }

    /// `-0.0` is NoPE, and must stay accepted.
    ///
    /// IEEE 754 makes `-0.0 == 0.0` true, so a `-0.0` theta satisfies the
    /// NoPE<->Full biconditional and `rope_theta_for` correctly returns `None`
    /// for it. That is not a hole in the sign guard added alongside this test —
    /// it is the reason that guard is written `*theta != 0.0 && …` instead of
    /// `*theta <= 0.0`.
    ///
    /// Mutation caught: writing the theta guard as a bare `*theta <= 0.0`, or
    /// dropping the `!= 0.0` qualifier from it. Either turns a legitimate NoPE
    /// layer into a parse error, and this is the only test that would say so.
    #[test]
    fn a_negative_zero_rope_theta_on_a_full_layer_is_still_nope_and_still_accepted() {
        // Layer 3 is the first full_attention layer, so its theta is a NoPE 0.
        let json = text_config_json(52).replacen(
            "500000.0,500000.0,500000.0,0,",
            "500000.0,500000.0,500000.0,-0.0,",
            1,
        );
        assert!(
            json.contains("500000.0,-0.0,"),
            "fixture edit missed layer 3's theta; the test would pass for the wrong reason"
        );
        let t = parse(&json)
            .expect("-0.0 == 0.0 in IEEE 754, so a -0.0 theta is NoPE and must be accepted")
            .text_config;
        assert!(
            t.layer_rope_theta[3].is_sign_negative(),
            "the -0.0 must reach the resolved config as a NEGATIVE zero, otherwise this \
             test never exercised the sign at all"
        );
        assert_eq!(t.layer_kinds[3], LayerKind::Full);
        assert_eq!(
            t.rope_theta_for(3),
            None,
            "a -0.0 theta is NoPE exactly as a +0.0 theta is"
        );
    }

    /// The tower's only float, and the one field its usize table cannot reach.
    /// `layer_norm_eps` is the `eps` of `sqrt(var + eps)` in every LayerNorm of
    /// the tower: negative turns the activation NaN, `+inf` turns it to zero, and
    /// neither raises. Same class as the two text-side epsilons, checked in
    /// `validate` rather than in `from_json_str` for the reason that method
    /// exists — the type's fields are all `pub` with no private constructor, so
    /// the tower can re-check a config it did not parse.
    ///
    /// The parser refuses `1e40`, so the `+inf` case calls `validate` on a config
    /// that was not parsed, as the tower can.
    ///
    /// Mutation caught: deleting the clause from `validate`, or either half of it.
    /// Pinned to `vision_config.layer_norm_eps`, so the text-side guard cannot
    /// satisfy it.
    #[test]
    fn rejects_a_non_finite_or_non_positive_vision_layer_norm_eps() {
        let refusal = |shown: &str| {
            format!(
                "vision_config.layer_norm_eps must be finite and strictly positive, \
                 got {shown};"
            )
        };
        for (literal, shown) in [("-1.0", Some("-1")), ("0", Some("0")), ("1e40", None)] {
            let good = config_json(&text_config_json(52));
            assert!(
                good.contains("\"layer_norm_eps\":1e-5"),
                "the fixture must spell the tower's epsilon without a space after the colon"
            );
            let bad = good.replace(
                "\"layer_norm_eps\":1e-5",
                &format!("\"layer_norm_eps\":{literal}"),
            );
            let err = MuseGlimmerConfig::from_json_str(&bad)
                .err()
                .unwrap_or_else(|| panic!("a layer_norm_eps of {literal} must fail closed"))
                .to_string();
            let Some(shown) = shown else {
                assert_refused_at_parse(&format!("a layer_norm_eps of {literal}"), &err);
                continue;
            };
            assert!(
                err.contains(&refusal(shown)),
                "the tower's epsilon must be refused by name and value, got: {err}"
            );
        }

        let mut vision = parse(&text_config_json(52)).unwrap().vision_config;
        vision.layer_norm_eps = f32::INFINITY;
        let err = vision
            .validate()
            .expect_err("an infinite layer_norm_eps must fail closed")
            .to_string();
        assert!(
            err.contains(&refusal("inf")),
            "the tower's epsilon must be refused by name and value, got: {err}"
        );
    }

    /// The acceptance half of every guard above. A validator that refuses more
    /// than it should is worse than the gap it closed, and every clause added
    /// here sits on the path the REAL config takes, so the fixture has to keep
    /// parsing untouched — in both its forms, since the minimal one exercises the
    /// `#[serde(default)]` values instead of the file's.
    ///
    /// The on-disk file itself is covered by the gated
    /// `real_checkpoint_config_parses` below; this one runs everywhere.
    ///
    /// Mutation caught: any guard written with the comparison inverted, or with
    /// `>=` where `>` belongs — the checkpoint's own values would start failing
    /// and no other test in this module distinguishes "refuses correctly" from
    /// "refuses everything".
    #[test]
    fn the_unmodified_checkpoint_fixture_passes_every_finiteness_and_positivity_guard() {
        for (label, text) in [
            ("full", text_config_json(52)),
            (
                "minimal (every #[serde(default)] field omitted)",
                minimal_text_config_json(52),
            ),
        ] {
            let cfg = parse(&text)
                .unwrap_or_else(|e| panic!("the {label} checkpoint fixture must parse: {e}"));
            let t = &cfg.text_config;
            for (field, value) in [
                ("rms_norm_eps", t.rms_norm_eps),
                ("post_norm_eps", t.post_norm_eps),
                ("qk_scale_factor", t.qk_scale_factor),
                ("output_multiplier", t.output_multiplier),
                ("final_logit_softcapping", t.final_logit_softcapping),
                (
                    "vision_config.layer_norm_eps",
                    cfg.vision_config.layer_norm_eps,
                ),
            ] {
                assert!(
                    value.is_finite() && value > 0.0,
                    "{label}: {field} is {value}, which the new guard would refuse"
                );
            }
            assert_eq!(cfg.out_hidden_size, 6144);
            assert_eq!(cfg.projector_hidden_size, 4096);
            // The real theta distribution: 39 rotated layers at 500000.0 and 13
            // NoPE zeros. The sign/finiteness clause must leave both alone.
            assert_eq!(
                t.layer_rope_theta
                    .iter()
                    .filter(|v| **v == 500_000.0)
                    .count(),
                39,
                "{label}: the rotated layers must survive the theta guard"
            );
            assert_eq!(
                t.layer_rope_theta.iter().filter(|v| **v == 0.0).count(),
                13,
                "{label}: the NoPE layers must survive the theta guard"
            );
        }
    }

    /// The vision tower's geometry is validated, not merely deserialized. Every
    /// field here is a divisor or a dimension of the patch grid, so a 0 surfaces
    /// as a division by zero or an empty tensor inside M2's tower — far from the
    /// config that carried it.
    ///
    /// Mutation caught: deleting the `raw.vision_config.validate()?` call, or
    /// dropping any single field from `validate`'s table. Every field is
    /// exercised, so dropping one is a red test rather than a silent gap.
    #[test]
    fn rejects_a_zero_in_any_vision_tower_dimension() {
        for (key, real) in [
            ("hidden_size", "1536"),
            ("num_hidden_layers", "50"),
            ("intermediate_size", "8960"),
            ("num_attention_heads", "16"),
            ("patch_size", "14"),
            ("merge_size", "2"),
            ("patch_temporal", "2"),
            ("pos_emb_height", "32"),
            ("pos_emb_width", "32"),
        ] {
            let good = config_json(&text_config_json(52));
            let needle = format!("\"{key}\":{real}");
            assert!(
                good.contains(&needle),
                "the fixture must spell {key} as {needle:?} for this substitution to bite"
            );
            let bad = good.replace(&needle, &format!("\"{key}\":0"));
            let err = MuseGlimmerConfig::from_json_str(&bad)
                .expect_err("a zero vision dimension must fail closed")
                .to_string();
            assert!(
                err.contains(&format!("vision_config.{key} must be non-zero")),
                "the error must name the vision field, got: {err}"
            );
        }
    }

    /// The tower has no `head_dim` key, so its head dim IS
    /// `hidden_size / num_attention_heads` (1536 / 16 = 96). A non-dividing pair
    /// truncates or panics on reshape inside the tower. Deliberately a DIFFERENT
    /// rule from the text decoder, where `head_dim` is independent and
    /// `32 x 128 != 6656` on purpose — see
    /// `accepts_a_head_dim_that_is_not_hidden_size_over_heads`.
    ///
    /// Mutation caught: deleting the divisibility check, or copying the text
    /// decoder's deliberate absence of one into the tower.
    #[test]
    fn rejects_a_vision_head_count_that_does_not_divide_its_hidden_size() {
        let bad = config_json(&text_config_json(52))
            .replace("\"num_attention_heads\":16", "\"num_attention_heads\":7");
        let err = MuseGlimmerConfig::from_json_str(&bad)
            .expect_err("1536 / 7 is not an integer head dim")
            .to_string();
        assert!(
            err.contains("must divide") && err.contains("1536"),
            "the error must name the quotient it could not form, got: {err}"
        );
    }

    #[test]
    fn parses_1_5_dflash2_and_vision_optional_fields() {
        let mut root: serde_json::Value =
            serde_json::from_str(&config_json(&text_config_json(52))).unwrap();
        root["dflash_config"] = serde_json::json!({
            "num_hidden_layers": 5,
            "block_size": 16,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "mask_token_id": 200095,
            "is_causal": false,
            "conv_kernel_size": 4,
            "conv_group_size": 16,
            "selector_rank": 64,
            "selector_top_k": 8,
            "rope_layout": "half_split"
        });
        let vision = root["vision_config"].as_object_mut().unwrap();
        vision.insert("use_ij_pos_encoding".to_string(), serde_json::json!(true));
        vision.insert("video_compression_ratio".to_string(), serde_json::json!(2));
        vision.insert(
            "layer_types".to_string(),
            serde_json::json!(["full_attention"]),
        );
        vision.insert(
            "max_position_embeddings".to_string(),
            serde_json::json!(8192),
        );
        vision.insert(
            "rope_parameters".to_string(),
            serde_json::json!({"rope_theta": 10000.0}),
        );
        vision.insert(
            "hidden_act".to_string(),
            serde_json::json!("gelu_pytorch_tanh"),
        );

        let cfg = MuseGlimmerConfig::from_json_str(&root.to_string()).unwrap();
        let dflash = cfg.dflash_config.as_ref().expect("dflash_config parsed");
        assert!(dflash.is_dflash2());
        assert_eq!(dflash.conv_kernel_size, Some(4));
        assert_eq!(dflash.conv_group_size, Some(16));
        assert_eq!(dflash.selector_rank, Some(64));
        assert_eq!(dflash.selector_top_k, Some(8));
        assert_eq!(dflash.rope_layout.as_deref(), Some("half_split"));

        assert_eq!(cfg.vision_config.use_ij_pos_encoding, Some(true));
        assert_eq!(cfg.vision_config.video_compression_ratio, Some(2));
        assert_eq!(
            cfg.vision_config.layer_types.as_deref(),
            Some(&["full_attention".to_string()][..])
        );
        assert_eq!(cfg.vision_config.max_position_embeddings, Some(8192));
        assert!(cfg.vision_config.rope_parameters.is_some());
        assert_eq!(
            cfg.vision_config.hidden_act.as_deref(),
            Some("gelu_pytorch_tanh")
        );
    }

    #[test]
    fn rejects_invalid_1_5_dflash2_fields_and_distinguishes_legacy_dflash() {
        let base_dflash = serde_json::json!({
            "num_hidden_layers": 5,
            "block_size": 16,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "max_position_embeddings": 131072,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "mask_token_id": 200095,
            "is_causal": false
        });
        let mut legacy_root: serde_json::Value =
            serde_json::from_str(&config_json(&text_config_json(52))).unwrap();
        legacy_root["dflash_config"] = base_dflash.clone();
        let legacy_cfg = MuseGlimmerConfig::from_json_str(&legacy_root.to_string()).unwrap();
        assert!(
            !legacy_cfg.dflash_config.as_ref().unwrap().is_dflash2(),
            "legacy 1.0 dflash_config without 1.5 keys must not report is_dflash2"
        );

        for (field, value, expected_substr) in [
            ("conv_kernel_size", serde_json::json!(0), "must be non-zero"),
            ("conv_group_size", serde_json::json!(7), "must divide"),
            ("selector_rank", serde_json::json!(0), "must be non-zero"),
            ("selector_top_k", serde_json::json!(0), "must be non-zero"),
            ("rope_layout", serde_json::json!("bogus"), "rope_layout"),
        ] {
            let mut bad_root: serde_json::Value =
                serde_json::from_str(&config_json(&text_config_json(52))).unwrap();
            let mut df = base_dflash.clone();
            df[field] = value;
            bad_root["dflash_config"] = df;
            let err = MuseGlimmerConfig::from_json_str(&bad_root.to_string())
                .expect_err(&format!("dflash_config.{field} must fail validation"))
                .to_string();
            assert!(
                err.contains(expected_substr),
                "dflash_config.{field} error did not mention {expected_substr:?}: {err}"
            );
        }
    }

    // ── Real checkpoint (gated) ────────────────────────────────────────

    /// Every value in the tests above is a hand transcription of the reference
    /// config, so on their own they prove the parser self-consistent, not
    /// correct. This one parses the actual downloaded `config.json`, which is
    /// what pins the REQUIRED fields' serde names — a misspelling there is a
    /// hard deserialize error. For the `#[serde(default)]` fields it can only
    /// check key presence (see the loop below); their names are pinned by
    /// `defaulted_fields_are_read_from_the_file_when_present` instead.
    #[test]
    #[ignore = "requires the local Muse-Glimmer checkpoint; set MLX_TEST_MUSE_GLIMMER_MODEL_PATH and run with --ignored"]
    fn real_checkpoint_config_parses() {
        let Ok(dir) = std::env::var("MLX_TEST_MUSE_GLIMMER_MODEL_PATH") else {
            eprintln!("skipping: MLX_TEST_MUSE_GLIMMER_MODEL_PATH not set");
            return;
        };
        let cfg = MuseGlimmerConfig::from_path(Path::new(&dir))
            .expect("the real checkpoint's config.json must parse and validate");
        let t = &cfg.text_config;
        assert_eq!(t.num_hidden_layers, 52);
        assert_eq!(t.layer_kinds.len(), 52);
        let full: Vec<usize> = (0..t.num_hidden_layers)
            .filter(|&i| t.layer_kinds[i] == LayerKind::Full)
            .collect();
        assert_eq!(full, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]);
        assert_eq!(t.rms_norm_eps, 1e-5);
        assert_eq!(t.post_norm_eps, 1e-8);
        // The four values that determine every byte of the KV cache, read from
        // the real file rather than from the fixture. Without these, a
        // transcription slip (or a differently-shaped Muse-Glimmer revision)
        // would leave the fixture AND `kv_cache.rs`'s hard-coded layout
        // literals agreeing on a model nobody runs: they were transcribed from
        // the same reading of this file, so they cross-check each other and
        // nothing else. `head_dim` 64 would halve the cache, kv_heads 4 would
        // double it, and a 4096 window would move the sliding admission bound
        // from 161 blocks to 289 — in all three cases with zero failing tests.
        assert_eq!(t.head_dim, 128);
        assert_eq!(t.num_key_value_heads, 2);
        assert_eq!(t.num_attention_heads, 32);
        assert_eq!(t.sliding_window, 2048);
        // The seam's max_model_len: 131072 => 8192 full-attention blocks at
        // block_size 16.
        assert_eq!(t.max_position_embeddings, 131072);
        assert_eq!(cfg.image_token_id, 200092);

        // The defaulted fields' values coincide with their defaults, so the
        // asserts above cannot prove the file was read for them. What closes
        // the gap is: this checks the real file carries these exact keys, and
        // `defaulted_fields_are_read_from_the_file_when_present` checks the
        // parser reads these exact keys. Together they pin the whole set.
        let raw: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(Path::new(&dir).join("config.json")).unwrap(),
        )
        .unwrap();
        let file_text = raw
            .get("text_config")
            .and_then(serde_json::Value::as_object)
            .expect("text_config object");
        for key in [
            "sliding_window",
            "post_norm_eps",
            "qk_scale_factor",
            "output_multiplier",
            "final_logit_softcapping",
            "tie_word_embeddings",
        ] {
            assert!(
                file_text.contains_key(key),
                "the real config.json's text_config has no {key:?}; the parser's \
                 default would silently stand in for it"
            );
        }

        eprintln!(
            "real checkpoint OK: {} layers, {} full/NoPE, rms_norm_eps={:e}, post_norm_eps={:e}, \
             image_token_id={}, effective_qk_scale={}",
            t.num_hidden_layers,
            full.len(),
            t.rms_norm_eps,
            t.post_norm_eps,
            cfg.image_token_id,
            t.effective_qk_scale()
        );
    }
}
