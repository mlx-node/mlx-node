use std::collections::HashMap;
use std::path::Path;

use mlx_core::array::{DType, MxArray};
use mlx_core::models::clairic::head::{
    ClairicHead, ClairicHeadConfig, DATE_WIDTH, GROUP_CLASSES, MAX_SPAN, NUMBER_GROUPS,
    NUMBER_WIDTH, PredictionViews, TIME_WIDTH, TRIM_CLASSES, decoded_outputs_from_head,
};
use mlx_tokenizer::Tokenizer;

mod tests {
    use super::*;

    fn synthetic_config() -> ClairicHeadConfig {
        ClairicHeadConfig {
            hidden_size: 64,
            bins: 16,
            pointer_width: 16,
            readout: "lexical".to_string(),
            route_width: 32,
            route_layers: 2,
            route_heads: 4,
            slot_rank: 8,
            estimate_lexical: true,
            span_trim: true,
            loop_feedback: false,
            answer_slots: true,
            answer_slot_routing: true,
            number_groups: true,
            number_pointer: true,
        }
    }

    fn det_data(seed: u64, len: usize, scale: f32) -> Vec<f32> {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn synthetic_weights(cfg: &ClairicHeadConfig) -> HashMap<String, MxArray> {
        let shapes = ClairicHead::test_expected_shapes(cfg);
        let mut map = HashMap::with_capacity(shapes.len());
        for (i, (name, shape)) in shapes.into_iter().enumerate() {
            let numel: usize = shape.iter().map(|&d| d as usize).product();
            let numel = numel.max(1);
            let data = if name == "length_bias" {
                (0..numel)
                    .map(|j| -0.05 * (j as f32) + 0.000_123_4)
                    .collect()
            } else if name.ends_with(".weight") && shape.len() == 1 {
                det_data((i as u64) + 100, numel, 0.2)
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect()
            } else if name == "lexical_scale" {
                vec![std::f32::consts::LN_10, 2.0, 1.5]
            } else {
                det_data((i as u64) + 1, numel, 0.25)
            };
            let arr = MxArray::from_float32(&data, &shape).unwrap();
            map.insert(name, arr);
        }
        map
    }

    fn assert_all_finite(name: &str, arr: &MxArray) {
        let vals = arr.to_float32().unwrap();
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "{name} contained non-finite value"
        );
    }

    #[test]
    fn from_weights_validates_keys_shapes_and_config() {
        let cfg = synthetic_config();
        let weights = synthetic_weights(&cfg);
        let head = ClairicHead::from_weights(cfg.clone(), weights, 64, false).unwrap();
        assert!(head.nbytes() > 0);

        // Wrong hidden_size
        let err = ClairicHead::from_weights(cfg.clone(), synthetic_weights(&cfg), 128, false);
        assert!(err.is_err());

        // Missing required key
        let mut missing = synthetic_weights(&cfg);
        missing.remove("route_layers.1.norm2.bias");
        assert!(ClairicHead::from_weights(cfg.clone(), missing, 64, false).is_err());

        // Unexpected extra key
        let mut extra = synthetic_weights(&cfg);
        extra.insert(
            "unexpected_tensor".into(),
            MxArray::zeros(&[4], Some(DType::Float32)).unwrap(),
        );
        assert!(ClairicHead::from_weights(cfg.clone(), extra, 64, false).is_err());

        // Wrong shape
        let mut bad_shape = synthetic_weights(&cfg);
        bad_shape.insert(
            "length_bias".into(),
            MxArray::zeros(&[32], Some(DType::Float32)).unwrap(),
        );
        assert!(ClairicHead::from_weights(cfg.clone(), bad_shape, 64, false).is_err());

        // Unsupported config flag (loop_feedback = true)
        let mut bad_cfg = cfg.clone();
        bad_cfg.loop_feedback = true;
        assert!(ClairicHead::from_weights(bad_cfg, synthetic_weights(&cfg), 64, false).is_err());
    }

    #[test]
    fn round_bf16_preserves_length_bias_and_rounds_other_weights() {
        let cfg = synthetic_config();
        let mut weights = synthetic_weights(&cfg);
        // Set exact f32 values that change under bf16 rounding.
        let lb: Vec<f32> = (0..MAX_SPAN as usize)
            .map(|j| -0.05 * (j as f32) + 0.000_123_45)
            .collect();
        let tb = vec![-2.000_123_5_f32, -1.999_876_5_f32];
        weights.insert(
            "length_bias".into(),
            MxArray::from_float32(&lb, &[MAX_SPAN]).unwrap(),
        );
        weights.insert("tag_bias".into(), MxArray::from_float32(&tb, &[2]).unwrap());

        let head = ClairicHead::from_weights(cfg, weights, 64, true).unwrap();
        let got_lb: Vec<f32> = head
            .test_weight("length_bias")
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        assert_eq!(got_lb, lb, "length_bias must remain exact f32");

        let expected_tb: Vec<f32> = MxArray::from_float32(&tb, &[2])
            .unwrap()
            .astype(DType::BFloat16)
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        let got_tb: Vec<f32> = head
            .test_weight("tag_bias")
            .unwrap()
            .to_float32()
            .unwrap()
            .to_vec();
        assert_eq!(got_tb, expected_tb);
        assert_ne!(got_tb, tb, "tag_bias should be bf16-rounded");
    }

    #[test]
    fn forward_covers_all_eight_route_kinds_and_answer_slot_states() {
        let cfg = synthetic_config();
        let head =
            ClairicHead::from_weights(cfg.clone(), synthetic_weights(&cfg), 64, false).unwrap();

        let tokens = 30i64;
        let input_start = 4i64;
        let stop = 16i64;
        let span_tokens = stop - input_start; // 12
        let hidden = MxArray::from_float32(
            &det_data(42, (tokens * cfg.hidden_size) as usize, 0.5),
            &[tokens, cfg.hidden_size],
        )
        .unwrap();
        let memory = head.memory(&hidden, stop).unwrap();
        assert_eq!(
            memory.shape().unwrap().as_ref(),
            &[1, stop, cfg.route_width]
        );

        // 8 queries, one per route kind, plus 2 list-item rows with 3 slots each.
        let views = PredictionViews {
            query_positions: vec![16, 17, 18, 19, 20, 21, 22, 23],
            text_rows: vec![0],
            tags_rows: vec![1],
            number_rows: vec![2],
            date_rows: vec![3],
            time_rows: vec![4],
            estimate_rows: vec![5],
            number_list_rows: vec![6],
            date_list_rows: vec![7],
            number_list_items: vec![vec![24, 25, 26]],
            date_list_items: vec![vec![27, 28, 29]],
        };

        let out = head
            .forward(&hidden, input_start, stop, &views, &memory)
            .unwrap();
        assert_eq!(out.null.shape().unwrap().as_ref(), &[8]);
        assert_all_finite("null", &out.null);

        let trim = out.trim.as_ref().unwrap();
        assert_eq!(
            trim.shape().unwrap().as_ref(),
            &[span_tokens, 2, TRIM_CLASSES]
        );
        assert_all_finite("trim", trim);

        let text = out.text.as_ref().unwrap();
        assert_eq!(text.shape().unwrap().as_ref(), &[1, span_tokens, MAX_SPAN]);
        // In-bounds spans finite, out-of-bounds spans -inf
        let text_vals = text.to_float32().unwrap();
        assert!(text_vals[0].is_finite());
        assert!(text_vals[(span_tokens as usize - 1) * (MAX_SPAN as usize) + 1].is_infinite());

        let tags = out.tags.as_ref().unwrap();
        assert_eq!(tags.shape().unwrap().as_ref(), &[1, span_tokens, 3]);
        assert_all_finite("tags", tags);

        let number = out.number.as_ref().unwrap();
        assert_eq!(number.shape().unwrap().as_ref(), &[1, NUMBER_WIDTH]);
        assert_all_finite("number", number);

        let number_groups = out.number_groups.as_ref().unwrap();
        assert_eq!(
            number_groups.shape().unwrap().as_ref(),
            &[1, NUMBER_GROUPS, GROUP_CLASSES]
        );
        assert_all_finite("number_groups", number_groups);

        let number_copy = out.number_copy.as_ref().unwrap();
        assert_eq!(
            number_copy.shape().unwrap().as_ref(),
            &[1, span_tokens, MAX_SPAN]
        );

        let number_copy_gate = out.number_copy_gate.as_ref().unwrap();
        assert_eq!(number_copy_gate.shape().unwrap().as_ref(), &[1]);
        assert_all_finite("number_copy_gate", number_copy_gate);

        let date = out.date.as_ref().unwrap();
        assert_eq!(date.shape().unwrap().as_ref(), &[1, DATE_WIDTH]);
        assert_all_finite("date", date);

        let time = out.time.as_ref().unwrap();
        assert_eq!(time.shape().unwrap().as_ref(), &[1, TIME_WIDTH]);
        assert_all_finite("time", time);

        let est = out.estimate.as_ref().unwrap();
        assert_eq!(est.shape().unwrap().as_ref(), &[1, cfg.bins]);
        assert_all_finite("estimate", est);
        assert_eq!(
            out.estimate_offset
                .as_ref()
                .unwrap()
                .shape()
                .unwrap()
                .as_ref(),
            &[1, cfg.bins]
        );
        assert_eq!(
            out.estimate_overflow
                .as_ref()
                .unwrap()
                .shape()
                .unwrap()
                .as_ref(),
            &[1, 2]
        );
        assert_eq!(
            out.estimate_number_raw
                .as_ref()
                .unwrap()
                .shape()
                .unwrap()
                .as_ref(),
            &[1, NUMBER_WIDTH]
        );
        assert_eq!(
            out.estimate_number
                .as_ref()
                .unwrap()
                .shape()
                .unwrap()
                .as_ref(),
            &[1, NUMBER_WIDTH]
        );
        assert_eq!(
            out.estimate_gate
                .as_ref()
                .unwrap()
                .shape()
                .unwrap()
                .as_ref(),
            &[1]
        );
        assert_all_finite("estimate_number", out.estimate_number.as_ref().unwrap());
        assert_all_finite("estimate_gate", out.estimate_gate.as_ref().unwrap());

        assert_eq!(
            out.number_list.as_ref().unwrap().shape().unwrap().as_ref(),
            &[1, 3, NUMBER_WIDTH]
        );
        assert_eq!(
            out.number_list_end
                .as_ref()
                .unwrap()
                .shape()
                .unwrap()
                .as_ref(),
            &[1, 3]
        );
        assert_eq!(
            out.number_list_groups
                .as_ref()
                .unwrap()
                .shape()
                .unwrap()
                .as_ref(),
            &[1, 3, NUMBER_GROUPS, GROUP_CLASSES]
        );
        assert_eq!(
            out.date_list.as_ref().unwrap().shape().unwrap().as_ref(),
            &[1, 3, DATE_WIDTH]
        );
        assert_eq!(
            out.date_list_end
                .as_ref()
                .unwrap()
                .shape()
                .unwrap()
                .as_ref(),
            &[1, 3]
        );
        assert_all_finite("number_list", out.number_list.as_ref().unwrap());
        assert_all_finite("date_list", out.date_list.as_ref().unwrap());

        // answer_slot_states with variable valid lengths (testing padding mask + tail clamp)
        let states = head
            .answer_slot_states(
                &hidden,
                &[16, 17, 18],
                &[0, 1, 2],
                &[
                    vec![24, 25, 26, 27],
                    vec![25, 26, 27, 28],
                    vec![26, 27, 28, 29],
                ],
                &[2, 4, 1],
                stop,
                &memory,
            )
            .unwrap();
        assert_eq!(states.shape().unwrap().as_ref(), &[3, 4, cfg.hidden_size]);
        assert_all_finite("answer_slot_states", &states);
        // For row 0 (length = 2), slots 2 and 3 must equal slot 1 (clamped tail).
        let flat = states.to_float32().unwrap();
        let h = cfg.hidden_size as usize;
        let row0_slot1 = &flat[h..2 * h];
        let row0_slot2 = &flat[2 * h..3 * h];
        let row0_slot3 = &flat[3 * h..4 * h];
        assert_eq!(row0_slot1, row0_slot2);
        assert_eq!(row0_slot1, row0_slot3);
    }

    #[test]
    fn prepared_memory_matches_unprepared_bit_for_bit_and_pretransposes_2d_weights() {
        let cfg = synthetic_config();
        let head =
            ClairicHead::from_weights(cfg.clone(), synthetic_weights(&cfg), 64, false).unwrap();

        let assert_bits_eq = |label: &str, a: &MxArray, b: &MxArray| {
            assert_eq!(
                a.shape().unwrap().as_ref(),
                b.shape().unwrap().as_ref(),
                "{label} shape mismatch"
            );
            let av: Vec<u32> = a
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let bv: Vec<u32> = b
                .to_float32()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(av, bv, "{label} bit-level mismatch");
        };

        // Every 2D `.weight` tensor has a matching pre-transposed `{key}_t` entry in `derived`.
        let mut checked_2d = 0usize;
        for (key, weight) in head.test_weights() {
            if key.ends_with(".weight") && weight.ndim().unwrap() == 2 {
                let t_key = format!("{key}_t");
                let baked = head
                    .test_derived()
                    .get(&t_key)
                    .unwrap_or_else(|| panic!("missing pre-transposed derived tensor {t_key}"));
                let expected = weight.transpose(None).unwrap();
                assert_bits_eq(&t_key, baked, &expected);
                checked_2d += 1;
            }
        }
        assert!(
            checked_2d > 20,
            "expected >20 pre-transposed 2D weights, got {checked_2d}"
        );

        let tokens = 30i64;
        let input_start = 4i64;
        let stop = 16i64;
        let hidden = MxArray::from_float32(
            &det_data(99, (tokens * cfg.hidden_size) as usize, 0.5),
            &[tokens, cfg.hidden_size],
        )
        .unwrap();

        let memory = head.memory(&hidden, stop).unwrap();
        let prepared = head.prepare_memory(&hidden, stop).unwrap();
        assert_bits_eq("memory", &memory, &prepared.memory);

        let views = PredictionViews {
            query_positions: vec![16, 17, 18, 19, 20, 21, 22, 23],
            text_rows: vec![0],
            tags_rows: vec![1],
            number_rows: vec![2],
            date_rows: vec![3],
            time_rows: vec![4],
            estimate_rows: vec![5],
            number_list_rows: vec![6],
            date_list_rows: vec![7],
            number_list_items: vec![vec![24, 25, 26]],
            date_list_items: vec![vec![27, 28, 29]],
        };

        let out_ref = head
            .forward(&hidden, input_start, stop, &views, &memory)
            .unwrap();
        let out_prep = head
            .forward_prepared(&hidden, input_start, stop, &views, &prepared)
            .unwrap();

        assert_bits_eq("null", &out_ref.null, &out_prep.null);
        for (label, lhs, rhs) in [
            ("trim", &out_ref.trim, &out_prep.trim),
            ("text", &out_ref.text, &out_prep.text),
            ("tags", &out_ref.tags, &out_prep.tags),
            ("number", &out_ref.number, &out_prep.number),
            (
                "number_groups",
                &out_ref.number_groups,
                &out_prep.number_groups,
            ),
            ("number_copy", &out_ref.number_copy, &out_prep.number_copy),
            (
                "number_copy_gate",
                &out_ref.number_copy_gate,
                &out_prep.number_copy_gate,
            ),
            ("date", &out_ref.date, &out_prep.date),
            ("time", &out_ref.time, &out_prep.time),
            ("estimate", &out_ref.estimate, &out_prep.estimate),
            (
                "estimate_offset",
                &out_ref.estimate_offset,
                &out_prep.estimate_offset,
            ),
            (
                "estimate_overflow",
                &out_ref.estimate_overflow,
                &out_prep.estimate_overflow,
            ),
            (
                "estimate_number_raw",
                &out_ref.estimate_number_raw,
                &out_prep.estimate_number_raw,
            ),
            (
                "estimate_number",
                &out_ref.estimate_number,
                &out_prep.estimate_number,
            ),
            (
                "estimate_gate",
                &out_ref.estimate_gate,
                &out_prep.estimate_gate,
            ),
            ("number_list", &out_ref.number_list, &out_prep.number_list),
            (
                "number_list_end",
                &out_ref.number_list_end,
                &out_prep.number_list_end,
            ),
            (
                "number_list_groups",
                &out_ref.number_list_groups,
                &out_prep.number_list_groups,
            ),
            ("date_list", &out_ref.date_list, &out_prep.date_list),
            (
                "date_list_end",
                &out_ref.date_list_end,
                &out_prep.date_list_end,
            ),
        ] {
            assert_bits_eq(label, lhs.as_ref().unwrap(), rhs.as_ref().unwrap());
        }

        // Single-chunk answer_slot_states (n = 3 <= field_batch)
        let field_queries = [16, 17, 18];
        let slot_kinds = [0, 1, 2];
        let slot_positions = vec![
            vec![24, 25, 26, 27],
            vec![25, 26, 27, 28],
            vec![26, 27, 28, 29],
        ];
        let slot_lengths = [2, 4, 1];
        let slots_ref = head
            .answer_slot_states(
                &hidden,
                &field_queries,
                &slot_kinds,
                &slot_positions,
                &slot_lengths,
                stop,
                &memory,
            )
            .unwrap();
        let slots_prep = head
            .answer_slot_states_prepared(
                &hidden,
                &field_queries,
                &slot_kinds,
                &slot_positions,
                &slot_lengths,
                stop,
                &prepared,
            )
            .unwrap();
        assert_bits_eq("answer_slot_states_single_chunk", &slots_ref, &slots_prep);

        // Multi-chunk answer_slot_states (width = 128 => field_batch = 1 < n = 2)
        let mc_queries = [16, 17];
        let mc_kinds = [0, 1];
        let mc_positions = vec![vec![24; 128], vec![25; 128]];
        let mc_lengths = [64, 128];
        let mc_ref = head
            .answer_slot_states(
                &hidden,
                &mc_queries,
                &mc_kinds,
                &mc_positions,
                &mc_lengths,
                stop,
                &memory,
            )
            .unwrap();
        let mc_prep = head
            .answer_slot_states_prepared(
                &hidden,
                &mc_queries,
                &mc_kinds,
                &mc_positions,
                &mc_lengths,
                stop,
                &prepared,
            )
            .unwrap();
        assert_bits_eq("answer_slot_states_multi_chunk", &mc_ref, &mc_prep);

        // Mismatched `stop` against `prepared` must return an error.
        assert!(
            head.forward_prepared(&hidden, input_start, stop - 1, &views, &prepared)
                .is_err()
        );
        assert!(
            head.answer_slot_states_prepared(
                &hidden,
                &field_queries,
                &slot_kinds,
                &slot_positions,
                &slot_lengths,
                stop - 1,
                &prepared,
            )
            .is_err()
        );
    }

    #[test]
    fn golden_parity_against_upstream_pytorch_when_env_set() {
        let Ok(root) = std::env::var("CLAIRIC_GOLDEN_DIR") else {
            return;
        };
        let use_cpu = std::env::var("CLAIRIC_GOLDEN_CPU").as_deref() == Ok("1");
        let prev_dev = unsafe { mlx_sys::mlx_default_device() };
        if use_cpu {
            unsafe { mlx_sys::mlx_set_default_device(0) };
        }
        let golden_file = if use_cpu {
            "golden_torch.json"
        } else {
            "golden.json"
        };
        let tol = if use_cpu { 1e-5 } else { 2e-4 };
        let root = Path::new(&root);
        for (subdir, round_bf16) in [("fp32", false), ("bf16", true)] {
            let dir = root.join(subdir);
            let head = ClairicHead::load(&dir, 64, round_bf16).unwrap();
            let golden: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(dir.join(golden_file)).unwrap())
                    .unwrap();

            let h_shape: Vec<i64> = golden["hidden"]["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap())
                .collect();
            let h_data: Vec<f32> = golden["hidden"]["data"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let hidden = MxArray::from_float32(&h_data, &h_shape).unwrap();
            let input_start = golden["input_start"].as_i64().unwrap();
            let stop = golden["stop"].as_i64().unwrap();
            let memory = head.memory(&hidden, stop).unwrap();

            let views = PredictionViews {
                query_positions: vec![16, 17, 18, 19, 20, 21, 22, 23],
                text_rows: vec![0],
                tags_rows: vec![1],
                number_rows: vec![2],
                date_rows: vec![3],
                time_rows: vec![4],
                estimate_rows: vec![5],
                number_list_rows: vec![6],
                date_list_rows: vec![7],
                number_list_items: vec![vec![24, 25, 26]],
                date_list_items: vec![vec![27, 28, 29]],
            };
            let out = head
                .forward(&hidden, input_start, stop, &views, &memory)
                .unwrap();

            let mut worst_label = String::new();
            let mut worst_err = 0.0f64;
            let mut check = |label: &str, actual: &MxArray, expected: &serde_json::Value| {
                let exp_shape: Vec<i64> = expected["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap())
                    .collect();
                assert_eq!(
                    actual.shape().unwrap().as_ref(),
                    exp_shape.as_slice(),
                    "{subdir}/{label} shape mismatch"
                );
                let act_vals = actual.to_float32().unwrap();
                let exp_arr = expected["data"].as_array().unwrap();
                assert_eq!(
                    act_vals.len(),
                    exp_arr.len(),
                    "{subdir}/{label} len mismatch"
                );
                let mut max_err = 0.0f64;
                for (idx, (&a, e)) in act_vals.iter().zip(exp_arr.iter()).enumerate() {
                    match e.as_f64() {
                        None => assert!(
                            !a.is_finite(),
                            "{subdir}/{label}[{idx}] expected non-finite, got {a}"
                        ),
                        Some(ev) => {
                            assert!(
                                a.is_finite(),
                                "{subdir}/{label}[{idx}] expected {ev}, got {a}"
                            );
                            let err = (f64::from(a) - ev).abs();
                            if err > max_err {
                                max_err = err;
                            }
                        }
                    }
                }
                eprintln!("golden parity [{subdir}] {label}: max_abs_err = {max_err:.3e}");
                if max_err > worst_err {
                    worst_err = max_err;
                    worst_label = format!("{subdir}/{label}");
                }
            };

            let outputs = &golden["outputs"];
            check("null", &out.null, &outputs["null"]);
            check("trim", out.trim.as_ref().unwrap(), &outputs["trim"]);
            check("text", out.text.as_ref().unwrap(), &outputs["text"]);
            check("tags", out.tags.as_ref().unwrap(), &outputs["tags"]);
            check("number", out.number.as_ref().unwrap(), &outputs["number"]);
            check(
                "number_groups",
                out.number_groups.as_ref().unwrap(),
                &outputs["number_groups"],
            );
            check(
                "number_copy",
                out.number_copy.as_ref().unwrap(),
                &outputs["number_copy"],
            );
            check(
                "number_copy_gate",
                out.number_copy_gate.as_ref().unwrap(),
                &outputs["number_copy_gate"],
            );
            check("date", out.date.as_ref().unwrap(), &outputs["date"]);
            check("time", out.time.as_ref().unwrap(), &outputs["time"]);
            check(
                "estimate",
                out.estimate.as_ref().unwrap(),
                &outputs["estimate"],
            );
            check(
                "estimate_offset",
                out.estimate_offset.as_ref().unwrap(),
                &outputs["estimate_offset"],
            );
            check(
                "estimate_overflow",
                out.estimate_overflow.as_ref().unwrap(),
                &outputs["estimate_overflow"],
            );
            check(
                "estimate_number_raw",
                out.estimate_number_raw.as_ref().unwrap(),
                &outputs["estimate_number_raw"],
            );
            check(
                "estimate_number",
                out.estimate_number.as_ref().unwrap(),
                &outputs["estimate_number"],
            );
            check(
                "estimate_gate",
                out.estimate_gate.as_ref().unwrap(),
                &outputs["estimate_gate"],
            );
            check(
                "number_list",
                out.number_list.as_ref().unwrap(),
                &outputs["number_list"],
            );
            check(
                "number_list_end",
                out.number_list_end.as_ref().unwrap(),
                &outputs["number_list_end"],
            );
            check(
                "number_list_groups",
                out.number_list_groups.as_ref().unwrap(),
                &outputs["number_list_groups"],
            );
            check(
                "date_list",
                out.date_list.as_ref().unwrap(),
                &outputs["date_list"],
            );
            check(
                "date_list_end",
                out.date_list_end.as_ref().unwrap(),
                &outputs["date_list_end"],
            );

            let slot_states = head
                .answer_slot_states(
                    &hidden,
                    &[16, 17, 18],
                    &[0, 1, 2],
                    &[
                        vec![24, 25, 26, 27],
                        vec![25, 26, 27, 28],
                        vec![26, 27, 28, 29],
                    ],
                    &[2, 4, 1],
                    stop,
                    &memory,
                )
                .unwrap();
            check(
                "answer_slot_states",
                &slot_states,
                &golden["answer_slot_states"],
            );
            assert!(
                worst_err < tol,
                "{worst_label} max_abs_err {worst_err:.3e} >= {tol:.1e}"
            );
        }
        if use_cpu {
            unsafe { mlx_sys::mlx_set_default_device(prev_dev) };
        }
    }

    #[test]
    fn end_to_end_synthetic_clairic_head_forward_to_decode_record_and_compact_roundtrip() {
        use mlx_clairic::typed_decode::{
            compact_output, decode_record, expand_output, merge_forecasts,
        };
        use mlx_clairic::typed_prompt::{
            EncodeRecordOptions, build_prediction_views, encode_record,
        };
        use serde_json::json;
        use std::path::PathBuf;

        let tok_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../__test__/fixtures/clef/tokenizer.json");
        let tok = Tokenizer::from_file(&tok_path).expect("load clef fixture tokenizer");
        let record = json!({
            "input": "Vendor: Acme Corp. Amount: 1,234.56 USD. Date: 2025-05-01. Time: 14:30:00.",
            "fields": {
                "vendor": {"type": "text"},
                "amount": {"type": "number", "decimals": 2},
                "date": {"type": "date"},
                "clock": {"type": "time"},
                "eta": {"type": "estimate", "min": 0, "max": 100},
                "fc.1": {"type": "estimate", "min": 0, "max": 100},
                "fc.2": {"type": "estimate", "min": 0, "max": 100},
                "amounts": {"type": "list", "items": "number"},
                "dates": {"type": "list", "items": "date"},
                "items": {"type": "list", "items": "text"}
            }
        });
        let opts = EncodeRecordOptions {
            max_length: 4096,
            ..EncodeRecordOptions::default()
        };
        let encoded = encode_record(&tok, &record, &opts).unwrap().unwrap();
        let (start, stop, views, _as_layout) = build_prediction_views(&encoded).unwrap();

        let cfg = synthetic_config();
        let hidden_size = cfg.hidden_size;
        let bins = cfg.bins;
        let weights = synthetic_weights(&cfg);
        let head = ClairicHead::from_weights(cfg, weights, hidden_size, false).unwrap();

        let seq_len = encoded.input_ids.len() as i64;
        let hidden = MxArray::from_float32(
            &det_data(777, (seq_len * hidden_size) as usize, 0.4),
            &[seq_len, hidden_size],
        )
        .unwrap();
        let memory = head.memory(&hidden, stop as i64).unwrap();
        let head_out = head
            .forward(&hidden, start as i64, stop as i64, &views, &memory)
            .unwrap();

        let decoded_out = decoded_outputs_from_head(&head_out, None, None).unwrap();
        // Verify compact_output -> expand_output lossless roundtrip
        let flat = compact_output(&decoded_out);
        let expanded =
            expand_output(&flat, &encoded, bins as usize, true, true, true, true).unwrap();
        assert_eq!(expanded.null.len(), decoded_out.null.len());

        let preds = decode_record(&expanded, &encoded, Some(&tok), None).unwrap();
        assert!(preds.contains_key("vendor"));
        assert!(preds.contains_key("amount"));
        assert!(preds.contains_key("date"));
        assert!(preds.contains_key("clock"));
        assert!(preds.contains_key("amounts"));
        assert!(preds.contains_key("dates"));
        assert!(preds.contains_key("items"));

        let est = &preds["eta"];
        let quantiles = est["quantiles"].as_array().unwrap();
        assert_eq!(quantiles.len(), 99);
        assert_eq!(est["median"], quantiles[49]);
        assert_eq!(est["p10"], quantiles[9]);
        assert_eq!(est["p90"], quantiles[89]);
        assert!(est["p_below"].as_f64().unwrap().is_finite());
        assert!(est["p_above"].as_f64().unwrap().is_finite());

        // Verify forecast merge
        let merged = merge_forecasts(
            &preds,
            &[(
                "fc".to_string(),
                vec!["fc.1".to_string(), "fc.2".to_string()],
            )],
        )
        .unwrap();
        assert!(merged.contains_key("fc"));
        assert!(!merged.contains_key("fc.1"));
        assert_eq!(merged["fc"]["steps"].as_array().unwrap().len(), 2);
        assert_eq!(merged["fc"]["value"].as_array().unwrap().len(), 2);
    }
}
